import asyncio
import contextlib
import getpass
import http.client
import importlib.util
import io
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.harbor import run, run_sandboxes, task_patches

HAS_HARBOR = importlib.util.find_spec("harbor") is not None and importlib.util.find_spec("dockerfile_parse") is not None
if HAS_HARBOR:
    from scripts.common import dockerfile_replay as replay
    from scripts.harbor import k8s_environment as k8s_env
HAS_OPENSANDBOX = HAS_HARBOR and importlib.util.find_spec("opensandbox") is not None
if HAS_OPENSANDBOX:
    from scripts.harbor import opensandbox_environment as osb_env


class RunArgsTest(unittest.TestCase):
    def test_model_or_gold_required(self):
        with self.assertRaises(SystemExit):
            run.parse_args(["--benchmark", "swe_bench", "--out-dir", "w", "--sandbox", "docker"])
        args = run.parse_args(["--benchmark", "swe_bench,terminal_bench_4", "--gold", "--out-dir", "w", "--sandbox", "k8s"])
        self.assertEqual(args.benchmarks, ["swe_bench", "terminal_bench_4"])

    def test_unknown_benchmark(self):
        with self.assertRaises(SystemExit):
            run.parse_args(["--benchmark", "swe_bench_v2", "--gold", "--out-dir", "w", "--sandbox", "docker"])

    def test_wildcard_allowlist_benchmarks_refuse_k8s(self):
        for name in ("senior_swe_bench",):
            with self.assertRaises(SystemExit):
                run.parse_args(["--benchmark", name, "--gold", "--out-dir", "w", "--sandbox", "k8s"])
            run.parse_args(["--benchmark", name, "--gold", "--out-dir", "w", "--sandbox", "docker"])
            with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k"}):
                run.parse_args(["--benchmark", name, "--gold", "--out-dir", "w", "--sandbox", "opensandbox"])

    def test_senior_swe_bench_model_runs_need_a_grader_key(self):
        model = ["--benchmark", "senior_swe_bench", "--model", "m", "--api-base-url", "u", "--out-dir", "w", "--sandbox", "docker"]
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                run.parse_args(model)
            # --gold checks environments and tests, without the judges.
            run.parse_args(["--benchmark", "senior_swe_bench", "--gold", "--out-dir", "w", "--sandbox", "docker"])
        for key in ("ANTHROPIC_API_KEY", "PORTKEY_API_KEY"):
            with mock.patch.dict(os.environ, {key: "k"}, clear=True):
                run.parse_args(model)

    def test_agent_env_reaches_harbor_as_ae(self):
        with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k"}):
            args = run.parse_args(["--benchmark", "terminal_bench_2", "--model", "m", "--api-base-url", "http://h/v1",
                                   "--out-dir", "w", "--sandbox", "opensandbox", "--agent", "openhands-sdk",
                                   "--agent-env", "UV_EXCLUDE_NEWER=2026-01-20T00:00:00Z", "--agent-env", "A=b"])
        cmd = run.harbor_command(args, "terminal_bench_2", Path("w/jobs"))
        self.assertEqual([cmd[i + 1] for i, c in enumerate(cmd) if c == "--ae"],
                         [*run.OPENHANDS_ENV, "UV_EXCLUDE_NEWER=2026-01-20T00:00:00Z", "A=b"])

    def test_opencode_comes_from_the_servers_mount_on_opensandbox_only(self):
        base = ["--benchmark", "swe_bench", "--model", "m", "--api-base-url", "http://10.0.0.5:8080/v1", "--out-dir", "w"]
        with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k"}), mock.patch.object(run, "patched_tasks", return_value=Path("t")), \
                mock.patch.object(run, "harbor_bin", return_value="harbor"):
            for sandbox, extra, agent in (("opensandbox", ["--model-tunnel", "--chisel-dir", "/c"], run.MOUNTED_OPENCODE_AGENT),
                                          ("k8s", [], "opencode")):
                args = run.parse_args(base + ["--sandbox", sandbox, "--agent", "opencode", *extra])
                command = run.harbor_command(args, "swe_bench", Path("w/jobs"))
                self.assertEqual(command[command.index("-a") + 1], agent, sandbox)
                self.assertEqual(command[command.index("-m") + 1], "local/m")  # the provider the generated config defines
            terminus = run.parse_args(base + ["--sandbox", "opensandbox"])
            command = run.harbor_command(terminus, "swe_bench", Path("w/jobs"))
            self.assertEqual(command[command.index("-a") + 1], "terminus-2")

    @unittest.skipUnless(HAS_HARBOR, "needs harbor")
    def test_mounted_opencode_links_the_mounted_binary_and_downloads_nothing(self):
        from scripts.harbor import mounted_opencode as mounted

        with tempfile.TemporaryDirectory() as tmp:
            for version, fails in ((None, False), (mounted.OPENCODE_VERSION, False), ("1.19.6", True)):
                agent = mounted.MountedOpenCode(logs_dir=Path(tmp), model_name="local/m", version=version)
                with mock.patch.object(agent, "exec_as_root", new=mock.AsyncMock()) as root, \
                        mock.patch.object(agent, "exec_as_agent", new=mock.AsyncMock()) as other:
                    if fails:
                        with self.assertRaisesRegex(ValueError, "mounts OpenCode"):
                            asyncio.run(agent.install(mock.Mock()))
                        continue
                    asyncio.run(agent.install(mock.Mock()))
                command = root.await_args.kwargs["command"]
                self.assertIn(f"ln -sf {mounted.MOUNTED_BINARY} /usr/local/bin/opencode", command)
                for download in ("npm", "curl", "apt", "nvm"):
                    self.assertNotIn(download, command)
                other.assert_awaited_once()
                self.assertEqual(other.await_args.kwargs["command"], mounted.SKIP_PLUGIN_INSTALL)
            # What it writes is what OpenCode's check reads: node_modules, and the library in the lock file's root.
            subprocess.run(["bash", "-c", mounted.SKIP_PLUGIN_INSTALL], env={**os.environ, "HOME": tmp}, check=True)
            config = Path(tmp) / ".config" / "opencode"
            self.assertTrue((config / "node_modules").is_dir())
            lock = json.loads((config / "package-lock.json").read_text())
            self.assertIn("@opencode-ai/plugin", lock["packages"][""]["dependencies"])
        self.assertEqual(agent.name(), "opencode")  # results record it as opencode

    @unittest.skipUnless(HAS_HARBOR, "needs harbor")
    def test_a_failed_mounted_opencode_run_leaves_diagnostics_and_still_fails(self):
        from scripts.harbor import mounted_opencode as mounted

        with tempfile.TemporaryDirectory() as tmp:
            agent = mounted.MountedOpenCode(logs_dir=Path(tmp), model_name="local/m")
            for failure, broken_diagnostics in ((None, False), (RuntimeError("exit 137"), False), (RuntimeError("exit 137"), True)):
                commands = []

                async def as_root(environment, command, **kwargs):
                    commands.append(command)
                    if broken_diagnostics:
                        raise OSError("sandbox gone")

                with mock.patch.object(mounted.OpenCode, "run", new=mock.AsyncMock(side_effect=failure)) as upstream, \
                        mock.patch.object(agent, "exec_as_root", new=as_root):
                    if failure:
                        with self.assertRaisesRegex(RuntimeError, "exit 137"):  # the trial's own error, never the diagnostics'
                            asyncio.run(agent.run("fix it", mock.Mock(), mock.Mock()))
                    else:
                        asyncio.run(agent.run("fix it", mock.Mock(), mock.Mock()))
                upstream.assert_awaited_once()
                self.assertIn("memory.log", commands[0])  # sampling starts before the agent does
                self.assertEqual(len(commands), 2 if failure else 1)
                if failure:
                    for what in ("dmesg", "memory.events", "overcommit_memory", "diagnostics.txt"):
                        self.assertIn(what, commands[1])
        for command in (mounted.MEMORY_SAMPLER.replace("{log}", "/logs/agent"), mounted.DIAGNOSTICS.format(log="/logs/agent")):
            self.assertEqual(subprocess.run(["bash", "-n", "-c", command]).returncode, 0, command)

    def test_sandbox_storage_request_is_for_opensandbox(self):
        base = ["--benchmark", "swe_bench", "--gold", "--out-dir", "w", "--sandbox-storage-request", "500M", "--sandbox"]
        with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k"}):
            env = run.harbor_env(run.parse_args(base + ["opensandbox"]))
            self.assertEqual(env["OPENSANDBOX_STORAGE_REQUEST"], "500M")
            with self.assertRaises(SystemExit):
                run.parse_args(base + ["docker"])

    def test_sandbox_cpu_request_is_for_opensandbox(self):
        base = ["--benchmark", "swe_bench", "--gold", "--out-dir", "w", "--sandbox-cpu-request", "500m", "--sandbox"]
        with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k"}):
            env = run.harbor_env(run.parse_args(base + ["opensandbox"]))
            self.assertEqual(env["OPENSANDBOX_CPU_REQUEST"], "500m")
            with self.assertRaises(SystemExit):
                run.parse_args(base + ["docker"])

    def test_docker_hub_mirror_is_for_the_kata_endpoint(self):
        with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k"}, clear=True):
            args = run.parse_args(["--benchmark", "swe_bench", "--gold", "--out-dir", "w", "--sandbox", "opensandbox"])
            env = run.harbor_env(args)
            self.assertEqual(env["OPENSANDBOX_DOCKER_HUB_MIRROR"], "rl-registry.swissai.svc.cscs.ch/docker_hub_proxy")
            self.assertEqual(env["OPENSANDBOX_IMAGE_COPIES"], "rl-registry.swissai.svc.cscs.ch/eval")
            os.environ["OPENSANDBOX_DOMAIN"] = "other.example"
            self.assertNotIn("OPENSANDBOX_DOCKER_HUB_MIRROR", run.harbor_env(args))

    def test_model_tunnel_is_for_in_sandbox_agents_on_opensandbox(self):
        base = ["--benchmark", "swe_bench", "--model", "m", "--api-base-url", "http://10.0.0.5:8080/v1", "--out-dir", "w",
                "--chisel-dir", "/c"]
        with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k"}):
            for bad in (["--sandbox", "opensandbox", "--model-tunnel"],  # terminus-2 calls the model from the node
                        ["--sandbox", "k8s", "--model-tunnel", "--agent", "openhands-sdk"]):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    run.parse_args(base + bad)
            with mock.patch.dict(os.environ, {}, clear=False), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                run.parse_args([a for a in base if a not in ("--chisel-dir", "/c")] +
                               ["--sandbox", "opensandbox", "--model-tunnel", "--agent", "openhands-sdk"])
            args = run.parse_args(base + ["--sandbox", "opensandbox", "--model-tunnel", "--agent", "mini-swe-agent"])
            env = run.harbor_env(args)
            self.assertEqual(env["HARBOR_MODEL_TUNNEL_TARGET"], "10.0.0.5:8080")
            self.assertEqual(env["OPENAI_BASE_URL"], "http://127.0.0.1:8000/v1")
            self.assertIn("api_base=http://127.0.0.1:8000/v1", run.agent_kwargs(args))
            # the user's own api_base wins; terminus-2 without the flag is unchanged
            own = run.parse_args(base + ["--sandbox", "opensandbox", "--model-tunnel", "--agent", "mini-swe-agent",
                                         "--agent-kwarg", "api_base=http://x/v1"])
            self.assertEqual([k for k in run.agent_kwargs(own) if k.startswith("api_base")], ["api_base=http://x/v1"])
            # opencode and OpenHands take the endpoint from OPENAI_BASE_URL and reject an api_base kwarg
            oh = run.parse_args(base + ["--sandbox", "opensandbox", "--model-tunnel", "--agent", "openhands-sdk"])
            self.assertFalse([k for k in run.agent_kwargs(oh) if k.startswith("api_base=")])
            self.assertEqual(run.harbor_env(oh)["OPENAI_BASE_URL"], "http://127.0.0.1:8000/v1")
            oc = run.parse_args(base + ["--sandbox", "opensandbox", "--model-tunnel", "--agent", "opencode"])
            self.assertEqual([k.split("=")[0] for k in run.agent_kwargs(oc)], ["opencode_config"])
            cfg = json.loads(run.agent_kwargs(oc)[0].partition("=")[2])["provider"]["local"]
            self.assertEqual(cfg["options"]["baseURL"], "http://127.0.0.1:8000/v1")
            self.assertEqual(cfg["npm"], "@ai-sdk/openai-compatible")
            oc_info = run.parse_args(base + ["--sandbox", "opensandbox", "--model-tunnel", "--agent", "opencode",
                                             "--agent-kwarg", 'model_info={"max_input_tokens": 32768, "max_output_tokens": 16384}'])
            self.assertFalse([k for k in run.agent_kwargs(oc_info) if k.startswith("model_info=")])
            cfg_info = json.loads([k for k in run.agent_kwargs(oc_info) if k.startswith("opencode_config=")][0].partition("=")[2])
            self.assertNotIn("limit", list(cfg_info["provider"]["local"]["models"].values())[0])  # no limit block (it would need limit.output)
            self.assertEqual(run.harbor_env(oc)["OPENAI_BASE_URL"], "http://127.0.0.1:8000/v1")
            # a user opencode_config merges over the generated one; thinking flags become model options
            merged = run.parse_args(base + ["--sandbox", "opensandbox", "--model-tunnel", "--agent", "opencode",
                                            "--reasoning-effort", "high", "--agent-kwarg", 'opencode_config={"compaction": {"auto": false}}'])
            config = json.loads([k for k in run.agent_kwargs(merged) if k.startswith("opencode_config=")][0].partition("=")[2])
            self.assertEqual(config["compaction"], {"auto": False})
            # the sampling profile's temperature and top_p are the build agent's (the default would be the server's 1.0)
            self.assertEqual(config["agent"], {"build": {"temperature": 0.6, "top_p": 0.95}})
            hot = run.parse_args(base + ["--sandbox", "opensandbox", "--model-tunnel", "--agent", "opencode", "--temperature", "0.2",
                                         "--agent-kwarg", 'opencode_config={"agent": {"build": {"top_p": 0.8}}}'])
            hot_cfg = json.loads([k for k in run.agent_kwargs(hot) if k.startswith("opencode_config=")][0].partition("=")[2])
            self.assertEqual(hot_cfg["agent"], {"build": {"temperature": 0.2, "top_p": 0.8}})  # the user's own config wins
            with self.assertRaises(SystemExit):  # only temperature and top_p can be carried
                run.agent_kwargs(run.parse_args(base + ["--sandbox", "opensandbox", "--model-tunnel", "--agent", "opencode", "--top-k", "20"]))
            self.assertEqual(config["provider"]["local"]["options"]["baseURL"], "http://127.0.0.1:8000/v1")
            self.assertEqual(
                list(config["provider"]["local"]["models"].values())[0],
                {
                    "temperature": True,
                    "reasoning": True,
                    "interleaved": {"field": "reasoning_content"},
                    "options": {"chat_template_kwargs": {"reasoning_effort": "high"}},
                },
            )
            # thinking disabled (--reasoning-effort none / --no-enable-thinking) does not enable interleaved reasoning
            for off in (["--reasoning-effort", "none"], ["--no-enable-thinking"]):
                off_args = run.parse_args(base + ["--sandbox", "opensandbox", "--model-tunnel", "--agent", "opencode", *off])
                off_cfg = json.loads([k for k in run.agent_kwargs(off_args) if k.startswith("opencode_config=")][0].partition("=")[2])
                off_model = list(off_cfg["provider"]["local"]["models"].values())[0]
                self.assertNotIn("interleaved", off_model, off)
                self.assertNotIn("reasoning", off_model, off)
            plain = run.parse_args(base[:-2] + ["--sandbox", "opensandbox"])
            self.assertNotIn("HARBOR_MODEL_TUNNEL_TARGET", run.harbor_env(plain))
            self.assertEqual(run.harbor_env(plain)["OPENAI_BASE_URL"], "http://10.0.0.5:8080/v1")

    def test_every_dataset_is_pinned(self):
        for name, spec in run.BENCHMARKS.items():
            if "dataset" in spec:
                self.assertRegex(spec["dataset"], r"@(\d|sha256:[0-9a-f]{64}$)", name)
        self.assertIn("terminal_bench_science", run.BENCHMARKS)
        self.assertTrue(
            run.BENCHMARKS["terminal_bench_science"]["dataset"].startswith(
                "terminal-bench-science/terminal-bench-science@sha256:"
            )
        )


class HarborCommandTest(unittest.TestCase):
    def test_model_run_on_k8s(self):
        args = run.parse_args(
            ["--benchmark", "terminal_bench_2", "--model", "org/m", "--api-base-url", "https://x/v1", "--out-dir", "w",
             "--sandbox", "k8s", "--limit", "2", "--task", "fix-*", "--agent-kwarg", "temperature=0"]
        )
        cmd = run.harbor_command(args, "terminal_bench_2", Path("w/jobs"))
        self.assertEqual(cmd[1:3], ["run", "-o"])
        for flags in (["-d", "terminal-bench@2.0"], ["-i", "fix-*"], ["-l", "2"], ["-a", "terminus-2", "-m", "openai/org/m"],
                      ["--ak", "temperature=0"], ["--env", run.K8S_ENVIRONMENT]):
            self.assertTrue(any(cmd[i : i + len(flags)] == flags for i in range(len(cmd))), flags)

    def _aks(self, *extra):
        args = run.parse_args(
            ["--benchmark", "terminal_bench_2", "--model", "org/m", "--api-base-url", "https://x/v1", "--out-dir", "w",
             "--sandbox", "k8s", *extra]
        )
        cmd = run.harbor_command(args, "terminal_bench_2", Path("w/jobs"))
        return [cmd[i + 1] for i, part in enumerate(cmd) if part == "--ak"]

    def test_model_run_samples_with_the_defaults(self):
        self.assertEqual(self._aks(), ["temperature=0.6", 'llm_kwargs={"extra_body":{"top_p":0.95}}'])

    def test_sampling_flags(self):
        self.assertEqual(
            self._aks("--temperature", "1", "--top-p", "none", "--top-k", "20", "--min-p", "0.05"),
            ["temperature=1.0", 'llm_kwargs={"extra_body":{"top_k":20,"min_p":0.05}}'],
        )
        self.assertEqual(self._aks("--sampling-profile", "greedy"), ["temperature=0.0"])

    def test_own_agent_kwargs_win_over_defaults_but_not_over_flags(self):
        # Their temperature is kept; the top_p default still lands in extra_body, merged with theirs.
        aks = self._aks("--agent-kwarg", "temperature=0.2", "--agent-kwarg", 'llm_kwargs={"extra_body":{"x":1}}')
        self.assertEqual(aks, ["temperature=0.2", 'llm_kwargs={"extra_body":{"x":1,"top_p":0.95}}'])
        aks = self._aks("--agent-kwarg", "temperature=0.2", "--temperature", "0.9", "--agent-kwarg", "model_info={}")
        self.assertEqual(aks, ["model_info={}", "temperature=0.9", 'llm_kwargs={"extra_body":{"top_p":0.95}}'])

    def test_openhands_gets_the_same_sampling_and_thinking_as_native_sdk_settings(self):
        base = ["--benchmark", "swe_bench_openhands", "--model", "m", "--api-base-url", "http://10.0.0.5:8080/v1",
                "--out-dir", "w", "--sandbox", "opensandbox", "--agent", "openhands-sdk", "--model-tunnel", "--chisel-dir", "/c",
                "--agent-kwarg", "version=1.67.0"]

        def aks(*extra):
            out = run.agent_kwargs(run.parse_args(base + list(extra)))
            return {k: v for k, _, v in (kv.partition("=") for kv in out)}

        with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k"}):
            # the default profile (temperature 0.6, top_p 0.95); samplers are sent whatever the model is called
            got = aks()
            self.assertEqual((got["version"], got["temperature"]), ("1.67.0", "0.6"))
            self.assertEqual(json.loads(got["config"]),
                             {"top_p": 0.95, "capability_overrides": {"supports_sampling_params": True}})
            self.assertNotIn("api_base", got)  # it reads the tunnel's end from OPENAI_BASE_URL
            # the effort is its option, and sent for any model; the chat-template switches go in the extra body,
            # samplers it has no setting for too; the setup's model_info window is dropped (it fails at the served window)
            got = aks("--reasoning-effort", "high", "--enable-thinking", "--top-k", "20", "--min-p", "0.05",
                      "--agent-kwarg", 'model_info={"max_input_tokens": 32768}')
            self.assertEqual(got["reasoning_effort"], "high")
            self.assertNotIn("model_info", got)
            self.assertEqual(json.loads(got["config"]), {
                "top_p": 0.95, "top_k": 20,
                "capability_overrides": {"supports_sampling_params": True, "supports_reasoning_effort": True},
                "litellm_extra_body": {"min_p": 0.05,
                                       "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"}},
            })
            # their own kwargs and config win over the profile, the sampling flags over both; the rest of
            # their config stays
            own = ["--agent-kwarg", "temperature=1.0", "--agent-kwarg",
                   'config={"top_p": 0.8, "capability_overrides": {"send_reasoning_content": true}, "timeout": 180}']
            got = aks(*own)
            self.assertEqual(got["temperature"], "1.0")
            self.assertEqual(json.loads(got["config"]), {
                "top_p": 0.8, "timeout": 180,
                "capability_overrides": {"send_reasoning_content": True, "supports_sampling_params": True}})
            got = aks(*own, "--temperature", "0.2", "--top-p", "none")
            self.assertEqual(got["temperature"], "0.2")
            self.assertNotIn("top_p", json.loads(got["config"]))
            # a temperature or effort in their config becomes the agent's option (Harbor refuses the two differing)
            got = aks("--agent-kwarg", 'config={"temperature": 0.3, "reasoning_effort": "low"}')
            self.assertEqual((got["temperature"], got["reasoning_effort"]), ("0.3", "low"))
            self.assertEqual(json.loads(got["config"]), {
                "top_p": 0.95, "capability_overrides": {"supports_sampling_params": True, "supports_reasoning_effort": True}})
            got = aks("--agent-kwarg", 'config={"temperature": 0.3, "reasoning_effort": "low"}', "--temperature", "0.2",
                      "--reasoning-effort", "high")
            self.assertEqual((got["temperature"], got["reasoning_effort"]), ("0.2", "high"))

    def test_openhands_runs_as_harbors_sdk_agent_on_every_sandbox(self):
        base = ["--benchmark", "swe_bench_openhands", "--model", "m", "--api-base-url", "http://10.0.0.5:8080/v1",
                "--out-dir", "w"]
        with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k"}), mock.patch.object(run, "patched_tasks", return_value=Path("t")), \
                mock.patch.object(run, "harbor_bin", return_value="harbor"):
            for sandbox, extra in (("opensandbox", ["--model-tunnel", "--chisel-dir", "/c"]), ("k8s", [])):
                args = run.parse_args(base + ["--agent", "openhands-sdk", "--sandbox", sandbox, *extra])
                command = run.harbor_command(args, "swe_bench_openhands", Path("w/jobs"))
                self.assertEqual(command[command.index("-a") + 1], "openhands-sdk", sandbox)
                self.assertEqual(command[command.index("-m") + 1], "openai/m")
                # its log as JSON lines, which infrastructure_failure reads; the user's own --agent-env after it
                envs = [command[i + 1] for i, c in enumerate(command) if c == "--ae"]
                self.assertEqual(envs, ["LOG_JSON=true", "LITELLM_LOCAL_MODEL_COST_MAP=True"])
            # Harbor's agent for openhands-ai up to 1.6.0, whose packages leak into the task's shell
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                run.parse_args(base + ["--agent", "openhands", "--sandbox", "k8s"])

    @unittest.skipUnless(HAS_HARBOR, "needs harbor")
    def test_harbors_sdk_agent_takes_the_kwargs_and_endpoint_we_give_it(self):
        from harbor.agents.installed.openhands_sdk import OpenHandsSDK
        from harbor.cli.utils import parse_kwargs

        args = run.parse_args(["--benchmark", "swe_bench_openhands", "--model", "m", "--api-base-url", "http://10.0.0.5:8080/v1",
                               "--out-dir", "w", "--sandbox", "k8s", "--agent", "openhands-sdk", "--reasoning-effort", "high",
                               "--enable-thinking", "--agent-kwarg", "version=1.67.0", "--agent-kwarg", "max_iterations=100",
                               "--agent-kwarg", 'model_info={"max_input_tokens": 32768}'])
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, run.harbor_env(args)):
            agent = OpenHandsSDK(logs_dir=Path(tmp), model_name="openai/m", **parse_kwargs(run.agent_kwargs(args)))
            self.assertEqual(agent.model_connection.env["LLM_BASE_URL"], "http://10.0.0.5:8080/v1")
            self.assertEqual((agent._version, agent.options.max_iterations, agent.options.reasoning_effort), ("1.67.0", 100, "high"))
            self.assertNotIn("max_input_tokens", agent.options.config)

    def test_openhands_benchmarks_are_the_same_datasets_under_their_own_names(self):
        for name in ("swe_bench", "terminal_bench_2", "terminal_bench_4", "multi_swe_bench", "deep_swe"):
            for suffix in ("openhands", "opencode", "pi", "codex", "hermes"):
                self.assertEqual(run.BENCHMARKS[f"{name}_{suffix}"], run.BENCHMARKS[name])

    def test_pi_kwargs_wires_custom_endpoint_and_reasoning_effort(self):
        base = ["--benchmark", "swe_bench_pi", "--model", "org/m", "--api-base-url", "http://10.0.0.5:8080/v1",
                "--out-dir", "w", "--sandbox", "opensandbox", "--agent", "pi", "--model-tunnel", "--chisel-dir", "/c",
                "--agent-kwarg", "version=1.9.1"]

        def aks(*extra):
            out = run.agent_kwargs(run.parse_args(base + list(extra)))
            return {k: v for k, _, v in (kv.partition("=") for kv in out)}

        with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k"}):
            got = aks("--reasoning-effort", "high", "--agent-kwarg", 'model_info={"max_input_tokens": 32768}')
            self.assertEqual(got, {"version": "1.9.1", "model_api": "openai-completions", "reasoning_effort": "high"})
            self.assertNotIn("api_base", got)
            self.assertNotIn("model_info", got)
            # none maps to Pi's off; user's model_api override is kept
            got_off = aks("--reasoning-effort", "none", "--agent-kwarg", "model_api=openai-responses")
            self.assertEqual(got_off["reasoning_effort"], "off")
            self.assertEqual(got_off["model_api"], "openai-responses")
            # explicit sampling flags and --enable-thinking are refused
            for bad in (["--temperature", "0.7"], ["--sampling-profile", "greedy"], ["--enable-thinking"]):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    aks(*bad)
            # harbor_command passes -a pi and -m openai/<model>
            with mock.patch.object(run, "patched_tasks", return_value=Path("t")), \
                    mock.patch.object(run, "harbor_bin", return_value="harbor"):
                cmd = run.harbor_command(run.parse_args(base + ["--reasoning-effort", "high"]), "swe_bench_pi", Path("w/jobs"))
            self.assertEqual(cmd[cmd.index("-a") + 1], "pi")
            self.assertEqual(cmd[cmd.index("-m") + 1], "openai/org/m")

    @unittest.skipUnless(HAS_HARBOR, "needs harbor")
    def test_harbors_pi_agent_takes_the_kwargs_and_endpoint_we_give_it(self):
        from harbor.agents.installed.pi import Pi
        from harbor.cli.utils import parse_kwargs

        with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k", "EVAL_MODEL_API_KEY": "local"}):
            args = run.parse_args(["--benchmark", "swe_bench_pi", "--model", "org/m", "--api-base-url", "http://10.0.0.5:8080/v1",
                                   "--out-dir", "w", "--sandbox", "opensandbox", "--agent", "pi", "--model-tunnel", "--chisel-dir", "/c",
                                   "--reasoning-effort", "high", "--agent-kwarg", "version=1.9.1",
                                   "--agent-kwarg", 'model_info={"max_input_tokens": 32768}'])
            with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, run.harbor_env(args)):
                agent = Pi(logs_dir=Path(tmp), model_name="openai/org/m", **parse_kwargs(run.agent_kwargs(args)))
                self.assertEqual((agent._version, agent.options.model_api, agent.options.reasoning_effort),
                                 ("1.9.1", "openai-completions", "high"))
                models_json = agent._build_custom_models_json(agent.model_connection, "org/m")
                provider = models_json["providers"]["harbor-endpoint"]
                self.assertEqual(provider["baseUrl"], "http://127.0.0.1:8000/v1")
                self.assertEqual(provider["api"], "openai-completions")
                self.assertEqual(provider["models"], [{"id": "org/m", "reasoning": True}])

    def test_codex_kwargs_wires_custom_endpoint_and_reasoning_effort(self):
        base = ["--benchmark", "swe_bench_codex", "--model", "org/m", "--api-base-url", "http://10.0.0.5:8080/v1",
                "--out-dir", "w", "--sandbox", "opensandbox", "--agent", "codex", "--model-tunnel", "--chisel-dir", "/c",
                "--agent-kwarg", "version=0.177.4"]

        def aks(*extra):
            out = run.agent_kwargs(run.parse_args(base + list(extra)))
            return {k: v for k, _, v in (kv.partition("=") for kv in out)}

        with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k"}):
            got = aks("--reasoning-effort", "high", "--agent-kwarg", 'model_info={"max_input_tokens": 32768}')
            self.assertEqual(
                got,
                {
                    "version": "0.177.4",
                    "web_search": "disabled",
                    "config": '{"features":{"command_sessions_world_state":false}}',
                    "reasoning_effort": "high",
                },
            )
            self.assertNotIn("api_base", got)
            self.assertNotIn("model_info", got)
            # user's web_search override is kept; none passes through directly
            got_live = aks("--reasoning-effort", "none", "--agent-kwarg", "web_search=live")
            self.assertEqual(got_live["reasoning_effort"], "none")
            self.assertEqual(got_live["web_search"], "live")
            # --no-vision merges features.view_image=false alongside command_sessions_world_state=false
            # into Codex's native config unless overridden; other agents accept it as a no-op
            self.assertEqual(
                json.loads(aks("--no-vision")["config"]),
                {"features": {"command_sessions_world_state": False, "view_image": False}},
            )
            self.assertEqual(
                json.loads(
                    aks("--no-vision", "--agent-kwarg", 'config={"model_verbosity":"low","features":{"foo":true}}')["config"]
                ),
                {
                    "features": {"command_sessions_world_state": False, "view_image": False, "foo": True},
                    "model_verbosity": "low",
                },
            )
            self.assertEqual(
                json.loads(aks("--no-vision", "--agent-kwarg", 'config={"features":{"view_image":true}}')["config"]),
                {"features": {"command_sessions_world_state": False, "view_image": True}},
            )
            with tempfile.TemporaryDirectory() as tmp:
                toml_cfg = Path(tmp) / "codex.toml"
                toml_cfg.write_text('model_verbosity = "low"\n[features]\nfoo = true\n')
                self.assertEqual(
                    json.loads(aks("--no-vision", "--agent-kwarg", f"config={toml_cfg}")["config"]),
                    {
                        "features": {"command_sessions_world_state": False, "view_image": False, "foo": True},
                        "model_verbosity": "low",
                    },
                )
            for bad_cfg in ("{bad", "123", "/nonexistent/codex.toml"):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    aks("--no-vision", "--agent-kwarg", f"config={bad_cfg}")
            for other in ("openhands-sdk", "opencode", "pi", "hermes"):
                other_args = run.parse_args(
                    ["--benchmark", "swe_bench", "--model", "org/m", "--api-base-url", "http://10.0.0.5:8080/v1",
                     "--out-dir", "w", "--sandbox", "opensandbox", "--agent", other, "--model-tunnel",
                     "--chisel-dir", "/c", "--no-vision"]
                )
                self.assertFalse(any("view_image" in kv for kv in run.agent_kwargs(other_args)))
            t2_args = run.parse_args(
                ["--benchmark", "swe_bench", "--model", "org/m", "--api-base-url", "http://10.0.0.5:8080/v1",
                 "--out-dir", "w", "--sandbox", "opensandbox", "--agent", "terminus-2", "--no-vision"]
            )
            self.assertFalse(any("view_image" in kv for kv in run.agent_kwargs(t2_args)))
            # explicit sampling flags and --enable-thinking are refused
            for bad in (["--temperature", "0.7"], ["--sampling-profile", "greedy"], ["--enable-thinking"]):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    aks(*bad)
            with mock.patch.object(run, "patched_tasks", return_value=Path("t")), \
                    mock.patch.object(run, "harbor_bin", return_value="harbor"):
                cmd = run.harbor_command(run.parse_args(base + ["--reasoning-effort", "high"]), "swe_bench_codex", Path("w/jobs"))
            self.assertEqual(cmd[cmd.index("-a") + 1], run.CODEX_AGENT)
            self.assertEqual(cmd[cmd.index("-m") + 1], "openai/org/m")
            self.assertEqual(run.harbor_env(run.parse_args(base))["OPENAI_BASE_URL"], "http://127.0.0.1:8000/v1")

    @unittest.skipUnless(HAS_HARBOR, "needs harbor")
    def test_harbors_codex_agent_takes_the_kwargs_and_endpoint_we_give_it(self):
        from harbor.cli.utils import parse_kwargs
        from scripts.harbor.codex_agent import CodexAgent

        with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k", "EVAL_MODEL_API_KEY": "local"}):
            args = run.parse_args(["--benchmark", "swe_bench_codex", "--model", "org/m", "--api-base-url", "http://10.0.0.5:8080/v1",
                                   "--out-dir", "w", "--sandbox", "opensandbox", "--agent", "codex", "--model-tunnel", "--chisel-dir", "/c",
                                   "--reasoning-effort", "high", "--agent-kwarg", "version=0.177.4",
                                   "--agent-kwarg", 'model_info={"max_input_tokens": 32768}'])
            with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, run.harbor_env(args)):
                parsed = parse_kwargs(run.agent_kwargs(args))
                CodexAgent.preflight(parsed)
                agent = CodexAgent(logs_dir=Path(tmp), model_name="openai/org/m", **parsed)
                self.assertEqual(agent.name(), "codex")
                self.assertEqual(agent.DEFAULT_SETUP_TIMEOUT_SEC, 1200.0)
                self.assertEqual((agent._version, agent.options.web_search, agent.options.reasoning_effort),
                                 ("0.177.4", "disabled", "high"))
                cfg = agent._build_effective_config(agent._resolved_base_url())
                self.assertEqual(cfg["openai_base_url"], "http://127.0.0.1:8000/v1")
                self.assertEqual(cfg["web_search"], "disabled")
                self.assertEqual(cfg["features"], {"command_sessions_world_state": False})

                args_no_vision = run.parse_args(["--benchmark", "swe_bench_codex", "--model", "org/m", "--api-base-url", "http://10.0.0.5:8080/v1",
                                                 "--out-dir", "w", "--sandbox", "opensandbox", "--agent", "codex", "--model-tunnel", "--chisel-dir", "/c",
                                                 "--reasoning-effort", "high", "--agent-kwarg", "version=0.177.4", "--no-vision"])
                parsed_nv = parse_kwargs(run.agent_kwargs(args_no_vision))
                CodexAgent.preflight(parsed_nv)
                agent_nv = CodexAgent(logs_dir=Path(tmp), model_name="openai/org/m", **parsed_nv)
                cfg_nv = agent_nv._build_effective_config(agent_nv._resolved_base_url())
                self.assertEqual(cfg_nv["openai_base_url"], "http://127.0.0.1:8000/v1")
                self.assertEqual(cfg_nv["web_search"], "disabled")
                self.assertEqual(cfg_nv["features"], {"command_sessions_world_state": False, "view_image": False})

    def test_hermes_kwargs_wires_custom_endpoint_and_chat_completions_format(self):
        base = ["--benchmark", "swe_bench_hermes", "--model", "org/m", "--api-base-url", "http://10.0.0.5:8080/v1",
                "--out-dir", "w", "--sandbox", "opensandbox", "--agent", "hermes", "--model-tunnel", "--chisel-dir", "/c",
                "--agent-kwarg", "version=v1.0.4"]

        def aks(*extra):
            out = run.agent_kwargs(run.parse_args(base + list(extra)))
            return {k: v for k, _, v in (kv.partition("=") for kv in out)}

        with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k"}):
            # suite setups pass --reasoning-effort and model_info; both are dropped for Hermes
            got = aks("--reasoning-effort", "high", "--agent-kwarg", 'model_info={"max_input_tokens": 32768}')
            self.assertEqual(got, {"version": "v1.0.4"})
            self.assertNotIn("api_base", got)
            self.assertNotIn("model_info", got)
            self.assertNotIn("reasoning_effort", got)
            # explicit sampling flags and --enable-thinking are refused
            for bad in (["--temperature", "0.7"], ["--sampling-profile", "greedy"], ["--enable-thinking"]):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    aks(*bad)
            with mock.patch.object(run, "patched_tasks", return_value=Path("t")), \
                    mock.patch.object(run, "harbor_bin", return_value="harbor"):
                cmd = run.harbor_command(run.parse_args(base + ["--reasoning-effort", "high"]), "swe_bench_hermes", Path("w/jobs"))
            self.assertEqual(cmd[cmd.index("-a") + 1], run.HERMES_AGENT)
            self.assertEqual(cmd[cmd.index("-m") + 1], "openai/org/m")
            self.assertEqual(cmd[cmd.index("--base-url") + 1], "http://127.0.0.1:8000/v1")
            self.assertEqual(cmd[cmd.index("--api-format") + 1], "openai_chat_completions")

    @unittest.skipUnless(HAS_HARBOR, "needs harbor")
    def test_harbors_hermes_agent_takes_the_kwargs_and_endpoint_we_give_it(self):
        import yaml
        from harbor.cli.utils import parse_kwargs
        from harbor.models.model_api_format import ModelApiFormat
        from scripts.harbor.hermes_agent import HermesAgent

        with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k", "EVAL_MODEL_API_KEY": "local"}):
            args = run.parse_args(["--benchmark", "swe_bench_hermes", "--model", "org/m", "--api-base-url", "http://10.0.0.5:8080/v1",
                                   "--out-dir", "w", "--sandbox", "opensandbox", "--agent", "hermes", "--model-tunnel", "--chisel-dir", "/c",
                                   "--reasoning-effort", "high", "--agent-kwarg", "version=v1.0.4",
                                   "--agent-kwarg", 'model_info={"max_input_tokens": 32768}'])
            with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, run.harbor_env(args)):
                agent = HermesAgent(
                    logs_dir=Path(tmp),
                    model_name="openai/org/m",
                    base_url="http://127.0.0.1:8000/v1",
                    model_api_format=ModelApiFormat.OPENAI_CHAT_COMPLETIONS,
                    **parse_kwargs(run.agent_kwargs(args)),
                )
                self.assertEqual(agent.name(), "hermes")
                self.assertEqual(agent._version, "v1.0.4")
                self.assertIn("hermes --version", agent.get_version_command())
                env = mock.Mock()
                env.upload_file = mock.AsyncMock()
                bundle = Path(tmp) / "repo.bundle"
                installer = Path(tmp) / "install.sh"
                bundle.write_bytes(b"# v2 git bundle\n")
                installer.write_text("#!/usr/bin/env bash\n")
                with mock.patch("scripts.harbor.hermes_agent._ensure_cached_bundle", new=mock.AsyncMock(return_value=(bundle, installer))), \
                        mock.patch.object(agent, "ensure_system_dependencies", new=mock.AsyncMock()), \
                        mock.patch.object(agent, "exec_as_agent", new=mock.AsyncMock()) as exec_agent:
                    asyncio.run(agent.install(env))
                self.assertEqual(env.upload_file.await_count, 2)
                install_cmd = exec_agent.await_args.kwargs["command"]
                self.assertIn("HERMES_REPO_URL=/tmp/.hermes-repo.bundle", install_cmd)
                self.assertIn("--skip-browser --skip-computer-use", install_cmd)
                self.assertIn("--branch v1.0.4", install_cmd)
                self.assertIn("hermes --version", install_cmd)
                self.assertNotIn("hermes version", install_cmd)
                cfg = yaml.safe_load(agent._build_config_yaml("org/m", agent.options.max_turns, connection=agent.model_connection))
                self.assertEqual(cfg["provider"], "custom:runtime")
                self.assertEqual(cfg["custom_providers"][0]["base_url"], "http://127.0.0.1:8000/v1")
                self.assertEqual(cfg["custom_providers"][0]["api_mode"], "chat_completions")

    def test_hermes_agent_throttles_and_retries_install(self):
        import importlib
        import logging
        import sys
        import types

        def load_hermes_module():
            if HAS_HARBOR:
                from scripts.harbor import hermes_agent
                return hermes_agent
            fake_base = types.ModuleType("harbor.environments.base")
            fake_base.BaseEnvironment = object
            fake_hermes = types.ModuleType("harbor.agents.installed.hermes")

            class _FakeHermes:
                def __init__(self, version=None):
                    self._version = version
                    self.logger = logging.getLogger("test.hermes")

                async def ensure_system_dependencies(self, environment, deps):
                    return None

                async def exec_as_agent(self, environment, command, timeout_sec=None):
                    return None

            fake_hermes.Hermes = _FakeHermes
            stubs = {
                "harbor": types.ModuleType("harbor"),
                "harbor.agents": types.ModuleType("harbor.agents"),
                "harbor.agents.installed": types.ModuleType("harbor.agents.installed"),
                "harbor.agents.installed.hermes": fake_hermes,
                "harbor.environments": types.ModuleType("harbor.environments"),
                "harbor.environments.base": fake_base,
            }
            with mock.patch.dict(sys.modules, stubs):
                sys.modules.pop("scripts.harbor.hermes_agent", None)
                mod = importlib.import_module("scripts.harbor.hermes_agent")
                sys.modules.pop("scripts.harbor.hermes_agent", None)
                return mod

        mod = load_hermes_module()
        self.assertEqual(mod.HermesAgent.DEFAULT_SETUP_TIMEOUT_SEC, 3600.0)

        def make_agent(version="v1.0.4"):
            if HAS_HARBOR:
                return mod.HermesAgent(logs_dir=Path(tempfile.gettempdir()), model_name="openai/org/m", version=version)
            return mod.HermesAgent(version=version)

        # Uncached GitHub fallback path: concurrent installs are capped by HERMES_INSTALL_CONCURRENCY.
        async def run_capped():
            active = peak = 0

            async def fake_exec(environment, command, timeout_sec=None):
                nonlocal active, peak
                self.assertIn("GIT_TERMINAL_PROMPT=0", command)
                self.assertIn("--retry 5", command)
                # --retry-all-errors requires curl >= 7.71 (absent on Ubuntu 20.04 / Debian 10).
                self.assertNotIn("--retry-all-errors", command)
                # Download install.sh to a file rather than piping curl --retry into bash.
                self.assertIn('-o "$installer"', command)
                self.assertNotIn("| bash", command)
                self.assertEqual(timeout_sec, mod.INSTALL_ATTEMPT_TIMEOUT_SEC)
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0.02)
                active -= 1

            agents = [make_agent() for _ in range(10)]
            for a in agents:
                a.ensure_system_dependencies = mock.AsyncMock()
                a.exec_as_agent = fake_exec
            await asyncio.gather(*(a.install(mock.Mock()) for a in agents))
            return peak

        with mock.patch.dict(os.environ, {mod.INSTALL_CONCURRENCY_ENV: "3", mod.BUNDLE_CACHE_ENV: "0"}):
            self.assertEqual(asyncio.run(run_capped()), 3)

        # HERMES_INSTALL_CONCURRENCY=0 disables the cap.
        with mock.patch.dict(os.environ, {mod.INSTALL_CONCURRENCY_ENV: "0", mod.BUNDLE_CACHE_ENV: "0"}):
            self.assertEqual(asyncio.run(run_capped()), 10)

        # Transient failures retry up to INSTALL_ATTEMPTS, cleaning partial checkouts on retry, and succeed;
        # persistent failures raise.
        async def run_retry(fail_times):
            commands = []

            async def flaky_exec(environment, command, timeout_sec=None):
                commands.append(command)
                if len(commands) <= fail_times:
                    raise RuntimeError("429 from GitHub")

            agent = make_agent()
            agent.ensure_system_dependencies = mock.AsyncMock()
            agent.exec_as_agent = flaky_exec
            with mock.patch.dict(os.environ, {mod.BUNDLE_CACHE_ENV: "0"}), \
                    mock.patch.object(mod, "INSTALL_RETRY_BACKOFF_SEC", 0.0):
                await agent.install(mock.Mock())
            return commands

        cmds = asyncio.run(run_retry(2))
        self.assertEqual(len(cmds), 3)
        self.assertNotIn('rm -rf "$HERMES_HOME/hermes-agent"', cmds[0])
        self.assertIn('rm -rf "$HERMES_HOME/hermes-agent"', cmds[1])
        self.assertIn('rm -rf "$HERMES_HOME/hermes-agent"', cmds[2])
        with self.assertRaisesRegex(RuntimeError, "429 from GitHub"):
            asyncio.run(run_retry(3))

    def test_hermes_agent_caches_and_uploads_local_bundle(self):
        import importlib
        import io
        import logging
        import subprocess
        import sys
        import tarfile
        import types

        def load_hermes_module():
            if HAS_HARBOR:
                from scripts.harbor import hermes_agent
                return hermes_agent
            fake_base = types.ModuleType("harbor.environments.base")
            fake_base.BaseEnvironment = object
            fake_hermes = types.ModuleType("harbor.agents.installed.hermes")

            class _FakeHermes:
                def __init__(self, version=None):
                    self._version = version
                    self.logger = logging.getLogger("test.hermes")

                async def ensure_system_dependencies(self, environment, deps):
                    return None

                async def exec_as_agent(self, environment, command, timeout_sec=None):
                    return None

            fake_hermes.Hermes = _FakeHermes
            stubs = {
                "harbor": types.ModuleType("harbor"),
                "harbor.agents": types.ModuleType("harbor.agents"),
                "harbor.agents.installed": types.ModuleType("harbor.agents.installed"),
                "harbor.agents.installed.hermes": fake_hermes,
                "harbor.environments": types.ModuleType("harbor.environments"),
                "harbor.environments.base": fake_base,
            }
            with mock.patch.dict(sys.modules, stubs):
                sys.modules.pop("scripts.harbor.hermes_agent", None)
                mod = importlib.import_module("scripts.harbor.hermes_agent")
                sys.modules.pop("scripts.harbor.hermes_agent", None)
                return mod

        mod = load_hermes_module()

        def make_tarball_bytes(top_dir: str = "hermes-agent-1.0.4") -> bytes:
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                for rel, content in (
                    (f"{top_dir}/README.md", b"hermes\n"),
                    (f"{top_dir}/.gitignore", b"generated.txt\n"),
                    (f"{top_dir}/generated.txt", b"kept-despite-gitignore\n"),
                    (f"{top_dir}/scripts/install.sh", b"#!/usr/bin/env bash\necho ok\n"),
                ):
                    info = tarfile.TarInfo(rel)
                    info.size = len(content)
                    tf.addfile(info, io.BytesIO(content))
            return buf.getvalue()

        tarball_bytes = make_tarball_bytes()

        def make_agent(version="v1.0.4"):
            if HAS_HARBOR:
                return mod.HermesAgent(logs_dir=Path(tempfile.gettempdir()), model_name="openai/org/m", version=version)
            return mod.HermesAgent(version=version)

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            downloads = 0

            def fake_download(ref, dest):
                nonlocal downloads
                downloads += 1
                dest.write_bytes(tarball_bytes)
                return "tag" if ref.startswith("v") else "branch"

            # 1. Multiple concurrent installs download once, cache in HERMES_CACHE_DIR, and upload the bundle.
            async def run_cached_concurrent():
                uploads = []
                commands = []

                async def fake_exec(environment, command, timeout_sec=None):
                    commands.append(command)

                agents = [make_agent("v1.0.4") for _ in range(6)]
                envs = []
                for a in agents:
                    a.ensure_system_dependencies = mock.AsyncMock()
                    a.exec_as_agent = fake_exec
                    env = mock.Mock()

                    async def _up(src, dst, _uploads=uploads):
                        _uploads.append((Path(src), dst))

                    env.upload_file = _up
                    envs.append(env)
                await asyncio.gather(*(a.install(e) for a, e in zip(agents, envs)))
                return uploads, commands

            with mock.patch.dict(os.environ, {mod.CACHE_DIR_ENV: str(cache_dir)}, clear=False), \
                    mock.patch.object(mod, "_download_ref_tarball", side_effect=fake_download):
                old_umask = os.umask(0o077)
                try:
                    uploads, commands = asyncio.run(run_cached_concurrent())
                finally:
                    os.umask(old_umask)
                # Second wave reuses the on-disk cache with zero downloads.
                asyncio.run(run_cached_concurrent())

            self.assertEqual(downloads, 1)
            self.assertEqual(len(uploads), 12)
            self.assertEqual(uploads[0][1], mod.SANDBOX_BUNDLE_PATH)
            self.assertEqual(uploads[1][1], mod.SANDBOX_INSTALLER_PATH)
            # World-readable even when host umask is restrictive (0077) so non-root sandbox users can read uploads.
            bundle_path = cache_dir / "hermes-agent-v1.0.4.bundle"
            installer_path = cache_dir / "hermes-install-v1.0.4.sh"
            self.assertEqual(bundle_path.stat().st_mode & 0o777, 0o644)
            self.assertEqual(installer_path.stat().st_mode & 0o777, 0o644)
            for cmd in commands:
                self.assertIn(f"HERMES_REPO_URL={mod.SANDBOX_BUNDLE_PATH}", cmd)
                self.assertIn(f"bash {mod.SANDBOX_INSTALLER_PATH}", cmd)
                self.assertIn("--branch v1.0.4", cmd)
                self.assertNotIn("raw.githubusercontent.com", cmd)
                # Cleanup must not fail set -e when running as a non-root agent user.
                self.assertIn("2>/dev/null || true", cmd)
                # Verify cached command respects an existing sandbox --agent-env HERMES_REPO_URL.
                prefix = cmd.split(f"bash {mod.SANDBOX_INSTALLER_PATH}")[0]
                default_val = subprocess.check_output(
                    ["bash", "-c", prefix + 'printf "%s" "$HERMES_REPO_URL"'],
                    env={"PATH": os.environ.get("PATH", "")},
                    text=True,
                )
                self.assertEqual(default_val, mod.SANDBOX_BUNDLE_PATH)
                override_val = subprocess.check_output(
                    ["bash", "-c", prefix + 'printf "%s" "$HERMES_REPO_URL"'],
                    env={"PATH": os.environ.get("PATH", ""), "HERMES_REPO_URL": "https://mirror.example/hermes.git"},
                    text=True,
                )
                self.assertEqual(override_val, "https://mirror.example/hermes.git")

            # 2. The generated bundle clones cleanly with install.sh's exact flags (`--filter=blob:none --branch v1.0.4`)
            #    and preserves files matched by .gitignore inside the release tarball.
            clone_dir = Path(tmp) / "cloned"
            subprocess.run(
                ["git", "clone", "--filter=blob:none", "--branch", "v1.0.4", str(bundle_path), str(clone_dir)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            desc = subprocess.check_output(["git", "-C", str(clone_dir), "describe", "--tags"], text=True).strip()
            self.assertEqual(desc, "v1.0.4")
            self.assertEqual((clone_dir / "README.md").read_text(), "hermes\n")
            self.assertEqual((clone_dir / "generated.txt").read_text(), "kept-despite-gitignore\n")

            # 2b. Bundle creation disables background git gc/maintenance (large repos like hermes-agent
            #     have >30k files and otherwise spawn detached `git gc --auto` that races temp dir cleanup).
            git_calls = []
            real_run = mod.subprocess.run

            def spy_run(cmd, *args, **kwargs):
                git_calls.append(cmd)
                return real_run(cmd, *args, **kwargs)

            spy_tar = Path(tmp) / "spy.tar.gz"
            spy_tar.write_bytes(tarball_bytes)
            with mock.patch.object(mod.subprocess, "run", side_effect=spy_run):
                mod._build_bundle_from_tarball(
                    spy_tar, "v1.0.4", "tag", Path(tmp) / "spy.bundle", Path(tmp) / "spy.sh"
                )
            self.assertTrue(git_calls)
            for cmd in git_calls:
                self.assertEqual(cmd[:5], ["git", "-c", "gc.auto=0", "-c", "maintenance.auto=false"])

            # 3. Relative HERMES_CACHE_DIR works cleanly despite git running in a temporary extraction directory.
            rel_cache = Path("rel-hermes-cache")
            orig_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                with mock.patch.dict(os.environ, {mod.CACHE_DIR_ENV: str(rel_cache)}, clear=False), \
                        mock.patch.object(mod, "_download_ref_tarball", side_effect=fake_download):
                    rel_bundle, rel_installer = mod._prepare_cached_bundle_sync("v1.0.4")
            finally:
                os.chdir(orig_cwd)
            self.assertTrue(rel_bundle.is_absolute())
            self.assertTrue(mod._is_valid_bundle(rel_bundle))
            self.assertTrue(mod._is_valid_installer(rel_installer))

            # 4. Corrupted cached bundle is automatically redownloaded and replaced.
            bundle_path.write_bytes(b"corrupt")
            with mock.patch.dict(os.environ, {mod.CACHE_DIR_ENV: str(cache_dir)}, clear=False), \
                    mock.patch.object(mod, "_download_ref_tarball", side_effect=fake_download):
                rebuilt_bundle, _ = mod._prepare_cached_bundle_sync("v1.0.4")
            self.assertEqual(downloads, 3)
            self.assertTrue(mod._is_valid_bundle(rebuilt_bundle))

            # 5. Mutable branch refs use a process-scoped temp cache rather than persistent HERMES_CACHE_DIR.
            self.assertTrue(mod._is_immutable_ref("v1.0.4"))
            self.assertTrue(mod._is_immutable_ref("a" * 40))
            self.assertFalse(mod._is_immutable_ref("main"))
            with mock.patch.dict(os.environ, {mod.CACHE_DIR_ENV: str(cache_dir)}, clear=False):
                self.assertEqual(mod._cache_dir_for("v1.0.4"), cache_dir.resolve())
                self.assertNotEqual(mod._cache_dir_for("main"), cache_dir.resolve())

            # 6. Concurrent host-cache failures are negatively cached so waiting coroutines fall back immediately
            #    without repeating the failed download N times serially.
            fail_calls = 0
            fallback_cmds = []

            def failing_download(ref, dest):
                nonlocal fail_calls
                fail_calls += 1
                raise OSError("offline")

            async def run_concurrent_fallback():
                agents = [make_agent("v9.9.9") for _ in range(6)]
                for a in agents:
                    a.ensure_system_dependencies = mock.AsyncMock()

                    async def fake_exec(environment, command, timeout_sec=None):
                        fallback_cmds.append(command)

                    a.exec_as_agent = fake_exec
                await asyncio.gather(*(a.install(mock.Mock()) for a in agents))

            with mock.patch.dict(os.environ, {mod.CACHE_DIR_ENV: str(cache_dir)}, clear=False), \
                    mock.patch.object(mod, "_download_ref_tarball", side_effect=failing_download):
                asyncio.run(run_concurrent_fallback())
            self.assertEqual(fail_calls, 1)
            self.assertEqual(len(fallback_cmds), 6)
            for cmd in fallback_cmds:
                self.assertIn("raw.githubusercontent.com", cmd)
                self.assertNotIn("HERMES_REPO_URL=", cmd)

            # 7. Host HERMES_REPO_URL skips host tarball caching and forwards the URL into the sandbox.
            host_override_cmds = []

            async def run_host_override():
                agent = make_agent("v1.0.4")
                agent.ensure_system_dependencies = mock.AsyncMock()

                async def fake_exec(environment, command, timeout_sec=None):
                    host_override_cmds.append(command)

                agent.exec_as_agent = fake_exec
                await agent.install(mock.Mock())

            with mock.patch.dict(
                os.environ,
                {"HERMES_REPO_URL": "https://mirror.example/hermes$v1.git", mod.CACHE_DIR_ENV: str(cache_dir)},
                clear=False,
            ), mock.patch.object(mod, "_download_ref_tarball", side_effect=AssertionError("should not download")):
                asyncio.run(run_host_override())
            self.assertEqual(len(host_override_cmds), 1)
            self.assertIn("raw.githubusercontent.com", host_override_cmds[0])
            prefix = host_override_cmds[0].split('installer="$(mktemp)"')[0]
            forwarded = subprocess.check_output(
                ["bash", "-c", prefix + 'printf "%s" "$HERMES_REPO_URL"'],
                env={"PATH": os.environ.get("PATH", "")},
                text=True,
            )
            self.assertEqual(forwarded, "https://mirror.example/hermes$v1.git")

            # 8. Different default concurrency limits (cached vs uncached) keep distinct semaphores on the same loop.
            async def check_distinct_semaphores():
                loop = asyncio.get_running_loop()
                async with mod._install_slot(mod.DEFAULT_INSTALL_CONCURRENCY):
                    async with mod._install_slot(mod.DEFAULT_UNCACHED_INSTALL_CONCURRENCY):
                        sems = mod._INSTALL_SEMAPHORES[loop]
                        self.assertIn(mod.DEFAULT_INSTALL_CONCURRENCY, sems)
                        self.assertIn(mod.DEFAULT_UNCACHED_INSTALL_CONCURRENCY, sems)
                        self.assertIsNot(
                            sems[mod.DEFAULT_INSTALL_CONCURRENCY],
                            sems[mod.DEFAULT_UNCACHED_INSTALL_CONCURRENCY],
                        )

            with mock.patch.dict(os.environ, {mod.INSTALL_CONCURRENCY_ENV: ""}, clear=False):
                asyncio.run(check_distinct_semaphores())

            # 9. Slash-containing refs preserve '/' in GitHub archive URLs, '..' is rejected, and
            #    http.client.IncompleteRead is retried by _download_file.
            seen_urls = []

            def record_download(url, dest):
                seen_urls.append(url)
                dest.write_bytes(b"ok")

            with mock.patch.object(mod, "_download_file", side_effect=record_download):
                kind = mod._download_ref_tarball("release/v1.0", Path(tmp) / "slash.tar.gz")
            self.assertEqual(kind, "tag")
            self.assertEqual(
                seen_urls,
                [f"https://github.com/{mod.HERMES_REPO_SLUG}/archive/refs/tags/release/v1.0.tar.gz"],
            )
            for bad_ref in ("../evil", "a/../b", "/leading"):
                with self.assertRaises(ValueError):
                    mod._download_ref_tarball(bad_ref, Path(tmp) / "bad.tar.gz")

            attempts = 0

            class _FakeResp(io.BytesIO):
                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

            def flaky_urlopen(req, timeout=None):
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    raise http.client.IncompleteRead(b"partial")
                return _FakeResp(b"complete")

            dl_dest = Path(tmp) / "retried.bin"
            with mock.patch.object(mod.urllib.request, "urlopen", side_effect=flaky_urlopen), \
                    mock.patch.object(mod, "DOWNLOAD_RETRY_BACKOFF_SEC", 0.0):
                mod._download_file("https://example.invalid/file", dl_dest)
            self.assertEqual(attempts, 2)
            self.assertEqual(dl_dest.read_bytes(), b"complete")

    def test_other_agents_and_gold_runs_take_no_sampling(self):
        args = run.parse_args(
            ["--benchmark", "terminal_bench_2", "--model", "m", "--api-base-url", "https://x/v1", "--out-dir", "w",
             "--sandbox", "k8s", "--agent", "mini-swe-agent"]
        )
        self.assertEqual(run.agent_kwargs(args), [])
        for extra in (["--agent", "mini-swe-agent", "--temperature", "0.5"], ["--gold", "--temperature", "0.5"]):
            args = run.parse_args(["--benchmark", "terminal_bench_2", "--model", "m", "--api-base-url", "https://x/v1",
                                   "--out-dir", "w", "--sandbox", "k8s", *extra])
            with self.assertRaises(SystemExit):
                run.agent_kwargs(args)

    def test_invalid_sampling_value(self):
        with self.assertRaises(SystemExit):
            self._aks("--top-p", "7")

    def test_gold_on_docker(self):
        args = run.parse_args(["--benchmark", "terminal_bench_2", "--gold", "--out-dir", "w", "--sandbox", "docker"])
        cmd = run.harbor_command(args, "terminal_bench_2", Path("w/jobs"))
        self.assertIn("oracle", cmd)
        self.assertEqual(cmd[cmd.index("--env") + 1], run.DOCKER_ENVIRONMENT)
        self.assertNotIn("-m", cmd)

    def test_adapter_tasks_are_generated(self):
        def generate_all(cmd, check):  # the adapter writes one directory per task
            for i in range(10):
                Path(cmd[cmd.index("--output-dir") + 1], f"task-{i}").mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as w:
            args = run.parse_args(["--benchmark", "multi_swe_bench", "--gold", "--out-dir", w, "--sandbox", "docker", "--limit", "3"])
            with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(run.subprocess, "run", side_effect=generate_all) as sub, \
                    mock.patch.object(run, "download_dataset", return_value=Path("/hf/msb")) as download:
                cmd = run.harbor_command(args, "multi_swe_bench", Path(w, "jobs"))
            tasks = Path(w, "tasks", "multi-swe-bench")
            self.assertEqual(len(list(tasks.iterdir())), 3)  # a random subset of the 10
        download.assert_called_once_with("ByteDance-Seed/Multi-SWE-bench", run.BENCHMARKS["multi_swe_bench"]["hf_dataset"][1])
        generate = sub.call_args[0][0]
        self.assertEqual(generate[:2], ["uvx", "--from"])
        self.assertIn(f"@v{run.HARBOR_VERSION}#subdirectory=adapters/multi-swe-bench", generate[2])
        self.assertEqual(generate[-2:], ["--dataset-path", "/hf/msb"])  # all tasks; the limit prunes them
        self.assertEqual(cmd[cmd.index("-p") + 1], str(tasks))
        self.assertNotIn("-l", cmd)

    def test_keep_random_tasks(self):
        with tempfile.TemporaryDirectory() as w:
            for i in range(50):
                Path(w, f"t{i}").mkdir()
            run.keep_random_tasks(Path(w), 5)
            kept = sorted(p.name for p in Path(w).iterdir())
            self.assertEqual(len(kept), 5)
            self.assertNotEqual(kept, [f"t{i}" for i in range(5)])  # not the first five
            run.keep_random_tasks(Path(w), 100)  # a limit above the size keeps everything
            self.assertEqual(sorted(p.name for p in Path(w).iterdir()), kept)

    def test_fraction_limit_keeps_a_share_of_the_tasks(self):
        with tempfile.TemporaryDirectory() as w:
            for i in range(10):
                Path(w, f"t{i}").mkdir()
            run.keep_random_tasks(Path(w), 0.25)
            self.assertEqual(len(list(Path(w).iterdir())), 3)  # ceil(2.5)

    def test_limit_values(self):
        base = ["--benchmark", "terminal_bench_2", "--gold", "--out-dir", "w", "--sandbox", "docker"]
        self.assertEqual(run.parse_args(base + ["--limit", "3"]).limit, 3)
        self.assertEqual(run.parse_args(base + ["--limit", "0.5"]).limit, 0.5)
        for bad in (["--limit", "0"], ["--limit", "2.5"], ["--limit", "0.5", "--task", "x"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                run.parse_args(base + bad)

    def test_limit_without_task_runs_a_random_subset_of_a_local_copy(self):
        def download(cmd, check):
            for i in range(20):
                Path(cmd[cmd.index("-o") + 1], "terminal-bench", f"t{i}").mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as w:
            args = run.parse_args(["--benchmark", "terminal_bench_2", "--gold", "--out-dir", w, "--sandbox", "docker", "--limit", "4"])
            with mock.patch.object(run.subprocess, "run", side_effect=download):
                cmd = run.harbor_command(args, "terminal_bench_2", Path(w, "jobs"))
            tasks = Path(cmd[cmd.index("-p") + 1])
            self.assertEqual(len(list(tasks.iterdir())), 4)
        self.assertNotIn("-l", cmd)
        self.assertNotIn("-d", cmd)

    def test_patched_dataset_is_downloaded_and_run_locally(self):
        def download(cmd, check):  # harbor download --export: <out>/<dataset name>/<task>/
            Path(cmd[cmd.index("-o") + 1], "aider-polyglot").mkdir(parents=True)

        patch = mock.Mock()
        with tempfile.TemporaryDirectory() as w:
            args = run.parse_args(["--benchmark", "aider_polyglot", "--gold", "--out-dir", w, "--sandbox", "docker",
                                   "--task", "polyglot_rust_*"])
            with mock.patch.object(run.subprocess, "run", side_effect=download) as sub, \
                    mock.patch.dict(run.BENCHMARKS["aider_polyglot"], patch_tasks=patch):
                cmd = run.harbor_command(args, "aider_polyglot", Path(w, "jobs"))
        tasks = Path(w, "tasks", "aider_polyglot", "aider-polyglot")
        self.assertEqual(sub.call_args[0][0][1:3], ["download", "aider-polyglot@1.0"])
        self.assertIn("--overwrite", sub.call_args[0][0])
        patch.assert_called_once_with(tasks)
        self.assertEqual(cmd[cmd.index("-p") + 1], str(tasks))
        self.assertEqual(cmd[cmd.index("-i") + 1], "polyglot_rust_*")
        self.assertNotIn("-d", cmd)

    def test_swe_bench_agents_get_the_allowlist_unless_asked_for_public(self):
        def download(cmd, check):
            Path(cmd[cmd.index("-o") + 1], "swebench-verified").mkdir(parents=True)

        for name in ("swe_bench", "swe_bench_pro"):
            self.assertEqual(run.BENCHMARKS[name]["agent_allowlist"], "swe_bench")
        with tempfile.TemporaryDirectory() as w:
            args = run.parse_args(["--benchmark", "swe_bench", "--gold", "--out-dir", w, "--sandbox", "docker"])
            self.assertEqual(args.agent_network, "allowlist")
            self.assertEqual([p.__name__ for p in run.task_patches(args, "swe_bench")], ["patch_agent_egress"])
            with mock.patch.object(run.subprocess, "run", side_effect=download), \
                    mock.patch.object(run, "agent_egress_patch", return_value=mock.Mock(__name__="patch_agent_egress")) as make:
                cmd = run.harbor_command(args, "swe_bench", Path(w, "jobs"))
            egress = make.return_value
            make.assert_called_with("swe_bench")
            egress.assert_called_once_with(Path(w, "tasks", "swe_bench", "swebench-verified"))
            self.assertNotIn("-d", cmd)
            public = run.parse_args(["--benchmark", "swe_bench", "--gold", "--out-dir", w, "--sandbox", "docker",
                                     "--agent-network", "public"])
            self.assertEqual(run.task_patches(public, "swe_bench"), [])
            cmd = run.harbor_command(public, "swe_bench", Path(w, "jobs"))
            self.assertEqual(cmd[cmd.index("-d") + 1], "swebench-verified@1.0")
        # Other benchmarks keep their own policies.
        self.assertEqual(run.task_patches(args, "deep_swe"), [])

    def test_installed_adapter_is_used(self):
        with tempfile.TemporaryDirectory() as root:
            binary = Path(root, "multi-swe-bench", "bin", "multi-swe-bench")
            binary.parent.mkdir(parents=True)
            binary.touch()
            with mock.patch.dict(os.environ, {"HARBOR_ADAPTERS_ROOT": root, "EVAL_PREBUILT_ENV": "1"}, clear=True):
                self.assertEqual(run.adapter_command("multi-swe-bench"), [str(binary)])
                # A prebuilt image without it refuses to fetch it.
                with self.assertRaises(SystemExit):
                    run.adapter_command("other-adapter")

    def test_model_env(self):
        args = run.parse_args(["--benchmark", "swe_bench", "--model", "m", "--api-base-url", "https://x/v1", "--out-dir", "w",
                               "--sandbox", "docker"])
        with mock.patch.dict(os.environ, {"EVAL_MODEL_API_KEY": "k"}, clear=True), mock.patch.object(run.platform, "machine", return_value="arm64"):
            env = run.harbor_env(args)
        self.assertEqual((env["OPENAI_BASE_URL"], env["OPENAI_API_KEY"]), ("https://x/v1", "k"))
        self.assertEqual(env["DOCKER_DEFAULT_PLATFORM"], "linux/amd64")
        self.assertTrue(env["PYTHONPATH"].startswith(str(run.REPO_ROOT)))


class SummaryTest(unittest.TestCase):
    def test_unscored_trials_are_errors(self):
        with tempfile.TemporaryDirectory() as job:
            trials = {
                "a__1": {"task_name": "a", "trial_name": "a__1", "verifier_result": {"rewards": {"reward": 1.0}}},
                # The model ran out of time: a normal, scored trial.
                "b__1": {"task_name": "b", "trial_name": "b__1", "verifier_result": {"rewards": {"reward": 0.0}},
                         "exception_info": {"exception_type": "AgentTimeoutError"}, "agent_result": {"n_output_tokens": 9}},
                "c__1": {"task_name": "c", "trial_name": "c__1",
                         "exception_info": {"exception_type": "RuntimeError", "exception_message": "pod OOMKilled"}},
            }
            for name, trial in trials.items():
                Path(job, name).mkdir()
                Path(job, name, "result.json").write_text(json.dumps(trial))
            summary = run.summarize_job(Path(job))
        self.assertEqual((summary["mean_reward"], summary["n_trials"], summary["n_scored"]), (0.5, 3, 2))
        self.assertEqual(summary["evaluation_errors"], [{"task": "c", "trial": "c__1", "error": "RuntimeError: pod OOMKilled"}])
        self.assertEqual(summary["errors_by_type"], {"RuntimeError": 1})

    def test_which_unsolved_trials_count(self):
        def error(trial_dir, kind=None, message="", reward=0.0, tokens=None, agent="openhands-sdk", log=""):
            Path(trial_dir, "agent").mkdir(exist_ok=True)
            Path(trial_dir, "agent", "openhands_sdk.txt").write_text(log)
            trial = {"verifier_result": {"rewards": {"reward": reward}}, "agent_result": {"n_output_tokens": tokens},
                     "agent_info": {"name": agent},
                     "exception_info": {"exception_type": kind, "exception_message": message} if kind else None}
            return run.evaluation_error(trial, False, Path(trial_dir))

        crashed, timeout = "NonZeroAgentExitCodeError", "AgentTimeoutError"

        def failed(kind, attempt, will_retry):  # a line of its log, as LOG_JSON writes it
            message = (f"LLM request failed: exception_type={kind} status_code=408 attempt={attempt} "
                       f"max_attempts=5 retry_eligible=True will_retry={will_retry}")
            return json.dumps({"asctime": "2026-12-09 17:17:05,120", "levelname": "WARNING",
                               "filename": "retry_mixin.py", "lineno": 236, "message": message}) + "\n"

        timed_out = "litellm.exceptions.Timeout"
        server = "litellm.exceptions.InternalServerError"
        never_ends = failed(timed_out, 1, True) + failed(timed_out, 2, False)
        reply = "\nAgent Action ───────────────────────────────\n"  # what its console prints for each reply
        overflow = "This model's maximum context length is 32768 tokens"
        with tempfile.TemporaryDirectory() as d:
            # done, stuck or at its step limit: OpenHands exits 0, the reward is the model's
            self.assertIsNone(error(d))
            self.assertIsNone(error(d, log=failed(server, 1, True)))  # retried, then went on
            self.assertIsNone(error(d, crashed, reward=1.0))
            self.assertIsNone(error(d, timeout, tokens=9, log=failed(server, 1, True)))
            self.assertIsNone(error(d, timeout))  # a reply that never ended
            self.assertIsNone(error(d, crashed, f"command\nstdout: {overflow}\nstderr: "))
            self.assertIsNone(error(d, crashed, "command\nstdout: openhands.sdk.llm.exceptions.types.LLMContextWindowExceedError"))
            self.assertIsNone(error(d, "RuntimeError", "closing the sandbox failed"))
            # it gave up on a request: a reply that never ended is the model's, a failing server is not
            self.assertIsNone(error(d, crashed, log=never_ends))
            self.assertEqual(error(d, crashed, log=failed(server, 1, True) + never_ends), crashed)
            self.assertEqual(error(d, crashed, log=failed(server, 5, False)), crashed)
            self.assertEqual(error(d, crashed, log=failed(timed_out, 1, True)), crashed)  # then crashed otherwise
            self.assertEqual(error(d, crashed, "ConnectError"), crashed)
            self.assertEqual(error(d, timeout, log=failed(server, 1, True)), timeout)
            # only the requests since its last reply: a server error it got past is not why it stopped
            self.assertIsNone(error(d, crashed, log=failed(server, 1, True) + reply + never_ends))
            self.assertIsNone(error(d, timeout, log=failed(server, 1, True) + reply))
            self.assertEqual(error(d, timeout, log=reply + failed(server, 1, True)), timeout)
            # a context overflow found in its own log when Harbor's cut of the output (and its label) misses it
            too_long = failed("litellm.exceptions.ContextWindowExceededError", 1, False)
            self.assertIsNone(error(d, "NetworkConnectionError", "command\nstdout: ...\nstderr: ", log=reply + too_long))
            self.assertEqual(error(d, crashed, log=too_long + reply), crashed)  # one it got past is not why it stopped
            # a reply it could not run, or one without an action (cut off, empty), is a reply too
            for title in ("Agent Action (Not Executed) ───", "Message from Agent ───"):
                self.assertIsNone(error(d, crashed, log=failed(server, 1, True) + f"\n{title}\n" + never_ends), title)
            # what a command printed is not a record: the task's own words do not count
            self.assertEqual(error(d, crashed, log=f"{reply}grep: {overflow}\n"), crashed)
            # another agent's trial is not judged by an OpenHands log
            self.assertEqual(error(d, crashed, agent="mini-swe-agent", log=never_ends), crashed)
            self.assertEqual(error(d, timeout, agent="opencode"), timeout)  # no log to go by
            # The words in the task, not in what the agent printed.
            self.assertEqual(error(d, crashed, f"fix '{overflow}'\nstdout: killed\nstderr: "), crashed)

    def test_opencode_timeout_counts_unless_its_requests_were_failing(self):
        reply = json.dumps({"type": "step_finish", "timestamp": 1796680510000})  # 2026-12-07T21:55:10Z

        def failed(at, message="AI_APICallError: Bad gateway", small="false"):
            return (f'timestamp=2026-12-07T{at}.000Z level=ERROR run=a message="stream error" small={small} '
                    f'error.error="{message}"\n')

        noise = 'timestamp=2026-12-07T21:56:00.000Z level=ERROR run=a message="Failed to fetch models.dev"\n'
        with tempfile.TemporaryDirectory() as d:
            log = Path(d, "agent/opencode/xdg-data/opencode/log/opencode.log")
            log.parent.mkdir(parents=True)

            def error(lines, output=reply, tokens=9):
                log.write_text(noise + lines)
                Path(d, "agent/opencode.txt").write_text(output)
                trial = {"verifier_result": {"rewards": {"reward": 0.0}}, "agent_info": {"name": "opencode"},
                         "agent_result": {"n_output_tokens": tokens},
                         "exception_info": {"exception_type": "AgentTimeoutError"}}
                return run.evaluation_error(trial, False, Path(d))

            self.assertEqual(error(failed("21:55:30")), "AgentTimeoutError")
            self.assertEqual(error(failed("21:55:30"), output="", tokens=0), "AgentTimeoutError")
            self.assertIsNone(error(""))
            self.assertIsNone(error("", output="", tokens=0))  # a first reply that never ended
            self.assertIsNone(error(failed("21:55:00")))  # it got a reply after that
            self.assertIsNone(error(failed("21:55:30", "This model's maximum context length is 32768 tokens")))
            self.assertIsNone(error(failed("21:55:30", small="true")))

    def test_pi_exit_zero_api_error_is_unscored_unless_context_overflow_or_pass(self):
        def assistant_line(stop_reason, error_message=None):
            msg = {"role": "assistant", "content": [], "stopReason": stop_reason}
            if error_message is not None:
                msg["errorMessage"] = error_message
            return json.dumps({"type": "message", "message": msg}) + "\n"

        with tempfile.TemporaryDirectory() as d:
            sess = Path(d, "agent/pi/sessions/session.jsonl")
            sess.parent.mkdir(parents=True)

            def error(lines, reward=0.0):
                sess.write_text(lines)
                trial = {"verifier_result": {"rewards": {"reward": reward}}, "agent_info": {"name": "pi"}}
                return run.evaluation_error(trial, False, Path(d))

            self.assertEqual(error(assistant_line("error", "502 Bad Gateway")), "ApiError")
            self.assertEqual(error(assistant_line("toolUse") + assistant_line("error", "Connection error")), "ApiError")
            self.assertIsNone(error(assistant_line("error", "maximum context length is 32768 tokens")))
            self.assertIsNone(error(assistant_line("error", "Connection error"), reward=1.0))  # a pass always counts
            self.assertIsNone(error(assistant_line("error", "502") + assistant_line("stop")))  # recovered on a later turn
            self.assertIsNone(error(assistant_line("stop")))

    def test_codex_exit_zero_turn_failed_is_unscored_unless_context_overflow_or_pass(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d, "agent/codex.txt")
            log.parent.mkdir(parents=True)

            def error(events, reward=0.0):
                log.write_text("".join(json.dumps(e) + "\n" for e in events))
                trial = {"verifier_result": {"rewards": {"reward": reward}}, "agent_info": {"name": "codex"}}
                return run.evaluation_error(trial, False, Path(d))

            self.assertEqual(error([{"type": "turn.failed", "error": {"message": "502 Bad Gateway"}}]), "ApiError")
            self.assertEqual(error([{"type": "error", "message": "Connection refused"}]), "ApiError")
            self.assertIsNone(error([{"type": "turn.failed", "error": {"message": "maximum context length exceeded"}}]))
            self.assertIsNone(error([{"type": "turn.failed", "error": {"message": "502"}}], reward=1.0))
            self.assertIsNone(error([{"type": "error", "message": "502"}, {"type": "turn.completed"}]))
            self.assertIsNone(error([{"type": "turn.completed"}]))

    def test_hermes_exit_zero_without_session_is_unscored_unless_context_overflow_or_pass(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d, "agent/hermes.txt")
            sess = Path(d, "agent/hermes-session.jsonl")
            log.parent.mkdir(parents=True)

            def error(output, session_text=None, tokens=0, reward=0.0):
                log.write_text(output)
                if session_text is None:
                    sess.unlink(missing_ok=True)
                else:
                    sess.write_text(session_text)
                trial = {
                    "verifier_result": {"rewards": {"reward": reward}},
                    "agent_info": {"name": "hermes"},
                    "agent_result": {"n_output_tokens": tokens},
                }
                return run.evaluation_error(trial, False, Path(d))

            self.assertEqual(error("APIConnectionError: Connection refused\n"), "ApiError")
            self.assertEqual(error(""), "ApiError")
            self.assertIsNone(error("maximum context length is 32768 tokens\n"))
            self.assertIsNone(error("APIConnectionError\n", reward=1.0))
            self.assertIsNone(error("done\n", session_text='{"id":"1","messages":[]}\n'))
            self.assertIsNone(error("done\n", tokens=42))
            # Hermes exiting 1 on its repetition-loop guard is a model failure, not an infra error,
            # even when Harbor truncates the stop banner out of exception_message.
            rep_trial = {
                "verifier_result": {"rewards": {"reward": 0.0}},
                "agent_info": {"name": "hermes"},
                "exception_info": {
                    "exception_type": "NonZeroAgentExitCodeError",
                    "exception_message": "Command failed (exit 1): hermes ...\nstdout: ⚠️ **Response Stopped — Repetition Detected**",
                },
            }
            self.assertIsNone(run.evaluation_error(rep_trial, False, Path(d)))
            (Path(d) / "agent" / "hermes.txt").write_text("tool output\n⚠️ **Response Stopped — Repetition Detected**\n")
            trunc_trial = {
                "verifier_result": {"rewards": {"reward": 0.0}},
                "agent_info": {"name": "hermes"},
                "exception_info": {
                    "exception_type": "NonZeroAgentExitCodeError",
                    "exception_message": "Command failed (exit 1): hermes ...\nstdout: ... [13699 chars truncated] ...",
                },
            }
            self.assertIsNone(run.evaluation_error(trunc_trial, False, Path(d)))
            (Path(d) / "agent" / "hermes.txt").write_text("Traceback: ConnectionRefusedError\n")
            self.assertEqual(run.evaluation_error(trunc_trial, False, Path(d)), "NonZeroAgentExitCodeError")

    def test_pi_codex_and_hermes_timeout_counts_unless_server_was_failing(self):
        with tempfile.TemporaryDirectory() as d:
            # Pi: timeout with server error at last turn or unresolved auto_retry in pi.txt -> unscored;
            # clean timeout, recovered retry, or overflow -> scored.
            pi_sess = Path(d, "pi/agent/pi/sessions/session.jsonl")
            pi_out = Path(d, "pi/agent/pi.txt")
            pi_sess.parent.mkdir(parents=True)

            def pi_err(lines, output_events=None, reward=0.0):
                if lines is None:
                    pi_sess.unlink(missing_ok=True)
                else:
                    pi_sess.write_text(lines)
                if output_events is None:
                    pi_out.unlink(missing_ok=True)
                else:
                    pi_out.write_text("".join(json.dumps(e) + "\n" for e in output_events))
                trial = {
                    "verifier_result": {"rewards": {"reward": reward}},
                    "agent_info": {"name": "pi"},
                    "agent_result": {"n_output_tokens": 50},
                    "exception_info": {"exception_type": "AgentTimeoutError"},
                }
                return run.evaluation_error(trial, False, Path(d, "pi"))

            err_turn = json.dumps({"type": "message", "message": {"role": "assistant", "stopReason": "error", "errorMessage": "502 Bad Gateway"}}) + "\n"
            ok_turn = json.dumps({"type": "message", "message": {"role": "assistant", "stopReason": "toolUse"}}) + "\n"
            ovf_turn = json.dumps({"type": "message", "message": {"role": "assistant", "stopReason": "error", "errorMessage": "maximum context length exceeded"}}) + "\n"
            self.assertEqual(pi_err(ok_turn + err_turn), "AgentTimeoutError")
            self.assertIsNone(pi_err(ok_turn))
            self.assertIsNone(pi_err(err_turn + ok_turn))
            self.assertIsNone(pi_err(ovf_turn))
            self.assertIsNone(pi_err(err_turn, reward=1.0))
            self.assertEqual(pi_err(ok_turn, [{"type": "auto_retry_start", "errorMessage": "503 Service Unavailable"}]), "AgentTimeoutError")
            self.assertEqual(pi_err(None, [{"type": "auto_retry_start", "errorMessage": "502 Bad Gateway"}]), "AgentTimeoutError")
            self.assertEqual(pi_err(ok_turn, [{"type": "auto_retry_end", "success": False, "finalError": "503"}]), "AgentTimeoutError")
            self.assertIsNone(pi_err(ok_turn, [{"type": "auto_retry_start", "errorMessage": "503"}, {"type": "auto_retry_end", "success": True}]))
            self.assertIsNone(pi_err(ok_turn, [{"type": "auto_retry_start", "errorMessage": "503"}, {"type": "message_end", "message": {"role": "assistant", "stopReason": "toolUse"}}]))
            self.assertIsNone(pi_err(ok_turn, [{"type": "auto_retry_start", "errorMessage": "maximum context length exceeded"}]))

            # Codex: timeout with trailing error -> unscored; error recovered by non-error item.started/completed -> scored.
            codex_log = Path(d, "codex/agent/codex.txt")
            codex_log.parent.mkdir(parents=True)

            def codex_err(events, reward=0.0):
                codex_log.write_text("".join(json.dumps(e) + "\n" for e in events))
                trial = {
                    "verifier_result": {"rewards": {"reward": reward}},
                    "agent_info": {"name": "codex"},
                    "agent_result": {"n_output_tokens": 50},
                    "exception_info": {"exception_type": "AgentTimeoutError"},
                }
                return run.evaluation_error(trial, False, Path(d, "codex"))

            self.assertEqual(codex_err([{"type": "item.completed"}, {"type": "error", "message": "503 Service Unavailable"}]), "AgentTimeoutError")
            self.assertEqual(
                codex_err([{"type": "error", "message": "503 Service Unavailable"}, {"type": "item.completed", "item": {"type": "error", "message": "stream error"}}]),
                "AgentTimeoutError",
            )
            self.assertIsNone(codex_err([{"type": "error", "message": "503"}, {"type": "item.completed"}]))
            self.assertIsNone(codex_err([{"type": "error", "message": "Reconnecting... 1/5 (503)"}, {"type": "item.started", "item": {"type": "command_execution"}}]))
            self.assertIsNone(codex_err([{"type": "item.completed", "item": {"type": "error", "message": "Under-development features enabled"}}]))
            self.assertIsNone(codex_err([{"type": "item.completed"}]))
            self.assertIsNone(codex_err([{"type": "turn.failed", "error": {"message": "context_length_exceeded"}}]))
            self.assertIsNone(codex_err([{"type": "error", "message": "503"}], reward=1.0))

            # Hermes: trailing server error -> unscored; empty/buffered stdout, normal work, or model stops -> scored.
            hermes_log = Path(d, "hermes/agent/hermes.txt")
            hermes_log.parent.mkdir(parents=True)

            def hermes_err(output, reward=0.0):
                hermes_log.write_text(output)
                trial = {
                    "verifier_result": {"rewards": {"reward": reward}},
                    "agent_info": {"name": "hermes"},
                    "exception_info": {"exception_type": "AgentTimeoutError"},
                }
                return run.evaluation_error(trial, False, Path(d, "hermes"))

            self.assertEqual(hermes_err("working...\nAPIConnectionError: Connection refused\n"), "AgentTimeoutError")
            self.assertEqual(hermes_err("working...\nError code: 500 - {'error': 'EngineDeadError'}\n"), "AgentTimeoutError")
            self.assertEqual(hermes_err("working...\nHTTPStatusError: Server error '500 Internal Server Error'\n"), "AgentTimeoutError")
            self.assertEqual(hermes_err("working...\n503 Service Unavailable\n"), "AgentTimeoutError")
            self.assertEqual(hermes_err("working...\nhttpx.ConnectError: All connection attempts failed\n"), "AgentTimeoutError")
            self.assertEqual(hermes_err("working...\nError code: 504 - Gateway Timeout\n"), "AgentTimeoutError")
            self.assertIsNone(hermes_err(""))  # block-buffered stdout on kill does not prove server failure
            self.assertIsNone(hermes_err("diff --git a/foo.py b/foo.py\n+fix\n"))
            self.assertIsNone(hermes_err("working...\n⚠️ **Response Stopped — Repetition Detected**\n"))
            self.assertIsNone(hermes_err("working...\nmaximum context length is 131072\n"))
            self.assertIsNone(hermes_err("working...\nAPIConnectionError\n", reward=1.0))

    def test_unscored_trials_are_set_aside_for_a_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp, "job")
            for name, trial in {"a__1": {"verifier_result": {"rewards": {"reward": 0.0}}},
                                "b__1": {"exception_info": {"exception_type": "RuntimeError"}}}.items():
                (job / name).mkdir(parents=True)
                (job / name / "result.json").write_text(json.dumps(trial))
            moved = run.set_aside_errors(job, False, Path(tmp, "aside"))
            self.assertEqual(moved, [Path(tmp, "aside", "b__1")])
            self.assertEqual([p.name for p in job.iterdir()], ["a__1"])
            self.assertTrue((moved[0] / "result.json").exists())

    def test_named_metrics_without_reward(self):
        with tempfile.TemporaryDirectory() as job:
            for i, rate in enumerate((1.0, 0.5)):
                Path(job, f"t{i}").mkdir()
                Path(job, f"t{i}", "result.json").write_text(
                    json.dumps({"verifier_result": {"rewards": {"core_pass_rate": rate, "erosion": 0.25}}})
                )
            summary = run.summarize_job(Path(job))
        self.assertIsNone(summary["mean_reward"])
        self.assertEqual(summary["metrics"], {"core_pass_rate": 0.75, "erosion": 0.25})

    def test_missing_reward_file(self):
        """An evaluation error by default; a 0 for a benchmark that says a missing reward is one."""
        with tempfile.TemporaryDirectory() as job:
            trials = {
                "a__1": {"task_name": "a", "trial_name": "a__1", "verifier_result": {"rewards": {"reward": 1.0}}},
                "b__1": {"task_name": "b", "trial_name": "b__1",
                         "exception_info": {"exception_type": "RewardFileNotFoundError", "exception_message": "x"}},
                "c__1": {"task_name": "c", "trial_name": "c__1",
                         "exception_info": {"exception_type": "RuntimeError", "exception_message": "pod OOMKilled"}},
            }
            for name, trial in trials.items():
                Path(job, name).mkdir()
                Path(job, name, "result.json").write_text(json.dumps(trial))
            default = run.summarize_job(Path(job))
            zero = run.summarize_job(Path(job), missing_reward_is_zero=True)
        self.assertEqual((default["mean_reward"], default["n_scored"], len(default["evaluation_errors"])), (1.0, 1, 2))
        self.assertEqual((zero["mean_reward"], zero["n_scored"], len(zero["evaluation_errors"])), (0.5, 2, 1))
        self.assertEqual(zero["no_reward_file"], [{"task": "b", "trial": "b__1"}])
        self.assertTrue(run.BENCHMARKS["aider_polyglot"]["missing_reward_is_zero"])

    def test_summarize_job_records_scored_agent_timeouts(self):
        with tempfile.TemporaryDirectory() as job:
            trials = {
                "a__1": {
                    "task_name": "a", "trial_name": "a__1",
                    "agent_info": {"name": "codex"},
                    "verifier_result": {"rewards": {"reward": 1.0}},
                },
                "b__1": {
                    "task_name": "b", "trial_name": "b__1",
                    "agent_info": {"name": "codex"},
                    "verifier_result": {"rewards": {"reward": 0.0}},
                    "exception_info": {"exception_type": "AgentTimeoutError", "exception_message": "timed out after 3000s"},
                },
                "c__1": {
                    "task_name": "c", "trial_name": "c__1",
                    "agent_info": {"name": "codex"},
                    "verifier_result": {"rewards": {"reward": 0.0}},
                    "exception_info": {"exception_type": "AgentTimeoutError", "exception_message": "timed out after 3000s"},
                },
            }
            for name, trial in trials.items():
                Path(job, name, "agent").mkdir(parents=True)
                Path(job, name, "result.json").write_text(json.dumps(trial))
            # b__1 worked normally until timeout (scored); c__1 ended with a server 503 (evaluation_error).
            Path(job, "b__1", "agent", "codex.txt").write_text(json.dumps({"type": "item.completed"}) + "\n")
            Path(job, "c__1", "agent", "codex.txt").write_text(json.dumps({"type": "error", "message": "503"}) + "\n")
            summary = run.summarize_job(Path(job))
        self.assertEqual(summary["n_scored"], 2)
        self.assertEqual(len(summary["evaluation_errors"]), 1)
        self.assertEqual(summary["agent_timeouts"], [{"task": "b", "trial": "b__1"}])
        # Omitted when no scored trial hit AgentTimeoutError.
        with tempfile.TemporaryDirectory() as clean_job:
            Path(clean_job, "a__1").mkdir()
            Path(clean_job, "a__1", "result.json").write_text(json.dumps({
                "task_name": "a", "trial_name": "a__1", "verifier_result": {"rewards": {"reward": 1.0}},
            }))
            self.assertNotIn("agent_timeouts", run.summarize_job(Path(clean_job)))

    def test_pass_at_k_uses_harbor_ks_over_scored_trials(self):
        # Without --pass-at-k, take the k keys Harbor reported in job/result.json, but recompute
        # over scored trials so evaluation_errors (no reward or infra failure) are excluded like mean_reward.
        with tempfile.TemporaryDirectory() as job:
            trials = [
                ("a", {"verifier_result": {"rewards": {"reward": 1.0}}}),
                ("a", {"verifier_result": {"rewards": {"reward": 1.0}}}),
                ("a", {"verifier_result": {"rewards": {"reward": 1.0}}}),
                ("b", {"exception_info": {"exception_type": "RuntimeError"}}),
                ("b", {"verifier_result": {"rewards": {"reward": 0.0}},
                       "exception_info": {"exception_type": "ApiError", "exception_message": "503"}}),
                ("b", {"exception_info": {"exception_type": "RuntimeError"}}),
            ]
            for i, (task, data) in enumerate(trials):
                Path(job, f"t{i}").mkdir()
                Path(job, f"t{i}", "result.json").write_text(json.dumps({"task_name": task, **data}))
            # Harbor's own job/result.json counted task b's errors as 0 (0.5).
            Path(job, "result.json").write_text(
                json.dumps({"stats": {"evals": {"terminus-2__tb": {"pass_at_k": {"2": 0.5, "3": 0.5}}}}})
            )
            summary = run.summarize_job(Path(job))
        self.assertEqual(summary["mean_reward"], 1.0)
        self.assertEqual(summary["pass_at_k"], {"2": 1.0, "3": 1.0})

    def test_multi_swe_bench_and_deep_swe_have_agent_names_like_swe_bench(self):
        for name in ("multi_swe_bench", "deep_swe"):
            for agent in ("openhands", "opencode", "pi"):
                self.assertEqual(run.BENCHMARKS[f"{name}_{agent}"], run.BENCHMARKS[name], (name, agent))

    def test_pass_at_k_picks_the_k_and_excludes_evaluation_errors(self):
        # Task a: 1 of 4 scored attempts solved (pass@2=0.5, pass@3=0.75, pass@4=1.0).
        # Task b: 3 scored failures + 1 unscored trial (RewardFileNotFoundError).
        with tempfile.TemporaryDirectory() as job:
            trials = [
                ("a", {"verifier_result": {"rewards": {"reward": 1}}}),
                ("a", {"verifier_result": {"rewards": {"reward": 0}}}),
                ("a", {"verifier_result": {"rewards": {"reward": 0}}}),
                ("a", {"verifier_result": {"rewards": {"reward": 0}}}),
                ("b", {"verifier_result": {"rewards": {"reward": 0}}}),
                ("b", {"verifier_result": {"rewards": {"reward": 0}}}),
                ("b", {"verifier_result": {"rewards": {"reward": 0}}}),
                ("b", {"exception_info": {"exception_type": "RewardFileNotFoundError"}}),
            ]
            for number, (task, data) in enumerate(trials):
                Path(job, f"t{number}").mkdir()
                Path(job, f"t{number}", "result.json").write_text(json.dumps({"task_name": task, **data}))
            # Works even without job/result.json (e.g. an interrupted run with --pass-at-k).
            default = run.summarize_job(Path(job), ks=[2, 3, 4, 5])
            zero = run.summarize_job(Path(job), missing_reward_is_zero=True, ks=[2, 3, 4, 5])
        # Default: b has only 3 scored attempts, so b is included in pass@2/3 and dropped from pass@4; no task has 5.
        self.assertEqual(default["pass_at_k"], {"2": 0.25, "3": 0.375, "4": 1.0})
        # missing_reward_is_zero: b's RewardFileNotFoundError scores 0, so b has 4 scored attempts -> pass@4=0.5.
        self.assertEqual(zero["pass_at_k"], {"2": 0.25, "3": 0.375, "4": 0.5})
        # Non-binary rewards produce no pass_at_k.
        with tempfile.TemporaryDirectory() as cont_job:
            for i in range(2):
                Path(cont_job, f"t{i}").mkdir()
                Path(cont_job, f"t{i}", "result.json").write_text(
                    json.dumps({"task_name": "a", "verifier_result": {"rewards": {"reward": 0.5}}})
                )
            self.assertNotIn("pass_at_k", run.summarize_job(Path(cont_job), ks=[2]))
        self.assertEqual(run.parse_args(["--benchmark", "swe_bench", "--gold", "--out-dir", "o", "--sandbox", "docker",
                                         "--attempts", "4", "--pass-at-k", "2,3"]).pass_at_k, [2, 3])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            run.parse_args(["--benchmark", "swe_bench", "--gold", "--out-dir", "o", "--sandbox", "docker", "--pass-at-k", "3"])


class TaskPatchesTest(unittest.TestCase):
    CPP_BUILD = 'if cmake .. && make; then\n    run\nelse\n        echo "CMake build failed"\n        exit 1\nfi\n'

    def make_task(self, root, name, test_sh, files=None):
        tests = Path(root, name, "tests")
        tests.mkdir(parents=True)
        (tests / "test.sh").write_text(test_sh)
        for rel, text in (files or {}).items():
            Path(tests, rel).parent.mkdir(parents=True, exist_ok=True)
            Path(tests, rel).write_text(text)
        return tests

    def test_swe_bench_agent_phase_is_restricted_to_package_indexes(self):
        import tomllib

        from scripts.common.agent_egress import allowed_hosts

        hosts = allowed_hosts("swe_bench")
        published = (
            '[metadata]\nauthor_name = "unknown"\n\n[verifier]\ntimeout_sec = 3000\n\n'
            "[agent]\n# Set to same as verifier\ntimeout_sec = 3000\n\n"
            "[environment]\nbuild_timeout_sec = 1800.0\ncpus = 1\nmemory = '4G'\n"
        )
        with tempfile.TemporaryDirectory() as d:
            toml = Path(d, "django__django-11099", "task.toml")
            toml.parent.mkdir()
            toml.write_text(published)
            task_patches.agent_egress_patch("swe_bench")(Path(d))
            config = tomllib.loads(toml.read_text())
            self.assertEqual(config["agent"]["network_mode"], "allowlist")
            self.assertEqual(config["agent"]["allowed_hosts"], list(hosts))
            self.assertEqual(config["agent"]["timeout_sec"], 3000)
            # Setup and the verifier keep the published (public) policy.
            self.assertNotIn("network_mode", config["environment"])
            self.assertNotIn("network_mode", config["verifier"])
            if importlib.util.find_spec("harbor") is not None:
                from harbor.models.task.config import NetworkMode, TaskConfig

                policy = TaskConfig.model_validate(config).agent.explicit_phase_policy()
                self.assertEqual(policy.network_mode, NetworkMode.ALLOWLIST)
            # A task that already sets a policy is not overridden blindly.
            with self.assertRaises(ValueError):
                task_patches.agent_egress_patch("swe_bench")(Path(d))
        self.assertNotIn("github.com", hosts)
        self.assertNotIn("proxy.golang.org", hosts)
        self.assertFalse(any("*" in host for host in hosts))  # k8s NetworkPolicies too
        with self.assertRaises(KeyError):
            allowed_hosts("no_such_list")

    def test_aider_polyglot_runs_every_test(self):
        with tempfile.TemporaryDirectory() as d:
            rust = self.make_task(d, "polyglot_rust_bowling", "    cargo test --verbose\nelse\n")
            cpp = self.make_task(d, "polyglot_cpp_queen-attack", self.CPP_BUILD)
            js = self.make_task(d, "polyglot_javascript_grep", "npm test\n", {
                "grep.spec.js": "test('a', f);\nxtest('b', f);\nxit('c', f);\ntest.skip('slow', f);\n"})
            java = self.make_task(d, "polyglot_java_forth", "gradle test\n", {"src/test/java/T.java": (
                'import org.junit.jupiter.api.Disabled;\n@Disabled("Remove to run test")\n@Disabled("Remove to run")\n'
                "@Disabled\n@Test\n")})
            go = self.make_task(d, "polyglot_go_bowling", "go test\n")
            macros = self.make_task(d, "polyglot_rust_macros", "    cargo test --verbose\nelse\n")
            task_patches.patch_aider_polyglot(Path(d))
            self.assertIn("cargo test --verbose -- --include-ignored\n", (rust / "test.sh").read_text())
            self.assertEqual((cpp / "test.sh").read_text(), self.CPP_BUILD.replace(
                "cmake ..", "cmake -DEXERCISM_RUN_ALL_TESTS=1 ..").replace("exit 1", "false"))
            self.assertEqual((js / "grep.spec.js").read_text(), "test('a', f);\ntest('b', f);\nit('c', f);\ntest.skip('slow', f);\n")
            self.assertEqual((java / "src/test/java/T.java").read_text(), "import org.junit.jupiter.api.Disabled;\n\n\n\n@Test\n")
            self.assertEqual((go / "test.sh").read_text(), "go test\n")
            self.assertIn("--include-ignored --skip compile_fails_\n", (macros / "test.sh").read_text())

    def test_changed_dataset_fails_loudly(self):
        with tempfile.TemporaryDirectory() as d:
            self.make_task(d, "polyglot_rust_bowling", "cargo test --release\n")
            with self.assertRaisesRegex(ValueError, "found it 0 times"):
                task_patches.patch_aider_polyglot(Path(d))


class MainTest(unittest.TestCase):
    def test_stopped_run_keeps_finished_scores(self):
        """SIGTERM mid-run: summary.json has the benchmarks so far, the current one interrupted."""
        import signal
        import threading

        def fake_command(args, name, jobs_dir):
            trial = jobs_dir / name / "t1"
            trial.mkdir(parents=True, exist_ok=True)
            (trial / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": 1.0}}}))
            return ["sleep", "0" if name == "swe_bench" else "30"]

        with tempfile.TemporaryDirectory() as d, mock.patch.object(run, "harbor_command", fake_command):
            timer = threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGTERM))
            timer.start()
            try:
                code = run.main(["--benchmark", "swe_bench,terminal_bench_2,deep_swe", "--gold", "--out-dir", d,
                                 "--sandbox", "docker"])
            finally:
                timer.cancel()
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
            summary = json.loads((Path(d) / "summary.json").read_text())["benchmarks"]
        self.assertEqual(code, 128 + signal.SIGTERM)
        self.assertEqual(list(summary), ["swe_bench", "terminal_bench_2"])
        self.assertNotIn("interrupted", summary["swe_bench"])
        self.assertTrue(summary["terminal_bench_2"]["interrupted"])
        self.assertEqual(summary["terminal_bench_2"]["mean_reward"], 1.0)


class RerunTest(unittest.TestCase):
    """A run into the same work dir redoes the unscored trials, if Harbor takes the job."""

    def run_again(self, new_trial):
        with tempfile.TemporaryDirectory() as d:
            job = Path(d, "jobs", "swe_bench")
            (job / "a__1").mkdir(parents=True)
            (job / "a__1" / "result.json").write_text(json.dumps({"exception_info": {"exception_type": "RuntimeError"}}))

            def harbor(*args):
                if new_trial:
                    (job / "a__2").mkdir()
                    (job / "a__2" / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": 1}}}))
                return 0 if new_trial else 1

            with mock.patch.object(run, "harbor_command", return_value=["harbor"]), mock.patch.object(
                run, "harbor_env", return_value={}
            ), mock.patch.object(run.subprocess, "Popen"), mock.patch.object(run, "wait_for_harbor", harbor):
                run.main(["--benchmark", "swe_bench", "--gold", "--out-dir", d, "--sandbox", "docker"])
            summary = json.loads(Path(d, "summary.json").read_text())["benchmarks"]["swe_bench"]
            return sorted(p.name for p in job.iterdir()), len(summary["evaluation_errors"])

    def test_rerun(self):
        self.assertEqual(self.run_again(new_trial=True), (["a__2"], 0))

    def test_refused_job_keeps_the_unscored_trials(self):
        self.assertEqual(self.run_again(new_trial=False), (["a__1"], 1))

    def test_auto_retries_unscored_trials_until_clean_or_stalled(self):
        # Pass 0: 1 scored + 2 errors; Retry 1: 1 fixed, 1 still errored; Retry 2: last error fixed -> exits 0.
        with tempfile.TemporaryDirectory() as d:
            job = Path(d) / "jobs" / "swe_bench"
            calls = 0

            def harbor(_proc, _stopped):
                nonlocal calls
                calls += 1
                if calls == 1:
                    for name, payload in (
                        ("ok__1", {"verifier_result": {"rewards": {"reward": 1.0}}}),
                        ("bad1__1", {"exception_info": {"exception_type": "SandboxApiException"}}),
                        ("bad2__1", {"exception_info": {"exception_type": "SandboxApiException"}}),
                    ):
                        (job / name).mkdir(parents=True, exist_ok=True)
                        (job / name / "result.json").write_text(json.dumps(payload))
                    return 1
                if calls == 2:
                    (job / "bad1__2").mkdir(parents=True, exist_ok=True)
                    (job / "bad1__2" / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": 0.0}}}))
                    (job / "bad2__2").mkdir(parents=True, exist_ok=True)
                    (job / "bad2__2" / "result.json").write_text(json.dumps({"exception_info": {"exception_type": "SandboxApiException"}}))
                    return 1
                (job / "bad2__3").mkdir(parents=True, exist_ok=True)
                (job / "bad2__3" / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": 1.0}}}))
                return 0

            with mock.patch.object(run, "harbor_command", return_value=["harbor"]), mock.patch.object(
                run, "harbor_env", return_value={}
            ), mock.patch.object(run.subprocess, "Popen"), mock.patch.object(
                run, "wait_for_harbor", harbor
            ), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = run.main(["--benchmark", "swe_bench", "--gold", "--out-dir", d, "--sandbox", "docker"])
            summary = json.loads(Path(d, "summary.json").read_text())["benchmarks"]["swe_bench"]
            self.assertEqual(rc, 0)
            self.assertEqual(calls, 3)
            self.assertEqual(summary["n_scored"], 3)
            self.assertEqual(summary["evaluation_errors"], [])
            self.assertNotIn("harbor_exit_code", summary)

        # Stops early when error count does not decrease (deterministic failures do not waste extra passes).
        with tempfile.TemporaryDirectory() as d:
            job = Path(d) / "jobs" / "swe_bench"
            calls = 0

            def harbor_stalled(_proc, _stopped):
                nonlocal calls
                calls += 1
                if calls == 1:
                    (job / "ok__1").mkdir(parents=True, exist_ok=True)
                    (job / "ok__1" / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": 1.0}}}))
                (job / f"bad__{calls}").mkdir(parents=True, exist_ok=True)
                (job / f"bad__{calls}" / "result.json").write_text(
                    json.dumps({"exception_info": {"exception_type": "NonZeroAgentExitCodeError"}})
                )
                return 1

            with mock.patch.object(run, "harbor_command", return_value=["harbor"]), mock.patch.object(
                run, "harbor_env", return_value={}
            ), mock.patch.object(run.subprocess, "Popen"), mock.patch.object(
                run, "wait_for_harbor", harbor_stalled
            ), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = run.main(["--benchmark", "swe_bench", "--gold", "--out-dir", d, "--sandbox", "docker", "--retry-errors", "3"])
            self.assertEqual(rc, 1)
            self.assertEqual(calls, 2)  # initial + 1 retry saw 1 -> 1 and stopped

        # --retry-errors 0 disables automatic retries; 0 scored trials never retry even with default retries.
        for extra_flags, with_scored in ((["--retry-errors", "0"], True), ([], False)):
            with tempfile.TemporaryDirectory() as d:
                job = Path(d) / "jobs" / "swe_bench"
                calls = 0

                def harbor_once(_proc, _stopped):
                    nonlocal calls
                    calls += 1
                    if with_scored:
                        (job / "ok__1").mkdir(parents=True, exist_ok=True)
                        (job / "ok__1" / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": 1.0}}}))
                    (job / "bad__1").mkdir(parents=True, exist_ok=True)
                    (job / "bad__1" / "result.json").write_text(json.dumps({"exception_info": {"exception_type": "SandboxApiException"}}))
                    return 1

                with mock.patch.object(run, "harbor_command", return_value=["harbor"]), mock.patch.object(
                    run, "harbor_env", return_value={}
                ), mock.patch.object(run.subprocess, "Popen"), mock.patch.object(
                    run, "wait_for_harbor", harbor_once
                ), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    rc = run.main(["--benchmark", "swe_bench", "--gold", "--out-dir", d, "--sandbox", "docker", *extra_flags])
                self.assertEqual(rc, 1)
                self.assertEqual(calls, 1)

    def test_auto_retry_edge_cases(self):
        import signal

        # Negative --retry-errors is rejected.
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run.parse_args(["--benchmark", "swe_bench", "--gold", "--out-dir", "w", "--sandbox", "docker", "--retry-errors", "-1"])

        # A refused manual rerun (starts 0 new trials) restores the unscored trials and stops after 1 call,
        # even when earlier scored trials are present.
        with tempfile.TemporaryDirectory() as d:
            job = Path(d) / "jobs" / "swe_bench"
            for name, payload in (
                ("ok__1", {"verifier_result": {"rewards": {"reward": 1.0}}}),
                ("bad__1", {"exception_info": {"exception_type": "SandboxApiException"}}),
            ):
                (job / name).mkdir(parents=True, exist_ok=True)
                (job / name / "result.json").write_text(json.dumps(payload))
            calls = 0

            def harbor_refused(_proc, _stopped):
                nonlocal calls
                calls += 1
                return 1

            with mock.patch.object(run, "harbor_command", return_value=["harbor"]), mock.patch.object(
                run, "harbor_env", return_value={}
            ), mock.patch.object(run.subprocess, "Popen"), mock.patch.object(
                run, "wait_for_harbor", harbor_refused
            ), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = run.main(["--benchmark", "swe_bench", "--gold", "--out-dir", d, "--sandbox", "docker"])
            self.assertEqual(rc, 1)
            self.assertEqual(calls, 1)
            self.assertEqual(sorted(p.name for p in job.iterdir()), ["bad__1", "ok__1"])

        # OpenSandbox cleans leftover sandboxes between retries (and once at the end); SIGTERM during that
        # inter-pass cleanup stops without spawning another Harbor pass or cleaning up twice.
        with tempfile.TemporaryDirectory() as d:
            job = Path(d) / "jobs" / "swe_bench"
            calls = 0

            def harbor_recovers(_proc, _stopped):
                nonlocal calls
                calls += 1
                if calls == 1:
                    (job / "ok__1").mkdir(parents=True, exist_ok=True)
                    (job / "ok__1" / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": 1.0}}}))
                    (job / "bad__1").mkdir(parents=True, exist_ok=True)
                    (job / "bad__1" / "result.json").write_text(json.dumps({"exception_info": {"exception_type": "SandboxApiException"}}))
                    return 1
                (job / "bad__2").mkdir(parents=True, exist_ok=True)
                (job / "bad__2" / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": 1.0}}}))
                return 0

            with (
                mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k"}),
                mock.patch.object(run, "harbor_command", return_value=["harbor"]),
                mock.patch.object(run.subprocess, "Popen"),
                mock.patch.object(run, "wait_for_harbor", harbor_recovers),
                mock.patch.object(run, "delete_leftover_sandboxes") as delete,
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                rc = run.main(["--benchmark", "swe_bench", "--gold", "--out-dir", d, "--sandbox", "opensandbox"])
            self.assertEqual(rc, 0)
            self.assertEqual(calls, 2)
            self.assertEqual(delete.call_count, 2)  # once before retry 1, once at the end

        with tempfile.TemporaryDirectory() as d:
            job = Path(d) / "jobs" / "swe_bench"
            calls = 0

            def harbor_first_pass(_proc, _stopped):
                nonlocal calls
                calls += 1
                (job / "ok__1").mkdir(parents=True, exist_ok=True)
                (job / "ok__1" / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": 1.0}}}))
                (job / "bad__1").mkdir(parents=True, exist_ok=True)
                (job / "bad__1" / "result.json").write_text(json.dumps({"exception_info": {"exception_type": "SandboxApiException"}}))
                return 1

            def sigterm_during_cleanup(_env):
                os.kill(os.getpid(), signal.SIGTERM)

            try:
                with (
                    mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k"}),
                    mock.patch.object(run, "harbor_command", return_value=["harbor"]),
                    mock.patch.object(run.subprocess, "Popen"),
                    mock.patch.object(run, "wait_for_harbor", harbor_first_pass),
                    mock.patch.object(run, "delete_leftover_sandboxes", side_effect=sigterm_during_cleanup) as delete,
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    rc = run.main(["--benchmark", "swe_bench", "--gold", "--out-dir", d, "--sandbox", "opensandbox"])
            finally:
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
            self.assertEqual(rc, 128 + signal.SIGTERM)
            self.assertEqual(calls, 1)
            self.assertEqual(delete.call_count, 1)
            self.assertEqual(sorted(p.name for p in job.iterdir()), ["bad__1", "ok__1"])


class StopTest(unittest.TestCase):
    def test_a_harbor_that_ignores_sigterm_is_killed_and_sandboxes_are_deleted(self):
        import signal
        import threading

        def fake_command(args, name, jobs_dir):
            return ["bash", "-c", "trap '' TERM; exec sleep 30"]

        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k"}),
            mock.patch.object(run, "harbor_command", fake_command),
            mock.patch.object(run, "HARBOR_STOP_SECONDS", 0.5),
            mock.patch.object(run, "delete_leftover_sandboxes") as delete,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            timer = threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGTERM))
            timer.start()
            try:
                code = run.main(["--benchmark", "swe_bench", "--gold", "--out-dir", d, "--sandbox", "opensandbox"])
            finally:
                timer.cancel()
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
        self.assertEqual(code, 128 + signal.SIGTERM)
        delete.assert_called_once()


@unittest.skipUnless(HAS_OPENSANDBOX, "needs Harbor's venv")
class DeleteRunSandboxesTest(unittest.TestCase):
    def test_a_failed_delete_does_not_stop_the_others(self):
        import asyncio
        import types

        killed = []

        class Manager:
            async def list_sandbox_infos(self, sandbox_filter):
                infos = [types.SimpleNamespace(id=i, status=types.SimpleNamespace(state="Running")) for i in range(3)]
                return types.SimpleNamespace(sandbox_infos=infos, pagination=types.SimpleNamespace(has_next_page=False))

            async def kill_sandbox(self, sandbox_id):
                if sandbox_id == 0:
                    raise RuntimeError("already gone")
                await asyncio.sleep(0.05)
                killed.append(sandbox_id)

            async def close(self):
                pass

        with mock.patch("opensandbox.manager.SandboxManager.create", mock.AsyncMock(return_value=Manager())):
            with self.assertRaisesRegex(RuntimeError, "1 of 3"):
                asyncio.run(osb_env.delete_run_sandboxes("label", "server.example", "k"))
        self.assertEqual(sorted(killed), [1, 2])


class RunSandboxesTest(unittest.TestCase):
    def test_a_second_run_cannot_take_a_folder_in_use(self):
        with tempfile.TemporaryDirectory() as d:
            with run_sandboxes.lock(Path(d)):
                with self.assertRaisesRegex(SystemExit, "another run is using"):
                    run_sandboxes.lock(Path(d))
            run_sandboxes.lock(Path(d)).close()

    @unittest.skipUnless(HAS_OPENSANDBOX, "needs Harbor's venv")
    def test_recorded_runs_are_deleted_and_a_failed_one_stays_recorded(self):
        deleted = []

        async def delete(label, server, api_key):
            if label == "harbor-b":
                raise RuntimeError("server down")
            deleted.append((label, server, api_key))
            return 2

        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch("scripts.common.opensandbox_sandbox.delete_run_sandboxes", delete),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            for label in ("harbor-a", "harbor-b"):
                run_sandboxes.record(Path(d), label, "server.example")
            self.assertFalse(run_sandboxes.delete_recorded(Path(d), "k"))
            self.assertEqual((Path(d) / run_sandboxes.LABELS_FILE).read_text(), "harbor-b server.example\n")
        self.assertEqual(deleted, [("harbor-a", "server.example", "k")])


class FakeEnvironment:
    """The parts of a Harbor environment the Dockerfile replay uses; records its commands."""

    instances: list = []

    def __init__(self, environment_dir, name="task", session_id="s", trial_paths=None, config=None, logger=None,
                 docker_image=None, fail=None):
        from harbor.models.task.config import EnvironmentConfig

        self.environment_dir = environment_dir
        self.environment_name = name
        self.session_id = session_id
        self.trial_paths = trial_paths
        self.logger = logger
        self.task_env_config = config or EnvironmentConfig(docker_image=docker_image)
        self.fail = fail
        self.calls, self.uploads, self.events = [], {}, []
        FakeEnvironment.instances.append(self)

    async def start(self, force_build):
        self.events.append("start")

    async def stop(self, delete):
        self.events.append("stop")

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        from harbor.environments.base import ExecResult

        self.calls.append({"command": command, "cwd": cwd, "user": user})
        if command == replay._READ_ENV:
            return ExecResult(stdout="PATH=/usr/bin\0HOME=/root\0", stderr="", return_code=0)
        if self.fail and self.fail in command:
            return ExecResult(stdout="", stderr="boom", return_code=1)
        return ExecResult(stdout="", stderr="", return_code=0)

    async def upload_file(self, source_path, target_path):
        self.uploads[target_path] = Path(source_path).read_bytes()

    async def download_file(self, source_path, target_path):
        Path(target_path).write_bytes(b"packed:" + source_path.encode())


@unittest.skipUnless(HAS_HARBOR, "harbor not installed (requirements/harbor-runtime.lock)")
class DockerfileReplayTest(unittest.TestCase):
    def setUp(self):
        FakeEnvironment.instances = []

    def test_substitute(self):
        env = {"HOME": "/root", "EMPTY": ""}
        self.assertEqual(replay.substitute("$HOME/x:${HOME}/y", env), "/root/x:/root/y")
        self.assertEqual(replay.substitute("${EMPTY:-d} ${HOME:+set} ${NOPE:+set}", env), "d set ")
        self.assertEqual(replay.substitute("\\$HOME", env), "$HOME")

    def test_parse_assignments(self):
        self.assertEqual(
            replay.parse_assignments('A=1 B="two words" C=$A/x', {}), {"A": "1", "B": "two words", "C": "1/x"}
        )
        self.assertEqual(replay.parse_assignments("PATH /opt/bin:$PATH", {"PATH": "/bin"}), {"PATH": "/opt/bin:/bin"})

    def test_dockerfile_stages(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "Dockerfile")
            path.write_text("ARG V=1\nFROM debian AS fetch\nRUN true\nFROM busybox:$V\nCOPY --from=fetch /x /x\n")
            stages = replay.dockerfile_stages(path)
            self.assertEqual([s["name"] for s in stages], ["fetch", None])
            # Each stage sees the ARGs declared before the first FROM.
            self.assertEqual([s["instruction"] for s in stages[1]["steps"]], ["ARG", "FROM", "COPY"])
            path.write_text("FROM debian AS base\nRUN true\nFROM base\nRUN true\n")
            with self.assertRaisesRegex(RuntimeError, "earlier stage"):
                replay.dockerfile_stages(path)
            path.write_text("# comment\nFROM swebench/x:latest\nWORKDIR /testbed\nRUN mkdir -p /logs\n")
            (stage,) = replay.dockerfile_stages(path)
            self.assertEqual([s["instruction"] for s in stage["steps"]], ["FROM", "WORKDIR", "RUN"])

    def test_copies_into(self):
        self.assertFalse(replay.copies_into("/opt/python", 1))
        for dest, n in (("/opt/", 1), ("/opt", 2), (".", 1), ("/", 1)):
            self.assertTrue(replay.copies_into(dest, n), dest)

    def test_wrappers_run(self):
        # in_dir/as_user produce plain sh commands: run one here.
        with tempfile.TemporaryDirectory() as d:
            argv = replay.in_dir(replay.as_user(["sh", "-c", 'printf "%s %s" "$X" "$(pwd)"'], None), d, {"X": "a b"})
            out = subprocess.run(argv, capture_output=True, text=True, check=True).stdout
        self.assertIn(out, {f"a b {d}", f"a b {os.path.realpath(d)}"})  # pwd may resolve symlinks (macOS /var)
        self.assertIn("runuser -u", replay.as_user(["true"], "agent")[2])

    def test_pack_tree(self):
        import tarfile

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "usr/local/app").mkdir(parents=True)
            (root / "usr/local/app/run.sh").write_text("x")
            (root / "usr/local/app/sub").mkdir()
            os.symlink("run.sh", root / "usr/local/app/link")
            data = replay.pack_tree(root, "/usr/local/app")
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            members = {m.name: m for m in archive.getmembers()}
        # Existing directories (/usr, /usr/local, the destination) keep their owner and mode.
        self.assertEqual(sorted(members), ["usr/local/app/link", "usr/local/app/run.sh", "usr/local/app/sub"])
        self.assertTrue(members["usr/local/app/link"].issym())
        self.assertEqual({(m.uid, m.gid, m.uname) for m in members.values()}, {(0, 0, "root")})

    def write_task(self, root, dockerfile, **files):
        environment = root / "environment"
        environment.mkdir()
        (environment / "Dockerfile").write_text(dockerfile)
        for name, content in files.items():
            (environment / name).write_text(content)
        return environment

    def test_replay(self):
        import tarfile

        with tempfile.TemporaryDirectory() as d:
            environment = self.write_task(
                Path(d),
                "ARG BASE=debian\nFROM $BASE:12\nARG V=3\nENV TOOL=/opt/tool PATH=/opt/tool/bin:$PATH\n"
                "WORKDIR /testbed\nCOPY setup.sh ./\nRUN ./setup.sh $V\nUSER agent\nRUN whoami\nCMD bash\n",
                **{"setup.sh": "echo hi"},
            )
            env = FakeEnvironment(environment)
            plan = replay.DockerfileReplay(env, force_build=False)
            self.assertEqual(plan.image, "debian:12")
            self.assertEqual(asyncio.run(plan.export_stages()), {})
            image = asyncio.run(plan.replay({}))
        self.assertEqual(image.env, {"TOOL": "/opt/tool", "PATH": "/opt/tool/bin:/usr/bin"})
        self.assertEqual((image.workdir, image.user), ("/testbed", "agent"))
        self.assertEqual({call["user"] for call in env.calls}, {"root"})
        commands = [call["command"] for call in env.calls]
        self.assertIn("mkdir -p /testbed", commands[1])
        self.assertIn("tar xzf /.sandbox-replay-", commands[2])
        setup, whoami = commands[3], commands[4]
        self.assertIn("cd /testbed", setup)
        self.assertIn("V=3", setup)
        self.assertNotIn("BASE=", setup)  # an ARG before FROM is only seen by FROM
        self.assertIn("./setup.sh $V", setup)
        self.assertIn("runuser -u", whoami)
        ((remote, data),) = env.uploads.items()
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            self.assertEqual(archive.getnames(), ["testbed/setup.sh"])

    def test_replay_copy_dot_context(self):
        import tarfile

        with tempfile.TemporaryDirectory() as d:
            environment = self.write_task(
                Path(d),
                "FROM ubuntu:24.04\nCOPY . /tests/\nCOPY ./ /other/\nCOPY /test_outputs.py /single/\n",
                **{"test_outputs.py": "assert True\n"},
            )
            (environment / "sub").mkdir()
            (environment / "sub" / "helper.py").write_text("x = 1\n")
            env = FakeEnvironment(environment)
            plan = replay.DockerfileReplay(env, force_build=False)
            asyncio.run(plan.replay({}))
        uploaded = []
        for data in env.uploads.values():
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                uploaded.append(sorted(archive.getnames()))
        self.assertEqual(len(uploaded), 3)
        self.assertIn("tests/test_outputs.py", uploaded[0])
        self.assertIn("tests/sub/helper.py", uploaded[0])
        self.assertIn("other/test_outputs.py", uploaded[1])
        self.assertIn("other/sub/helper.py", uploaded[1])
        self.assertEqual(uploaded[2], ["single/test_outputs.py"])

    def test_replay_failure_names_the_step(self):
        with tempfile.TemporaryDirectory() as d:
            env = FakeEnvironment(self.write_task(Path(d), "FROM debian\nRUN false\n"), fail="false")
            plan = replay.DockerfileReplay(env, force_build=False)
            with self.assertRaisesRegex(RuntimeError, "RUN false failed .exit 1.: boom"):
                asyncio.run(plan.replay({}))

    def test_multi_stage_replay(self):
        with tempfile.TemporaryDirectory() as d:
            environment = self.write_task(
                Path(d),
                "FROM debian AS fetch\nWORKDIR /src\nRUN fetch python\n"
                "FROM swebench/x:1\nCOPY --from=fetch python /opt/python\nCOPY --from=busybox:1 /bin/busybox /bin/\n",
            )
            env = FakeEnvironment(environment)
            plan = replay.DockerfileReplay(env, force_build=False)
            self.assertEqual(plan.image, "swebench/x:1")
            exports = asyncio.run(plan.export_stages())
            self.assertEqual(sorted(exports), [1, 2])
            stages = [e for e in FakeEnvironment.instances if e is not env]
            # One sandbox per source, each from its image, started and deleted.
            self.assertEqual([s.task_env_config.docker_image for s in stages], ["debian", "busybox:1"])
            self.assertTrue(all(s.events == ["start", "stop"] for s in stages))
            fetch = [call["command"] for call in stages[0].calls]
            self.assertTrue(any("cd /src" in c and "fetch python" in c for c in fetch))
            # A single source to a path lands under the destination's name.
            self.assertTrue(any("cp -a /src/python" in c and "/opt/python" not in c and "/python" in c for c in fetch))
            asyncio.run(plan.replay(exports))
        unpack = [call["command"] for call in env.calls if "tar xzf" in call["command"]]
        self.assertTrue(any("-C /opt" in c for c in unpack), unpack)
        self.assertTrue(any("-C /bin" in c for c in unpack), unpack)

    def test_prebuilt_image_has_nothing_to_replay(self):
        with tempfile.TemporaryDirectory() as d:
            environment = self.write_task(Path(d), "FROM debian\nRUN true\n")
            env = FakeEnvironment(environment, docker_image="repo/image:1")
            self.assertEqual(replay.DockerfileReplay(env, force_build=False).stages, [])
            self.assertEqual(replay.DockerfileReplay(env, force_build=False).image, "repo/image:1")
            self.assertEqual(len(replay.DockerfileReplay(env, force_build=True).stages), 1)

    def test_network_policy(self):
        from harbor.models.task.config import NetworkMode, NetworkPolicy

        deny = k8s_env.network_policy_manifest("p", "pod-1", NetworkPolicy(network_mode=NetworkMode.NO_NETWORK), "r1")
        self.assertEqual(deny["spec"]["podSelector"], {"matchLabels": {"sandbox-pod": "pod-1"}})
        self.assertEqual(deny["metadata"]["labels"]["sandbox-run"], "r1")
        self.assertEqual(deny["spec"]["egress"], [])
        allow = k8s_env.network_policy_manifest(
            "p", "pod-1", NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["10.0.0.0/8"]), "r1"
        )
        self.assertEqual(allow["spec"]["egress"][1], {"to": [{"ipBlock": {"cidr": "10.0.0.0/8"}}]})


class OpenSandboxRunTest(unittest.TestCase):
    ARGS = ["--benchmark", "terminal_bench_2", "--gold", "--out-dir", "w", "--sandbox", "opensandbox"]

    def test_needs_an_api_key(self):
        with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": ""}), self.assertRaises(SystemExit):
            run.parse_args(self.ARGS)

    def test_command_and_env(self):
        with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k"}):
            os.environ.pop("OPENSANDBOX_DOMAIN", None)
            args = run.parse_args(self.ARGS)
            first, second = run.harbor_env(args), run.harbor_env(args)
        self.assertIn(run.OPENSANDBOX_ENVIRONMENT, run.harbor_command(args, "terminal_bench_2", Path("w/jobs")))
        self.assertEqual(first["OPENSANDBOX_DOMAIN"], run.OPENSANDBOX_KATA_DOMAIN)
        self.assertNotEqual(first["OPENSANDBOX_RUN_LABEL"], second["OPENSANDBOX_RUN_LABEL"])
        # A label the caller set (one per run of theirs, e.g. evals-svc's) is kept.
        with mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k", "OPENSANDBOX_RUN_LABEL": "evals-svc-1"}):
            self.assertEqual(run.harbor_env(run.parse_args(self.ARGS))["OPENSANDBOX_RUN_LABEL"], "evals-svc-1")

    def test_summary_records_the_endpoint_and_leftovers_are_deleted(self):
        def fake_command(args, name, jobs_dir):
            trial = jobs_dir / name / "t1"
            trial.mkdir(parents=True)
            (trial / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": 1.0}}}))
            return ["true"]

        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k", "OPENSANDBOX_DOMAIN": "server.example"}),
            mock.patch.object(run, "harbor_command", fake_command),
            mock.patch.object(run, "delete_leftover_sandboxes") as delete,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            work_dir = ["--out-dir", d]
            code = run.main([*self.ARGS, *work_dir])
            summary = json.loads((Path(d) / "summary.json").read_text())
        self.assertEqual(code, 0)
        self.assertEqual(summary["sandbox_endpoint"], "server.example")
        delete.assert_called_once()


@unittest.skipUnless(HAS_OPENSANDBOX, "needs Harbor's venv")
class KataSandboxEnvironmentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "environment").mkdir()
        patcher = mock.patch.dict(os.environ, {osb_env.RUN_LABEL_ENV: "run-1"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def environment(self, network_policy=None, docker_image="repo/image:1"):
        from harbor.models.task.config import EnvironmentConfig
        from harbor.models.trial.paths import TrialPaths

        return osb_env.KataSandboxEnvironment(
            self.root / "environment",
            "task",
            "session",
            TrialPaths(self.root / "trial"),
            EnvironmentConfig(docker_image=docker_image),
            network_policy=network_policy,
        )

    def test_storage_request_is_added_to_the_create_next_to_the_limits(self):
        create = mock.AsyncMock()
        with mock.patch.object(osb_env.Sandbox, "create", classmethod(lambda cls, *a, **k: create(*a, **k))):
            with mock.patch.dict(os.environ, {osb_env.STORAGE_REQUEST_ENV: "500M"}):
                asyncio.run(osb_env.SecureSandbox.create("image", resource={"cpu": "1", "memory": "4096Mi"}, metadata={}))
        kwargs = create.call_args.kwargs
        self.assertEqual(kwargs["resource_requests"], {"cpu": "1", "memory": "4096Mi", "ephemeral-storage": "500M"})
        self.assertEqual(kwargs["resource"], {"cpu": "1", "memory": "4096Mi"})

    def test_cpu_request_overrides_only_the_request_and_keeps_the_limit(self):
        create = mock.AsyncMock()
        with mock.patch.object(osb_env.Sandbox, "create", classmethod(lambda cls, *a, **k: create(*a, **k))):
            with mock.patch.dict(os.environ, {osb_env.CPU_REQUEST_ENV: "500m", osb_env.STORAGE_REQUEST_ENV: "500M"}):
                asyncio.run(osb_env.SecureSandbox.create("image", resource={"cpu": "1", "memory": "4096Mi"}, metadata={}))
        kwargs = create.call_args.kwargs
        self.assertEqual(kwargs["resource_requests"], {"cpu": "500m", "memory": "4096Mi", "ephemeral-storage": "500M"})
        self.assertEqual(kwargs["resource"], {"cpu": "1", "memory": "4096Mi"})

        create.reset_mock()
        with mock.patch.object(osb_env.Sandbox, "create", classmethod(lambda cls, *a, **k: create(*a, **k))):
            with mock.patch.dict(os.environ, {osb_env.CPU_REQUEST_ENV: "500m"}):
                os.environ.pop(osb_env.STORAGE_REQUEST_ENV, None)
                asyncio.run(osb_env.SecureSandbox.create("image", resource={"cpu": "1", "memory": "4096Mi"}, metadata={}))
        kwargs = create.call_args.kwargs
        self.assertEqual(kwargs["resource_requests"], {"cpu": "500m", "memory": "4096Mi"})
        self.assertEqual(kwargs["resource"], {"cpu": "1", "memory": "4096Mi"})

    def test_docker_hub_images_come_from_the_mirror(self):
        for image, mirrored in (
            ("swebench/sweb.eval.x86_64.a_1776_a-1:latest", "m/hub/swebench/sweb.eval.x86_64.a_1776_a-1:latest"),
            ("ubuntu:24.04", "m/hub/library/ubuntu:24.04"),
            ("docker.io/library/debian@sha256:ab", "m/hub/library/debian@sha256:ab"),
            ("docker.io/debian", "m/hub/library/debian"),
            ("ghcr.io/org/image:1", "ghcr.io/org/image:1"),
            ("localhost:5000/image", "localhost:5000/image"),
        ):
            self.assertEqual(osb_env.mirrored_image(image, "m/hub"), mirrored)
        env = self.environment()
        env._image_ref = "repo/image:1"
        self.assertEqual(env._resolve_image_spec({}), "repo/image:1")
        with mock.patch.dict(os.environ, {osb_env.DOCKER_HUB_MIRROR_ENV: "m/hub"}):
            self.assertEqual(env._resolve_image_spec({}), "m/hub/repo/image:1")

    def test_copied_images_come_from_our_registry_by_digest(self):
        copies = json.loads(osb_env.IMAGE_COPIES_FILE.read_text())
        self.assertEqual(len(copies), 2401)  # 500 SWE-bench Verified + 89 TB2 + 66 TB4 + 1632 Multi-SWE + 113 DeepSWE + debian helper
        self.assertTrue(all(re.fullmatch("sha256:[0-9a-f]{64}", digest) for digest in copies.values()))
        untagged_repo, untagged_digest = next((k, v) for k, v in copies.items() if ":" not in k)
        tagged_ref, tagged_digest = next((k, v) for k, v in copies.items() if k.startswith("alexgshaw/"))
        tagged_repo = tagged_ref.split(":", 1)[0]
        tb4_ref, tb4_digest = next((k, v) for k, v in copies.items() if k.startswith("harborframework/"))
        tb4_repo = tb4_ref.split("@", 1)[0].split(":", 1)[0]
        deepswe_ref, deepswe_digest = next((k, v) for k, v in copies.items() if k.startswith("public.ecr.aws/"))
        deepswe_repo = deepswe_ref.rsplit(":", 1)[0]
        debian_digest = copies["library/debian:bookworm-slim"]
        env = self.environment()
        with mock.patch.dict(os.environ, {osb_env.IMAGE_COPIES_ENV: "r/eval", osb_env.DOCKER_HUB_MIRROR_ENV: "m/hub"}):
            for image in (f"{untagged_repo}:latest", f"docker.io/{untagged_repo}:latest", untagged_repo):
                env._image_ref = image
                self.assertEqual(env._resolve_image_spec({}), f"r/eval/{untagged_repo}@{untagged_digest}")
            env._image_ref = f"{untagged_repo}:other"
            self.assertEqual(env._resolve_image_spec({}), f"m/hub/{untagged_repo}:other")
            for image in (tagged_ref, f"docker.io/{tagged_ref}"):
                env._image_ref = image
                self.assertEqual(env._resolve_image_spec({}), f"r/eval/{tagged_repo}@{tagged_digest}")
            env._image_ref = f"{tagged_repo}:other"
            self.assertEqual(env._resolve_image_spec({}), f"m/hub/{tagged_repo}:other")
            for image in (tb4_ref, f"docker.io/{tb4_ref}"):
                env._image_ref = image
                self.assertEqual(env._resolve_image_spec({}), f"r/eval/{tb4_repo}@{tb4_digest}")
            tb4_other = tb4_ref.rsplit("@", 1)[0] + "@sha256:" + "0" * 64
            env._image_ref = tb4_other
            self.assertEqual(env._resolve_image_spec({}), f"m/hub/{tb4_other}")
            env._image_ref = deepswe_ref
            self.assertEqual(env._resolve_image_spec({}), f"r/eval/{deepswe_repo}@{deepswe_digest}")
            env._image_ref = f"{deepswe_repo}:other"
            self.assertEqual(env._resolve_image_spec({}), f"{deepswe_repo}:other")
            for image in ("debian:bookworm-slim", "docker.io/debian:bookworm-slim", "library/debian:bookworm-slim"):
                env._image_ref = image
                self.assertEqual(env._resolve_image_spec({}), f"r/eval/library/debian@{debian_digest}")
            env._image_ref = "ghcr.io/org/image:1"
            self.assertEqual(env._resolve_image_spec({}), "ghcr.io/org/image:1")

    def built_policy(self, **policy):
        from harbor.models.task.config import NetworkPolicy

        env = self.environment(NetworkPolicy(**policy))
        return env._build_network_policy(env._load_opensandbox()).model_dump(by_alias=True, exclude_none=True)

    def test_every_mode_sends_an_explicit_policy(self):
        from harbor.models.task.config import NetworkMode

        self.assertEqual(self.built_policy(), {"defaultAction": "allow", "egress": []})
        self.assertEqual(self.built_policy(network_mode=NetworkMode.NO_NETWORK), {"defaultAction": "deny", "egress": []})
        allow = self.built_policy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["pypi.org", "*.pythonhosted.org", "10.0.0.0/8"])
        self.assertEqual(allow["defaultAction"], "deny")
        self.assertEqual(
            [(rule["action"], rule["target"]) for rule in allow["egress"]],
            [("allow", "pypi.org"), ("allow", "*.pythonhosted.org"), ("allow", "10.0.0.0/8")],
        )

    def test_connection_and_run_label(self):
        env = self.environment()
        self.assertFalse(env._use_server_proxy)
        self.assertEqual(env._metadata, {"sandbox-run": "run-1", "created-by": getpass.getuser()})
        self.assertEqual(env._health_check_poll_interval_sec, 10)

    def test_sandboxes_are_created_with_secure_access(self):
        from opensandbox import Sandbox

        sdk = self.environment()._load_opensandbox()
        with mock.patch.object(Sandbox, "create", mock.AsyncMock()) as create:
            asyncio.run(sdk["Sandbox"].create("image:1", timeout=None))
        self.assertTrue(create.await_args.kwargs["secure_access"])

    def test_a_failed_create_deletes_its_sandbox(self):
        from opensandbox import Sandbox
        from opensandbox.config import ConnectionConfig

        sdk = self.environment()._load_opensandbox()
        metadata = {"sandbox-run": "run-1", "session_id": "task__abc"}
        config = ConnectionConfig(domain="server.example", api_key="k")
        for failing_delete in (None, RuntimeError("server down")):
            with (
                mock.patch.object(Sandbox, "create", mock.AsyncMock(side_effect=TimeoutError("create"))),
                mock.patch.object(osb_env, "delete_run_sandboxes", mock.AsyncMock(side_effect=failing_delete)) as delete,
            ):
                # The create's own error is raised, whether or not the delete worked.
                with self.assertRaisesRegex(TimeoutError, "create"):
                    asyncio.run(sdk["Sandbox"].create("image:1", metadata=metadata, connection_config=config))
            delete.assert_awaited_once_with("run-1", "server.example", "k", {"session_id": "task__abc"})

    def test_dockerfile_only_task(self):
        from harbor.models.task.config import NetworkMode, NetworkPolicy

        with self.assertRaisesRegex(FileNotFoundError, "prebuilt image"):
            self.environment(docker_image=None)
        (self.root / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\nRUN true\n")
        env = self.environment(docker_image=None)
        with mock.patch.object(osb_env.OpenSandboxEnvironment, "start", mock.AsyncMock()) as start, \
                mock.patch.object(env, "exec", mock.AsyncMock(return_value=mock.Mock(return_code=0))) as exec_, \
                mock.patch.object(osb_env.DockerfileReplay, "replay", mock.AsyncMock(return_value=osb_env.ImageConfig())):
            asyncio.run(env.start(force_build=False))
        start.assert_awaited_once()
        root_cmds = [call.args[0] for call in exec_.await_args_list if call.kwargs.get("user") == "root"]
        self.assertTrue(any("overcommit_memory" in cmd for cmd in root_cmds), root_cmds)
        self.assertTrue(any("archive.debian.org" in cmd for cmd in root_cmds), root_cmds)
        self.assertEqual(env._resolve_image_spec({}), "ubuntu:24.04")
        self.assertEqual(env._build_network_policy({}).default_action, "allow")
        # The replay installs packages: a restricted task is created public and restricted after it.
        restricted = self.environment(NetworkPolicy(network_mode=NetworkMode.NO_NETWORK), docker_image=None)
        with mock.patch.object(osb_env.OpenSandboxEnvironment, "start", mock.AsyncMock()), \
                mock.patch.object(restricted, "exec", mock.AsyncMock(return_value=mock.Mock(return_code=0))), \
                mock.patch.object(restricted, "_apply_network_policy", mock.AsyncMock()) as apply, \
                mock.patch.object(osb_env.DockerfileReplay, "replay", mock.AsyncMock(return_value=osb_env.ImageConfig())):
            asyncio.run(restricted.start(force_build=False))
            self.assertEqual(restricted._build_network_policy({}).default_action, "allow")
        apply.assert_awaited_once_with(NetworkPolicy(network_mode=NetworkMode.NO_NETWORK))
        # A prebuilt image is created with the task's policy and needs no change.
        prebuilt = self.environment(NetworkPolicy(network_mode=NetworkMode.NO_NETWORK))
        with mock.patch.object(osb_env.OpenSandboxEnvironment, "start", mock.AsyncMock()), \
                mock.patch.object(prebuilt, "exec", mock.AsyncMock(return_value=mock.Mock(return_code=0))), \
                mock.patch.object(prebuilt, "_apply_network_policy", mock.AsyncMock()) as apply:
            asyncio.run(prebuilt.start(force_build=False))
        self.assertEqual(prebuilt._build_network_policy({}).default_action, "deny")
        apply.assert_not_awaited()

    def policy_switch(self, read_back):
        import httpx
        from harbor.models.task.config import NetworkMode, NetworkPolicy
        from opensandbox.config import ConnectionConfig
        from opensandbox.models.sandboxes import SandboxEndpoint

        requests = []

        def handler(request):
            requests.append(request)
            return httpx.Response(200, json={"status": "ok"})

        config = ConnectionConfig(domain="d", api_key="k", protocol="https", use_server_proxy=False, transport=httpx.MockTransport(handler))
        env = self.environment()
        env._sandbox = mock.Mock(
            id="s1",
            connection_config=config,
            get_endpoint=mock.AsyncMock(return_value=SandboxEndpoint(endpoint="gateway", headers={"X-Access": "t"})),
            get_egress_policy=mock.AsyncMock(return_value=read_back),
        )
        policy = NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["pypi.org"])
        return env, policy, requests

    def test_network_policy_is_replaced_and_read_back(self):
        from harbor.models.task.config import NetworkMode, NetworkPolicy

        allow_pypi = osb_env.sandbox_network_policy(NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["pypi.org"]))
        env, policy, requests = self.policy_switch(allow_pypi)
        self.assertTrue(env.capabilities.dynamic_network_policy)
        asyncio.run(env._apply_network_policy(policy))
        (request,) = requests
        self.assertEqual((request.method, str(request.url)), ("PUT", "https://gateway/policy"))
        self.assertEqual(json.loads(request.content), {"defaultAction": "deny", "egress": [{"action": "allow", "target": "pypi.org"}]})
        # The endpoint's access header (secure_access) goes with it; the server's API key stays with the server.
        self.assertEqual((request.headers["X-Access"], request.headers.get("OPEN-SANDBOX-API-KEY")), ("t", None))

    def test_network_policy_that_did_not_take_effect_fails(self):
        from harbor.models.task.config import NetworkPolicy

        env, policy, _ = self.policy_switch(osb_env.sandbox_network_policy(NetworkPolicy()))
        with self.assertRaisesRegex(RuntimeError, "egress policy is"):
            asyncio.run(env._apply_network_policy(policy))

    def test_exec_uses_the_replayed_image_config(self):
        from opensandbox.models.execd import Execution, ExecutionComplete, OutputMessage

        env = self.environment()
        env._image = osb_env.ImageConfig(env={"PATH": "/opt/bin:/usr/bin"}, workdir="/testbed", user="agent")
        env._image_uid = 1000
        env._image_home = "/home/agent"
        done = Execution(complete=ExecutionComplete(timestamp=1, execution_time_in_millis=1), exit_code=0)
        env._sandbox = mock.Mock(id="s1", commands=mock.Mock(run=mock.AsyncMock(return_value=done)))
        asyncio.run(env.exec("true"))
        opts = env._sandbox.commands.run.await_args.kwargs["opts"]
        self.assertEqual(
            (opts.working_directory, opts.uid, opts.envs["PATH"], opts.envs["HOME"]),
            ("/testbed", 1000, "/opt/bin:/usr/bin", "/home/agent"),
        )
        asyncio.run(env.exec("true", cwd="/", user="root"))
        opts = env._sandbox.commands.run.await_args.kwargs["opts"]
        self.assertEqual((opts.working_directory, opts.uid, opts.envs["HOME"]), ("/", 0, "/root"))
        # Explicit env overrides the resolved user's HOME.
        asyncio.run(env.exec("true", env={"HOME": "/custom"}))
        opts = env._sandbox.commands.run.await_args.kwargs["opts"]
        self.assertEqual(opts.envs["HOME"], "/custom")
        # Non-root username passed directly to exec() resolves uid + HOME once and caches it.
        passwd_done = Execution(complete=ExecutionComplete(timestamp=1, execution_time_in_millis=1), exit_code=0)
        passwd_done.logs.stdout.append(OutputMessage(text="worker:x:1001:1001::/home/worker:/bin/sh", timestamp=1))
        env._sandbox.commands.run = mock.AsyncMock(side_effect=[passwd_done, done, done])
        asyncio.run(env.exec("true", user="worker"))
        asyncio.run(env.exec("true", user="worker:worker"))
        self.assertEqual(env._sandbox.commands.run.await_count, 3)
        opts = env._sandbox.commands.run.await_args.kwargs["opts"]
        self.assertEqual((opts.uid, opts.envs["HOME"]), (1001, "/home/worker"))
        # Numeric UID without a passwd entry falls back to HOME=/.
        env._sandbox.commands.run = mock.AsyncMock(side_effect=[done, done])
        asyncio.run(env.exec("true", user=12345))
        opts = env._sandbox.commands.run.await_args.kwargs["opts"]
        self.assertEqual((opts.uid, opts.envs["HOME"]), (12345, "/"))

    def run_exec(self, execution):
        env = self.environment()
        env._sandbox = mock.Mock(id="s1", commands=mock.Mock(run=mock.AsyncMock(return_value=execution)))
        return asyncio.run(env.exec("true"))

    def test_exec_result(self):
        from opensandbox.models.execd import Execution, ExecutionComplete, ExecutionError, OutputMessage

        done = Execution(complete=ExecutionComplete(timestamp=1, execution_time_in_millis=1), exit_code=3)
        done.logs.stdout.append(OutputMessage(text="out", timestamp=1))
        result = self.run_exec(done)
        self.assertEqual((result.return_code, result.stdout), (3, "out\n"))
        failed = Execution(error=ExecutionError(name="e", value="killed", timestamp=1))
        self.assertEqual(self.run_exec(failed).return_code, 1)

    def test_output_lines_are_joined(self):
        from opensandbox.models.execd import OutputMessage

        # As the server streams `printf 'a\nb\n\nc'`: a line per message, an empty line as "\n".
        messages = [OutputMessage(text=text, timestamp=1) for text in ("a", "b", "\n", "c")]
        self.assertEqual(osb_env.joined_lines(messages), "a\nb\n\nc\n")
        self.assertEqual(osb_env.joined_lines([]), "")

    def test_exec_without_a_result_is_not_a_success(self):
        from opensandbox.models.execd import Execution

        with self.assertRaisesRegex(RuntimeError, "without a result"):
            self.run_exec(Execution())

    def test_delete_run_sandboxes(self):
        def page(has_next, **states):
            items = [mock.Mock(id=name, status=mock.Mock(state=state)) for name, state in states.items()]
            return mock.Mock(sandbox_infos=items, pagination=mock.Mock(has_next_page=has_next))

        manager = mock.Mock(
            list_sandbox_infos=mock.AsyncMock(
                side_effect=[page(True, a="Running", b="Terminated"), page(False, c="Pending", d="Failed")]
            ),
            kill_sandbox=mock.AsyncMock(),
            close=mock.AsyncMock(),
        )
        with mock.patch("opensandbox.manager.SandboxManager.create", mock.AsyncMock(return_value=manager)) as create:
            self.assertEqual(asyncio.run(osb_env.delete_run_sandboxes("run-1", "d", "k")), 2)
        self.assertEqual(create.await_args.args[0].get_base_url(), "https://d/v1")
        self.assertEqual(sorted(call.args[0] for call in manager.kill_sandbox.await_args_list), ["a", "c"])
        second = manager.list_sandbox_infos.await_args.args[0]
        self.assertEqual((second.metadata, second.page), ({"sandbox-run": "run-1"}, 2))
        manager.close.assert_awaited_once()

    def test_environments_fix_eol_apt_sources_on_start(self):
        from harbor.models.task.config import EnvironmentConfig
        from harbor.models.trial.paths import TrialPaths
        from scripts.common.sandbox_apt import FIX_EOL_APT_SOURCES_COMMAND
        from scripts.harbor import docker_environment as docker_env

        # OpenSandbox: runs FIX_EOL_APT_SOURCES_COMMAND as root and raises on failure.
        env = self.environment()
        ok = mock.Mock(return_code=0, stderr="")
        fail = mock.Mock(return_code=1, stderr="sed failed")
        with mock.patch.object(osb_env.OpenSandboxEnvironment, "start", mock.AsyncMock()), \
                mock.patch.object(env, "exec", mock.AsyncMock(side_effect=[ok, ok])) as exec_:
            asyncio.run(env.start(force_build=False))
        self.assertEqual(exec_.await_args_list[1].args[0], FIX_EOL_APT_SOURCES_COMMAND)
        self.assertEqual(exec_.await_args_list[1].kwargs["user"], "root")
        with mock.patch.object(osb_env.OpenSandboxEnvironment, "start", mock.AsyncMock()), \
                mock.patch.object(env, "exec", mock.AsyncMock(side_effect=[ok, fail])):
            with self.assertRaisesRegex(RuntimeError, "EOL Debian apt sources"):
                asyncio.run(env.start(force_build=False))

        # K8sPodEnvironment: runs FIX_EOL_APT_SOURCES_COMMAND as root before Dockerfile replay.
        k8s_inst = k8s_env.K8sPodEnvironment(
            self.root / "environment", "task", "session", TrialPaths(self.root / "trial-k8s"),
            EnvironmentConfig(docker_image="repo/image:1"),
        )
        k8s_inst._manager = mock.Mock(
            start=mock.AsyncMock(),
            create_sandbox=mock.AsyncMock(return_value="sb1"),
            _sandboxes={"sb1": mock.Mock(pod="pod-1")},
        )
        with mock.patch.object(k8s_inst, "exec", mock.AsyncMock(return_value=ok)) as exec_:
            asyncio.run(k8s_inst.start(force_build=False))
        self.assertEqual(exec_.await_args_list[0].args[0], FIX_EOL_APT_SOURCES_COMMAND)
        self.assertEqual(exec_.await_args_list[0].kwargs["user"], "root")

        # PlatformDockerEnvironment: runs FIX_EOL_APT_SOURCES_COMMAND as root after super().start().
        docker_inst = docker_env.PlatformDockerEnvironment(
            self.root / "environment", "task", "session", TrialPaths(self.root / "trial-docker"),
            EnvironmentConfig(docker_image="repo/image:1"),
        )
        with mock.patch.object(docker_env.DockerEnvironment, "start", mock.AsyncMock()), \
                mock.patch.object(docker_inst, "exec", mock.AsyncMock(return_value=ok)) as exec_:
            asyncio.run(docker_inst.start(force_build=False))
        exec_.assert_awaited_once_with(FIX_EOL_APT_SOURCES_COMMAND, cwd="/", user="root", timeout_sec=60)
        with mock.patch.object(docker_env.DockerEnvironment, "start", mock.AsyncMock()), \
                mock.patch.object(docker_inst, "exec", mock.AsyncMock(return_value=mock.Mock(return_code=1, stderr=None))):
            with self.assertRaisesRegex(RuntimeError, "EOL Debian apt sources"):
                asyncio.run(docker_inst.start(force_build=False))


if __name__ == "__main__":
    unittest.main()
