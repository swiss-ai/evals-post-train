import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import tomllib
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from swiss_ai_model_launch.launchers import framework as ml_framework

from scripts.direct_serving import eval_job, eval_steps, job


def _env_file(test: unittest.TestCase) -> str:
    """A serving EDF in a directory that goes away with the test."""
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    path = Path(directory.name) / "env.toml"
    path.write_text('image = "x"\n')
    return str(path)


def _launch_args(test: unittest.TestCase, nodes: int = 2):
    return job.build_launch_args(
        model="/store/models/chonk iter",
        served_model_name="chonk",
        nodes=nodes,
        environment=_env_file(test),
        framework="vllm",
        framework_args="--tensor-parallel-size 1",
        account="infra01",
        partition="normal",
        time="04:00:00",
        job_name="serve-eval-test",
    )


def _render(test: unittest.TestCase, evals: list[str], nodes: int = 2, **kwargs) -> str:
    return job.render(
        _launch_args(test, nodes),
        image_commit="abc123",
        mounts=["/repo", "/scratch/${USER}"],
        evals=evals,
        ready_timeout=600,
        **kwargs,
    )


class LauncherEnvironmentTest(unittest.TestCase):
    """requirements/direct-serving.* is what job.sh runs job.py from; CI tests it against the [ci] pin."""

    PIN = re.compile(r"swiss-ai-model-launch @ git\+https://github.com/swiss-ai/model-launch(?:\.git)?@([0-9a-f]{40})")

    def _pin(self, path: str) -> str:
        match = self.PIN.search((Path(__file__).resolve().parent.parent / path).read_text())
        self.assertIsNotNone(match, f"{path} pins no model-launch commit")
        return match.group(1)

    def test_the_launcher_venv_runs_the_commit_ci_tests_against(self):
        ci = self._pin("pyproject.toml")
        self.assertEqual(self._pin("requirements/direct-serving.txt"), ci)
        self.assertEqual(self._pin("requirements/direct-serving.lock"), ci)

    def test_installing_the_launcher_venv_leaves_stdout_to_the_job(self):
        script = (Path(__file__).resolve().parent.parent / "scripts/direct_serving/job.sh").read_text()
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "locked_venv.sh").write_text(
                'locked_venv() { echo "Installing $1"; mkdir -p "$ROOT/bin"; printf "#!/bin/sh\\necho 4107297\\n" > "$ROOT/bin/python"; '
                'chmod +x "$ROOT/bin/python"; LOCKED_VENV=$ROOT; }\n')
            wrapper = Path(tmp, "job.sh")
            wrapper.write_text(script.replace("source scripts/common/locked_venv.sh", f"source {tmp}/locked_venv.sh")
                               .replace('cd "$(dirname "${BASH_SOURCE[0]}")/../.."', ":"))
            result = subprocess.run(["bash", str(wrapper)], env={"PATH": "/usr/bin:/bin", "ROOT": f"{tmp}/venv"},
                                    capture_output=True, text=True, timeout=60)

        self.assertEqual((result.stdout, result.returncode), ("4107297\n", 0), result.stderr)
        self.assertIn("Installing requirements/direct-serving.lock", result.stderr)

    def test_the_wrapper_refuses_a_venv_without_python(self):
        with tempfile.TemporaryDirectory() as empty:
            result = subprocess.run(
                ["bash", "scripts/direct_serving/job.sh", "--help"],
                cwd=Path(__file__).resolve().parent.parent,
                env={"PATH": "/usr/bin:/bin", "DIRECT_SERVING_VENV": empty},
                capture_output=True, text=True, timeout=60,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("has no bin/python", result.stderr)


class LaunchArgsTests(unittest.TestCase):
    def test_server_registers_on_no_gateway(self) -> None:
        args = _launch_args(self)

        self.assertTrue(args.disable_opentela)
        self.assertTrue(args.disable_metrics)
        self.assertIsNone(args.telemetry_endpoint)
        self.assertEqual(args.total_nodes, 2)

    def test_model_and_name_are_passed_to_the_server_quoted(self) -> None:
        self.assertEqual(
            _launch_args(self).framework_args,
            "--model '/store/models/chonk iter' --served-model-name chonk --host 0.0.0.0 --tensor-parallel-size 1",
        )


class RenderTests(unittest.TestCase):
    def test_header_has_the_nodes_and_time_of_the_launch(self) -> None:
        script = _render(self, ["echo hi"], reservation="res", qos="highprio")

        for option in ("--nodes=2", "--time=04:00:00", "--exclusive", "--reservation=res", "--qos=highprio"):
            self.assertIn(f"#SBATCH {option}\n", script)

    def test_model_launch_footer_is_replaced(self) -> None:
        script = _render(self, ["echo hi"])

        self.assertNotIn(ml_framework._render_footer(), script)
        self.assertNotIn("Master finished at", script)
        self.assertIn("critical_pids+=($!)", script)  # its serving steps are kept

    def test_each_eval_runs_in_order_from_the_checkout_in_the_eval_image(self) -> None:
        script = _render(self, ["echo one", "echo 'two words'"])

        self.assertLess(script.index("&& echo one'"), script.index("two words"))  # started in the order given
        self.assertIn(f"cd {eval_steps.REPO_ROOT} && export EVAL_INLINE_SLURM=1 PATH={eval_steps.INLINE_SLURM_DIR}:$PATH && echo one'", script)
        self.assertIn("&& echo '\"'\"'two words'\"'\"''", script)  # the command's quoting survives
        self.assertIn(f'--environment="$eval_edf" bash {eval_steps.FORWARD_TERM} "$2"', script)
        self.assertIn("export EVAL_API_BASE_URL=http://127.0.0.1:8080/v1", script)

    def test_evals_run_one_at_a_time_unless_parallel_says_more(self) -> None:
        self.assertIn("run_all 1 1 \\\n", _render(self, ["echo one", "echo two"]))
        script = _render(self, ["echo one", "echo two"], parallel=3)

        self.assertIn("run_all 3 1 \\\n", script)
        self.assertEqual(script.count("run_all 3 1 "), 1)  # one call with every command, numbered in order

    def test_serial_evals_follow_the_parallel_ones_one_at_a_time_and_are_numbered_after_them(self) -> None:
        script = _render(self, ["echo p1", "echo p2"], parallel=4, serial_evals=["echo s1", "echo s2"])

        self.assertLess(script.index("run_all 4 1 "), script.index("run_all 1 3 "))
        self.assertLess(script.rindex("echo p2"), script.index("run_all 1 3 "))  # the last mention: its call, not its preflight
        self.assertLess(script.index("run_all 1 3 "), script.rindex("echo s1"))
        for number in (1, 2, 3, 4):
            self.assertIn(f"preflight {number} ", script)  # every command is preflighted, in the order they run
        self.assertIn("echo s2", script.split("preflight 4 ")[1].split("\n")[0])
        only_serial = _render(self, [], serial_evals=["echo s1"])
        self.assertIn("run_all 1 1 \\\n", only_serial)
        self.assertNotIn("run_all 1 2", only_serial)

    def test_schedule_never_runs_more_than_parallel_evals_at_once_and_reports_a_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            body = f"""
failed=0
run_eval() {{
    echo $1 >> {tmp}/started
    touch {tmp}/running/$1
    sleep 0.3; n=$(ls {tmp}/running | wc -l); echo $n >> {tmp}/seen
    sleep 1; rm {tmp}/running/$1
    [ "$1" != 3 ] || return 7
}}
{eval_steps.SCHEDULE}
mkdir -p {tmp}/running
run_all 2 1 a b c d e
echo "failed=$failed"
"""
            result = subprocess.run(["bash", "-c", body], capture_output=True, text=True, check=False, timeout=60)
            started = Path(tmp, "started").read_text().split()
            seen = [int(n) for n in Path(tmp, "seen").read_text().split()]

        self.assertEqual(result.stdout.strip().splitlines()[-1], "failed=1", result.stderr)
        self.assertEqual(started, ["1", "2", "3", "4", "5"])  # in order
        self.assertEqual(max(seen), 2)  # two ran at once, never three

    def test_schedule_numbers_from_the_first_number_it_is_given(self) -> None:
        body = f"""
failed=0
run_eval() {{ echo "ran $1 $2"; }}
{eval_steps.SCHEDULE}
run_all 1 4 a b
"""
        result = subprocess.run(["bash", "-c", body], capture_output=True, text=True, check=False, timeout=60)

        self.assertEqual(result.stdout.splitlines(), ["ran 4 a", "ran 5 b"])

    def test_run_eval_prefixes_both_streams_and_prints_every_line_before_finished(self) -> None:
        function = re.search(r"^run_eval\(\) \{\n.*?^\}\n", eval_steps.run_eval_function(), re.MULTILINE | re.DOTALL).group(0)
        body = f"""
nodes=(n); eval_edf=x
server_alive() {{ return 0; }}
server_log_tail() {{ :; }}
srun() {{ while [ "$1" != bash ]; do shift; done; "$@"; }}
{function}
run_eval 7 'echo out; echo err >&2; sleep 0.3; echo last; exit 4'
echo "rc=$?"
"""
        result = subprocess.run(["bash", "-c", body], capture_output=True, text=True, check=False, timeout=60)
        lines = result.stdout.splitlines()

        self.assertEqual(lines[0].split(":")[0], "== eval 7")
        self.assertEqual(lines[1:3], ["[eval 7] out", "[eval 7] last"])
        self.assertTrue(lines[3].startswith("== eval 7 finished with code 4 "), lines)  # after every output line
        self.assertEqual((lines[4], result.stderr), ("rc=4", "[eval 7] err\n"))

    def test_a_stopped_step_signals_every_process_and_waits_for_them(self) -> None:
        """Slurm signals only the step's first process, and kills what is left once that one exits."""
        with tempfile.TemporaryDirectory() as tmp:
            # A grandchild that needs a moment to clean up, under a wrapper that dies on SIGTERM at once.
            child = Path(tmp, "child.sh")
            child.write_text(f"trap 'sleep 1; touch {tmp}/cleaned; exit 0' TERM\ntouch {tmp}/up\n"
                             "while :; do sleep 0.1; done\n")
            step = subprocess.Popen(["bash", str(eval_steps.FORWARD_TERM), f"bash {child}; echo done"])
            deadline = time.monotonic() + 30
            while not Path(tmp, "up").exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            step.terminate()
            code = step.wait(timeout=30)

            self.assertTrue(Path(tmp, "cleaned").exists())
        self.assertEqual(code, 143)

    def test_a_step_ends_with_its_commands_exit_code(self) -> None:
        result = subprocess.run(["bash", str(eval_steps.FORWARD_TERM), "echo out; exit 4"], capture_output=True,
                                text=True, check=False, timeout=60)

        self.assertEqual((result.returncode, result.stdout), (4, "out\n"))

    def test_the_job_needs_an_eval_or_a_serial_eval(self) -> None:
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            job.main(["--suite", "aaii/v5", "--setup", "chonk-lc-131k-v0.4-iter_0018548-high"])

    def test_serving_publishes_the_url_and_fails_once_the_server_dies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "logs", "7").mkdir(parents=True)
            body = f"""
SLURM_JOB_ID=7; nodes=(nid001); checks=0
server_alive() {{ checks=$((checks + 1)); (( checks < 3 )); }}
server_log_tail() {{ :; }}
sleep() {{ :; }}
{job.fill(job._SERVE, PORT="8080", POLL="1")}
"""
            result = subprocess.run(["bash", "-c", body], cwd=tmp, capture_output=True, text=True, check=False, timeout=60)
            url = Path(tmp, "logs", "7", "endpoint_url").read_text()

        self.assertEqual((result.returncode, url), (1, "http://nid001:8080/v1\n"), result.stderr)

    def test_parallel_must_be_at_least_one(self) -> None:
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            job.main(["--suite", "aaii/v5", "--setup", "chonk-lc-131k-v0.4-iter_0018548-high", "--eval", "x", "--parallel", "0"])

    def test_endpoint_key_is_a_placeholder_that_never_replaces_a_key_that_is_set(self) -> None:
        script = _render(self, ["echo hi"])

        self.assertIn('export TARGET_API_KEY="${TARGET_API_KEY:-local}"', script)
        self.assertNotIn("export CSCS_SERVING_API", script)

    def test_every_eval_is_preflighted_before_the_model_loads(self) -> None:
        script = _render(self, ["echo one", "echo two"])

        # the EDF first (the preflight runs in the image), then each eval's checks in order, then the model
        self.assertLess(script.index("EVAL_EDF_EOF'"), script.index("preflight 1 "))
        self.assertLess(script.index("preflight 1 "), script.index("preflight 2 "))
        self.assertLess(script.index("preflight 2 "), script.index("critical_pids+=($!)"))
        self.assertLess(script.index("Not loading the model"), script.index("critical_pids+=($!)"))
        self.assertLess(script.index("until ready"), script.index("run_all "))

    @unittest.skipUnless(shutil.which("bash"), "bash is needed")
    def test_a_failing_preflight_stops_the_job_before_the_model_and_names_every_failure(self) -> None:
        def run(*evals: str) -> subprocess.CompletedProcess:
            with tempfile.TemporaryDirectory() as d:
                srun = Path(d, "srun")  # the eval image's srun step: the command, here
                srun.write_text('#!/bin/bash\nwhile [[ "$1" == --* ]]; do shift; done\nexec "$@"\n')
                srun.chmod(0o755)
                timeout = Path(d, "timeout")  # macOS has none; the limit itself is not what is tested
                timeout.write_text('#!/bin/bash\nshift\nexec "$@"\n')
                timeout.chmod(0o755)
                script = eval_steps.preamble("edf\n", list(evals), "http://127.0.0.1:8080/v1", "Not loading the model") + "echo MODEL LOADS\n"
                return subprocess.run(
                    ["bash", "-c", script], capture_output=True, text=True, cwd=d, timeout=60,
                    env={"PATH": f"{d}:/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin", "SLURM_JOB_ID": "1"},
                )

        ok = run('[[ "$EVAL_PREFLIGHT" == 1 ]] && [[ "$EVAL_API_BASE_URL" == http://127.0.0.1:8080/v1 ]] && echo "preflight ok"')
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("MODEL LOADS", ok.stdout)

        bad = run("echo fine", "echo key missing >&2; exit 3", "exit 4")
        self.assertEqual(bad.returncode, 1)
        self.assertNotIn("MODEL LOADS", bad.stdout)
        self.assertIn("key missing", bad.stderr)
        self.assertIn("Eval 2 failed its preflight (exit 3", bad.stderr)
        self.assertIn("Eval 3 failed its preflight (exit 4", bad.stderr)  # all of them, not just the first
        self.assertNotIn("Eval 1 failed", bad.stderr)

    def test_changed_model_launch_footer_is_refused(self) -> None:
        with patch.object(ml_framework, "render_master", return_value="echo a script without it\n"):
            with self.assertRaisesRegex(RuntimeError, "last section"):
                _render(self, ["echo hi"])

    @unittest.skipUnless(shutil.which("bash"), "bash is needed")
    def test_script_is_valid_bash(self) -> None:
        for nodes in (1, 2):
            with self.subTest(nodes=nodes):
                result = subprocess.run(
                    ["bash", "-n"],
                    input=_render(self, ["echo one", "echo two"], nodes=nodes),
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)


class EvalImageTests(unittest.TestCase):
    def test_edf_starts_the_image_of_the_commit_with_the_mounts_once_each(self) -> None:
        edf = eval_steps.eval_edf("abc123", ["/repo", "/scratch/${USER}", "/repo"])

        self.assertIn('image = "ghcr.io#swiss-ai/evals-post-train-eval:abc123"', edf)
        self.assertEqual(edf.count('"/repo"'), 1)
        self.assertIn('"/scratch/${USER}"', edf)
        tomllib.loads(edf)

    def test_the_models_directory_is_mounted_unless_a_default_mount_holds_it(self) -> None:
        store = "/capstor/store/x/hf_models/m"
        self.assertEqual(eval_steps.mount_unless_held(store + "/", "me"), [store])
        for held in ("/users/me/ckpt", "/capstor/scratch/cscs/me/m/", "/iopsstor/scratch/cscs/me/m", str(eval_steps.REPO_ROOT / "m")):
            self.assertEqual(eval_steps.mount_unless_held(held, "me"), [], held)
        self.assertEqual(eval_steps.mount_unless_held("/users/other/ckpt", "me"), ["/users/other/ckpt"])  # only the user's own home is mounted
        self.assertEqual(eval_steps.mount_unless_held("Qwen/Qwen3-8B", "me"), [])  # a Hugging Face name is not a path

    def test_job_writes_the_edf_before_the_first_eval(self) -> None:
        script = _render(self, ["echo hi"])

        self.assertLess(script.index("EVAL_EDF_EOF'"), script.index("run_all "))
        self.assertLess(script.index("EVAL_EDF_EOF'"), script.index("preflight 1 "))

    def test_image_inputs_are_the_paths_ci_builds_the_image_for(self) -> None:
        workflow = (eval_steps.REPO_ROOT / ".github" / "workflows" / "eval-image.yml").read_text()
        paths = re.search(r"push:\n\s+paths:\n((?:\s+(?:- .+|#.*)\n)+)", workflow)
        self.assertIsNotNone(paths)
        # "!x" in the workflow is git's ":(exclude)x".
        listed = {
            re.sub(r'^"!(.+)"$', r":(exclude)\1", line.strip()[2:]).removesuffix("/**")
            for line in paths.group(1).splitlines()
            if line.strip().startswith("- ")
        }

        self.assertEqual(listed, set(eval_steps.IMAGE_INPUTS))

    def test_the_inputs_list_names_everything_the_image_is_built_from(self) -> None:
        dockerfile = (eval_steps.REPO_ROOT / "containers" / "Dockerfile.eval").read_text()
        copied = {source for line in re.findall(r"^COPY (?!--from=)(.+)$", dockerfile, re.M) for source in line.split()[:-1]}
        lines = (eval_steps.REPO_ROOT / "containers" / "eval-image-inputs.txt").read_text().splitlines()
        listed = [line for line in lines if line and not line.startswith("#")]

        self.assertEqual(listed, sorted(copied | {"containers/Dockerfile.eval", "containers/eval-image-inputs.txt", ".github/workflows/eval-image.yml"}))

    def test_the_inputs_tag_is_the_hash_of_the_listed_files(self) -> None:
        lines = (eval_steps.REPO_ROOT / "containers" / "eval-image-inputs.txt").read_text().splitlines()
        listed = [line for line in lines if line and not line.startswith("#")]
        sums = "".join(f"{hashlib.sha256((eval_steps.REPO_ROOT / name).read_bytes()).hexdigest()}  {name}\n" for name in listed)

        tag = subprocess.run(["bash", str(eval_steps.REPO_ROOT / "scripts" / "common" / "eval_image_inputs_tag.sh")], capture_output=True, text=True, check=True).stdout.strip()

        self.assertEqual(tag, f"inputs-{hashlib.sha256(sums.encode()).hexdigest()}")

    def test_the_inputs_tag_counts_a_last_line_without_a_newline(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        repo = Path(directory.name)
        (repo / "containers").mkdir()
        (repo / "scripts" / "common").mkdir(parents=True)
        script = repo / "scripts" / "common" / "eval_image_inputs_tag.sh"
        shutil.copy(eval_steps.REPO_ROOT / "scripts" / "common" / script.name, script)
        (repo / "a").write_text("1")
        (repo / "b").write_text("2")

        def tag(listing: str) -> str:
            (repo / "containers" / "eval-image-inputs.txt").write_text(listing)
            return subprocess.run(["bash", str(script)], capture_output=True, text=True, check=True).stdout

        self.assertEqual(tag("a\nb"), tag("a\nb\n"))

    def _repo(self) -> tuple[Path, "callable"]:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        repo = Path(directory.name) / "repo"
        repo.mkdir()

        def git(*args: str, cwd: Path = repo) -> str:
            return subprocess.run(
                ["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                capture_output=True, text=True, check=True,
            ).stdout.strip()  # fmt: skip

        git("init", "-q")
        (repo / "requirements").mkdir()
        (repo / "requirements" / "a.lock").write_text("1")
        git("add", ".")
        git("commit", "-qm", "inputs")
        (repo / "README.md").write_text("docs only")
        git("add", ".")
        git("commit", "-qm", "docs")
        return repo, git

    def test_image_commit_is_the_last_one_that_changed_its_inputs(self) -> None:
        repo, git = self._repo()

        self.assertEqual(eval_steps.eval_image_commit(repo), git("rev-parse", "HEAD~1"))

    def test_image_commit_is_refused_in_a_shallow_clone(self) -> None:
        repo, git = self._repo()
        shallow = repo.parent / "shallow"
        git("clone", "-q", "--depth", "1", f"file://{repo}", str(shallow))

        with self.assertRaisesRegex(RuntimeError, "shallow clone"):
            eval_steps.eval_image_commit(shallow)

    def test_published_is_false_for_a_missing_image_and_none_when_ghcr_is_unreachable(self) -> None:
        token = io.BytesIO(b'{"token": "t"}')
        missing = urllib.error.HTTPError("u", 404, "not found", {}, None)
        with patch.object(eval_steps.urllib.request, "urlopen", side_effect=[token, missing]):
            self.assertIs(eval_steps.image_published("abc123"), False)
        with patch.object(eval_steps.urllib.request, "urlopen", side_effect=urllib.error.URLError("down")):
            self.assertIsNone(eval_steps.image_published("abc123"))

    def test_check_refuses_a_missing_image_and_only_warns_when_ghcr_cannot_be_asked(self) -> None:
        with patch.object(eval_steps, "image_published", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "abc123 does not exist"):
                eval_steps.check_eval_image("abc123")
        with patch.object(eval_steps, "image_published", return_value=None):
            with contextlib.redirect_stderr(io.StringIO()) as stderr:
                eval_steps.check_eval_image("abc123")
        self.assertIn("could not check", stderr.getvalue())


@unittest.skipUnless(shutil.which("bash"), "bash is needed")
class ReplicaTests(unittest.TestCase):
    def test_one_replica_needs_no_router_and_the_evals_call_the_server(self) -> None:
        script = _render(self, ["echo hi"])

        self.assertNotIn("scripts.direct_serving.router", script)
        self.assertIn("export EVAL_API_BASE_URL=http://127.0.0.1:8080/v1\n", script)

    def test_replicas_get_their_own_nodes_and_a_router_the_job_cannot_do_without(self) -> None:
        launch = job.build_launch_args(
            model="/store/m", served_model_name="m", nodes=2, replicas=3, environment=_env_file(self),
            framework="vllm", framework_args="--data-parallel-size 4 --data-parallel-size=8", account="infra01",
            partition="normal", time="04:00:00", job_name="j",
        )  # fmt: skip
        script = job.render(launch, image_commit="abc123", mounts=["/repo"], evals=["echo hi"], ready_timeout=600)

        self.assertIn("#SBATCH --nodes=6\n", script)
        self.assertIn("export EVAL_API_BASE_URL=http://127.0.0.1:8090/v1\n", script)
        self.assertIn("--port 8090 --ranks 8 --backend http://$replica_0_head_ip:8080 "
                      "--backend http://$replica_1_head_ip:8080 --backend http://$replica_2_head_ip:8080", script)
        router = script.index("scripts.direct_serving.router")
        self.assertIn('critical_pids+=($!)\necho "Waiting for the model server', script[router:])
        self.assertIn("http://127.0.0.1:8090/health >/dev/null", script)
        self.assertEqual(subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True).returncode, 0)


class InlineSlurmTests(unittest.TestCase):
    def _run(self, tool: str, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(eval_steps.INLINE_SLURM_DIR / tool), *args], capture_output=True, text=True, check=False
        )

    def _script(self, body: str) -> str:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "batch.sh"
        path.write_text(body)
        return str(path)

    def test_sbatch_runs_the_script_now_and_prints_job_id_zero(self) -> None:
        script = self._script('echo "ran with $FOO and $1"\n')

        result = self._run("sbatch", "-p", "highprio", "--time=01:00:00", "--export=FOO=bar,ALL", script, "arg")

        self.assertEqual(result.stdout, "0\n")  # a caller reads the id from stdout
        self.assertEqual(result.stderr, "ran with bar and arg\n")
        self.assertEqual(result.returncode, 0)

    def test_sbatch_sets_the_submit_dir_to_where_it_was_run(self) -> None:
        script = self._script('echo "$SLURM_SUBMIT_DIR"\n')
        directory = os.path.realpath(os.path.dirname(script))

        result = subprocess.run(
            [str(eval_steps.INLINE_SLURM_DIR / "sbatch"), script],
            cwd=directory,
            env={**os.environ, "SLURM_SUBMIT_DIR": "/where/the/serving/job/was/submitted"},
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.stderr, f"{directory}\n")

    def test_sbatch_passes_the_scripts_failure_on(self) -> None:
        self.assertEqual(self._run("sbatch", self._script("exit 3\n")).returncode, 3)

    def test_srun_drops_slurm_flags_and_runs_the_command_here(self) -> None:
        result = self._run("srun", "--environment", "/edf.toml", "-N", "1", "--overlap", "echo", "hi")

        self.assertEqual((result.stdout, result.returncode), ("hi\n", 0))


@unittest.skipUnless(shutil.which("bash"), "bash is needed")
class EvalOnlyJobTests(unittest.TestCase):
    """eval_job.py's script, run with stand-ins for Slurm."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp = Path(directory.name)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self._tool("scontrol", "echo nid1")
        # a server job is there while its file is; `srun` runs the command here, in place of the eval image
        self._tool("squeue", f'while [ "$1" != -j ]; do shift; done; [ ! -e {self.tmp}/up/$2 ] || echo $2')
        self._tool("srun", 'while [ "$1" != bash ]; do shift; done; exec "$@"')
        self._tool("scancel", f'echo "$1" >> {self.tmp}/cancelled')
        self._tool("timeout", 'shift; exec "$@"')
        (self.tmp / "up").mkdir()

    def _tool(self, name: str, body: str) -> None:
        path = self.bin / name
        path.write_text(f"#!/bin/bash\n{body}\n")
        path.chmod(0o755)

    def _server(self, job_id: str, url: str, up: bool = True) -> None:
        logs = self.tmp / "server-logs" / job_id
        logs.mkdir(parents=True)
        (logs / "endpoint_url").write_text(url + "\n")
        if up:
            (self.tmp / "up" / job_id).touch()

    def _run(self, servers: list, **kwargs) -> subprocess.CompletedProcess:
        script = eval_job.render(
            servers=servers, server_logs={s.job: str(self.tmp / "server-logs" / s.job) for s in servers}, image_commit="abc", mounts=["/repo"],
            account="a", partition="normal", time="01:00:00", job_name="j", **kwargs,
        )  # fmt: skip
        return subprocess.run(
            ["bash"], input=script, cwd=self.tmp, capture_output=True, text=True, check=False, timeout=60,
            env={"PATH": f"{self.bin}:/usr/bin:/bin", "SLURM_JOB_ID": "9", "SLURM_NODELIST": "nid1"},
        )

    @staticmethod
    def _group(job_id: str, *evals: str, serial: tuple = ()) -> eval_job.Server:
        return eval_job.Server(job_id, list(evals), list(serial), [])

    def _echo(self, label: str) -> str:
        return (f'[ "${{EVAL_PREFLIGHT:-0}}" = 1 ] && exit 0; echo {label} "$EVAL_API_BASE_URL" >> {self.tmp}/ran; '
                f'echo "$EVAL_ENDPOINT_KEY $TARGET_API_KEY ${{OPENAI_API_KEY-unset}}" >> {self.tmp}/keys')

    def test_each_server_gets_its_own_evals_at_its_own_url_and_is_cancelled_when_they_succeed(self) -> None:
        self._server("11", "http://a:8090/v1")
        self._server("22", "http://b:8090/v1")

        result = self._run([self._group("11", self._echo("one"), serial=(self._echo("two"),)),
                            self._group("22", self._echo("one"))], parallel=2, cancel_servers=True)

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(sorted((self.tmp / "ran").read_text().splitlines()),
                         ["one http://a:8090/v1", "one http://b:8090/v1", "two http://a:8090/v1"])
        self.assertEqual(sorted((self.tmp / "cancelled").read_text().split()), ["11", "22"])
        self.assertEqual(set((self.tmp / "keys").read_text().splitlines()), {"local local unset"})

    def test_a_failed_eval_keeps_its_server_and_an_ended_server_runs_nothing(self) -> None:
        self._server("11", "http://a:8090/v1")
        self._server("22", "http://b:8090/v1", up=False)
        failing = '[ "${EVAL_PREFLIGHT:-0}" = 1 ] && exit 0; exit 3'

        result = self._run([self._group("11", failing, self._echo("after")), self._group("22", self._echo("never"))],
                           cancel_servers=True)

        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual((self.tmp / "ran").read_text().splitlines(), ["after http://a:8090/v1"])
        self.assertFalse((self.tmp / "cancelled").exists())
        self.assertIn("Server job 22 has ended", result.stderr)

    def test_a_server_that_ends_stops_its_eval_and_the_rows_after_it_do_not_start(self) -> None:
        self._server("11", "http://a:8090/v1")
        dies = f'[ "${{EVAL_PREFLIGHT:-0}}" = 1 ] && exit 0; rm {self.tmp}/up/11; sleep 30'

        with patch.object(eval_job, "SERVER_WATCH_SECONDS", 1):
            result = self._run([self._group("11", dies, self._echo("next"), serial=(self._echo("later"),))])

        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertFalse((self.tmp / "ran").exists())
        self.assertIn("The model server exited during eval 1", result.stderr)
        self.assertEqual(result.stderr.count("does not run, the model server has exited"), 2)

    def test_a_step_stopped_as_it_starts_does_not_leave_run_eval_waiting(self) -> None:
        # alive when run_eval looks first, gone at its next look: the step is killed before it has done anything
        script = ("nodes=(nid1); eval_edf=x; looks=0\n"
                  "server_alive() { (( ++looks < 2 )); }; server_log_tail() { :; }\n"
                  + eval_steps.run_eval_function() + "run_eval 1 'sleep 30'\n")

        for _ in range(5):
            result = subprocess.run(["bash"], input=script, capture_output=True, text=True, check=False, timeout=20,
                                    env={"PATH": f"{self.bin}:/usr/bin:/bin"})
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)

    def test_exclusive_evals_run_for_one_server_at_a_time(self) -> None:
        for job in ("11", "22"):
            self._server(job, f"http://s{job}/v1")
        alone = (f'[ "${{EVAL_PREFLIGHT:-0}}" = 1 ] && exit 0; mkdir {self.tmp}/busy || exit 7; sleep 1; rmdir {self.tmp}/busy; '
                 f'echo "$EVAL_API_BASE_URL" >> {self.tmp}/ran')

        result = self._run([eval_job.Server(job, [], [], [alone, alone]) for job in ("11", "22")], cancel_servers=True)

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        urls = (self.tmp / "ran").read_text().splitlines()
        self.assertEqual(len(urls), 4)
        self.assertEqual((urls[0], urls[2]), (urls[1], urls[3]))  # a server's rows follow each other
        self.assertEqual(sorted((self.tmp / "cancelled").read_text().split()), ["11", "22"])

    def test_the_command_line_groups_the_evals_by_their_servers_job(self) -> None:
        with (
            contextlib.redirect_stdout(io.StringIO()) as stdout,
            patch.object(eval_steps, "image_published", return_value=True),
            patch.object(eval_job, "server_logs_of", side_effect=lambda job: f"/runs/s{job}/logs/{job}"),
        ):
            self.assertEqual(eval_job.main(["--account", "a", "--eval-image-commit", "abc", "--eval", "11", "echo x",
                                            "--serial-eval", "22", "echo y", "--mount", "/store/m", "--artifacts-dir", "/store/art"]), 0)
        script = stdout.getvalue()
        self.assertIn('    "/store/art"', script)  # the artifacts dir, mounted in the eval image
        self.assertIn("export ARTIFACTS_DIR=/store/art\n", script)
        self.assertIn("attach 11 /runs/s11/logs/11 ||", script)

        self.assertIn("#SBATCH --nodes=1\n", script)
        self.assertIn("#SBATCH --dependency=after:11:22\n", script)
        self.assertIn("#SBATCH --time=12:00:00\n", script)
        self.assertIn('    "/store/m"', script)
        first, second = script.index("attach 11 "), script.index("attach 22 ")
        self.assertIn("echo x", script[first:second])
        self.assertIn("echo y", script[second:])
        for argv in (["--eval", "x", "e"], ["--eval", "1"], [], ["--eval", "1", "e", "--parallel", "0"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    eval_job.main(["--account", "a", "--eval-image-commit", "abc", *argv])

    def test_a_servers_logs_are_in_the_folder_slurm_started_it_in(self) -> None:
        shown = subprocess.CompletedProcess([], 0, "JobId=11 JobName=s WorkDir=/art/m Command=/art/m/job.sh", "")
        with patch.object(eval_job.subprocess, "run", return_value=shown):
            self.assertEqual(eval_job.server_logs_of("11"), "/art/m/logs/11")
        gone = subprocess.CompletedProcess([], 1, "", "slurm_load_jobs error: Invalid job id specified")
        with patch.object(eval_job.subprocess, "run", return_value=gone), self.assertRaisesRegex(RuntimeError, "Invalid job id"):
            eval_job.server_logs_of("11")


class MainTests(unittest.TestCase):
    def setUp(self) -> None:
        self._suite_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._suite_tmp.cleanup)
        suite_data = {
            "name": "sft",
            "title": "Fixture suite",
            "description": "Self-contained fixture for direct_serving tests.",
            "artifacts_dir": "/capstor/store/cscs/swissai/infra01/evals/evals-post-train_results/suites/fixture/sft",
            "benchmarks": [
                {
                    "label": "IFBench",
                    "task": "ifbench_think",
                    "framework": "lm_eval",
                    "repeats": {"n": 4, "via": "task"},
                    "metric": {"label": "mean@4", "key": None},
                }
            ],
            "setups": {
                "chonk-lc-16k-v0.2-sft-high": {
                    "model_id": "swiss-ai/chonk-lc-16k-v0.2-sft-high",
                    "sampling": "thinking",
                    "serving": ["--tokenizer-mode", "apertus2", "--tool-call-parser", "apertus2"],
                    "flags": {"lm_eval": ["--chat-format", "apertus2", "--max-length", "32768"]},
                    "launch": {
                        "model_path": "/capstor/store/cscs/swissai/infra01/hf-checkpoints/swiss-ai/chonk-lc-16k-v0.2-sft",
                        "environment": "containers/env_vllm_apertus2.toml",
                        "nodes": 1,
                        "replicas": 20,
                        "parallel": 4,
                        "time": "24:00:00",
                        "env": {"VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1"},
                        "install": ["requirements/apertus2.txt"],
                        "framework_args": ["--max-model-len", "262144"],
                    },
                },
                "apertus-1.5-8b-thinking": {
                    "sampling": "thinking",
                    "flags": {"lm_eval": ["--chat-template", "--thinking", "--max-length", "262144"]},
                },
            },
        }
        self._suite_file = str(Path(self._suite_tmp.name) / "sft.json")
        Path(self._suite_file).write_text(json.dumps(suite_data))

    def _render_main(self, argv: list[str]) -> str:
        with (
            contextlib.redirect_stdout(io.StringIO()) as stdout,
            patch.object(eval_steps, "image_published", return_value=True),
        ):
            self.assertEqual(job.main(argv), 0)
        return stdout.getvalue()

    def _suite_argv(self, *extra: str) -> list[str]:
        return [
            "--suite", self._suite_file, "--setup", "chonk-lc-16k-v0.2-sft-high", "--account", "infra01",
            "--eval-image-commit", "abc123", "--eval", "echo hi", *extra,
        ]  # fmt: skip

    def test_parallel_defaults_to_the_setups_launch_block_and_the_command_line_wins(self) -> None:
        self.assertIn("run_all 4 1 ", self._render_main(self._suite_argv()))  # chonk-lc-16k-v0.2-sft-high: launch.parallel 4
        self.assertIn("run_all 2 1 ", self._render_main(self._suite_argv("--parallel", "2")))

    def test_suite_setup_fills_in_what_the_command_line_leaves_out(self) -> None:
        script = self._render_main(self._suite_argv("--framework-args", "--max-num-seqs 16"))

        self.assertIn("--model /capstor/store/cscs/swissai/infra01/hf-checkpoints/swiss-ai/chonk-lc-16k-v0.2-sft ", script)
        self.assertIn("--served-model-name chonk-lc-16k-v0.2-sft-high ", script)
        self.assertIn("#SBATCH --nodes=20\n", script)
        self.assertIn("#SBATCH --time=24:00:00\n", script)
        self.assertIn("--tool-call-parser apertus2 --max-num-seqs 16", script)  # the setup's, then the command line's

    def test_serve_only_runs_no_eval_and_takes_none(self) -> None:
        script = self._render_main(["--suite", self._suite_file, "--setup", "chonk-lc-16k-v0.2-sft-high",
                                    "--account", "infra01", "--eval-image-commit", "abc123", "--serve-only"])

        self.assertNotIn("run_all", script)
        self.assertIn('url="http://${nodes[0]}:8090/v1"', script)  # the router's port: the setup has 20 replicas
        self.assertLess(script.index("until ready"), script.index('> "logs/${SLURM_JOB_ID}/endpoint_url"'))
        self.assertEqual(subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True).returncode, 0)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            job.main(self._suite_argv("--serve-only"))

    def test_the_suites_artifacts_dir_is_mounted_in_the_eval_image(self) -> None:
        # Outside a mount the container writes to its own disk, and the results are gone when the job ends.
        root = job.suites.load(self._suite_file)["artifacts_dir"]
        script = self._render_main(self._suite_argv())
        self.assertIn(f'"{root}"', script)
        # An eval command that names no folder writes into the serving job's.
        self.assertIn(f"export ARTIFACTS_DIR={root}\nexport MODEL_SERVE_ID=chonk-lc-16k-v0.2-sft-high\n", script)

    def test_submitting_runs_the_job_from_the_run_folder_and_keeps_its_script_with_its_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp, "art", "swiss-ai-m")
            with (
                contextlib.redirect_stdout(io.StringIO()) as stdout,
                contextlib.redirect_stderr(io.StringIO()),
                patch.object(eval_steps, "image_published", return_value=True),
                patch.object(eval_steps.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "42\n")) as run,
            ):
                argv = self._suite_argv("--artifacts-dir", f"{tmp}/art", "--served-model-name", "swiss-ai/m", "--submit")
                self.assertEqual(job.main(argv), 0)
            self.assertEqual(stdout.getvalue(), "42\n")  # a caller reads the job id
            self.assertEqual(run.call_args.args[0][:4], ["sbatch", "--parsable", "--chdir", str(run_dir)])
            self.assertIn("#SBATCH --output=logs/%j/log.out", (run_dir / "logs" / "42" / "job.sh").read_text())

    def test_the_command_line_wins_over_the_suite(self) -> None:
        script = self._render_main(self._suite_argv("--nodes", "3", "--replicas", "1", "--time", "01:00:00", "--served-model-name", "m"))

        self.assertIn("#SBATCH --nodes=3\n", script)
        self.assertIn("#SBATCH --time=01:00:00\n", script)
        self.assertIn("--served-model-name m ", script)

    def test_pre_launch_cmds_reach_the_serving_nodes(self) -> None:
        script = self._render_main(self._suite_argv("--pre-launch-cmds", "echo prepare-the-node"))

        self.assertIn("echo prepare-the-node", script)

    def test_a_setups_install_is_run_on_the_serving_nodes_before_the_users_commands(self) -> None:
        script = self._render_main(self._suite_argv("--pre-launch-cmds", "echo prepare-the-node"))

        install = "pip install -q --no-deps --force-reinstall --ignore-requires-python 'apertus-common @ git+"
        self.assertIn(install, script)
        self.assertLess(script.index(install), script.index("echo prepare-the-node"))

    def test_every_serving_node_gets_a_ray_temp_dir_of_its_own_job(self) -> None:
        ray = ("--nodes", "2", "--replicas", "1", "--framework-args", "--data-parallel-backend ray")
        script = self._render_main(self._suite_argv(*ray, "--pre-launch-cmds", "echo prepare-the-node"))

        # head and follower script, ahead of the user's commands (which may override it)
        self.assertEqual(script.count("export RAY_TMPDIR=/tmp/ray-${SLURM_JOB_ID}; "), 2)
        self.assertLess(script.index("export RAY_TMPDIR="), script.index("echo prepare-the-node"))

    def test_a_setups_env_is_exported_before_the_users_pre_launch_cmds(self) -> None:
        argv = ["--suite", self._suite_file, "--setup", "chonk-lc-16k-v0.2-sft-high", "--account", "infra01",
                "--eval-image-commit", "abc123", "--eval", "echo hi", "--pre-launch-cmds", "echo prepare-the-node"]  # fmt: skip
        script = self._render_main(argv)

        # env first, then the setup's install, then the user's own commands
        self.assertIn("export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1; pip install -q --no-deps", script)
        self.assertIn("; echo prepare-the-node", script)
        self.assertIn("--max-model-len 262144", script)

    def test_suite_and_setup_go_together_and_a_model_is_needed_without_them(self) -> None:
        for argv in (
            ["--suite", self._suite_file, "--eval", "x"],
            ["--setup", "chonk-lc-16k-v0.2-sft-high", "--eval", "x"],
            ["--suite", self._suite_file, "--setup", "apertus-1.5-8b-thinking", "--eval", "x"],  # no launch block
            ["--eval", "x"],
        ):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    job.main(argv)

    def _argv(self, *extra: str) -> list[str]:
        return ["--model", "/store/m", "--environment", _env_file(self), "--account", "infra01", *extra]

    def test_prints_the_script_without_submitting(self) -> None:
        argv = self._argv("--eval-image-commit", "abc123", "--eval", "echo hi", "--mount", "/extra")
        with (
            contextlib.redirect_stdout(io.StringIO()) as stdout,
            patch.object(eval_steps.subprocess, "run") as run,
            patch.object(eval_steps, "image_published", return_value=True),
        ):
            self.assertEqual(job.main(argv), 0)

        run.assert_not_called()
        self.assertIn("$PATH && echo hi'", stdout.getvalue())
        self.assertIn('    "/extra"\n', stdout.getvalue())
        self.assertIn('    "/store/m",\n', stdout.getvalue())  # the model's directory, which no default mount holds

    def test_missing_image_stops_before_a_script_is_made(self) -> None:
        with (
            patch.object(eval_steps, "eval_image_commit", return_value="abc123"),
            patch.object(eval_steps, "image_published", return_value=False),
            contextlib.redirect_stdout(io.StringIO()) as stdout,
        ):
            with self.assertRaisesRegex(SystemExit, "abc123 does not exist"):
                job.main(self._argv("--eval", "x"))

        self.assertEqual(stdout.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
