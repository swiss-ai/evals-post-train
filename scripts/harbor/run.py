"""Run agentic benchmarks through Harbor (see run_harbor_eval.sh).

Each benchmark is a Harbor dataset: a registry reference pinned below (a version, or a Harbor
Hub content digest), or, for Multi-SWE-bench, which has an adapter but no published dataset,
tasks generated locally by Harbor's adapter at the pinned Harbor version. A dataset with a known
verifier problem is downloaded and patched first (scripts/harbor/task_patches.py). One `harbor
run` job per benchmark, under <work-dir>/jobs/<benchmark>; <work-dir>/summary.json, rewritten
after each benchmark, has each one's mean reward and the trials that could not be scored. On
SIGTERM (scancel, or a Slurm time limit) harbor is stopped, killed if it takes more than a few
seconds, the run's OpenSandbox sandboxes are deleted, and the current benchmark is summarized from
the trials that finished, marked interrupted. A runner that is killed outright leaves them for the
next run into the same work dir (scripts/harbor/run_sandboxes.py).

A trial that ends without a verifier reward (the sandbox failed to start, a pod was
OOM-killed, the build replay failed, the cluster API dropped out) is an evaluation error,
not a wrong answer: it is listed under evaluation_errors and the run exits non-zero. Harbor
also has the verifier grade what a failed agent left behind. A trial that did not pass is an
evaluation error too if the agent exited with an error other than a context overflow or
(OpenHands) a request timeout without server errors since its last reply, or if it timed out
because the server failed (OpenHands: after its last reply) (infrastructure_failure). A rerun into the same work dir runs the evaluation errors
again; their folders are moved to <work-dir>/rerun/<benchmark>/<time>/.

--gold runs Harbor's oracle agent (each task's reference solution) instead of a model: a
check of the environments and verifiers, where every task should score 1 (some datasets
document tasks whose reference solution does not, e.g. flaky tests).
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import math
import os
import platform
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from urllib.parse import urlsplit

from scripts.common.endpoints import endpoint
from scripts.harbor import run_sandboxes
from scripts.harbor.model_tunnel import (
    CHISEL_DIR_ENV,
    DEFAULT_POD_PORT,
    POD_PORT_ENV,
    TARGET_ENV,
)
from scripts.harbor.task_patches import agent_egress_patch, patch_aider_polyglot

REPO_ROOT = Path(__file__).resolve().parents[2]
HARBOR_VERSION = "0.25.0"
K8S_ENVIRONMENT = "scripts.harbor.k8s_environment:K8sPodEnvironment"
# Harbor's Docker environment, with the network-allowlist sidecar built for DOCKER_DEFAULT_PLATFORM.
DOCKER_ENVIRONMENT = "scripts.harbor.docker_environment:PlatformDockerEnvironment"
OPENSANDBOX_ENVIRONMENT = "scripts.harbor.opensandbox_environment:KataSandboxEnvironment"
ENVIRONMENTS = {"docker": DOCKER_ENVIRONMENT, "k8s": K8S_ENVIRONMENT, "opensandbox": OPENSANDBOX_ENVIRONMENT}
# On OpenSandbox, `--agent opencode` runs the binary the server mounts instead of installing one in every trial.
MOUNTED_OPENCODE_AGENT = "scripts.harbor.mounted_opencode:MountedOpenCode"
# Codex with a 1200 s setup timeout and no redundant apt nodejs/npm install before nvm.
CODEX_AGENT = "scripts.harbor.codex_agent:CodexAgent"
# Hermes v1.x uses `hermes --version` (Harbor 0.25.0's built-in installer calls removed `hermes version`)
# and skips unused browser/cua-driver installs.
HERMES_AGENT = "scripts.harbor.hermes_agent:HermesAgent"
# OpenHands is Harbor's agent for the OpenHands SDK (openhands-ai 1.7.0 and later no longer have the agent
# Harbor's `openhands` starts).
OPENHANDS = "openhands-sdk"
# Its environment: log records as one JSON line each (its console log wraps them at the terminal's width, and
# infrastructure_failure reads them), and litellm's own price list instead of fetching one from GitHub, which
# the sandbox may not reach.
OPENHANDS_ENV = ("LOG_JSON=true", "LITELLM_LOCAL_MODEL_COST_MAP=True")
# Breithorn's Kata endpoint (configs/endpoints.json); the default (gVisor) one cannot enforce network policies.
OPENSANDBOX_KATA_DOMAIN = endpoint("opensandbox_kata")["domain"]
# Its cluster's pull-through cache of Docker Hub, which rate limits the cluster's direct pulls, and its
# registry project with our copies of task images (configs/image_copies.json).
OPENSANDBOX_KATA_DOCKER_HUB_MIRROR = endpoint("opensandbox_kata")["docker_hub_mirror"]
OPENSANDBOX_KATA_IMAGE_COPIES = endpoint("opensandbox_kata")["image_copies"]

# Our benchmark names -> the Harbor dataset. Registry datasets are pinned: legacy-registry
# ones by version, Harbor Hub packages by content digest (what @latest resolved to when pinned).
BENCHMARKS: Dict[str, Dict[str, Any]] = {
    # agent_allowlist: the name of the list in configs/agent_allowlists.json the agent phase is
    # limited to, package indexes and not the code hosts with the fix (--agent-network public
    # turns it off).
    "swe_bench": {
        "dataset": "swebench-verified@1.0",
        "about": "SWE-bench Verified, 500 tasks",
        "agent_allowlist": "swe_bench",
    },
    "swe_bench_pro": {
        "dataset": "swebenchpro@1.0",
        "about": "SWE-bench Pro v1 (public test split), 731 tasks",
        "agent_allowlist": "swe_bench",
    },
    "multi_swe_bench": {
        "adapter": "multi-swe-bench",
        # The adapter reads the dataset's main branch unless given local files: pinned here (the
        # revision main resolved to on 2026-10-29), downloaded and passed as --dataset-path.
        "hf_dataset": ("ByteDance-Seed/Multi-SWE-bench", "56ff018c04a38e27ada1e9d0a6d5839a51f88f0d"),
        "about": "Multi-SWE-bench, 1,632 tasks in 7 languages (generated by Harbor's adapter)",
    },
    "terminal_bench_2": {"dataset": "terminal-bench@2.0", "about": "Terminal-Bench 2.0, 89 tasks"},
    "terminal_bench_2_1": {
        # terminal-bench/terminal-bench-2-1, the version Artificial Analysis reports (with
        # terminus-2 and --attempts 3)
        "dataset": "terminal-bench/terminal-bench-2-1@sha256:7d7bdc1cbedad549fc1140404bd4dc45e5fd0ea7c4186773687d177ad3a0699a",
        "about": "Terminal-Bench 2.1, 89 tasks",
    },
    "terminal_bench_4": {
        # terminal-bench/terminal-bench@4.0.0
        "dataset": "terminal-bench/terminal-bench@sha256:39d9f44b40420cde8fdcc087579c0d72a7e14fa3656d603c3f0d22fb35e27732",
        "about": "Terminal-Bench 4.0.0, 66 tasks",
    },
    "terminal_bench_science": {
        # terminal-bench-science/terminal-bench-science@v0.1 (0.1.0)
        "dataset": "terminal-bench-science/terminal-bench-science@sha256:91531bf50016a7c64f6cc60794a17c64c6b2c14858a8ae0de39ca16f2abd611a",
        "about": "Terminal-Bench-Science v0.1, 70 tasks",
    },
    "deep_swe": {
        "dataset": "datacurve/deep-swe-1-1@sha256:5affcd534fd90ac85d202d4c63f8b35ddc942140afdd5d60014a21365440a2f5",
        "about": "DeepSWE v1.1, 113 tasks",
    },
    "slop_code_bench": {
        "dataset": "gabeorlanski/slopcodebench@sha256:aec29354c19d3e762640ab6d7d3c63ba8fcf4895e98a5756aecb9157b5bb4ae0",
        "about": "SlopCodeBench, 36 problems",
    },
    "senior_swe_bench": {
        "dataset": "snorkel-ai/senior-swe-bench-v2026.06@sha256:fdfbce8953be56c009a773140adccc53e24f92d8682e1bf8b2f785506a51f15d",
        "about": "Senior SWE-bench v2026.06, 50 public tasks",
        "not_on_k8s": (
            "its agent network allowlists name wildcard hostnames (*.pythonhosted.org, ...), which a "
            "Kubernetes NetworkPolicy cannot express (Harbor's Docker environment enforces them with an "
            "egress proxy, OpenSandbox with its egress sidecar)"
        ),
        # Its verifier's LLM judges (part of the reward) need one of these. Without any, it skips
        # them and scores the tests alone: a number that isn't Senior SWE-bench's score.
        "grader_keys": ("ANTHROPIC_API_KEY", "PORTKEY_API_KEY"),
    },
    "aider_polyglot": {
        "dataset": "aider-polyglot@1.0",
        "about": "Aider Polyglot, 225 exercises in 6 languages",
        # Downloaded and patched to run every test (see patch_aider_polyglot).
        "patch_tasks": patch_aider_polyglot,
        # Its tests/test.sh exits before writing a reward when there is nothing to build or test
        # (e.g. the agent deleted Cargo.toml): a failed exercise, not a broken verifier.
        "missing_reward_is_zero": True,
    },
}
# The datasets an agent that runs inside the sandbox (OpenHands, OpenCode, Pi, Codex, Hermes) is compared on, under a second name: its
# summary entry, W&B metrics and work directory then sit next to terminus-2's instead of replacing them.
for _name in ("swe_bench", "terminal_bench_2", "terminal_bench_4", "multi_swe_bench", "deep_swe"):
    for _agent in ("openhands", "opencode", "pi", "codex", "hermes"):
        BENCHMARKS[f"{_name}_{_agent}"] = dict(BENCHMARKS[_name])


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark", required=True, help=f"Comma-separated: {', '.join(BENCHMARKS)}.")
    p.add_argument("--model", help="Served model name at --api-base-url.")
    p.add_argument("--api-base-url", help="OpenAI-compatible endpoint (/v1 root).")
    p.add_argument("--gold", action="store_true", help="Harbor's oracle agent instead of a model.")
    p.add_argument("--agent", default="terminus-2", help="Harbor agent (default: terminus-2).")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--sandbox", choices=tuple(ENVIRONMENTS), required=True)
    p.add_argument("--limit", type=float, help="A random subset of n tasks per benchmark (seeded, 42); a fraction below 1 is a share of the tasks.")
    p.add_argument("--task", action="append", default=[], help="Task name (glob) to include; repeatable.")
    p.add_argument("--max-concurrency", type=int, default=4)
    p.add_argument("--attempts", type=int, default=1, help="Attempts per task (Harbor's -k).")
    p.add_argument(
        "--retry-errors",
        type=int,
        default=2,
        help="Automatic in-job retry passes for unscored trials (evaluation_errors) before exiting; "
        "stops early if all trials are scored, 0 trials scored, or error count stops decreasing "
        "(default: 2; 0 disables).",
    )
    p.add_argument(
        "--pass-at-k",
        help="Comma-separated k (each at most --attempts): summary.json's pass_at_k has these instead of Harbor's own choice.",
    )
    p.add_argument("--timeout-multiplier", type=float, default=1.0)
    p.add_argument("--agent-kwarg", action="append", default=[], help="Harbor --ak key=value; repeatable.")
    p.add_argument(
        "--agent-env",
        action="append",
        default=[],
        help="Harbor --ae KEY=VALUE; repeatable. An environment variable for the agent's sandbox, installation "
        "included (e.g. UV_EXCLUDE_NEWER=2026-01-20T00:00:00Z, to resolve an in-sandbox agent's dependencies "
        "as of that date).",
    )
    for flag in ("temperature", "top-p", "top-k", "min-p", "repetition-penalty"):
        p.add_argument("--" + flag, default=None, help="Sampling setting of the model, or 'none' to leave it out.")
    p.add_argument("--sampling-profile", default=None, help="Profile of the sampling config (e.g. greedy).")
    p.add_argument("--sampling-config", default=None, help="Sampling config (default: configs/sampling_defaults.json).")
    p.add_argument("--enable-thinking", dest="enable_thinking", action="store_true", default=None,
                   help="Switch the model's chat-template thinking on (terminus-2 only).")
    p.add_argument("--no-enable-thinking", dest="enable_thinking", action="store_false",
                   help="Switch the model's chat-template thinking off (terminus-2 only).")
    p.add_argument("--reasoning-effort", default=None, help="Reasoning effort of the model (terminus-2 only).")
    p.add_argument(
        "--agent-network",
        choices=("allowlist", "public"),
        default="allowlist",
        help="SWE-bench Verified/Pro: the agent phase reaches only package indexes (allowlist, "
        "the default; configs/agent_allowlists.json) or the whole internet (public, as the "
        "published tasks have it). Other benchmarks keep their own policies.",
    )
    p.add_argument(
        "--sandbox-storage-request",
        help="Ephemeral storage each sandbox requests, as a Kubernetes quantity (e.g. 500M): a request, "
        "not a limit. --sandbox opensandbox only.",
    )
    p.add_argument(
        "--sandbox-cpu-request",
        help="CPU each sandbox requests, as a Kubernetes quantity (e.g. 500m): a request, not a limit "
        "(the task's CPU limit stays unchanged). --sandbox opensandbox only.",
    )
    p.add_argument(
        "--no-vision",
        action="store_true",
        help="Tell in-sandbox agents the served model is text-only (disables Codex's view_image tool; "
        "no-op on agents that already default custom models to text-only).",
    )
    p.add_argument(
        "--model-tunnel",
        action="store_true",
        help="For an agent that runs inside the sandbox (OpenHands, ...): open a reverse tunnel from "
        "every sandbox to the model server at --api-base-url (scripts/harbor/model_tunnel.py), because "
        "Breithorn's sandboxes cannot reach Clariden. The agent calls http://127.0.0.1:"
        f"{DEFAULT_POD_PORT}/v1 (its api_base kwarg, or OPENAI_BASE_URL). Needs --sandbox opensandbox and the node's chisel client in --chisel-dir. "
        "Not for terminus-2, which calls the model from the node.",
    )
    p.add_argument(
        "--chisel-dir",
        default=os.environ.get("CHISEL_DIR"),
        help="Directory with the node's chisel_<version>_linux_{amd64,arm64} (scripts/harbor/fetch_chisel.sh); default $CHISEL_DIR.",
    )
    args = p.parse_args(argv)
    if args.retry_errors < 0:
        p.error("--retry-errors must be >= 0")
    if args.pass_at_k is not None:
        ks = args.pass_at_k.split(",")
        if not all(k.isdigit() and 1 <= int(k) <= args.attempts for k in ks):
            p.error(f"--pass-at-k takes whole numbers from 1 to --attempts ({args.attempts}), comma-separated (got {args.pass_at_k!r})")
        args.pass_at_k = [int(k) for k in ks]
    if args.sandbox_storage_request and args.sandbox != "opensandbox":
        p.error("--sandbox-storage-request needs --sandbox opensandbox")
    if args.sandbox_cpu_request and args.sandbox != "opensandbox":
        p.error("--sandbox-cpu-request needs --sandbox opensandbox")
    if args.agent == "openhands":
        # Harbor's agent for openhands-ai up to 1.6.0, whose packages leak into the task's shell.
        p.error(f"run OpenHands with --agent {OPENHANDS}")
    if args.model_tunnel:
        if args.sandbox != "opensandbox" or args.gold or args.agent == "terminus-2":
            p.error("--model-tunnel is for a model run with an agent that runs inside the sandbox (not terminus-2), with --sandbox opensandbox")
        if not args.chisel_dir:
            p.error("--model-tunnel needs --chisel-dir (or $CHISEL_DIR): scripts/harbor/fetch_chisel.sh puts chisel there")
    if args.limit is not None:
        if args.limit <= 0 or (args.limit >= 1 and args.limit != int(args.limit)):
            p.error("--limit is a number of tasks (1 or more, whole) or a fraction below 1")
        if args.limit >= 1:
            args.limit = int(args.limit)
        elif args.task:
            p.error("--limit as a fraction needs no --task (a share of which tasks?)")
    names = [n.strip() for n in args.benchmark.split(",") if n.strip()]
    unknown = [n for n in names if n not in BENCHMARKS]
    if unknown:
        p.error(f"unknown --benchmark {', '.join(unknown)} (choose from {', '.join(BENCHMARKS)})")
    if args.sandbox == "k8s":
        for name in names:
            if BENCHMARKS[name].get("not_on_k8s"):
                p.error(f"{name} needs --sandbox docker or opensandbox: {BENCHMARKS[name]['not_on_k8s']}")
    if not args.gold:
        # --gold checks the environments and tests; it needs no judges.
        for name in names:
            keys = BENCHMARKS[name].get("grader_keys", ())
            if keys and not any(os.environ.get(key) for key in keys):
                p.error(
                    f"{name}'s LLM graders need {' or '.join(keys)}: without one, the verifier "
                    "skips them and scores the tests alone, which is not the benchmark's score"
                )
    if args.sandbox == "opensandbox" and not os.environ.get("OPENSANDBOX_API_KEY"):
        p.error("--sandbox opensandbox needs OPENSANDBOX_API_KEY")
    if not args.gold and not (args.model and args.api_base_url):
        p.error("--model and --api-base-url are required (or --gold)")
    args.benchmarks = names
    return args


def harbor_bin() -> str:
    return str(Path(sys.executable).parent / "harbor")


def adapter_command(adapter: str) -> List[str]:
    root = os.environ.get("HARBOR_ADAPTERS_ROOT")
    if root:
        installed = Path(root) / adapter / "bin" / adapter
        if installed.is_file():
            return [str(installed)]
    if os.environ.get("EVAL_PREBUILT_ENV") == "1":
        raise SystemExit(
            f"EVAL_PREBUILT_ENV=1 but the {adapter} adapter is not installed under HARBOR_ADAPTERS_ROOT "
            f"({root or 'unset'}), and a prebuilt image installs nothing at run time."
        )
    source = f"git+https://github.com/harbor-framework/harbor@v{HARBOR_VERSION}#subdirectory=adapters/{adapter}"
    return ["uvx", "--from", source, adapter]


def download_dataset(repo: str, revision: str) -> Path:
    """The dataset's JSONL files at a pinned revision (<language>/<org>__<repo>_dataset.jsonl, the
    layout the adapter's --dataset-path expects), in the Hugging Face cache."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=repo, repo_type="dataset", revision=revision, allow_patterns=["*.jsonl"]))


def generate_adapter_tasks(
    adapter: str, work_dir: Path, limit: Optional[float], tasks: List[str], dataset: Optional[Path] = None
) -> Path:
    """Tasks for a benchmark that is an adapter, not a published dataset: Harbor's adapter at
    the pinned Harbor version, installed under HARBOR_ADAPTERS_ROOT (the prebuilt image) or
    else run through uvx (its own dependencies, cached by uv)."""
    out = work_dir / "tasks" / adapter
    cmd = adapter_command(adapter) + ["--output-dir", str(out)]
    if dataset is not None:
        cmd += ["--dataset-path", str(dataset)]
    if tasks:
        cmd += ["--no-all", "--task-ids", *tasks]
    print("Generating tasks:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    if limit and not tasks:
        keep_random_tasks(out, limit)
    return out


LIMIT_SEED = 42


def keep_random_tasks(tasks: Path, limit: float) -> None:
    """Leave only a random subset of `limit` task directories in a local copy of the tasks (the
    same subset on every run), instead of Harbor's first n (-l), which are often one repo or
    one category."""
    dirs = sorted(p for p in tasks.iterdir() if p.is_dir())
    count = math.ceil(limit * len(dirs)) if limit < 1 else int(limit)  # a fraction is a share
    if count >= len(dirs):
        return
    keep = set(random.Random(LIMIT_SEED).sample(dirs, count))
    for p in dirs:
        if p not in keep:
            shutil.rmtree(p)


def patched_tasks(dataset: str, patch: Callable[[Path], None], out: Path) -> Path:
    """A registry dataset downloaded afresh to <out>/<dataset name>/ and patched (see
    scripts/harbor/task_patches.py)."""
    cmd = [harbor_bin(), "download", dataset, "-o", str(out), "--export", "--overwrite"]
    print("Downloading tasks:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    (tasks,) = [p for p in out.iterdir() if p.is_dir()]
    patch(tasks)
    return tasks


def task_patches(args: argparse.Namespace, name: str) -> List[Callable[[Path], None]]:
    """The patches a benchmark's downloaded tasks get before the run (scripts/harbor/task_patches.py)."""
    spec = BENCHMARKS[name]
    patches = [spec["patch_tasks"]] if "patch_tasks" in spec else []
    if spec.get("agent_allowlist") and args.agent_network == "allowlist":
        patches.append(agent_egress_patch(spec["agent_allowlist"]))
    return patches


def tunnel_base_url() -> str:
    return f"http://127.0.0.1:{DEFAULT_POD_PORT}/v1"


# In-sandbox agents that take the endpoint from OPENAI_BASE_URL (harbor_env sets it) and reject an
# api_base kwarg ("Unknown option 'api_base'").
AGENTS_WITHOUT_API_BASE_KWARG = ("opencode", OPENHANDS, "pi", "codex", "hermes")


def tunnel_agent_kwargs(args: argparse.Namespace, kwargs: List[str]) -> List[str]:
    """With --model-tunnel the agent in the sandbox calls the model at the tunnel's end, unless the
    user's own --agent-kwarg names an api_base (or the agent takes its endpoint from the environment)."""
    if (
        args.model_tunnel
        and args.agent not in AGENTS_WITHOUT_API_BASE_KWARG
        and not any(kv.startswith("api_base=") for kv in kwargs)
    ):
        return kwargs + [f"api_base={tunnel_base_url()}"]
    return kwargs


# OpenCode's provider "openai" is hard-wired to the Responses API (`t.responses is not a function` with the
# chat-completions SDK, and the server rejects the Responses history), so the model is registered under
# its own provider id, served through @ai-sdk/openai-compatible (chat completions).
OPENCODE_PROVIDER = "local"


def opencode_kwargs(args: argparse.Namespace, kwargs: List[str], values: dict, thinking_values: dict, chosen: bool) -> List[str]:
    """OpenCode's --ak entries: the user's own, plus an `opencode_config` registering the served model
    under OPENCODE_PROVIDER at the endpoint the agent calls (the tunnel's end, else --api-base-url), with
    no token limits: OpenCode's config needs `limit.output` next to `limit.context`, and the limits only
    drive its compaction, which the rows turn off. The `model_info` kwarg the other agents take is dropped,
    since OpenCode itself rejects it.
    The sampling profile's temperature and top_p (the values terminus-2 and OpenHands get) are those of the
    `build` agent, the one `opencode run` uses; without them OpenCode sends none and the server samples at
    its own defaults (1.0 and 1.0). It has no way to carry the other samplers, which are refused. The
    thinking flags travel as the model's `chat_template_kwargs` request option, like terminus-2's
    extra_body; when thinking is on (`--enable-thinking` or `--reasoning-effort` other than `none`), the
    model also gets `reasoning: true` and `interleaved: {"field": "reasoning_content"}` so OpenCode resends
    each earlier reply's reasoning back on subsequent turns (OpenCode defaults `interleaved` to `false` for
    non-DeepSeek `@ai-sdk/openai-compatible` models). The user's own opencode_config (for instance
    {"compaction": {"auto": false}}) is merged over the generated one, key by key down to the leaves."""
    from scripts.common import sampling, thinking

    unsupported = [n for n in sampling.SAMPLERS if n in values and n not in ("temperature", "top_p")]
    if unsupported:
        raise ValueError(f"the opencode agent takes only temperature and top_p, not {', '.join(unsupported)}")
    own = [json.loads(kv.partition("=")[2]) for kv in kwargs if kv.startswith("opencode_config=")]
    kwargs = [kv for kv in kwargs if not kv.startswith(("model_info=", "opencode_config="))]
    model = {"temperature": True} if "temperature" in values else {}  # else OpenCode sends no temperature for a model it does not know
    if thinking_values:
        model["options"] = thinking.extra_body(thinking_values)
    if thinking_values.get("enable_thinking") is True or thinking_values.get("reasoning_effort") not in (None, "none"):
        model["reasoning"] = True
        model["interleaved"] = {"field": "reasoning_content"}
    config = {
        "provider": {
            OPENCODE_PROVIDER: {
                "npm": "@ai-sdk/openai-compatible",
                "options": {
                    "baseURL": tunnel_base_url() if args.model_tunnel else args.api_base_url,
                    "apiKey": "{env:OPENAI_API_KEY}",
                },
                "models": {args.model: model},
            }
        }
    }
    agent = {name: values[name] for name in ("temperature", "top_p") if name in values}
    if agent:
        config["agent"] = {"build": agent}
    for extra in own:
        config = merge_config(config, extra)
    if chosen and (warning := sampling.greedy_warning(values)):
        print(warning, file=sys.stderr)
    return kwargs + ["opencode_config=" + json.dumps(config, separators=(",", ":"))]


def merge_config(base: dict, over: dict) -> dict:
    """`over` laid on `base`: nested objects merge, everything else is replaced."""
    return {
        key: merge_config(base[key], over[key]) if isinstance(base.get(key), dict) and isinstance(over.get(key), dict)
        else over.get(key, base.get(key))
        for key in {**base, **over}
    }


def openhands_kwargs(kwargs, explicit, values, thinking_values, chosen) -> List[str]:
    """OpenHands' --ak entries: the same sampling profile and thinking flags as terminus-2 gets. The
    temperature and reasoning effort are options of Harbor's agent; top_p and top_k are settings of the
    SDK's LLM, in its `config`, and the other samplers and the chat-template switches go in that config's
    litellm_extra_body, which the server reads. The setup's `model_info` kwarg (the window terminus-2 summarises
    before) is dropped: OpenHands runs without a condenser, so a trial goes on until the served window and fails
    there (the SDK does not use max_input_tokens). The config's capability_overrides make the SDK send them whatever the model is called: it sends a
    reasoning effort only to models it knows, and drops the samplers of a model with one. Over the sampling
    defaults the user's own --agent-kwarg (their own config included) wins; the sampling flags win over both.
    The user's config can also have the SDK send each earlier reply's reasoning back:
    {"capability_overrides": {"send_reasoning_content": true}}. The agent reads its endpoint from
    OPENAI_BASE_URL (harbor_env), the tunnel's end with --model-tunnel."""
    from scripts.common import sampling, thinking

    kwargs.pop("model_info", None)
    config = json.loads(kwargs.pop("config", None) or "{}")
    # Harbor's agent refuses a config temperature or reasoning effort next to its own different option, which the
    # profile and the flags set: the user's go there instead (their own option of that name wins).
    for name in ("temperature", "reasoning_effort"):
        if name in config:
            kwargs.setdefault(name, config.pop(name))
    body = dict(config.get("litellm_extra_body") or {})
    for name in sampling.SAMPLERS:
        target = kwargs if name == "temperature" else config if name in ("top_p", "top_k") else body
        if name in explicit:
            target.pop(name, None)
        if name in values and name not in target:
            target[name] = values[name]
    overrides = dict(config.get("capability_overrides") or {})
    overrides.setdefault("supports_sampling_params", True)
    if "reasoning_effort" in thinking_values:
        kwargs["reasoning_effort"] = thinking_values["reasoning_effort"]
    if "reasoning_effort" in kwargs:
        overrides["supports_reasoning_effort"] = True
    body = thinking.merge_extra_body(body, thinking_values)
    config = {**config, "capability_overrides": overrides, **({"litellm_extra_body": body} if body else {})}
    if chosen and (warning := sampling.greedy_warning(values)):
        print(warning, file=sys.stderr)
    kwargs["config"] = json.dumps(config, separators=(",", ":"))
    return [f"{key}={value}" for key, value in kwargs.items()]


def pi_kwargs(kwargs: Dict[str, str], thinking_values: dict, chosen: bool) -> List[str]:
    """Pi's --ak entries: the user's own, plus `model_api=openai-completions` (Harbor's Pi adapter requires
    an explicit model_api for custom OPENAI_BASE_URL endpoints so it writes models.json) and --reasoning-effort
    (mapping 'none' to Pi's 'off'). Pi has no sampling kwargs or chat_template_kwargs in Harbor: explicit
    sampling flags and --enable-thinking are refused, and an unconfigured run relies on the server's sampling
    defaults. The setup's `model_info` kwarg (terminus-2's window) is dropped, since Pi rejects unknown options."""
    if chosen:
        raise ValueError("the pi agent takes no sampling flags (it uses the server's sampling defaults)")
    if "enable_thinking" in thinking_values:
        raise ValueError("the pi agent takes --reasoning-effort, not --enable-thinking / --no-enable-thinking")
    kwargs.pop("model_info", None)
    kwargs.setdefault("model_api", "openai-completions")
    if "reasoning_effort" in thinking_values:
        effort = thinking_values["reasoning_effort"]
        kwargs["reasoning_effort"] = "off" if effort == "none" else effort
    return [f"{key}={value}" for key, value in kwargs.items()]


def _load_codex_config(raw: str) -> dict:
    """Parse a user-supplied Codex `config` kwarg (inline JSON object or TOML file path)."""
    stripped = raw.strip()
    if not stripped or stripped == "null":
        return {}
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        if stripped.startswith("{"):
            raise
        import tomllib

        try:
            parsed = tomllib.loads(Path(raw).read_text())
        except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
            raise ValueError(f"invalid codex config file {raw!r}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"codex config must be a JSON object or TOML file, got {type(parsed).__name__}")
    return parsed


def codex_kwargs(
    kwargs: Dict[str, str], thinking_values: dict, chosen: bool, no_vision: bool = False
) -> List[str]:
    """Codex's --ak entries: the user's own, plus `web_search=disabled` (unless overridden),
    `config` with `features.command_sessions_world_state=false` (so background PTY sessions do not
    inject mid-conversation `developer` `<command_sessions>` messages rejected by Apertus 2) and
    `features.view_image=false` when `--no-vision` is set (merged under any user-supplied `config`,
    which wins), and --reasoning-effort. Codex takes its endpoint from OPENAI_BASE_URL (which Harbor
    writes into $CODEX_HOME/config.toml). It has no sampling kwargs or chat_template_kwargs in Harbor:
    explicit sampling flags and --enable-thinking are refused, and an unconfigured run relies on the
    server's sampling defaults. The setup's `model_info` kwarg (terminus-2's window) is dropped."""
    if chosen:
        raise ValueError("the codex agent takes no sampling flags (it uses the server's sampling defaults)")
    if "enable_thinking" in thinking_values:
        raise ValueError("the codex agent takes --reasoning-effort, not --enable-thinking / --no-enable-thinking")
    kwargs.pop("model_info", None)
    kwargs.setdefault("web_search", "disabled")
    features: Dict[str, Any] = {"command_sessions_world_state": False}
    if no_vision:
        features["view_image"] = False
    user_cfg = _load_codex_config(kwargs["config"]) if "config" in kwargs else {}
    config = merge_config({"features": features}, user_cfg)
    kwargs["config"] = json.dumps(config, separators=(",", ":"))
    if "reasoning_effort" in thinking_values:
        kwargs["reasoning_effort"] = thinking_values["reasoning_effort"]
    return [f"{key}={value}" for key, value in kwargs.items()]


def hermes_kwargs(kwargs: Dict[str, str], thinking_values: dict, chosen: bool) -> List[str]:
    """Hermes's --ak entries: the user's own, with terminus-2's `model_info` dropped. Hermes has no
    sampling kwargs, chat_template_kwargs, or reasoning_effort option in Harbor: explicit sampling flags
    and --enable-thinking are refused; --reasoning-effort (which suite setups pass to every Harbor row)
    is ignored so Hermes uses the server's defaults. harbor_command passes --base-url and
    --api-format openai_chat_completions so Hermes writes a custom chat_completions provider."""
    if chosen:
        raise ValueError("the hermes agent takes no sampling flags (it uses the server's sampling defaults)")
    if "enable_thinking" in thinking_values:
        raise ValueError("the hermes agent takes no --enable-thinking / --no-enable-thinking")
    kwargs.pop("model_info", None)
    return [f"{key}={value}" for key, value in kwargs.items()]


def agent_kwargs(args: argparse.Namespace) -> List[str]:
    """The --ak entries: the user's own, plus the model's sampling and thinking settings.

    terminus-2 reads `temperature` and `llm_kwargs` (extra LLM call kwargs); everything but the
    temperature goes in llm_kwargs' extra_body, which the OpenAI-compatible server reads. Over the
    sampling defaults the user's own --agent-kwarg wins; the sampling flags win over both. OpenHands gets the
    same profile through openhands_kwargs, OpenCode through opencode_kwargs, Pi through pi_kwargs, Codex
    through codex_kwargs, and Hermes through hermes_kwargs; other agents are not wired: they get no defaults,
    and refuse the flags.

    The thinking flags (scripts/common/thinking.py) add terminus-2's `reasoning_effort` kwarg and the
    chat-template kwargs in llm_kwargs' extra_body; they win over the user's own --agent-kwarg.
    """
    from scripts.common import sampling, thinking

    kwargs: Dict[str, str] = {}
    for kv in args.agent_kwarg:
        key, _, value = kv.partition("=")
        kwargs[key] = value
    try:
        explicit = {
            name: sampling.parse_value(name, getattr(args, name))
            for name in sampling.SAMPLERS
            if getattr(args, name) is not None
        }
        chosen = bool(explicit or args.sampling_profile or args.sampling_config)
        thinking_values = thinking.resolve(args.enable_thinking, args.reasoning_effort)
        if args.gold or args.agent not in ("terminus-2", OPENHANDS, "opencode", "pi", "codex", "hermes"):
            if chosen or thinking_values:
                raise ValueError(
                    f"the sampling and thinking flags apply to a model run with the terminus-2, {OPENHANDS}, opencode, pi, codex or hermes agent; "
                    "for another agent pass --agent-kwarg yourself"
                )
            return tunnel_agent_kwargs(args, list(args.agent_kwarg))
        if args.agent == "pi":
            return pi_kwargs(kwargs, thinking_values, chosen)
        if args.agent == "codex":
            return codex_kwargs(kwargs, thinking_values, chosen, no_vision=args.no_vision)
        if args.agent == "hermes":
            return hermes_kwargs(kwargs, thinking_values, chosen)
        values = sampling.resolve(
            "harbor",
            config=sampling.read_config(args.sampling_config),
            profile=args.sampling_profile,
            overrides=explicit,
            enable_thinking=args.enable_thinking,
            reasoning_effort=args.reasoning_effort,
        )
        if args.agent == OPENHANDS:
            return openhands_kwargs(kwargs, explicit, values, thinking_values, chosen)
        if args.agent == "opencode":
            return tunnel_agent_kwargs(args, opencode_kwargs(args, list(args.agent_kwarg), values, thinking_values, chosen))
        if "temperature" in explicit:
            kwargs.pop("temperature", None)
        if "temperature" in values and "temperature" not in kwargs:
            kwargs["temperature"] = str(values["temperature"])
        llm_kwargs = json.loads(kwargs.get("llm_kwargs") or "{}")
        body = dict(llm_kwargs.get("extra_body") or {})
        for name in sampling.SAMPLERS[1:]:
            if name in explicit:
                body.pop(name, None)
            if name in values and (name in explicit or name not in body):
                body[name] = values[name]
    except (ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
    if "reasoning_effort" in thinking_values:
        kwargs["reasoning_effort"] = thinking_values["reasoning_effort"]
    body = thinking.merge_extra_body(body, thinking_values)
    if body:
        kwargs["llm_kwargs"] = json.dumps({**llm_kwargs, "extra_body": body}, separators=(",", ":"))
    if chosen and (warning := sampling.greedy_warning(values)):
        print(warning, file=sys.stderr)
    return [f"{key}={value}" for key, value in kwargs.items()]


def harbor_command(args: argparse.Namespace, name: str, jobs_dir: Path) -> List[str]:
    spec = BENCHMARKS[name]
    cmd = [harbor_bin(), "run", "-o", str(jobs_dir), "--job-name", name, "-y", "-q"]
    if "adapter" in spec:
        dataset = download_dataset(*spec["hf_dataset"]) if "hf_dataset" in spec else None
        cmd += ["-p", str(generate_adapter_tasks(spec["adapter"], Path(args.out_dir), args.limit, args.task, dataset))]
    else:
        patches = task_patches(args, name)
        # A limit without --task is a random subset: of a local copy of the tasks, since Harbor's
        # own -l takes the first n.
        random_subset = bool(args.limit) and not args.task
        if patches or random_subset:

            def patch(tasks: Path) -> None:
                if random_subset:
                    keep_random_tasks(tasks, args.limit)
                for one in patches:
                    one(tasks)

            cmd += ["-p", str(patched_tasks(spec["dataset"], patch, Path(args.out_dir) / "tasks" / name))]
        else:
            cmd += ["-d", spec["dataset"]]
        for pattern in args.task:
            cmd += ["-i", pattern]
    if args.limit and args.task:  # without --task, the limit already picked the subset
        cmd += ["-l", str(args.limit)]
    if args.gold:
        cmd += ["-a", "oracle"]
    else:
        provider = OPENCODE_PROVIDER if args.agent == "opencode" else "openai"
        if (args.agent, args.sandbox) == ("opencode", "opensandbox"):
            agent = MOUNTED_OPENCODE_AGENT
        elif args.agent == "codex":
            agent = CODEX_AGENT
        elif args.agent == "hermes":
            agent = HERMES_AGENT
        else:
            agent = args.agent
        cmd += ["-a", agent, "-m", f"{provider}/{args.model}"]
        if args.agent == "hermes":
            # Force Hermes's custom chat_completions provider against the endpoint rather than URL/provider guessing.
            endpoint_url = tunnel_base_url() if args.model_tunnel else args.api_base_url
            cmd += ["--base-url", endpoint_url, "--api-format", "openai_chat_completions"]
    cmd += ["-n", str(args.max_concurrency), "-k", str(args.attempts), "--timeout-multiplier", str(args.timeout_multiplier)]
    for kv in agent_kwargs(args):
        cmd += ["--ak", kv]
    envs = [*OPENHANDS_ENV, *args.agent_env] if args.agent == OPENHANDS and not args.gold else args.agent_env
    for kv in envs:
        cmd += ["--ae", kv]
    cmd += ["--env", ENVIRONMENTS[args.sandbox]]
    return cmd


def harbor_env(args: argparse.Namespace) -> Dict[str, str]:
    env = dict(os.environ)
    # Our environments are imported by module path from this repo.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH")]))
    if not args.gold:
        # litellm's openai provider (terminus-2, mini-swe-agent, ...): openai/<model> at this endpoint.
        env["OPENAI_BASE_URL"] = env["OPENAI_API_BASE"] = tunnel_base_url() if args.model_tunnel else args.api_base_url
        env["OPENAI_API_KEY"] = os.environ.get("EVAL_MODEL_API_KEY", "")
    if args.sandbox == "docker" and platform.machine() in ("arm64", "aarch64"):
        # The task images are linux/amd64; Docker on an arm64 host would build for arm64 and
        # find no matching base image.
        env.setdefault("DOCKER_DEFAULT_PLATFORM", "linux/amd64")
    if args.model_tunnel:
        # The node-side client dials the model server; the environments read these (model_tunnel.py).
        env[TARGET_ENV] = urlsplit(args.api_base_url).netloc
        env[CHISEL_DIR_ENV] = str(Path(args.chisel_dir).resolve())
        env[POD_PORT_ENV] = str(DEFAULT_POD_PORT)
    if args.sandbox == "opensandbox":
        env.setdefault("OPENSANDBOX_DOMAIN", OPENSANDBOX_KATA_DOMAIN)
        if env["OPENSANDBOX_DOMAIN"] == OPENSANDBOX_KATA_DOMAIN:
            env["OPENSANDBOX_DOCKER_HUB_MIRROR"] = OPENSANDBOX_KATA_DOCKER_HUB_MIRROR
            env["OPENSANDBOX_IMAGE_COPIES"] = OPENSANDBOX_KATA_IMAGE_COPIES
        # Unique to this run: the cleanup after it must not touch another run's sandboxes. A
        # label the caller set (one per run of theirs) is kept.
        env.setdefault("OPENSANDBOX_RUN_LABEL", f"harbor-{uuid.uuid4().hex[:12]}")
        if args.sandbox_storage_request:
            env["OPENSANDBOX_STORAGE_REQUEST"] = args.sandbox_storage_request
        if args.sandbox_cpu_request:
            env["OPENSANDBOX_CPU_REQUEST"] = args.sandbox_cpu_request
    return env


def delete_leftover_sandboxes(env: Dict[str, str]) -> None:
    """A run that is stopped can leave sandboxes behind. Never fails the run: its scores stand, and
    a leftover ends at the sandbox's own timeout."""
    label = env["OPENSANDBOX_RUN_LABEL"]
    try:
        from scripts.harbor.opensandbox_environment import delete_run_sandboxes

        deleted = asyncio.run(
            asyncio.wait_for(delete_run_sandboxes(label, env["OPENSANDBOX_DOMAIN"], env["OPENSANDBOX_API_KEY"]), 120)
        )
    except Exception as exc:
        print(f"warning: could not delete sandboxes with sandbox-run={label}: {exc!r}", file=sys.stderr)
        return
    if deleted:
        print(f"Deleted {deleted} leftover sandboxes (sandbox-run={label})", flush=True)


# What harbor gets to stop on SIGTERM. Short: after scancel, Slurm kills the whole job 30 s later
# (KillWait on Clariden), and the run's sandboxes have to be deleted before that.
HARBOR_STOP_SECONDS = 5.0


def wait_for_harbor(proc: subprocess.Popen, stopped: Callable[[], bool]) -> int:
    """harbor's exit code. Once the run is stopped, harbor is killed if it outlasts HARBOR_STOP_SECONDS."""
    deadline: Optional[float] = None
    while True:
        try:
            return proc.wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            if not stopped():
                continue
            deadline = deadline or time.monotonic() + HARBOR_STOP_SECONDS
            if time.monotonic() >= deadline:
                proc.kill()


def pass_at_k_of(solved: Dict[str, List[int]], ks: List[int]) -> Dict[str, float]:
    """pass@k over scored trials, for any k: per task, the chance that k of its scored attempts drawn
    without replacement include a solved one, averaged over the tasks that have at least k scored
    attempts. Unscored trials (evaluation_errors) are excluded, matching mean_reward."""
    result: Dict[str, float] = {}
    for k in ks:
        eligible = [t for t in solved.values() if len(t) >= k]
        if eligible:
            result[str(k)] = (
                sum(1 - math.comb(len(t) - sum(t), k) / math.comb(len(t), k) for t in eligible) / len(eligible)
            )
    return result


CONTEXT_OVERFLOW = re.compile(
    "maximum context length|ContextWindowExceeded|ContextLengthExceeded|context_length_exceeded|reduce the length of the input"
    "|LLMContextWindowExceedError"
)
# Hermes stops a run with exit code 1 when its own stream guard catches the model in a repetition loop:
# that is a model failure, not an infrastructure error.
HERMES_MODEL_STOP = re.compile(r"Response Stopped.{0,10}Repetition Detected")
# Server/HTTP errors from the OpenAI/httpx client in agent/hermes.txt when Hermes hits AgentTimeoutError.
HERMES_SERVER_ERROR = re.compile(
    r"APIConnectionError|APITimeoutError|Internal\s*Server\s*Error|RateLimitError|"
    r"Service\s*Unavailable|Bad\s*Gateway|Gateway\s*Timeout|RemoteProtocolError|"
    r"httpx\.ConnectError|HTTPStatusError.*\b(?:429|500|502|503|504)\b|"
    r"Error code:\s*(?:429|500|502|503|504)\b",
    re.I,
)
# Harbor's exceptions for an agent that exited with an error (NonZeroAgentExitCodeError and its subclasses).
AGENT_EXIT_ERRORS = (
    "NonZeroAgentExitCodeError", "ApiError", "ApiRateLimitError", "ApiUsageLimitError", "ApiInternalServerError",
    "ApiOverloadedError", "ApiConnectionClosedError", "ApiResponseStalledError", "ApiProviderResourceNotFoundError",
    "ApiConnectionError", "AgentAuthenticationError", "ModelNotFoundError", "UnsupportedModelParametersError",
    "NetworkConnectionError", "UnknownApiError",
)
# OpenHands stops with exit code 0 only where the model made it stop (done, stuck in a loop, its step limit); a
# request that still fails after its retries ends the run with an error. Each failed request is a line of its
# log (JSON, OPENHANDS_ENV). A request timeout is a reply that never ended: the model's, unless the server was
# failing as well.
OPENHANDS_FAILED_REQUEST = re.compile(r"LLM request failed: exception_type=(\S+) .*? will_retry=(\w+)")
OPENHANDS_TIMEOUT = "litellm.exceptions.Timeout"
# The titles its console prints for each reply it got (it writes its trajectory, with the token counts, only at the
# end): an action, one it could not run (a malformed or unknown tool call), or a message without one (also a reply
# cut off or empty, after which it goes on).
OPENHANDS_REPLY = re.compile(r"(?:Agent Action(?: \(Not Executed\))?|Message from Agent) ─")


def openhands_log_after_last_reply(trial_dir: Path) -> str:
    """OpenHands' log records (its JSON lines, not the commands' output it prints) from its last reply on: each
    failed request, the one it stopped on included, in full (Harbor keeps only the end of the agent's output)."""
    log_file = trial_dir / "agent" / "openhands_sdk.txt"
    log = log_file.read_text(errors="replace") if log_file.exists() else ""
    last_reply = max((m.end() for m in OPENHANDS_REPLY.finditer(log)), default=0)
    return "".join(line for line in log[last_reply:].splitlines(True) if line.startswith("{"))


def opencode_server_failing(trial: Dict[str, Any], trial_dir: Path) -> bool:
    """Whether OpenCode's requests were failing when its time ran out. It retries a failing server without
    end and says so only in its own log, so: a failed request there after the last reply it finished."""
    log_file = trial_dir / "agent" / "opencode" / "xdg-data" / "opencode" / "log" / "opencode.log"
    if not log_file.exists():
        return not (trial.get("agent_result") or {}).get("n_output_tokens")
    last_reply = 0.0
    output = trial_dir / "agent" / "opencode.txt"
    for line in output.read_text(errors="replace").splitlines() if output.exists() else []:
        if '"step_finish"' in line:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:  # cut off when the agent was stopped
                continue
            if event.get("type") == "step_finish":
                last_reply = event["timestamp"] / 1000
    for line in log_file.read_text(errors="replace").splitlines():
        # small=true: the session's title, a request of its own beside the agent's.
        if 'message="stream error"' not in line or "small=true" in line or CONTEXT_OVERFLOW.search(line):
            continue
        at = re.match(r"timestamp=(\S+)Z ", line)
        if at and datetime.fromisoformat(at[1] + "+00:00").timestamp() > last_reply:
            return True
    return False


def pi_last_error(trial_dir: Path) -> Optional[str]:
    """The errorMessage of Pi's last assistant turn if it ended with stopReason=='error', or an unresolved
    auto-retry / error event in agent/pi.txt, else None. Pi exits with code 0 even when a model request
    fails (HTTP 4xx/5xx, connection error), so Harbor records no exception and the session/output JSONL
    is the only place that shows it."""
    session_dir = trial_dir / "agent" / "pi" / "sessions"
    sessions = sorted(session_dir.glob("*.jsonl"), key=lambda p: (p.stat().st_mtime_ns, p.name)) if session_dir.is_dir() else []
    if sessions:
        last_assistant: Optional[Dict[str, Any]] = None
        for line in sessions[-1].read_text(errors="replace").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and event.get("type") == "message":
                msg = event.get("message")
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    last_assistant = msg
        if last_assistant and last_assistant.get("stopReason") == "error":
            return str(last_assistant.get("errorMessage") or "error")
    output_file = trial_dir / "agent" / "pi.txt"
    if not output_file.is_file():
        return None
    pending_error: Optional[str] = None
    for line in output_file.read_text(errors="replace").splitlines():
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "auto_retry_start":
            pending_error = str(event.get("errorMessage") or "auto_retry")
        elif kind == "auto_retry_end":
            if event.get("success") is True:
                pending_error = None
            else:
                pending_error = str(event.get("finalError") or event.get("errorMessage") or pending_error or "auto_retry_failed")
        elif kind == "message_end":
            msg = event.get("message")
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                if msg.get("stopReason") == "error":
                    pending_error = str(msg.get("errorMessage") or "error")
                else:
                    pending_error = None
    return pending_error


def codex_last_error(trial_dir: Path) -> Optional[str]:
    """The error message of Codex's last error/turn.failed JSONL event in agent/codex.txt not followed by
    normal turn or item progress, else None. Harbor pipes `codex exec --json ... | tee` without pipefail,
    so a failing model call can exit 0."""
    log_file = trial_dir / "agent" / "codex.txt"
    if not log_file.is_file():
        return None
    last_error: Optional[str] = None
    for line in log_file.read_text(errors="replace").splitlines():
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "turn.completed":
            last_error = None
        elif kind in ("item.started", "item.completed"):
            item = event.get("item")
            if not (isinstance(item, dict) and item.get("type") == "error"):
                last_error = None
        elif kind == "turn.failed":
            err = event.get("error")
            last_error = str(err.get("message") if isinstance(err, dict) else err or "turn.failed")
        elif kind == "error":
            last_error = str(event.get("message") or event.get("error") or "error")
    return last_error


def hermes_last_error(trial: Dict[str, Any], trial_dir: Path) -> Optional[str]:
    """Error tail from agent/hermes.txt when Hermes exited 0 without producing any assistant output or
    session (Harbor pipes `hermes ... | tee` without pipefail, which masks non-zero exits)."""
    if (trial.get("agent_result") or {}).get("n_output_tokens"):
        return None
    session_file = trial_dir / "agent" / "hermes-session.jsonl"
    if session_file.is_file() and session_file.stat().st_size > 0:
        return None
    log_file = trial_dir / "agent" / "hermes.txt"
    if not log_file.is_file():
        return None
    text = log_file.read_text(errors="replace").strip()
    if not text:
        return "empty hermes output"
    return text[-500:]


def hermes_server_failing(trial_dir: Path) -> bool:
    """Whether agent/hermes.txt ends with a server/HTTP error when Hermes hit AgentTimeoutError.
    An empty hermes.txt on timeout is NOT treated as an infra error: Harbor pipes `hermes | tee`,
    so Python's block-buffered stdout can still be 0 bytes when SIGKILL arrives even after edits."""
    log_file = trial_dir / "agent" / "hermes.txt"
    text = log_file.read_text(errors="replace").strip() if log_file.is_file() else ""
    if not text:
        return False
    tail = text[-2048:]
    if CONTEXT_OVERFLOW.search(tail) or HERMES_MODEL_STOP.search(tail):
        return False
    return bool(HERMES_SERVER_ERROR.search(tail))


def infrastructure_failure(trial: Dict[str, Any], trial_dir: Path) -> Optional[str]:
    """Why the reward of a trial is not the model's, or None. Harbor grades whatever a failed agent left
    behind. A pass always counts, and so do a timeout and a context overflow."""
    rewards = (trial.get("verifier_result") or {}).get("rewards")
    if not rewards or rewards.get("reward"):
        return None
    agent = (trial.get("agent_info") or {}).get("name")
    after_reply = openhands_log_after_last_reply(trial_dir) if agent == OPENHANDS else ""
    # (exception type, will_retry) of each model request that failed since the last reply.
    failed = OPENHANDS_FAILED_REQUEST.findall(after_reply)
    server_failing = any(kind != OPENHANDS_TIMEOUT for kind, _ in failed)
    error = trial.get("exception_info") or {}
    kind = error.get("exception_type")
    if kind == "AgentTimeoutError":
        if agent == "opencode":
            return kind if opencode_server_failing(trial, trial_dir) else None
        if agent == "pi":
            pi_err = pi_last_error(trial_dir)
            return kind if (pi_err and not CONTEXT_OVERFLOW.search(pi_err)) else None
        if agent == "codex":
            codex_err = codex_last_error(trial_dir)
            return kind if (codex_err and not CONTEXT_OVERFLOW.search(codex_err)) else None
        if agent == "hermes":
            return kind if hermes_server_failing(trial_dir) else None
        if (trial.get("agent_result") or {}).get("n_output_tokens"):
            return None
        # A model that never stops, unless the server was failing (OpenHands: since its last reply).
        return kind if server_failing else None
    if agent == "pi" and kind is None:
        pi_err = pi_last_error(trial_dir)
        if pi_err and not CONTEXT_OVERFLOW.search(pi_err):
            return "ApiError"
    if agent == "codex" and kind is None:
        codex_err = codex_last_error(trial_dir)
        if codex_err and not CONTEXT_OVERFLOW.search(codex_err):
            return "ApiError"
    if agent == "hermes" and kind is None:
        hermes_err = hermes_last_error(trial, trial_dir)
        if hermes_err and not CONTEXT_OVERFLOW.search(hermes_err) and not HERMES_MODEL_STOP.search(hermes_err):
            return "ApiError"
    if kind not in AGENT_EXIT_ERRORS:  # none, or raised after the agent was done (e.g. closing the sandbox)
        return None
    # After the command, which quotes the task.
    output = (error.get("exception_message") or "").rsplit("\nstdout: ", 1)[-1]
    if CONTEXT_OVERFLOW.search(f"{kind} {output}") or CONTEXT_OVERFLOW.search(after_reply):
        return None
    if agent == "hermes":
        hermes_log = trial_dir / "agent" / "hermes.txt"
        hermes_tail = hermes_log.read_text(errors="replace")[-2048:] if hermes_log.is_file() else ""
        if HERMES_MODEL_STOP.search(output) or HERMES_MODEL_STOP.search(hermes_tail) or CONTEXT_OVERFLOW.search(hermes_tail):
            return None
    # OpenHands gave up on a request that timed out once more than it retries: a reply that never ended.
    never_ended = failed[-1:] == [(OPENHANDS_TIMEOUT, "False")] and not server_failing
    return None if never_ended else kind


def evaluation_error(trial: Dict[str, Any], missing_reward_is_zero: bool, trial_dir: Path) -> Optional[str]:
    """The error type of a trial that could not be scored, or None."""
    if (trial.get("verifier_result") or {}).get("rewards"):
        return infrastructure_failure(trial, trial_dir)
    error_type = (trial.get("exception_info") or {}).get("exception_type", "no reward")
    if missing_reward_is_zero and error_type == "RewardFileNotFoundError":
        return None
    return error_type


def set_aside_errors(job_dir: Path, missing_reward_is_zero: bool, aside: Path) -> List[Path]:
    """Moves the trials that could not be scored out of the job, so that Harbor, which keeps every trial
    with a result when it resumes a job, runs them again."""
    moved = []
    for path in sorted(job_dir.glob("*/result.json")):
        if evaluation_error(json.loads(path.read_text()), missing_reward_is_zero, path.parent):
            aside.mkdir(parents=True, exist_ok=True)
            moved.append(Path(shutil.move(path.parent, aside / path.parent.name)))
    return moved


def summarize_job(job_dir: Path, missing_reward_is_zero: bool = False, ks: Optional[List[int]] = None) -> Dict[str, Any]:
    """Mean reward over the trials that were scored, and the trials that were not.

    Most verifiers write a single "reward"; some write several named metrics instead (e.g.
    SlopCodeBench's core_pass_rate, strict_pass_rate, erosion, ...): every metric's mean is
    reported under metrics, and mean_reward is the "reward" one where there is one.

    missing_reward_is_zero (the benchmark's own setting): a verifier that ran but wrote no reward
    file scores 0 instead of being an evaluation error; those trials are listed under
    no_reward_file. Scored trials that hit AgentTimeoutError are listed under agent_timeouts
    (omitted when empty).

    ks (--pass-at-k) picks the k of pass_at_k; without it, Harbor's own k choices from
    jobs/<benchmark>/result.json are used. Either way, pass_at_k is computed over scored trials
    only (excluding evaluation_errors, matching mean_reward), dropping tasks with fewer than k
    scored attempts."""
    rewards: List[float] = []
    metrics: Dict[str, List[float]] = {}
    solved: Dict[str, List[int]] = {}
    binary_rewards = True
    usages: List[Dict[str, float]] = []
    errors: List[Dict[str, str]] = []
    errors_by_type: Dict[str, int] = {}
    no_reward_file: List[Dict[str, str]] = []
    agent_timeouts: List[Dict[str, str]] = []
    from scripts.results.token_usage import harbor_trial_usage, summarize_token_usage

    for path in sorted(glob.glob(str(job_dir / "*" / "result.json"))):
        with open(path) as f:
            trial = json.load(f)
        error_type = evaluation_error(trial, missing_reward_is_zero, Path(path).parent)
        if error_type is None:
            usages.append(harbor_trial_usage(trial, Path(path).parent))
            if (trial.get("exception_info") or {}).get("exception_type") == "AgentTimeoutError":
                agent_timeouts.append({"task": trial.get("task_name"), "trial": trial.get("trial_name")})
            verifier_rewards = (trial.get("verifier_result") or {}).get("rewards")
            if verifier_rewards:
                rewards.append(float(verifier_rewards.get("reward", 0.0)))
                for key, value in verifier_rewards.items():
                    if isinstance(value, (int, float)):
                        metrics.setdefault(key, []).append(float(value))
                reward = verifier_rewards.get("reward")
                if isinstance(reward, (int, float)) and not isinstance(reward, bool) and reward in (0, 1):
                    solved.setdefault(trial.get("task_name"), []).append(int(reward))
                else:
                    binary_rewards = False
            else:  # missing_reward_is_zero
                rewards.append(0.0)
                metrics.setdefault("reward", []).append(0.0)
                no_reward_file.append({"task": trial.get("task_name"), "trial": trial.get("trial_name")})
                solved.setdefault(trial.get("task_name"), []).append(0)
            continue
        exc = trial.get("exception_info") or {}
        agent_name = (trial.get("agent_info") or {}).get("name")
        fallback_msg = (
            pi_last_error(Path(path).parent) if agent_name == "pi"
            else codex_last_error(Path(path).parent) if agent_name == "codex"
            else hermes_last_error(trial, Path(path).parent) if agent_name == "hermes"
            else ""
        )
        message = exc.get("exception_message") or fallback_msg or ""
        errors_by_type[error_type] = errors_by_type.get(error_type, 0) + 1
        errors.append(
            {
                "task": trial.get("task_name"),
                "trial": trial.get("trial_name"),
                "error": f"{error_type}: {message[:500]}",
            }
        )
    has_reward = "reward" in metrics
    summary = {
        "mean_reward": sum(rewards) / len(rewards) if rewards and has_reward else None,
        "metrics": {key: sum(values) / len(values) for key, values in sorted(metrics.items())},
        "n_trials": len(rewards) + len(errors),
        "n_scored": len(rewards),
        "evaluation_errors": errors,
        "errors_by_type": dict(sorted(errors_by_type.items())),
    }
    if no_reward_file:
        summary["no_reward_file"] = no_reward_file
    if agent_timeouts:
        summary["agent_timeouts"] = agent_timeouts
    if token_usage := summarize_token_usage(usages):
        summary["token_usage"] = token_usage
    # With --attempts > 1, pass@k over scored trials (excluding evaluation_errors, matching mean_reward).
    # Without --pass-at-k, take Harbor's chosen k keys from jobs/<benchmark>/result.json.
    target_ks = list(ks) if ks else []
    if not target_ks:
        job_result = job_dir / "result.json"
        if job_result.exists():
            with open(job_result) as f:
                evals = ((json.load(f).get("stats") or {}).get("evals") or {}).values()
            target_ks = sorted({int(k) for ev in evals for k in (ev.get("pass_at_k") or {}) if str(k).isdigit()})
    if target_ks and binary_rewards and solved:
        pass_at_k = pass_at_k_of(solved, target_ks)
        if pass_at_k:
            summary["pass_at_k"] = pass_at_k
    return summary


def harbor_version() -> Optional[str]:
    try:
        from importlib.metadata import version

        return version("harbor")
    except Exception:
        return None


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    work_dir = Path(args.out_dir)
    jobs_dir = work_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    env = harbor_env(args)
    results: Dict[str, Any] = {}
    if args.sandbox == "opensandbox":
        folder_lock = run_sandboxes.lock(work_dir)  # held while main() runs
        run_sandboxes.delete_recorded(work_dir, env["OPENSANDBOX_API_KEY"])
        # A label the caller set may be shared with runs elsewhere: theirs to clean up.
        if "OPENSANDBOX_RUN_LABEL" not in os.environ:
            run_sandboxes.record(work_dir, env["OPENSANDBOX_RUN_LABEL"], env["OPENSANDBOX_DOMAIN"])
    summary = {
        "harbor_version": harbor_version(),
        "model": "oracle (reference solutions)" if args.gold else args.model,
        "agent": "oracle" if args.gold else args.agent,
        "api_base_url": None if args.gold else args.api_base_url,
        "sandbox": args.sandbox,
        # The server decides the runtime (Kata or not), so where the trials ran is part of the record.
        "sandbox_endpoint": env["OPENSANDBOX_DOMAIN"] if args.sandbox == "opensandbox" else None,
        "limit": args.limit,
        "attempts": args.attempts,
        "model_tunnel": args.model_tunnel,
        "benchmarks": results,
    }
    # SIGTERM (e.g. a Slurm time limit): stop harbor, but keep the scores of the trials that
    # finished.
    stopped = False
    cleaned = False
    proc: Optional[subprocess.Popen] = None

    def stop(signum: int, frame: Any) -> None:
        nonlocal stopped
        stopped = True
        if proc is not None and proc.poll() is None:
            proc.terminate()

    signal.signal(signal.SIGTERM, stop)
    for name in args.benchmarks:
        if stopped:
            break
        cmd = harbor_command(args, name, jobs_dir)
        job_dir = jobs_dir / name
        missing_reward_is_zero = BENCHMARKS[name].get("missing_reward_is_zero", False)
        prev_errors: Optional[int] = None
        for attempt in range(args.retry_errors + 1):
            if stopped:
                break
            if attempt > 0 and args.sandbox == "opensandbox":
                delete_leftover_sandboxes(env)
                if stopped:
                    cleaned = True
                    break
            stamp = time.strftime("%Y%m%d-%H%M%S")
            aside = work_dir / "rerun" / name / (stamp if attempt == 0 else f"{stamp}-retry{attempt}")
            moved = set_aside_errors(job_dir, missing_reward_is_zero, aside)
            if moved:
                if attempt == 0:
                    print(f"Running {len(moved)} unscored trials again; the earlier ones are in {aside}", flush=True)
                else:
                    print(
                        f"Auto-retry {attempt}/{args.retry_errors} for {name}: retrying {len(moved)} unscored trials "
                        f"(earlier ones in {aside})",
                        flush=True,
                    )
            kept = {p for p in job_dir.glob("*") if p.is_dir()}
            print("Running:", " ".join(cmd), flush=True)
            proc = subprocess.Popen(cmd, env=env, cwd=REPO_ROOT)
            if stopped:  # the signal came between the check above and the start
                proc.terminate()
            code = wait_for_harbor(proc, lambda: stopped)
            # Harbor started no trial (it refused the job, or was stopped first): without the ones set
            # aside, the summary would look complete.
            started_new = bool({p for p in job_dir.glob("*") if p.is_dir()} - kept)
            if not started_new:
                for trial_dir in moved:
                    shutil.move(trial_dir, job_dir / trial_dir.name)
            # First on a stopped run: there may be only seconds left.
            if stopped and args.sandbox == "opensandbox":
                delete_leftover_sandboxes(env)
                cleaned = True
            bench_summary = {"dataset": BENCHMARKS[name].get("dataset") or f"adapter:{BENCHMARKS[name]['adapter']}"}
            patches = task_patches(args, name)
            if patches:
                bench_summary["patched_with"] = ", ".join(one.__name__ for one in patches)
            if BENCHMARKS[name].get("agent_allowlist"):
                bench_summary["agent_network"] = args.agent_network
            bench_summary.update(summarize_job(job_dir, missing_reward_is_zero, args.pass_at_k))
            if stopped:
                bench_summary["interrupted"] = True
            elif code != 0:
                bench_summary["harbor_exit_code"] = code
            results[name] = bench_summary
            # After each pass, so a run that is stopped still leaves the latest finished scores.
            with open(work_dir / "summary.json", "w") as f:
                json.dump(summary, f, indent=2)
            n_errors = len(bench_summary["evaluation_errors"])
            n_scored = bench_summary["n_scored"]
            if stopped or n_errors == 0 or n_scored == 0 or not started_new:
                break
            if prev_errors is not None and n_errors >= prev_errors:
                print(
                    f"Stopping retries for {name}: unscored trials did not decrease ({prev_errors} -> {n_errors})",
                    flush=True,
                )
                break
            prev_errors = n_errors
    if args.sandbox == "opensandbox" and not cleaned:
        delete_leftover_sandboxes(env)
    print(json.dumps(summary, indent=2))
    if stopped:
        print(f"Stopped: {work_dir}/summary.json has the trials that finished.", file=sys.stderr)
        return 128 + signal.SIGTERM
    failed = {n: r for n, r in results.items() if r["evaluation_errors"] or r.get("harbor_exit_code") or not r["n_trials"]}
    if failed:
        print(
            f"{', '.join(failed)}: unscored trials, no trials, or a failed harbor run (see "
            f"evaluation_errors in {work_dir}/summary.json): those scores are incomplete.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
