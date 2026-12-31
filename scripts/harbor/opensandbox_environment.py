"""Sandbox-per-trial Kata microVMs for Harbor, through an OpenSandbox server (`--sandbox opensandbox`).

Harbor's OpenSandboxEnvironment does the sandbox lifecycle, exec and file transfer. On top of it:

- Every sandbox gets an explicit network policy, because a sandbox created without one has open
  internet whatever the task asked for. The task's policy is what is sent: public is
  defaultAction allow, no-network is deny, and an allowlist is deny plus an allow rule per entry.
  Hostnames and wildcard hostnames are enforced by the egress sidecar, which a NetworkPolicy
  cannot do. Harbor changes the policy between phases (a task set up with network, then cut off
  for its agent and verifier): the whole policy is replaced at the sidecar (the SDK can only
  patch rules, not defaultAction) and read back. Connections opened before a change outlive it.
- vm.overcommit_memory is 1 in the microVM, whose RAM is only the task's memory limit: memory
  allocations then behave as in a container on a large node (see _allow_overcommit).
- With --sandbox-storage-request and --sandbox-cpu-request (run.py) a sandbox asks for that much
  ephemeral storage or CPU: requests, not limits (the task's CPU limit stays intact; Harbor sends no
  disk setting, and the task's storage_mb stays unused).
- A command's output is rebuilt from its lines (the server streams one message per line, without
  the newline).
- A command whose stream ended without a result raises: Harbor's exec would report exit code 0, so
  a dropped connection during verification could look like a passing test run.
- Sandboxes are created with secure_access (per-sandbox access credentials, which the SDK sends
  with each call): Breithorn's server refuses sandboxes without it.
- On the Kata endpoint, Docker Hub is not pulled from directly: it answers 429 to many pulls, and
  AWS Public ECR rate-limits high-concurrency pulls too. Images listed in configs/image_copies.json
  (SWE-bench Verified, Terminal-Bench 2, Terminal-Bench 4, Multi-SWE-bench, DeepSWE) come from our
  copies in the cluster's registry, pinned by digest (image_copies in configs/endpoints.json); other
  Docker Hub images come through its pull-through cache (docker_hub_mirror).
- Sandboxes carry created-by=<user name> and the sandbox-run=<OPENSANDBOX_RUN_LABEL> metadata (set per run by run.py), and
  delete_run_sandboxes (scripts/common/opensandbox_sandbox.py) removes what a run left behind.

OpenSandbox cannot build images: a task without [environment].docker_image has its Dockerfile
replayed in the sandbox (scripts/common/dockerfile_replay.py, as for --sandbox k8s), and later
commands get the replayed ENV, WORKDIR and USER. The replay needs network: the sandbox is created
public and gets the task's policy once the replay is done.

With --model-tunnel (run.py) the agent's sandbox also gets a reverse tunnel to the model server
(scripts/harbor/model_tunnel.py), for agents that run inside the sandbox.

The server is OPENSANDBOX_DOMAIN with OPENSANDBOX_API_KEY. It decides the container runtime, so
this must be a Kata endpoint: a gVisor one rejects every network policy with HTTP 400.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

from harbor.environments.base import ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.environments.definition import effective_exec_cwd
from harbor.environments.opensandbox import OpenSandboxEnvironment
from harbor.models.task.config import NetworkMode, NetworkPolicy
from opensandbox import Sandbox
from opensandbox.models.sandboxes import NetworkPolicy as SandboxNetworkPolicy
from opensandbox.models.sandboxes import NetworkRule

# delete_run_sandboxes: shared with the EvalScope runner, imported from here by run.py.
from scripts.common.opensandbox_sandbox import (  # noqa: F401
    OVERCOMMIT_COMMAND,
    RUN_LABEL_ENV,
    save_sandbox_logs,
    RUN_LABEL_KEY,
    USE_SERVER_PROXY,
    delete_run_sandboxes,
    joined_lines,
    parse_passwd_lookup,
    passwd_lookup_command,
    replace_egress_policy,
    sandbox_metadata,
    user_home_env,
)
from scripts.common.dockerfile_replay import DockerfileReplay, ImageConfig
from scripts.common.sandbox_apt import FIX_EOL_APT_SOURCES_COMMAND
from scripts.harbor.model_tunnel import ModelTunnel, ModelTunnelConfig

# Creating a sandbox can wait on a pull of a several-GB image (the SDK's default request is 30 s).
REQUEST_TIMEOUT_SEC = 300
READY_TIMEOUT_SEC = 1800
# The pause between readiness checks of a new sandbox. A check that gets 503 is several requests,
# and with hundreds of sandboxes waiting, Harbor's 2 s adds up to tens of requests a second.
HEALTH_POLL_SEC = 10
STORAGE_REQUEST_ENV = "OPENSANDBOX_STORAGE_REQUEST"
CPU_REQUEST_ENV = "OPENSANDBOX_CPU_REQUEST"
DOCKER_HUB_MIRROR_ENV = "OPENSANDBOX_DOCKER_HUB_MIRROR"
IMAGE_COPIES_ENV = "OPENSANDBOX_IMAGE_COPIES"
# Docker Hub repository -> the digest of our copy of its :latest.
IMAGE_COPIES_FILE = Path(__file__).resolve().parents[2] / "configs" / "image_copies.json"
DELETE_ABANDONED_TIMEOUT_SEC = 60


def sandbox_network_policy(policy: NetworkPolicy) -> SandboxNetworkPolicy:
    """Public is defaultAction allow; no-network is deny; an allowlist is deny plus allow rules."""
    if policy.network_mode == NetworkMode.PUBLIC:
        return SandboxNetworkPolicy(defaultAction="allow", egress=[])
    rules = [NetworkRule(action="allow", target=str(host)) for host in policy.allowed_hosts]
    return SandboxNetworkPolicy(defaultAction="deny", egress=rules)


async def delete_abandoned_sandbox(metadata: dict[str, str], config: Any) -> None:
    """Deletes the sandbox of a create that failed. A request that timed out leaves it queued at
    the server, with no id for Harbor to delete, while new requests join the queue behind it.
    Never raises: the create's own error is the one to report."""
    try:
        await asyncio.wait_for(
            delete_run_sandboxes(
                metadata[RUN_LABEL_KEY], config.domain, config.api_key, {"session_id": metadata["session_id"]}
            ),
            DELETE_ABANDONED_TIMEOUT_SEC,
        )
    except Exception as error:
        logging.getLogger(__name__).warning(
            "could not delete the sandbox of a failed create (session_id=%s): %r", metadata.get("session_id"), error
        )


def mirrored_image(image: str, mirror: str) -> str:
    """A Docker Hub image's name at the pull-through cache `mirror`; another registry's image as it is."""
    first, slash, rest = image.partition("/")
    if slash and first in ("docker.io", "index.docker.io", "registry-1.docker.io"):
        image = rest
    elif slash and ("." in first or ":" in first or first == "localhost"):
        return image
    # Official images ("debian") live under library/.
    return f"{mirror}/{image}" if "/" in image else f"{mirror}/library/{image}"


def copied_image(image: str, project: str) -> str | None:
    """Our copy of an image in the registry project `project`, by digest; None if there
    is none. Keys in IMAGE_COPIES_FILE omit `:latest`, keep explicit tags (`repo:tag`) and digests
    (`repo:tag@sha256:...`), put official Docker Hub images under `library/`, and keep external
    registry hostnames (e.g. `public.ecr.aws/...`)."""
    first, slash, rest = image.partition("/")
    if slash and first in ("docker.io", "index.docker.io", "registry-1.docker.io"):
        image = rest
    ref = image.removesuffix(":latest")
    if "/" not in ref:
        ref = f"library/{ref}"
    digest = json.loads(IMAGE_COPIES_FILE.read_text()).get(ref)
    if not digest:
        return None
    head, slash, tail = ref.split("@", 1)[0].rpartition("/")
    tail = tail.split(":", 1)[0]
    repository = f"{head}/{tail}" if slash else tail
    return f"{project}/{repository}@{digest}"


class SecureSandbox(Sandbox):
    """Sandbox.create with secure_access, which Harbor's environment doesn't pass, and without
    leaving a sandbox behind when it fails; also the resource requests of
    $OPENSANDBOX_STORAGE_REQUEST and $OPENSANDBOX_CPU_REQUEST."""

    @classmethod
    async def create(cls, *args: Any, **kwargs: Any) -> Sandbox:
        storage = os.environ.get(STORAGE_REQUEST_ENV)
        cpu = os.environ.get(CPU_REQUEST_ENV)
        if storage or cpu:
            # Requests replace the server's defaults as a whole: unspecified fields stay at their limits.
            requests = dict(kwargs["resource"])
            if storage:
                requests["ephemeral-storage"] = storage
            if cpu:
                requests["cpu"] = cpu
            kwargs["resource_requests"] = requests
        try:
            return await super().create(*args, secure_access=True, **kwargs)
        except BaseException:
            await delete_abandoned_sandbox(kwargs["metadata"], kwargs["connection_config"])
            raise


class KataSandboxEnvironment(OpenSandboxEnvironment):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("use_server_proxy", USE_SERVER_PROXY)
        kwargs.setdefault("request_timeout_sec", REQUEST_TIMEOUT_SEC)
        kwargs.setdefault("ready_timeout_sec", READY_TIMEOUT_SEC)
        kwargs.setdefault("health_check_poll_interval_sec", HEALTH_POLL_SEC)
        kwargs.setdefault("metadata", sandbox_metadata(os.environ[RUN_LABEL_ENV]))
        self._image_ref: str | None = None
        self._image = ImageConfig()
        self._image_uid: int | None = None
        self._image_home: str | None = None
        self._users: dict[str, tuple[int, str | None]] = {}
        self._creation_policy: NetworkPolicy | None = None
        self._model_tunnel: ModelTunnel | None = None
        super().__init__(*args, **kwargs)

    def _load_opensandbox(self) -> dict[str, Any]:
        return {**super()._load_opensandbox(), "Sandbox": SecureSandbox}

    def _validate_definition(self) -> None:
        compose = any((self.environment_dir / name).exists() for name in ("docker-compose.yaml", "docker-compose.yml"))
        if self.task_env_config.docker_image or compose or not self._dockerfile_path.is_file():
            super()._validate_definition()

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        return super().capabilities.model_copy(
            update={
                "network_allowlist": True,
                "network_allowlist_hostnames": True,
                "network_allowlist_wildcard_hostnames": True,
                "network_allowlist_ipv4_addresses": True,
                "network_allowlist_ipv4_cidrs": True,
                "dynamic_network_policy": True,
            }
        )

    async def stop(self, delete: bool) -> None:
        tunnel, self._model_tunnel = self._model_tunnel, None
        if tunnel is not None:
            await tunnel.close()
        # Harbor's stop kills the sandbox, and its logs go with it.
        await save_sandbox_logs(self._sandbox)
        await super().stop(delete)

    async def start(self, force_build: bool) -> None:
        replay = DockerfileReplay(self, force_build)
        exports = await replay.export_stages()
        self._image_ref = replay.image
        # The replay installs packages: it runs with network, as a Docker build does.
        self._creation_policy = NetworkPolicy() if replay.stages else self.network_policy
        await super().start(force_build)
        await self._allow_overcommit()
        await self._fix_eol_apt_sources()
        self._image = await replay.replay(exports)
        if self._image.user:
            self._image_uid, self._image_home = await self._resolve_exec_user(self._image.user)
        if self._creation_policy != self.network_policy:
            await self._apply_network_policy(self.network_policy)
        config = ModelTunnelConfig.from_env()
        # Only the agent's environment: a separate verifier's (session id ..__verifier__..) never calls the model.
        if config is not None and "__verifier__" not in (self.session_id or ""):
            self._model_tunnel = ModelTunnel(
                config, self._tunnel_exec, self._tunnel_endpoint, self.logger, f" [{self.session_id}]"
            )
            await self._model_tunnel.open()

    async def _tunnel_exec(self, command: str, env: dict[str, str] | None) -> tuple[int, str]:
        result = await self.exec(command, cwd="/", env=env, user="root", timeout_sec=60)
        return result.return_code, (result.stdout or "") + (result.stderr or "")

    async def _tunnel_endpoint(self, port: int) -> tuple[str, dict[str, str]]:
        endpoint = await self._sandbox.get_endpoint(port)
        config = self._sandbox.connection_config
        return f"{config.protocol}://{endpoint.endpoint}", endpoint.build_request_headers(config)

    async def _allow_overcommit(self) -> None:
        # The microVM's RAM is the task's memory limit, so Linux's default overcommit heuristic
        # refuses any single allocation above it (malloc returns NULL), where a container on a
        # large node gets it. gpt2-codegolf's reference solution mallocs several GB and touches
        # far less. Always overcommitting, as such a node effectively does, keeps them alike.
        result = await self.exec(OVERCOMMIT_COMMAND, cwd="/", user="root", timeout_sec=60)
        if result.return_code != 0:
            raise RuntimeError(f"sandbox {self.session_id}: setting vm.overcommit_memory failed: {result.stderr.strip()}")

    async def _fix_eol_apt_sources(self) -> None:
        # Debian 11 (bullseye) reached LTS EOL and its security pool returns 404 on deb.debian.org;
        # repoint bullseye images to archive.debian.org before Dockerfile replay or agent install.
        result = await self.exec(FIX_EOL_APT_SOURCES_COMMAND, cwd="/", user="root", timeout_sec=60)
        if result.return_code != 0:
            raise RuntimeError(
                f"sandbox {self.session_id}: fixing EOL Debian apt sources failed: {(result.stderr or '').strip()}"
            )

    def _resolve_image_spec(self, sdk: dict[str, Any]) -> Any:
        # The replay's FROM image, or the task's docker_image (no registry credentials here).
        image, mirror = self._image_ref, os.environ.get(DOCKER_HUB_MIRROR_ENV)
        if not image:
            return image
        copies = os.environ.get(IMAGE_COPIES_ENV)
        copy = copied_image(image, copies) if copies else None
        return copy or (mirrored_image(image, mirror) if mirror else image)

    async def _lookup_user(self, user: str) -> tuple[int, str | None]:
        """Numeric uid and /etc/passwd home for `user` (`name`, `uid`, or `user:group`)."""
        script, is_numeric = passwd_lookup_command(user)
        result = await self.exec(script, cwd="/", user="root", timeout_sec=60)
        if is_numeric:
            return parse_passwd_lookup(user, result.stdout if result.return_code == 0 else "")
        if result.return_code != 0 or not result.stdout.strip():
            raise RuntimeError(f"sandbox {self.session_id}: no uid for user {user}: {(result.stderr or '').strip()}")
        try:
            return parse_passwd_lookup(user, result.stdout)
        except (IndexError, ValueError) as exc:
            raise RuntimeError(f"sandbox {self.session_id}: no uid for user {user}: {result.stdout.strip()}") from exc

    async def _resolve_exec_user(self, user: str | int | None) -> tuple[int | None, str | None]:
        raw = user if user is not None and str(user).split(":", 1)[0] else self.default_user
        if raw is None:
            return self._image_uid, self._image_home
        key = str(raw).split(":", 1)[0]
        if not key:
            return self._image_uid, self._image_home
        if key in ("0", "root"):
            return 0, "/root"
        if key not in self._users:
            self._users[key] = await self._lookup_user(key)
        return self._users[key]

    def _resolve_user(self, user: str | int | None) -> str | int | None:
        resolved = super()._resolve_user(user)
        return self._image_uid if resolved is None else resolved

    def _effective_cwd(self, cwd: str | None) -> str | None:
        return effective_exec_cwd(cwd, self.task_env_config.workdir, self._image.workdir)

    def _build_network_policy(self, sdk: dict[str, Any]) -> Any:
        return sandbox_network_policy(self._creation_policy or self.network_policy)

    async def _apply_network_policy(self, network_policy: NetworkPolicy) -> None:
        await replace_egress_policy(self._sandbox, sandbox_network_policy(network_policy))

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        if not self._sandbox:
            raise RuntimeError("Sandbox not found. Please start the environment first.")
        uid, home = await self._resolve_exec_user(user)
        merged_env = {**user_home_env(uid, home), **self._image.env, **(self._merge_env(env) or {})}
        execution = await self._sandbox.commands.run(
            command,
            opts=self._build_run_command_opts(
                self._load_opensandbox(), cwd, merged_env, timeout_sec, uid
            ),
        )
        return_code = execution.exit_code
        if return_code is None:
            if execution.error is None:
                raise RuntimeError(f"sandbox {self._sandbox.id}: the command's stream ended without a result")
            return_code = 1
        return ExecResult(
            stdout=joined_lines(execution.logs.stdout),
            stderr=joined_lines(execution.logs.stderr),
            return_code=return_code,
        )

