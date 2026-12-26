"""Harbor's Hermes agent, adapted for Hermes v1.x releases.

Harbor 0.25.0's built-in Hermes installer runs `hermes version` (removed in Hermes v1.0+, which uses
`hermes --version`), installs browser and computer-use drivers unused in CLI tasks (cua-driver fails
on headless task images without libXi.so.6), and leaves HERMES_HOME unset during install.sh so the
first run against HERMES_HOME=/tmp/hermes re-prepares the Python runtime.

At high trial concurrency (e.g. 500 OpenSandbox microVMs), launching `install.sh` simultaneously in
every sandbox sends hundreds of concurrent clones of NousResearch/hermes-agent (~120 MB each) from
one egress IP, tripping GitHub rate limits (`fatal: could not read Username for 'https://github.com'`)
and setup timeouts. We cap concurrent installs per process (default 16, overridable via
`HERMES_INSTALL_CONCURRENCY`), retry transient failures with backoff after releasing the install
slot, and raise the setup timeout so queued trials do not time out waiting for a slot.
"""

import asyncio
import os
import shlex
import weakref
from contextlib import asynccontextmanager

from harbor.agents.installed.hermes import Hermes
from harbor.environments.base import BaseEnvironment

DEFAULT_INSTALL_CONCURRENCY = 16
INSTALL_CONCURRENCY_ENV = "HERMES_INSTALL_CONCURRENCY"
INSTALL_ATTEMPTS = 3
INSTALL_RETRY_BACKOFF_SEC = 15.0
INSTALL_ATTEMPT_TIMEOUT_SEC = 600

_INSTALL_SEMAPHORES: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, tuple[int, asyncio.Semaphore]
] = weakref.WeakKeyDictionary()


def _install_concurrency() -> int:
    raw = os.environ.get(INSTALL_CONCURRENCY_ENV, "").strip()
    if not raw:
        return DEFAULT_INSTALL_CONCURRENCY
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_INSTALL_CONCURRENCY
    return max(0, value)


@asynccontextmanager
async def _install_slot():
    limit = _install_concurrency()
    if limit <= 0:
        yield
        return
    loop = asyncio.get_running_loop()
    cached = _INSTALL_SEMAPHORES.get(loop)
    if cached is None or cached[0] != limit:
        cached = (limit, asyncio.Semaphore(limit))
        _INSTALL_SEMAPHORES[loop] = cached
    async with cached[1]:
        yield


class HermesAgent(Hermes):
    DEFAULT_SETUP_TIMEOUT_SEC = 3600.0

    def get_version_command(self) -> str | None:
        return 'export PATH="$HOME/.local/bin:$PATH"; HERMES_HOME="${HERMES_HOME:-/tmp/hermes}" hermes --version'

    async def install(self, environment: BaseEnvironment) -> None:
        await self.ensure_system_dependencies(
            environment, ("curl", "git", "ripgrep", "xz")
        )
        branch_flag = f" --branch {shlex.quote(self._version)}" if self._version else ""
        for attempt in range(1, INSTALL_ATTEMPTS + 1):
            # On retry, clear any partial/tag-pinned repo checkout so install.sh takes its fresh
            # `git clone --branch <tag>` path (its update path runs `git fetch origin +refs/heads/<tag>`
            # which fails for release tags like v1.0.4). Keep $HERMES_HOME/tools cached.
            cleanup = (
                'rm -rf "$HERMES_HOME/hermes-agent" "$HERMES_HOME"/.hermes-clone-*; '
                if attempt > 1
                else ""
            )
            command = (
                "set -euo pipefail; "
                'export HERMES_HOME="${HERMES_HOME:-/tmp/hermes}" GIT_TERMINAL_PROMPT=0; '
                f"{cleanup}"
                'installer="$(mktemp)"; trap \'rm -f "$installer"\' EXIT; '
                "curl -fsSL --connect-timeout 20 --max-time 60 --retry 5 --retry-delay 5 "
                "https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh "
                '-o "$installer" && '
                f'bash "$installer" --skip-setup --skip-browser --skip-computer-use --hermes-home "$HERMES_HOME"{branch_flag} && '
                'export PATH="$HOME/.local/bin:$PATH" && '
                'mkdir -p "$HERMES_HOME" "$HERMES_HOME/sessions" "$HERMES_HOME/skills" "$HERMES_HOME/memories" && '
                "hermes --version"
            )
            try:
                async with _install_slot():
                    await self.exec_as_agent(
                        environment,
                        command=command,
                        timeout_sec=INSTALL_ATTEMPT_TIMEOUT_SEC,
                    )
                return
            except Exception as exc:
                if attempt >= INSTALL_ATTEMPTS:
                    raise
                delay = INSTALL_RETRY_BACKOFF_SEC * attempt
                self.logger.warning(
                    "Hermes install attempt %d/%d failed (%s); retrying in %.0fs",
                    attempt,
                    INSTALL_ATTEMPTS,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
