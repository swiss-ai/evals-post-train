"""Harbor's OpenCode agent, taken from the OpenSandbox server's read-only mount instead of installed in every trial.

Upstream's install downloads Node and `npm i -g opencode-ai` in each task sandbox, which under load runs past the
agent setup timeout, and without a version pin takes whatever is @latest. The server mounts one self-contained binary
into every sandbox (like chisel, see model_tunnel.py): nothing to download, and every trial runs the same version.
run.py uses this agent for `--agent opencode --sandbox opensandbox`; other sandboxes keep upstream's install.
"""

from harbor.agents.installed.opencode import OpenCode
from harbor.environments.base import BaseEnvironment

# What the OpenSandbox server mounts (checked in a sandbox on 2026-12-02); bump together with the server's mount.
OPENCODE_VERSION = "1.17.11"
MOUNTED_BINARY = f"/opt/rl-tools/opencode/{OPENCODE_VERSION}/opencode"


class MountedOpenCode(OpenCode):
    def get_version_command(self) -> str:
        return "opencode --version"

    async def install(self, environment: BaseEnvironment) -> None:
        if self._version not in (None, OPENCODE_VERSION):
            raise ValueError(f"the sandbox mounts OpenCode {OPENCODE_VERSION}, not {self._version}: drop --agent-kwarg version=")
        # A link on PATH, which upstream's run command calls as `opencode`.
        await self.exec_as_root(
            environment,
            command=f"if [ ! -x {MOUNTED_BINARY} ]; then echo 'no OpenCode mounted at {MOUNTED_BINARY}' >&2; exit 1; fi; "
            f"ln -sf {MOUNTED_BINARY} /usr/local/bin/opencode && opencode --version",
        )
