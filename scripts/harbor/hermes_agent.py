"""Harbor's Hermes agent, adapted for Hermes v1.x releases.

Harbor 0.25.0's built-in Hermes installer runs `hermes version` (removed in Hermes v1.0+, which uses
`hermes --version`), installs browser and computer-use drivers unused in CLI tasks (cua-driver fails
on headless task images without libXi.so.6), and leaves HERMES_HOME unset during install.sh so the
first run against HERMES_HOME=/tmp/hermes re-prepares the Python runtime.
"""

from harbor.agents.installed.hermes import Hermes
from harbor.environments.base import BaseEnvironment


class HermesAgent(Hermes):
    def get_version_command(self) -> str | None:
        return 'export PATH="$HOME/.local/bin:$PATH"; HERMES_HOME="${HERMES_HOME:-/tmp/hermes}" hermes --version'

    async def install(self, environment: BaseEnvironment) -> None:
        await self.ensure_system_dependencies(
            environment, ("curl", "git", "ripgrep", "xz")
        )
        branch_flag = f" --branch {self._version}" if self._version else ""
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                'export HERMES_HOME="${HERMES_HOME:-/tmp/hermes}"; '
                "curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh "
                f"| bash -s -- --skip-setup --skip-browser --skip-computer-use --hermes-home \"$HERMES_HOME\"{branch_flag} && "
                'export PATH="$HOME/.local/bin:$PATH" && '
                'mkdir -p "$HERMES_HOME" "$HERMES_HOME/sessions" "$HERMES_HOME/skills" "$HERMES_HOME/memories" && '
                "hermes --version"
            ),
        )
