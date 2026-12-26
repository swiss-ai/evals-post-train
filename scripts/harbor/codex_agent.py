"""Harbor's Codex agent, adapted for Kata microVMs and Apertus 2 serving.

Harbor 0.25.0's built-in Codex installer uses the 360 s default setup timeout and installs Debian/Ubuntu's
`nodejs` and `npm` packages before immediately replacing them with nvm + Node 22. Under OpenSandbox load,
that regularly trips AgentSetupTimeoutError at 360 s.

At runtime, Harbor passes `--enable unified_exec`, and Codex 0.174+ injects mid-conversation `role: "developer"`
`<command_sessions>` updates whenever a shell command runs past the initial yield window. Apertus 2's
conversation validator rejects non-leading system/developer messages with HTTP 400, so we pass
`--disable command_sessions_world_state` (keeping `unified_exec` PTY sessions and `write_stdin` intact while
suppressing `<command_sessions>` developer updates).
"""

from harbor.agents.installed.codex import Codex
from harbor.environments.base import BaseEnvironment


class CodexAgent(Codex):
    DEFAULT_SETUP_TIMEOUT_SEC = 1200.0

    def __init__(self, *args, view_image: bool | str = True, **kwargs):
        if isinstance(view_image, str):
            norm = view_image.strip().lower()
            if norm in ("true", "1", "yes"):
                self._view_image = True
            elif norm in ("false", "0", "no"):
                self._view_image = False
            else:
                raise ValueError(f"invalid view_image value {view_image!r}: expected true or false")
        else:
            self._view_image = bool(view_image)
        super().__init__(*args, **kwargs)

    async def install(self, environment: BaseEnvironment) -> None:
        if await self._installed_codex_satisfies_version(environment):
            self.logger.debug("Codex is already available at the requested version")
            return

        await self.ensure_system_dependencies(environment, ("curl", "bash", "ripgrep"))
        version_spec = f"@{self._version}" if self._version else "@latest"
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                "if ldd --version 2>&1 | grep -qi musl || [ -f /etc/alpine-release ]; then"
                "  command -v npm >/dev/null 2>&1 || apk add --no-cache nodejs npm;"
                f"  npm install -g @openai/codex{version_spec};"
                " else"
                "  curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | bash &&"
                '  export NVM_DIR="$HOME/.nvm" &&'
                '  \\. "$NVM_DIR/nvm.sh" || true &&'
                "  command -v nvm &>/dev/null || { echo 'Error: NVM failed to load' >&2; exit 1; } &&"
                "  nvm install 22 && nvm alias default 22 && npm -v &&"
                f"  npm install -g @openai/codex{version_spec};"
                " fi && "
                "codex --version"
            ),
            env={"NVM_NODEJS_ORG_MIRROR": "https://nodejs.org/dist"},
        )
        await self.exec_as_root(
            environment,
            command=(
                "for bin in node codex; do"
                '  BIN_PATH="$(which "$bin" 2>/dev/null || true)";'
                '  if [ -n "$BIN_PATH" ] && [ "$BIN_PATH" != "/usr/local/bin/$bin" ]; then'
                '    ln -sf "$BIN_PATH" "/usr/local/bin/$bin";'
                "  fi;"
                " done"
            ),
        )

    def _patch_command(self, command: str) -> str:
        flags = "--enable unified_exec --disable command_sessions_world_state "
        if not self._view_image:
            flags += "--disable view_image "
        return command.replace("--enable unified_exec ", flags, 1)

    async def exec_as_agent(self, environment: BaseEnvironment, *args, **kwargs):
        if "command" in kwargs and isinstance(kwargs["command"], str):
            kwargs["command"] = self._patch_command(kwargs["command"])
        elif args and isinstance(args[0], str):
            args = (self._patch_command(args[0]), *args[1:])
        return await super().exec_as_agent(environment, *args, **kwargs)
