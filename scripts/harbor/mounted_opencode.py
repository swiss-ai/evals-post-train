"""Harbor's OpenCode agent, taken from the OpenSandbox server's read-only mount instead of installed in every trial.

Upstream's install downloads Node and `npm i -g opencode-ai` in each task sandbox, which under load runs past the
agent setup timeout, and without a version pin takes whatever is @latest. The server mounts one self-contained binary
into every sandbox (like chisel, see model_tunnel.py): nothing to download, and every trial runs the same version.
run.py uses this agent for `--agent opencode --sandbox opensandbox`; other sandboxes keep upstream's install.
"""

from harbor.agents.installed.opencode import OpenCode
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

# What the OpenSandbox server mounts (checked in a sandbox on 2026-12-02); bump together with the server's mount.
OPENCODE_VERSION = "1.17.11"
MOUNTED_BINARY = f"/opt/rl-tools/opencode/{OPENCODE_VERSION}/opencode"

# At startup OpenCode installs its plugin library into its config directory, in the background, with its built-in npm,
# and that install's memory can outgrow the sandbox: the kernel then kills OpenCode (exit 137; reproduced with 1.17.11 in
# 4 GB SWE-bench sandboxes). It skips the install when the directory has node_modules and a lock file listing the
# library, so both are put there, empty: we use no plugins. Tied to 1.17.11's check (packages/core/src/npm.ts).
SKIP_PLUGIN_INSTALL = (
    "mkdir -p ~/.config/opencode/node_modules && "
    """echo '{"packages":{"":{"dependencies":{"@opencode-ai/plugin":"*"}}}}' > ~/.config/opencode/package-lock.json"""
)

# What a failed run leaves behind, to tell why a process died (exit 137 is a kill: by the kernel, or by whoever ran it).
# Both files go to the agent's log directory, which Harbor downloads with the trial.
_RSS = "for p in /proc/[0-9]*; do awk '/^Name:/{n=$2} /^VmRSS:/{print $2, n}' $p/status 2>/dev/null; done | sort -rn | head -5"
MEMORY_SAMPLER = (
    "nohup sh -c 'while :; do echo \"== $(date -u +%T) $(grep MemAvailable /proc/meminfo)\"; "
    + _RSS.replace("'", "'\\''")
    + "; sleep 2; done' > {log}/memory.log 2>&1 &"
)
DIAGNOSTICS = (
    "{{ date -u; echo '--- dmesg'; dmesg 2>&1 | tail -n 60; echo '--- cgroup'; "
    "for f in /sys/fs/cgroup/memory.events /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory.peak /sys/fs/cgroup/memory.current; "
    "do echo \"$f: $(cat $f 2>&1 | tr '\\n' ' ')\"; done; echo '--- meminfo'; head -n 5 /proc/meminfo; "
    "echo \"overcommit_memory: $(cat /proc/sys/vm/overcommit_memory)\"; echo '--- biggest processes (kB)'; "
    + _RSS.replace("{", "{{").replace("}", "}}")
    + "; }} > {log}/diagnostics.txt 2>&1"
)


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
        await self.exec_as_agent(environment, command=SKIP_PLUGIN_INSTALL)  # in the home of the user who runs it

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        log = self.environment_logs_dir.as_posix()
        await self._best_effort(environment, MEMORY_SAMPLER.replace("{log}", log), "start the memory sampler")
        try:
            await super().run(instruction, environment, context)
        except Exception:
            await self._best_effort(environment, DIAGNOSTICS.format(log=log), "save diagnostics")
            raise

    async def _best_effort(self, environment: BaseEnvironment, command: str, what: str) -> None:
        """As root (dmesg needs it). Diagnostics must never change a trial's outcome."""
        try:
            await self.exec_as_root(environment, command=command, timeout_sec=60)
        except Exception as exc:
            self.logger.warning(f"could not {what}: {exc}")
