"""Harbor's OpenHands agent, with OpenHands' Python and the task's kept apart.

OpenHands is installed into its own venv in the task's sandbox. Its local runtime then puts that venv's site-packages on
PYTHONPATH and its bin directory on PATH for every subprocess, the agent's shell included. The task's Python imports
OpenHands' packages instead of its own (SWE-bench's scikit-learn and astropy images cannot import numpy), so the agent
cannot run the code it changes; the verifier, in a shell of its own, does not see any of it. The runtime itself needs
neither: it starts its server and Jupyter with the venv's interpreter. So the two lines are removed after the install.

The other way round, Harbor starts OpenHands in the task's repository with `python -m`, which puts that directory first on
sys.path: in psf/requests' repository OpenHands imports the task's old `requests`, which needs a module Python 3.13 no
longer has, and the install fails. So it is started with -P, which leaves the directory out.
"""

import shlex

from harbor.agents.installed.openhands import OpenHands
from harbor.environments.base import BaseEnvironment

VENV_PYTHON = "/opt/openhands-venv/bin/python"
# As Harbor's install check and run command start it.
START = f"{VENV_PYTHON} -m openhands.core.main"
SAFE_START = f"{VENV_PYTHON} -P -m openhands.core.main"
# openhands/runtime/impl/local/local_runtime.py, as of openhands-ai 1.2.0 (the version the suite rows pin).
LEAKING_LINES = (
    "env['PYTHONPATH'] = os.pathsep.join([code_repo_path, env.get('PYTHONPATH', '')])",
    """env['PATH'] = f'{_python_bin_path()}{os.pathsep}{env.get("PATH", "")}'""",
)
# Runs in the sandbox, with OpenHands' Python. A version without these lines fails the trial: it may leak in another way.
PATCH = f"""
import pathlib, openhands
path = pathlib.Path(openhands.__file__).parent / "runtime/impl/local/local_runtime.py"
lines = path.read_text().splitlines(keepends=True)
for leak in {LEAKING_LINES!r}:
    found = [line for line in lines if line.strip() == leak]
    if len(found) != 1:
        raise SystemExit(f"cannot keep OpenHands' packages out of the task's shell: {{len(found)}} of {{leak!r}} in {{path}}")
    lines.remove(found[0])
path.write_text("".join(lines))
"""


class IsolatedOpenHands(OpenHands):
    async def install(self, environment: BaseEnvironment) -> None:
        await super().install(environment)
        # -I: this runs in the task's working directory, whose files must not stand in for the installed package.
        await self.exec_as_agent(environment, command=f"{VENV_PYTHON} -I -c {shlex.quote(PATCH)}")

    async def exec_as_agent(self, environment: BaseEnvironment, command: str, *args, **kwargs):
        return await super().exec_as_agent(environment, command.replace(START, SAFE_START), *args, **kwargs)
