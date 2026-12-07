"""Harbor's OpenHands agent, with OpenHands' Python and the task's kept apart.

OpenHands is installed into its own venv in the task's sandbox. Its local runtime then puts that venv's site-packages on
PYTHONPATH and its bin directory on PATH for every subprocess, the agent's shell included. The task's Python imports
OpenHands' packages instead of its own (SWE-bench's scikit-learn and astropy images cannot import numpy), so the agent
cannot run the code it changes; the verifier, in a shell of its own, does not see any of it. The runtime itself needs
neither: it starts its server and Jupyter with the venv's interpreter. So the two lines are removed after the install.

The other way round, Harbor starts OpenHands in the task's repository with `python -m`, which puts that directory first on
sys.path: in psf/requests' repository OpenHands imports the task's old `requests`, which needs a module Python 3.13 no
longer has, and the install fails. So it is started with -P, which leaves the directory out.

With --agent-kwarg send_reasoning=true, each earlier tool-call turn also goes back to the model with the reasoning it
came with (`reasoning_content`). OpenHands 1.2.0 drops it, while the Apertus 2 format keeps all earlier thinking in
context, and Chonk repeats itself more without it. Off by default: many models expect old thinking to be gone.
"""

import shlex

from harbor.agents.installed.openhands import OpenHands, OpenHandsOptions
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

# (file in openhands/, a line of openhands-ai 1.2.0 found exactly once, what goes after it)
REASONING_EDITS = (
    ("core/message.py", "    force_string_serializer: bool = False\n",
     "    reasoning_content: str | None = None\n"),
    ("core/message.py", "        \"\"\"\n        # an assistant message calling a tool\n",
     "        if self.reasoning_content:\n            message_dict['reasoning_content'] = self.reasoning_content\n"),
    ("memory/conversation_memory.py", "                tool_calls=assistant_msg.tool_calls,\n",
     "                reasoning_content=(getattr(assistant_msg, 'provider_specific_fields', None) or {}).get('reasoning')\n"
     "                or getattr(assistant_msg, 'reasoning_content', None),\n"),
)
REASONING_PATCH = f"""
import pathlib, openhands
root = pathlib.Path(openhands.__file__).parent
for name, anchor, added in {REASONING_EDITS!r}:
    path = root / name
    text = path.read_text()
    if text.count(anchor) != 1:
        raise SystemExit(f"cannot send reasoning back: {{text.count(anchor)}} of {{anchor!r}} in {{path}}")
    path.write_text(text.replace(anchor, anchor + added))
"""


class IsolatedOpenHandsOptions(OpenHandsOptions):
    send_reasoning: bool = False  # Harbor refuses an --agent-kwarg that its agent's options do not declare


class IsolatedOpenHands(OpenHands):
    options_model = IsolatedOpenHandsOptions

    async def install(self, environment: BaseEnvironment) -> None:
        await super().install(environment)
        # -I: this runs in the task's working directory, whose files must not stand in for the installed package.
        await self.exec_as_agent(environment, command=f"{VENV_PYTHON} -I -c {shlex.quote(PATCH)}")
        if self.options.send_reasoning:
            await self.exec_as_agent(environment, command=f"{VENV_PYTHON} -I -c {shlex.quote(REASONING_PATCH)}")

    async def exec_as_agent(self, environment: BaseEnvironment, command: str, *args, **kwargs):
        return await super().exec_as_agent(environment, command.replace(START, SAFE_START), *args, **kwargs)
