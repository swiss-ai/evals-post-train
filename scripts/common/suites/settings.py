"""What a suite says about one row, saved in the run folder at launch so an export reads what the run was given."""

import json
import shlex
import subprocess
from pathlib import Path

from scripts.common.suites.flags import flags_for, sampling_for
from scripts.common.suites.schema import REPO_ROOT, setup


def row_settings(suite, setup_name, bench):
    """The row's settings under the setup as strings, from this checkout."""
    chosen = setup(suite, setup_name)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, universal_newlines=True)
    values = {
        "suite": suite["name"],
        "suite_commit": commit.stdout.strip(),
        "suite_setup": setup_name,
        "suite_label": bench["label"],
        "suite_group": bench.get("group"),
        "suite_task": bench["task"],
        "suite_framework": bench["framework"],
        "suite_repeats": bench["repeats"],
        "suite_metric": bench["metric"]["label"],
        "suite_sampling_profile": sampling_for(suite, setup_name, bench["task"]),
        "suite_reasoning_effort": chosen.get("reasoning_effort"),
        # `{helper_url}` stays a placeholder: the endpoint of a launch is not part of the suite.
        "suite_launcher_flags": shlex.join(flags_for(suite, setup_name, bench["task"])),
        "suite_task_args": bench.get("task_args"),
        "suite_judge_env": bench.get("env"),
        "suite_tokenizer": chosen.get("tokenizer"),
        "suite_serving_args": chosen.get("serving"),
        # How the suite serves this setup; a run against a deployed endpoint did not use it.
        "suite_launch": chosen.get("launch"),
    }
    return {key: value if isinstance(value, str) else json.dumps(value, sort_keys=True)
            for key, value in values.items() if value not in (None, "")}


def settings_file(run_dir, task):
    return Path(run_dir) / "suite_settings" / f"{task.replace('/', '-')}.json"


def save_settings(run_dir, suite, setup_name, bench):
    """Write the row's settings into the run folder; a later launch of the row replaces them."""
    path = settings_file(run_dir, bench["task"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row_settings(suite, setup_name, bench), indent=2) + "\n")
