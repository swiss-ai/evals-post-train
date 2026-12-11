import re
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# lmms-eval (scripts/lmms_eval) keeps its own default: it is maintained separately.
EXCLUDED = ("scripts/lmms_eval/",)


class CacheRootTest(unittest.TestCase):
    def test_every_default_cache_root_is_under_evals_post_train(self) -> None:
        # One default for EVAL_ENV_CACHE_ROOT: $SCRATCH/evals-post-train/eval-envs. A bare .../eval-envs would
        # put that script's caches next to, not inside, everyone else's.
        files = subprocess.run(["git", "ls-files", "scripts", "docs"], cwd=REPO, capture_output=True, text=True,
                               check=True).stdout.split()
        stray = []
        for name in files:
            if name.startswith(EXCLUDED) or not (REPO / name).is_file():
                continue
            for number, line in enumerate((REPO / name).read_text(errors="ignore").splitlines(), 1):
                if re.search(r"(?<!evals-post-train/)eval-envs", line):
                    stray.append(f"{name}:{number}: {line.strip()}")
        self.assertEqual(stray, [])


if __name__ == "__main__":
    unittest.main()
