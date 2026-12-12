"""convert_apertus2_checkpoint.sbatch's checks before it starts a container."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/megatron_convert/convert_apertus2_checkpoint.sbatch"


class ConvertApertus2ChecksTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.load = self.root / "iter_0000001"
        self.save = self.root / "hf"
        self.load.mkdir()

    def run_script(self, **env):
        clean = {"PATH": os.environ["PATH"], **env}
        return subprocess.run(
            ["bash", str(SCRIPT), str(self.load), str(self.save)],
            cwd=self.root, env=clean, capture_output=True, text=True,
        )

    def test_finished_export_is_skipped(self):
        self.save.mkdir()
        (self.save / "conversion_info.json").write_text("{}")
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("already exists", result.stdout)

    def test_a_directory_that_is_not_torch_dist_is_refused(self):
        result = self.run_script()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("common.pt", result.stderr)

    def test_a_non_empty_output_is_refused_and_kept(self):
        (self.load / "common.pt").write_text("")
        (self.root / "tokenizer.json").write_text("{}")
        (self.root / "image.sqsh").write_text("")
        self.save.mkdir()
        (self.save / ".export_incomplete").write_text("")
        result = self.run_script(TOKENIZER_DIR=str(self.root), APERTUS2_HF_IMAGE=str(self.root / "image.sqsh"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not empty", result.stderr)
        self.assertTrue((self.save / ".export_incomplete").exists())


if __name__ == "__main__":
    unittest.main()
