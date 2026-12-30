"""Offline tests for scripts/common/sandbox_apt.py (EOL Debian bullseye apt archive repointing)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.common import agent_egress, sandbox_apt


class SandboxAptTest(unittest.TestCase):
    def _run_fix(self, etc: Path) -> subprocess.CompletedProcess:
        cmd = sandbox_apt.fix_eol_apt_sources_command(str(etc))
        return subprocess.run(["sh", "-c", cmd], capture_output=True, text=True)

    def test_default_command_passes_sh_syntax_check(self):
        proc = subprocess.run(["sh", "-n", "-c", sandbox_apt.FIX_EOL_APT_SOURCES_COMMAND], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_repoints_debian_bullseye_sources_and_disables_valid_until(self):
        with tempfile.TemporaryDirectory() as tmp:
            etc = Path(tmp)
            (etc / "os-release").write_text('PRETTY_NAME="Debian GNU/Linux 11 (bullseye)"\nID=debian\nVERSION_CODENAME=bullseye\n')
            apt = etc / "apt"
            (apt / "sources.list.d").mkdir(parents=True)
            sources_list = apt / "sources.list"
            sources_list.write_text(
                "deb http://deb.debian.org/debian bullseye main\n"
                "deb http://deb.debian.org/debian-security bullseye-security main\n"
                "deb https://security.debian.org/debian-security bullseye-security main\n"
                "deb http://deb.debian.org/debian bullseye-updates main\n"
            )
            extra_list = apt / "sources.list.d" / "extra.list"
            extra_list.write_text("deb https://deb.debian.org/debian bullseye contrib\n")
            deb822 = apt / "sources.list.d" / "debian.sources"
            deb822.write_text("Types: deb\nURIs: http://deb.debian.org/debian\nSuites: bullseye\nComponents: main\n")
            custom = apt / "sources.list.d" / "custom.list"
            custom.write_text("deb https://mirror.example.org/debian bullseye main\n")

            proc = self._run_fix(etc)
            self.assertEqual(proc.returncode, 0, proc.stderr)

            expected = (
                "deb http://archive.debian.org/debian bullseye main\n"
                "deb http://archive.debian.org/debian-security bullseye-security main\n"
                "deb http://archive.debian.org/debian-security bullseye-security main\n"
                "deb http://archive.debian.org/debian bullseye-updates main\n"
            )
            self.assertEqual(sources_list.read_text(), expected)
            self.assertEqual(extra_list.read_text(), "deb http://archive.debian.org/debian bullseye contrib\n")
            self.assertEqual(
                deb822.read_text(),
                "Types: deb\nURIs: http://archive.debian.org/debian\nSuites: bullseye\nComponents: main\n",
            )
            self.assertEqual(custom.read_text(), "deb https://mirror.example.org/debian bullseye main\n")
            conf = apt / "apt.conf.d" / "99archive-no-valid-until"
            self.assertEqual(conf.read_text(), 'Acquire::Check-Valid-Until "false";\n')

            # Idempotent on a second run.
            proc2 = self._run_fix(etc)
            self.assertEqual(proc2.returncode, 0, proc2.stderr)
            self.assertEqual(sources_list.read_text(), expected)

    def test_handles_quoted_os_release_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            etc = Path(tmp)
            (etc / "os-release").write_text('ID="debian"\nVERSION_CODENAME="bullseye"\n')
            apt = etc / "apt"
            apt.mkdir()
            sources = apt / "sources.list"
            sources.write_text("deb http://deb.debian.org/debian bullseye main\n")

            proc = self._run_fix(etc)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(sources.read_text(), "deb http://archive.debian.org/debian bullseye main\n")

    def test_leaves_active_debian_and_non_debian_images_untouched(self):
        cases = [
            "ID=debian\nVERSION_CODENAME=bookworm\n",
            "ID=debian\nVERSION_CODENAME=trixie\n",
            "ID=ubuntu\nVERSION_CODENAME=jammy\n",
            "ID=alpine\nVERSION_ID=3.20\n",
            None,
        ]
        for os_release in cases:
            with tempfile.TemporaryDirectory() as tmp:
                etc = Path(tmp)
                if os_release is not None:
                    (etc / "os-release").write_text(os_release)
                apt = etc / "apt"
                apt.mkdir()
                sources = apt / "sources.list"
                original = "deb http://deb.debian.org/debian bookworm main\n"
                sources.write_text(original)

                proc = self._run_fix(etc)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(sources.read_text(), original)
                self.assertFalse((apt / "apt.conf.d" / "99archive-no-valid-until").exists())

    def test_swe_bench_allowlist_includes_archive_debian_org(self):
        self.assertIn("archive.debian.org", agent_egress.allowed_hosts("swe_bench"))


if __name__ == "__main__":
    unittest.main()
