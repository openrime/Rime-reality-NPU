"""Check release inputs, including sanitized board receipts and binary fixtures."""
import os
from pathlib import Path
import re
import subprocess
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
HOST_PATH = re.compile(rb"(?:/(?:home|Users|root)/|[A-Z]:[\\/]+Users[\\/]+)", re.I)
RECEIPT_INTERNAL = re.compile(rb"tome|s4_silicon|n2_v10p3", re.I)


def release_files():
    if (REPO_ROOT / ".git").exists():
        names = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO_ROOT)
        yield from (Path(name.decode("utf-8")) for name in names.split(b"\0") if name)
        return
    # Source archives have no index. Prune visitor environments before walking.
    for root, dirs, names in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in {".venv", "build", "sim_build", "__pycache__", ".pytest_cache"}]
        for name in names:
            rel = (Path(root) / name).relative_to(REPO_ROOT)
            if rel != Path("SHA256SUMS"):
                yield rel


class CleanroomHygieneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = set(release_files())

    def test_no_forbidden_root_clutter_or_papers_dir(self):
        self.assertIn(Path("release/SOURCE_MANIFEST.json"), self.files)
        forbidden = {"papers", "PROVENANCE_MANIFEST.json", "PROVENANCE_MANIFEST.sha256", "SHA256SUMS"}
        self.assertFalse({p.parts[0] for p in self.files} & forbidden)

    def test_no_host_home_paths_in_sources_or_docs(self):
        for rel in sorted(self.files):
            payload = (REPO_ROOT / rel).read_bytes()
            self.assertIsNone(HOST_PATH.search(payload), f"Host path in {rel}")
            if rel.parts[:2] == ("benchmarks", "receipts"):
                self.assertIsNone(RECEIPT_INTERNAL.search(payload), f"Internal identifier in {rel}")

    def test_no_pycache_or_stray_binaries_in_source_trees(self):
        self.assertFalse([p for p in self.files if "__pycache__" in p.parts
                          or p.suffix in {".pyc", ".o", ".ko", ".so", ".a"}])

    def test_pure_apache_2_zero_gpl_code_in_repository(self):
        self.assertFalse((REPO_ROOT / "LICENSES" / "GPL-2.0-only.txt").exists())
        self.assertFalse((REPO_ROOT / "runtime" / "driver").exists())
        spdx_gpl = re.compile(rb"SPDX-License-Identifier:\s*GPL-2\.0", re.I)
        for rel in sorted(self.files):
            if rel.parts[:1] == ("tests",):
                continue
            payload = (REPO_ROOT / rel).read_bytes()
            self.assertIsNone(spdx_gpl.search(payload), f"Forbidden GPL SPDX header in {rel}")


if __name__ == "__main__":
    unittest.main()
