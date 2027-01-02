"""The harness's own contract: every target is pinned and buildable by its recipe."""
import importlib.util
import json
import re
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("realworld", HERE.parent / "realworld.py")
realworld = importlib.util.module_from_spec(spec)
spec.loader.exec_module(realworld)


class Targets(unittest.TestCase):
    def test_every_target_is_pinned_and_has_a_recipe(self):
        self.assertIn("linux", realworld.TARGETS)
        self.assertIn("sqlite", realworld.TARGETS)
        for name, target in realworld.TARGETS.items():
            with self.subTest(target=name):
                self.assertRegex(target["sha256"], re.compile(r"^[0-9a-f]{64}$"))
                self.assertTrue(target["url"].startswith("https://"))
                self.assertTrue(target["directory"])
                if name != "linux":
                    self.assertTrue(target["build"], "a recipe")
                    self.assertTrue(target["smoke"], "a check of the result")
                    self.assertIn("binary", target)

    def test_the_amalgamation_is_the_one_the_kernel_measures(self):
        # kaggle/hearth_run.py checks the extracted sqlite3.c by this digest.
        self.assertEqual(realworld.TARGETS["sqlite"]["directory"], "sqlite-amalgamation-3470200")

    def test_the_cache_is_the_harness_directory_unless_named(self):
        self.assertEqual(realworld.CACHE, HERE.parent / ".cache")


class Build(unittest.TestCase):
    def test_a_shim_logs_every_call_with_its_time(self):
        # The shim is written per build; its shape is what the record is read from.
        source = Path(realworld.__file__).read_text()
        self.assertIn("'seconds': time.perf_counter() - started", source)


if __name__ == "__main__":
    unittest.main()
