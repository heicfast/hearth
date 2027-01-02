"""Tests of the clock monitor in the GPU session script.

The session script is loaded from its file because it is written for Kaggle's
runner, which executes it as a script. Its GPU-dependent parts (the command of the
clock monitor, the working directory) are replaced for the tests.
"""

import contextlib
import hashlib
import importlib.util
import io
import json
import tempfile
import time
import unittest
import zipfile
from unittest import mock
from datetime import datetime
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent.parent.parent / "kaggle" / "hearth_run.py"


def load_session(tmp: Path):
    spec = importlib.util.spec_from_file_location("hearth_run", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.WORKING = tmp
    return module


def stamp(epoch_ms: int) -> str:
    """A monitor timestamp in the local time zone for a Unix time in milliseconds."""
    return datetime.fromtimestamp(epoch_ms / 1000).astimezone().strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]


class ClockRows(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hearth-clocks-")
        self.session = load_session(Path(self.tmp.name))
        self.now = round(time.time() * 1000)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name: str, lines: list[str]) -> None:
        (Path(self.tmp.name) / f"{name}-clocks.csv").write_text("\n".join(lines) + "\n")

    def test_parses_device_zero_only_and_keeps_every_field(self):
        self.write("bench", [
            f"{stamp(self.now)}, 0, 1590, 5001, 42.50, 38, 100, 0x0000000000000000",
            f"{stamp(self.now)}, 1, 345, 5001, 10.10, 30, 0, 0x0000000000000001",
            f"{stamp(self.now + 200)}, 0, 795, 5001, 45.00, 40, 100, 0x0000000000000005",
        ])
        rows = self.session.clock_rows("bench")
        self.assertEqual([row["at"] for row in rows], [self.now, self.now + 200])
        self.assertEqual(rows[0], {"at": self.now, "sm_mhz": 1590, "mem_mhz": 5001, "power_w": 42.5, "temperature_c": 38,
                                   "utilisation_pct": 100, "throttle": 0})
        self.assertEqual(rows[1]["sm_mhz"], 795)
        self.assertEqual(rows[1]["throttle"], 0x5)

    def test_nothing_recorded_for_the_device_is_an_error(self):
        self.write("bench", [f"{stamp(self.now)}, 1, 345, 5001, 10.10, 30, 0, 0x0000000000000001"])
        with self.assertRaisesRegex(RuntimeError, "recorded nothing"):
            self.session.clock_rows("bench")


class ClockSummary(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hearth-clocks-")
        self.session = load_session(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_states_are_ranked_and_reasons_are_decoded(self):
        rows = [
            {"at": 0, "sm_mhz": 1590, "mem_mhz": 5001, "power_w": 40.0, "temperature_c": 38, "utilisation_pct": 100, "throttle": 0},
            {"at": 200, "sm_mhz": 1590, "mem_mhz": 5001, "power_w": 45.5, "temperature_c": 41, "utilisation_pct": 100, "throttle": 0x4},
            {"at": 400, "sm_mhz": 795, "mem_mhz": 5001, "power_w": 70.2, "temperature_c": 60, "utilisation_pct": 100, "throttle": 0x24},
            {"at": 600, "sm_mhz": 1590, "mem_mhz": 5001, "power_w": 44.0, "temperature_c": 42, "utilisation_pct": 100, "throttle": 0x4},
        ]
        summary = self.session.clock_summary(rows)
        self.assertEqual(summary["rows"], 4)
        self.assertEqual(list(summary["states"].items()), [
            ("1590 MHz, reasons sw-power-cap", 2),
            ("1590 MHz, reasons none", 1),
            ("795 MHz, reasons sw-power-cap|sw-thermal-slowdown", 1),
        ])
        self.assertEqual(summary["power_w"], [40.0, 70.2])
        self.assertEqual(summary["temperature_c"], [38, 60])


class ClockAtSample(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hearth-clocks-")
        self.session = load_session(Path(self.tmp.name))
        self.row = lambda at, mhz: {"at": at, "sm_mhz": mhz, "mem_mhz": 5001, "power_w": 1.0, "temperature_c": 30,
                                    "utilisation_pct": 0, "throttle": 0}
        self.rows = [self.row(1000, 1590), self.row(1200, 1590), self.row(1400, 795), self.row(1600, 795)]

    def tearDown(self):
        self.tmp.cleanup()

    def test_nearest_row_within_a_second(self):
        self.assertEqual(self.session.clock_at_sample(self.rows, 1005), 1590)
        self.assertEqual(self.session.clock_at_sample(self.rows, 1330), 795)
        self.assertEqual(self.session.clock_at_sample(self.rows, 2400), 795)

    def test_iteration_outside_the_monitor_is_reported_as_unknown(self):
        self.assertIsNone(self.session.clock_at_sample(self.rows, -200))
        self.assertIsNone(self.session.clock_at_sample(self.rows, 3000))


CONTENT = b"int sqlite3_main(void) { return 0; }\n"


class Downloader:
    """Stands in for urllib.request.urlopen; `failures` calls raise before any download."""

    def __init__(self, folder: Path, failures: int = 0):
        archive = folder / "release.zip"
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.writestr("sqlite-amalgamation-3470200/sqlite3.c", CONTENT)
        self.archive = archive
        self.failures = failures
        self.calls = 0
        self.timeouts = []

    def __call__(self, url: str, timeout: float) -> "Downloader":
        self.calls += 1
        self.timeouts.append(timeout)
        if self.calls <= self.failures:
            raise OSError(101, "Network is unreachable")
        return self

    def __enter__(self) -> "Downloader":
        return self

    def __exit__(self, *exception: object) -> None:
        return None

    def read(self) -> bytes:
        return self.archive.read_bytes()


class FetchSqlite(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hearth-sqlite-")
        self.session = load_session(Path(self.tmp.name))
        self.session.SQLITE = Path(self.tmp.name) / "sqlite-amalgamation-3470200" / "sqlite3.c"
        # No amalgamation ships with the source unless a test puts one there.
        self.session.SOURCE = Path(self.tmp.name) / "source"
        # The release the tests download holds a file of their own.
        digest = mock.patch.object(self.session, "SQLITE_SHA256", hashlib.sha256(CONTENT).hexdigest())
        digest.start()
        self.addCleanup(digest.stop)
        log = mock.patch.object(self.session, "log")
        log.start()
        self.addCleanup(log.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def downloads(self, failures: int = 0) -> Downloader:
        """A downloader that writes the release archive and counts its calls."""
        return Downloader(Path(self.tmp.name), failures)

    def test_downloads_and_extracts_the_amalgamation(self):
        download = self.downloads()
        with mock.patch("urllib.request.urlopen", download), mock.patch("time.sleep") as sleep:
            path = self.session.fetch_sqlite()
        self.assertEqual(path, self.session.SQLITE)
        self.assertIn(b"sqlite3_main", path.read_bytes())
        self.assertEqual(download.calls, 1)
        # Each attempt is bounded: a session's GPU time is not to wait on a dead socket.
        self.assertEqual(download.timeouts, [self.session.FETCH_TIMEOUT_SECONDS])
        sleep.assert_not_called()

    def test_the_amalgamation_shipped_with_the_source_is_taken_before_the_network(self):
        shipped = self.session.SOURCE / "sqlite-amalgamation-3470200" / "sqlite3.c"
        shipped.parent.mkdir(parents=True)
        shipped.write_bytes(CONTENT)
        download = self.downloads()
        with mock.patch("urllib.request.urlopen", download), mock.patch("time.sleep"):
            path = self.session.fetch_sqlite()
        self.assertEqual(path.read_bytes(), CONTENT)
        self.assertEqual(download.calls, 0, "nothing was downloaded")

    def test_an_amalgamation_shipped_that_is_not_the_pinned_one_is_refused(self):
        shipped = self.session.SOURCE / "sqlite-amalgamation-3470200" / "sqlite3.c"
        shipped.parent.mkdir(parents=True)
        shipped.write_bytes(b"int other;\n")
        with mock.patch("urllib.request.urlopen", self.downloads()):
            with self.assertRaises(RuntimeError):
                self.session.fetch_sqlite()

    def test_a_download_of_another_file_is_refused(self):
        download = self.downloads()
        digest = mock.patch.object(self.session, "SQLITE_SHA256", "0" * 64)
        with mock.patch("urllib.request.urlopen", download), digest, mock.patch("time.sleep"):
            with self.assertRaises(RuntimeError):
                self.session.fetch_sqlite()

    def test_a_failed_download_is_retried(self):
        download = self.downloads(failures=1)
        with mock.patch("urllib.request.urlopen", download), mock.patch("time.sleep") as sleep:
            path = self.session.fetch_sqlite()
        self.assertIn(b"sqlite3_main", path.read_bytes())
        self.assertEqual(download.calls, 2)
        sleep.assert_called_once_with(self.session.FETCH_RETRY_SECONDS)

    def test_a_download_that_keeps_failing_is_reported(self):
        download = self.downloads(failures=self.session.FETCH_ATTEMPTS)
        with mock.patch("urllib.request.urlopen", download), mock.patch("time.sleep") as sleep:
            with self.assertRaises(OSError):
                self.session.fetch_sqlite()
        self.assertEqual(download.calls, self.session.FETCH_ATTEMPTS)
        self.assertEqual(sleep.call_count, self.session.FETCH_ATTEMPTS - 1)
        self.assertFalse(self.session.SQLITE.exists())


class SlabOk(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hearth-slab-")
        self.session = load_session(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def report(self, **changes):
        report = {
            "files": [{"path": "a.c", "mismatches": 0}, {"path": "b.c", "mismatches": 0}],
            "stage_differences": [],
            "warnings": ["UnterminatedComment { file: 1 }"],
            "expected_warnings": ["UnterminatedComment { file: 1 }"],
        }
        report.update(changes)
        return report

    def test_agrees_when_every_part_agrees(self):
        self.assertTrue(self.session.slab_ok(self.report()))

    def test_a_differing_file_array_or_warning_set_fails(self):
        self.assertFalse(self.session.slab_ok(self.report(files=[{"path": "a.c", "mismatches": 0}, {"path": "b.c", "mismatches": 2}])))
        self.assertFalse(self.session.slab_ok(self.report(stage_differences=["block_safe_max[5]: expected 24576, got 1"])))
        self.assertFalse(self.session.slab_ok(self.report(warnings=[])))
        self.assertFalse(self.session.slab_ok(self.report(files=[])))

    def test_a_report_without_verdicts_is_malformed(self):
        with self.assertRaises(KeyError):
            self.session.slab_ok({"files": [{"path": "a.c"}]})


class DecodeOk(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hearth-decode-")
        self.session = load_session(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_agrees_only_without_differences(self):
        self.assertTrue(self.session.decode_ok({"difference_count": 0, "ok": True}))
        self.assertFalse(self.session.decode_ok({"difference_count": 3, "ok": False}))

    def test_a_report_without_a_count_is_malformed(self):
        with self.assertRaises(KeyError):
            self.session.decode_ok({"ok": True})


class ExpandOk(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hearth-expand-")
        self.session = load_session(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_agrees_only_with_tokens_and_without_differences(self):
        self.assertTrue(self.session.expand_ok({"difference_count": 0, "tokens": 400, "ok": True}))
        self.assertFalse(self.session.expand_ok({"difference_count": 0, "tokens": 0, "ok": True}))
        self.assertFalse(self.session.expand_ok({"difference_count": 1, "tokens": 400, "ok": False}))

    def test_a_report_without_a_count_is_malformed(self):
        with self.assertRaises(KeyError):
            self.session.expand_ok({"tokens": 4, "ok": True})


class ClockMonitor(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hearth-clocks-")
        self.session = load_session(Path(self.tmp.name))
        # A stand-in for nvidia-smi: prints one line a second until terminated.
        self.session.CLOCK_COMMAND = ["sh", "-c", "echo row; while true; do sleep 1; echo row; done"]

    def tearDown(self):
        self.tmp.cleanup()

    def test_writes_beside_the_step_and_stops_with_it(self):
        with self.session.clock_monitor("bench"):
            time.sleep(2.5)
        time.sleep(0.2)
        rows = (Path(self.tmp.name) / "bench-clocks.csv").read_text().splitlines()
        self.assertGreaterEqual(len(rows), 2)
        self.assertLess(len(rows), 6, "the monitor kept writing after the step ended")

    def test_stops_when_the_step_fails(self):
        with self.assertRaises(ValueError):
            with self.session.clock_monitor("probe"):
                raise ValueError("step failed")
        self.assertTrue((Path(self.tmp.name) / "probe-clocks.csv").exists())


if __name__ == "__main__":
    unittest.main()


class SnapshotAmalgamation(unittest.TestCase):
    """The host side of the shipped amalgamation: tools/kaggle/run.py."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("kaggle_run", Path(__file__).resolve().parents[1] / "run.py")
        cls.runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.runner)

    def test_the_two_sides_pin_the_same_amalgamation(self):
        session = load_session(Path(tempfile.mkdtemp(prefix="hearth-sqlite-")))
        self.assertEqual(self.runner.SQLITE_SHA256, session.SQLITE_SHA256)
        self.assertEqual(self.runner.SQLITE_IN_SNAPSHOT, "sqlite-amalgamation-3470200/sqlite3.c")

    def test_a_named_amalgamation_must_be_the_pinned_one(self):
        with tempfile.TemporaryDirectory(prefix="hearth-sqlite-") as tmp:
            path = Path(tmp) / "sqlite3.c"
            path.write_bytes(CONTENT)
            digest = mock.patch.object(self.runner, "SQLITE_SHA256", hashlib.sha256(CONTENT).hexdigest())
            named = mock.patch.dict("os.environ", {"HEARTH_SQLITE": str(path)})
            with digest, named:
                self.assertEqual(self.runner.amalgamation(), path)
            path.write_bytes(b"int other;\n")
            with digest, named:
                with self.assertRaises(SystemExit):
                    self.runner.amalgamation()

    def test_nothing_is_shipped_unless_named(self):
        with mock.patch.dict("os.environ", {"HEARTH_SQLITE": ""}):
            self.assertIsNone(self.runner.amalgamation())

    def test_a_kernel_queued_longer_than_the_limit_is_pushed_again(self):
        """The session's rule, in the runner: queued past the limit, a kernel is run again."""
        now = [1000.0]
        statuses = iter(["QUEUED"] * 24 + ["RUNNING", "COMPLETE"])
        pushes = []
        asked = []

        class Kaggle:
            def cli(self, *words):
                if words[1] == "status":
                    asked.append(words)
                    return f'user/slug has status "KernelWorkerStatus.{next(statuses)}"'
                pushes.append(words[1])
                return "pushed"

        kernel_dir = Path(tempfile.mkdtemp(prefix="hearth-kernel-"))
        def pause(seconds):
            now[0] += seconds

        with contextlib.redirect_stdout(io.StringIO()):
            republish = lambda: pushes.append("push") or True
            status, count = self.runner.wait_for_kernel(Kaggle(), "user/slug", now[0] + 3600, republish, clock=lambda: now[0], pause=pause)
        self.assertEqual((status, count), ("COMPLETE", 2))
        self.assertEqual(pushes, ["push"])
        self.assertEqual([words[2] for words in asked], ["user/slug"] * 26)

    def test_a_push_the_service_refuses_leaves_the_wait_to_go_on(self):
        """Two sessions held already: the push is refused, and the queued kernel is waited for."""
        now = [1000.0]
        statuses = iter(["QUEUED"] * 80 + ["COMPLETE"])
        pushes = []

        class Kaggle:
            def cli(self, *words):
                return f'user/slug has status "KernelWorkerStatus.{next(statuses)}"'

        def pause(seconds):
            now[0] += 30

        def republish():
            pushes.append(now[0])
            return False

        with contextlib.redirect_stdout(io.StringIO()) as shown:
            status, count = self.runner.wait_for_kernel(Kaggle(), "user/slug", now[0] + 3600, republish, clock=lambda: now[0], pause=pause)
        self.assertEqual((status, count), ("COMPLETE", 1))
        # Every limit's worth of queueing asks once more, at the poll past it.
        self.assertEqual([round(found - 1000) for found in pushes], [660, 1320, 1980])
        self.assertIn("was refused", shown.getvalue())

    def test_a_collected_run_only_waits(self):
        """A run collected after its runner stopped cannot push again: the wait only waits."""
        now = [1000.0]
        statuses = iter(["QUEUED"] * 24 + ["COMPLETE"])

        class Kaggle:
            def cli(self, *words):
                return f'user/slug has status "KernelWorkerStatus.{next(statuses)}"'

        def pause(seconds):
            now[0] += 30

        with contextlib.redirect_stdout(io.StringIO()):
            status, count = self.runner.wait_for_kernel(Kaggle(), "user/slug", now[0] + 3600, None, clock=lambda: now[0], pause=pause)
        self.assertEqual((status, count), ("COMPLETE", 1))


class RunRecords(unittest.TestCase):
    """The record a runner writes before its push and completes after it (tools/kaggle/run.py)."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("kaggle_records", Path(__file__).resolve().parents[1] / "run.py")
        cls.runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.runner)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hearth-records-")
        root = mock.patch.object(self.runner, "ROOT", Path(self.tmp.name))
        root.start()
        self.addCleanup(root.stop)
        self.addCleanup(self.tmp.cleanup)
        self.identity = {"run_id": "r", "commit": "abc", "sha256": "d"}
        self.record = {"run_id": "r", "account": 1, "username": "user", "commit": "abc", "identity": self.identity, "dataset": "user/hearth-src-r", "config": {}, "status": "started", "started": 1000.0, "pushes": None}
        self.path = self.runner.ROOT / "results" / "r" / "run-record.json"
        self.path.parent.mkdir(parents=True)
        self.path.write_text(json.dumps(self.record))

    def kernel(self, snapshot: dict):
        """A Kaggle whose kernel wrote `snapshot` into its run.json and whose account holds the run's dataset."""
        run_json = self.path.parent / "run.json"
        rows = "ref, title\nuser/hearth-src-r, t\n"
        words = []

        class Kaggle:
            def cli(kaggle, *words_):
                words.append(words_)
                if words_[1] == "output":
                    run_json.write_text(json.dumps({"snapshot": snapshot, "wall_seconds": 12.5}))
                return rows if words_[1] == "list" else ""
        return Kaggle()

    def completed(self, snapshot: dict) -> dict:
        with contextlib.redirect_stdout(io.StringIO()):
            self.runner.complete(self.kernel(snapshot), "user/hearth-run", "COMPLETE", self.record, self.path)
        return json.loads(self.path.read_text())

    def test_a_completed_run_records_that_its_kernel_ran_the_uploaded_snapshot(self):
        final = self.completed(self.identity)
        self.assertEqual((final["status"], final["snapshot_match"], final["wall_seconds"]), ("COMPLETE", True, 12.5))
        self.assertEqual(json.loads((self.runner.ROOT / "results" / "quota-log.jsonl").read_text()), final)

    def test_a_run_whose_kernel_ran_another_snapshot_is_recorded_and_fails(self):
        # Its GPU time is spent all the same, so the quota log holds it; its status
        # says no result of it may be cited, and the service's own status is kept.
        with self.assertRaises(SystemExit):
            self.completed({"run_id": "other", "commit": "abc", "sha256": "e"})
        final = json.loads(self.path.read_text())
        self.assertEqual((final["status"], final["kaggle_status"], final["snapshot_match"]), ("MISMATCH", "COMPLETE", False))
        self.assertEqual(json.loads((self.runner.ROOT / "results" / "quota-log.jsonl").read_text()), final)

    def test_a_collected_run_is_one_waiting_for_its_kernel(self):
        self.record["status"] = "COMPLETE"
        self.path.write_text(json.dumps(self.record))
        with self.assertRaises(SystemExit):
            self.runner.collect("r", 1)
        with self.assertRaises(SystemExit):
            self.runner.collect("never-run", 1)


class ProgramVersion(unittest.TestCase):
    def test_reads_the_first_line_of_a_programs_version(self):
        with tempfile.TemporaryDirectory(prefix="hearth-version-") as tmp:
            path = Path(tmp) / "fake-as"
            path.write_text("#!/bin/sh\nprintf 'GNU assembler (GNU Binutils) 2.44\\nCopyright (C) 2024\n'\n")
            path.chmod(0o755)
            session = load_session(Path(tmp))
            self.assertEqual(session.program_version(str(path)), "GNU assembler (GNU Binutils) 2.44")

    def test_a_program_that_is_not_installed_has_no_version(self):
        with tempfile.TemporaryDirectory(prefix="hearth-version-") as tmp:
            session = load_session(Path(tmp))
            self.assertIsNone(session.program_version(str(Path(tmp) / "not-installed")))
