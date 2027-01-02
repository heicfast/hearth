#!/usr/bin/env python3
"""Run Hearth's GPU validation on Kaggle.

Snapshots the working tree, uploads it as a private dataset owned by the selected
account, pushes the validation notebook with two T4 GPUs, waits for it, and copies the
results into results/<run-id>/. The Kaggle token is read from KAGGLE_API_TOKEN_<n>.

Usage: python3 tools/kaggle/run.py --account 2 --mode test|bench|info
                                    [--input FILE ...] [--tile N] [--iterations N]
                                    [--timeout-min 90] [--label TEXT]
       python3 tools/kaggle/run.py --collect RUN_ID [--timeout-min 90]
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KERNEL_SLUG = "hearth-run"
DATASET_PREFIX = "hearth-src-"
SECRET_PATTERNS = (re.compile(rb"ghp_[A-Za-z0-9]{20,}"), re.compile(rb"KGAT_[0-9a-f]{32}"), re.compile(rb"github_pat_[A-Za-z0-9_]{20,}"))


def fail(message: str) -> None:
    print(f"run.py: {message}", file=sys.stderr)
    sys.exit(1)


def token_for(account: int) -> str:
    token = os.environ.get(f"KAGGLE_API_TOKEN_{account}") or os.environ.get("KAGGLE_API_TOKEN")
    if not token:
        fail(f"set KAGGLE_API_TOKEN_{account}")
    return token


class Kaggle:
    """Thin wrapper over the official CLI with an isolated configuration directory."""

    def __init__(self, account: int, workdir: Path):
        self.account = account
        self.workdir = workdir
        self.env = {"KAGGLE_API_TOKEN": token_for(account), "KAGGLE_CONFIG_DIR": str(workdir / "config"), "PATH": os.environ["PATH"]}

    def cli(self, *args: str) -> str:
        result = self.try_cli(*args)
        if isinstance(result, str):
            fail(result)
        return result.stdout

    def try_cli(self, *args: str) -> subprocess.CompletedProcess[str] | str:
        """The command's result, or what it printed when it failed."""
        result = subprocess.run([sys.executable, "-I", "-m", "kaggle", *args], env=self.env, capture_output=True, text=True)
        if result.returncode != 0:
            return f"kaggle {' '.join(args)} failed:\n{result.stdout}\n{result.stderr}"
        return result

    def username(self) -> str:
        rows = self.cli("kernels", "list", "--mine", "--page-size", "1", "--csv")
        for line in rows.splitlines()[1:]:
            if line.strip():
                return line.split(",")[0].split("/")[0]
        # An account without kernels still owns datasets; ask for any dataset list.
        rows = self.cli("datasets", "list", "--mine", "--page-size", "1", "--csv")
        for line in rows.splitlines()[1:]:
            if line.strip():
                return line.split(",")[0].split("/")[0]
        return fail("cannot determine the Kaggle username of the account")


# The results of earlier runs are the repository's evidence, not a session's input:
# a session writes its own, and the copies of the others would only enlarge its upload.
SNAPSHOT_EXCLUDED = ("results/",)

# The amalgamation's sqlite3.c as the pinned release holds it, the same digest
# kaggle/hearth_run.py checks a download against; tools/kaggle/tests hold the two equal.
SQLITE_SHA256 = "b947b84b8c45d1513ecf2df8f46bf099d9f6d7a0acac0928061ddbb4ea6fe54b"
SQLITE_IN_SNAPSHOT = "sqlite-amalgamation-3470200/sqlite3.c"


def amalgamation() -> Path | None:
    """The SQLite amalgamation a session ships with its source when the host has it:
    the file `HEARTH_SQLITE` names, which must be the pinned release's. A kernel's
    network has failed between its toolchain downloads and this download, and a
    session is not to be lost to that."""
    named = os.environ.get("HEARTH_SQLITE")
    if not named:
        return None
    path = Path(named)
    if not path.is_file():
        fail(f"HEARTH_SQLITE names no file: {named}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SQLITE_SHA256:
        fail(f"{named} is not the pinned amalgamation: sha256 {digest}")
    return path


def snapshot(destination: Path) -> str:
    """Zips tracked and untracked (non-ignored) files other than earlier results, and
    the amalgamation when the host has it; refuses to ship secrets."""
    listing = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    files = sorted(set(p.decode() for p in listing.split(b"\0") if p))
    files = [name for name in files if not name.startswith(SNAPSHOT_EXCLUDED)]
    if not files:
        fail("git produced an empty file list")
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in files:
            data = (ROOT / name).read_bytes()
            if any(pattern.search(data) for pattern in SECRET_PATTERNS):
                fail(f"refusing to upload {name}: it contains a credential pattern")
            info = zipfile.ZipInfo(name, date_time=(2027, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
        if (shipped := amalgamation()) is not None:
            info = zipfile.ZipInfo(SQLITE_IN_SNAPSHOT, date_time=(2027, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, shipped.read_bytes())
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return commit.stdout.strip() if commit.returncode == 0 else "unknown"


def remove_stale_datasets(kaggle: "Kaggle", username: str, keep: str) -> None:
    """Deletes source datasets of earlier runs. Each run gets its own dataset because a
    kernel pushed right after a new version of an existing dataset attached the previous
    version, even when the dataset already reported itself ready."""
    listing = subprocess.run([sys.executable, "-I", "-m", "kaggle", "datasets", "list", "--mine", "--csv"], env=kaggle.env, capture_output=True, text=True)
    for line in listing.stdout.splitlines()[1:]:
        reference = line.split(",")[0].strip().strip('"')
        owner, _, name = reference.partition("/")
        if owner == username and name.startswith(DATASET_PREFIX) and name != keep:
            print(f"removing stale dataset {reference}", flush=True)
            kaggle.cli("datasets", "delete", "-y", reference)


def wait_for_dataset(kaggle: "Kaggle", reference: str) -> None:
    """Waits until a newly created dataset is processed. Until then Kaggle answers the
    status request with an error, so only an explicit `ready` ends the wait."""
    deadline = time.time() + 180
    while True:
        result = subprocess.run([sys.executable, "-I", "-m", "kaggle", "datasets", "status", reference], env=kaggle.env, capture_output=True, text=True)
        state = result.stdout.strip()
        if result.returncode == 0 and state == "ready":
            return
        if time.time() > deadline:
            fail(f"dataset {reference} is not ready: {state or result.stderr.strip() or 'pending'}")
        first_error = result.stderr.strip().splitlines()[0] if result.stderr.strip() else "pending"
        print(f"dataset {reference}: {state or first_error}", flush=True)
        time.sleep(5)


# The seconds a kernel may stay queued before the session's rule applies: a runner
# queued longer is cancelled and run again. Kaggle has no cancel for a queued kernel,
# and a push supersedes the queued version, so the push is the cancellation.
QUEUE_LIMIT = 600


def wait_for_kernel(kaggle: "Kaggle", kernel: str, deadline: float, republish: Callable[[], bool] | None, clock=time.time, pause=time.sleep) -> tuple[str, int]:
    """Waits for the kernel `kernel`, an `owner/slug`, to finish within `deadline`: its
    last status, and how many pushes it took. A kernel queued for `QUEUE_LIMIT` seconds
    is pushed again by `republish`, which says whether the service took the push; without
    one, the wait only waits."""
    status = ""
    pushes = 1
    queued_since = None
    while clock() < deadline:
        pause(30)
        raw = kaggle.cli("kernels", "status", kernel)
        # Example: 'user/slug has status "KernelWorkerStatus.COMPLETE"'
        status = raw.strip().rstrip('")').rsplit(".", 1)[-1]
        if status in ("COMPLETE", "ERROR", "CANCEL"):
            return status, pushes
        if status == "QUEUED":
            queued_since = clock() if queued_since is None else queued_since
            if republish is not None and clock() - queued_since > QUEUE_LIMIT:
                # A push the service refuses -- the account holds its two sessions
                # already -- leaves the wait to go on: nothing else cancels a queue.
                if republish():
                    pushes += 1
                else:
                    print("the push of the queued kernel again was refused; waiting on", flush=True)
                queued_since = None
        else:
            queued_since = None
        print(f"waiting: {status}", flush=True)
    return status, pushes


def write_metadata(folder: Path, username: str, slug: str, config: dict, extra_datasets: list[str]) -> None:
    (folder / slug / "dataset-metadata.json").write_text(json.dumps({
        "title": slug,
        "id": f"{username}/{slug}",
        "licenses": [{"name": "other"}],
    }))
    kernel = folder / "kernel"
    kernel.mkdir()
    (kernel / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{username}/{KERNEL_SLUG}",
        "title": KERNEL_SLUG,
        "code_file": "hearth_run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "machine_shape": "NvidiaTeslaT4",
        "enable_internet": "true",
        "dataset_sources": [f"{username}/{slug}", *extra_datasets],
        "competition_sources": [],
        "kernel_sources": [],
    }))
    script = (ROOT / "kaggle" / "hearth_run.py").read_text()
    substituted = script.replace('json.loads(os.environ.get("HEARTH_RUN_CONFIG", "{}"))', f"json.loads({json.dumps(config)!r})")
    if substituted == script:
        fail("could not inject the run configuration into the kernel script")
    (kernel / "hearth_run.py").write_text(substituted)


# Every run verifies the token stream against the reference lexer. `test` covers the
# corpora; `bench` adds realistic code repeated to 64 KiB ... 16 MiB.
CORPUS = sorted(f"tests/data/{name}" for name in ("boundary.c", "boundary_offsets.c", "comments_literals.c", "whitespace_runs.c"))
DEFAULT_INPUTS = {
    "test": CORPUS,
    "bench": CORPUS + [f"tests/data/realistic.c:{tile}" for tile in (1, 4, 16, 64, 256)],
    "info": [],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--account", type=int)
    parser.add_argument("--collect", metavar="RUN_ID", help="finish a run whose runner was interrupted after its push: wait for its kernel, copy its results, complete its record")
    parser.add_argument("--mode", choices=("test", "bench", "info"), default="test")
    parser.add_argument("--input", action="append", default=None)
    parser.add_argument("--tile", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--timeout-min", type=int, default=90)
    parser.add_argument("--label", default="")
    parser.add_argument("--baseline", action="store_true", help="attach the published reference compiler for the comparison")
    parser.add_argument("--no-count", action="store_true", help="build the workers without their operation counting")
    parser.add_argument("--skip", action="append", default=None, metavar="STEP", help="a step the session asks the kernel not to run; the record names it")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, args.timeout_min)
        return
    if args.account is None:
        parser.error("--account is required")

    started = time.time()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}-a{args.account}-{args.mode}"
    with tempfile.TemporaryDirectory(prefix="hearth-kaggle-") as temporary:
        workdir = Path(temporary)
        commit = snapshot(workdir / "source.zip")
        config = {"mode": args.mode, "inputs": args.input or DEFAULT_INPUTS[args.mode], "tile": args.tile, "iterations": args.iterations, "label": args.label or run_id, "commit": commit, **({"count": False} if args.no_count else {}), **({"skip": args.skip} if args.skip else {})}
        kaggle = Kaggle(args.account, workdir)
        username = kaggle.username()
        print(f"account {args.account}: {username}; snapshot {commit}", flush=True)

        upload = workdir / "upload"
        slug = f"{DATASET_PREFIX}{stamp.lower()}"
        (upload / slug).mkdir(parents=True)
        with zipfile.ZipFile(workdir / "source.zip") as archive:
            archive.extractall(upload / slug)
        # The kernel reports the snapshot it actually read, so a run can never be
        # attributed to source it did not use.
        identity = {"run_id": run_id, "commit": commit, "sha256": hashlib.sha256((workdir / "source.zip").read_bytes()).hexdigest()}
        (upload / slug / "SNAPSHOT.json").write_text(json.dumps(identity))
        write_metadata(upload, username, slug, config, [f"{username}/gpucc-baseline"] if args.baseline else [])
        kernel_dir = upload / "kernel"
        dataset_dir = upload / slug
        kernel = f"{username}/{KERNEL_SLUG}"
        # The record is written before the push and completed after it: a runner that
        # is interrupted in between leaves a run `--collect` can finish, its identity kept.
        record = {"run_id": run_id, "account": args.account, "username": username, "commit": commit, "identity": identity, "dataset": f"{username}/{slug}", "config": config, "status": "started", "started": started, "pushes": None}
        record_path = ROOT / "results" / run_id / "run-record.json"
        record_path.parent.mkdir(parents=True)
        record_path.write_text(json.dumps(record, indent=1))
        remove_stale_datasets(kaggle, username, slug)

        def republish() -> bool:
            pushed = kaggle.try_cli("kernels", "push", "-p", str(kernel_dir))
            print(pushed if isinstance(pushed, str) else pushed.stdout.strip(), flush=True)
            return not isinstance(pushed, str)

        kaggle.cli("datasets", "create", "-p", str(dataset_dir), "--dir-mode", "zip")
        wait_for_dataset(kaggle, f"{username}/{slug}")
        if not republish():
            fail("the kernel was not pushed; nothing waits for it")

        deadline = time.time() + args.timeout_min * 60
        status, pushes = wait_for_kernel(kaggle, kernel, deadline, republish)
        if status not in ("COMPLETE", "ERROR", "CANCEL"):
            fail(f"kernel did not finish within {args.timeout_min} minutes; last status {status}")
        record["pushes"] = pushes
        complete(kaggle, kernel, status, record, record_path)


def delete_dataset(kaggle: "Kaggle", reference: str) -> None:
    """Deletes the run's source dataset when the account still holds it; a run collected
    long after its push may find a later run's cleanup has taken it."""
    listing = kaggle.cli("datasets", "list", "--mine", "--csv")
    if any(line.split(",")[0].strip().strip('"') == reference for line in listing.splitlines()[1:]):
        kaggle.cli("datasets", "delete", "-y", reference)
    else:
        print(f"dataset {reference} is already gone", flush=True)


def complete(kaggle: "Kaggle", kernel: str, status: str, record: dict, record_path: Path) -> None:
    """Copies the finished kernel's results beside its record, checks that the kernel ran
    the uploaded snapshot, and completes the record and the quota log. The record says
    `status`; a kernel that did not complete exits with 2, after its record is written."""
    output = record_path.parent
    kaggle.cli("kernels", "output", kernel, "-p", str(output))
    delete_dataset(kaggle, record["dataset"])
    run_json = output / "run.json"
    run_summary = json.loads(run_json.read_text()) if run_json.exists() else {}
    snapshot_used = run_summary.get("snapshot")
    matched = snapshot_used == record["identity"]
    record.update({"status": status if matched else "MISMATCH", "kaggle_status": status, "snapshot_match": matched, "wall_seconds": run_summary.get("wall_seconds"), "runner_seconds": round(time.time() - record["started"], 1)})
    record_path.write_text(json.dumps(record, indent=1))
    with (ROOT / "results" / "quota-log.jsonl").open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    print(json.dumps(record, indent=1))
    if not matched:
        fail(f"the kernel did not run the uploaded snapshot (used {snapshot_used}, uploaded {record['identity']})")
    if status != "COMPLETE":
        sys.exit(2)


def collect(run_id: str, timeout_min: int) -> None:
    """Finishes the run `run_id`, whose runner was interrupted after its push: waits for
    its kernel within `timeout_min` minutes, then completes its record. A kernel still
    not finished leaves the run waiting, to be collected again."""
    record_path = ROOT / "results" / run_id / "run-record.json"
    if not record_path.is_file():
        fail(f"no run {run_id} under results")
    record = json.loads(record_path.read_text())
    if record["status"] != "started":
        fail(f"run {run_id} is not waiting for a kernel: {record['status']}")
    with tempfile.TemporaryDirectory(prefix="hearth-kaggle-") as temporary:
        kaggle = Kaggle(record["account"], Path(temporary))
        kernel = f"{record['username']}/{KERNEL_SLUG}"
        status, _ = wait_for_kernel(kaggle, kernel, time.time() + timeout_min * 60, None)
        if status not in ("COMPLETE", "ERROR", "CANCEL"):
            fail(f"kernel did not finish within {timeout_min} minutes; last status {status}")
        complete(kaggle, kernel, status, record, record_path)


if __name__ == "__main__":
    main()
