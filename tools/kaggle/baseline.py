"""Builds and publishes the reference compiler (gpucc) as a measurement baseline.

    python3 tools/kaggle/baseline.py --account 2 build
    python3 tools/kaggle/baseline.py --account 2 publish results/baseline/<run>/gpucc

`build` snapshots the reference project's tree, uploads it with Hearth's CUDA fetch
script, and runs a CPU-only Kaggle session that compiles the project with nvcc for
sm_75. The binary and the build log are downloaded into results/baseline/<run-id>/.
`publish` stores a binary as the dataset <account>/gpucc-baseline, which the GPU
session attaches for the comparison. The reference project is used only as a baseline;
nothing from it enters Hearth.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import Kaggle, fail, wait_for_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
KERNEL_SLUG = "hearth-baseline-build"
DATASET_PREFIX = "gpucc-src-"
BASELINE_SLUG = "gpucc-baseline"


def snapshot(source: Path, folder: Path) -> str:
    """Copies the tracked files of the reference project into `folder`."""
    listing = subprocess.run(["git", "ls-files", "-z"], cwd=source, capture_output=True, check=True).stdout
    files = sorted(p.decode() for p in listing.split(b"\0") if p)
    if not files:
        fail("the reference project has no tracked files")
    for name in files:
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=source, capture_output=True, text=True)
    return commit.stdout.strip() if commit.returncode == 0 else "unknown"


def wait(kaggle: Kaggle, reference: str, terminal: tuple[str, ...], timeout_min: int, what: str) -> str:
    deadline = time.time() + timeout_min * 60
    while time.time() < deadline:
        time.sleep(30)
        raw = kaggle.cli("kernels", "status", reference)
        status = raw.strip().rstrip('")').rsplit(".", 1)[-1]
        if status in terminal:
            return status
        print(f"waiting ({what}): {status}", flush=True)
    fail(f"{what} did not finish within {timeout_min} minutes")


def build(args: argparse.Namespace) -> None:
    source = (ROOT / args.source).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}-a{args.account}-build"
    with tempfile.TemporaryDirectory(prefix="hearth-baseline-") as temporary:
        workdir = Path(temporary)
        kaggle = Kaggle(args.account, workdir)
        username = kaggle.username()
        slug = f"{DATASET_PREFIX}{stamp.lower()}"
        dataset_dir = workdir / "upload" / slug
        commit = snapshot(source, dataset_dir)
        shutil.copyfile(ROOT / "tools" / "cuda" / "fetch_cuda.py", dataset_dir / "fetch_cuda.py")
        (dataset_dir / "dataset-metadata.json").write_text(json.dumps({"title": slug, "id": f"{username}/{slug}", "licenses": [{"name": "other"}]}))
        kernel_dir = workdir / "upload" / "kernel"
        kernel_dir.mkdir()
        shutil.copyfile(ROOT / "kaggle" / "hearth_baseline.py", kernel_dir / "hearth_baseline.py")
        (kernel_dir / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{username}/{KERNEL_SLUG}", "title": KERNEL_SLUG, "code_file": "hearth_baseline.py",
            "language": "python", "kernel_type": "script", "is_private": "true", "enable_internet": "true",
            "dataset_sources": [f"{username}/{slug}"],
        }))
        print(f"account {args.account}: {username}; reference commit {commit}", flush=True)
        kaggle.cli("datasets", "create", "-p", str(dataset_dir), "--dir-mode", "zip")
        wait_for_dataset(kaggle, f"{username}/{slug}")
        print(kaggle.cli("kernels", "push", "-p", str(kernel_dir)).strip(), flush=True)
        status = wait(kaggle, f"{username}/{KERNEL_SLUG}", ("COMPLETE", "ERROR", "CANCEL"), args.timeout_min, "baseline build")

        output = ROOT / "results" / "baseline" / run_id
        output.mkdir(parents=True)
        kaggle.cli("kernels", "output", f"{username}/{KERNEL_SLUG}", "-p", str(output))
        kaggle.cli("datasets", "delete", "-y", f"{username}/{slug}")
        binary = output / "gpucc"
        record = {"run_id": run_id, "account": args.account, "username": username, "reference_commit": commit, "status": status}
        if binary.is_file():
            record["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
            record["binary_bytes"] = binary.stat().st_size
        (output / "run-record.json").write_text(json.dumps(record, indent=1))
        print(json.dumps(record, indent=1))
        if status != "COMPLETE" or not binary.is_file():
            sys.exit(2)


def publish(args: argparse.Namespace) -> None:
    binary = (ROOT / args.binary).resolve()
    record = json.loads((binary.parent / "run-record.json").read_text())
    with tempfile.TemporaryDirectory(prefix="hearth-baseline-publish-") as temporary:
        workdir = Path(temporary)
        kaggle = Kaggle(args.account, workdir)
        username = kaggle.username()
        dataset_dir = workdir / BASELINE_SLUG
        dataset_dir.mkdir()
        shutil.copyfile(binary, dataset_dir / "gpucc")
        (dataset_dir / "baseline.json").write_text(json.dumps(record, indent=1))
        (dataset_dir / "dataset-metadata.json").write_text(json.dumps({
            "title": BASELINE_SLUG, "id": f"{username}/{BASELINE_SLUG}", "licenses": [{"name": "other"}],
        }))
        existing = subprocess.run([sys.executable, "-I", "-m", "kaggle", "datasets", "list", "--mine", "--csv"], env=kaggle.env, capture_output=True, text=True)
        reference = f"{username}/{BASELINE_SLUG}"
        if reference in existing.stdout:
            kaggle.cli("datasets", "version", "-p", str(dataset_dir), "-m", record["run_id"], "--dir-mode", "zip")
        else:
            kaggle.cli("datasets", "create", "-p", str(dataset_dir), "--dir-mode", "zip")
        print(f"published {reference} from {record['run_id']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--account", type=int, required=True)
    parser.add_argument("--timeout-min", type=int, default=90)
    parser.add_argument("--source", default="../research/gpucc", help="path to the reference project's checkout")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    publish_parser = sub.add_parser("publish")
    publish_parser.add_argument("binary", help="path to a downloaded build/gpucc")
    args = parser.parse_args()
    {"build": build, "publish": publish}[args.command](args)


if __name__ == "__main__":
    main()
