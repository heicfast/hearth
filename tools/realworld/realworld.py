#!/usr/bin/env python3
"""Measures a build of a real-world C project by one compiler configuration.

A target is one of `targets.json`: where its source is, how it is built, and a command
that shows the result works. For each compiler configuration the source tree is built
from clean `runs` times; every invocation of the compiler is timed through a shim on
the PATH, so that the compilers' own time is known apart from the build system's.

    realworld.py measure --target zlib --compiler gcc --flags=-O2 --runs 3 --json out.json
    realworld.py fetch --target zlib            # into the cache directory, by checksum

The record names the target, its checksum, the compiler's version, the host, and the
runs' wall times, the compilers' times and counts, the objects' and the binary's
sizes, and the smoke test's outcome. Nothing is compared here: the comparison of two
records is a reading of two files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The targets, without the file's own note.
TARGETS = {name: spec for name, spec in json.loads((HERE / "targets.json").read_text()).items() if not name.startswith("_")}
CACHE = Path(os.environ.get("HEARTH_REALWORLD_CACHE", HERE / ".cache"))

def fetch(target: str) -> Path:
    """The target's source archive in the cache, downloaded and checked by its sha256."""
    spec = TARGETS[target]
    CACHE.mkdir(parents=True, exist_ok=True)
    archive = CACHE / Path(spec["url"]).name
    if not archive.exists() or sha256(archive) != spec["sha256"]:
        for attempt in range(1, 6):
            try:
                with urllib.request.urlopen(spec["url"], timeout=120) as response:
                    archive.write_bytes(response.read())
                break
            except OSError as error:
                print(f"download of {spec['url']}, attempt {attempt}: {error}", file=sys.stderr)
                if attempt == 5:
                    raise
                time.sleep(5)
        if sha256(archive) != spec["sha256"]:
            sys.exit(f"{archive} is not the pinned {target}: sha256 {sha256(archive)}")
    return archive


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def unpack(target: str, into: Path) -> Path:
    """Unpacks the target's archive into `into` and returns its top directory."""
    archive = fetch(target)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(into)
    else:
        with tarfile.open(archive) as tarred:
            tarred.extractall(into, filter="data")
    return into / TARGETS[target]["directory"]


def run(command: list[str], cwd: Path, env: dict | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=cwd, env={**os.environ, **(env or {})}, capture_output=True, text=True, check=check)


class BuildFailed(Exception):
    """A build step exited with an error: the step, its exit code and its output's end."""

    def __init__(self, step: str, result: subprocess.CompletedProcess):
        output = (result.stdout + result.stderr).strip().splitlines()
        super().__init__(f"the build step `{step}` exited with {result.returncode}; its output's end:\n" + "\n".join(output[-40:]))


def build_once(target: str, compiler: str, flags: list[str], work: Path, jobs: int) -> dict:
    """One clean build of `target`: the wall time, the compilers' times, the sizes."""
    spec = TARGETS[target]
    shutil.rmtree(work, ignore_errors=True)
    source = unpack(target, work)
    shims = work / "shims"
    shim_dir = shims / compiler
    shim_dir.mkdir(parents=True)
    real = shutil.which(compiler)
    shim = shim_dir / Path(compiler).name
    shim.write_text("#!/usr/bin/env python3\n" + "import json, subprocess, sys, time\n"
                     "started = time.perf_counter()\n"
                     f"result = subprocess.run([{real!r}] + sys.argv[1:])\n"
                     "with open(" + repr(str(shim) + ".log") + ", 'a') as log:\n"
                     "    log.write(json.dumps({'seconds': time.perf_counter() - started, 'argv': sys.argv[1:]}) + '\\n')\n"
                     "sys.exit(result.returncode)\n")
    shim.chmod(0o755)
    env = {"PATH": f"{shim_dir}:{os.environ['PATH']}", **spec.get("env", {})}
    started = time.perf_counter()
    for step in spec["build"]:
        result = run(["bash", "-c", step], cwd=source / spec.get("build_dir", ""), env={**env, "JOBS": str(jobs), "FLAGS": " ".join(flags), "CC": compiler}, check=False)
        if result.returncode != 0:
            raise BuildFailed(step, result)
    wall = time.perf_counter() - started
    calls = [json.loads(line) for line in Path(str(shim) + ".log").read_text().splitlines() if line]
    objects = [path for path in source.rglob("*.o")]
    binary = source / spec["binary"]
    return {
        "wall_seconds": wall,
        "compiler_seconds": sum(call["seconds"] for call in calls),
        "compiler_calls": len(calls),
        "object_bytes": sum(path.stat().st_size for path in objects),
        "objects": len(objects),
        "binary_bytes": binary.stat().st_size,
    }


def smoke(target: str, work: Path) -> dict:
    """Runs the target's check on the built binary."""
    spec = TARGETS[target]
    source = work / spec["directory"]
    started = time.perf_counter()
    result = run(["bash", "-c", spec["smoke"]], cwd=source, check=False)
    return {"seconds": time.perf_counter() - started, "exit": result.returncode, "stdout": result.stdout.strip()[:200]}


def measure(target: str, compiler: str, flags: list[str], runs: int, work: Path) -> dict:
    jobs = os.cpu_count() or 1
    version = run([compiler, "--version"], cwd=work).stdout.splitlines()[0]
    builds = []
    for _ in range(runs):
        builds.append(build_once(target, compiler, flags, work, jobs))
    record = {
        "schema": 1,
        "target": target,
        "target_sha256": TARGETS[target]["sha256"],
        "compiler": compiler,
        "compiler_version": version,
        "flags": flags,
        "host": f"{platform.system()} {platform.machine()}, {jobs} cpus",
        # The compiler's time is the sum over its calls, which the build runs in
        # parallel; the wall time is the build's own.
        "method": "each run a clean build with -j of the host's cpus; compiler_seconds the sum of the shim's timings of every call, in parallel",
        "runs": builds,
        "wall_seconds_best": min(build["wall_seconds"] for build in builds),
        "wall_seconds_median": statistics.median(build["wall_seconds"] for build in builds),
        "compiler_seconds_best": min(build["compiler_seconds"] for build in builds),
        "compiler_calls": builds[0]["compiler_calls"],
        "object_bytes": builds[0]["object_bytes"],
        "binary_bytes": builds[0]["binary_bytes"],
        "smoke": smoke(target, work),
    }
    record["ok"] = record["smoke"]["exit"] == 0
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("measure", "fetch"))
    parser.add_argument("--target", required=True, choices=sorted(TARGETS))
    parser.add_argument("--compiler", default="gcc")
    # Repeated, and written `--flags=-O2`: a value that begins with a dash is no option.
    parser.add_argument("--flags", action="append")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--work", type=Path, default=Path("/tmp/hearth-realworld"))
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.command == "fetch":
        print(fetch(args.target))
        return
    args.work.mkdir(parents=True, exist_ok=True)
    try:
        record = measure(args.target, args.compiler, args.flags or ["-O2"], args.runs, args.work)
    except BuildFailed as failure:
        sys.exit(f"{args.target}: {failure}")
    text = json.dumps(record, indent=1)
    if args.json:
        args.json.write_text(text + "\n")
    print(text)
    sys.exit(0 if record["ok"] else 1)


if __name__ == "__main__":
    main()
