"""Hearth GPU validation notebook (Kaggle script kernel).

Installs the pinned toolchains, builds Hearth, runs the host tests and the requested
benchmark or verification mode, and writes machine-readable results to the notebook's
working directory. The repository snapshot arrives as an attached private dataset; no
credentials are present in this environment.

The runner substitutes RUN_CONFIG with a JSON object before pushing the kernel.
"""

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path



def find_source() -> Path:
    """Locates the repository root inside the attached dataset, whatever its layout."""
    candidates = sorted(Path("/kaggle/input").rglob("Cargo.toml"))
    for manifest in candidates:
        root = manifest.parent
        if (root / "kaggle" / "hearth_run.py").exists():
            return root
    raise FileNotFoundError(f"repository root not found under /kaggle/input; saw {candidates}")


def writable_copy(source: Path) -> Path:
    """Datasets mount read-only; cargo needs a writable tree."""
    target = Path("/tmp/hearth")
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)
    return target


RUN_CONFIG = json.loads(os.environ.get("HEARTH_RUN_CONFIG", "{}"))
WORKING = Path("/kaggle/working")
SOURCE = Path()
RUSTUP = Path("/root/.cargo/bin")
CUDA_PREFIX = Path("/root/.cache/hearth/cuda")


# Clock, power and throttle state of every GPU, sampled by the clock monitor.
CLOCK_FIELDS = "timestamp,index,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active"
CLOCK_COMMAND = ["nvidia-smi", f"--query-gpu={CLOCK_FIELDS}", "--format=csv,noheader,nounits", "-lms", "200"]
# Bits of nvidia-smi's clocks_throttle_reasons.active (NVIDIA's nvmlClocksThrottleReasons).
THROTTLE_REASONS = {
    0x1: "gpu-idle", 0x2: "application-clocks", 0x4: "sw-power-cap", 0x8: "hw-slowdown",
    0x10: "sync-boost", 0x20: "sw-thermal-slowdown", 0x40: "hw-thermal-slowdown",
    0x80: "hw-power-brake-slowdown", 0x100: "display-clock-setting",
}


@contextlib.contextmanager
def clock_monitor(name: str):
    """Samples the clock state of every GPU while the block runs.

    The rows go to <name>-clocks.csv beside the step's log. The benchmark records
    the time of each iteration, so its samples can be related to the clock they
    ran at; the probe steps are summarised over the whole step.
    """
    with (WORKING / f"{name}-clocks.csv").open("w") as sink:
        monitor = subprocess.Popen(CLOCK_COMMAND, stdout=sink, stderr=subprocess.STDOUT)
        try:
            yield
        finally:
            monitor.terminate()
            monitor.wait(timeout=30)


def clock_rows(name: str, device: int = 0) -> list[dict]:
    """Parses a monitor's rows for one GPU; `at` is Unix time in milliseconds."""
    rows = []
    for line in (WORKING / f"{name}-clocks.csv").read_text().splitlines():
        if not line.strip():
            continue
        stamp, index, sm, mem, power, temperature, utilisation, reasons = (field.strip() for field in line.split(","))
        if int(index) != device:
            continue
        local = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f")
        rows.append({
            "at": round(local.astimezone().timestamp() * 1000), "sm_mhz": int(sm), "mem_mhz": int(mem),
            "power_w": float(power), "temperature_c": int(temperature), "utilisation_pct": int(utilisation),
            "throttle": int(reasons, 16),
        })
    if not rows:
        raise RuntimeError(f"the clock monitor of step {name!r} recorded nothing")
    return rows


def clock_summary(rows: list[dict]) -> dict:
    """The clock states a step ran in, with the share of rows spent in each."""
    states: dict[str, int] = {}
    for row in rows:
        key = f"{row['sm_mhz']} MHz, reasons {'|'.join(name for bit, name in THROTTLE_REASONS.items() if row['throttle'] & bit) or 'none'}"
        states[key] = states.get(key, 0) + 1
    return {
        "rows": len(rows),
        "states": dict(sorted(states.items(), key=lambda item: -item[1])),
        "power_w": [min(row["power_w"] for row in rows), max(row["power_w"] for row in rows)],
        "temperature_c": [min(row["temperature_c"] for row in rows), max(row["temperature_c"] for row in rows)],
    }


def clock_at_sample(rows: list[dict], wall_ms: int) -> int | None:
    """The SM clock of the row nearest to a benchmark iteration; None when no row lies within a second."""
    nearest = min(rows, key=lambda row: abs(row["at"] - wall_ms))
    return nearest["sm_mhz"] if abs(nearest["at"] - wall_ms) <= 1000 else None


def log(message: str) -> None:
    print(f"[hearth {time.strftime('%H:%M:%S')}] {message}", flush=True)


def run(name: str, command: list[str], cwd: Path, env: dict | None = None, check: bool = True, timeout: float | None = None) -> subprocess.CompletedProcess:
    log(f"{name}: {' '.join(command)}")
    started = time.time()
    process = subprocess.Popen(command, cwd=cwd, env={**os.environ, **(env or {})}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        output, _ = process.communicate()
        (WORKING / f"{name}.log").write_text(output + f"\n[hearth] killed after {timeout}s\n")
        raise RuntimeError(f"{name} exceeded {timeout}s and was killed")
    (WORKING / f"{name}.log").write_text(output)
    log(f"{name}: exit {process.returncode} in {time.time() - started:.1f}s")
    if check and process.returncode != 0:
        raise RuntimeError(f"{name} failed:\n{output[-8000:]}")
    return subprocess.CompletedProcess(command, process.returncode, output)


def retry_run(name: str, command: list[str], cwd: Path, env: dict | None = None, attempts: int = 3, timeout: float | None = None) -> subprocess.CompletedProcess:
    """Runs a command the container's network serves, as the toolchain downloads are:
    a failed attempt is run again after `FETCH_RETRY_SECONDS`, `attempts` times at
    most; the last failure is raised. Each attempt's output is kept in the step's log."""
    for attempt in range(1, attempts + 1):
        try:
            return run(name, command, cwd, env, timeout=timeout)
        except RuntimeError:
            if attempt == attempts:
                raise
            log(f"{name}: attempt {attempt} failed; running it again in {FETCH_RETRY_SECONDS}s")
            time.sleep(FETCH_RETRY_SECONDS)
    raise AssertionError("unreachable")


def install_toolchains() -> dict:
    env = {"CARGO_HOME": "/root/.cargo", "RUSTUP_HOME": "/root/.rustup", "PATH": f"{RUSTUP}:{os.environ['PATH']}"}
    if not (RUSTUP / "cargo").exists():
        retry_run("rustup-init", ["sh", str(SOURCE / "tools" / "bootstrap-rustup.sh")], WORKING, env)
    retry_run("rust-stable", ["rustup", "toolchain", "install", "1.101.0", "--profile", "minimal", "-c", "rustfmt", "-c", "clippy"], WORKING, env)
    retry_run("rust-nightly", ["rustup", "toolchain", "install", "nightly-2026-12-29", "--profile", "minimal", "-c", "rust-src", "-c", "llvm-tools", "-c", "llvm-bitcode-linker"], WORKING, env)
    versions = {
        "stable": run("rustc-stable-version", ["rustc", "+1.101.0", "--version"], WORKING, env).stdout.strip(),
        "nightly": run("rustc-nightly-version", ["rustc", "+nightly-2026-12-29", "--version"], WORKING, env).stdout.strip(),
    }
    return env | versions


SQLITE_URL = "https://www.sqlite.org/2024/sqlite-amalgamation-3470200.zip"
# The amalgamation's sqlite3.c as that release holds it, 3.47.2: a run whose download
# differs measures some other input.
SQLITE_SHA256 = "b947b84b8c45d1513ecf2df8f46bf099d9f6d7a0acac0928061ddbb4ea6fe54b"
SQLITE = WORKING / "sqlite-amalgamation-3470200" / "sqlite3.c"


FETCH_ATTEMPTS = 3
FETCH_RETRY_SECONDS = 10
FETCH_TIMEOUT_SECONDS = 60


def fetch_sqlite() -> Path:
    """SQLite's amalgamation from a pinned release; a real, self-contained C file.

    The download is attempted `FETCH_ATTEMPTS` times: a session that has already
    built the project must not be lost to a momentary failure of the container's
    network. The last failure is raised.
    """
    # The session's source may carry the amalgamation, shipped by the host for the
    # case this kernel's network fails: the same bytes, by the digest.
    shipped = SOURCE / "sqlite-amalgamation-3470200" / "sqlite3.c"
    if shipped.is_file():
        digest = hashlib.sha256(shipped.read_bytes()).hexdigest()
        if digest != SQLITE_SHA256:
            raise RuntimeError(f"the amalgamation shipped with the source is not the pinned one: sha256 {digest}")
        SQLITE.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(shipped, SQLITE)
        log("sqlite: the amalgamation shipped with the source")
        return SQLITE

    import urllib.request
    import zipfile

    archive = WORKING / "sqlite.zip"
    for attempt in range(1, FETCH_ATTEMPTS + 1):
        try:
            # A bound on each attempt: a container without a network otherwise holds
            # the session's GPU time for minutes before the socket gives up.
            with urllib.request.urlopen(SQLITE_URL, timeout=FETCH_TIMEOUT_SECONDS) as response:
                archive.write_bytes(response.read())
            break
        except OSError as error:
            log(f"sqlite download, attempt {attempt} of {FETCH_ATTEMPTS}: {error}")
            if attempt == FETCH_ATTEMPTS:
                raise
            time.sleep(FETCH_RETRY_SECONDS)
    with zipfile.ZipFile(archive) as zipped:
        zipped.extract("sqlite-amalgamation-3470200/sqlite3.c", WORKING)
    digest = hashlib.sha256(SQLITE.read_bytes()).hexdigest()
    if digest != SQLITE_SHA256:
        raise RuntimeError(f"sqlite3.c of the release is not the amalgamation the runs measure: sha256 {digest}, not {SQLITE_SHA256}")
    return SQLITE


def find_baseline() -> Path | None:
    """The reference compiler's binary, attached as a dataset by tools/kaggle/baseline.py."""
    for candidate in Path("/kaggle/input").rglob("gpucc"):
        if candidate.is_file():
            # Datasets mount read-only; the copy carries the executable bit.
            binary = WORKING / "gpucc"
            shutil.copyfile(candidate, binary)
            binary.chmod(0o755)
            return binary
    return None


def program_version(name: str) -> str | None:
    """The first line of `name --version`, as a program's version; None when it is not installed."""
    try:
        result = subprocess.run([name, "--version"], capture_output=True, text=True, timeout=60)
    except OSError:
        return None
    line = result.stdout.splitlines()[0] if result.stdout else ""
    return line or None


def sm_clock() -> int | None:
    """The SM clock of GPU 0 in MHz, as `nvidia-smi` reports it; None without an answer."""
    result = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits", "--id", "0"], capture_output=True, text=True, timeout=60)
    try:
        return int(result.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return None


def settle_clock(load: list[str] | None, env: dict) -> dict:
    """Brings GPU 0 to a settled clock state and returns the readings that ended it.

    Under `load`, a command run again and again, the clock rises until it stops;
    left idle, it falls until it stops. Either way the state is taken as reached
    after two readings in a row that agree, but not before `least` seconds; the
    budget bounds the wait. Without any reading nothing is done and the state is
    left as it is.
    """
    readings = [sm_clock()]
    started = time.time()
    (least, budget) = (2.5, 30) if load is None else (2.5, 12)
    while readings[-1] is not None and time.time() - started < budget:
        if load is None:
            time.sleep(0.25)
        else:
            run("clock-load", load, SOURCE, env, check=False, timeout=600)
        readings.append(sm_clock())
        if len(readings) >= 3 and readings[-1] == readings[-2] == readings[-3] and time.time() - started >= least:
            break
    return {"load": load is not None, "seconds": round(time.time() - started, 1), "readings_mhz": readings}


def compare(env: dict, inputs: list[Path], state: str) -> dict:
    """Runs the reference compiler on the files in the clock state `state`: "cold",
    a GPU left idle until its clock stopped falling, or "warm", one kept under
    Hearth's lexing until its clock stopped rising.

    The reference lexes the output of its own preprocessor; Hearth lexes the raw
    file. Its profile reports the preprocessed size, so the difference is on record.
    """
    gpucc = find_baseline()
    if gpucc is None:
        return {"available": False}
    # The binary itself is not part of the results; its checksum is.
    record: dict = {"available": True, "state": state, "baseline_sha256": hashlib.sha256(gpucc.read_bytes()).hexdigest(), "inputs": []}
    bench = str(SOURCE / "target/release/hearth-bench")
    for path in inputs:
        if state == "warm":
            load = [bench, "--device", "0", "lex", "--input", str(path), "--iterations", "150", "--warmup-ms", "3000"]
            record["settle"] = settle_clock(load, env)
        elif state == "cold":
            record["settle"] = settle_clock(None, env)
        else:
            raise ValueError(f"unknown clock state {state!r}")
        entry: dict = {"path": str(path), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        monitor = f"gpucc-{state}"
        with clock_monitor(monitor):
            result = subprocess.run([str(gpucc), "--profile", str(path)], cwd=WORKING, env={**os.environ, **env}, capture_output=True, text=True, timeout=900)
        (WORKING / f"{monitor}-{path.name}.log").write_text(result.stdout + result.stderr)
        entry["gpucc_exit"] = result.returncode
        entry["gpucc_profile"] = [line.strip() for line in result.stdout.splitlines() if "DFA=" in line or "[gpucc profile]" in line]
        entry["clocks"] = clock_summary(clock_rows(monitor))
        record["inputs"].append(entry)
    return record


def decode_ok(report: dict) -> bool:
    """Whether the directive pass agreed with the host on every file. A report
    without a difference count is malformed and raises."""
    return report["difference_count"] == 0 and report["ok"]


def slab_ok(report: dict) -> bool:
    """Whether a slab report found every file's tokens equal to the reference's, every
    intermediate array equal to the model's, and the expected warnings. A report
    without these keys is malformed and raises."""
    files = report["files"]
    mismatches = [f["mismatches"] for f in files]
    return bool(files) and all(m == 0 for m in mismatches) and not report["stage_differences"] and report["warnings"] == report["expected_warnings"]


def find_compute_sanitizer() -> str | None:
    """The CUDA memory checker, from the fetched toolkit or the image's, if either has it."""
    candidates = [CUDA_PREFIX / "bin" / "compute-sanitizer", Path("/usr/local/cuda/bin/compute-sanitizer")]
    for candidate in candidates:
        try:
            if candidate.is_file():
                return str(candidate)
        except OSError:
            continue
    found = shutil.which("compute-sanitizer")
    return found


def expand_ok(report: dict) -> bool:
    """Whether the GPU's expansion of a unit matched the host walk's token for token,
    every worker having finished. A report without these keys is malformed and raises."""
    return report["difference_count"] == 0 and report["tokens"] > 0 and report["ok"]


def main() -> int:
    started = time.time()
    summary: dict = {"config": RUN_CONFIG, "steps": {}, "skipped": []}
    # Steps the session asked not to run, by name: each is named in the record, and
    # the steps after it run.
    skipped = set(RUN_CONFIG.get("skip", []))
    global SOURCE
    SOURCE = writable_copy(find_source())
    # Identity of the source snapshot, written by the runner into the dataset.
    summary["snapshot"] = json.loads((SOURCE / "SNAPSHOT.json").read_text())
    try:
        gpus = run("nvidia-smi", ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv"], WORKING).stdout
        summary["gpus"] = gpus.strip().splitlines()
        # The clock monitor's query, checked before the build spends the session's time.
        run("nvidia-smi-clock-query", ["nvidia-smi", f"--query-gpu={CLOCK_FIELDS}", "--format=csv"], WORKING)
        summary["clocks"] = {}
        toolchains = install_toolchains()
        summary.update({k: v for k, v in toolchains.items() if k in ("stable", "nightly")})
        # The assembler and objcopy the x86-64 encoder's oracle tests assemble with.
        summary["binutils"] = {name: program_version(name) for name in ("as", "objcopy")}
        env = {key: toolchains[key] for key in ("CARGO_HOME", "RUSTUP_HOME", "PATH")}

        def timed_step(name: str, command: list[str], extra: dict | None = None, timeout: float | None = None) -> None:
            if name in skipped:
                skip(name)
                return
            before = time.time()
            run(name, command, SOURCE, env | (extra or {}), timeout=timeout)
            summary["steps"][name] = round(time.time() - before, 1)

        def gpu_step(name: str, command: list[str], timeout: float | None) -> bool:
            """A timed step on the GPU, with the clock monitor running beside it; false
            when the session asked that it not run."""
            if name in skipped:
                skip(name)
                return False
            before = time.time()
            with clock_monitor(name):
                run(name, command, SOURCE, build_env, timeout=timeout)
            summary["steps"][name] = round(time.time() - before, 1)
            summary["clocks"][name] = clock_summary(clock_rows(name))
            return True

        def skip(name: str) -> None:
            log(f"{name}: skipped by the session's request")
            summary["skipped"].append(name)

        retry_run("cuda-fetch", [sys.executable, "tools/cuda/fetch_cuda.py", "--prefix", str(CUDA_PREFIX)], SOURCE)
        # Stage names in the log, and a bound on the GPU step so that a hung kernel
        # cannot hold the session.
        build_env = {"HEARTH_PTXAS": str(CUDA_PREFIX / "bin" / "ptxas"), **({"HEARTH_NO_COUNT": "1"} if RUN_CONFIG.get("count") is False else {}), "HEARTH_COMMIT": RUN_CONFIG.get("commit", "unknown"), "HEARTH_TRACE": "1", "HEARTH_RUSTC_VERSION": toolchains["stable"]}
        # The amalgamation for the host tests that read a unit the size of a program,
        # when this session fetches it.
        mode = RUN_CONFIG.get("mode", "info")
        # A session that tests or measures fetches the amalgamation, and fails when it
        # cannot: the host tests and the steps named for it measure that file and no
        # other. An information run reads the device alone.
        wants_sqlite = mode != "info" or any("sqlite-amalgamation" in str(path) for path in RUN_CONFIG.get("inputs", [])) or find_baseline() is not None
        if wants_sqlite:
            fetch_sqlite()
            summary["sqlite_sha256"] = SQLITE_SHA256
        host_env = {"HEARTH_SQLITE": str(SQLITE)} if SQLITE.is_file() else {}
        timed_step("host-tests", ["cargo", "test", "--workspace", "--release"], host_env)
        timed_step("build", ["cargo", "build", "--workspace", "--release"], build_env)
        # The embedded kernel text, for offline inspection when the driver rejects a module.
        ptx = max((SOURCE / "target/release/build").rglob("hearth_device.ptx"), key=lambda p: p.stat().st_mtime)
        shutil.copy(ptx, WORKING / "hearth_device.ptx")

        # The amalgamation, for the steps named after it: a bench has fetched it.
        sqlite = SQLITE
        bench = str(SOURCE / "target/release/hearth-bench")
        common = ["--device", "0", "--trace", "--json", str(WORKING / "bench.json"), "--label", RUN_CONFIG.get("label", "")]
        if mode == "info":
            run("bench", [bench, *common, "info"], SOURCE, build_env, timeout=600)
        else:
            inputs = []
            for path in RUN_CONFIG.get("inputs", ["tests/data/boundary.c"]):
                inputs += ["--input", path]
            tile = str(RUN_CONFIG.get("tile", 1))
            iterations = str(RUN_CONFIG.get("iterations", 20))
            verify = ["--verify"]
            gpu_step("bench", [bench, *common, "lex", *inputs, "--tile", tile, "--iterations", iterations, *verify], timeout=900)
            if mode == "test" and verify:
                # The same files as one slab: file boundaries, line numbering from
                # one in every file, and the report of a file that does not close
                # its comment.
                slab_json = WORKING / "slab.json"
                gpu_step(
                    "slab",
                    [bench, "--device", "0", "--trace", "--json", str(slab_json), "slab", *inputs, "--verify"],
                    timeout=600,
                )
                summary["slab"] = json.loads(slab_json.read_text())
                # The directive-decoding pass of stage 2 against the host's decoding.
                decode_json = WORKING / "decode.json"
                gpu_step(
                    "decode",
                    [bench, "--device", "0", "--trace", "--json", str(decode_json), "pp-decode", *inputs],
                    timeout=600,
                )
                summary["decode"] = json.loads(decode_json.read_text())
                # The expansion workers of stage 2 against the host walk's expansion:
                # the macro forms file with short and long task ranges, and the first
                # configured input, which exercises segments spanning `#if` blocks.
                for name, source, task_range in (("expand8", "tests/data/macros.c", "8"), ("expand64", "tests/data/macros.c", "64"), ("expand-input", RUN_CONFIG.get("inputs", ["tests/data/boundary.c"])[0], "16")):
                    expand_json = WORKING / f"{name}.json"
                    command = [bench, "--device", "0", "--trace", "--json", str(expand_json), "pp-expand", "--input", source, "--range", task_range]
                    sanitizer = find_compute_sanitizer()
                    if sanitizer is not None and name == "expand8":
                        # The memory checker names the kernel, thread and address of
                        # every faulty access, before the driver reports the fault. It
                        # slows the kernel many times over, so only this step runs
                        # under it, and its timings are not the expansion's.
                        # The results of the driver's calls are checked by the code, which
                        # returns them as errors; the sanitizer reports memory errors only,
                        # as a reader measures the device's largest stack by requests the
                        # driver refuses.
                        command = [sanitizer, "--tool", "memcheck", "--report-api-errors", "no", "--error-exitcode", "99", *command]
                        summary["expand_memcheck"] = True
                    if gpu_step(name, command, timeout=900):
                        summary[name] = json.loads(expand_json.read_text())
                # The structural index of stage 3 against the host's model of it, under
                # the memory checker: its kernels address their arrays by hand.
                index_json = WORKING / "index.json"
                command = [bench, "--device", "0", "--trace", "--json", str(index_json), "index", "--input", "tests/data/macros.c"]
                sanitizer = find_compute_sanitizer()
                if sanitizer is not None:
                    command = [sanitizer, "--tool", "memcheck", "--report-api-errors", "no", "--error-exitcode", "99", *command]
                    summary["index_memcheck"] = True
                if gpu_step("index", command, timeout=900):
                    summary["index"] = json.loads(index_json.read_text())
                # The declarations of stage 4 read by the device's contexts, every
                # record compared with the host grammar's, under the memory checker.
                declare_json = WORKING / "declare.json"
                command = [bench, "--device", "0", "--trace", "--json", str(declare_json), "declare", "--input", "tests/data/macros.c"]
                if sanitizer is not None:
                    command = [sanitizer, "--tool", "memcheck", "--report-api-errors", "no", "--error-exitcode", "99", *command]
                    summary["declare_memcheck"] = True
                if gpu_step("declare", command, timeout=900):
                    summary["declare"] = json.loads(declare_json.read_text())
                # The function bodies of the amalgamation read by the device's kernel,
                # under the memory checker: the kernel addresses its regions by hand.
                # The amalgamation is fetched for every mode but info.
                if sqlite.is_file():
                    body_json = WORKING / "body-sqlite-memcheck.json"
                    command = [bench, "--device", "0", "--trace", "--json", str(body_json), "body", "--input", str(sqlite), "--iterations", "2"]
                    if sanitizer is not None:
                        command = [sanitizer, "--tool", "memcheck", "--report-api-errors", "no", "--error-exitcode", "99", *command]
                        summary["body_memcheck"] = True
                    if gpu_step("body-sqlite-memcheck", command, timeout=1800):
                        summary["body-sqlite-memcheck"] = json.loads(body_json.read_text())
                    # The amalgamation's declarations read by the three kernels under
                    # the memory checker, the bench's warm-up before its readings included.
                    declare_json = WORKING / "declare-sqlite-memcheck.json"
                    command = [bench, "--device", "0", "--trace", "--json", str(declare_json), "declare", "--input", str(sqlite), "--iterations", "3", "--clock", "warm"]
                    if sanitizer is not None:
                        command = [sanitizer, "--tool", "memcheck", "--report-api-errors", "no", "--error-exitcode", "99", *command]
                    if gpu_step("declare-sqlite-memcheck", command, timeout=1800):
                        summary["declare-sqlite-memcheck"] = json.loads(declare_json.read_text())
                    # The same bodies read and typed by the kernel, every typed node
                    # compared with the host pass's.
                    typed_json = WORKING / "type-sqlite-memcheck.json"
                    command = [bench, "--device", "0", "--trace", "--json", str(typed_json), "body", "--input", str(sqlite), "--iterations", "2", "--typing"]
                    if sanitizer is not None:
                        command = [sanitizer, "--tool", "memcheck", "--report-api-errors", "no", "--error-exitcode", "99", *command]
                    if gpu_step("type-sqlite-memcheck", command, timeout=1800):
                        summary["type-sqlite-memcheck"] = json.loads(typed_json.read_text())

        if mode == "bench":
            probes = ["--input", str(sqlite), "--input", "tests/data/realistic.c:128", "--iterations", "20"]
            gpu_step("probe", [bench, "--device", "0", "probe", *probes], timeout=600)
            # What two readings of the device's clock differ by: the workers time their
            # operations with them, and their cost belongs in the account.
            gpu_step("probe-clock", [bench, "--device", "0", "probe-clock"], timeout=600)
            # What a copy through ordinary and through page-locked memory costs at
            # each size, and what locking the memory costs: the stages choose between
            # them by these numbers.
            transfer_json = WORKING / "transfer.json"
            if gpu_step("transfer", [bench, "--device", "0", "--json", str(transfer_json), "transfer"], timeout=600):
                summary["transfer"] = json.loads(transfer_json.read_text())
            # A unit whose expansion depends on the order its parts are read in: the
            # workers report where they stop, and the host's walk expands it.
            counter_json = WORKING / "expand-counter.json"
            if gpu_step("expand-counter", [bench, "--device", "0", "--trace", "--json", str(counter_json), "pp-expand", "--input", "tests/data/counter.c", "--range", "8"], timeout=600):
                summary["expand-counter"] = json.loads(counter_json.read_text())
            if not sqlite.is_file():
                raise FileNotFoundError(f"the amalgamation is not at {sqlite}: the steps named for it cannot run")
            # The structural index of the amalgamation, twenty times on a GPU under
            # load, every index compared with the host's model of it.
            index_json = WORKING / "index-sqlite.json"
            if gpu_step("index-sqlite", [bench, "--device", "0", "--trace", "--json", str(index_json), "index", "--input", str(sqlite), "--iterations", "20", "--clock", "warm"], timeout=1800):
                summary["index-sqlite"] = json.loads(index_json.read_text())
            # The declarations of the amalgamation read on the GPU, twenty times
            # under load, every record compared with the host grammar's.
            declare_json = WORKING / "declare-sqlite.json"
            if gpu_step("declare-sqlite", [bench, "--device", "0", "--trace", "--json", str(declare_json), "declare", "--input", str(sqlite), "--iterations", "20", "--clock", "warm"], timeout=1800):
                summary["declare-sqlite"] = json.loads(declare_json.read_text())
            # The function bodies of the amalgamation read on the GPU, twenty times
            # under load, every record compared with the host grammar's.
            body_json = WORKING / "body-sqlite.json"
            if gpu_step("body-sqlite", [bench, "--device", "0", "--trace", "--json", str(body_json), "body", "--input", str(sqlite), "--iterations", "20", "--clock", "warm"], timeout=1800):
                summary["body-sqlite"] = json.loads(body_json.read_text())
            # The same bodies read and typed on the GPU, twenty times under load,
            # every typed node compared with the host pass's.
            typed_json = WORKING / "type-sqlite.json"
            if gpu_step("type-sqlite", [bench, "--device", "0", "--trace", "--json", str(typed_json), "body", "--input", str(sqlite), "--iterations", "20", "--clock", "warm", "--typing"], timeout=1800):
                summary["type-sqlite"] = json.loads(typed_json.read_text())
            # The whole of stage 2 on the amalgamation: the host walk, then the
            # expansion workers over the walk's segments, at three task ranges. At
            # the middle one, with waves of two sizes: the wave sets how many
            # streaming multiprocessors work at once.
            settings = {"256": ["--workers", "4096,10240"]}
            for name, task_range in (("expand-sqlite-256", "256"), ("expand-sqlite-1024", "1024"), ("expand-sqlite-64", "64")):
                expand_json = WORKING / f"{name}.json"
                if gpu_step(name, [bench, "--device", "0", "--trace", "--json", str(expand_json), "pp-expand", "--input", str(sqlite), "--range", task_range, *settings.get(task_range, [])], timeout=1800):
                    summary[name] = json.loads(expand_json.read_text())
            # The tasks cut at macro names as well as every 256 tokens, in blocks
            # of 32 threads: in a wave of 10,240 tasks and in one of 32,768, which
            # holds nearly every task of the amalgamation at once.
            residency_json = WORKING / "expand-sqlite-residency.json"
            if gpu_step("expand-sqlite-residency", [bench, "--device", "0", "--trace", "--json", str(residency_json), "pp-expand", "--input", str(sqlite), "--range", "256", "--workers", "10240,32768", "--block", "32"], timeout=1800):
                summary["expand-sqlite-residency"] = json.loads(residency_json.read_text())
            # The kernel assembled under register limits, which set how many threads a
            # streaming multiprocessor keeps: at the assembler's choice the kernel
            # holds 255 registers a thread and 11 KB of local memory, and one block
            # of 256 threads runs on a multiprocessor at a time. Under a limit more
            # do, if the spills the limit costs do not outweigh the latency the extra
            # threads hide; the waves are sized to fill each occupancy.
            registers_json = WORKING / "expand-sqlite-registers.json"
            if gpu_step("expand-sqlite-registers", [bench, "--device", "0", "--trace", "--json", str(registers_json), "pp-expand", "--input", str(sqlite), "--range", "256", "--max-registers", "64,96,128", "--workers", "10240,20480,40960", "--clock", "warm"], timeout=1800):
                summary["expand-sqlite-registers"] = json.loads(registers_json.read_text())
            # The expansion in blocks of 32 threads in the two clock states the
            # reference compiler is measured in below: on an idle GPU and on one
            # kept under load, so that the two compilers are compared alike. Under
            # load, with the workers' storage interleaved and with each worker's
            # part of it contiguous, in a wave of 10,240 tasks and in one of
            # 32,768, which holds nearly every task of the amalgamation at once.
            for state in ("cold", "warm"):
                variants = ["--workers", "10240,32768", "--layout", "interleaved,packed"] if state == "warm" else ["--workers", "10240"]
                clock_json = WORKING / f"expand-sqlite-{state}.json"
                if gpu_step(f"expand-sqlite-{state}", [bench, "--device", "0", "--trace", "--json", str(clock_json), "pp-expand", "--input", str(sqlite), "--range", "256", "--block", "32", "--clock", state, *variants], timeout=1800):
                    summary[f"expand-sqlite-{state}"] = json.loads(clock_json.read_text())
        comparison = None
        if find_baseline() is not None:
            # The reference compiler on an idle GPU and then on one just under load: a
            # GPU raises its clock while it is busy, and a compiler's kernels take the
            # clock they find. Hearth's own expansions are timed in both states below.
            comparison = {state: compare(build_env, [SQLITE, SOURCE / "tests/data/realistic.c"], state) for state in ("cold", "warm")}
        summary["comparison"] = comparison
        # A token buffer that is too small must produce an error, never a truncated
        # token stream.
        run("overflow-probe", [bench, "--device", "0", "lex", "--input", "tests/data/boundary.c", "--token-capacity", "100"], SOURCE, build_env, timeout=600)
        summary["overflow_reported"] = True

        verification = None
        if (WORKING / "bench.json").exists():
            report = json.loads((WORKING / "bench.json").read_text())
            verification = [r["mismatches"] for r in report["results"]]
            # The clock each benchmark iteration ran at, for device 0.
            rows = clock_rows("bench")
            summary["bench_clock_mhz"] = [
                {"path": r["path"], "per_sample": [clock_at_sample(rows, at) for at in r["sample_wall_ms"]]}
                for r in report["results"]
            ]
        summary["verification_mismatches"] = verification
        summary["ok"] = mode != "test" or bool(verification) and all(m == 0 for m in verification)
        if summary["ok"] and "slab" in summary:
            summary["ok"] = slab_ok(summary["slab"])
        if summary["ok"] and "decode" in summary:
            summary["ok"] = decode_ok(summary["decode"])
        for name in ("expand8", "expand64", "expand-input"):
            if summary["ok"] and name in summary:
                summary["ok"] = expand_ok(summary[name])
        for name in ("index", "index-sqlite", "declare", "declare-sqlite"):
            # Every indexing and every reading succeeded and none differed from the host's.
            if summary["ok"] and name in summary:
                summary["ok"] = summary[name]["ok"]
        if summary["ok"] and "expand-counter" in summary:
            # Every setting took the host's path for the unit and none reported a difference.
            variants = summary["expand-counter"]["variants"]
            summary["ok"] = bool(variants) and all(v["expanded_by_host"] and v["ok"] for v in variants)
    except Exception:
        summary["ok"] = False
        summary["error"] = traceback.format_exc()
        log(summary["error"])
    summary["wall_seconds"] = round(time.time() - started, 1)
    # The inputs are identified by checksum in this record; the copies would only
    # slow the download of the results.
    for path in (WORKING / "gpucc", WORKING / "sqlite.zip", SQLITE):
        path.unlink(missing_ok=True)
    (WORKING / "run.json").write_text(json.dumps(summary, indent=1))
    log(f"done: ok={summary.get('ok')} in {summary['wall_seconds']}s")
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
