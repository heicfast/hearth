"""Builds the reference compiler (gpucc) for the baseline comparison. Kaggle script
kernel, CPU-only session: the build needs nvcc but no GPU.

The source arrives as a dataset holding the reference project's tree and Hearth's
tools/cuda/fetch_cuda.py next to it. The binary and the build log are written to the
notebook's working directory.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

WORKING = Path("/kaggle/working")
CUDA = Path("/root/.cache/hearth/cuda")


def log(message: str) -> None:
    print(f"[baseline {time.strftime('%H:%M:%S')}] {message}", flush=True)


def run(name: str, command: list[str], cwd: Path, env: dict | None = None) -> str:
    log(f"{name}: {' '.join(command)}")
    started = time.time()
    result = subprocess.run(command, cwd=cwd, env={**os.environ, **(env or {})}, capture_output=True, text=True)
    output = result.stdout + result.stderr
    (WORKING / f"{name}.log").write_text(output)
    log(f"{name}: exit {result.returncode} in {time.time() - started:.1f}s")
    if result.returncode != 0:
        raise RuntimeError(f"{name} failed:\n{output[-4000:]}")
    return output


def find_source() -> Path:
    """The reference project's tree: the directory holding Makefile and src/gpu_lexer.cuh."""
    for candidate in sorted(Path("/kaggle/input").rglob("gpu_lexer.cuh")):
        root = candidate.parent.parent
        if (root / "Makefile").is_file():
            return root
    raise FileNotFoundError("reference project not found under /kaggle/input")


def main() -> int:
    summary: dict = {"steps": {}}
    try:
        source = find_source()
        fetch = next(Path("/kaggle/input").rglob("fetch_cuda.py"))
        summary["source"] = str(source)
        shutil.copytree(source, "/tmp/gpucc")
        build = Path("/tmp/gpucc")

        def timed(name: str, command: list[str], cwd: Path, env: dict | None = None) -> str:
            before = time.time()
            output = run(name, command, cwd, env)
            summary["steps"][name] = round(time.time() - before, 1)
            return output

        timed("cuda-fetch", [sys.executable, str(fetch), "--prefix", str(CUDA)], WORKING)
        # The redistributable archives keep the runtime libraries outside nvcc's default
        # search path; the linker finds them through LIBRARY_PATH.
        env = {
            "PATH": f"{CUDA / 'bin'}:{os.environ['PATH']}",
            "CUDA_HOME": str(CUDA),
            "LIBRARY_PATH": str(CUDA / "lib"),
            "LD_LIBRARY_PATH": f"{CUDA / 'lib'}:{CUDA / 'nvvm' / 'lib64'}",
        }
        summary["gcc"] = run("gcc-version", ["gcc", "--version"], WORKING, env).splitlines()[0]
        summary["nvcc"] = run("nvcc-version", ["nvcc", "--version"], WORKING, env).strip().splitlines()[-1]
        summary["cpu_count"] = os.cpu_count()
        # CUDA 13 ships CUB under include/cccl; the reference includes <cub/cub.cuh>.
        nvcc = f"nvcc -I{CUDA / 'include' / 'cccl'}"
        timed("build", ["make", "-j4", f"NVCC={nvcc}", "GPU_ARCH=sm_75", "build/gpucc"], build, env)
        shutil.copy(build / "build" / "gpucc", WORKING / "gpucc")
        summary["binary_bytes"] = (WORKING / "gpucc").stat().st_size
        summary["help"] = run("gpucc-help", [str(WORKING / "gpucc"), "--help"], WORKING, env)[:2000]
        summary["ok"] = True
    except Exception:
        summary["ok"] = False
        summary["error"] = traceback.format_exc()
        log(summary["error"])
    (WORKING / "baseline.json").write_text(json.dumps(summary, indent=1))
    log(f"done: ok={summary.get('ok')}")
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
