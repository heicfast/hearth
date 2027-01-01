#!/usr/bin/env python3
"""Fetch the CUDA components Hearth needs from NVIDIA's redistributable archives.

Only the compiler (nvcc, ptxas), its disassemblers, the runtime headers and CCCL are
installed, into a prefix outside any system directory. No GPU or driver is required. Every archive's
SHA-256 is checked against NVIDIA's manifest.

Usage: python3 tools/cuda/fetch_cuda.py [--version 13.2.0] [--prefix DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

BASE = "https://developer.download.nvidia.com/compute/cuda/redist"
# The disassemblers read the assembled kernels: which loads and stores of local
# memory the hot paths hold, where the engine's time goes.
COMPONENTS = ("cuda_nvcc", "cuda_cudart", "cuda_crt", "cuda_cccl", "libnvvm", "cuda_nvdisasm", "cuda_cuobjdump")


def fetch(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as response, dest.open("wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def install(archive: Path, prefix: Path) -> None:
    """Extract `archive`, dropping the single top-level directory."""
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if "/" in m.name]
        for member in members:
            member.name = member.name.split("/", 1)[1]
        tar.extractall(prefix, members=members, filter="data")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", default="13.2.0", help="CUDA release label (default 13.2.0)")
    parser.add_argument(
        "--prefix",
        default=os.environ.get("HEARTH_CUDA_PREFIX", str(Path.home() / ".cache" / "hearth" / "cuda")),
    )
    args = parser.parse_args()

    with urllib.request.urlopen(f"{BASE}/redistrib_{args.version}.json", timeout=60) as response:
        manifest = json.load(response)

    prefix = Path(args.prefix)
    # The stamp names the components too: a component added since the last fetch
    # is fetched, the others are extracted from the cached archives again.
    stamp = prefix / ".complete"
    if stamp.exists() and stamp.read_text() == f"{args.version} {' '.join(COMPONENTS)}":
        print(prefix)
        return 0
    prefix.mkdir(parents=True, exist_ok=True)
    cache = prefix / "archives"
    cache.mkdir(exist_ok=True)

    for name in COMPONENTS:
        archive = manifest[name]["linux-x86_64"]
        path = cache / Path(archive["relative_path"]).name
        if not path.exists() or sha256(path) != archive["sha256"]:
            print(f"fetching {path.name} ({int(archive['size']) >> 20} MiB)", file=sys.stderr)
            fetch(f"{BASE}/{archive['relative_path']}", path)
        if sha256(path) != archive["sha256"]:
            print(f"sha256 mismatch for {path}", file=sys.stderr)
            return 1
        install(path, prefix)
        path.unlink()

    stamp.write_text(f"{args.version} {' '.join(COMPONENTS)}")
    print(prefix)
    return 0


if __name__ == "__main__":
    sys.exit(main())
