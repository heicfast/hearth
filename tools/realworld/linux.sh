#!/bin/bash
# Builds the Linux kernel with one compiler configuration and a static BusyBox, then
# boots the kernel in QEMU with the BusyBox as its only process, and records the
# build's time, the sizes and the boot's time to the first user process.
#
#   linux.sh --compiler gcc --flags=-O2 --runs 1 --json linux.json
#
# The kernel is defconfig'd for x86_64; the boot runs under QEMU's emulation (no
# KVM on a hosted runner), so the boot time measures the emulated kernel's start
# and says so in its record. The compilers' own time is measured through a shim on
# the PATH, as tools/realworld/realworld.py measures the other targets.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
COMPILER=gcc
FLAGS=-O2
RUNS=1
WORK=/tmp/hearth-linux
OUT=""
# Each option as `--name value` or `--name=value`; a value that begins with a dash is
# written the second way.
while [ $# -gt 0 ]; do
  name=${1%%=*}; value=${1#*=}
  case "$name" in
    --compiler|--flags|--runs|--work|--json) ;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
  if [ "$name" = "$1" ]; then value=$2; shift; fi
  case "$name" in
    --compiler) COMPILER=$value;;
    --flags) FLAGS=$value;;
    --runs) RUNS=$value;;
    --work) WORK=$value;;
    --json) OUT=$value;;
  esac
  shift
done
mkdir -p "$WORK"
JOBS=$(nproc)
REAL=$(command -v "$COMPILER")
VERSION=$("$REAL" --version | head -1)

# The compiler shim: the build system's CC, which times every call.
SHIMDIR=$WORK/shim
mkdir -p "$SHIMDIR"
SHIM=$SHIMDIR/$COMPILER
cat > "$SHIM" <<EOF
#!/usr/bin/env python3
import json, subprocess, sys, time
started = time.perf_counter()
result = subprocess.run(["$REAL", *sys.argv[1:]])
with open("$SHIM.log", "a") as log:
    log.write(json.dumps({"seconds": time.perf_counter() - started}) + "\n")
sys.exit(result.returncode)
EOF
chmod +x "$SHIM"

fetch() {
  # $1 url, $2 sha256, $3 archive name: into the work directory, by checksum.
  local url=$1 sum=$2 name=$3
  for attempt in 1 2 3 4 5; do
    [ -f "$WORK/$name" ] && [ "$(sha256sum "$WORK/$name" | cut -d' ' -f1)" = "$sum" ] && return
    curl -sSL --fail --connect-timeout 20 --max-time 1800 -o "$WORK/$name" "$url" || sleep 5
  done
  [ "$(sha256sum "$WORK/$name" | cut -d' ' -f1)" = "$sum" ] || { echo "$name is not the pinned source" >&2; exit 1; }
}

KERNEL_SUM=d450ab215de4e1f8bb85e0f4216760fa33fd024b4526b144f4ce0d9012b29c9e
BUSYBOX_SUM=3311dff32e746499f4df0d5df04d7eb396382d7e108bb9250e7b519b837043a4
fetch https://cdn.kernel.org/pub/linux/kernel/v6.x/linux-6.12.6.tar.xz $KERNEL_SUM linux.tar.xz
fetch https://busybox.net/downloads/busybox-1.37.0.tar.bz2 $BUSYBOX_SUM busybox.tar.bz2

# The static BusyBox: the first user process, built with the host's cc.
if [ ! -x "$WORK/busybox-1.37.0/busybox" ]; then
  rm -rf "$WORK/busybox-1.37.0"
  tar -xjf "$WORK/busybox.tar.bz2" -C "$WORK"
  # Static, and without `tc`, which reads CBQ structures the kernel headers of 6.8 on no
  # longer define (tools/realworld/targets.json).
  ( cd "$WORK/busybox-1.37.0" && make defconfig >/dev/null && sed -i -e 's/^# CONFIG_STATIC is not set/CONFIG_STATIC=y/' -e 's/^CONFIG_TC=y/# CONFIG_TC is not set/' .config && make -j"$JOBS" >/dev/null 2>&1 )
fi
[ -x "$WORK/busybox-1.37.0/busybox" ] || { echo "BusyBox did not build" >&2; exit 1; }

# The initramfs: the BusyBox and an init that mounts the kernel's file systems,
# prints the marker with the kernel's own uptime, and powers off.
INITRAMFS=$WORK/initramfs.cpio.gz
rm -rf "$WORK/initramfs" && mkdir -p "$WORK/initramfs"/{bin,proc,sys,dev}
cp "$WORK/busybox-1.37.0/busybox" "$WORK/initramfs/bin/busybox"
cat > "$WORK/initramfs/init" <<'EOF'
#!/bin/busybox sh
/bin/busybox --install -s /bin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
echo "HEARTH_BOOT_OK uptime=$(cut -d' ' -f1 /proc/uptime) gcc=$(cat /proc/version)"
poweroff -f
EOF
chmod +x "$WORK/initramfs/init"
( cd "$WORK/initramfs" && find . | cpio -o -H newc --quiet | gzip -9 > "$INITRAMFS" )

elapsed() { python3 -I -c "import sys; print(f'{float(sys.argv[2]) - float(sys.argv[1]):.3f}')" "$1" "$2"; }

# A JSON object from the shell's values: `record key=kind:value...` with the numbers
# as Python reads them, so a malformed value fails here, at its own record.
record() {
  python3 -I - "$@" <<'EOF'
import json, sys
record = {}
for item in sys.argv[1:]:
    key, value = item.split("=", 1)
    kind, value = value.split(":", 1)
    record[key] = {"int": int, "float": float, "json": json.loads}[kind](value) if value != "" else None
print(json.dumps(record))
EOF
}

# The timed builds: each from a clean tree; the last one's tree is kept for the boots.
: > "$WORK/builds.jsonl"
for run in $(seq 1 "$RUNS"); do
  rm -rf "$WORK/linux-6.12.6" "$WORK/build"
  tar -xJf "$WORK/linux.tar.xz" -C "$WORK"
  rm -f "$SHIM.log"
  started=$(date +%s.%N)
  ( cd "$WORK/linux-6.12.6" && make O="$WORK/build" defconfig >/dev/null 2>&1 && PATH="$SHIMDIR:$PATH" make O="$WORK/build" -j"$JOBS" CC="$COMPILER" KCFLAGS="$FLAGS" >"$WORK/build.log" 2>&1 )
  wall=$(elapsed "$started" "$(date +%s.%N)")
  compiler=$(python3 -I -c "import json,sys; calls=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]; print(json.dumps({'seconds': sum(c['seconds'] for c in calls), 'calls': len(calls)}))" "$SHIM.log")
  objects=$(find "$WORK/build" -name '*.o' | wc -l)
  kernel_bytes=$(stat -c %s "$WORK/build/arch/x86/boot/bzImage")
  rm -rf "$WORK/linux-6.12.6"
  record "run=int:$run" "wall_seconds=float:$wall" "compiler=json:$compiler" "objects=int:$objects" "bzimage_bytes=int:$kernel_bytes" >> "$WORK/builds.jsonl"
done
[ -f "$WORK/build/arch/x86/boot/bzImage" ] || { echo "the kernel did not build; see $WORK/build.log" >&2; tail -40 "$WORK/build.log" >&2; exit 1; }

# The boots of that kernel: QEMU's emulation, serial to a file, until the marker
# or the bound; each from QEMU's start to the first user process.
: > "$WORK/boots.jsonl"
for boot in 1 2 3; do
  rm -f "$WORK/serial-$boot.log"
  started=$(date +%s.%N)
  timeout 900 qemu-system-x86_64 -m 512M -smp 1 -kernel "$WORK/build/arch/x86/boot/bzImage" -initrd "$INITRAMFS" \
    -append "console=ttyS0 panic=-1 loglevel=4" -nographic -no-reboot -cpu max \
    >"$WORK/serial-$boot.log" 2>&1 || true
  wall=$(elapsed "$started" "$(date +%s.%N)")
  uptime=$(grep -o 'HEARTH_BOOT_OK uptime=[0-9.]*' "$WORK/serial-$boot.log" | tail -1 | cut -d= -f2)
  ok=false; [ -n "$uptime" ] && ok=true
  record "boot=int:$boot" "wall_seconds=float:$wall" "kernel_uptime_seconds=float:${uptime:-}" "ok=json:$ok" >> "$WORK/boots.jsonl"
done

python3 -I - "$OUT" "$COMPILER" "$VERSION" "$FLAGS" "$JOBS" "$WORK/builds.jsonl" "$WORK/boots.jsonl" <<'EOF'
import json, sys
out, compiler, version, flags, jobs, builds_file, boots_file = sys.argv[1:8]
def lines(path): return [json.loads(line) for line in open(path) if line.strip()]
builds, boots = lines(builds_file), lines(boots_file)
record = {
    "schema": 1, "target": "linux", "target_sha256": "d450ab215de4e1f8bb85e0f4216760fa33fd024b4526b144f4ce0d9012b29c9e",
    "compiler": compiler, "compiler_version": version, "flags": flags, "host": f"{jobs} cpus",
    "config": "x86_64 defconfig", "builds": builds,
    "wall_seconds_best": min(b["wall_seconds"] for b in builds),
    "compiler_seconds_best": min(b["compiler"]["seconds"] for b in builds),
    "compiler_calls": builds[0]["compiler"]["calls"], "objects": builds[0]["objects"],
    "bzimage_bytes": builds[0]["bzimage_bytes"],
    "boot": {"method": "QEMU TCG emulation, one virtual CPU, 512 MB; the kernel's own uptime at its first user process",
             "runs": boots, "kernel_uptime_seconds_best": min((b["kernel_uptime_seconds"] for b in boots if b["ok"]), default=None)},
    "ok": all(b["ok"] for b in boots),
}
text = json.dumps(record, indent=1)
if out: open(out, "w").write(text + "\n")
print(text)
sys.exit(0 if record["ok"] else 1)
EOF
