#!/usr/bin/env python3
"""The running time of the code Hearth emits against GCC's `-O0`, on this host.

Each program is compiled by `gcc -O0` and by `hearthc -c` (linked with gcc), and the
two binaries run alternately `--runs` times; the medians are compared. The programs
are loop-heavy and print a checksum, which the two must agree on.
"""

import argparse
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

PROGRAMS = {
    "intloop": """
#include <stdio.h>
int main(void) {
    unsigned long s = 0;
    for (int i = 0; i < 20000000; i++) { s += (unsigned long)i * 3 + (s >> 3); s ^= i; }
    printf("%lu\\n", s);
    return 0;
}
""",
    "fib": """
#include <stdio.h>
int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
int main(void) { printf("%d\\n", fib(30)); return 0; }
""",
    "doubleloop": """
#include <stdio.h>
double work(double x) { return x * 1.000001 + 0.5; }
int main(void) {
    double a = 0.5;
    for (int i = 0; i < 10000000; i++) { a = work(a); if (a > 1000.0) a -= 999.0; }
    printf("%.6f\\n", a);
    return 0;
}
""",
    "memsum": """
#include <stdio.h>
int a[1 << 16];
int main(void) {
    long s = 0;
    for (int i = 0; i < (1 << 16); i++) a[i] = i * 7;
    for (int r = 0; r < 400; r++) for (int i = 0; i < (1 << 16); i++) s += a[i] ^ r;
    printf("%ld\\n", s);
    return 0;
}
""",
    "structs": """
#include <stdio.h>
struct P { int x, y; };
struct P add(struct P a, struct P b) { struct P r = { a.x + b.x, a.y + b.y }; return r; }
int main(void) {
    struct P a = { 1, 2 }, b = { 3, 4 }, c = { 0, 0 };
    for (int i = 0; i < 5000000; i++) { c = add(c, a); c = add(c, b); c.x -= 10; c.y -= 10; }
    printf("%d %d\\n", c.x, c.y);
    return 0;
}
""",
}


def run(binary):
    started = time.perf_counter()
    found = subprocess.run([binary], capture_output=True, text=True)
    return time.perf_counter() - started, found.stdout.strip(), found.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--hearthc", default=os.environ.get("HEARTHC", "target/release/hearthc"))
    parser.add_argument("--emit", default="allocated", help="hearthc's emission")
    parser.add_argument("--optimize", default="0", help="hearthc's -O level")
    options = parser.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    hearthc = options.hearthc if os.path.isabs(options.hearthc) else os.path.join(root, options.hearthc)
    if not os.path.exists(hearthc):
        sys.exit(f"no hearthc at {hearthc}; build it with `cargo build --release -p hearthc`")
    rows = []
    with tempfile.TemporaryDirectory() as work:
        for name, source in PROGRAMS.items():
            c = os.path.join(work, f"{name}.c")
            with open(c, "w") as handle:
                handle.write(source)
            gcc = os.path.join(work, f"{name}-gcc")
            subprocess.run(["gcc", "-std=gnu99", "-O0", "-o", gcc, c], check=True)
            obj = os.path.join(work, f"{name}.o")
            built = subprocess.run(
                [hearthc, "-c", c, "--emit", options.emit, "-O", options.optimize, "-o", obj], capture_output=True, text=True
            )
            if built.returncode != 0:
                sys.exit(f"hearthc refused {name}:\n{built.stderr}")
            ours = os.path.join(work, f"{name}-hearth")
            subprocess.run(["gcc", "-o", ours, obj], check=True)
            gcc_seconds, gcc_out, gcc_code = run(gcc)
            ours_seconds, ours_out, ours_code = run(ours)
            if gcc_out != ours_out or gcc_code != 0 or ours_code != 0:
                sys.exit(f"{name}: the outputs differ: gcc {gcc_out!r} ({gcc_code}), hearth {ours_out!r} ({ours_code})")
            gcc_times, ours_times = [], []
            for _ in range(options.runs):
                gcc_times.append(run(gcc)[0])
                ours_times.append(run(ours)[0])
            gcc_median, ours_median = statistics.median(gcc_times), statistics.median(ours_times)
            rows.append((name, gcc_median, ours_median))
            print(f"{name:12s} gcc -O0 {gcc_median * 1000:9.1f} ms   hearth {ours_median * 1000:9.1f} ms   "
                  f"hearth/gcc {ours_median / gcc_median:5.2f}   output {gcc_out}")
    print(f"geometric mean of hearth/gcc: {statistics.geometric_mean(o / g for _, g, o in rows):.2f}")


if __name__ == "__main__":
    main()
