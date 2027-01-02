//! The emitted assembly means what GCC compiles the program to: each program's
//! functions are lowered, allocated, laid out and written as assembly, which GNU `as`
//! assembles and the linker links with the library; the program runs, and its output is
//! the output of the program GCC compiles from the same source. `RUN=<text>` keeps the
//! programs containing the text; `SHOW=1` prints their assembly; `TEXT=<directory>`
//! writes every program's assembly there, under the hash of its text.

use std::collections::HashMap;
use std::process::Command;
use std::sync::atomic::AtomicU32;

use hearth_abi::bind::{SymbolKind, Tables};
use hearth_abi::ir::{Ir, IrArg, IrAsm};
use hearth_abi::pp::expand::PpToken;
use hearth_abi::types::NO_TYPE;
use hearth_emit::text::{self, Function, Symbol};
use hearth_frontend::bind::bind;
use hearth_frontend::declare::{Unit, read};
use hearth_frontend::pp::{self, MemoryHeaders};

// The programs the lowering and both emitters are measured with, run through this
// emitter too.
mod corpus {
    include!("../../hearth-frontend/tests/common/programs.rs");
}

/// A program: the C of its function, and the statement `main` prints its result with.
const PROGRAMS: &[(&str, &str)] = &[
    ("int f(int a, int b) { int c = a + b * 2; return c - a; }", "f(7, 3)"),
    // A `volatile` floating local: its type is qualified, and is classified as the
    // type it qualifies.
    ("double f(double y) { volatile double tx = y, p = tx * 2.0; return p + tx; }", "f(1.5)"),
    // A call's floating result, in the ABI's register, handed to a call directly.
    (
        "double mean(double a, double b) { return (a + b) / 2; } double f(void) { return mean(1.0, 2.0) + mean(3.0, 4.5); }",
        "f()",
    ),
    ("long g(long x) { return x + 1; } int f(int a) { return (int)g(a); }", "f(7)"),
    ("int f(int a) { return (long long)a * 2; }", "f(7)"),
    // A string literal in a variadic argument decays to a pointer, never to its bytes.
    ("int f(void) { return printf(\"%s %s\\n\", \"a\", \"b\"); }", "f()"),
    (
        "int sprintf(char *, const char *, ...); int f(void) { char line[8]; sprintf(line, \"%d,%d\", 31, 42); return line[3]; }",
        "f()",
    ),
    ("int f(unsigned a) { return (int)(unsigned long)a * 3; }", "f(4000000000u)"),
    (
        "unsigned long f(unsigned short a, unsigned char b) { return (unsigned long)a << 24 | (unsigned long)b; }",
        "f(65535, 200)",
    ),
    ("int g = 5; int f(void) { g += 2; return g; }", "f()"),
    ("int g; static int s = 3; int f(int a) { s += a; g = s * 2; return g + s; }", "f(4)"),
    ("int a[3] = { 1, 2, 3 }; int f(void) { a[1] = a[0] + a[2]; return a[1]; }", "f()"),
    ("char *p = \"hi\"; int f(void) { p++; return p[0]; }", "f()"),
    ("int x = 7; int *q = &x; int f(void) { return *q + 1; }", "f()"),
    ("struct S { int a; char b; }; struct S s = { 4, 'c' }; int f(void) { s.a += s.b; return s.a; }", "f()"),
    ("double d = 1.5; int f(void) { return (int)(d * 2); }", "f()"),
    ("int g = 9; int f(void) { static int *p = &g; return *p; }", "f()"),
    ("short s = -2; unsigned u = 4000000000u; int f(void) { return (int)(s + (int)u); }", "f()"),
    ("long l = 1234567890123L; int f(void) { return (int)(l >> 20); }", "f()"),
    // A small object copied into one whose address is in a register of its own: the
    // words move through `%rax` after both addresses are in the scratches.
    (
        "struct Item { long a, b, c; }; struct Item zero = { 11, 22, 33 }; \
         struct List { int n; long pad; struct Item a[2]; }; struct List store; \
         struct List *fresh(int n) { store.n = n % 2; return &store; } \
         int f(void) { struct List *list = fresh(24); struct Item *p = &list->a[list->n++]; \
         *p = zero; return (int)(p->a + p->b + p->c) * 10 + store.n; }",
        "f()",
    ),
    // A structure copied into a member at a displacement, from one a pointer names:
    // the copy's two addresses are in the two scratches before a word moves.
    (
        "struct Token { const char *z; int n; }; struct Parse { int x; struct Token name; }; \
         struct Parse holder; struct Parse *open(void) { return &holder; } struct Token source = { \"abc\", 3 }; \
         int f(void) { struct Parse *p = open(); struct Token *t = &source; p->name = *t; \
         return p->name.n + (int)(p->name.z[0]); }",
        "f()",
    ),
    // A value both arms of `||` define: the constant of the short arm does not fold
    // into the readers of the comparison's result, which is the same register.
    (
        "int g = 1; void *h(int n, void **p) { *p = (void *)(long)n; return 0; } void *x(int n) { return (void *)(long)n; } \
         void *f(unsigned long long n) { void *p; \
         if (n == 0 || n > 2147337904) { p = 0; } else if (g) { h((int)n, &p); } else { p = x((int)n); } \
         return p; }",
        "(long)(f(0) == 0) + (long)(f(2147337905) == 0) + (long)(f(100) == 0) + !g",
    ),
    // Members through pointers loaded from their objects, one of them set in either
    // arm of a branch: the loaded pointer is a value in its slot, which a displacement
    // does not fold into — the member's address is the pointer's own, plus the offset.
    (
        "struct M { long a, b, c; }; struct G { int x; struct M mutex; } g; int core = 1; \
         struct M source = { 11, 22, 33 }; \
         struct M *def(void) { return &source; } struct M *noop(void) { return &g.mutex; } \
         int f(void) { struct M const *pFrom; struct M *pTo = &g.mutex; \
         if (core) { pFrom = def(); } else { pFrom = noop(); } \
         pTo->a = pFrom->a; pTo->b = pFrom->b; pTo->c = pFrom->c; \
         return (int)(g.mutex.a + g.mutex.b + g.mutex.c); }",
        "f()",
    ),
    // A call's arguments in memory, more of them than the registers hold: the ones
    // spilled are read through a register on their way to the stack.
    (
        "long many(long a, long b, long c, long d, long e, long f, long g, long h, long i, long j, long k, long l, \
         long m, long n, long o, long p) { return a + 2*b + 3*c + 4*d + 5*e + 6*f + 7*g + 8*h + 9*i + 10*j + 11*k + \
         12*l + 13*m + 14*n + 15*o + 16*p; } \
         long f(long x) { long a = x + 1, b = x + 2, c = x + 3, d = x + 4, e = x + 5, g = x + 6, h = x + 7, \
         i = x + 8, j = x + 9, k = x + 10, l = x + 11, m = x + 12, n = x + 13, o = x + 14, p = x + 15, q = x + 16; \
         long z = many(a, b, c, d, e, g, h, i, j, k, l, m, n, o, p, q); \
         return z + a + b + c + d + e + g + h + i + j + k + l + m + n + o + p + q; }",
        "f(10)",
    ),
    ("static char m[8] = \"ab\"; int f(void) { m[2] = 'c'; return m[0] + m[2]; }", "f()"),
    ("int f(int n) { int s = 0; for (int i = 0; i < n; i++) { if (i == 3) continue; s += i; } return s; }", "f(8)"),
    ("int f(int n) { switch (n) { case 1: return 10; case 2: case 3: return 20; default: break; } return 0; }", "f(2)"),
    ("int f(int n) { int x = 0; goto skip; x = 1; skip: return x + n; }", "f(4)"),
    ("int f(int a, int b) { return a < b ? a * 2 : b * 3; }", "f(9, 4)"),
    ("int f(int a, int b) { return (a && b) || !a; }", "f(0, 5)"),
    (
        "int f(void) { int x = 1; x += 2; x -= 1; x *= 3; x /= 2; x %= 2; x <<= 4; x >>= 1; x &= 12; x |= 8; x ^= 1; return x; }",
        "f()",
    ),
    ("int f(int x) { return -x + +x + ~x; }", "f(3)"),
    ("int f(void) { int x = 7; return x / -2 + x % 3; }", "f()"),
    ("int f(void) { unsigned x = 1u; return x - 2u > 0; }", "f()"),
    ("int f(void) { char c = 'a'; short s = c * 3; long l = s * 1000; return (int)(l / 7) + (char)300; }", "f()"),
    ("int f(void) { int x = 5; int *p = &x; *p = 6; p[0] += 2; return *p; }", "f()"),
    ("int f(void) { int a[2] = { 1, 2 }; int *p = a; return *(p + 1) * 10 + p[0]; }", "f()"),
    ("int f(void) { float x = 1.5; double y = x * 2.0; return (int)y * 100 + (int)(x * 4.0f); }", "f()"),
    ("int f(void) { double d = 7.5; int i = (int)d; float g = (float)i / 2.0f; return i * 10 + (int)g; }", "f()"),
    (
        "int f(void) { struct S { int a; int b : 3; unsigned c : 5; }; struct S s = { 1, 2, 3 }; s.b = -1; s.c += 2; return s.a * 100 + (s.b + 4) * 10 + (int)s.c; }",
        "f()",
    ),
    ("int f(void) { int x = 0; { int x = 1; x += 2; } return x; }", "f()"),
    ("int f(void) { int a[2] = { 0, 0 }; return sizeof a + sizeof(int[3]); }", "f()"),
    ("int f(int n) { enum E { A = 1, B } e = B; return e == A ? n : -n; }", "f(5)"),
    ("int f(void) { struct S { int a; } s = { 1 }, t = s; t.a += s.a; return t.a; }", "f()"),
    ("int f(void) { int a[3] = { 7, 1 }; return a[0] * 100 + a[1] * 10 + a[2]; }", "f()"),
    (
        "int f(void) { int a[2][2] = { 1, { 2, 3 } }; return a[0][0] * 1000 + a[0][1] * 100 + a[1][0] * 10 + a[1][1]; }",
        "f()",
    ),
    (
        "int f(void) { struct A { int a[2]; int b; }; struct A s = { 1, 2, 3 }; return s.a[0] * 100 + s.a[1] * 10 + s.b; }",
        "f()",
    ),
    ("int f(void) { int g[3] = { [1] = 7, 8 }; return g[0] * 100 + g[1] * 10 + g[2]; }", "f()"),
    (
        "int f(void) { union U { int i; char c[4]; }; union U u = { .c = { 1, 2 } }; return u.c[0] * 100 + u.c[1] * 10 + u.c[2]; }",
        "f()",
    ),
    ("int f(void) { char h[8] = \"abc\"; return h[0] + h[2] * 10 + h[3] * 100 + h[7]; }", "f()"),
    (
        "int f(void) { struct A { int a[2]; int b; }; struct A t = { .b = 5, .a = { 1 } }; return t.a[0] * 100 + t.a[1] * 10 + t.b; }",
        "f()",
    ),
    (
        "int f(void) { struct B { int x, y; }; struct { int a[2]; struct B b; } v = { 1, 2, { 3 } }; return v.a[1] * 100 + v.b.x * 10 + v.b.y; }",
        "f()",
    ),
    ("int f(void) { int x = {}; return x + 7; }", "f()"),
    ("int f(void) { char s[][3] = { \"ab\", \"cd\" }; return s[1][1] + s[0][2] * 10; }", "f()"),
    ("int f(void) { int x = (struct { int a; }){ 3 }.a; return x; }", "f()"),
    ("int f(void) { int x = ({ int t = 3; t * 2; }); return x; }", "f()"),
    ("int f(void) { typedef struct { int a, b; } S; S s = { 1, 2 }; S *p = &s; return p->b * 10 + p->a; }", "f()"),
    ("int f(int n) { int s = 0; for (int i = 0; i < n; i++) { int a[n]; a[0] = i; s += a[0]; } return s; }", "f(4)"),
    (
        "int f(int n) { int a[n]; for (int i = 0; i < n; i++) a[i] = i * i; int s = 0; for (int i = 0; i < n; i++) s += a[i]; return s; }",
        "f(5)",
    ),
    ("int f(void) { int x = 3; return ({ x; }) + ({ int y = x; y; }); }", "f()"),
    (
        "int f(int n) { int c = 0; for (int i = 0; i < n; i++) for (int j = i; j < n; j++) { if (j == 2) break; c++; } return c; }",
        "f(5)",
    ),
    ("int f(void) { int x = 5; if (x > 3) { if (x > 10) return 1; } else return 2; return 3; }", "f()"),
    ("int f(void) { int x = 0; while (x < 10) { x += 2; if (x == 6) continue; if (x == 8) break; } return x; }", "f()"),
    ("int f(int n) { int r = 1; for (int i = 1; i <= n; i++) r *= i; return r; }", "f(5)"),
    ("int f(void) { int x = -7; return x / 2 * 100 + x % 2 * 10 + (-x) / 2; }", "f()"),
    ("int f(void) { unsigned short a = 65535; short b = a; return b; }", "f()"),
    ("int f(void) { long x = 1L << 40; return (int)(x >> 32); }", "f()"),
    ("int f(void) { unsigned long x = 0; x -= 1; return (int)(x >> 60); }", "f()"),
    ("int f(void) { struct S { int a; }; struct S s = { 1 }; struct S t = (struct S){ 2 }; return s.a + t.a; }", "f()"),
    ("int f(void) { int *p = (int[]){ 3, 4, 5 }; return p[0] + p[2]; }", "f()"),
    (
        "int f(void) { struct S { unsigned a : 4; int b : 5; unsigned c : 23; }; struct S s = { 15, -16, 100 }; s.b += 1; return s.a + s.b + (int)s.c; }",
        "f()",
    ),
    ("int f(void) { char c = 127; c++; return c; }", "f()"),
    ("int f(void) { int x = 2147483647; x++; return x < 0; }", "f()"),
    (
        "int f(void) { int v[3][2] = { { 1, 2 }, { 3, 4 }, { 5, 6 } }; int (*row)[2] = v + 1; return (*row)[0] * 10 + row[1][1]; }",
        "f()",
    ),
    ("int f(void) { double a = 0.1; double b = 0.2; return a + b == 0.3; }", "f()"),
    ("int f(void) { int i = -5; unsigned u = i; return (int)(u % 3) + (i % 3) * 10; }", "f()"),
    ("int f(void) { char c = -1; return (int)(c < 0) * 10 + (int)((unsigned char)c < 0); }", "f()"),
    ("int f(void) { int x = 0; for (;;) { x++; if (x == 4) break; } return x; }", "f()"),
    ("int f(void) { const char *p = \"abc\"; return p[0] + p[2]; }", "f()"),
    ("int f(void) { struct S { char a; char b; }; struct S s = { 1, 2 }; return s.a * 10 + s.b; }", "f()"),
    ("int f(void) { struct S { int a[3]; char c; }; struct S s = { { 1, 2, 3 }, 'x' }; return s.a[1] + s.c; }", "f()"),
    (
        "int f(void) { int a[4] = { 1, 2, 3, 4 }; int *p = a + 1; int *q = &a[3]; return *p * 100 + *q * 10 + (int)(q - p); }",
        "f()",
    ),
    ("int f(void) { float f = 16777217.0f; return (int)f; }", "f()"),
    ("int f(void) { double d = -2.75; return (int)d * 10 + (int)(d < 0); }", "f()"),
    ("int f(void) { float x = 1.0f / 3.0f; double y = 1.0 / 3.0; return (x == y) * 10 + (x < y); }", "f()"),
    (
        "int f(void) { struct S { int a; int b; }; struct S s = { 1, 2 }; struct S t = { 3, 4 }; struct S u = s.a < t.a ? s : t; return u.a * 10 + u.b; }",
        "f()",
    ),
    ("int f(void) { int x = 3; int *p = &x; int **q = &p; **q = 8; return x + *p + **q; }", "f()"),
    ("int f(void) { _Bool b = 5; _Bool c = 0; return b * 100 + c * 10 + (int)!b; }", "f()"),
    ("int f(void) { int x = 1; int y = sizeof(x++); return x * 10 + y; }", "f()"),
    (
        "int f(void) { int a[3] = { 1, 2, 3 }; int *p = a; int s = 0; while (p < a + 3) s += *p++; return s * 10 + (int)(p - a); }",
        "f()",
    ),
    (
        "int f(void) { char s[] = \"hello\"; char *p = s; int n = 0; while (*p) { n++; p++; } return n * 10 + s[1]; }",
        "f()",
    ),
    ("int f(void) { struct S { int a; int b : 3; unsigned c : 5; }; struct S s = { 1, 2, 3 }; return s.b; }", "f()"),
    (
        "int f(void) { struct S { int a; int b : 3; unsigned c : 5; }; struct S s = { 1, 2, 3 }; s.b = -1; return s.b + 8; }",
        "f()",
    ),
    (
        "int f(void) { struct S { int a; int b : 3; unsigned c : 5; }; struct S s = { 1, 2, 3 }; s.c += 2; return s.c; }",
        "f()",
    ),
    (
        "int f(void) { struct S { int a; int b : 3; unsigned c : 5; }; struct S s = { 1, 2, 3 }; s.b = -1; s.c += 2; return s.b + 8; }",
        "f()",
    ),
    (
        "int f(void) { struct S { int a; int b : 3; unsigned c : 5; }; struct S s = { 1, 2, 3 }; s.b = -1; s.c += 2; return s.c; }",
        "f()",
    ),
    (
        "int f(void) { struct S { int a; int b : 3; unsigned c : 5; }; struct S s = { 1, 2, 3 }; s.b = -1; return s.a; }",
        "f()",
    ),
];

/// Programs with calls between their own functions: the first function is the one
/// `main` runs; the others are emitted too.
const CALLS: &[(&str, &str)] = &[
    ("int g(int a, int b) { return a * 10 + b; } int f(int a, int b) { return g(a, g(b, a)) + g(b, a); }", "f(3, 4)"),
    (
        "struct S { int a, b; }; struct S g(struct S s, int n) { s.a += n; return s; } int f(void) { struct S s = { 1, 2 }; s = g(s, 5); return s.a * 10 + s.b; }",
        "f()",
    ),
    (
        "struct Big { int a[5]; }; struct Big g(struct Big b) { b.a[2] = 9; return b; } int f(void) { struct Big b = { { 1, 2, 3, 4, 5 } }; b = g(b); return b.a[0] + b.a[2]; }",
        "f()",
    ),
    ("double g(double x, double y) { return x * y + 1.0; } int f(void) { return (int)(g(2.5, 4.0) * 10); }", "f()"),
    (
        "int f(int a, int b, int c, int d, int e, int g, int h, int i) { return a + b * 2 + c * 3 + d * 4 + e * 5 + g * 6 + h * 7 + i * 8; }",
        "f(1, 2, 3, 4, 5, 6, 7, 8)",
    ),
    (
        "int g(int a, int b, int c, int d, int e, int f, int g, int h) { return a - b + c - d + e - f + g - h; } int f(void) { return g(8, 7, 6, 5, 4, 3, 2, 1); }",
        "f()",
    ),
    (
        "struct P { double x; double y; }; struct P g(struct P p) { p.x = p.x * 2; return p; } int f(void) { struct P p = { 1.5, 2.5 }; p = g(p); return (int)(p.x * 10) + (int)p.y; }",
        "f()",
    ),
    (
        "struct M { int a; double b; }; struct M g(struct M m) { m.b += m.a; return m; } int f(void) { struct M m = { 3, 4.5 }; m = g(m); return (int)m.b * 10 + m.a; }",
        "f()",
    ),
    (
        "int sum(int n, ...) { __builtin_va_list ap; __builtin_va_start(ap, n); int s = 0; for (int i = 0; i < n; i++) s += __builtin_va_arg(ap, int); __builtin_va_end(ap); return s; } int f(void) { return sum(5, 1, 2, 3, 4, 5) * 10 + sum(2, 10, 20); }",
        "f()",
    ),
    (
        "int sum9(int n, ...) { __builtin_va_list ap; __builtin_va_start(ap, n); int s = 0; for (int i = 0; i < n; i++) s += __builtin_va_arg(ap, int); __builtin_va_end(ap); return s; } int f(void) { return sum9(9, 1, 2, 3, 4, 5, 6, 7, 8, 9); }",
        "f()",
    ),
    (
        "unsigned long product(int n, ...) { __builtin_va_list ap; __builtin_va_start(ap, n); unsigned long p = 1; for (int i = 0; i < n; i++) p *= __builtin_va_arg(ap, unsigned int); __builtin_va_end(ap); return p; } int f(void) { return (int)product(9, 3u, 5u, 7u, 11u, 13u, 17u, 19u, 23u, 29u); }",
        "f()",
    ),
    (
        "double mean(int n, ...) { __builtin_va_list ap; __builtin_va_start(ap, n); double s = 0; for (int i = 0; i < n; i++) s += __builtin_va_arg(ap, double); __builtin_va_end(ap); return s / n; } int f(void) { return (int)(mean(3, 1.5, 2.5, 3.0) * 10); }",
        "f()",
    ),
];

/// Programs with `asm` statements: their operands by their constraints, their clobbers,
/// and the labels an `asm goto` reaches.
const ASM: &[(&str, &str)] = &[
    ("int f(int x) { asm volatile (\"\" : \"+r\"(x) : :); return x; }", "f(9)"),
    ("int f(int x) { int y; asm (\"movl %1, %0\" : \"=r\"(y) : \"r\"(x)); return y; }", "f(42)"),
    ("int f(int a, int b) { int d; asm (\"addl %2, %0\" : \"=r\"(d) : \"0\"(a), \"r\"(b)); return d; }", "f(30, 12)"),
    ("int f(int x) { asm (\"addl $1, %0\" : \"+r\"(x)); return x; }", "f(4)"),
    ("int f(int x) { int y; asm (\"leal 1(%1), %0\" : \"=&r\"(y) : \"r\"(x)); return y; }", "f(6)"),
    ("int f(int x) { int y = x; asm (\"movl $7, %0\" : \"=m\"(y)); return y; }", "f(1)"),
    ("int f(int x) { int y; asm (\"movl %1, %0\" : \"=r\"(y) : \"m\"(x)); return y; }", "f(8)"),
    (
        "int f(int x) { int y = x * 2; asm volatile (\"\" : : \"r\"(x) : \"rbx\", \"r12\", \"cc\"); return y + x; }",
        "f(5)",
    ),
    ("int f(int x) { int y; asm (\"movl %%eax, %0\" : \"=r\"(y) : \"a\"(x)); return y; }", "f(11)"),
    ("int f(int x) { asm goto (\"jmp %l0\" : : : : skip); return 1; skip: return 2; }", "f(1)"),
    ("int f(int x) { asm goto (\"jmp %l[skip]\" : : : : skip); return 1; skip: return 2; }", "f(1)"),
    ("int f(void) { int y; asm (\"movl %1, %0\" : \"=r\"(y) : \"i\"(42)); return y; }", "f()"),
    ("int f(int x) { int y; asm (\"movl %[in], %[out]\" : [out]\"=r\"(y) : [in]\"r\"(x)); return y; }", "f(13)"),
    ("int f(void) { int y; asm (\"movl $42, %0 # 100%%\" : \"=r\"(y)); return y; }", "f()"),
    ("long f(void) { long y; asm (\"movq $5, %q0\" : \"=r\"(y)); return y; }", "f()"),
    ("int f(int x) { int y; asm (\"movl %k1, %k0\" : \"=r\"(y) : \"r\"(x)); return y; }", "f(17)"),
    ("int f(int x) { int y; asm (\"movl %1, %0\" : \"=r,m\"(y) : \"r,i\"(x)); return y; }", "f(19)"),
    (
        "int f(int a, int b, int c, int d) { int y; asm (\"movl %1, %0; addl %2, %0; addl %3, %0\" : \"=&r\"(y) : \"r\"(a), \"r\"(b), \"r\"(c), \"r\"(d) : \"cc\"); return y + d; }",
        "f(1, 2, 3, 4)",
    ),
    (
        "int f(double x) { double y; asm (\"addsd %2, %0\" : \"=x\"(y) : \"x\"(x), \"x\"(1.5)); return (int)y; }",
        "f(2.25)",
    ),
    (
        "int f(void) { int x = 1, y = 2, z = 3, w = 4; asm volatile (\"\" : \"+r\"(x), \"+r\"(y), \"+r\"(z), \"+r\"(w) : : \"rcx\", \"rdx\"); return x * 1000 + y * 100 + z * 10 + w; }",
        "f()",
    ),
];

/// A unit read, bound, typed and lowered: the unit, and each body's records, call
/// arguments, `asm` entries and the declarator of its function.
type Lowered = (
    Unit<'static>,
    Vec<Vec<Ir>>,
    Vec<Vec<IrArg>>,
    Vec<Vec<IrAsm>>,
    Vec<u32>,
    hearth_frontend::init::Initializers,
    Vec<hearth_frontend::init::Object>,
);

fn lowered(source: &'static str) -> Lowered {
    let mut files = HashMap::new();
    files.insert("unit.c".to_string(), source.as_bytes().to_vec());
    let (expansion, walk) = pp::preprocess(Box::new(MemoryHeaders { files, directories: Vec::new() }), "unit.c")
        .expect("the unit preprocesses");
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let sources: &'static [&'static [u8]] = Box::leak(sources.into_boxed_slice());
    let tokens: &'static [PpToken] = Box::leak(expansion.output.into_boxed_slice());
    let arena: &'static [u8] = Box::leak(walk.arena().to_vec().into_boxed_slice());
    let index = hearth_frontend::index::model(tokens);
    let mut unit = read(tokens, &index, sources, arena);
    let bound = bind(&mut unit);
    assert!(bound.errors.is_empty(), "{source}: {:?}", bound.errors);
    // The unit's initialized objects are written before the bodies are typed: the
    // bodies append the strings of their own static objects to the same data.
    let initializers = hearth_frontend::init::initialize(&mut unit, &bound);
    assert!(initializers.errors.is_empty(), "{source}: {:?}", initializers.errors);
    let mut bodies = Vec::new();
    for which in 0..index.declarations.len() {
        let open = index.declarations[which].body;
        if open == hearth_abi::index::NO_TOKEN {
            continue;
        }
        let close = index.partner[open as usize];
        let record = unit.records.declarations[which];
        let init = unit.records.init_declarators[record.declarators.start as usize];
        let name = unit.records.declarators[init.declarator as usize].name;
        let function = unit.symbol(name).map(|symbol| symbol.ty).unwrap_or(NO_TYPE);
        let body = unit.read_body(open, close).expect("the body reads");
        unit.typing = which as u32;
        unit.type_body(function, body).unwrap_or_else(|error| panic!("{source}: {error:?}"));
        unit.ir.clear();
        unit.ir_args.clear();
        unit.asm.clear();
        hearth_abi::lower::lower(&mut unit, body).unwrap_or_else(|error| panic!("{source}: {error:?}"));
        bodies.push((unit.ir.clone(), unit.ir_args.clone(), unit.asm.clone(), init.declarator as u32));
    }
    let mut ir = Vec::new();
    let mut args = Vec::new();
    let mut asm = Vec::new();
    let mut declarators = Vec::new();
    for (a, b, c, d) in bodies {
        ir.push(a);
        args.push(b);
        asm.push(c);
        declarators.push(d);
    }
    // The bodies' static objects, named as GCC names them once every body is typed.
    let block = hearth_frontend::init::block_objects(&mut unit);
    (unit, ir, args, asm, declarators, initializers, block)
}

/// The unit's objects of static storage duration as the data writer takes them.
fn objects(
    unit: &Unit<'_>,
    initializers: &hearth_frontend::init::Initializers,
    block: &[hearth_frontend::init::Object],
) -> Vec<hearth_emit::data::Object> {
    hearth_frontend::codegen::statics(unit, initializers, block)
}

/// The unit's data as assembly.
fn data(
    unit: &Unit<'_>,
    initializers: &hearth_frontend::init::Initializers,
    block: &[hearth_frontend::init::Object],
    type_of: &dyn Fn(hearth_abi::types::TypeId) -> hearth_abi::types::Type,
) -> String {
    let mut data = hearth_emit::data::Data::new();
    for object in objects(unit, initializers, block) {
        data.place(&object, type_of).expect("the object is placed");
    }
    data.finish()
}

/// The assembly of the unit's functions.
fn assembly(source: &'static str) -> String {
    emitted(source).text
}

/// A function of the unit as the emitter made it: its text, and the records and the
/// symbols the text renders.
struct Emitted {
    name: &'static str,
    text: String,
    pieces: Vec<hearth_emit::inst::Piece>,
    symbols: Vec<String>,
    /// The function's bytes, when it has no `asm` statement.
    code: Option<hearth_emit::bytes::Code>,
    /// Its string constants by number, each with its zero.
    strings: Vec<Vec<u8>>,
}

/// A unit as the emitter made it: its assembly, its functions, and what the unit is.
struct Compiled {
    text: String,
    functions: Vec<Emitted>,
    unit: Unit<'static>,
    initializers: hearth_frontend::init::Initializers,
    block: Vec<hearth_frontend::init::Object>,
}

/// The unit's assembly, its functions and the unit.
fn emitted(source: &'static str) -> Compiled {
    let (unit, bodies, args, asm, declarators, initializers, block) = lowered(source);
    let types = unit.types.clone();
    let type_of = move |ty| types[ty as usize];
    let members = unit.members.clone();
    let params = unit.params.clone();
    let mut text = String::new();
    let mut functions = Vec::new();
    let strings = unit.strings.clone();
    for (which, ir) in bodies.iter().enumerate() {
        let allocation = hearth_emit::regalloc::allocate(ir, &args[which], &asm[which], &type_of)
            .unwrap_or_else(|error| panic!("{source}: {error:?}"));
        let function_type = unit.records.declarators[declarators[which] as usize].name;
        let ty = unit.symbol(function_type).map(|s| s.ty).unwrap_or(NO_TYPE);
        let frame = hearth_emit::frame::layout(ir, ty, &allocation, &type_of, &args[which]);
        if std::env::var_os("DUMP").is_some() {
            for (at, record) in ir.iter().enumerate() {
                let ty = if record.ty == NO_TYPE { None } else { Some(type_of(record.ty)) };
                eprintln!(
                    "  {at:3} {:?} ty={ty:?} a={} b={} c={} bits={:#x} place={:?}",
                    record.op,
                    record.a,
                    record.b,
                    record.c,
                    record.bits,
                    allocation.places.get(record.a as usize)
                );
            }
        }
        let name: &'static str = String::from_utf8_lossy(unit.text(function_type)).into_owned().leak();
        // A body's static object is not a symbol of the unit's scope: it is named by
        // the private label the unit gives it.
        let symbol = |hash: u64, declarator: u32| {
            if declarator != hearth_abi::ir::NO_REG {
                return block.iter().find(|object| object.declarator == declarator).map(|object| Symbol {
                    name: object.label.as_deref().unwrap_or("").to_string().leak(),
                    function: false,
                    defined: true,
                });
            }
            unit.symbol(hash).map(|found| Symbol {
                name: std::str::from_utf8(unit.text(hash)).unwrap_or("").to_string().leak(),
                function: found.kind == SymbolKind::Function,
                defined: found.definition,
            })
        };
        if std::env::var_os("DUMP").is_some() {
            eprintln!("{name}: frame size {} slots {:?} asm {:?}", frame.size, frame.slots, asm[which]);
        }
        let function = Function {
            name,
            global: true,
            ty,
            ir,
            args: &args[which],
            asm: &asm[which],
            strings: &unit.strings,
            members: &members,
            params: &params,
            symbol: &symbol,
        };
        let (pieces, symbols) = text::pieces(&function, &type_of, &allocation, &frame)
            .unwrap_or_else(|error| panic!("{source}: {error:?}"));
        let spell = |at: u32| symbols[at as usize].as_str();
        let rendered = hearth_emit::inst::text(&pieces, name, true, &spell, &unit.strings);
        text.push_str(&rendered);
        let code = hearth_emit::bytes::encode(&pieces).ok();
        functions.push(Emitted { name, text: rendered, pieces, symbols, code, strings: strings.clone() });
    }
    text.push_str(&data(&unit, &initializers, &block, &type_of));
    Compiled { text, functions, unit, initializers, block }
}

/// The symbols a function's records name, as the unit's table knows them.
fn function_symbols<'a>(unit: &Unit<'_>, names: &'a [String]) -> Vec<Symbol<'a>> {
    names
        .iter()
        .map(|name| {
            let found = unit.symbol(hearth_abi::pp::expand::name_hash(name.as_bytes()));
            Symbol {
                name: name.as_str(),
                function: found.is_some_and(|found| found.kind == SymbolKind::Function),
                defined: found.is_some_and(|found| found.definition),
            }
        })
        .collect()
}

/// With `TEXT=<directory>`, the assembly of each program is written there under the
/// hash of its text, beside the program, so that two versions of the emitter are
/// compared instruction by instruction.
fn keep(program: &str, text: &str) {
    let Some(dir) = std::env::var_os("TEXT") else { return };
    let base =
        std::path::Path::new(&dir).join(format!("{:016x}", hearth_abi::pp::expand::name_hash(program.as_bytes())));
    std::fs::write(base.with_extension("c"), program).expect("the program is written");
    std::fs::write(base.with_extension("s"), text).expect("the assembly is written");
}

/// The number of the next directory of a compiled program, so that the tests' programs
/// do not write over one another's.
static DIRECTORIES: AtomicU32 = AtomicU32::new(0);

fn directory(kind: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "hearth-emit-{kind}-{}-{}",
        std::process::id(),
        DIRECTORIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ))
}

/// The program of the function `source` with a `main` that prints the value of `call`.
fn program(source: &str, call: &str) -> String {
    format!(
        "int printf(const char *, ...);\n{source}\nint main(void) {{ printf(\"%lld\\n\", (long long)({call})); return 0; }}\n"
    )
}

/// Runs the program `binary`, ending it when it has not returned in ten seconds:
/// a program the compiler got wrong may loop, and the suite must go on.
fn run(binary: &std::path::Path) -> std::process::Output {
    let mut child = Command::new(binary).spawn().unwrap();
    let started = std::time::Instant::now();
    loop {
        if child.try_wait().unwrap().is_some() {
            return child.wait_with_output().unwrap();
        }
        if started.elapsed() > std::time::Duration::from_secs(10) {
            let _ = child.kill();
            let mut output = child.wait_with_output().unwrap();
            output.stderr = format!("{}: the program did not end in ten seconds", binary.display()).into_bytes();
            output.status = Command::new("false").output().unwrap().status;
            return output;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// Compiles the program `source` with GCC, runs it.
fn gcc_output(program: &str) -> String {
    let dir = directory("gcc");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("unit.c"), program).unwrap();
    let binary = dir.join("unit");
    let compiled = Command::new("gcc")
        .args(["-std=gnu99", "-O0", "-w", "-o"])
        .arg(&binary)
        .arg(dir.join("unit.c"))
        .output()
        .unwrap();
    assert!(compiled.status.success(), "{}", String::from_utf8_lossy(&compiled.stderr));
    let run = run(&binary);
    let output = String::from_utf8_lossy(&run.stdout).into_owned();
    std::fs::remove_dir_all(&dir).unwrap();
    output
}

/// Assembles the assembly `text` and links it with the library, runs the program.
fn hearth_output(text: &str, program: &str) -> String {
    let dir = directory("hearth");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("unit.s"), text).unwrap();
    let binary = dir.join("unit");
    let compiled = Command::new("gcc").args(["-o"]).arg(&binary).arg(dir.join("unit.s")).output().unwrap();
    assert!(compiled.status.success(), "{program}\n{}", String::from_utf8_lossy(&compiled.stderr));
    let run = run(&binary);
    assert!(run.status.success(), "{program}\n{}", String::from_utf8_lossy(&run.stderr));
    let output = String::from_utf8_lossy(&run.stdout).into_owned();
    std::fs::remove_dir_all(&dir).unwrap();
    output
}

/// A relocation as `readelf` shows it: the offset, the kind, the symbol and the addend.
type Relocation = (usize, String, String, i64);

/// GNU `as`'s bytes of a function's text in `.text`, and the relocations it leaves.
fn assembled(text: &str) -> (Vec<u8>, Vec<Relocation>) {
    let dir = directory("oracle");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("f.s"), text).unwrap();
    let object = dir.join("f.o");
    let status = Command::new("as").arg("--64").arg("-o").arg(&object).arg(dir.join("f.s")).output().unwrap();
    assert!(status.status.success(), "{text}\n{}", String::from_utf8_lossy(&status.stderr));
    let binary = dir.join("f.bin");
    let status =
        Command::new("objcopy").args(["-O", "binary", "-j", ".text"]).arg(&object).arg(&binary).output().unwrap();
    assert!(status.status.success(), "objcopy: {}", String::from_utf8_lossy(&status.stderr));
    let bytes = std::fs::read(&binary).unwrap();
    let readelf = Command::new("readelf").args(["-rW"]).arg(&object).output().unwrap();
    assert!(readelf.status.success(), "readelf: {}", String::from_utf8_lossy(&readelf.stderr));
    let mut relocations = Vec::new();
    for line in String::from_utf8_lossy(&readelf.stdout).lines().skip(2) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        // A row starts with its offset in hexadecimal; the title and the columns' names do not.
        if fields.len() < 6 || !fields[0].chars().all(|found| found.is_ascii_hexdigit()) {
            continue;
        }
        // `Offset Info Type Value Symbol's Name + Addend`; the addend is hexadecimal.
        let offset = usize::from_str_radix(fields[0], 16).unwrap();
        let addend = i64::from_str_radix(fields[fields.len() - 1], 16).unwrap();
        let negative = fields[fields.len() - 2] == "-";
        let symbol = fields[4..fields.len() - 2].join(" ");
        relocations.push((offset, fields[2].to_string(), symbol, if negative { -addend } else { addend }));
    }
    std::fs::remove_dir_all(&dir).unwrap();
    (bytes, relocations)
}

/// The bytes of a string as the text writer spells it in a `.string` directive, the
/// escapes read.
fn unescaped(literal: &str) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut found = literal.bytes();
    while let Some(byte) = found.next() {
        if byte != b'\\' {
            bytes.push(byte);
            continue;
        }
        match found.next() {
            Some(b'n') => bytes.push(b'\n'),
            Some(b't') => bytes.push(b'\t'),
            Some(b'"') => bytes.push(b'"'),
            Some(b'\\') => bytes.push(b'\\'),
            Some(digit @ b'0'..=b'7') => {
                let mut value = u16::from(digit - b'0');
                for _ in 0..2 {
                    match found.next() {
                        Some(digit @ b'0'..=b'7') => value = value * 8 + u16::from(digit - b'0'),
                        Some(other) => {
                            bytes.push(value as u8);
                            value = 0;
                            if other != b'\\' {
                                bytes.push(other);
                                break;
                            }
                        }
                        None => break,
                    }
                }
                bytes.push(value as u8);
            }
            Some(other) => bytes.push(other),
            None => {}
        }
    }
    bytes
}

/// The offset of the string constant `at` of the function in `.rodata`: the text
/// writer places the strings in the order of their numbers, each with its zero.
fn string_offset(function: &Emitted, at: u32) -> i64 {
    let prefix = format!(".LC{}_", function.name);
    let mut offset = 0i64;
    for line in function.text.lines() {
        if let Some(rest) = line.strip_prefix(&prefix)
            && let Some(number) = rest.strip_suffix(':')
            && number.parse::<u32>() == Ok(at)
        {
            return offset;
        }
        if let Some(literal) = line.trim().strip_prefix(".string \"") {
            offset += unescaped(literal.trim_end_matches('"')).len() as i64 + 1;
        }
    }
    panic!("no string constant {at} in {}", function.name);
}

/// What a relocation of the records comes to as `readelf` spells it. The assembler
/// names a string constant by its section and its offset there, as it names every
/// label of its own.
fn spelled(fixup: &hearth_emit::bytes::Fixup, function: &Emitted) -> Relocation {
    use hearth_emit::bytes::{Relocation, Target};
    let kind = match fixup.relocation {
        Relocation::Plt32 => "R_X86_64_PLT32",
        Relocation::GotPcRelX => "R_X86_64_REX_GOTPCRELX",
        Relocation::Pc32 => "R_X86_64_PC32",
    };
    let (symbol, addend) = match fixup.target {
        Target::Symbol(at) => (function.symbols[at as usize].clone(), fixup.addend),
        Target::String(at) => (".rodata".to_string(), string_offset(function, at) + fixup.addend),
    };
    (fixup.at, kind.to_string(), symbol, addend)
}

/// Links the object `bytes` with the library and runs it.
fn object_output(bytes: &[u8], program: &str) -> String {
    let dir = directory("object");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("unit.o"), bytes).unwrap();
    // With `OBJECT=<file>`, the object is kept there, to be read by `readelf`.
    if let Some(path) = std::env::var_os("OBJECT") {
        std::fs::write(path, bytes).unwrap();
    }
    let binary = dir.join("unit");
    let linked = Command::new("gcc").arg("-o").arg(&binary).arg(dir.join("unit.o")).output().unwrap();
    assert!(
        linked.status.success(),
        "{program}\n{:?}\n{}\n{}",
        linked.status,
        String::from_utf8_lossy(&linked.stdout),
        String::from_utf8_lossy(&linked.stderr)
    );
    let run = run(&binary);
    assert!(run.status.success(), "{program}\n{}", String::from_utf8_lossy(&run.stderr));
    let output = String::from_utf8_lossy(&run.stdout).into_owned();
    std::fs::remove_dir_all(&dir).unwrap();
    output
}

#[test]
fn the_object_of_the_bytes_runs_as_gcc_compiles_the_program() {
    let mut programs: Vec<(&str, String)> =
        PROGRAMS.iter().chain(CALLS).chain(ASM).map(|(source, call)| (*source, call.to_string())).collect();
    programs.extend(corpus::PROGRAMS.iter().map(|(source, args)| {
        let arguments = args.iter().map(|argument| argument.to_string()).collect::<Vec<_>>().join(", ");
        (*source, format!("f({arguments})"))
    }));
    let only = std::env::var("RUN").ok();
    let mut disagreements = Vec::new();
    let (mut linked, mut refused) = (0, 0);
    for (source, call) in programs {
        let program: &'static str = Box::leak(program(source, &call).into_boxed_str());
        if only.as_deref().is_some_and(|only| !program.contains(only)) {
            continue;
        }
        let compiled = std::panic::catch_unwind(|| emitted(program));
        let compiled = match compiled {
            Ok(compiled) => compiled,
            Err(panic) => {
                let reason = panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|found| found.to_string()))
                    .unwrap_or_default();
                disagreements.push(format!("{source}\n  hearth: the emission failed: {reason}"));
                continue;
            }
        };
        // The only function without bytes is one with an `asm` statement.
        if let Some(function) = compiled.functions.iter().find(|function| function.code.is_none()) {
            if source.contains("asm") {
                refused += 1;
                continue;
            }
            disagreements.push(format!("{source}\n  {}: the function has no bytes", function.name));
            continue;
        }
        let symbols: Vec<Vec<Symbol>> =
            compiled.functions.iter().map(|function| function_symbols(&compiled.unit, &function.symbols)).collect();
        let functions: Vec<hearth_emit::object::Function<'_>> = compiled
            .functions
            .iter()
            .zip(&symbols)
            .map(|(function, symbols)| hearth_emit::object::Function {
                name: function.name,
                global: true,
                code: function.code.as_ref().unwrap(),
                strings: &function.strings,
                symbols,
            })
            .collect();
        let objects = objects(&compiled.unit, &compiled.initializers, &compiled.block);
        let types = compiled.unit.types.clone();
        let type_of = move |ty| types[ty as usize];
        let bytes = match hearth_emit::object::object(&functions, &objects, &type_of) {
            Ok(bytes) => bytes,
            Err(error) => {
                disagreements.push(format!("{source}\n  hearth: the object was not written: {error}"));
                continue;
            }
        };
        linked += 1;
        let hearth = std::panic::catch_unwind(|| object_output(&bytes, program));
        let gcc = gcc_output(program);
        let hearth = match hearth {
            Ok(hearth) => hearth,
            Err(_) => {
                disagreements.push(format!("{source}\n  gcc: {}\n  hearth: the object did not run", gcc.trim()));
                continue;
            }
        };
        if hearth != gcc {
            disagreements.push(format!("{source}\n  gcc: {}\n  hearth: {}", gcc.trim(), hearth.trim()));
        }
    }
    eprintln!("the object linked and ran for {linked} programs; {refused} hold an asm statement");
    assert!(disagreements.is_empty(), "{}", disagreements.join("\n"));
}

#[test]
fn an_object_outside_the_unit_is_read_by_the_relaxed_relocation() {
    // The assembler writes `R_X86_64_REX_GOTPCRELX` for a `mov` of a GOT entry, which
    // lets the linker relax the load into the symbol's own address; the object of the
    // bytes carries the same type, read from the file as `readelf` reads it.
    let program: &'static str =
        Box::leak(program("extern int external; int f(int x) { return external + x; }", "f(1)").into_boxed_str());
    let compiled = emitted(program);
    let symbols: Vec<Vec<Symbol>> =
        compiled.functions.iter().map(|function| function_symbols(&compiled.unit, &function.symbols)).collect();
    let functions: Vec<hearth_emit::object::Function<'_>> = compiled
        .functions
        .iter()
        .zip(&symbols)
        .map(|(function, symbols)| hearth_emit::object::Function {
            name: function.name,
            global: true,
            code: function.code.as_ref().unwrap(),
            strings: &function.strings,
            symbols,
        })
        .collect();
    let objects = objects(&compiled.unit, &compiled.initializers, &compiled.block);
    let types = compiled.unit.types.clone();
    let type_of = move |ty| types[ty as usize];
    let bytes = hearth_emit::object::object(&functions, &objects, &type_of).unwrap();
    let dir = directory("relocations");
    std::fs::create_dir_all(&dir).unwrap();
    let object = dir.join("unit.o");
    std::fs::write(&object, &bytes).unwrap();
    let readelf = Command::new("readelf").args(["-rW"]).arg(&object).output().unwrap();
    let shown = String::from_utf8_lossy(&readelf.stdout);
    let kinds: Vec<&str> = shown
        .lines()
        .filter(|line| line.contains("external"))
        .map(|line| line.split_whitespace().nth(2).unwrap())
        .collect();
    assert_eq!(kinds, ["R_X86_64_REX_GOTPCRELX"], "{shown}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_bytes_of_the_records_are_the_bytes_of_the_assembler() {
    let mut programs: Vec<(&str, String)> =
        PROGRAMS.iter().chain(CALLS).chain(ASM).map(|(source, call)| (*source, call.to_string())).collect();
    programs.extend(corpus::PROGRAMS.iter().map(|(source, args)| {
        let arguments = args.iter().map(|argument| argument.to_string()).collect::<Vec<_>>().join(", ");
        (*source, format!("f({arguments})"))
    }));
    let only = std::env::var("RUN").ok();
    let mut disagreements = Vec::new();
    for (source, call) in programs {
        let program: &'static str = Box::leak(program(source, &call).into_boxed_str());
        if only.as_deref().is_some_and(|only| !program.contains(only)) {
            continue;
        }
        let functions = match std::panic::catch_unwind(|| emitted(program).functions) {
            Ok(found) => found,
            Err(panic) => {
                let reason = panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|found| found.to_string()))
                    .unwrap_or_default();
                disagreements.push(format!("{source}\n  hearth: the emission failed: {reason}"));
                continue;
            }
        };
        for function in functions {
            let name = function.name;
            // An `asm` statement is the assembler's to read: the encoder refuses it.
            if function.pieces.iter().any(|piece| matches!(piece, hearth_emit::inst::Piece::Asm(_))) {
                if function.code.is_some() {
                    disagreements.push(format!("{source}\n  {name}: an asm statement was not refused"));
                }
                continue;
            }
            let ours = match &function.code {
                Some(ours) => ours,
                None => {
                    disagreements.push(format!("{source}\n  {name}: the encoding failed"));
                    continue;
                }
            };
            let (bytes, relocations) = assembled(&function.text);
            if bytes != ours.bytes {
                let at = bytes
                    .iter()
                    .zip(&ours.bytes)
                    .position(|(found, mine)| found != mine)
                    .unwrap_or(bytes.len().min(ours.bytes.len()));
                disagreements.push(format!(
                    "{source}\n  {name}: the bytes differ from the assembler's at {at}: ours {:02x?}, as {:02x?}",
                    &ours.bytes[at..(at + 8).min(ours.bytes.len())],
                    &bytes[at..(at + 8).min(bytes.len())]
                ));
            }
            let spelled: Vec<_> = ours.fixups.iter().map(|fixup| spelled(fixup, &function)).collect();
            if spelled != relocations {
                disagreements.push(format!("{source}\n  {name}: the relocations differ from the assembler's:\n    ours {spelled:?}\n    as   {relocations:?}"));
            }
        }
    }
    assert!(disagreements.is_empty(), "{}", disagreements.join("\n"));
}

#[test]
fn the_lowering_s_programs_run_as_gcc_compiles_them() {
    let mut disagreements = Vec::new();
    for (source, args) in corpus::PROGRAMS {
        let arguments = args.iter().map(|argument| argument.to_string()).collect::<Vec<_>>().join(", ");
        let call = format!("f({arguments})");
        let program: &'static str = Box::leak(program(source, &call).into_boxed_str());
        let text = match std::panic::catch_unwind(|| assembly(program)) {
            Ok(text) => text,
            Err(panic) => {
                let reason = panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|found| found.to_string()))
                    .unwrap_or_default();
                disagreements.push(format!("{source}\n  hearth: the emission failed: {reason}"));
                continue;
            }
        };
        keep(program, &text);
        let hearth = std::panic::catch_unwind(|| hearth_output(&text, program));
        let gcc = gcc_output(program);
        let hearth = match hearth {
            Ok(hearth) => hearth,
            Err(_) => {
                disagreements.push(format!("{source}\n  gcc: {}\n  hearth: the program did not run", gcc.trim()));
                continue;
            }
        };
        if hearth != gcc {
            disagreements.push(format!("{source}\n  gcc: {}\n  hearth: {}", gcc.trim(), hearth.trim()));
        }
    }
    assert!(disagreements.is_empty(), "{}", disagreements.join("\n"));
}

#[test]
fn the_emitted_assembly_runs_as_gcc_compiles_the_program() {
    let only = std::env::var("RUN").ok();
    let mut disagreements = Vec::new();
    for (source, call) in PROGRAMS.iter().chain(CALLS).chain(ASM) {
        let program: &'static str = Box::leak(program(source, call).into_boxed_str());
        if only.as_deref().is_some_and(|only| !program.contains(only)) {
            continue;
        }
        let text = match std::panic::catch_unwind(|| assembly(program)) {
            Ok(text) => text,
            Err(panic) => {
                let reason = panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|found| found.to_string()))
                    .unwrap_or_default();
                disagreements.push(format!("{source}\n  hearth: the emission failed: {reason}"));
                continue;
            }
        };
        if std::env::var_os("SHOW").is_some() {
            eprintln!("{text}");
        }
        keep(program, &text);
        let hearth = std::panic::catch_unwind(|| hearth_output(&text, program));
        let gcc = gcc_output(program);
        let hearth = match hearth {
            Ok(hearth) => hearth,
            Err(_) => {
                disagreements.push(format!("{source}\n  gcc: {}\n  hearth: the program did not run", gcc.trim()));
                continue;
            }
        };
        if hearth != gcc {
            disagreements.push(format!("{source}\n  gcc: {}\n  hearth: {}", gcc.trim(), hearth.trim()));
        }
    }
    assert!(disagreements.is_empty(), "{}", disagreements.join("\n"));
}
