/// The programs: a function and the arguments it is run with, and its result as GCC
/// runs it at `-O0`.
pub const PROGRAMS: &[(&str, &[i64])] = &[
    ("int f(int a, int b) { int c = a + b * 2; return c - a; }", &[7, 3]),
    ("int f(int n) { int s = 0; for (int i = 0; i < n; i++) { if (i == 3) continue; s += i; } return s; }", &[8]),
    ("int f(int n) { int s = 0; while (s < n) { s += 3; if (s == 9) break; } return s; }", &[20]),
    ("int f(int n) { int s = 0; do { s++; } while (s < n); return s; }", &[5]),
    ("int f(int n) { switch (n) { case 1: return 10; case 2: case 3: return 20; default: break; } return 0; }", &[2]),
    ("int f(int n) { int x = 0; goto skip; x = 1; skip: return x + n; }", &[4]),
    ("int f(int a, int b) { return a < b ? a * 2 : b * 3; }", &[9, 4]),
    ("int f(int a, int b) { return (a && b) || !a; }", &[0, 5]),
    (
        "int f(void) { int x = 1; x += 2; x -= 1; x *= 3; x /= 2; x %= 2; x <<= 4; x >>= 1; x &= 12; x |= 8; x ^= 1; return x; }",
        &[],
    ),
    ("int f(void) { int x = 0; int y = x++; ++x; x--; int z = --x; return x * 100 + y * 10 + z; }", &[]),
    ("int f(int x) { return -x + +x + ~x; }", &[3]),
    ("int f(void) { int x = 7; return x / -2 + x % 3; }", &[]),
    ("int f(void) { unsigned x = 1u; return x - 2u > 0; }", &[]),
    ("int f(void) { char c = 'a'; short s = c * 3; long l = s * 1000; return (int)(l / 7) + (char)300; }", &[]),
    ("int f(void) { int x = 5; int *p = &x; *p = 6; p[0] += 2; return *p; }", &[]),
    ("int f(void) { int a[2] = { 1, 2 }; int *p = a; return *(p + 1) * 10 + p[0]; }", &[]),
    ("int f(void) { float x = 1.5; double y = x * 2.0; return (int)y * 100 + (int)(x * 4.0f); }", &[]),
    ("int f(void) { double d = 7.5; int i = (int)d; float g = (float)i / 2.0f; return i * 10 + (int)g; }", &[]),
    (
        "int f(void) { struct S { int a; int b : 3; unsigned c : 5; }; struct S s = { 1, 2, 3 }; s.b = -1; s.c += 2; return s.a * 100 + (s.b + 4) * 10 + (int)s.c; }",
        &[],
    ),
    ("int f(void) { int x = 0; { int x = 1; x += 2; } return x; }", &[]),
    ("int f(void) { int a[2] = { 0, 0 }; return sizeof a + sizeof(int[3]); }", &[]),
    ("int f(void) { int x = 1; return (int)(long)(void *)&x != 0; }", &[]),
    ("int f(int n) { enum E { A = 1, B } e = B; return e == A ? n : -n; }", &[5]),
    ("int f(void) { struct S { int a; } s = { 1 }, t = s; t.a += s.a; return t.a; }", &[]),
    ("int f(void) { int a[3] = { 7, 1 }; return a[0] * 100 + a[1] * 10 + a[2]; }", &[]),
    (
        "int f(void) { int a[2][2] = { 1, { 2, 3 } }; return a[0][0] * 1000 + a[0][1] * 100 + a[1][0] * 10 + a[1][1]; }",
        &[],
    ),
    ("int f(void) { int b[2][2] = { 0 }; return b[1][1]; }", &[]),
    (
        "int f(void) { struct A { int a[2]; int b; }; struct A s = { 1, 2, 3 }; return s.a[0] * 100 + s.a[1] * 10 + s.b; }",
        &[],
    ),
    (
        "int f(void) { struct B { int x, y; }; struct C { struct B p; int z; }; struct C c = { 1, 2, 3 }; return c.p.x * 100 + c.p.y * 10 + c.z; }",
        &[],
    ),
    ("int f(void) { int g[3] = { [1] = 7, 8 }; return g[0] * 100 + g[1] * 10 + g[2]; }", &[]),
    (
        "int f(void) { union U { int i; char c[4]; }; union U u = { .c = { 1, 2 } }; return u.c[0] * 100 + u.c[1] * 10 + u.c[2]; }",
        &[],
    ),
    ("int f(void) { char h[8] = \"abc\"; return h[0] + h[2] * 10 + h[3] * 100 + h[7]; }", &[]),
    (
        "int f(void) { struct A { int a[2]; int b; }; struct A t = { .b = 5, .a = { 1 } }; return t.a[0] * 100 + t.a[1] * 10 + t.b; }",
        &[],
    ),
    (
        "int f(void) { int k[2][2] = { { 1 }, { 2 } }; return k[0][0] + k[0][1] * 10 + k[1][0] * 100 + k[1][1] * 1000; }",
        &[],
    ),
    ("int f(void) { int m[2][2] = { { 1, 2 }, 3 }; return m[0][1] * 100 + m[1][0] * 10 + m[1][1]; }", &[]),
    ("int f(void) { int n[2][2] = { { { 1 } } }; return n[0][0] * 10 + n[1][1]; }", &[]),
    (
        "int f(void) { struct B { int x, y; }; struct B w[2] = { { 1 }, { 2, 3 } }; return w[0].x * 100 + w[0].y * 10 + w[1].y; }",
        &[],
    ),
    (
        "int f(void) { struct B { int x, y; }; struct { int a[2]; struct B b; } v = { 1, 2, { 3 } }; return v.a[1] * 100 + v.b.x * 10 + v.b.y; }",
        &[],
    ),
    ("int f(void) { struct S { char a; char b; }; struct S s = { 1, 2 }; return s.a * 10 + s.b; }", &[]),
    ("int f(void) { int x = {}; return x + 7; }", &[]),
    ("int f(void) { int x = { 5 }; return x; }", &[]),
    ("int f(void) { struct S { int a; }; struct S s = { { 5 } }; return s.a; }", &[]),
    (
        "int f(void) { struct S { int a[2]; int b; }; struct S s = { .a[1] = 1, .b = 3 }; return s.a[0] * 100 + s.a[1] * 10 + s.b; }",
        &[],
    ),
    ("int f(void) { char s[][3] = { \"ab\", \"cd\" }; return s[1][1] + s[0][2] * 10; }", &[]),
    ("int f(void) { struct { int a[2][2]; } s = { 1, 2, 3, 4 }; return s.a[1][0] * 10 + s.a[1][1]; }", &[]),
    ("int f(void) { struct S { int a, b, c; }; struct S s = { .b = 1 }; return s.a + s.b * 10 + s.c * 100; }", &[]),
    ("int f(void) { int x = (struct { int a; }){ 3 }.a; return x; }", &[]),
    ("int f(void) { int x = ({ int t = 3; t * 2; }); return x; }", &[]),
    ("int f(void) { typedef struct { int a, b; } S; S s = { 1, 2 }; S *p = &s; return p->b * 10 + p->a; }", &[]),
    ("int f(void) { int x = 1; int y = x++; int z = ++x; return x * 100 + y * 10 + z; }", &[]),
    ("int f(int n) { int s = 0; for (int i = 0; i < n; i++) { int a[n]; a[0] = i; s += a[0]; } return s; }", &[4]),
    (
        "int f(int n) { int a[n]; for (int i = 0; i < n; i++) a[i] = i * i; int s = 0; for (int i = 0; i < n; i++) s += a[i]; return s; }",
        &[5],
    ),
    ("int f(void) { const char *p = \"abc\"; return p[0] + p[2]; }", &[]),
    (
        "int f(void) { int a[4] = { 1, 2, 3, 4 }; int *p = a + 1; int *q = &a[3]; return *p * 100 + *q * 10 + (int)(q - p); }",
        &[],
    ),
    ("int f(void) { int a[3] = { 1, 2, 3 }; return *(a + 2) + *(2 + a) * 10 + *(a + 2 - 1) * 100; }", &[]),
    ("int f(void) { char c[3] = { 1, 2, 3 }; char *p = c + 1; return *p + (int)(p - c) * 10; }", &[]),
    ("int f(void) { struct S { int x, y; } s = { .y = 2, .x = 1 }; return s.x * 10 + s.y; }", &[]),
    ("int f(void) { int x = 1, y = x + 1, z = y * 2; return z; }", &[]),
    ("int f(void) { int x = 300; return (char)x; }", &[]),
    ("int f(void) { return 1, 2; }", &[]),
    ("int f(int a, int b) { return a < b ? a : b; }", &[3, 9]),
    ("int f(void) { struct S { int a[3]; char c; }; struct S s = { { 1, 2, 3 }, 'x' }; return s.a[1] + s.c; }", &[]),
    ("int f(void) { int a[2][3] = { { 1, 2, 3 }, { 4, 5, 6 } }; return a[1][2]; }", &[]),
    ("int f(void) { struct D { int a; int b : 3; }; struct D d = { 1, 2, 3 }; return d.a * 10 + d.b; }", &[]),
    ("int f(void) { int i = 0; while (i < 3) { i++; if (i == 2) continue; if (i == 3) break; } return i; }", &[]),
    ("int f(void) { int x[2][2] = { 0 }; return x[1][1] + x[0][0]; }", &[]),
    ("int f(void) { int q[2][2] = { 1, 2, 3, 4, 5 }; return q[1][1]; }", &[]),
    ("int f(int a, int b) { return a / b * 100 + a % b; }", &[-17, 5]),
    ("int f(int a, int b) { return a / b * 100 + a % b; }", &[17, -5]),
    ("int f(void) { unsigned a = 4000000000u; int b = -1; return a > b; }", &[]),
    ("int f(void) { unsigned char c = 200; return c + 100; }", &[]),
    ("int f(void) { signed char c = -1; return (unsigned char)c; }", &[]),
    ("int f(void) { long long a = 1234567890123LL; return (int)(a / 1000000LL); }", &[]),
    ("int f(void) { int a = -8; return (a >> 1) * 10 + (a << 28 != 0); }", &[]),
    ("int f(void) { unsigned a = 0x80000000u; return (a >> 31) + (a << 1 == 0); }", &[]),
    (
        "int f(int n) { int c = 0; for (int i = 0; i < n; i++) for (int j = i; j < n; j++) { if (j == 2) break; c++; } return c; }",
        &[5],
    ),
    ("int f(int n) { int c = 0; for (int i = 0; i < n; i++) { if (i & 1) continue; c += i; } return c; }", &[10]),
    ("int f(int n) { int c = 0; int i = 0; do { i++; if (i == 2) continue; c += i; } while (i < n); return c; }", &[5]),
    ("int f(void) { int i = 0; int c = 0; again: i++; if (i < 5) { c += i; goto again; } return c; }", &[]),
    (
        "int f(int n) { switch (n) { case 1: case 2: n += 10; case 3: n += 100; break; default: n = -1; } return n; }",
        &[1],
    ),
    (
        "int f(int n) { switch (n) { case 1: case 2: n += 10; case 3: n += 100; break; default: n = -1; } return n; }",
        &[3],
    ),
    ("int f(void) { int a = 1; int b = 0; a && (b = 5); int c = a || (b = 7); return a * 100 + b * 10 + c; }", &[]),
    ("int f(void) { int a = 0; int b = 0; a && (b = 5); int c = a || (b = 7); return a * 100 + b * 10 + c; }", &[]),
    ("int f(void) { int x = 0; int y = (x++, x + 3, x * 2); return y * 10 + x; }", &[]),
    (
        "int f(void) { int a[3] = { 1, 2, 3 }; int *p = a; int s = 0; while (p < a + 3) s += *p++; return s * 10 + (int)(p - a); }",
        &[],
    ),
    ("int f(void) { int a[4] = { 10, 20, 30, 40 }; int *p = a; p += 2; p[-1] += 5; return *p + a[1]; }", &[]),
    ("int f(void) { int x = 3; int *p = &x; *p *= 4; *p -= 2; return x; }", &[]),
    ("int f(void) { int x = 1; int y = sizeof(x++); return x * 10 + y; }", &[]),
    ("int f(void) { _Bool b = 5; _Bool c = 0; return b * 100 + c * 10 + (int)!b; }", &[]),
    ("int f(void) { int x = -5; unsigned u = x; return (int)(u == 4294967291u); }", &[]),
    ("int f(void) { float x = 1.0f / 3.0f; double y = 1.0 / 3.0; return (x == y) * 10 + (x < y); }", &[]),
    ("int f(void) { double d = -2.75; return (int)d * 10 + (int)(d < 0); }", &[]),
    ("int f(void) { int x = 7; double d = x; d = d / 2.0; return (int)(d * 10); }", &[]),
    ("int f(void) { float f = 3.5f; int i = (int)f; float g = f - i; return i * 10 + (int)(g * 2); }", &[]),
    (
        "int f(void) { struct S { int a; char b; }; struct S s = { 1, 2 }; struct S t = s; t.a = 5; return s.a * 100 + t.a * 10 + t.b; }",
        &[],
    ),
    (
        "int f(void) { struct S { int a[2]; }; struct S s = { { 1, 2 } }; struct S *p = &s; p->a[1] = 9; return s.a[0] * 10 + s.a[1]; }",
        &[],
    ),
    (
        "int f(void) { struct P { int x, y; }; struct P pts[3] = { { 1, 2 }, { 3, 4 } }; int s = 0; for (int i = 0; i < 3; i++) s += pts[i].x + pts[i].y; return s; }",
        &[],
    ),
    (
        "int f(void) { struct S { int a; int b; }; struct S s = { 1, 2 }; struct S t = { 3, 4 }; struct S u = s.a < t.a ? s : t; return u.a * 10 + u.b; }",
        &[],
    ),
    (
        "int f(void) { struct S { int a; int b; }; struct S s = { 1, 2 }; struct S t = { 3, 4 }; struct S u = s.a > t.a ? s : t; return u.a * 10 + u.b; }",
        &[],
    ),
    ("int f(void) { int x = 3; int *p = &x; int **q = &p; **q = 8; return x + *p + **q; }", &[]),
    ("int f(void) { int a[2][3] = { 0 }; a[1][2] = 7; int *p = &a[0][0]; return p[5]; }", &[]),
    ("int f(void) { int a[3]; a[0] = a[1] = a[2] = 4; return a[0] + a[1] + a[2]; }", &[]),
    ("int f(void) { int x, y, z; x = y = z = 2; return x * 100 + y * 10 + z; }", &[]),
    ("int f(void) { int x = 10; int y = x -= 4; return x * 10 + y; }", &[]),
    (
        "int f(int n) { int s = 0; for (int i = 0; i < 3; i++) { int a[n]; for (int j = 0; j < n; j++) a[j] = i + j; s += a[n - 1]; } return s; }",
        &[4],
    ),
    (
        "int f(int n) { int s = 0; { int a[n]; s += (int)sizeof(a); } { int a[n + 1]; s += (int)sizeof(a); } return s; }",
        &[3],
    ),
    ("int f(int n) { int a[n]; int (*p)[n] = &a; return (int)sizeof(*p) + (int)sizeof(p); }", &[6]),
    ("int f(void) { int x = ({ int s = 0; for (int i = 0; i < 4; i++) s += i; s; }); return x; }", &[]),
    ("int f(void) { int x = 2; int y = ({ int t = x * 3; t + 1; }); return y; }", &[]),
    (
        "int f(void) { int a[5] = { 9, 8, 7, 6, 5 }; int *p = a + 1; int *q = a + 4; return (int)(q - p) * 100 + *(q - 1) + *p; }",
        &[],
    ),
    (
        "int f(void) { char s[] = \"hello\"; char *p = s; int n = 0; while (*p) { n++; p++; } return n * 10 + s[1]; }",
        &[],
    ),
    ("int f(void) { const char *names[] = { \"ab\", \"cde\" }; return names[1][2] + names[0][1]; }", &[]),
    (
        "int f(void) { struct S { int a; int b[2]; char c; } s = { 1, { 2, 3 }, 4 }; s.b[1] += s.a; return s.a + s.b[0] + s.b[1] + s.c; }",
        &[],
    ),
    (
        "int f(void) { union U { int i; struct { char a, b, c, d; } bytes; }; union U u = { 0x01020304 }; return u.bytes.a + u.bytes.d * 10; }",
        &[],
    ),
    (
        "int f(void) { struct S { unsigned a : 4; int b : 5; unsigned c : 23; }; struct S s = { 15, -16, 100 }; s.b += 1; return s.a + s.b + (int)s.c; }",
        &[],
    ),
    ("int f(void) { struct S { int a : 1; int : 0; int b : 1; }; struct S s = { 1, 1 }; return s.a * 10 + s.b; }", &[]),
    ("int f(void) { int x = 5; if (x > 3) if (x > 10) return 1; else return 2; return 3; }", &[]),
    ("int f(void) { int x = 5; if (x > 3) { if (x > 10) return 1; } else return 2; return 3; }", &[]),
    ("int f(void) { int x = 0; while (x < 10) { x += 2; if (x == 6) continue; if (x == 8) break; } return x; }", &[]),
    ("int f(int n) { int r = 1; for (int i = 1; i <= n; i++) r *= i; return r; }", &[5]),
    (
        "int f(int n) { int a = 0, b = 1; for (int i = 0; i < n; i++) { int t = a + b; a = b; b = t; } return a; }",
        &[10],
    ),
    ("int f(void) { int x = -7; return x / 2 * 100 + x % 2 * 10 + (-x) / 2; }", &[]),
    ("int f(void) { int x = 300; int y = 200; return (char)(x + y) + (short)(x * y) % 1000; }", &[]),
    ("int f(void) { unsigned short a = 65535; short b = a; return b; }", &[]),
    ("int f(void) { int x = 1; return (int)(x - 2u > 0) * 10 + (x - 2 > 0); }", &[]),
    ("int f(void) { int x = 10; int y = 3; return x / -y * 10 + -x / y * 3 + x % -y; }", &[]),
    ("int f(void) { long x = 1L << 40; return (int)(x >> 32); }", &[]),
    ("int f(void) { unsigned long x = 0; x -= 1; return (int)(x >> 60); }", &[]),
    ("int f(void) { int a = 1, b = 2, c; c = a > b ? a : b > 0 ? b : 0; return c; }", &[]),
    ("int f(void) { struct S { int a; }; struct S s = { 1 }; struct S t = (struct S){ 2 }; return s.a + t.a; }", &[]),
    ("int f(void) { int *p = (int[]){ 3, 4, 5 }; return p[0] + p[2]; }", &[]),
    ("int f(void) { int x = 3; return ({ x; }) + ({ int y = x; y; }); }", &[]),
    ("int f(void) { int a[2] = { 1, 2 }; return a[*(int[]){ 1 }]; }", &[]),
    ("int f(void) { int x = 5; int y = 0; if (x) y = 1; else y = 2; return y; }", &[]),
    ("int f(void) { int x = 7; int y = x & 3 | x ^ 1; return y; }", &[]),
    ("int f(void) { int x = 7; return x & 3 == 3; }", &[]),
    ("int f(void) { int x = 1; return ~x + !x * 10 - -x; }", &[]),
    ("int f(void) { int a = 2, b = 3; return a * b << 1 | a + b & 1; }", &[]),
    ("int f(void) { char c = 127; c++; return c; }", &[]),
    ("int f(void) { unsigned char c = 255; c++; return c; }", &[]),
    ("int f(void) { int x = 2147483647; x++; return x < 0; }", &[]),
    ("int f(void) { int x = 1; int y = 2; int *p = &x; p = &y; *p = 9; return x * 10 + y; }", &[]),
    ("int f(void) { int x = 4; int y = (x > 2) ? x * 2 : x / 2; return y; }", &[]),
    ("int f(void) { int x = 1; int y = (x > 2) ? x * 2 : x / 2; return y; }", &[]),
    ("int f(void) { struct S { int v; } s = { 3 }; struct S *p = &s; p->v += 4; return p->v * s.v; }", &[]),
    (
        "int f(void) { int a[10]; for (int i = 0; i < 10; i++) a[i] = i * i; int s = 0; for (int i = 0; i < 10; i += 2) s += a[i]; return s; }",
        &[],
    ),
    (
        "int f(void) { int x = 0; for (int i = 0; i < 3; i++) { switch (i) { case 0: x += 1; break; case 1: x += 10; continue; default: x += 100; } x += 1000; } return x; }",
        &[],
    ),
    ("int f(void) { int x = 0; int i = 0; while (1) { if (++i == 3) break; x += i; } return x * 10 + i; }", &[]),
    ("int f(void) { int x = 0; for (;;) { x++; if (x == 4) break; } return x; }", &[]),
    ("int f(void) { enum Color { RED, GREEN = 5, BLUE }; enum Color c = BLUE; return c + GREEN; }", &[]),
    ("int f(void) { enum { A = -1, B = 1 } x = A; return (x < 0) * 10 + B; }", &[]),
    ("int f(void) { int a = 1; int b = 2; int c = a ? b : 0; int d = 0 ? a : b; return c * 10 + d; }", &[]),
    ("int f(void) { int x = 10; x = x + 1; x = x - 2; x = x * 3; x = x / 2; return x; }", &[]),
    (
        "int f(void) { struct S { int a; int b; }; struct S arr[2] = { { 1, 2 }, { 3, 4 } }; struct S *p = arr; p++; return p->a * 10 + arr[0].b; }",
        &[],
    ),
    ("int f(void) { int x = 1; int y = 2; int z = 3; int *p = &x; p = &z; *p = x + y; return x + y + z; }", &[]),
    (
        "int f(void) { int v[3][2] = { { 1, 2 }, { 3, 4 }, { 5, 6 } }; int (*row)[2] = v + 1; return (*row)[0] * 10 + row[1][1]; }",
        &[],
    ),
    ("int f(void) { int a = 1; a <<= 3; a >>= 1; a &= 6; a |= 8; a ^= 3; return a; }", &[]),
    ("int f(void) { int x = 100; int *p = &x; *p += 1; *p -= 50; return x; }", &[]),
    (
        "int f(void) { int arr[3] = { 0, 0, 0 }; arr[0]++; ++arr[1]; arr[2] += 1; return arr[0] * 100 + arr[1] * 10 + arr[2]; }",
        &[],
    ),
    ("int f(void) { int x = 6; int y = x % 4; int z = x / 4; return y * 10 + z; }", &[]),
    ("int f(void) { double d = 1e10; float f = d; return (int)(f / 1e9f); }", &[]),
    ("int f(void) { float a = 0.1f; float b = 0.2f; float c = a + b; return c == 0.3f; }", &[]),
    ("int f(void) { double a = 0.1; double b = 0.2; return a + b == 0.3; }", &[]),
    ("int f(void) { int x = 3; double y = 1.0 / x; return (int)(y * x); }", &[]),
    ("int f(void) { float f = 16777217.0f; return (int)f; }", &[]),
    ("int f(void) { int i = -5; unsigned u = i; return (int)(u % 3) + (i % 3) * 10; }", &[]),
    ("int f(void) { int x = 1; return (int)((long)x - 1L); }", &[]),
    ("int f(void) { long l = -1; unsigned long u = l; return (int)(u > 0); }", &[]),
    ("int f(void) { char c = -1; return (int)(c < 0) * 10 + (int)((unsigned char)c < 0); }", &[]),
    ("int f(void) { int a = 7; int b = -2; return a % b * 10 + b % a; }", &[]),
    (
        "int f(void) { int n = 0; int x = 5; if (x == 5) n = 1; if (x != 5) n = 2; if (x <= 5) n += 10; if (x >= 5) n += 100; if (x < 5) n += 1000; if (x > 5) n += 10000; return n; }",
        &[],
    ),
    ("int f(void) { int x = 3; switch (x) { default: x = 0; case 1: x += 1; } return x; }", &[]),
    ("int f(void) { int x = 3; switch (x + 0) { case 3: x = 1; break; } return x; }", &[]),
    ("int f(void) { int x = 0; switch (x) { case 0: x = 7; } return x; }", &[]),
    ("int f(void) { int x = 12; int y = x > 10 ? x > 11 ? 1 : 2 : 3; return y; }", &[]),
    ("int f(void) { static int n = 10; static int m; n += 2; m++; return n * 100 + m; }", &[]),
    ("int f(void) { static int n = 10; n++; { int n = 5; n++; } return n; }", &[]),
    (
        "int f(int x) { struct S { int a; int b[2]; } s; s.a = x; s.b[1] = x * 2; const struct S *p = &s; return p->a + p->b[1] + sizeof(*p); }",
        &[7],
    ),
    (
        "int f(void) { struct cD { char c; union { double u; long l; } u; }; return (int)__builtin_offsetof(struct cD, u) + (int)__builtin_offsetof(struct cD, u.l) + (int)__builtin_offsetof(struct cD, c) + (int)sizeof(struct cD); }",
        &[],
    ),
    (
        "int f(int n) { int x = 0; n ? (void)(x = 1) : (void)0; (void)(n > 1 ? (void)0 : (void)(x += 2)); return x; }",
        &[1],
    ),
    (
        "int f(int n) { int i = 0, j = 0; switch (n) { case 1: for (;;) { i++; if (i >= 3) break; } j = 100; break; case 2: while (i < 5) { i++; if (i == 4) break; } j = 200; break; default: do { i += 2; } while (i < 7); j = 300; } return i + j; }",
        &[1],
    ),
    (
        "int f(int n) { int i = 0, j = 0; switch (n) { case 1: for (;;) { i++; if (i >= 3) break; } j = 100; break; case 2: while (i < 5) { i++; if (i == 4) break; } j = 200; break; default: do { i += 2; } while (i < 7); j = 300; } return i + j; }",
        &[2],
    ),
    (
        "int f(int n) { int i = 0, j = 0; switch (n) { case 1: for (;;) { i++; if (i >= 3) break; } j = 100; break; case 2: while (i < 5) { i++; if (i == 4) break; } j = 200; break; default: do { i += 2; } while (i < 7); j = 300; } return i + j; }",
        &[9],
    ),
    (
        "int f(unsigned int x) { return __builtin_popcount(x) * 10000 + __builtin_parity(x) * 1000 + __builtin_clz(x) * 100 + __builtin_ctz(x) * 10 + __builtin_ffs(x); }",
        &[0x0001_0080],
    ),
    (
        "int f(unsigned int x) { return __builtin_popcountl(x) * 100 + __builtin_popcountll(x) * 10 + __builtin_parityll(x); }",
        &[0xF3],
    ),
    (
        "int f(unsigned long x) { return (int)__builtin_bswap64(x) ^ (int)__builtin_bswap32((unsigned)x) ^ __builtin_bswap16((unsigned short)x); }",
        &[0x1234_5678_9abc_def0u64 as i64],
    ),
    (
        "int f(int x) { return __builtin_abs(x) + (int)(__builtin_labs((long)x * 100000) % 97) + (int)(__builtin_llabs((long long)x * 10000000000LL) % 89); }",
        &[-13],
    ),
    (
        "int f(void) { double d = -2.5; return __builtin_isnan(d) * 1000 + __builtin_isinf(d) * 100 + __builtin_signbit(d) * 10 + (int)__builtin_fabs(d) + (int)__builtin_fabsf((float)d); }",
        &[],
    ),
    (
        "int f(int x) { return __builtin_expect(x > 0, 1) * 10 + __builtin_constant_p(5) + __builtin_constant_p(x); }",
        &[3],
    ),
    ("int f(void) { return __builtin_isinf(__builtin_inf()) * 10 + __builtin_isnan(__builtin_nan(\"\")); }", &[]),
    (
        "int f(int n) { int *p = (int *)__builtin_alloca(n * sizeof(int)); for (int i = 0; i < n; i++) p[i] = i * i; return p[n - 1]; }",
        &[5],
    ),
    (
        "int f(void) { static char buf[8] = \"ab\"; static int counts[3] = { 1, 2, 7 }; buf[2] = 'c'; counts[1] += counts[0]; return buf[0] + buf[2] + counts[1]; }",
        &[],
    ),
    (
        "int f(int n) { int c = 0; switch (n) { case 1: { switch (n + 1) { case 2: c = 1; goto read_save; default: goto no_save; } read_save: c += 2; no_save: break; } default: c = 3; } return c; }",
        &[1],
    ),
    // A pointer below the other: the difference is negative, in elements.
    (
        "int f(int n) { int a[10]; int *p = a + n, *q = a + 7; return (int)(p - q) * 10 + (int)(q - p) + (p - a); }",
        &[2],
    ),
    (
        "int f(int n) { struct N { long v; int k; int next; int more; }; static struct N nodes[8]; struct M { int a, b, c; }; static struct M ms[8]; struct N *a = nodes + 2, *b = nodes + 5; struct M *p = ms + 1, *q = ms + 4; return (int)(a - b) * 100 + (int)(p - q) + (int)(b - a) + (int)(&nodes[n] - nodes) + (int)((char *)b - (char *)a); }",
        &[3],
    ),
    // An unsigned 64-bit integer as a floating value, below and above 2^63.
    (
        "int f(int n) { unsigned long h = 0x123456789abcdefUL + (unsigned long)n; unsigned long big = 0xfedcba9876543210UL; double d = (double)h; double e = (double)big; double s = 0.5 / (1UL << 52); float g = (float)big; return (int)(d / 1099511627776.0 * 10.0) + (int)(e / 1180591620717411303424.0 * 100.0) + (int)(s * 1152921504606846976.0) + (int)(g / 1.0e18); }",
        &[0],
    ),
    // Values that are no lvalues but have qualified types: a cast to a `const`
    // type, a function returning one (SQLite's `const u8 * const p1 = (const u8
    // * const)pKey1;`).
    (
        "int f(int n) { static const unsigned char bytes[6] = \"hello\"; const unsigned char * const p1 = (const unsigned char * const)bytes; const unsigned char * const v1 = &p1[p1[0] - 'a']; return p1[1] + *p1 + (int)(v1 - p1) + (int)*(const unsigned char * const)&bytes[n]; }",
        &[3],
    ),
    (
        "int f(int x) { const int k = (const int)(x * 2); return k + (const int)(x + 1) + (const unsigned)(x - 1) % 5 + (int)((const long long)(x * 3) / 2); }",
        &[3],
    ),
    (
        "int f(int n) { struct S { int a; }; struct S s = { n }; const struct S t = (const struct S)s; return t.a + ((const struct S)s).a + (int)sizeof((const struct S)s); }",
        &[4],
    ),
    // A structure defined in a member declaration with several declarators (the
    // SQLite shell's `struct AuxDb { ... } aAuxDb[5], *pAuxDb;`).
    (
        "int f(int n) { struct Outer { struct Inner { int a; int b; } x[5], *p; int q; }; struct Outer o; struct Inner i; i.a = n; i.b = 2; o.x[3] = i; o.p = o.x + 3; o.q = 1; return o.p->a * 10 + o.p->b + o.q + (int)sizeof(struct Outer); }",
        &[3],
    ),
    // `__extension__` before an expression, as glibc's `assert` spells it.
    (
        "int f(int n) { int r = __extension__ ({ int t = n * 2; t + 1; }); return r + (int)sizeof((n) ? 1 : 0) + __extension__ (n + 3); }",
        &[3],
    ),
    // The enclosing function's name: `__func__` (C 6.4.2.2), and GCC's spellings of
    // it, which in C are the one name.
    (
        "int f(int n) { int r = 0; const char *s = __func__; while (*s) r += *s++ - 'a' + 1; return r * 10 + (int)sizeof(__func__) + (int)sizeof(__FUNCTION__) + (int)(__PRETTY_FUNCTION__[0] == 'f') + (int)(__PRETTY_FUNCTION__[1] == 0) + (int)sizeof(__PRETTY_FUNCTION__); }",
        &[0],
    ),
    // The atomic builtins SQLite's memory statistics use: a load, a store in each
    // memory order (`__ATOMIC_RELAXED` is 0 and `__ATOMIC_SEQ_CST` 5, as gcc
    // predefines them), and a full barrier.
    (
        "int f(int n) { static long long counter; int local = 0; __atomic_store_n(&counter, n * 1000000000LL, 0); __sync_synchronize(); __atomic_store_n(&local, n + 1, 5); __atomic_thread_fence(5); long long v = __atomic_load_n(&counter, 0); return __atomic_load_n(&local, 5) + (int)(v / 1000000000LL); }",
        &[3],
    ),
    // The checked arithmetic builtins, as SQLite's `sqlite3AddInt64` uses them: the
    // wrapped result and whether it overflowed, at each width and signedness.
    (
        "int f(void) { long long r; int a = 2000000000, b = 2000000000, c = 0; unsigned u = 3000000000u, v = 0; long long l = 9223372036854775807LL, w = 0; int o = 0; o += __builtin_add_overflow(a, a, &c); o += __builtin_mul_overflow(a, 3, &c); o += __builtin_sub_overflow(-2147483647 - 1, 1, &c); o += __builtin_add_overflow(u, u, &v); o += __builtin_mul_overflow(u, 2u, &v); o += __builtin_add_overflow(l, 1LL, &w); o += __builtin_mul_overflow(l, 2LL, &w); o += __builtin_add_overflow(l, -1LL, &w); o += __builtin_add_overflow(a, 5, &r); return o * 100 + (c % 1000) + (int)(v % 1000u) + (int)(w % 1000LL) + (int)(r % 1000LL); }",
        &[],
    ),
    // Parameters and locals of one frame, where a parameter's record in the parameter
    // table and a local's init-declarator are the same number (SQLite's
    // `sqlite3GenerateRowIndexDelete`): the two never share a slot.
    (
        "int f(int a, int b, int c, int d, int e, int g) { int i = a; int r1 = -1; int part; struct S { int x; } s; s.x = b; part = c; i = d + e; r1 = g; return i * 10 + r1 + part + s.x + a + b + c + d + e + g; }",
        &[1, 2, 3, 4, 5, 6],
    ),
    // A structure as a value from a member of a union in an array element (SQLite's
    // parser's `yymsp[-1].minor.yy0`), copied and assigned.
    (
        "int f(int n) { struct T { const char *z; int len; }; union U { int init; struct T token; }; struct E { int major; union U minor; }; static struct E entries[3]; entries[0].minor.token.z = \"one\"; entries[0].minor.token.len = n; entries[2].minor.token.z = \"two\"; entries[2].minor.token.len = n * 2; struct T copy = entries[n].minor.token; struct T *p = &entries[1].minor.token; *p = entries[2].minor.token; copy = entries[n - 1].minor.token; return copy.len + (*p).len + p->len + (int)(copy.z[0] - 'a') + (int)(entries[2].minor.token.z[1] - 'a'); }",
        &[1],
    ),
    // A string literal written across lines with spliced line endings (the SQLite
    // shell's SQL text).
    (
        "int f(void) { static const char * const p = \"ab\\\ncd\\\r\nef\"; return p[0] + p[1] + p[2] + p[3] + p[4] + (int)sizeof(\"x\\ny\"); }",
        &[],
    ),
];
