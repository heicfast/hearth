/* Macro expansion forms for the device workers of pass C: object-like and
   function-like macros, nesting, rescanning, hide sets, stringifying, pasting,
   variadic macros, __VA_OPT__ and the GNU comma rule. Every token of the
   expansion is compared with the host walk's. */
#define OBJECT 1
#define IDENT(x) x
#define WRAP(x) IDENT(x)
#define TWICE(x) ((x) + (x))
#define SQUARE(x) TWICE(x) * TWICE(x)
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define CAT(a, b) a ## b
#define XCAT(a, b) CAT(a, b)
#define STR(x) #x
#define XSTR(x) STR(x)
#define EMPTY
#define APPLY(f, x) f(x)
#define APPLY_EMPTY(x) x EMPTY
#define F(x) G(x)
#define G(x) F(x)
#define VA(fmt, ...) printf(fmt, __VA_ARGS__)
#define NAMED(fmt, args...) printf(fmt, ## args)
#define LOG(fmt, ...) printf("log: " fmt __VA_OPT__(, ) __VA_ARGS__)
#define PREFIX(name) prefix_ ## name
#define EXPAND_PREFIX(name) PREFIX(name)
#define ZERO() 0
#define LPAREN (
#define CALL(f, args) f args
#define WITH_DEFAULT(...) DEFAULT(__VA_ARGS__)
#define DEFAULT(a, b) a + b
#define LINE_STRING __LINE__
#define FILE_STRING __FILE__
#define LEVEL __INCLUDE_LEVEL__
int a = OBJECT;
int b = WRAP(OBJECT);
int c = SQUARE(OBJECT + 1);
int d = MAX(OBJECT, TWICE(2));
int e = CAT(pre, fix) + XCAT(X, Y);
const char *f = STR(OBJECT) ;
const char *g = XSTR(OBJECT);
int h[] = {APPLY(IDENT, 1), APPLY_EMPTY(2)};
int i = F(1)(2)(3);
int j = VA("%d %d", 1, 2);
int k = NAMED("plain");
int l = LOG("one", 1);
int m = LOG("none");
int n = EXPAND_PREFIX(OBJECT);
int o = ZERO();
int p = CALL(MAX, (1, 2));
int q = WITH_DEFAULT(3, 4);
int r = WITH_DEFAULT(WITH_DEFAULT(1, 2), 3);
int s = LINE_STRING;
const char *t = FILE_STRING;
int u = LEVEL;
#define A 1
#define B A
#undef A
#define A 2
int v = B;
int w =
    CAT(multi,
        line) TWICE(spliced);
