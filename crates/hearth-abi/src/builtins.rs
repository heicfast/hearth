//! GCC's builtins as the lowering writes them: which are a machine operation of the
//! target ([`crate::ir::Machine`]), which stand for a function of the library under
//! another name, and which the lowering itself turns into an argument, a constant or
//! nothing. The semantic pass types a call of a builtin from the declaration the unit
//! binds for it (`hearth_frontend::bind`'s table); this table says what the call does.
//!
//! A builtin the tables do not name is a call to a function of its own name, which is
//! what GCC does for the builtins that are library functions under a prefixed name.

use crate::ir::Machine;
use crate::pp::expand::name_hash;

/// What a call of a builtin does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Builtin {
    /// The machine operation on the one argument, of the argument's type.
    Machine(Machine),
    /// A call to the function of the library, by its name without `__builtin_`.
    Library(&'static str),
    /// The first argument.
    Expect,
    /// 1 when the argument is a constant the evaluator reads, else 0.
    ConstantP,
    /// Nothing is written: the program does not reach the call.
    Unreachable,
    /// Infinity of the type `ty` (a `float` or a `double`).
    Infinity,
    /// Not a number of the type `ty`.
    Nan,
    /// Whether the argument is not a number: 1 or 0.
    IsNan,
    /// Whether the argument is an infinity: 1 or 0.
    IsInf,
    /// Whether the argument's sign bit is set: 1 or 0.
    Signbit,
    /// The `b` bytes taken from the stack for the function's duration: the
    /// lowering's [`crate::ir::Op::Alloca`] of a scope the return frees.
    Alloca,
}

/// The builtins by the hash of their name.
const BUILTINS: &[(u64, Builtin)] = &[
    (name_hash(b"__builtin_bswap16"), Builtin::Machine(Machine::Bswap)),
    (name_hash(b"__builtin_bswap32"), Builtin::Machine(Machine::Bswap)),
    (name_hash(b"__builtin_bswap64"), Builtin::Machine(Machine::Bswap)),
    (name_hash(b"__builtin_clz"), Builtin::Machine(Machine::Clz)),
    (name_hash(b"__builtin_clzl"), Builtin::Machine(Machine::Clz)),
    (name_hash(b"__builtin_clzll"), Builtin::Machine(Machine::Clz)),
    (name_hash(b"__builtin_ctz"), Builtin::Machine(Machine::Ctz)),
    (name_hash(b"__builtin_ctzl"), Builtin::Machine(Machine::Ctz)),
    (name_hash(b"__builtin_ctzll"), Builtin::Machine(Machine::Ctz)),
    (name_hash(b"__builtin_popcount"), Builtin::Machine(Machine::Popcount)),
    (name_hash(b"__builtin_popcountl"), Builtin::Machine(Machine::Popcount)),
    (name_hash(b"__builtin_popcountll"), Builtin::Machine(Machine::Popcount)),
    (name_hash(b"__builtin_parity"), Builtin::Machine(Machine::Parity)),
    (name_hash(b"__builtin_parityl"), Builtin::Machine(Machine::Parity)),
    (name_hash(b"__builtin_parityll"), Builtin::Machine(Machine::Parity)),
    (name_hash(b"__builtin_ffs"), Builtin::Machine(Machine::Ffs)),
    (name_hash(b"__builtin_ffsl"), Builtin::Machine(Machine::Ffs)),
    (name_hash(b"__builtin_ffsll"), Builtin::Machine(Machine::Ffs)),
    (name_hash(b"__builtin_abs"), Builtin::Machine(Machine::Abs)),
    (name_hash(b"__builtin_labs"), Builtin::Machine(Machine::Abs)),
    (name_hash(b"__builtin_llabs"), Builtin::Machine(Machine::Abs)),
    (name_hash(b"__builtin_fabs"), Builtin::Machine(Machine::Fabs)),
    (name_hash(b"__builtin_fabsf"), Builtin::Machine(Machine::Fabs)),
    (name_hash(b"__builtin_trap"), Builtin::Machine(Machine::Trap)),
    (name_hash(b"__builtin_expect"), Builtin::Expect),
    (name_hash(b"__builtin_expect_with_probability"), Builtin::Expect),
    (name_hash(b"__builtin_assume_aligned"), Builtin::Expect),
    (name_hash(b"__builtin_constant_p"), Builtin::ConstantP),
    (name_hash(b"__builtin_unreachable"), Builtin::Unreachable),
    (name_hash(b"__builtin_inf"), Builtin::Infinity),
    (name_hash(b"__builtin_inf64"), Builtin::Infinity),
    (name_hash(b"__builtin_huge_val"), Builtin::Infinity),
    (name_hash(b"__builtin_huge_valf"), Builtin::Infinity),
    (name_hash(b"__builtin_inff"), Builtin::Infinity),
    (name_hash(b"__builtin_nan"), Builtin::Nan),
    (name_hash(b"__builtin_nanf"), Builtin::Nan),
    (name_hash(b"__builtin_isnan"), Builtin::IsNan),
    (name_hash(b"__builtin_isinf"), Builtin::IsInf),
    (name_hash(b"__builtin_isinf_sign"), Builtin::IsInf),
    (name_hash(b"__builtin_signbit"), Builtin::Signbit),
    (name_hash(b"__builtin_signbitf"), Builtin::Signbit),
    (name_hash(b"__builtin_alloca"), Builtin::Alloca),
    (name_hash(b"__builtin_memcpy"), Builtin::Library("memcpy")),
    (name_hash(b"__builtin_memmove"), Builtin::Library("memmove")),
    (name_hash(b"__builtin_memset"), Builtin::Library("memset")),
    (name_hash(b"__builtin_memcmp"), Builtin::Library("memcmp")),
    (name_hash(b"__builtin_strlen"), Builtin::Library("strlen")),
    (name_hash(b"__builtin_strcpy"), Builtin::Library("strcpy")),
    (name_hash(b"__builtin_strncpy"), Builtin::Library("strncpy")),
    (name_hash(b"__builtin_strcat"), Builtin::Library("strcat")),
    (name_hash(b"__builtin_strncat"), Builtin::Library("strncat")),
    (name_hash(b"__builtin_strcmp"), Builtin::Library("strcmp")),
    (name_hash(b"__builtin_strncmp"), Builtin::Library("strncmp")),
    (name_hash(b"__builtin_strchr"), Builtin::Library("strchr")),
    (name_hash(b"__builtin_strrchr"), Builtin::Library("strrchr")),
    (name_hash(b"__builtin_strstr"), Builtin::Library("strstr")),
    (name_hash(b"__builtin_abort"), Builtin::Library("abort")),
    (name_hash(b"__builtin_exit"), Builtin::Library("exit")),
    (name_hash(b"__builtin_malloc"), Builtin::Library("malloc")),
    (name_hash(b"__builtin_calloc"), Builtin::Library("calloc")),
    (name_hash(b"__builtin_realloc"), Builtin::Library("realloc")),
    (name_hash(b"__builtin_free"), Builtin::Library("free")),
    (name_hash(b"__builtin_printf"), Builtin::Library("printf")),
    (name_hash(b"__builtin_fprintf"), Builtin::Library("fprintf")),
    (name_hash(b"__builtin_sprintf"), Builtin::Library("sprintf")),
    (name_hash(b"__builtin_snprintf"), Builtin::Library("snprintf")),
    (name_hash(b"__builtin_puts"), Builtin::Library("puts")),
    (name_hash(b"__builtin_putchar"), Builtin::Library("putchar")),
    (name_hash(b"__builtin_fputs"), Builtin::Library("fputs")),
    (name_hash(b"__builtin_fputc"), Builtin::Library("fputc")),
    (name_hash(b"__builtin_sqrt"), Builtin::Library("sqrt")),
    (name_hash(b"__builtin_sqrtf"), Builtin::Library("sqrtf")),
    (name_hash(b"__builtin_sin"), Builtin::Library("sin")),
    (name_hash(b"__builtin_cos"), Builtin::Library("cos")),
    (name_hash(b"__builtin_exp"), Builtin::Library("exp")),
    (name_hash(b"__builtin_log"), Builtin::Library("log")),
    (name_hash(b"__builtin_pow"), Builtin::Library("pow")),
    (name_hash(b"__builtin_fmod"), Builtin::Library("fmod")),
    (name_hash(b"__builtin_floor"), Builtin::Library("floor")),
    (name_hash(b"__builtin_ceil"), Builtin::Library("ceil")),
];

/// The builtin of the name `name`, by the hash of its spelling.
pub fn builtin(name: u64) -> Option<Builtin> {
    BUILTINS.iter().find(|(hash, _)| *hash == name).map(|(_, builtin)| *builtin)
}

/// The library function of the hashed `name` that a builtin stands for, which a call
/// the lowering wrote names while the unit may not declare it.
pub fn library_of(name: u64) -> Option<&'static str> {
    BUILTINS.iter().find_map(|(_, builtin)| match builtin {
        Builtin::Library(function) if name_hash(function.as_bytes()) == name => Some(*function),
        _ => None,
    })
}
