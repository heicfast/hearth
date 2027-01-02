//! Every instruction the encoder writes, assembled by GNU `as` from its AT&T spelling
//! and compared byte for byte. The spelling is the input to both; the expected bytes
//! are nobody's claim, they are what `as` produced. Where the architecture has two
//! encodings of one instruction, the encoder writes the one `as` writes, so that the
//! emitter's output can be compared with GCC's disassembly instruction by instruction.
//!
//! GNU `as` and `objcopy` are required; a missing one fails the tests by name.

use std::cell::RefCell;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use hearth_x86::operand::{Address, Cond, Mem, Operand, Reg, Size, Xmm};
use hearth_x86::sse::{self, Precision};
use hearth_x86::{Fixup, FixupKind, Instruction};

type Encoded = Result<Instruction, hearth_x86::Invalid>;
type Binary = fn(&Operand, &Operand) -> Encoded;
type Unary = fn(&Operand) -> Encoded;
type Shift = fn(&Operand, hearth_x86::Count) -> Encoded;

/// Assembles `att` with GNU `as` and returns the bytes of its `.text`.
fn assemble(directory: &RefCell<Option<PathBuf>>, att: &str) -> Vec<u8> {
    let mut directory = directory.borrow_mut();
    let directory = directory.get_or_insert_with(|| {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!("hearth-x86-oracle-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("the oracle's directory is created");
        directory
    });
    let source = directory.join("case.s");
    let object = directory.join("case.o");
    let binary = directory.join("case.bin");
    std::fs::write(&source, format!("{att}\n")).expect("the oracle's source is written");
    match Command::new("as").arg("--64").arg("-o").arg(&object).arg(&source).status() {
        Ok(status) if status.success() => {}
        Ok(status) => panic!("GNU as rejects `{att}`: {status}"),
        Err(error) => panic!("GNU as is required for the encoder's oracle tests: {error}"),
    }
    match Command::new("objcopy").args(["-O", "binary", "-j", ".text"]).arg(&object).arg(&binary).status() {
        Ok(status) if status.success() => {}
        Ok(status) => panic!("objcopy fails on `{att}`: {status}"),
        Err(error) => panic!("GNU objcopy is required for the encoder's oracle tests: {error}"),
    }
    std::fs::read(&binary).expect("the oracle's bytes are read")
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect::<Vec<_>>().join(" ")
}

/// One case: the AT&T spelling GNU `as` reads and the encoder's instruction.
struct Case {
    att: String,
    ours: Encoded,
    /// Whether the instruction leaves a field to the emitter; when it does, the
    /// spellings' own displacement is zero, as `as` writes it for an undefined symbol.
    fixup: bool,
}

fn case(att: impl Into<String>, ours: Encoded) -> Case {
    Case { att: att.into(), ours, fixup: false }
}

fn fixed(att: impl Into<String>, ours: Instruction) -> Case {
    Case { att: att.into(), ours: Ok(ours), fixup: false }
}

fn leaving_fixup(att: impl Into<String>, ours: Encoded) -> Case {
    Case { att: att.into(), ours, fixup: true }
}

/// Checks every case against GNU `as`, in parallel, and reports all that differ.
fn group(cases: Vec<Case>) {
    let next = AtomicUsize::new(0);
    let failures = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(4);
    std::thread::scope(|scope| {
        for thread in 0..threads {
            scope.spawn(|| {
                let directory = RefCell::new(None);
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= cases.len() {
                        // The thread's files go with it: a difference reports both byte
                        // strings, so nothing in the directory is needed afterwards.
                        if let Some(directory) = directory.into_inner() {
                            let _ = std::fs::remove_dir_all(directory);
                        }
                        return;
                    }
                    let case = &cases[index];
                    let _ = thread;
                    let expected = assemble(&directory, &case.att);
                    let agrees = match &case.ours {
                        Ok(ours) => ours.bytes == expected && ours.fixups.is_empty() != case.fixup,
                        Err(_) => false,
                    };
                    if !agrees {
                        failures.lock().expect("the failures' lock").push(format!(
                            "{}\n  as:   {}\n  ours: {}",
                            case.att,
                            hex(&expected),
                            match &case.ours {
                                Ok(ours) => format!("{}  fixups {:?}", hex(&ours.bytes), ours.fixups),
                                Err(error) => error.to_string(),
                            }
                        ));
                    }
                }
            });
        }
    });
    eprintln!("{} instructions checked against GNU as", cases.len());
    let mut failures = failures.into_inner().expect("the failures' lock");
    if !failures.is_empty() {
        failures.sort();
        panic!("{} of {} instructions differ from GNU as:\n{}", failures.len(), cases.len(), failures.join("\n"));
    }
}

fn suffix(size: Size) -> &'static str {
    match size {
        Size::Byte => "b",
        Size::Word => "w",
        Size::Dword => "l",
        Size::Qword => "q",
    }
}

fn gp(reg: Reg, size: Size) -> Operand {
    Operand::Gp(reg, size)
}

fn imm(value: i64) -> Operand {
    Operand::Imm(value)
}

fn xmm(reg: Xmm) -> Operand {
    Operand::Xmm(reg)
}

fn memory(address: Address, size: Size) -> Operand {
    Operand::Mem(Mem { address, size })
}

/// The AT&T spelling of a memory operand: `16(%rbx,%rcx,8)`, `-8(%rip)`, `0x1234`.
fn att_of(address: &Address) -> String {
    match address {
        Address::Rip(disp) => format!("{disp}(%rip)"),
        Address::Absolute(disp) => format!("{disp:#x}"),
        Address::Base(base, disp) => format!("{disp}(%{})", base.name(Size::Qword)),
        Address::Scaled(base, index, scale, disp) => {
            format!("{disp}(%{},%{},{scale})", base.name(Size::Qword), index.name(Size::Qword))
        }
        Address::Indexed(index, scale, disp) => format!("{disp}(,%{},{scale})", index.name(Size::Qword)),
    }
}

/// A case of one memory operand in the middle of a spelling: `head {operand}tail`,
/// the operand of `size` on the encoder's side.
fn memory_cases(
    cases: &mut Vec<Case>,
    head: &str,
    address: Address,
    size: Size,
    tail: &str,
    encode: impl Fn(Operand) -> Encoded,
) {
    cases.push(case(format!("{head} {}{tail}", att_of(&address)), encode(memory(address, size))));
}

const SIZES: [Size; 4] = [Size::Byte, Size::Word, Size::Dword, Size::Qword];

const ADDRESSES: [Address; 22] = [
    Address::Base(Reg::Rbx, 8),
    Address::Base(Reg::Rbx, -1),
    Address::Base(Reg::Rbx, -129),
    Address::Base(Reg::Rbx, 0),
    Address::Base(Reg::Rbp, 0),
    Address::Base(Reg::Rbp, -8),
    Address::Base(Reg::R13, 16),
    Address::Base(Reg::Rsp, 0),
    Address::Base(Reg::Rsp, 24),
    Address::Base(Reg::R12, 0),
    Address::Base(Reg::R12, -128),
    Address::Base(Reg::R8, 32767),
    Address::Scaled(Reg::Rcx, Reg::Rdx, 1, 0),
    Address::Scaled(Reg::Rcx, Reg::Rdx, 2, 0),
    Address::Scaled(Reg::Rcx, Reg::Rdx, 4, 4),
    Address::Scaled(Reg::Rcx, Reg::Rdx, 8, 16),
    Address::Scaled(Reg::Rcx, Reg::R12, 8, 0),
    Address::Scaled(Reg::R8, Reg::R9, 8, 0),
    Address::Scaled(Reg::Rbp, Reg::Rsi, 4, 12),
    Address::Indexed(Reg::Rdx, 8, 16),
    Address::Indexed(Reg::R10, 1, -8),
    Address::Absolute(0x1234_5678),
];

#[test]
fn moves_between_registers_match_gnu_as_for_every_register_and_width() {
    let mut cases = Vec::new();
    for size in SIZES {
        for reg in Reg::ALL {
            // The accumulator, the stack pointer, the frame pointer and an extended
            // register as the other side, and the register itself.
            for other in [Reg::Rbx, Reg::Rsp, Reg::Rbp, Reg::R9, reg] {
                let att = format!("mov{} %{}, %{}", suffix(size), other.name(size), reg.name(size));
                cases.push(case(att, hearth_x86::mov(&gp(reg, size), &gp(other, size))));
            }
        }
    }
    group(cases);
}

#[test]
fn moves_through_memory_match_gnu_as_for_every_addressing_form() {
    let mut cases = Vec::new();
    for size in SIZES {
        let s = suffix(size);
        for address in &ADDRESSES {
            let text = att_of(address);
            let mem = memory(*address, size);
            for reg in [Reg::Rax, Reg::R10, Reg::R13] {
                cases.push(case(format!("mov{s} {text}, %{}", reg.name(size)), hearth_x86::mov(&gp(reg, size), &mem)));
            }
            for reg in [Reg::Rax, Reg::R15] {
                cases.push(case(format!("mov{s} %{}, {text}", reg.name(size)), hearth_x86::mov(&mem, &gp(reg, size))));
            }
            cases.push(case(format!("mov{s} $-7, {text}"), hearth_x86::mov(&mem, &imm(-7))));
        }
    }
    group(cases);
}

#[test]
fn arithmetic_with_registers_and_memory_matches_gnu_as() {
    let operations: [(Binary, &str); 8] = [
        (hearth_x86::add, "add"),
        (hearth_x86::or, "or"),
        (hearth_x86::adc, "adc"),
        (hearth_x86::sbb, "sbb"),
        (hearth_x86::and, "and"),
        (hearth_x86::sub, "sub"),
        (hearth_x86::xor, "xor"),
        (hearth_x86::cmp, "cmp"),
    ];
    let mut cases = Vec::new();
    for (encode, name) in operations {
        for size in SIZES {
            let s = suffix(size);
            for (dst, src) in [
                (Reg::Rax, Reg::Rbx),
                (Reg::R9, Reg::R10),
                (Reg::R15, Reg::Rax),
                (Reg::Rbp, Reg::Rsp),
                (Reg::Rsi, Reg::Rdi),
            ] {
                let att = format!("{name}{s} %{}, %{}", src.name(size), dst.name(size));
                cases.push(case(att, encode(&gp(dst, size), &gp(src, size))));
            }
            let text = att_of(&Address::Base(Reg::Rbx, 8));
            let mem = memory(Address::Base(Reg::Rbx, 8), size);
            cases.push(case(format!("{name}{s} {text}, %{}", Reg::Rax.name(size)), encode(&gp(Reg::Rax, size), &mem)));
            cases.push(case(format!("{name}{s} %{}, {text}", Reg::Rax.name(size)), encode(&mem, &gp(Reg::Rax, size))));
            let text = att_of(&Address::Scaled(Reg::R12, Reg::R13, 8, 8));
            let mem = memory(Address::Scaled(Reg::R12, Reg::R13, 8, 8), size);
            cases.push(case(format!("{name}{s} {text}, %{}", Reg::R8.name(size)), encode(&gp(Reg::R8, size), &mem)));
            cases.push(case(format!("{name}{s} %{}, {text}", Reg::R8.name(size)), encode(&mem, &gp(Reg::R8, size))));
            cases.push(case(
                format!("test{s} %{}, %{}", Reg::Rax.name(size), Reg::Rbx.name(size)),
                hearth_x86::test(&gp(Reg::Rbx, size), &gp(Reg::Rax, size)),
            ));
            cases.push(case(
                format!("test{s} %{}, %{}", Reg::R10.name(size), Reg::R9.name(size)),
                hearth_x86::test(&gp(Reg::R9, size), &gp(Reg::R10, size)),
            ));
            cases.push(case(
                format!("xchg{s} %{}, %{}", Reg::Rax.name(size), Reg::Rbx.name(size)),
                hearth_x86::xchg(&gp(Reg::Rbx, size), &gp(Reg::Rax, size)),
            ));
            cases.push(case(
                format!("xchg{s} %{}, %{}", Reg::Rbx.name(size), Reg::Rcx.name(size)),
                hearth_x86::xchg(&gp(Reg::Rcx, size), &gp(Reg::Rbx, size)),
            ));
        }
    }
    let exchanges: [(Size, Reg, Reg); 7] = [
        (Size::Qword, Reg::Rax, Reg::R8),
        (Size::Qword, Reg::R8, Reg::Rax),
        (Size::Qword, Reg::R9, Reg::R10),
        (Size::Dword, Reg::Rax, Reg::Rbx),
        (Size::Word, Reg::Rax, Reg::Rbx),
        (Size::Byte, Reg::Rax, Reg::Rbx),
        (Size::Qword, Reg::R14, Reg::R12),
    ];
    for (size, a, b) in exchanges {
        let att = format!("xchg{} %{}, %{}", suffix(size), a.name(size), b.name(size));
        cases.push(case(att, hearth_x86::xchg(&gp(b, size), &gp(a, size))));
    }
    group(cases);
}

#[test]
fn immediates_take_the_form_gnu_as_takes() {
    let mut cases = Vec::new();
    for size in SIZES {
        let s = suffix(size);
        // Within the signed range of every width, plus the unsigned top of each.
        let mut values = vec![-128, -1, 0, 1, 5, 127, 128];
        values.extend(match size {
            Size::Byte => vec![255],
            Size::Word => vec![255, 256, 32767, 32768, 65535],
            _ => vec![255, 256, 32767, 32768, 65535, 65536, 2_147_483_647],
        });
        for value in values {
            for reg in [Reg::Rax, Reg::Rbx, Reg::R9, Reg::Rsp, Reg::R14] {
                let att = format!("add{s} ${value}, %{}", reg.name(size));
                cases.push(case(att, hearth_x86::add(&gp(reg, size), &imm(value))));
            }
            cases.push(case(
                format!("cmp{s} ${value}, %{}", Reg::R12.name(size)),
                hearth_x86::cmp(&gp(Reg::R12, size), &imm(value)),
            ));
            cases.push(case(
                format!("xor{s} ${value}, %{}", Reg::Rax.name(size)),
                hearth_x86::xor(&gp(Reg::Rax, size), &imm(value)),
            ));
            for reg in [Reg::Rax, Reg::Rbx] {
                cases.push(case(
                    format!("test{s} ${value}, %{}", reg.name(size)),
                    hearth_x86::test(&gp(reg, size), &imm(value)),
                ));
            }
            for address in [Address::Base(Reg::Rbx, 8), Address::Base(Reg::R13, -8)] {
                let text = att_of(&address);
                cases.push(case(
                    format!("add{s} ${value}, {text}"),
                    hearth_x86::add(&memory(address, size), &imm(value)),
                ));
                cases.push(case(
                    format!("mov{s} ${value}, {text}"),
                    hearth_x86::mov(&memory(address, size), &imm(value)),
                ));
            }
            for reg in [Reg::R14, Reg::Rbp] {
                let att = format!("mov{s} ${value}, %{}", reg.name(size));
                cases.push(case(att, hearth_x86::mov(&gp(reg, size), &imm(value))));
            }
        }
    }
    // A 32-bit unsigned immediate into a 32-bit register is the register's whole range;
    // a 64-bit register's immediate is sign-extended, and one beyond it is MOVABS.
    for reg in [Reg::Rax, Reg::R12] {
        let att = format!("movl $4294967295, %{}", reg.name(Size::Dword));
        cases.push(case(att, hearth_x86::mov(&gp(reg, Size::Dword), &imm(0xffff_ffff))));
    }
    for (value, text) in [
        (1, "movq $1, %rax"),
        (-1, "movq $-1, %rax"),
        (2_147_483_647, "movq $2147483647, %rax"),
        (-2_147_483_648, "movq $-2147483648, %r8"),
    ] {
        let reg = if text.ends_with("%r8") { Reg::R8 } else { Reg::Rax };
        cases.push(case(text, hearth_x86::mov(&gp(reg, Size::Qword), &imm(value))));
    }
    for address in [Address::Base(Reg::Rbx, 8), Address::Absolute(0x1000)] {
        let text = att_of(&address);
        cases.push(case(format!("movq $-1, {text}"), hearth_x86::mov(&memory(address, Size::Qword), &imm(-1))));
    }
    group(cases);
}

#[test]
fn the_unary_forms_the_products_and_the_quotients_match_gnu_as() {
    let operations: [(Unary, &str); 8] = [
        (hearth_x86::neg, "neg"),
        (hearth_x86::not, "not"),
        (hearth_x86::mul, "mul"),
        (hearth_x86::imul_one, "imul"),
        (hearth_x86::div, "div"),
        (hearth_x86::idiv, "idiv"),
        (hearth_x86::inc, "inc"),
        (hearth_x86::dec, "dec"),
    ];
    let mut cases = Vec::new();
    for (encode, name) in operations {
        for size in SIZES {
            let s = suffix(size);
            for reg in [Reg::Rax, Reg::R9, Reg::Rbp, Reg::R14] {
                cases.push(case(format!("{name}{s} %{}", reg.name(size)), encode(&gp(reg, size))));
            }
            memory_cases(&mut cases, &format!("{name}{s}"), Address::Base(Reg::Rbx, -4), size, "", |mem| encode(&mem));
            memory_cases(
                &mut cases,
                &format!("{name}{s}"),
                Address::Scaled(Reg::R9, Reg::R10, 2, 8),
                size,
                "",
                |mem| encode(&mem),
            );
        }
    }
    for size in [Size::Word, Size::Dword, Size::Qword] {
        let s = suffix(size);
        cases.push(case(
            format!("imul{s} %{}, %{}", Reg::Rcx.name(size), Reg::Rax.name(size)),
            hearth_x86::imul(&gp(Reg::Rax, size), &gp(Reg::Rcx, size)),
        ));
        cases.push(case(
            format!("imul{s} %{}, %{}", Reg::R9.name(size), Reg::R10.name(size)),
            hearth_x86::imul(&gp(Reg::R10, size), &gp(Reg::R9, size)),
        ));
        memory_cases(
            &mut cases,
            &format!("imul{s}"),
            Address::Base(Reg::Rbx, 8),
            size,
            &format!(", %{}", Reg::Rax.name(size)),
            |mem| hearth_x86::imul(&gp(Reg::Rax, size), &mem),
        );
        for value in [-5, 1000, -1000] {
            cases.push(case(
                format!("imul{s} ${value}, %{}, %{}", Reg::Rcx.name(size), Reg::Rax.name(size)),
                hearth_x86::imul_imm(&gp(Reg::Rax, size), &gp(Reg::Rcx, size), value),
            ));
            cases.push(case(
                format!("imul{s} ${value}, %{}, %{}", Reg::R8.name(size), Reg::R9.name(size)),
                hearth_x86::imul_imm(&gp(Reg::R9, size), &gp(Reg::R8, size), value),
            ));
            memory_cases(
                &mut cases,
                &format!("imul{s} ${value},"),
                Address::Base(Reg::Rcx, 16),
                size,
                &format!(", %{}", Reg::Rdx.name(size)),
                |mem| hearth_x86::imul_imm(&gp(Reg::Rdx, size), &mem, value),
            );
        }
    }
    cases.push(fixed("cqo", hearth_x86::cqo()));
    cases.push(fixed("cdq", hearth_x86::cdq()));
    cases.push(fixed("cdqe", hearth_x86::cdqe()));
    cases.push(fixed("cwde", hearth_x86::cwde()));
    group(cases);
}

#[test]
fn shifts_and_rotates_match_gnu_as() {
    let operations: [(Shift, &str); 5] = [
        (hearth_x86::shl, "shl"),
        (hearth_x86::shr, "shr"),
        (hearth_x86::sar, "sar"),
        (hearth_x86::rol, "rol"),
        (hearth_x86::ror, "ror"),
    ];
    let mut cases = Vec::new();
    for (encode, name) in operations {
        for size in SIZES {
            let s = suffix(size);
            for reg in [Reg::Rax, Reg::Rdi, Reg::R15] {
                cases.push(case(
                    format!("{name}{s} %{}", reg.name(size)),
                    encode(&gp(reg, size), hearth_x86::Count::One),
                ));
                cases.push(case(
                    format!("{name}{s} %cl, %{}", reg.name(size)),
                    encode(&gp(reg, size), hearth_x86::Count::Cl),
                ));
                cases.push(case(
                    format!("{name}{s} $3, %{}", reg.name(size)),
                    encode(&gp(reg, size), hearth_x86::Count::Immediate(3)),
                ));
            }
            memory_cases(&mut cases, &format!("{name}{s} $64,"), Address::Base(Reg::Rbx, 8), size, "", |mem| {
                encode(&mem, hearth_x86::Count::Immediate(64))
            });
            memory_cases(&mut cases, &format!("{name}{s} %cl,"), Address::Base(Reg::Rbx, 8), size, "", |mem| {
                encode(&mem, hearth_x86::Count::Cl)
            });
        }
    }
    group(cases);
}

#[test]
fn the_stack_the_calls_and_the_jumps_match_gnu_as() {
    let mut cases = Vec::new();
    for reg in Reg::ALL {
        cases.push(case(format!("pushq %{}", reg.name(Size::Qword)), hearth_x86::push(&gp(reg, Size::Qword))));
        cases.push(case(format!("popq %{}", reg.name(Size::Qword)), hearth_x86::pop(&gp(reg, Size::Qword))));
        cases.push(case(format!("call *%{}", reg.name(Size::Qword)), hearth_x86::call_indirect(&gp(reg, Size::Qword))));
        cases.push(case(format!("jmp *%{}", reg.name(Size::Qword)), hearth_x86::jmp_indirect(&gp(reg, Size::Qword))));
    }
    for address in [Address::Base(Reg::Rbx, 8), Address::Base(Reg::Rsp, 0), Address::Scaled(Reg::R12, Reg::R13, 8, 8)] {
        let text = att_of(&address);
        cases.push(case(format!("pushq {text}"), hearth_x86::push(&memory(address, Size::Qword))));
        cases.push(case(format!("popq {text}"), hearth_x86::pop(&memory(address, Size::Qword))));
        cases.push(case(format!("call *{text}"), hearth_x86::call_indirect(&memory(address, Size::Qword))));
        cases.push(case(format!("jmp *{text}"), hearth_x86::jmp_indirect(&memory(address, Size::Qword))));
    }
    for (value, text) in
        [(-1, "pushq $-1"), (1, "pushq $1"), (0x1234_5678, "pushq $305419896"), (-2_147_483_648, "pushq $-2147483648")]
    {
        cases.push(case(text, hearth_x86::push(&imm(value))));
    }
    for (text, instruction) in [
        ("pushfq", hearth_x86::pushfq()),
        ("popfq", hearth_x86::popfq()),
        ("ret", hearth_x86::ret()),
        ("leave", hearth_x86::leave()),
        ("nop", hearth_x86::nop()),
        ("ud2", hearth_x86::ud2()),
        ("mfence", hearth_x86::mfence()),
        ("int3", hearth_x86::int3()),
        ("cld", hearth_x86::clear_direction()),
        ("std", hearth_x86::set_direction()),
        ("clc", hearth_x86::clear_carry()),
        ("stc", hearth_x86::set_carry()),
        ("cmc", hearth_x86::complement_carry()),
    ] {
        cases.push(fixed(text, instruction));
    }
    cases.push(fixed("movabsq $-559038737, %r9", hearth_x86::mov_imm64(Reg::R9, -559_038_737)));
    cases.push(fixed("movabsq $1311768467463790320, %r9", hearth_x86::mov_imm64(Reg::R9, 0x1234_5678_9abc_def0)));
    cases.push(fixed("rep movsb", hearth_x86::repeat_move_byte()));
    cases.push(fixed("ret $8", hearth_x86::ret_imm(8)));
    cases.push(fixed("enter $16, $0", hearth_x86::enter(16, 0)));
    // The bit operations of GCC's builtins.
    for (text, ours) in [
        ("bswapl %eax", hearth_x86::bswap(&Operand::dword(Reg::Rax))),
        ("bswapq %rax", hearth_x86::bswap(&Operand::qword(Reg::Rax))),
        ("bswapq %r9", hearth_x86::bswap(&Operand::qword(Reg::R9))),
        ("bswapl %r8d", hearth_x86::bswap(&Operand::dword(Reg::R8))),
        ("bsrq %rcx, %rax", hearth_x86::bsr(&Operand::qword(Reg::Rax), &Operand::qword(Reg::Rcx))),
        ("bsrl %ecx, %eax", hearth_x86::bsr(&Operand::dword(Reg::Rax), &Operand::dword(Reg::Rcx))),
        ("bsrw %cx, %ax", hearth_x86::bsr(&Operand::word(Reg::Rax), &Operand::word(Reg::Rcx))),
        (
            "bsrl 8(%rsp), %r9d",
            hearth_x86::bsr(
                &Operand::dword(Reg::R9),
                &Operand::Mem(Mem { address: Address::Base(Reg::Rsp, 8), size: Size::Dword }),
            ),
        ),
        ("bsfq %r9, %r10", hearth_x86::bsf(&Operand::qword(Reg::R10), &Operand::qword(Reg::R9))),
        ("bsfw %dx, %ax", hearth_x86::bsf(&Operand::word(Reg::Rax), &Operand::word(Reg::Rdx))),
        (
            "bsfq 16(%rbp), %rax",
            hearth_x86::bsf(
                &Operand::qword(Reg::Rax),
                &Operand::Mem(Mem { address: Address::Base(Reg::Rbp, 16), size: Size::Qword }),
            ),
        ),
    ] {
        cases.push(case(text, ours));
    }
    group(cases);
}

/// Every condition with its GNU as suffix.
const CONDITIONS: [(Cond, &str); 16] = [
    (Cond::Overflow, "o"),
    (Cond::NoOverflow, "no"),
    (Cond::Carry, "b"),
    (Cond::NoCarry, "ae"),
    (Cond::Zero, "e"),
    (Cond::NotZero, "ne"),
    (Cond::CarryOrZero, "be"),
    (Cond::Above, "a"),
    (Cond::Sign, "s"),
    (Cond::NotSign, "ns"),
    (Cond::ParityEven, "p"),
    (Cond::ParityOdd, "np"),
    (Cond::Less, "l"),
    (Cond::GreaterOrEqual, "ge"),
    (Cond::LessOrEqual, "le"),
    (Cond::Greater, "g"),
];

#[test]
fn the_relative_forms_leave_their_distance_to_the_emitter() {
    let mut cases = Vec::new();
    for (text, ours, at) in [("call foo", hearth_x86::call(), 1), ("jmp foo", hearth_x86::jmp(), 1)] {
        let ours = ours.expect("the form is encoded");
        assert_eq!(ours.fixups, [Fixup { at, kind: FixupKind::Rel32 }], "{text}");
        cases.push(leaving_fixup(text, Ok(ours)));
    }
    for (cond, name) in CONDITIONS {
        let ours = hearth_x86::jcc(cond).expect("the form is encoded");
        assert_eq!(ours.fixups, [Fixup { at: 2, kind: FixupKind::Rel32 }], "j{name} foo");
        cases.push(leaving_fixup(format!("j{name} foo"), Ok(ours)));
    }
    // The short forms hold their distance themselves.
    cases.push(fixed("jmp 1f; 1:", hearth_x86::jmp_short(0)));
    cases.push(fixed("je 1f; 1:", hearth_x86::jcc_short(Cond::Zero, 0)));
    assert_eq!(hearth_x86::jmp_short(1).bytes, [0xEB, 1]);
    assert_eq!(hearth_x86::jcc_short(Cond::NotZero, 2).bytes, [0x75, 2]);
    assert_eq!(hearth_x86::jcc_short(Cond::Less, -3).bytes, [0x7C, 0xFD]);
    group(cases);
}

#[test]
fn the_rip_relative_and_absolute_forms_leave_their_address_to_the_emitter() {
    let mut cases = Vec::new();
    for reg in [Reg::Rax, Reg::R12] {
        let att = format!("movq x(%rip), %{}", reg.name(Size::Qword));
        let ours = hearth_x86::mov(&gp(reg, Size::Qword), &memory(Address::Rip(0), Size::Qword)).expect("encoded");
        assert_eq!(ours.fixups, [Fixup { at: ours.len() - 4, kind: FixupKind::PcRel32 }], "{att}");
        cases.push(leaving_fixup(att, Ok(ours)));
        let att = format!("leaq x(%rip), %{}", reg.name(Size::Qword));
        let ours = hearth_x86::lea(reg, &Address::Rip(0)).expect("encoded");
        assert_eq!(ours.fixups, [Fixup { at: ours.len() - 4, kind: FixupKind::PcRel32 }], "{att}");
        cases.push(leaving_fixup(att, Ok(ours)));
        let att = format!("movq %{}, x(%rip)", reg.name(Size::Qword));
        let ours = hearth_x86::mov(&memory(Address::Rip(0), Size::Qword), &gp(reg, Size::Qword)).expect("encoded");
        assert_eq!(ours.fixups, [Fixup { at: ours.len() - 4, kind: FixupKind::PcRel32 }], "{att}");
        cases.push(leaving_fixup(att, Ok(ours)));
        let att = format!("movq $x, %{}", reg.name(Size::Qword));
        let ours = hearth_x86::mov_address(&gp(reg, Size::Qword)).expect("encoded");
        assert_eq!(ours.fixups, [Fixup { at: ours.len() - 4, kind: FixupKind::Abs32 }], "{att}");
        cases.push(leaving_fixup(att, Ok(ours)));
        let att = format!("movl $x, %{}", reg.name(Size::Dword));
        let ours = hearth_x86::mov_address(&gp(reg, Size::Dword)).expect("encoded");
        assert_eq!(ours.fixups, [Fixup { at: ours.len() - 4, kind: FixupKind::Abs32 }], "{att}");
        cases.push(leaving_fixup(att, Ok(ours)));
        let att = format!("movabsq $x, %{}", reg.name(Size::Qword));
        let ours = hearth_x86::mov_abs(reg);
        assert_eq!(ours.as_ref().expect("encoded").fixups, [Fixup { at: 2, kind: FixupKind::Abs64 }], "{att}");
        cases.push(leaving_fixup(att, ours));
    }
    let ours = hearth_x86::mov_address(&memory(Address::Base(Reg::Rbx, 8), Size::Qword)).expect("encoded");
    assert_eq!(ours.fixups, [Fixup { at: ours.len() - 4, kind: FixupKind::Abs32 }]);
    cases.push(leaving_fixup("movq $x, 8(%rbx)", Ok(ours)));
    let ours = hearth_x86::lea(Reg::R10, &Address::Rip(0)).expect("encoded");
    assert_eq!(ours.fixups, [Fixup { at: ours.len() - 4, kind: FixupKind::PcRel32 }]);
    cases.push(leaving_fixup("leaq x(%rip), %r10", Ok(ours)));
    group(cases);
}

#[test]
fn the_conditions_match_gnu_as() {
    let mut cases = Vec::new();
    for (cond, name) in CONDITIONS {
        cases.push(case(format!("set{name} %al"), hearth_x86::setcc(cond, &gp(Reg::Rax, Size::Byte))));
        cases.push(case(format!("set{name} %r8b"), hearth_x86::setcc(cond, &gp(Reg::R8, Size::Byte))));
        cases.push(case(format!("set{name} %spl"), hearth_x86::setcc(cond, &gp(Reg::Rsp, Size::Byte))));
        cases.push(case(format!("set{name} %bpl"), hearth_x86::setcc(cond, &gp(Reg::Rbp, Size::Byte))));
        memory_cases(&mut cases, &format!("set{name}"), Address::Base(Reg::Rbx, 8), Size::Byte, "", |mem| {
            hearth_x86::setcc(cond, &mem)
        });
        cases.push(case(
            format!("cmov{name}q %rbx, %rax"),
            hearth_x86::cmovcc(cond, &gp(Reg::Rax, Size::Qword), &gp(Reg::Rbx, Size::Qword)),
        ));
        cases.push(case(
            format!("cmov{name}q %rax, %r15"),
            hearth_x86::cmovcc(cond, &gp(Reg::R15, Size::Qword), &gp(Reg::Rax, Size::Qword)),
        ));
        cases.push(case(
            format!("cmov{name}l %r9d, %r10d"),
            hearth_x86::cmovcc(cond, &gp(Reg::R10, Size::Dword), &gp(Reg::R9, Size::Dword)),
        ));
        memory_cases(&mut cases, &format!("cmov{name}w"), Address::Base(Reg::Rcx, -2), Size::Word, ", %dx", |mem| {
            hearth_x86::cmovcc(cond, &gp(Reg::Rdx, Size::Word), &mem)
        });
    }
    group(cases);
}

#[test]
fn the_extensions_of_the_low_byte_registers_take_a_rex_prefix() {
    // Without a REX prefix a byte register four to seven is AH, CH, DH or BH.
    let cases: Vec<Case> = vec![
        case("movzbq %dil, %rdi", hearth_x86::movzx(&gp(Reg::Rdi, Size::Qword), &gp(Reg::Rdi, Size::Byte), Size::Byte)),
        case("movsbl %sil, %eax", hearth_x86::movsx(&gp(Reg::Rax, Size::Dword), &gp(Reg::Rsi, Size::Byte), Size::Byte)),
        case("movzbl %bpl, %eax", hearth_x86::movzx(&gp(Reg::Rax, Size::Dword), &gp(Reg::Rbp, Size::Byte), Size::Byte)),
        case("movswl %sp, %eax", hearth_x86::movsx(&gp(Reg::Rax, Size::Dword), &gp(Reg::Rsp, Size::Word), Size::Word)),
    ];
    group(cases);
}

#[test]
fn the_extensions_match_gnu_as() {
    let mut cases = Vec::new();
    let zero_extend: [(Size, &str); 5] = [
        (Size::Word, "movzbw"),
        (Size::Dword, "movzbl"),
        (Size::Qword, "movzbq"),
        (Size::Dword, "movzwl"),
        (Size::Qword, "movzwq"),
    ];
    let sign_extend: [(Size, &str); 5] = [
        (Size::Word, "movsbw"),
        (Size::Dword, "movsbl"),
        (Size::Qword, "movsbq"),
        (Size::Dword, "movswl"),
        (Size::Qword, "movswq"),
    ];
    for (to, name) in zero_extend {
        let from = if name.contains('b') { Size::Byte } else { Size::Word };
        for reg in [Reg::Rax, Reg::R9] {
            let src = gp(Reg::Rcx, from);
            let att = format!("{name} %{}, %{}", Reg::Rcx.name(from), reg.name(to));
            cases.push(case(att, hearth_x86::movzx(&gp(reg, to), &src, from)));
        }
        let text = att_of(&Address::Base(Reg::Rbx, 4));
        cases.push(case(
            format!("{name} {text}, %{}", Reg::R9.name(to)),
            hearth_x86::movzx(&gp(Reg::R9, to), &memory(Address::Base(Reg::Rbx, 4), from), from),
        ));
    }
    for (to, name) in sign_extend {
        let from = if name.contains('b') { Size::Byte } else { Size::Word };
        for reg in [Reg::Rax, Reg::R9] {
            let att = format!("{name} %{}, %{}", Reg::Rcx.name(from), reg.name(to));
            cases.push(case(att, hearth_x86::movsx(&gp(reg, to), &gp(Reg::Rcx, from), from)));
        }
        let text = att_of(&Address::Base(Reg::Rbx, 4));
        cases.push(case(
            format!("{name} {text}, %{}", Reg::R9.name(to)),
            hearth_x86::movsx(&gp(Reg::R9, to), &memory(Address::Base(Reg::Rbx, 4), from), from),
        ));
    }
    cases.push(case("movslq %ecx, %rax", hearth_x86::movsxd(&gp(Reg::Rax, Size::Qword), &gp(Reg::Rcx, Size::Dword))));
    cases.push(case(
        "movslq 8(%rbx), %r10",
        hearth_x86::movsxd(&gp(Reg::R10, Size::Qword), &memory(Address::Base(Reg::Rbx, 8), Size::Dword)),
    ));
    group(cases);
}

fn precision_size(precision: Precision) -> Size {
    match precision {
        Precision::Single => Size::Dword,
        Precision::Double => Size::Qword,
    }
}

#[test]
fn the_scalar_float_instructions_match_gnu_as() {
    let mut cases = Vec::new();
    for precision in [Precision::Single, Precision::Double] {
        let s = match precision {
            Precision::Single => "ss",
            Precision::Double => "sd",
        };
        let size = precision_size(precision);
        cases.push(case(format!("mov{s} %xmm1, %xmm0"), sse::load(precision, Xmm::Xmm0, &xmm(Xmm::Xmm1))));
        cases.push(case(format!("mov{s} %xmm10, %xmm9"), sse::load(precision, Xmm::Xmm9, &xmm(Xmm::Xmm10))));
        memory_cases(&mut cases, &format!("mov{s}"), Address::Base(Reg::Rsp, 8), size, ", %xmm2", |mem| {
            sse::load(precision, Xmm::Xmm2, &mem)
        });
        // A store's memory operand is the destination: written out for its spelling.
        for address in [Address::Base(Reg::Rsp, 8), Address::Scaled(Reg::R12, Reg::R13, 8, 8)] {
            let att = format!("mov{s} %xmm0, {}", att_of(&address));
            let mem = Mem { address, size };
            cases.push(case(att, sse::store(precision, Xmm::Xmm0, &mem)));
            let att = format!("mov{s} %xmm7, {}", att_of(&address));
            cases.push(case(att, sse::store(precision, Xmm::Xmm7, &mem)));
        }
        cases.push(case(format!("add{s} %xmm1, %xmm0"), sse::add(precision, Xmm::Xmm0, &xmm(Xmm::Xmm1))));
        cases.push(case(format!("mul{s} %xmm12, %xmm9"), sse::mul(precision, Xmm::Xmm9, &xmm(Xmm::Xmm12))));
        cases.push(case(format!("div{s} %xmm2, %xmm15"), sse::div(precision, Xmm::Xmm15, &xmm(Xmm::Xmm2))));
        cases.push(case(format!("sqrt{s} %xmm1, %xmm1"), sse::sqrt(precision, Xmm::Xmm1, &xmm(Xmm::Xmm1))));
        cases.push(case(format!("min{s} %xmm0, %xmm5"), sse::min(precision, Xmm::Xmm5, &xmm(Xmm::Xmm0))));
        cases.push(case(format!("max{s} %xmm3, %xmm5"), sse::max(precision, Xmm::Xmm5, &xmm(Xmm::Xmm3))));
        memory_cases(&mut cases, &format!("sub{s}"), Address::Base(Reg::Rax, -8), size, ", %xmm3", |mem| {
            sse::sub(precision, Xmm::Xmm3, &mem)
        });
        memory_cases(
            &mut cases,
            &format!("add{s}"),
            Address::Scaled(Reg::R8, Reg::R9, 4, 0),
            size,
            ", %xmm11",
            |mem| sse::add(precision, Xmm::Xmm11, &mem),
        );
        cases.push(case(format!("ucomi{s} %xmm1, %xmm0"), sse::compare(precision, false, Xmm::Xmm0, &xmm(Xmm::Xmm1))));
        cases.push(case(format!("comi{s} %xmm9, %xmm5"), sse::compare(precision, true, Xmm::Xmm5, &xmm(Xmm::Xmm9))));
        memory_cases(&mut cases, &format!("ucomi{s}"), Address::Base(Reg::Rax, 0), size, ", %xmm0", |mem| {
            sse::compare(precision, false, Xmm::Xmm0, &mem)
        });
        let (xor_name, and_name, or_name) = match precision {
            Precision::Single => ("xorps", "andps", "orps"),
            Precision::Double => ("xorpd", "andpd", "orpd"),
        };
        cases.push(case(format!("{xor_name} %xmm0, %xmm0"), sse::xor(precision, Xmm::Xmm0, &xmm(Xmm::Xmm0))));
        cases.push(case(format!("{xor_name} %xmm9, %xmm1"), sse::xor(precision, Xmm::Xmm1, &xmm(Xmm::Xmm9))));
        cases.push(case(format!("{and_name} %xmm1, %xmm2"), sse::and(precision, Xmm::Xmm2, &xmm(Xmm::Xmm1))));
        cases.push(case(format!("{or_name} %xmm14, %xmm2"), sse::or(precision, Xmm::Xmm2, &xmm(Xmm::Xmm14))));
        let cvt = match precision {
            Precision::Single => "cvtsi2ss",
            Precision::Double => "cvtsi2sd",
        };
        cases.push(case(
            format!("{cvt}l %eax, %xmm0"),
            sse::int_to_float(precision, Xmm::Xmm0, &gp(Reg::Rax, Size::Dword), Size::Dword),
        ));
        cases.push(case(
            format!("{cvt}q %rax, %xmm4"),
            sse::int_to_float(precision, Xmm::Xmm4, &gp(Reg::Rax, Size::Qword), Size::Qword),
        ));
        cases.push(case(
            format!("{cvt}q %r9, %xmm12"),
            sse::int_to_float(precision, Xmm::Xmm12, &gp(Reg::R9, Size::Qword), Size::Qword),
        ));
        memory_cases(&mut cases, &format!("{cvt}l"), Address::Base(Reg::Rax, 0), Size::Dword, ", %xmm6", |mem| {
            sse::int_to_float(precision, Xmm::Xmm6, &mem, Size::Dword)
        });
        memory_cases(&mut cases, &format!("{cvt}q"), Address::Base(Reg::Rax, 8), Size::Qword, ", %xmm5", |mem| {
            sse::int_to_float(precision, Xmm::Xmm5, &mem, Size::Qword)
        });
        let (cvt, trunc) = match precision {
            Precision::Single => ("cvtss2si", "cvttss2si"),
            Precision::Double => ("cvtsd2si", "cvttsd2si"),
        };
        cases.push(case(
            format!("{trunc} %xmm0, %eax"),
            sse::float_to_int(precision, true, &gp(Reg::Rax, Size::Dword), &xmm(Xmm::Xmm0), Size::Dword),
        ));
        cases.push(case(
            format!("{cvt} %xmm0, %eax"),
            sse::float_to_int(precision, false, &gp(Reg::Rax, Size::Dword), &xmm(Xmm::Xmm0), Size::Dword),
        ));
        cases.push(case(
            format!("{trunc}q %xmm0, %rax"),
            sse::float_to_int(precision, true, &gp(Reg::Rax, Size::Qword), &xmm(Xmm::Xmm0), Size::Qword),
        ));
        cases.push(case(
            format!("{cvt}q %xmm0, %rax"),
            sse::float_to_int(precision, false, &gp(Reg::Rax, Size::Qword), &xmm(Xmm::Xmm0), Size::Qword),
        ));
        cases.push(case(
            format!("{trunc} %xmm9, %r8d"),
            sse::float_to_int(precision, true, &gp(Reg::R8, Size::Dword), &xmm(Xmm::Xmm9), Size::Dword),
        ));
        // The conversion's memory operand is the source; its destination is a register.
        let mem = memory(Address::Base(Reg::Rbx, 0), size);
        cases.push(case(
            format!("{trunc} {}, %eax", att_of(&Address::Base(Reg::Rbx, 0))),
            sse::float_to_int(precision, true, &gp(Reg::Rax, Size::Dword), &mem, Size::Dword),
        ));
        cases.push(case(
            format!("{cvt}q {}, %r12", att_of(&Address::Base(Reg::Rbx, 0))),
            sse::float_to_int(precision, false, &gp(Reg::R12, Size::Qword), &mem, Size::Qword),
        ));
    }
    // Between the precisions: `cvtss2sd` widens, `cvtsd2ss` narrows; the argument is the
    // destination's precision.
    cases.push(case("cvtss2sd %xmm1, %xmm0", sse::convert(Precision::Double, Xmm::Xmm0, &xmm(Xmm::Xmm1))));
    cases.push(case("cvtss2sd %xmm9, %xmm10", sse::convert(Precision::Double, Xmm::Xmm10, &xmm(Xmm::Xmm9))));
    cases.push(case("cvtsd2ss %xmm1, %xmm0", sse::convert(Precision::Single, Xmm::Xmm0, &xmm(Xmm::Xmm1))));
    cases.push(case(
        "cvtss2sd 8(%rsp), %xmm0",
        sse::convert(Precision::Double, Xmm::Xmm0, &memory(Address::Base(Reg::Rsp, 8), Size::Dword)),
    ));
    cases.push(case(
        "cvtsd2ss 8(%rsp), %xmm0",
        sse::convert(Precision::Single, Xmm::Xmm0, &memory(Address::Base(Reg::Rsp, 8), Size::Qword)),
    ));
    // The integer registers' bits in and out of the SSE registers.
    cases.push(case("movd %eax, %xmm0", sse::int_to_xmm(Xmm::Xmm0, &gp(Reg::Rax, Size::Dword), Size::Dword)));
    cases.push(case("movq %rax, %xmm0", sse::int_to_xmm(Xmm::Xmm0, &gp(Reg::Rax, Size::Qword), Size::Qword)));
    cases.push(case("movq %r9, %xmm12", sse::int_to_xmm(Xmm::Xmm12, &gp(Reg::R9, Size::Qword), Size::Qword)));
    cases.push(case(
        "movd 4(%rbx), %xmm3",
        sse::int_to_xmm(Xmm::Xmm3, &memory(Address::Base(Reg::Rbx, 4), Size::Dword), Size::Dword),
    ));
    cases.push(case(
        "movq 8(%rbx), %xmm3",
        sse::int_to_xmm(Xmm::Xmm3, &memory(Address::Base(Reg::Rbx, 8), Size::Qword), Size::Qword),
    ));
    cases.push(case("movd %xmm0, %eax", sse::xmm_to_int(&gp(Reg::Rax, Size::Dword), Xmm::Xmm0, Size::Dword)));
    cases.push(case("movq %xmm0, %rax", sse::xmm_to_int(&gp(Reg::Rax, Size::Qword), Xmm::Xmm0, Size::Qword)));
    cases.push(case("movq %xmm12, %r9", sse::xmm_to_int(&gp(Reg::R9, Size::Qword), Xmm::Xmm12, Size::Qword)));
    cases.push(case(
        "movd %xmm0, 4(%rbx)",
        sse::xmm_to_int(&memory(Address::Base(Reg::Rbx, 4), Size::Dword), Xmm::Xmm0, Size::Dword),
    ));
    cases.push(case(
        "movq %xmm7, 8(%rbx)",
        sse::xmm_to_int(&memory(Address::Base(Reg::Rbx, 8), Size::Qword), Xmm::Xmm7, Size::Qword),
    ));
    group(cases);
}

#[test]
fn the_whole_register_instructions_match_gnu_as() {
    let cases: Vec<Case> = vec![
        case("pcmpeqd %xmm15, %xmm15", sse::all_ones(Xmm::Xmm15, &xmm(Xmm::Xmm15))),
        case("pcmpeqd %xmm3, %xmm10", sse::all_ones(Xmm::Xmm10, &xmm(Xmm::Xmm3))),
        case("pslld $31, %xmm15", sse::shift_left_d(Xmm::Xmm15, 31)),
        case("psllq $32, %xmm9", sse::shift_left_q(Xmm::Xmm9, 32)),
        case("psrld $1, %xmm15", sse::shift_right_d(Xmm::Xmm15, 1)),
        case("psrlq $32, %xmm9", sse::shift_right_q(Xmm::Xmm9, 32)),
        case("movaps %xmm0, %xmm3", sse::move_aligned(Xmm::Xmm3, &xmm(Xmm::Xmm0))),
        case("movaps %xmm10, %xmm12", sse::move_aligned(Xmm::Xmm12, &xmm(Xmm::Xmm10))),
        case(
            "movaps %xmm0, 48(%rbp)",
            sse::move_aligned_to(&memory(Address::Base(Reg::Rbp, 48), Size::Qword), Xmm::Xmm0),
        ),
        case(
            "movaps -16(%rbp), %xmm7",
            sse::move_aligned(Xmm::Xmm7, &memory(Address::Base(Reg::Rbp, -16), Size::Qword)),
        ),
        case(
            "movaps %xmm14, (%rsp)",
            sse::move_aligned_to(&memory(Address::Base(Reg::Rsp, 0), Size::Qword), Xmm::Xmm14),
        ),
    ];
    group(cases);
}

#[test]
fn operands_no_form_takes_are_an_error_not_a_guess() {
    let q = gp(Reg::Rax, Size::Qword);
    let mem = memory(Address::Base(Reg::Rbx, 8), Size::Qword);
    let cases: Vec<(&str, Encoded, &str)> = vec![
        ("two memory operands", hearth_x86::mov(&mem, &mem.clone()), "two operands in memory"),
        ("an immediate destination", hearth_x86::mov(&imm(1), &q), "an immediate destination"),
        ("widths that differ", hearth_x86::add(&q, &gp(Reg::Rbx, Size::Dword)), "operands of different widths"),
        (
            "an immediate beyond a byte operand",
            hearth_x86::add(&gp(Reg::Rax, Size::Byte), &imm(256)),
            "an immediate within the operand's range",
        ),
        (
            "an immediate beyond a 64-bit operand",
            hearth_x86::add(&q, &imm(0x1_0000_0000)),
            "an immediate within the operand's range",
        ),
        (
            "an SSE register of an integer operation",
            hearth_x86::add(&q, &xmm(Xmm::Xmm0)),
            "a general-purpose register or memory operand",
        ),
        (
            "an SSE register pushed",
            hearth_x86::push(&xmm(Xmm::Xmm0)),
            "a general-purpose register, memory or an immediate",
        ),
        (
            "a 32-bit memory operand pushed",
            hearth_x86::push(&memory(Address::Base(Reg::Rbx, 8), Size::Dword)),
            "a 64-bit memory operand",
        ),
        (
            "an immediate beyond 32 bits pushed",
            hearth_x86::push(&imm(0x1_0000_0000)),
            "an immediate within 32 bits, sign-extended",
        ),
        ("an immediate popped into", hearth_x86::pop(&imm(1)), "an immediate destination"),
        (
            "RSP as an index",
            hearth_x86::mov(&q, &memory(Address::Scaled(Reg::Rbx, Reg::Rsp, 1, 0), Size::Qword)),
            "RSP as an index",
        ),
        (
            "a scale of 3",
            hearth_x86::mov(&q, &memory(Address::Scaled(Reg::Rbx, Reg::Rcx, 3, 0), Size::Qword)),
            "a scale of 1, 2, 4 or 8",
        ),
        (
            "a byte conditional move",
            hearth_x86::cmovcc(Cond::Zero, &gp(Reg::Rax, Size::Byte), &gp(Reg::Rbx, Size::Byte)),
            "a 16-bit or wider operation",
        ),
        (
            "a byte product of two operands",
            hearth_x86::imul(&gp(Reg::Rax, Size::Byte), &gp(Reg::Rbx, Size::Byte)),
            "a 16-bit or wider operation",
        ),
        ("a word set", hearth_x86::setcc(Cond::Zero, &gp(Reg::Rax, Size::Word)), "a byte operand"),
        (
            "a zero extension to a narrower register",
            hearth_x86::movzx(&gp(Reg::Rax, Size::Byte), &gp(Reg::Rbx, Size::Byte), Size::Byte),
            "a source narrower than the destination",
        ),
        (
            "a 32-bit zero extension",
            hearth_x86::movzx(&gp(Reg::Rax, Size::Qword), &gp(Reg::Rbx, Size::Dword), Size::Dword),
            "a byte or word source of a zero extension",
        ),
        (
            "a source of another width than extended",
            hearth_x86::movsx(&gp(Reg::Rax, Size::Dword), &gp(Reg::Rbx, Size::Word), Size::Byte),
            "a source of the width extended",
        ),
        (
            "an 8-bit integer into a float",
            sse::int_to_float(Precision::Single, Xmm::Xmm0, &gp(Reg::Rax, Size::Byte), Size::Byte),
            "a 32-bit or 64-bit integer",
        ),
        (
            "a memory operand of another width",
            sse::load(Precision::Single, Xmm::Xmm0, &memory(Address::Base(Reg::Rbx, 8), Size::Qword)),
            "a memory operand of the operation's width",
        ),
        (
            "a float into an SSE register as an integer",
            sse::float_to_int(Precision::Single, true, &xmm(Xmm::Xmm0), &xmm(Xmm::Xmm1), Size::Dword),
            "a general-purpose register destination of the integer's width",
        ),
        (
            "a symbol's address into a byte register",
            hearth_x86::mov_address(&gp(Reg::Rax, Size::Byte)),
            "a 32-bit or 64-bit operand",
        ),
        ("an exchange of an immediate", hearth_x86::xchg(&q, &imm(1)), "an immediate form of this instruction"),
        ("a test of an immediate destination", hearth_x86::test(&imm(1), &q), "an immediate destination"),
    ];
    let mut wrong = Vec::new();
    for (what, ours, message) in cases {
        let actual = ours.expect_err(what).to_string();
        if actual != format!("no encoding: {message}") {
            wrong.push(format!("{what}: {actual}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
