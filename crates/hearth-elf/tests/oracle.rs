//! The objects the writer produces, checked against the binutils and by running them:
//! GNU `ld` links a Hearth object with a GCC-compiled one into a program whose output
//! is known, and `readelf` reads the sections, the symbols and the relocations as the
//! writer wrote them. The instruction bytes are the encoder's (`hearth-x86`), so the
//! test is also the first consumer of the two crates together.
//!
//! GCC, GNU `ld` and `readelf` are required; a missing one fails the tests by name.

use std::path::{Path, PathBuf};
use std::process::Command;

use hearth_elf::{Binding, Object, Reloc, RelocKind, Section, SectionKind, Symbol, SymbolKind};
use hearth_x86::operand::{Address, Mem, Operand, Reg, Size};
use hearth_x86::{FixupKind, Instruction};

/// Where a test's files go, unique to the test.
struct Files(PathBuf);

impl Files {
    fn new(name: &str) -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!("hearth-elf-oracle-{}-{id}", std::process::id()));
        let files = directory.join(name);
        std::fs::create_dir_all(&files).expect("the oracle's directory is created");
        Files(files)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    /// Writes `name` with `contents` and returns its path.
    fn write(&self, name: &str, contents: &[u8]) -> PathBuf {
        let path = self.path(name);
        std::fs::write(&path, contents).expect("the oracle's file is written");
        path
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

/// Runs `program` with `args` and fails naming it when it is missing; returns its
/// output when it exits with 0, and panics with its output otherwise.
fn run(program: &str, args: &[&str]) -> std::process::Output {
    let output =
        Command::new(program).args(args).output().unwrap_or_else(|error| panic!("{program} is required: {error}"));
    assert!(
        output.status.success(),
        "{program} {} failed: {}\n{}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    output
}

/// Compiles `source` with GCC into `name.o` and returns its path.
fn gcc(files: &Files, name: &str, source: &str) -> PathBuf {
    let source = files.write(&format!("{name}.c"), source.as_bytes());
    let object = files.path(&format!("{name}.o"));
    assert!(
        Command::new("gcc").arg("-c").arg(&source).arg("-o").arg(&object).status().expect("gcc is required").success()
    );
    object
}

/// Links `objects` with GCC into `name` and returns the program's path.
fn link(files: &Files, name: &str, objects: &[PathBuf]) -> PathBuf {
    let program = files.path(name);
    let status =
        Command::new("gcc").args(objects).arg("-o").arg(&program).arg("-no-pie").status().expect("gcc is required");
    assert!(status.success(), "the link of {name} failed");
    program
}

/// What the program prints.
fn output(program: &Path) -> String {
    let output = run(program.to_str().expect("a path"), &[]);
    String::from_utf8(output.stdout).expect("the program's output is text")
}

/// Writes `object` to `name.o` and returns its path.
fn object_file(files: &Files, name: &str, object: &Object) -> PathBuf {
    files.write(&format!("{name}.o"), &object.write().expect("the object is written"))
}

/// An object with `.text` and `.data` sections, returned with their indices.
fn object() -> (Object, u16, u16) {
    let mut object = Object::new();
    let text =
        object.add_section(Section { name: ".text".into(), kind: SectionKind::Text, alignment: 16, data: Vec::new() });
    let data =
        object.add_section(Section { name: ".data".into(), kind: SectionKind::Data, alignment: 4, data: Vec::new() });
    (object, text, data)
}

/// The bytes of `instruction`, which must leave no field to the emitter.
fn bytes(instruction: Result<Instruction, hearth_x86::Invalid>) -> Vec<u8> {
    let instruction = instruction.unwrap_or_else(|error| panic!("{error}"));
    assert!(instruction.fixups.is_empty(), "the instruction leaves a fixup");
    instruction.bytes
}

/// Patches the instruction's one fixup of `kind` with the distance it carries when
/// the target is `distance` bytes after the instruction's end (the addend of the
/// relocation), and returns the bytes.
fn with_fixup(instruction: Result<Instruction, hearth_x86::Invalid>, kind: FixupKind, distance: i32) -> (Vec<u8>, u64) {
    let mut instruction = instruction.unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(instruction.fixups.len(), 1, "exactly one fixup");
    assert_eq!(instruction.fixups[0].kind, kind);
    let at = instruction.fixups[0].at;
    instruction.bytes[at..at + 4].copy_from_slice(&distance.to_le_bytes());
    (instruction.bytes, at as u64)
}

#[test]
fn a_function_the_encoder_wrote_links_with_a_gcc_object_and_runs() {
    let (mut object, text, _) = object();
    let start = object.append(text, &bytes(hearth_x86::mov(&Operand::dword(Reg::Rax), &Operand::imm(42)))).unwrap();
    object.append(text, &bytes(Ok(hearth_x86::ret()))).unwrap();
    object
        .define(Symbol {
            name: "answer".into(),
            binding: Binding::Global,
            kind: SymbolKind::Func,
            section: Some(text),
            value: start,
            size: 6,
        })
        .unwrap();
    let files = Files::new("answer");
    let main = gcc(
        &files,
        "main",
        "#include <stdio.h>\nint answer(void);\nint main(void) { printf(\"answer()=%d\\n\", answer()); return 0; }\n",
    );
    let program = link(&files, "answer", &[object_file(&files, "answer", &object), main]);
    assert_eq!(output(&program), "answer()=42\n");
}

#[test]
fn a_global_is_read_through_a_rip_relative_operand() {
    let (mut object, text, data) = object();
    // int counter = 7;  int read_counter(void) { return counter; }
    let counter = object.append(data, &7i32.to_le_bytes()).unwrap();
    let (load, load_at) = with_fixup(
        hearth_x86::mov(&Operand::dword(Reg::Rax), &Operand::Mem(Mem::rip(0, Size::Dword))),
        FixupKind::PcRel32,
        -4,
    );
    let start = object.append(text, &load).unwrap();
    object.append(text, &bytes(Ok(hearth_x86::ret()))).unwrap();
    let counter = object
        .define(Symbol {
            name: "counter".into(),
            binding: Binding::Global,
            kind: SymbolKind::Object,
            section: Some(data),
            value: counter,
            size: 4,
        })
        .unwrap();
    object
        .define(Symbol {
            name: "read_counter".into(),
            binding: Binding::Global,
            kind: SymbolKind::Func,
            section: Some(text),
            value: start,
            size: 7,
        })
        .unwrap();
    object
        .relocate(text, Reloc { offset: start + load_at, kind: RelocKind::Pc32, symbol: counter, addend: -4 })
        .unwrap();
    let files = Files::new("counter");
    let main = gcc(
        &files,
        "main",
        "#include <stdio.h>\nextern int counter;\nint read_counter(void);\nint main(void) { int first = read_counter(); counter = 9; printf(\"%d %d\\n\", first, read_counter()); return 0; }\n",
    );
    let program = link(&files, "counter", &[object_file(&files, "counter", &object), main]);
    assert_eq!(output(&program), "7 9\n");
}

#[test]
fn a_call_reaches_a_function_another_object_defines() {
    let (mut object, text, _) = object();
    // int call_external(void) { return external(); }
    let (call, call_at) = with_fixup(hearth_x86::call(), FixupKind::Rel32, -4);
    let start = object.append(text, &call).unwrap();
    object.append(text, &bytes(Ok(hearth_x86::ret()))).unwrap();
    let external = object
        .define(Symbol {
            name: "external".into(),
            binding: Binding::Global,
            kind: SymbolKind::Notype,
            section: None,
            value: 0,
            size: 0,
        })
        .unwrap();
    object
        .define(Symbol {
            name: "call_external".into(),
            binding: Binding::Global,
            kind: SymbolKind::Func,
            section: Some(text),
            value: start,
            size: 6,
        })
        .unwrap();
    object
        .relocate(text, Reloc { offset: start + call_at, kind: RelocKind::Plt32, symbol: external, addend: -4 })
        .unwrap();
    let files = Files::new("external");
    let main = gcc(
        &files,
        "main",
        "#include <stdio.h>\nint external(void) { return 5; }\nint call_external(void);\nint main(void) { printf(\"%d\\n\", call_external()); return 0; }\n",
    );
    let program = link(&files, "external", &[object_file(&files, "external", &object), main]);
    assert_eq!(output(&program), "5\n");
}

#[test]
fn a_string_in_rodata_is_written_through_libc() {
    let mut object = Object::new();
    let text =
        object.add_section(Section { name: ".text".into(), kind: SectionKind::Text, alignment: 16, data: Vec::new() });
    let rodata = object.add_section(Section {
        name: ".rodata".into(),
        kind: SectionKind::ReadOnly,
        alignment: 1,
        data: Vec::new(),
    });
    let message = object.append(rodata, b"hearth\n").unwrap();
    // int hello(void) { return (int)write(1, message, 7); } — with the stack aligned
    // to 16 bytes at the call, as the ABI requires of a caller: the pushed RBP makes
    // the frame that a leaf function of two instructions would not.
    let mut code = Vec::new();
    code.extend_from_slice(&bytes(hearth_x86::push(&Operand::qword(Reg::Rbp))));
    let (lea, lea_at) = with_fixup(hearth_x86::lea(Reg::Rsi, &Address::Rip(0)), FixupKind::PcRel32, -4);
    // The field's place in the function: after the pushed RBP, then within the instruction.
    let lea_at = code.len() as u64 + lea_at;
    code.extend_from_slice(&lea);
    code.extend_from_slice(&bytes(hearth_x86::mov(&Operand::dword(Reg::Rdi), &Operand::imm(1))));
    code.extend_from_slice(&bytes(hearth_x86::mov(&Operand::dword(Reg::Rdx), &Operand::imm(7))));
    let (call, call_at) = with_fixup(hearth_x86::call(), FixupKind::Rel32, -4);
    let call_at = code.len() as u64 + call_at;
    code.extend_from_slice(&call);
    code.extend_from_slice(&bytes(hearth_x86::pop(&Operand::qword(Reg::Rbp))));
    code.extend_from_slice(&bytes(Ok(hearth_x86::ret())));
    let start = object.append(text, &code).unwrap();
    let message = object
        .define(Symbol {
            name: "message".into(),
            binding: Binding::Local,
            kind: SymbolKind::Object,
            section: Some(rodata),
            value: message,
            size: 7,
        })
        .unwrap();
    let write = object
        .define(Symbol {
            name: "write".into(),
            binding: Binding::Global,
            kind: SymbolKind::Notype,
            section: None,
            value: 0,
            size: 0,
        })
        .unwrap();
    object
        .define(Symbol {
            name: "hello".into(),
            binding: Binding::Global,
            kind: SymbolKind::Func,
            section: Some(text),
            value: start,
            size: code.len() as u64,
        })
        .unwrap();
    object
        .relocate(text, Reloc { offset: start + lea_at, kind: RelocKind::Pc32, symbol: message, addend: -4 })
        .unwrap();
    object
        .relocate(text, Reloc { offset: start + call_at, kind: RelocKind::Plt32, symbol: write, addend: -4 })
        .unwrap();
    let files = Files::new("rodata");
    let main = gcc(&files, "main", "int hello(void);\nint main(void) { return hello() == 7 ? 0 : 1; }\n");
    let program = link(&files, "rodata", &[object_file(&files, "rodata", &object), main]);
    assert_eq!(output(&program), "hearth\n");
}

#[test]
fn a_zero_initialised_object_is_allocated_and_reached() {
    let mut object = Object::new();
    let text =
        object.add_section(Section { name: ".text".into(), kind: SectionKind::Text, alignment: 16, data: Vec::new() });
    let bss = object.add_section(Section {
        name: ".bss".into(),
        kind: SectionKind::ZeroInit,
        alignment: 8,
        data: vec![0; 16],
    });
    // long *slot(void) { return &slot_storage; }  with `long slot_storage[2];` in .bss.
    let (code, lea_at) = with_fixup(hearth_x86::lea(Reg::Rax, &Address::Rip(0)), FixupKind::PcRel32, -4);
    let start = object.append(text, &code).unwrap();
    object.append(text, &bytes(Ok(hearth_x86::ret()))).unwrap();
    let storage = object
        .define(Symbol {
            name: "slot_storage".into(),
            binding: Binding::Global,
            kind: SymbolKind::Object,
            section: Some(bss),
            value: 8,
            size: 8,
        })
        .unwrap();
    object
        .define(Symbol {
            name: "slot".into(),
            binding: Binding::Global,
            kind: SymbolKind::Func,
            section: Some(text),
            value: start,
            size: 8,
        })
        .unwrap();
    object
        .relocate(text, Reloc { offset: start + lea_at, kind: RelocKind::Pc32, symbol: storage, addend: -4 })
        .unwrap();
    let files = Files::new("bss");
    let main = gcc(
        &files,
        "main",
        "#include <stdio.h>\nlong *slot(void);\nlong other[2];\nint main(void) { long *p = slot(); if (p == other || p == 0) return 2; p[0] = 5; printf(\"%ld %ld\\n\", p[0], other[0]); return 0; }\n",
    );
    let program = link(&files, "bss", &[object_file(&files, "bss", &object), main]);
    assert_eq!(output(&program), "5 0\n");
    let sections =
        String::from_utf8(run("readelf", &["-SW", object_file(&files, "bss", &object).to_str().unwrap()]).stdout)
            .unwrap();
    assert!(sections.contains(".bss") && sections.contains("NOBITS"), "{sections}");
}

#[test]
fn readelf_reads_the_sections_the_symbols_and_the_relocations_as_written() {
    let (mut object, text, data) = object();
    let counter = object.append(data, &1i32.to_le_bytes()).unwrap();
    let (load, load_at) = with_fixup(
        hearth_x86::mov(&Operand::dword(Reg::Rax), &Operand::Mem(Mem::rip(0, Size::Dword))),
        FixupKind::PcRel32,
        -4,
    );
    let start = object.append(text, &load).unwrap();
    let counter = object
        .define(Symbol {
            name: "counter".into(),
            binding: Binding::Global,
            kind: SymbolKind::Object,
            section: Some(data),
            value: counter,
            size: 4,
        })
        .unwrap();
    object
        .define(Symbol {
            name: "read_counter".into(),
            binding: Binding::Global,
            kind: SymbolKind::Func,
            section: Some(text),
            value: start,
            size: 7,
        })
        .unwrap();
    object
        .relocate(text, Reloc { offset: start + load_at, kind: RelocKind::Pc32, symbol: counter, addend: -4 })
        .unwrap();
    let files = Files::new("readelf");
    let path = object_file(&files, "readelf", &object);
    let sections = String::from_utf8(run("readelf", &["-SW", path.to_str().unwrap()]).stdout).unwrap();
    for name in [".text", ".data", ".note.GNU-stack", ".symtab", ".strtab", ".rela.text", ".shstrtab"] {
        assert!(sections.contains(&format!(" {name} ")), "readelf does not see {name} in:\n{sections}");
    }
    assert!(sections.contains(" AX "), "the text is executable:\n{sections}");
    assert!(sections.contains(" WA "), "the data is writable:\n{sections}");
    let symbols = String::from_utf8(run("readelf", &["-sW", path.to_str().unwrap()]).stdout).unwrap();
    let line_of = |name: &str| {
        symbols.lines().find(|line| line.ends_with(name)).unwrap_or_else(|| panic!("{name} is not in:\n{symbols}"))
    };
    assert!(line_of("read_counter").contains("FUNC") && line_of("read_counter").contains("GLOBAL"), "{symbols}");
    assert!(line_of("counter").contains("OBJECT") && line_of("counter").contains("GLOBAL"), "{symbols}");
    assert!(line_of("counter").contains("    4 "), "the object's size is 4:\n{symbols}");
    let relocations = String::from_utf8(run("readelf", &["-rW", path.to_str().unwrap()]).stdout).unwrap();
    assert!(relocations.contains("R_X86_64_PC32") && relocations.contains("counter"), "{relocations}");
    // `ld -r` combines it with GCC's object without a complaint.
    let other = gcc(&files, "other", "int other(void) { return 1; }\n");
    let combined = files.path("combined.o");
    assert!(
        Command::new("ld")
            .arg("-r")
            .arg(&path)
            .arg(&other)
            .arg("-o")
            .arg(&combined)
            .status()
            .expect("ld is required")
            .success()
    );
}

#[test]
fn the_header_fields_are_the_abis() {
    let (mut object, text, _) = object();
    object.append(text, &[0xC3]).unwrap();
    let bytes = object.write().unwrap();
    assert_eq!(&bytes[0..4], b"\x7fELF");
    assert_eq!((bytes[4], bytes[5], bytes[6]), (2, 1, 1), "64-bit, little-endian, version 1");
    assert_eq!(u16::from_le_bytes([bytes[16], bytes[17]]), 1, "ET_REL");
    assert_eq!(u16::from_le_bytes([bytes[18], bytes[19]]), 62, "EM_X86_64");
    assert_eq!(u16::from_le_bytes([bytes[52], bytes[53]]), 64, "e_ehsize");
    assert_eq!(u16::from_le_bytes([bytes[58], bytes[59]]), 64, "e_shentsize");
    let shnum = u16::from_le_bytes([bytes[60], bytes[61]]) as usize;
    let shstrndx = u16::from_le_bytes([bytes[62], bytes[63]]) as usize;
    assert_eq!(shstrndx, shnum - 1, "the section names are the last section");
    let shoff = u64::from_le_bytes(bytes[40..48].try_into().unwrap()) as usize;
    assert_eq!(bytes.len(), shoff + shnum * 64, "the section headers end the file");
    // The name of the section-name table, read through the table itself.
    let shstrtab_offset =
        u64::from_le_bytes(bytes[shoff + shstrndx * 64 + 24..shoff + shstrndx * 64 + 32].try_into().unwrap()) as usize;
    let names_header = &bytes[shoff..shoff + 64];
    let first_name = u32::from_le_bytes(names_header[0..4].try_into().unwrap()) as usize;
    assert_eq!(first_name, 0, "the null section has no name");
    let shstrtab = &bytes[shstrtab_offset..];
    let name_of = |index: usize| -> String {
        let at = u32::from_le_bytes(bytes[shoff + index * 64..shoff + index * 64 + 4].try_into().unwrap()) as usize;
        let end = shstrtab[at..].iter().position(|&b| b == 0).unwrap();
        String::from_utf8_lossy(&shstrtab[at..at + end]).into_owned()
    };
    assert_eq!(name_of(shstrndx), ".shstrtab");
    assert_eq!(name_of(1), ".text");
    assert_eq!(name_of(2), ".data");
}

#[test]
fn local_symbols_precede_the_global_ones_in_the_table() {
    let (mut object, text, _) = object();
    let start = object.append(text, &[0xC3]).unwrap();
    object
        .define(Symbol {
            name: "global_first".into(),
            binding: Binding::Global,
            kind: SymbolKind::Func,
            section: Some(text),
            value: start,
            size: 1,
        })
        .unwrap();
    object
        .define(Symbol {
            name: ".Llocal".into(),
            binding: Binding::Local,
            kind: SymbolKind::Notype,
            section: Some(text),
            value: start,
            size: 0,
        })
        .unwrap();
    object
        .define(Symbol {
            name: "weak_second".into(),
            binding: Binding::Weak,
            kind: SymbolKind::Func,
            section: Some(text),
            value: start,
            size: 1,
        })
        .unwrap();
    let files = Files::new("order");
    let path = object_file(&files, "order", &object);
    let symbols = String::from_utf8(run("readelf", &["-sW", path.to_str().unwrap()]).stdout).unwrap();
    let place = |name: &str| symbols.lines().position(|line| line.contains(name)).expect("the symbol is listed");
    assert!(place(".Llocal") < place("global_first") && place("global_first") < place("weak_second"), "{symbols}");
    let header = String::from_utf8(run("readelf", &["-SW", path.to_str().unwrap()]).stdout).unwrap();
    assert!(header.contains(".symtab") && !header.contains("Error"), "{header}");
}

#[test]
fn indexes_that_name_nothing_are_errors_not_bytes() {
    let mut object = Object::new();
    assert!(object.append(3, &[0]).is_err());
    assert!(object.align(0, 4).is_err(), "the null section holds no bytes");
    let text =
        object.add_section(Section { name: ".text".into(), kind: SectionKind::Text, alignment: 16, data: Vec::new() });
    assert!(object.align(text, 3).is_err(), "an alignment that is not a power of two");
    assert!(
        object
            .define(Symbol {
                name: "x".into(),
                binding: Binding::Global,
                kind: SymbolKind::Func,
                section: Some(9),
                value: 0,
                size: 0
            })
            .is_err()
    );
    assert!(object.relocate(text, Reloc { offset: 0, kind: RelocKind::Pc32, symbol: 4, addend: 0 }).is_err());
    object.append(text, &[0xC3; 8]).unwrap();
    assert!(
        object.relocate(text, Reloc { offset: 1, kind: RelocKind::Abs64, symbol: 0, addend: 0 }).is_err(),
        "a 64-bit field past the end"
    );
    assert!(object.relocate(7, Reloc { offset: 0, kind: RelocKind::Pc32, symbol: 0, addend: 0 }).is_err());
    assert!(object.relocate(text, Reloc { offset: 0, kind: RelocKind::Pc32, symbol: 0, addend: 0 }).is_ok());
}
