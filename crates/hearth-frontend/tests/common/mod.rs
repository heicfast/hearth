//! GCC's object file of a unit as the oracles read it: the sections, the symbols with
//! their placement and binding, the relocations and the sections' bytes, from `readelf`
//! and `objcopy`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

/// A section of GCC's object file.
pub struct Section {
    pub name: String,
    /// Whether the section holds no bytes in the file, as `.bss` does.
    pub nobits: bool,
}

/// Where an object stands in its section.
#[derive(Clone, Copy, Debug)]
pub struct Placed {
    pub section: u64,
    pub value: u64,
    pub size: u64,
}

/// One of GCC's relocations.
#[derive(Clone)]
pub struct Relocation {
    pub offset: u64,
    pub kind: String,
    pub symbol: String,
    pub addend: i64,
}

/// GCC's object file for a unit, as `readelf` and `objcopy` show it.
pub struct ObjectFile {
    dir: PathBuf,
    path: PathBuf,
    pub sections: BTreeMap<u64, Section>,
    pub objects: BTreeMap<String, Placed>,
    /// Every symbol defined in a section, objects and functions alike.
    pub defined: BTreeMap<String, Placed>,
    /// By the name of the section they apply to.
    pub relocations: BTreeMap<String, Vec<Relocation>>,
    /// The binding of each defined symbol: `LOCAL`, `GLOBAL` or `WEAK`.
    pub bindings: BTreeMap<String, String>,
    /// The bytes of the sections read so far, by index.
    bytes: BTreeMap<u64, Vec<u8>>,
}

impl ObjectFile {
    /// Compiles the C file `file` to an object file and reads its layout.
    pub fn of(file: &Path) -> Self {
        static CHECKS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let check = CHECKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("hearth-init-{}-{check}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("the check directory");
        let path = dir.join("unit.o");
        let status =
            Command::new("gcc").args(["-std=gnu99", "-c"]).arg(file).arg("-o").arg(&path).status().expect("gcc runs");
        assert!(status.success(), "GCC does not compile {}", file.display());

        let readelf = |switches: &[&str]| -> String {
            let out = Command::new("readelf").args(switches).arg(&path).output().expect("readelf runs");
            String::from_utf8_lossy(&out.stdout).into_owned()
        };
        // The section headers, `[Nr] Name Type Address Off Size ...`, an index below
        // ten standing apart from its bracket.
        let mut sections = BTreeMap::new();
        for line in readelf(&["-SW"]).lines().filter(|line| line.trim_start().starts_with('[')) {
            let fields: Vec<&str> = line.split_whitespace().collect();
            let (index, name, kind) =
                if fields[0] == "[" { (fields[1], fields[2], fields[3]) } else { (fields[0], fields[1], fields[2]) };
            let Ok(index) = index.trim_matches(|c| c == '[' || c == ']').parse::<u64>() else { continue };
            sections.insert(index, Section { name: name.to_string(), nobits: kind == "NOBITS" });
        }
        let (mut objects, mut defined, mut bindings) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        for line in readelf(&["-sW"]).lines().skip(3) {
            let fields: Vec<&str> = line.split_whitespace().collect();
            // `Num: Value Size Type Bind Vis Ndx Name`.
            // The value is hexadecimal and the size decimal.
            let (Ok(index), Ok(value), Ok(size)) =
                (fields[6].parse::<u64>(), u64::from_str_radix(fields[1], 16), fields[2].parse::<u64>())
            else {
                continue;
            };
            let placed = Placed { section: index, value, size };
            defined.insert(fields[7].to_string(), placed);
            bindings.insert(fields[7].to_string(), fields[4].to_string());
            if fields[3] == "OBJECT" {
                objects.insert(fields[7].to_string(), placed);
            }
        }
        let mut relocations: BTreeMap<String, Vec<Relocation>> = BTreeMap::new();
        let mut current = String::new();
        for line in readelf(&["-rW"]).lines() {
            if let Some(name) = line.strip_prefix("Relocation section '").and_then(|rest| rest.split('\'').next()) {
                current = name.trim_start_matches(".rela").to_string();
                relocations.entry(current.clone()).or_default();
            } else if line.starts_with(|c: char| c.is_ascii_hexdigit()) {
                let fields: Vec<&str> = line.split_whitespace().collect();
                // `Offset Info Type Symbol's Value Symbol's Name + Addend`.
                // The addend is hexadecimal too.
                let (Ok(offset), Ok(addend)) =
                    (u64::from_str_radix(fields[0], 16), i64::from_str_radix(fields[fields.len() - 1], 16))
                else {
                    panic!("a relocation line readelf wrote: {line}");
                };
                // The addend stands after a `+` or a `-` of its own: `y + 4`, `y - 4`.
                let negative = fields[fields.len() - 2] == "-";
                let symbol = fields[4..fields.len() - 2].join(" ");
                relocations.get_mut(&current).expect("a relocation section").push(Relocation {
                    offset,
                    kind: fields[2].to_string(),
                    symbol: symbol.trim_end_matches(['+', '-']).trim_end().to_string(),
                    addend: if negative { -addend } else { addend },
                });
            }
        }
        ObjectFile { dir, path, sections, objects, defined, relocations, bindings, bytes: BTreeMap::new() }
    }

    pub fn remove(self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }

    /// The bytes of the section `name`, as `objcopy` gives them; none for a section
    /// that holds no bytes in the file.
    pub fn section_bytes(&mut self, name: &str) -> &[u8] {
        let index =
            self.sections.iter().find(|(_, section)| section.name == name).map(|(index, _)| *index).expect("a section");
        self.bytes.entry(index).or_insert_with(|| {
            if self.sections[&index].nobits {
                return Vec::new();
            }
            let out = self.dir.join(format!("{}.bin", name.trim_start_matches('.')));
            let status = Command::new("objcopy")
                .args(["-O", "binary", "-j", name])
                .arg(&self.path)
                .arg(&out)
                .status()
                .expect("objcopy runs");
            assert!(status.success(), "objcopy of {name}");
            std::fs::read(&out).expect("the section's bytes")
        })
    }
}

/// The programs the lowering and the emitter run against GCC.
#[allow(dead_code)]
pub mod programs;
