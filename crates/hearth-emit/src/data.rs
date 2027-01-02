//! The objects of static storage duration a unit defines, as assembly: their bytes in
//! `.data`, their label and size in `.bss` when they hold no byte but zero and no
//! address, and the strings their images hold the addresses of in `.rodata`.

use hearth_abi::types::{Type, TypeId, VARIABLE_SIZE};

use crate::text::Error;

/// An object of static storage duration the unit defines, to place in its data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Object {
    /// The object's symbol as the assembly spells it: the name the unit gives it, or
    /// the private name of an object a function body declares.
    pub name: String,
    /// Whether the object is visible outside the unit.
    pub global: bool,
    /// The object's type, which gives its size and its alignment.
    pub ty: TypeId,
    /// The object's bytes, zero where nothing was written; an object without an image
    /// holds zero bytes only.
    pub image: Option<Vec<u8>>,
    /// The addresses the image holds.
    pub addresses: Vec<Address>,
}

impl Object {
    /// Whether the object holds no byte but zero and no address: a label and a size in
    /// `.bss`, where no bytes are written.
    pub fn holds_only_zero(&self) -> bool {
        self.image.as_deref().is_none_or(|bytes| bytes.iter().all(|byte| *byte == 0)) && self.addresses.is_empty()
    }
}

/// An address an object's image holds: the eight bytes at `offset` hold the address of
/// `target` plus `addend`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Address {
    pub offset: u64,
    pub target: Target,
    pub addend: i64,
}

/// What an address in an object's image names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// A symbol, by its spelling.
    Symbol(String),
    /// A string constant, which the data places in `.rodata` under a label of its own.
    String(Vec<u8>),
}

/// The data of a unit as it is placed: what its objects of static storage duration and
/// the strings they hold the addresses of come to as assembly.
#[derive(Default)]
pub struct Data {
    out: String,
    strings: usize,
}

impl Data {
    /// Empty data.
    pub fn new() -> Self {
        Self::default()
    }

    /// Places `object`: an object holding no byte but zero and no address is a label
    /// and a size in `.bss`; any other stands in `.data` with its bytes and its
    /// addresses as words. The object's size and alignment are its type's.
    pub fn place(&mut self, object: &Object, type_of: &dyn Fn(TypeId) -> Type) -> Result<(), Error> {
        let ty = type_of(object.ty);
        if ty.size == VARIABLE_SIZE {
            return Err(Error::Unsupported("an object of static storage duration of a variably modified type"));
        }
        let size = ty.size as usize;
        let image = object.image.as_deref().unwrap_or_default();
        if image.len() > size {
            return Err(Error::Image { name: object.name.clone(), image: image.len(), size });
        }
        let mut addresses: Vec<&Address> = object.addresses.iter().collect();
        addresses.sort_by_key(|address| address.offset);
        for pair in addresses.windows(2) {
            if pair[0].offset + 8 > pair[1].offset {
                return Err(Error::Unsupported("two addresses of an object in one word"));
            }
        }
        if let Some(last) = addresses.last()
            && last.offset + 8 > size as u64
        {
            return Err(Error::Unsupported("an address beyond its object's end"));
        }
        let zero = object.holds_only_zero() && addresses.is_empty();
        let out = &mut self.out;
        out.push_str(if zero { "\t.bss\n" } else { "\t.data\n" });
        let alignment = ty.align.max(1);
        out.push_str(&format!("\t.p2align {}\n", alignment.trailing_zeros()));
        out.push_str(if object.global { "\t.globl " } else { "\t.local " });
        out.push_str(&object.name);
        out.push_str(&format!(
            "\n\t.type {}, @object\n\t.size {}, {size}\n{}:\n",
            object.name, object.name, object.name
        ));
        if zero {
            out.push_str(&format!("\t.zero {size}\n"));
            return Ok(());
        }
        let mut at = 0u64;
        for address in addresses {
            write_bytes(out, &image[at as usize..address.offset as usize]);
            let label = match &address.target {
                Target::Symbol(name) => name.clone(),
                Target::String(bytes) => {
                    self.strings += 1;
                    let label = format!(".LS{}", self.strings);
                    out.push_str(&format!("\t.section .rodata\n{label}:\n"));
                    write_bytes(out, bytes);
                    out.push_str("\t.data\n");
                    label
                }
            };
            out.push_str(&format!("\t.quad {label}{}\n", addend(address.addend)));
            at = address.offset + 8;
        }
        write_bytes(out, &image[at as usize..]);
        if (at as usize) < size {
            out.push_str(&format!("\t.zero {}\n", size - at as usize));
        }
        Ok(())
    }

    /// The assembly of everything placed.
    pub fn finish(self) -> String {
        self.out
    }
}

/// `addend` as it is written after a symbol: nothing for zero, `+ n` or `- n` else.
fn addend(addend: i64) -> String {
    if addend > 0 {
        format!(" + {addend}")
    } else if addend < 0 {
        format!(" - {}", addend.unsigned_abs())
    } else {
        String::new()
    }
}

/// The bytes as `.byte` rows of at most sixteen.
fn write_bytes(out: &mut String, bytes: &[u8]) {
    for row in bytes.chunks(16) {
        out.push_str("\t.byte ");
        for (at, byte) in row.iter().enumerate() {
            if at > 0 {
                out.push_str(", ");
            }
            out.push_str(&byte.to_string());
        }
        out.push('\n');
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hearth_abi::types::{NO_TYPE, TypeKind};

    fn object(name: &str, ty: TypeId, image: Option<&[u8]>, addresses: &[Address]) -> Object {
        Object {
            name: name.to_string(),
            global: false,
            ty,
            image: image.map(<[u8]>::to_vec),
            addresses: addresses.to_vec(),
        }
    }

    fn types(_: TypeId) -> Type {
        Type {
            kind: TypeKind::Long,
            qualifiers: 0,
            target: NO_TYPE,
            count: 0,
            record: 0,
            record_len: 0,
            size: 16,
            align: 8,
        }
    }

    #[test]
    fn an_object_of_zero_bytes_is_a_label_and_a_size_in_bss() {
        let mut data = Data::new();
        data.place(&object("s", 0, None, &[]), &types).unwrap();
        assert_eq!(
            data.finish(),
            "\t.bss\n\t.p2align 3\n\t.local s\n\t.type s, @object\n\t.size s, 16\ns:\n\t.zero 16\n"
        );
    }

    #[test]
    fn an_object_with_a_byte_stands_in_data_with_its_addresses_as_words() {
        let mut data = Data::new();
        let image = [7u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let addresses = [
            Address { offset: 8, target: Target::String(b"ab\0".to_vec()), addend: 0 },
            Address { offset: 0, target: Target::Symbol("g".to_string()), addend: -4 },
        ];
        data.place(&object("x", 0, Some(&image), &addresses), &types).unwrap();
        assert_eq!(
            data.finish(),
            "\t.data\n\t.p2align 3\n\t.local x\n\t.type x, @object\n\t.size x, 16\nx:\n\t.quad g - 4\n\t.section .rodata\n.LS1:\n\t.byte 97, 98, 0\n\t.data\n\t.quad .LS1\n"
        );
    }

    #[test]
    fn an_address_outside_its_object_is_refused() {
        let mut data = Data::new();
        let addresses = [Address { offset: 12, target: Target::Symbol("g".to_string()), addend: 0 }];
        assert!(matches!(data.place(&object("x", 0, None, &addresses), &types), Err(Error::Unsupported(_))));
        let addresses = [
            Address { offset: 0, target: Target::Symbol("g".to_string()), addend: 0 },
            Address { offset: 4, target: Target::Symbol("g".to_string()), addend: 0 },
        ];
        assert!(matches!(data.place(&object("x", 0, None, &addresses), &types), Err(Error::Unsupported(_))));
        assert!(matches!(
            data.place(&object("x", 0, Some(&[0; 17]), &[]), &types),
            Err(Error::Image { ref name, image: 17, size: 16 }) if name == "x"
        ));
    }
}
