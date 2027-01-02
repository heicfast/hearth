//! The frame of a function: where its objects live while it runs. An automatic object
//! of the body has a slot by its binding, a temporary one by the instruction that
//! takes it, a spilled register one by its slot; the slots are laid out from the frame
//! pointer in the order of their alignment, the widest first, and the frame's size is a
//! multiple of sixteen, as the ABI's stack is.

use hearth_abi::ir::{Ir, Op};
use hearth_abi::types::{TypeId, TypeKind, VARIABLE_SIZE};

use crate::regalloc::Allocation;

/// What a slot holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Key {
    /// An object of the body or a parameter, by its binding as an [`Op::Local`] names it.
    Local(u32),
    /// A temporary, by the position of its [`Op::Temp`] among the instructions.
    Temp(usize),
    /// A spilled register, by its slot.
    Spill(u32),
    /// The pointer to the caller's place for a value returned in memory.
    ReturnPointer,
    /// The argument registers a variadic function saves, for `va_start`.
    RegisterSave,
    /// The offsets a `va_start` writes into its list.
    VaStart,
    /// The values a call stages while it fills the argument registers, eight bytes an
    /// argument and one more for the pointer of a return in memory.
    Staging,
    /// The stack pointer at the first alloca of the scope, which its frees restore.
    Scope(u64),
}

/// A slot of the frame: what it holds, its offset from the frame pointer in bytes —
/// negative, into the frame below the saved frame pointer — and its size and alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slot {
    pub key: Key,
    pub offset: i64,
    pub size: u64,
    pub align: u32,
}

/// The frame's slots and its size in bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub slots: Vec<Slot>,
    pub size: u64,
}

impl Frame {
    /// The slot that holds `key`.
    pub fn slot(&self, key: Key) -> Option<Slot> {
        self.slots.iter().find(|slot| slot.key == key).copied()
    }
}

/// Lays out the frame of the IR `ir` of a function of the type `function`, with the
/// registers `allocation`: every object and temporary of the body has a slot, every
/// spilled register one of its type's size, and the slots do not overlap.
pub fn layout(
    ir: &[Ir],
    function: TypeId,
    allocation: &Allocation,
    type_of: &dyn Fn(TypeId) -> hearth_abi::types::Type,
    args: &[hearth_abi::ir::IrArg],
) -> Frame {
    let mut wanted: Vec<(Key, u64, u32)> = Vec::new();
    // What the calls, the returns and the scopes of the body need.
    let function = type_of(function);
    let returns = type_of(function.target);
    let memory_return = returns.size > 0
        && matches!(returns.kind, TypeKind::Struct | TypeKind::Union | TypeKind::Array)
        && returns.size > 16;
    if memory_return {
        wanted.push((Key::ReturnPointer, 8, 8));
    }
    if function.count & hearth_abi::types::VARIADIC != 0 {
        wanted.push((Key::RegisterSave, 176, 16));
        wanted.push((Key::VaStart, 24, 8));
    }
    let mut staged = 1;
    for record in ir.iter() {
        if record.op != Op::Call {
            continue;
        }
        let mut entry = record.c;
        let mut count = 1;
        while entry != hearth_abi::ir::NO_REG {
            count += 1;
            entry = args[entry as usize].next;
        }
        staged = staged.max(count);
    }
    wanted.push((Key::Staging, 8 * staged, 8));
    for record in ir.iter() {
        if record.op == Op::Alloca {
            let scope = record.bits;
            if !wanted.iter().any(|(key, ..)| *key == Key::Scope(scope)) {
                wanted.push((Key::Scope(scope), 8, 8));
            }
        }
    }
    for (at, record) in ir.iter().enumerate() {
        match record.op {
            // An object of a variably modified type takes its storage from the stack at
            // run time; its slot is the storage the alloca took.
            Op::Local => {
                let ty = type_of(record.ty);
                if ty.size == VARIABLE_SIZE {
                    continue;
                }
                let key = Key::Local(record.bits as u32);
                if !wanted.iter().any(|(found, ..)| *found == key) {
                    wanted.push((key, ty.size, ty.align.max(1)));
                }
            }
            Op::Temp => wanted.push((Key::Temp(at), record.bits, type_of(record.ty).align.max(1))),
            _ => {}
        }
    }
    for (slot, (_, size, align)) in allocation.spills.iter().enumerate() {
        wanted.push((Key::Spill(slot as u32), *size, *align));
    }
    // The widest alignment first, and in a fixed order within one, so that the frame
    // of a function is the same each time it is laid out.
    wanted.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
    let mut offset = 0u64;
    let mut slots = Vec::with_capacity(wanted.len());
    for (key, size, align) in wanted {
        let align = u64::from(align.max(1));
        offset = (offset + size).div_ceil(align) * align;
        slots.push(Slot { key, offset: -(offset as i64), size, align: align as u32 });
    }
    Frame { slots, size: offset.div_ceil(16) * 16 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ty(at: TypeId) -> hearth_abi::types::Type {
        let (kind, size) = match at {
            1 => (TypeKind::Struct, 8),
            2 => (TypeKind::Function, 0),
            _ => (TypeKind::Int, 4),
        };
        hearth_abi::types::Type {
            kind,
            qualifiers: 0,
            target: 0,
            count: 0,
            record: 0,
            record_len: 0,
            size,
            align: size as u32,
        }
    }

    #[test]
    fn the_slots_do_not_overlap_and_the_widest_alignment_comes_first() {
        let int = TypeKind::Int as TypeId;
        let (big, function): (TypeId, TypeId) = (1, 2);
        let ir = [
            Ir::new(Op::Local, int).with(7).into(0),
            Ir::new(Op::Local, big).with(8).into(1),
            Ir::new(Op::Temp, int).with(4).into(2),
            Ir::new(Op::Temp, int).with(4).into(3),
        ];
        let allocation = Allocation {
            places: vec![crate::regalloc::Place { register: 0, slot: crate::regalloc::NO_SLOT }; 4],
            spills: vec![(3, 8, 8)],
        };
        let frame = layout(&ir, function, &allocation, &ty, &[]);
        let keys: Vec<Key> = frame.slots.iter().map(|slot| slot.key).collect();
        assert_eq!(keys, [Key::Local(8), Key::Spill(0), Key::Staging, Key::Local(7), Key::Temp(2), Key::Temp(3)]);
        assert_eq!(frame.slot(Key::Local(8)).map(|slot| slot.offset), Some(-8));
        assert_eq!(frame.slot(Key::Spill(0)).map(|slot| slot.offset), Some(-16));
        // A call stages each of its arguments and a return in memory its pointer.
        assert_eq!(frame.slot(Key::Staging).map(|slot| (slot.offset, slot.size)), Some((-24, 8)));
        assert_eq!(frame.slot(Key::Local(7)).map(|slot| slot.offset), Some(-28));
        assert_eq!(frame.slot(Key::Temp(2)).map(|slot| slot.offset), Some(-32));
        assert_eq!(frame.slot(Key::Temp(3)).map(|slot| slot.offset), Some(-36));
        assert_eq!(frame.size, 48);
        // The same object is given one slot, however many times it is named.
        let again = [ir[0], Ir::new(Op::Local, int).with(7).into(9)];
        let allocation =
            Allocation { places: vec![crate::regalloc::Place { register: 0, slot: 0 }; 10], spills: Vec::new() };
        assert_eq!(layout(&again, function, &allocation, &ty, &[]).slots.len(), 2);
        // A call's staging takes the arguments of the widest call and the pointer.
        let args = [
            hearth_abi::ir::IrArg { value: 1, next: 1 },
            hearth_abi::ir::IrArg { value: 2, next: hearth_abi::ir::NO_REG },
        ];
        let call = [ir[0], Ir::new(Op::Call, int).over(0, 0).into(1)];
        assert_eq!(layout(&call, function, &allocation, &ty, &args).slot(Key::Staging).map(|slot| slot.size), Some(24));
    }
}
