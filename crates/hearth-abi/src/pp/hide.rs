//! Hide sets: the names a token may not expand again, as the expansion engine keeps
//! them (`expand.rs`). A set is a stretch of one storage: its number of names, then
//! their hashes in ascending order. A search reads the stretch, one or two cache lines,
//! where a chain of nodes took a read a node, and every token of an expansion carries
//! such a set.

use core::cmp::Ordering;

/// The set with no names: it has no stretch.
pub const EMPTY: u32 = u32::MAX;

/// Why a set operation failed: the storage is too short for the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Full;

/// The names of set `set` in `storage`.
///
/// # Safety
///
/// `set` must be a set stored in `storage`.
unsafe fn names(storage: &[u64], set: u32) -> &[u64] {
    let at = set as usize;
    unsafe {
        let len = *storage.get_unchecked(at) as usize;
        storage.get_unchecked(at + 1..at + 1 + len)
    }
}

/// How many names `set` holds; none for the empty set.
pub fn len(storage: &[u64], set: u32) -> usize {
    if set == EMPTY { 0 } else { unsafe { names(storage, set).len() } }
}

/// Whether `set` holds `name`.
pub fn has(storage: &[u64], set: u32, name: u64) -> bool {
    set != EMPTY && unsafe { names(storage, set) }.contains(&name)
}

/// Whether the storage has room for a set of `len` names at `used`.
fn fits(storage: &[u64], used: usize, len: usize) -> Result<(), Full> {
    if used + 1 + len <= storage.len() { Ok(()) } else { Err(Full) }
}

/// The set `parent` with `name` added: `parent` itself when it holds `name`.
pub fn add(storage: &mut [u64], used: usize, parent: u32, name: u64) -> Result<(u32, usize), Full> {
    if parent == EMPTY {
        fits(storage, used, 1)?;
        storage[used] = 1;
        storage[used + 1] = name;
        return Ok((used as u32, used + 2));
    }
    // Both stretches are read and written through distinct indexes; the bounds
    // were checked against the storage's length as a whole.
    let (before, after) = storage.split_at_mut(used);
    let entries = unsafe { names(before, parent) };
    let at = entries.partition_point(|&entry| entry < name);
    fits(after, 0, entries.len() + 1)?;
    if entries.get(at) == Some(&name) {
        return Ok((parent, used));
    }
    after[0] = (entries.len() + 1) as u64;
    after[1..1 + at].copy_from_slice(&entries[..at]);
    after[1 + at] = name;
    after[2 + at..2 + at + (entries.len() - at)].copy_from_slice(&entries[at..]);
    Ok((used as u32, used + 2 + entries.len()))
}

/// Merges the names of `a` and `b` in ascending order where a set at `used` keeps its
/// names, keeping a name once when both hold it; with `common_only`, only the names
/// both hold. Returns how many names were written.
fn merge(storage: &mut [u64], used: usize, a: u32, b: u32, common_only: bool) -> usize {
    let (before, after) = storage.split_at_mut(used);
    let (left, right) = unsafe { (names(before, a), names(before, b)) };
    let (mut i, mut j, mut written) = (0, 0, 0);
    while i < left.len() && j < right.len() {
        let next = match left[i].cmp(&right[j]) {
            Ordering::Less => {
                let next = (left[i], !common_only);
                i += 1;
                next
            }
            Ordering::Greater => {
                let next = (right[j], !common_only);
                j += 1;
                next
            }
            Ordering::Equal => {
                let next = (left[i], true);
                i += 1;
                j += 1;
                next
            }
        };
        if next.1 {
            after[1 + written] = next.0;
            written += 1;
        }
    }
    if !common_only {
        after[1 + written..1 + written + left.len() - i].copy_from_slice(&left[i..]);
        written += left.len() - i;
        after[1 + written..1 + written + right.len() - j].copy_from_slice(&right[j..]);
        written += right.len() - j;
    }
    written
}

/// The set of the names of both `a` and `b`: one of them when it already holds the
/// other's names.
pub fn union(storage: &mut [u64], used: usize, a: u32, b: u32) -> Result<(u32, usize), Full> {
    match (a, b) {
        (EMPTY, _) => return Ok((b, used)),
        (_, EMPTY) => return Ok((a, used)),
        _ => {}
    }
    if a == b {
        return Ok((a, used));
    }
    let (in_a, in_b) = unsafe { (names(storage, a).len(), names(storage, b).len()) };
    // The most the union can have: every name of both.
    fits(storage, used, in_a + in_b)?;
    let written = merge(storage, used, a, b, false);
    // Wholly held by one: that one is the union.
    if written == in_a {
        return Ok((a, used));
    }
    if written == in_b {
        return Ok((b, used));
    }
    storage[used] = written as u64;
    Ok((used as u32, used + 1 + written))
}

/// The set of the names that both `a` and `b` hold.
pub fn intersect(storage: &mut [u64], used: usize, a: u32, b: u32) -> Result<(u32, usize), Full> {
    match (a, b) {
        (EMPTY, _) | (_, EMPTY) => return Ok((EMPTY, used)),
        _ => {}
    }
    if a == b {
        return Ok((a, used));
    }
    let (in_a, in_b) = unsafe { (names(storage, a).len(), names(storage, b).len()) };
    fits(storage, used, in_a.min(in_b))?;
    let written = merge(storage, used, a, b, true);
    // Wholly held by both: the smaller set is the intersection.
    if written == in_a {
        return Ok((a, used));
    }
    if written == in_b {
        return Ok((b, used));
    }
    if written == 0 {
        return Ok((EMPTY, used));
    }
    storage[used] = written as u64;
    Ok((used as u32, used + 1 + written))
}

#[cfg(test)]
mod tests {
    use super::{EMPTY, Full, add, has, intersect, union};

    #[test]
    fn a_set_holds_its_names_once_in_order() {
        let mut storage = [0u64; 64];
        let (set, used) = add(&mut storage, 0, EMPTY, 30).unwrap();
        let (set, used) = add(&mut storage, used, set, 10).unwrap();
        let (set, used) = add(&mut storage, used, set, 20).unwrap();
        assert_eq!(&storage[set as usize..used], &[3, 10, 20, 30]);
        // A name the set holds adds nothing.
        assert_eq!(add(&mut storage, used, set, 20).unwrap(), (set, used));
        assert!(has(&storage, set, 20));
        assert!(!has(&storage, set, 40));
        assert!(!has(&storage, EMPTY, 40));
    }

    #[test]
    fn a_union_is_a_set_that_already_holds_the_names_otherwise_a_new_one() {
        let mut storage = [0u64; 64];
        let (small, used) = add(&mut storage, 0, EMPTY, 10).unwrap();
        let (large, used) = add(&mut storage, used, small, 20).unwrap();
        let (other, used) = add(&mut storage, used, EMPTY, 30).unwrap();
        assert_eq!(union(&mut storage, used, large, small).unwrap(), (large, used));
        assert_eq!(union(&mut storage, used, small, large).unwrap(), (large, used));
        assert_eq!(union(&mut storage, used, small, EMPTY).unwrap(), (small, used));
        let (both, used) = union(&mut storage, used, large, other).unwrap();
        assert_eq!(&storage[both as usize..used], &[3, 10, 20, 30]);
        let (reverse, used) = union(&mut storage, used, other, large).unwrap();
        assert_eq!(&storage[reverse as usize..used], &[3, 10, 20, 30]);
    }

    #[test]
    fn an_intersection_holds_what_both_hold() {
        let mut storage = [0u64; 64];
        let (small, used) = add(&mut storage, 0, EMPTY, 10).unwrap();
        let (large, used) = add(&mut storage, used, small, 20).unwrap();
        let (other, used) = add(&mut storage, used, EMPTY, 30).unwrap();
        let (both, used) = union(&mut storage, used, large, other).unwrap();
        assert_eq!(intersect(&mut storage, used, both, large).unwrap(), (large, used));
        assert_eq!(intersect(&mut storage, used, small, other).unwrap(), (EMPTY, used));
        assert_eq!(intersect(&mut storage, used, both, other).unwrap(), (other, used));
    }

    #[test]
    fn a_storage_too_short_for_a_set_is_reported() {
        let mut storage = [0u64; 3];
        let (set, used) = add(&mut storage, 0, EMPTY, 1).unwrap();
        assert_eq!(add(&mut storage, used, set, 2), Err(Full));
    }
}
