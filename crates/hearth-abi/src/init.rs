//! Static initializers: an initializer read against its object's type as C11 6.7.9 lays
//! it out, and written as the object's image.
//!
//! A brace-enclosed list fills the slots of an aggregate in order: the elements of an
//! array, the members of a structure, the first named member of a union, each in the
//! bytes the layout gave it. An item without braces reaches into the aggregate's
//! sub-aggregates until a scalar takes it; an item with braces opens a list of its own.
//! A designator names the slot an item initializes, and the items after it follow that
//! slot. A string literal fills a character array, its terminator included where there
//! is room; as a pointer's value it is the address of a string the [`Data`] holds. A
//! bit-field is written into its bits.
//!
//! The values are constant expressions: `hearth_abi::expr` evaluates the integer ones,
//! and the floating constants and the address constants — of an object, a function, a
//! member, an element, a string, each with an integer offset added — are read here. An
//! address becomes a relocation the [`Data`] records against the object's image. A
//! `long double` constant is reported, not read: its precision is not a `double`'s.
//!
//! The writer runs over a [`Tables`] and an optional [`Data`] and image. Without them it
//! is the dry run that counts the elements an initializer gives an array of unknown
//! size, reading the initializer exactly as the writing run does.

use crate::TokenKind;
use crate::bind::{SymbolKind, Tables, named_type, unqualified};
use crate::declare::{Initializer, Span};
use crate::expr::{self, Binary, Expr, ExprParser, Unary, Value};
use crate::types::{BASIC_TYPES, INCOMPLETE, Member, NO_NAME, NO_TYPE, Type, TypeId, TypeKind};

/// The most aggregates an initializer may nest in.
pub const MAX_DEPTH: usize = 64;
/// The most designators one item may carry.
pub const MAX_DESIGNATORS: usize = 16;

/// What an address in the image points to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// The object or function of the symbol table, by name.
    Symbol(u64),
    /// A string the [`Data`] holds, by index.
    String(u32),
}

/// The string of no index: a dry run's.
pub const NO_STRING: u32 = u32::MAX;

/// The storage an object's initializer writes besides its image: the strings whose
/// addresses it holds, and those addresses.
pub trait Data {
    /// Appends a string and returns its index; [`None`] without room.
    fn add_string(&mut self) -> Option<u32>;
    /// Appends `bytes` to the string `index`.
    fn string_bytes(&mut self, index: u32, bytes: &[u8]);
    /// Records that the pointer-sized word at `offset` of the object holds the address
    /// of `target` plus `addend`; [`None`] without room.
    fn add_relocation(&mut self, offset: u64, target: Target, addend: i64) -> Option<()>;
}

/// What went wrong reading an initializer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InitError {
    pub kind: InitErrorKind,
    /// The token the error is at.
    pub at: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitErrorKind {
    /// An expression that does not evaluate to an integer constant.
    NotConstant(expr::EvalError),
    /// An expression the grammar could not read.
    Expression(expr::ExprErrorKind),
    /// An initializer that does not fit the slot it initializes: an aggregate's given
    /// by an expression that is no string, a string for an array of another element
    /// type, an address for an integer or an integer expression for a pointer.
    InvalidInitializer,
    /// More items than the aggregate has slots for.
    ExcessInitializer,
    /// A designator naming no member of the structure or union.
    UnknownMember(u64),
    /// An element designator that is negative or beyond the array's bound, or a member
    /// designator for an array.
    InvalidDesignator,
    /// A string literal that does not read, or one of wide characters.
    String(expr::StringError),
    /// A construct the writer does not read: a range designator, a member designator
    /// by an expression, a `long double` constant.
    Unsupported(&'static str),
    /// An initializer nested deeper than [`MAX_DEPTH`], or an item with more designators
    /// than [`MAX_DESIGNATORS`].
    TooDeep,
    /// A table has no room for another record.
    OutOfStorage,
}

type Resolved<T> = Result<T, InitError>;

/// One designator of an item: a member by name, or an element by index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Designator {
    Member(u64),
    Element(u32),
}

/// An item of a list: the slots its designators name, and its initializer's tokens.
#[derive(Debug, Clone, Copy)]
struct Item {
    path: [Designator; MAX_DESIGNATORS],
    path_len: usize,
    /// The initializer's tokens, the braces included when it is a list.
    tokens: Span,
    braced: bool,
    at: u32,
}

/// An object being initialized: its type, where it stands in the outermost object, the
/// slot the next item takes, and how many a brace-enclosed list may take. An array's
/// frame carries its element type.
#[derive(Debug, Clone, Copy)]
struct Frame {
    ty: TypeId,
    /// Whether the frame is an array of `ty`; else a structure, union or scalar of it.
    array: bool,
    offset: u64,
    /// The next slot an item takes, past the unnamed bit-fields.
    cursor: u32,
    limit: u32,
    /// Whether a brace-enclosed list is being read for the frame: such a list may not
    /// exceed the frame's slots, where one reached into may run short of them.
    braced: bool,
    /// The member record of a bit-field a designator named, which the item's value
    /// is written into.
    member: Option<Member>,
}

/// A slot of an aggregate a designator names.
#[derive(Clone, Copy)]
struct Slot {
    ty: TypeId,
    /// The slot's offset in the object.
    offset: u64,
    /// The index of the slot that follows it in the aggregate.
    next: u32,
    /// The member record, when the slot is a bit-field.
    member: Option<Member>,
}

/// An address constant: what it points to, the bytes added to the address, and the type
/// it points to, which scales an integer added to it.
#[derive(Debug, Clone, Copy)]
struct Place {
    target: Target,
    addend: i64,
    ty: TypeId,
}

struct Writer<'a, T: Tables> {
    tables: &'a mut T,
    data: Option<&'a mut dyn Data>,
    image: Option<&'a mut [u8]>,
    /// The size of the object written, which bounds every write as the image does;
    /// unbounded, as zero, for an array whose bound the initializer gives.
    limit: u64,
    frames: [Frame; MAX_DEPTH],
    depth: usize,
}

/// Writes the initializer `init` of the object of type `ty` into `image`, of the object's
/// size; the strings and the relocations go to `data`.
pub fn initialize<T: Tables, D: Data>(
    tables: &mut T,
    data: &mut D,
    ty: TypeId,
    init: Initializer,
    image: &mut [u8],
) -> Result<(), InitError> {
    let limit = tables.ty(ty).size;
    let mut writer = Writer::new(tables, Some(data as &mut dyn Data), Some(image), limit);
    writer.object(ty, 0, init)
}

/// Whether the initializer `init` initializes an object of the type `ty` without an
/// error, read as [`initialize`] writes it and writing nothing: the bounds are the
/// type's, the strings and relocations are not collected, and the expressions are
/// evaluated as the writer evaluates them.
#[cfg_attr(feature = "device", inline(never))]
pub fn check<T: Tables>(tables: &mut T, ty: TypeId, init: Initializer) -> Result<(), InitError> {
    let limit = tables.ty(ty).size;
    let mut writer = Writer::new(tables, None, None, limit);
    writer.object(ty, 0, init)
}

/// The number of elements the initializer `init` gives an array of `element` of unknown
/// size, read as [`initialize`] reads without writing.
pub fn element_count<T: Tables>(tables: &mut T, element: TypeId, init: Initializer) -> Result<u32, InitError> {
    let mut writer = Writer::new(tables, None, None, 0);
    let array = Frame { ty: element, array: true, offset: 0, cursor: 0, limit: INCOMPLETE, braced: true, member: None };
    if !init.braced {
        if writer.is_string(init.span) && writer.is_character(element) {
            return writer.string(&array, init.span);
        }
        return Err(writer.error(InitErrorKind::InvalidInitializer, init.span.start));
    }
    writer.push(array, init.span.start)?;
    let inner = Span { start: init.span.start + 1, end: init.span.end - 1 };
    writer.list(inner)?;
    Ok(writer.frames[0].cursor)
}

impl<'a, T: Tables> Writer<'a, T> {
    fn new(tables: &'a mut T, data: Option<&'a mut dyn Data>, image: Option<&'a mut [u8]>, limit: u64) -> Self {
        let empty = Frame { ty: NO_TYPE, array: false, offset: 0, cursor: 0, limit: 0, braced: false, member: None };
        Writer { tables, data, image, limit, frames: [empty; MAX_DEPTH], depth: 0 }
    }

    fn error(&self, kind: InitErrorKind, at: u32) -> InitError {
        InitError { kind, at }
    }

    fn kind(&mut self, at: u32, end: u32) -> TokenKind {
        if at < end { self.tables.kind(at) } else { TokenKind::Semicolon }
    }

    /// The type with its qualifiers taken off.
    fn plain(&self, ty: TypeId) -> TypeId {
        unqualified(self.tables, ty)
    }

    fn declared(&self, ty: TypeId) -> Type {
        self.tables.ty(self.plain(ty))
    }

    fn is_aggregate(&self, ty: TypeId) -> bool {
        matches!(self.declared(ty).kind, TypeKind::Array | TypeKind::Struct | TypeKind::Union)
    }

    /// Whether the type is a one-byte character type, whose array a string fills.
    fn is_character(&self, ty: TypeId) -> bool {
        matches!(self.declared(ty).kind, TypeKind::Char | TypeKind::SChar | TypeKind::UChar)
    }

    fn is_character_array(&self, ty: TypeId) -> bool {
        self.declared(ty).kind == TypeKind::Array && self.is_character(self.declared(ty).target)
    }

    fn is_string(&mut self, tokens: Span) -> bool {
        tokens.start < tokens.end && self.kind(tokens.start, tokens.end) == TokenKind::StringLiteral
    }

    fn push(&mut self, frame: Frame, at: u32) -> Resolved<()> {
        if self.depth == MAX_DEPTH {
            return Err(self.error(InitErrorKind::TooDeep, at));
        }
        self.frames[self.depth] = frame;
        self.depth += 1;
        Ok(())
    }

    fn pop(&mut self) {
        self.depth -= 1;
    }

    /// The frame of the object of type `ty` at `offset`.
    fn frame_of(&self, ty: TypeId, offset: u64, braced: bool) -> Frame {
        let declared = self.declared(ty);
        let (element, array, limit) = match declared.kind {
            TypeKind::Array => (declared.target, true, declared.count),
            TypeKind::Struct => (ty, false, declared.record_len),
            TypeKind::Union => (ty, false, self.skip_unnamed(ty, 0) + 1),
            _ => (ty, false, 1),
        };
        let cursor = if array { 0 } else { self.skip_unnamed(ty, 0) };
        Frame { ty: element, array, offset, cursor, limit, braced, member: None }
    }

    /// Whether the member is a bit-field without a name, which no item initializes.
    fn is_unnamed_bit_field(&self, member: &Member) -> bool {
        member.name == NO_NAME && !matches!(self.declared(member.ty).kind, TypeKind::Struct | TypeKind::Union)
    }

    /// The members of the structure or union `ty`.
    fn members(&self, ty: TypeId) -> &[Member] {
        let declared = self.tables.ty(self.plain(ty));
        self.tables.members(declared.record, declared.record_len)
    }

    /// The first slot from `cursor` of the structure or union `ty`: past the unnamed
    /// bit-fields.
    fn skip_unnamed(&self, ty: TypeId, cursor: u32) -> u32 {
        let members = self.members(ty);
        let mut cursor = cursor as usize;
        while cursor < members.len() && self.is_unnamed_bit_field(&members[cursor]) {
            cursor += 1;
        }
        cursor as u32
    }

    /// The member `name` of the structure or union `ty`, or of a member of it that is a
    /// structure or union without a name: its index among `ty`'s members, its offset
    /// from `ty`'s start, and its type.
    fn member(&self, ty: TypeId, name: u64) -> Option<(u32, u32, TypeId)> {
        self.members(ty).iter().enumerate().find_map(|(index, member)| {
            if member.name == name {
                Some((index as u32, member.offset, member.ty))
            } else if member.name == NO_NAME && self.is_aggregate(member.ty) {
                self.member(member.ty, name).map(|(_, offset, ty)| (index as u32, member.offset + offset, ty))
            } else {
                None
            }
        })
    }

    // ---- the initializer's structure ----

    /// The initializer `init` of the object of type `ty` at `offset`.
    fn object(&mut self, ty: TypeId, offset: u64, init: Initializer) -> Resolved<()> {
        if init.braced {
            let item = Item {
                path: [Designator::Element(0); MAX_DESIGNATORS],
                path_len: 0,
                tokens: init.span,
                braced: true,
                at: init.span.start,
            };
            return self.braced(ty, offset, item);
        }
        if self.is_string(init.span) && self.is_character_array(ty) {
            return self.string(&self.frame_of(ty, offset, false), init.span).map(|_| ());
        }
        if self.is_aggregate(ty) {
            return Err(self.error(InitErrorKind::InvalidInitializer, init.span.start));
        }
        self.scalar(ty, offset, None, init.span)
    }

    /// A brace-enclosed list for the object of type `ty` at `offset`.
    fn braced(&mut self, ty: TypeId, offset: u64, item: Item) -> Resolved<()> {
        self.push(self.frame_of(ty, offset, true), item.at)?;
        let inner = Span { start: item.tokens.start + 1, end: item.tokens.end - 1 };
        self.list(inner)?;
        self.pop();
        Ok(())
    }

    /// The items of the list between the braces of `span`, each read in turn.
    fn list(&mut self, span: Span) -> Resolved<()> {
        // An array of a character type may be initialized by a character string literal
        // enclosed in braces (C 6.7.9p14): the literal fills the array as the unbraced
        // form does, and is then the list's only item.
        if let Some(frame) = self.depth.checked_sub(1).map(|at| self.frames[at])
            && frame.array
            // The frame names the element for an array of a size not yet known, and the
            // array otherwise.
            && (self.is_character(frame.ty) || self.is_character_array(frame.ty))
            && (span.start..span.end).all(|at| self.kind(at, span.end) == TokenKind::StringLiteral)
            && span.start < span.end
        {
            let count = self.string(&frame, span)?;
            self.frames[self.depth - 1].cursor = count;
            return Ok(());
        }
        let mut at = span.start;
        while at < span.end {
            let (item, next) = self.item(at, span.end)?;
            self.read(item)?;
            at = next;
        }
        Ok(())
    }

    /// The item at `at`, and the position after it: past the comma that follows it.
    fn item(&mut self, at: u32, end: u32) -> Resolved<(Item, u32)> {
        let mut item = Item {
            path: [Designator::Element(0); MAX_DESIGNATORS],
            path_len: 0,
            tokens: Span::NONE,
            braced: false,
            at,
        };
        let mut at = at;
        while matches!(self.kind(at, end), TokenKind::Period | TokenKind::LBracket) {
            let designator = if self.kind(at, end) == TokenKind::Period {
                if self.kind(at + 1, end) != TokenKind::Identifier {
                    return Err(self.error(InitErrorKind::Unsupported("a member designator by an expression"), at));
                }
                let name = self.tables.name(at + 1);
                at += 2;
                Designator::Member(name)
            } else {
                let close = self.closing(at, end)?;
                if self.kind(close + 1, end) == TokenKind::Ellipsis {
                    return Err(self.error(InitErrorKind::Unsupported("a range designator"), at));
                }
                let index = self.constant(Span { start: at + 1, end: close })?.as_i128();
                if !(0..=u32::MAX as i128).contains(&index) {
                    return Err(self.error(InitErrorKind::InvalidDesignator, at));
                }
                at = close + 1;
                Designator::Element(index as u32)
            };
            if item.path_len == MAX_DESIGNATORS {
                return Err(self.error(InitErrorKind::TooDeep, at));
            }
            item.path[item.path_len] = designator;
            item.path_len += 1;
        }
        if item.path_len != 0 {
            if self.kind(at, end) != TokenKind::Assign {
                return Err(self.error(InitErrorKind::InvalidInitializer, at));
            }
            at += 1;
        }
        // The initializer's tokens run to the comma that ends the item or to the brace
        // that ends the list, outside every bracket, parenthesis and brace.
        item.braced = self.kind(at, end) == TokenKind::LBrace;
        let start = at;
        let mut depth = 0u32;
        while at < end && !(depth == 0 && matches!(self.kind(at, end), TokenKind::Comma | TokenKind::RBrace)) {
            match self.kind(at, end) {
                TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace => depth += 1,
                TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace => depth = depth.saturating_sub(1),
                _ => {}
            }
            at += 1;
        }
        if depth != 0 {
            return Err(self.error(InitErrorKind::InvalidInitializer, start));
        }
        item.tokens = Span { start, end: at };
        Ok((item, at + u32::from(self.kind(at, end) == TokenKind::Comma)))
    }

    /// The `]` closing the `[` at `open`.
    fn closing(&mut self, open: u32, end: u32) -> Resolved<u32> {
        let mut depth = 1u32;
        let mut at = open + 1;
        while at < end {
            match self.kind(at, end) {
                TokenKind::LBracket => depth += 1,
                TokenKind::RBracket => depth -= 1,
                _ => {}
            }
            if depth == 0 {
                return Ok(at);
            }
            at += 1;
        }
        Err(self.error(InitErrorKind::InvalidInitializer, open))
    }

    /// Reads the item: into the slots its designators name, else into the next slot of
    /// the list being read.
    fn read(&mut self, item: Item) -> Resolved<()> {
        // A designator names a slot of the innermost brace-enclosed list, or of the slot
        // the designator before it named. The sub-aggregates the items before opened are
        // left: the list continues from the designated slot.
        let mut owner = self.depth;
        while owner > 0 && !self.frames[owner - 1].braced {
            owner -= 1;
        }
        let mut designated = None;
        for &designator in &item.path[..item.path_len] {
            if owner == 0 {
                return Err(self.error(InitErrorKind::InvalidInitializer, item.at));
            }
            let frame = self.frames[owner - 1];
            let slot = self.designated(frame, designator, item.at)?;
            self.frames[owner - 1].cursor =
                if frame.array { slot.next } else { self.skip_unnamed(frame.ty, slot.next) };
            // The frames the items before opened are left: the list continues from
            // the designated slot.
            self.depth = owner;
            designated = Some(slot);
            // The next designator names a slot of this one.
            self.push(self.frame_of(slot.ty, slot.offset, false), item.at)?;
            owner = self.depth;
        }
        match designated {
            // A list after a designator initializes the designated object itself; the
            // items after it follow that object.
            Some(slot) if item.braced => {
                self.depth -= 1;
                self.braced(slot.ty, slot.offset, item)
            }
            // A value after a designator initializes the designated object's first
            // scalar, and the items after it continue inside the object.
            Some(slot) => {
                self.frames[self.depth - 1].member = slot.member;
                self.consume(item)
            }
            None => self.consume(item),
        }
    }

    /// The slot `designator` names in the frame.
    fn designated(&self, frame: Frame, designator: Designator, at: u32) -> Resolved<Slot> {
        match designator {
            Designator::Element(index) => {
                if !frame.array || index >= frame.limit {
                    return Err(self.error(InitErrorKind::InvalidDesignator, at));
                }
                let size = self.declared(frame.ty).size;
                Ok(Slot { ty: frame.ty, offset: frame.offset + u64::from(index) * size, next: index + 1, member: None })
            }
            Designator::Member(name) => {
                if frame.array {
                    return Err(self.error(InitErrorKind::InvalidDesignator, at));
                }
                let Some((index, offset, ty)) = self.member(frame.ty, name) else {
                    return Err(self.error(InitErrorKind::UnknownMember(name), at));
                };
                // A member reached through a member without a name is the inner one's
                // record.
                let member = self.members(frame.ty)[index as usize];
                Ok(Slot {
                    ty,
                    offset: frame.offset + u64::from(offset),
                    next: index + 1,
                    member: (member.name == name).then_some(member),
                })
            }
        }
    }

    /// Takes the item into the next slot the frame on top offers, through the frames of
    /// the sub-aggregates it opens, and leaves the frames that ran short of their slots.
    fn consume(&mut self, item: Item) -> Resolved<()> {
        loop {
            let frame = self.frames[self.depth - 1];
            if frame.cursor >= frame.limit {
                if frame.braced {
                    return Err(self.error(InitErrorKind::ExcessInitializer, item.at));
                }
                self.pop();
                continue;
            }
            // A string fills a character array whole, from its first element.
            if frame.cursor == 0
                && !item.braced
                && frame.array
                && self.is_character(frame.ty)
                && self.is_string(item.tokens)
            {
                self.string(&frame, item.tokens)?;
                self.frames[self.depth - 1].cursor = frame.limit;
                break;
            }
            let (ty, offset, member) = self.slot(frame);
            self.frames[self.depth - 1].cursor =
                if frame.array { frame.cursor + 1 } else { self.skip_unnamed(frame.ty, frame.cursor + 1) };
            if item.braced {
                self.braced(ty, offset, item)?;
            } else if !is_bit_field(&member) && self.is_string(item.tokens) && self.is_character_array(ty) {
                self.string(&self.frame_of(ty, offset, false), item.tokens)?;
            } else if !is_bit_field(&member) && self.is_aggregate(ty) {
                self.push(self.frame_of(ty, offset, false), item.at)?;
                continue;
            } else {
                self.scalar(ty, offset, member, item.tokens)?;
            }
            break;
        }
        while self.depth > 0 {
            let frame = self.frames[self.depth - 1];
            if frame.braced || frame.cursor < frame.limit {
                break;
            }
            self.pop();
        }
        Ok(())
    }

    /// The slot at the frame's cursor: its type, its offset in the object, and its
    /// member record when it is a structure's or union's.
    fn slot(&self, frame: Frame) -> (TypeId, u64, Option<Member>) {
        if frame.array {
            let size = self.declared(frame.ty).size;
            return (frame.ty, frame.offset + u64::from(frame.cursor) * size, None);
        }
        if matches!(self.declared(frame.ty).kind, TypeKind::Struct | TypeKind::Union) {
            let member = self.members(frame.ty)[frame.cursor as usize];
            return (member.ty, frame.offset + u64::from(member.offset), Some(member));
        }
        (frame.ty, frame.offset, frame.member)
    }

    // ---- the values ----

    /// The string literal at `tokens` into the character array of the frame: the bytes
    /// of its literals, then a terminator where there is room; a string longer than the
    /// array ends with it. The bytes written, terminator included.
    fn string(&mut self, frame: &Frame, tokens: Span) -> Resolved<u32> {
        let mut buffer = [0u8; 64];
        let (mut written, mut at) = (0u32, tokens.start);
        while at < tokens.end {
            // The literal is read in chunks, each into the image as it is read: the
            // spelling is borrowed for the reading alone.
            let mut from = 1;
            loop {
                let (count, next) = expr::string(self.tables.spelling(at), from, &mut buffer)
                    .map_err(|found| self.error(InitErrorKind::String(found), at))?;
                for &byte in &buffer[..count] {
                    if written < frame.limit {
                        self.put(frame.offset + u64::from(written), &[byte], tokens.start)?;
                    }
                    written += 1;
                }
                from = next;
                if count < buffer.len() {
                    break;
                }
            }
            at += 1;
        }
        if written < frame.limit {
            self.put(frame.offset + u64::from(written), &[0], tokens.start)?;
            written += 1;
        }
        Ok(written)
    }

    /// The constant expression at `tokens`, as the slot of type `ty` takes it.
    fn scalar(&mut self, ty: TypeId, offset: u64, member: Option<Member>, tokens: Span) -> Resolved<()> {
        let root = self.parse(tokens)?;
        let declared = self.declared(ty);
        if declared.is_floating() {
            let value = self.floating_value(root).ok_or(self.error(InitErrorKind::InvalidInitializer, tokens.start))?;
            return self.write_floating(declared.kind, offset, value, tokens.start);
        }
        match expr::evaluate(self.tables, root) {
            Ok(value) => self.write_integer(ty, offset, member, value, tokens.start),
            Err(expr::EvalError::NotConstant | expr::EvalError::UnknownName(_)) => {
                if let Some(place) = self.address(root, tokens.start)? {
                    if declared.kind != TypeKind::Pointer || member.is_some_and(|member| member.bit_width != 0) {
                        return Err(self.error(InitErrorKind::InvalidInitializer, tokens.start));
                    }
                    return self.write_place(offset, place, tokens.start);
                }
                // An integer's initializer may be a floating constant, converted.
                match self.floating_value(root) {
                    Some(value) if !member.is_some_and(|member| member.bit_width != 0) => {
                        self.write_integer(ty, offset, member, float_to_integer(value), tokens.start)
                    }
                    _ => Err(self.error(InitErrorKind::InvalidInitializer, tokens.start)),
                }
            }
            Err(found) => Err(self.error(InitErrorKind::NotConstant(found), tokens.start)),
        }
    }

    /// The expression tree of the tokens of `span`, read whole.
    fn parse(&mut self, span: Span) -> Resolved<u32> {
        let mut parser = ExprParser::new(self.tables, span);
        parser.expression().map_err(|found| self.error(InitErrorKind::Expression(found.kind), found.at))
    }

    /// The value of an integer constant expression.
    fn constant(&mut self, span: Span) -> Resolved<Value> {
        let root = self.parse(span)?;
        expr::evaluate(self.tables, root).map_err(|found| self.error(InitErrorKind::NotConstant(found), span.start))
    }

    /// The value of a floating constant expression, as `f64`; [`None`] when the
    /// expression is not one.
    fn floating_value(&mut self, root: u32) -> Option<f64> {
        match self.tables.expr(root) {
            Expr::Float(span) => match expr::floating(self.tables.spelling(span.start))? {
                (value, TypeKind::Float | TypeKind::Double) => Some(value),
                _ => None,
            },
            Expr::Int(span) => Some(expr::integer(self.tables.spelling(span.start))?.value as f64),
            Expr::Char(span) => Some(expr::character(self.tables.spelling(span.start))?.value as f64),
            Expr::Ident(name) => Some(self.tables.constant(name)?.as_i128() as f64),
            Expr::Unary(Unary::Plus, operand) => self.floating_value(operand),
            Expr::Unary(Unary::Minus, operand) => Some(-self.floating_value(operand)?),
            Expr::Binary(op, left, right) => {
                let (a, b) = (self.floating_value(left)?, self.floating_value(right)?);
                match op {
                    Binary::Add => Some(a + b),
                    Binary::Sub => Some(a - b),
                    Binary::Mul => Some(a * b),
                    Binary::Div => Some(a / b),
                    _ => None,
                }
            }
            Expr::Cond(condition, then, otherwise) => {
                let taken = if expr::evaluate(self.tables, condition).ok()?.bits != 0 { then } else { otherwise };
                self.floating_value(taken)
            }
            Expr::Cast(specs, declarator, operand) => {
                let value = self.floating_value(operand)?;
                let kind = named_type(self.tables, specs, declarator).map(|named| self.declared(named).kind)?;
                Some(match kind {
                    TypeKind::Float => f64::from(value as f32),
                    TypeKind::Double => value,
                    kind if (kind as usize) < BASIC_TYPES && Type::BASICS[kind as usize].is_integer() => {
                        float_to_integer_value(value) as f64
                    }
                    _ => return None,
                })
            }
            _ => None,
        }
    }

    /// The address the expression `root` denotes as its value, when it is an address
    /// constant: an array's name or a function's, a string literal, `*p`, `a[i]`, a
    /// member of array type, a cast to a pointer, or an address with an integer added.
    fn address(&mut self, root: u32, at: u32) -> Resolved<Option<Place>> {
        let found = match self.tables.expr(root) {
            Expr::Ident(name) => match self.tables.symbol(name) {
                Some(symbol) if matches!(symbol.kind, SymbolKind::Object | SymbolKind::Function) => {
                    let declared = self.declared(symbol.ty);
                    // An array's name is the address of its first element; a function's
                    // name, the function's.
                    let target = Target::Symbol(if symbol.assembly == NO_NAME { name } else { symbol.assembly });
                    match declared.kind {
                        TypeKind::Array => Some(Place { target, addend: 0, ty: declared.target }),
                        TypeKind::Function => Some(Place { target, addend: 0, ty: symbol.ty }),
                        _ => None,
                    }
                }
                _ => None,
            },
            Expr::Str(span) => Some(self.string_place(span, at)?),
            Expr::Unary(Unary::Address, operand) => self.lvalue(operand, at)?,
            Expr::Unary(Unary::Deref, operand) => self.address(operand, at)?.map(|place| {
                // `*p` is an address when `p` points to an array or a function: then it
                // is `p` itself, pointing at the array's first element or the function.
                let pointed = self.declared(place.ty);
                Place { ty: if pointed.kind == TypeKind::Array { pointed.target } else { place.ty }, ..place }
            }),
            Expr::Index(object, index) => self.indexed(object, index, at)?,
            Expr::Member(object, name, arrow) => {
                let base = if arrow { self.address(object, at)? } else { self.lvalue(object, at)? };
                match base {
                    Some(base) => {
                        // A member's value is an address when the member is an array.
                        self.member_of(base, name, at)?
                            .filter(|(_, ty)| self.declared(*ty).kind == TypeKind::Array)
                            .map(|(offset, ty)| Place {
                                addend: base.addend + i64::from(offset),
                                ty: self.declared(ty).target,
                                ..base
                            })
                    }
                    None => None,
                }
            }
            Expr::Cast(specs, declarator, operand) => match named_type(self.tables, specs, declarator) {
                Some(named) if self.declared(named).kind == TypeKind::Pointer => {
                    // A cast to a pointer type keeps the address, for the type's target.
                    self.address(operand, at)?.map(|place| Place { ty: self.declared(named).target, ..place })
                }
                _ => None,
            },
            Expr::Binary(op, left, right) if matches!(op, Binary::Add | Binary::Sub) => {
                self.displaced(op, left, right, at)?
            }
            _ => None,
        };
        Ok(found)
    }

    /// `a[i]` as an address: `a` pointing to an array, whose element `i` names.
    fn indexed(&mut self, object: u32, index: u32, at: u32) -> Resolved<Option<Place>> {
        let Some(base) = self.address(object, at)? else { return Ok(None) };
        let element = self.declared(base.ty);
        if element.kind != TypeKind::Array {
            return Ok(None);
        }
        let offset = self.index_offset(index, base.ty, at)?;
        Ok(Some(Place { addend: base.addend + offset, ty: element.target, ..base }))
    }

    /// The member `name` of the structure or union the place `base` points to: its
    /// offset from the structure's start, and its type.
    fn member_of(&self, base: Place, name: u64, at: u32) -> Resolved<Option<(u32, TypeId)>> {
        match self.member(base.ty, name) {
            Some((_, offset, ty)) => Ok(Some((offset, ty))),
            None if self.is_aggregate(base.ty) => Err(self.error(InitErrorKind::UnknownMember(name), at)),
            None => Ok(None),
        }
    }

    /// An address with an integer constant added or subtracted: scaled by the size of
    /// what the address points to.
    fn displaced(&mut self, op: Binary, left: u32, right: u32, at: u32) -> Resolved<Option<Place>> {
        let (place, index) = match self.address(left, at)? {
            Some(place) => (place, right),
            None if op == Binary::Add => match self.address(right, at)? {
                Some(place) => (place, left),
                None => return Ok(None),
            },
            None => return Ok(None),
        };
        let size = self.declared(place.ty).size;
        let Some(value) = self.constant_of(index) else { return Ok(None) };
        let delta = value * size * u64::from(op == Binary::Add || size == 0).max(1);
        let delta = if op == Binary::Sub && size != 0 { delta.wrapping_neg() } else { delta };
        Ok(Some(Place { addend: place.addend.wrapping_add(delta as i64), ..place }))
    }

    /// The address of the lvalue `root`, when it names a part of an object of static
    /// storage duration: the operand of a unary `&`.
    fn lvalue(&mut self, root: u32, at: u32) -> Resolved<Option<Place>> {
        let found = match self.tables.expr(root) {
            Expr::Ident(name) => match self.tables.symbol(name) {
                // The operand of `&` names an object or a function.
                Some(symbol) if matches!(symbol.kind, SymbolKind::Object | SymbolKind::Function) => {
                    let target = Target::Symbol(if symbol.assembly == NO_NAME { name } else { symbol.assembly });
                    Some(Place { target, addend: 0, ty: symbol.ty })
                }
                _ => None,
            },
            Expr::Member(object, name, arrow) => {
                let base = if arrow { self.address(object, at)? } else { self.lvalue(object, at)? };
                match base {
                    Some(base) => self.member_of(base, name, at)?.map(|(offset, ty)| Place {
                        addend: base.addend + i64::from(offset),
                        ty,
                        ..base
                    }),
                    None => None,
                }
            }
            Expr::Index(object, index) => {
                let base = self.address(object, at)?;
                match base {
                    // `&a[i]`: the element's address, as `a[i]` names an object of the
                    // element type whether or not that is an array.
                    Some(base) => Some(Place {
                        addend: base.addend + self.index_offset(index, base.ty, at)?,
                        ty: base.ty,
                        ..base
                    }),
                    None => None,
                }
            }
            Expr::Unary(Unary::Deref, operand) => self.address(operand, at)?,
            _ => None,
        };
        Ok(found)
    }

    /// The bytes the constant index `index` adds to an address pointing to objects of
    /// type `element`.
    fn index_offset(&mut self, index: u32, element: TypeId, at: u32) -> Resolved<i64> {
        let value =
            self.constant_of(index).ok_or(self.error(InitErrorKind::NotConstant(expr::EvalError::NotConstant), at))?;
        let size = self.declared(element).size;
        Ok((value as i128 * i128::from(size as i64)) as i64)
    }

    /// The value of an integer constant expression node.
    fn constant_of(&mut self, root: u32) -> Option<u64> {
        expr::evaluate(self.tables, root).ok().map(|value| value.as_i128() as u64)
    }

    /// The place of the string literal `span`: a string of the data, which the literal
    /// fills.
    fn string_place(&mut self, span: Span, at: u32) -> Resolved<Place> {
        let index = match self.data.as_deref_mut() {
            Some(data) => data.add_string().ok_or(self.error(InitErrorKind::OutOfStorage, at))?,
            None => NO_STRING,
        };
        let mut buffer = [0u8; 64];
        let mut literal = span.start;
        while literal < span.end {
            let mut from = 1;
            loop {
                let (count, next) = expr::string(self.tables.spelling(literal), from, &mut buffer)
                    .map_err(|found| self.error(InitErrorKind::String(found), at))?;
                if let Some(data) = self.data.as_deref_mut() {
                    data.string_bytes(index, &buffer[..count]);
                }
                from = next;
                if count < buffer.len() {
                    break;
                }
            }
            literal += 1;
        }
        if let Some(data) = self.data.as_deref_mut() {
            data.string_bytes(index, &[0]);
        }
        Ok(Place { target: Target::String(index), addend: 0, ty: TypeKind::Char as TypeId })
    }

    // ---- the writes ----

    /// The integer `value` into the scalar of type `ty` at `offset`, or into the
    /// bit-field `member`: the value's low bytes, a `_Bool` as zero or one.
    fn write_integer(
        &mut self,
        ty: TypeId,
        offset: u64,
        member: Option<Member>,
        value: Value,
        at: u32,
    ) -> Resolved<()> {
        let declared = self.declared(ty);
        let bits = if declared.kind == TypeKind::Bool { i128::from(value.bits != 0) } else { value.as_i128() };
        if let Some(member) = member.filter(|member| member.bit_width != 0) {
            return self.write_bits(offset, u32::from(member.bit_offset), u32::from(member.bit_width), bits as u64, at);
        }
        let bytes = (bits as u128).to_le_bytes();
        let size = (declared.size.min(16)) as usize;
        self.put(offset, &bytes[..size], at)
    }

    /// The floating `value` into the scalar of kind `kind` at `offset`.
    fn write_floating(&mut self, kind: TypeKind, offset: u64, value: f64, at: u32) -> Resolved<()> {
        match kind {
            TypeKind::Float => self.put(offset, &(value as f32).to_bits().to_le_bytes(), at),
            TypeKind::Double => self.put(offset, &value.to_bits().to_le_bytes(), at),
            _ => Err(self.error(InitErrorKind::Unsupported("a long double initializer"), at)),
        }
    }

    /// The bits of `value` into the bit-field at `bit_offset` bits into the byte at
    /// `offset`, `width` bits wide, the bits around it kept.
    fn write_bits(&mut self, offset: u64, bit_offset: u32, width: u32, value: u64, at: u32) -> Resolved<()> {
        if self.beyond(offset, 1) {
            return Err(self.error(InitErrorKind::ExcessInitializer, at));
        }
        let Some(image) = self.image.as_deref_mut() else { return Ok(()) };
        let mut bit = offset * 8 + u64::from(bit_offset);
        let mut remaining = width;
        let mut value = value;
        while remaining > 0 {
            let byte = (bit / 8) as usize;
            let within = (bit % 8) as u32;
            let Some(image) = image.get_mut(byte) else {
                return Err(self.error(InitErrorKind::ExcessInitializer, at));
            };
            let take = remaining.min(8 - within);
            let mask = u8::MAX >> (8 - take);
            *image = (*image & !(mask << within)) | (((value as u8) & mask) << within);
            value >>= take;
            bit += u64::from(take);
            remaining -= take;
        }
        Ok(())
    }

    /// The address `place` into the pointer at `offset`: a relocation, the image's word
    /// left zero.
    fn write_place(&mut self, offset: u64, place: Place, at: u32) -> Resolved<()> {
        self.put(offset, &[0; 8], at)?;
        if let Some(data) = self.data.as_deref_mut() {
            data.add_relocation(offset, place.target, place.addend)
                .ok_or(self.error(InitErrorKind::OutOfStorage, at))?;
        }
        Ok(())
    }

    /// Whether the `len` bytes at `offset` lie beyond the object: past its size, where
    /// the initializer names one.
    fn beyond(&self, offset: u64, len: u64) -> bool {
        self.limit != 0 && offset.checked_add(len).is_none_or(|end| end > self.limit)
    }

    /// The bytes into the image at `offset`: beyond the object is an error.
    fn put(&mut self, offset: u64, bytes: &[u8], at: u32) -> Resolved<()> {
        let too_far = InitError { kind: InitErrorKind::ExcessInitializer, at };
        if self.beyond(offset, bytes.len() as u64) {
            return Err(too_far);
        }
        let Some(image) = self.image.as_deref_mut() else { return Ok(()) };
        let end = offset.checked_add(bytes.len() as u64).and_then(|end| usize::try_from(end).ok()).ok_or(too_far)?;
        let start = usize::try_from(offset).map_err(|_| too_far)?;
        let Some(room) = image.get_mut(start..end) else {
            return Err(too_far);
        };
        room.copy_from_slice(bytes);
        Ok(())
    }
}

/// Whether the member record is a bit-field's.
fn is_bit_field(member: &Option<Member>) -> bool {
    member.is_some_and(|member| member.bit_width != 0)
}

/// A floating constant converted to an integer, as the conversion gives it on x86-64:
/// toward zero, and the least representable value when the constant is out of range.
fn float_to_integer_value(value: f64) -> i64 {
    if value.is_nan() || value < i64::MIN as f64 || value >= -(i64::MIN as f64) { i64::MIN } else { value as i64 }
}

/// A floating constant as the integer value of its conversion.
fn float_to_integer(value: f64) -> Value {
    Value { bits: float_to_integer_value(value) as u64, kind: crate::expr::LONG }
}
