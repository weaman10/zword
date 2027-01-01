//! The arguments that the code of an ARM64 or x86-64 function shows for certain.
//!
//! A call hands on what its function received by leaving the register alone.
//! Only the callee then shows that there is an argument, and one that it does
//! not have would stand in the header of every function that calls it. So this
//! says less than `BodyReads`. A register is no argument here where
//!
//! - the body stores it, or one in front of it, in its own frame. A function
//!   with a variable argument list does that for `va_arg`, also with a single
//!   register (`open`, `fcntl`), and code that is not optimized does it with
//!   every argument, while it copies registers that hold nothing. Neither
//!   computes with the register first, as a function does that only keeps an
//!   argument there over a call ([`before_use`]);
//! - the body stores all of them anywhere: it saves the state of the caller;
//! - it, or one in front of it, reaches a system call as received. What a system
//!   call takes depends on its number, and the lift lists all it can take;
//! - a call has a number directly in front of it. That can be the tag of a
//!   value in two registers whose second one holds nothing, as in Rust's
//!   `handle_error(CapacityOverflow)`;
//! - it is handed on, and the body never uses one in front of it. The tag can
//!   also be a parameter that the function moves to its place: with `mov x2, x1;
//!   mov x1, x0; bl f` it has two parameters, and X3 holds nothing. Only the
//!   first register is often not used, as an object that has no contents;
//! - it stands behind one that has no use, and the body reads it only where paths
//!   join. That can be a variable without a first value.

use std::cell::OnceCell;

use smallvec::{SmallVec, smallvec};

use super::callee_reads::{BodyReads, gives_the_same};
use super::calls::{argument_registers, stack_pointer, unnamed_may_change};
use super::condense_demand::low_fill;
use super::hir::{ArgLoc, Function, IntrinsicDef, Op, Target, Terminator, ValueId, VarId};
use super::stack_arguments::deep_stack_offset;
use crate::ir::{Aarch64SystemOp, BinaryOp, CallConvention, Effect, X86SystemOp};

/// Constants from here on can be addresses.
const FIRST_ADDRESS: u128 = 0x1000;
const END_OF_ADDRESSES: u128 = 1 << 48;

/// Values looked at for what one value holds.
const MAX_JOINED: usize = 64;

/// Registers as masks over [`argument_registers`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Shown {
    /// Those the body reads, or moves for a call.
    pub(super) read: u32,
    /// Those it hands on as it received them, by the function they go to.
    pub(super) handed: Vec<(u64, u32)>,
}

/// What a call or jump finds in one argument register.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Holds {
    /// What the function received in it.
    Received,
    Number,
    Other,
}

/// Whether a value is, on one path at least, a constant that is no address.
pub(super) fn is_number(function: &Function, value: ValueId) -> bool {
    fn look(function: &Function, value: ValueId, depth: u8) -> bool {
        let Some(depth) = depth.checked_sub(1) else {
            return false;
        };
        match &function.value(value).op {
            Op::Const(constant) => {
                function.value(value).bits <= 32
                    || !(FIRST_ADDRESS..END_OF_ADDRESSES).contains(&constant.get())
            }
            Op::Ext { v, .. } | Op::Extract { v, .. } => look(function, *v, depth),
            Op::Select { t, f, .. } => [t, f].iter().any(|&&v| look(function, v, depth)),
            Op::Phi { inputs, .. } => inputs.iter().any(|&(_, v)| look(function, v, depth)),
            _ => false,
        }
    }
    look(function, value, 4)
}

fn calls_the_system(effect: &Effect) -> bool {
    use Aarch64SystemOp::{HypervisorCall, SecureMonitorCall, SupervisorCall};
    matches!(
        effect,
        Effect::Aarch64System {
            op: SupervisorCall | HypervisorCall | SecureMonitorCall,
            ..
        } | Effect::X86System {
            op: X86SystemOp::Syscall,
            ..
        }
    )
}

/// The registers whose received value the function does something with other than
/// to leave it there for a call, as a mask over `vars`.
pub(super) fn uses_received(function: &Function, vars: &[Option<VarId>]) -> u32 {
    let mut used = 0u32;
    // `there`: the register in which a call finds it.
    let mut mark = |value: ValueId, there: Option<VarId>| {
        if let Op::LiveIn(var) = function.value(value).op
            && there != Some(var)
            && let Some(index) = vars.iter().position(|&known| known == Some(var))
        {
            used |= 1 << index;
        }
    };
    for block in &function.blocks {
        for &id in &block.body {
            match &function.value(id).op {
                Op::Call(site) => {
                    if let Target::Indirect { value } = site.target {
                        mark(value, None);
                    }
                    for arg in site.args.iter() {
                        let ArgLoc::Register(var) = arg.loc;
                        mark(arg.value, Some(var));
                    }
                }
                op => op.for_each_operand(|value| mark(value, None)),
            }
        }
        if let Terminator::Branch { cond: value, .. } | Terminator::Switch { sel: value, .. } =
            &block.term
        {
            mark(*value, None);
        }
    }
    used
}

/// Whether a store of an argument register in the frame, `offset` bytes from the
/// stack pointer at the entry, says that the register may not be an argument. A
/// System V function with a variable argument list asks AL, so it is known; one of
/// Microsoft x64 stores the registers in the home space above the return address.
fn may_be_for_va_arg(convention: CallConvention, offset: i64, reads: &BodyReads) -> bool {
    match convention {
        CallConvention::SysvAmd64 => reads.variadic,
        CallConvention::MicrosoftX64 => offset >= 0,
        _ => true,
    }
}

/// Whether a number in front of an argument register can be the tag of a value
/// whose second register holds nothing. Tags count from zero, or take a value that
/// the payload cannot have. In x86-64 code -1 and its neighbours are no tag.
pub(super) fn can_be_tag(function: &Function, value: ValueId, convention: CallConvention) -> bool {
    let plain = match function.value(value).op {
        Op::Ext { v, .. } => v,
        _ => value,
    };
    let bits = function.value(plain).bits;
    let negative = match &function.value(plain).op {
        Op::Const(constant) => {
            let all = [32, 64].contains(&bits).then(|| u128::MAX >> (128 - bits));
            all.is_some_and(|all| all - (constant.get() & all) < 128)
        }
        _ => false,
    };
    is_number(function, value) && (convention == CallConvention::Aapcs64 || !negative)
}

/// The registers of `vars` of whose received value something uses a bit. An x86-64
/// instruction that writes the low part of a register (`setne r8b`) names the rest
/// of it as well, and `xor r9d, r9d` all of it. Neither is a use, and neither is a
/// flag that nothing looks at, or a place in the frame that nothing uses.
fn needed(function: &Function, vars: &[Option<VarId>], sp: Option<VarId>) -> u32 {
    let all = |bits: u16| u128::MAX >> (128 - u32::from(bits.clamp(1, 128)));
    let mut wanted = vec![0u128; function.values.len()];
    let mut work: Vec<ValueId> = Vec::new();
    let mut ask = |id: ValueId, bits: u128, work: &mut Vec<ValueId>| {
        let more = bits & all(function.value(id).bits) & !wanted[id as usize];
        if more != 0 {
            wanted[id as usize] |= more;
            work.push(id);
        }
        wanted[id as usize]
    };
    let in_frame = |addr: ValueId| sp.and_then(|sp| deep_stack_offset(function, addr, sp));
    let body = || function.blocks.iter().flat_map(|block| &block.body);
    // `push rdx` can just make room, and code that is not optimized also puts away
    // what holds nothing. Of use is what the body takes back and uses.
    let kept: Vec<(i64, i64, ValueId)> = body()
        .filter_map(|&id| match function.value(id).op {
            Op::Store { addr, v, .. } => {
                let at = in_frame(addr)?;
                Some((at, at + i64::from(function.value(v).bits / 8), v))
            }
            _ => None,
        })
        .collect();
    for &id in body() {
        match &function.value(id).op {
            Op::Store { addr, .. } | Op::Load { addr, .. } if in_frame(*addr).is_some() => {}
            Op::Call(site) => {
                if let Target::Indirect { value } = site.target {
                    ask(value, u128::MAX, &mut work);
                }
                for arg in site.args.iter() {
                    let ArgLoc::Register(var) = arg.loc;
                    for value in put_there(function, arg.value, var) {
                        ask(value, u128::MAX, &mut work);
                    }
                }
            }
            op if !only_computes(op) => op.for_each_operand(|value| {
                ask(value, u128::MAX, &mut work);
            }),
            _ => {}
        }
    }
    for block in &function.blocks {
        let (read, values) = match &block.term {
            Terminator::Branch { cond, .. } => (Some(*cond), None),
            Terminator::Switch { sel, .. } => (Some(*sel), None),
            Terminator::IndirectJump { target, values, .. } => (Some(*target), Some(values)),
            Terminator::Unrecovered { values, .. } | Terminator::Return { values, .. } => {
                (None, Some(values))
            }
            _ => (None, None),
        };
        if let Some(read) = read {
            ask(read, u128::MAX, &mut work);
        }
        for &(loc, value) in values.into_iter().flatten() {
            for value in put_there(function, value, loc.var()) {
                // `pop rax` in front of the end can just take the room back.
                if matches!(function.value(value).op, Op::Load { addr, .. } if in_frame(addr).is_some())
                {
                    continue;
                }
                ask(value, u128::MAX, &mut work);
            }
        }
    }
    let mut needed = 0u32;
    while let Some(id) = work.pop() {
        let value = function.value(id);
        let bits = ask(id, 0, &mut work);
        let constant = |id: ValueId| match &function.value(id).op {
            Op::Const(constant) => Some(constant.get()),
            _ => None,
        };
        match &value.op {
            Op::LiveIn(var) => {
                let index = vars.iter().position(|&known| known == Some(*var));
                needed |= index.map_or(0, |index| 1 << index);
            }
            Op::Phi { inputs, .. } => {
                for &(_, input) in inputs.iter() {
                    ask(input, bits, &mut work);
                }
            }
            Op::Insert { lo, into, v } => {
                let part = all(function.value(*v).bits) << lo;
                ask(*into, bits & !part, &mut work);
                ask(*v, (bits & part) >> lo, &mut work);
            }
            Op::Extract { lo, v } => {
                ask(*v, bits << lo, &mut work);
            }
            Op::Ext { signed, v } => {
                let part = all(function.value(*v).bits);
                let sign = *signed && bits & !part != 0;
                let sign = if sign { part ^ part >> 1 } else { 0 };
                ask(*v, bits & part | sign, &mut work);
            }
            Op::Bin(op, a, b) | Op::Flags { op, a, b, .. }
                if gives_the_same(function, *op, *a, *b) => {}
            // The flags of `and edx, 0xf` are those of its result.
            Op::Bin(BinaryOp::And, a, b)
            | Op::Flags {
                op: BinaryOp::And,
                a,
                b,
                prev: None,
                ..
            } => {
                let bits = if matches!(value.op, Op::Bin(..)) {
                    bits
                } else {
                    u128::MAX
                };
                ask(*a, bits & constant(*b).unwrap_or(u128::MAX), &mut work);
                ask(*b, bits & constant(*a).unwrap_or(u128::MAX), &mut work);
            }
            Op::Bin(BinaryOp::Add | BinaryOp::Subtract | BinaryOp::Multiply, a, b) => {
                ask(*a, low_fill(bits), &mut work);
                ask(*b, low_fill(bits), &mut work);
            }
            Op::Bin(BinaryOp::Or | BinaryOp::Xor, a, b) => {
                ask(*a, bits, &mut work);
                ask(*b, bits, &mut work);
            }
            Op::Load { addr, .. } if let Some(at) = in_frame(*addr) => {
                let end = at + i64::from(value.bits / 8);
                for &(from, _, v) in kept.iter().filter(|kept| kept.0 < end && at < kept.1) {
                    // A later part of the slot is one of the value.
                    let skipped = (at - from).clamp(0, 15) * 8;
                    let bits = if from > at {
                        u128::MAX
                    } else {
                        bits << skipped
                    };
                    ask(v, bits, &mut work);
                }
            }
            op if only_computes(op) => op.for_each_operand(|value| {
                ask(value, u128::MAX, &mut work);
            }),
            // Asked for above, whether or not something uses the result.
            _ => {}
        }
    }
    needed
}

/// The values that the function put in the register `var`, of which a call or a
/// jump finds `value` there. What the function received in the register is none of
/// them, and of a byte or a flag written to its low part only that is.
fn put_there(function: &Function, value: ValueId, var: VarId) -> SmallVec<[ValueId; 8]> {
    let mut seen: SmallVec<[ValueId; 8]> = smallvec![value];
    let mut next = 0;
    while let Some(&value) = seen.get(next) {
        next += 1;
        let mut look = |value: ValueId| {
            if !seen.contains(&value) {
                seen.push(value);
            }
        };
        match &function.value(value).op {
            Op::Phi { inputs, .. } => inputs.iter().for_each(|&(_, input)| look(input)),
            Op::Insert { v, .. } => look(*v),
            _ => {}
        }
        if seen.len() > MAX_JOINED {
            break;
        }
    }
    seen.retain(|value| match &function.value(*value).op {
        Op::LiveIn(from) => *from != var,
        Op::Phi { .. } | Op::Insert { .. } => false,
        _ => true,
    });
    seen
}

/// Whether an operation does nothing but give its value.
fn only_computes(op: &Op) -> bool {
    matches!(
        op,
        Op::Const(_)
            | Op::LiveIn(_)
            | Op::Phi { .. }
            | Op::Unknown { .. }
            | Op::Bin(..)
            | Op::Not(_)
            | Op::Neg(_)
            | Op::Ext { .. }
            | Op::Extract { .. }
            | Op::Insert { .. }
            | Op::Flags { .. }
            | Op::FlagBit { .. }
            | Op::Cond { .. }
            | Op::Cmp { .. }
            | Op::FloatCmp { .. }
            | Op::Select { .. }
    )
}

/// What a move from another register copies: `mov x20, x2` is an OR with zero.
fn moved(function: &Function, op: &Op) -> Option<ValueId> {
    let zero = |value: ValueId| matches!(&function.value(value).op, Op::Const(c) if c.get() == 0);
    match *op {
        Op::Bin(BinaryOp::Or, none, value) if zero(none) => Some(value),
        Op::Bin(BinaryOp::Or, value, none) if zero(none) => Some(value),
        _ => None,
    }
}

/// Whether a value is what the function received in `var`, on every path, also
/// where it was put away in another register in between.
fn is_received(function: &Function, value: ValueId, var: VarId) -> bool {
    let mut seen: SmallVec<[ValueId; 8]> = smallvec![value];
    let mut next = 0;
    while let Some(&value) = seen.get(next) {
        next += 1;
        let mut look = |value: ValueId| {
            if !seen.contains(&value) {
                seen.push(value);
            }
        };
        match &function.value(value).op {
            Op::LiveIn(from) if *from == var => {}
            Op::Phi { inputs, .. } => inputs.iter().for_each(|&(_, input)| look(input)),
            Op::Extract { v, .. } | Op::Ext { v, .. } => look(*v),
            op => match moved(function, op) {
                Some(value) => look(value),
                None => return false,
            },
        }
        if seen.len() > MAX_JOINED {
            return false;
        }
    }
    true
}

/// Whether an operation computes with what the function received in `var`, or
/// takes it as an address. To move or store it is no use.
fn computes_with(function: &Function, op: &Op, var: VarId) -> bool {
    match op {
        Op::Store { addr, .. } => is_received(function, *addr, var),
        Op::Phi { .. }
        | Op::Select { .. }
        | Op::Extract { .. }
        | Op::Ext { .. }
        | Op::Insert { .. }
        | Op::Call(_)
        | Op::Intrinsic { .. } => false,
        op if moved(function, op).is_some() => false,
        op => {
            let mut used = false;
            op.for_each_operand(|value| used = used || is_received(function, value, var));
            used
        }
    }
}

/// The blocks that control can reach before a block in front of them has computed
/// with what the function received in `var`.
fn before_use(function: &Function, var: VarId) -> Vec<bool> {
    let mut reached = vec![false; function.blocks.len()];
    let mut waiting = vec![0];
    while let Some(at) = waiting.pop() {
        let at = at as usize;
        if std::mem::replace(&mut reached[at], true) {
            continue;
        }
        let block = &function.blocks[at];
        let mut ops = block.body.iter().map(|&id| &function.value(id).op);
        if !ops.any(|op| computes_with(function, op, var)) {
            waiting.extend(block.term.successors());
        }
    }
    reached
}

/// What the body of `function` shows, whose reads are `reads`.
pub(super) fn of_body(
    function: &Function,
    convention: CallConvention,
    tail_jumps: &[u64],
    reads: &BodyReads,
) -> Shown {
    let registers = argument_registers(convention);
    let named = |root: &str| {
        (0..function.vars.len())
            .filter_map(|index| VarId::try_from(index).ok())
            .find(|&var| function.var_is(var, root))
    };
    let vars: Vec<Option<VarId>> = registers.iter().map(|root| named(root)).collect();
    // The registers of which a value holds, on one path at least, what the
    // function received. All of them where that takes too many steps.
    let received = |value: ValueId| {
        let (mut seen, mut work, mut mask) = (vec![value], vec![value], 0u32);
        while let Some(value) = work.pop() {
            let mut look = |value: ValueId| {
                if !seen.contains(&value) {
                    seen.push(value);
                    work.push(value);
                }
            };
            match &function.value(value).op {
                Op::LiveIn(var) => {
                    let index = vars.iter().position(|&known| known == Some(*var));
                    mask |= index.map_or(0, |index| 1 << index);
                }
                Op::Phi { inputs, .. } => inputs.iter().for_each(|&(_, input)| look(input)),
                Op::Extract { v, .. } | Op::Ext { v, .. } => look(*v),
                Op::Insert { into, v, .. } => {
                    look(*into);
                    look(*v);
                }
                _ => {}
            }
            if seen.len() > MAX_JOINED {
                return (1u32 << registers.len()) - 1;
            }
        }
        mask
    };
    let first = |mask: u32| mask.trailing_zeros() as usize;
    let sp = stack_pointer(convention).and_then(named);
    let (mut end, mut stored) = (registers.len(), 0u32);
    let early: [OnceCell<Vec<bool>>; 8] = Default::default();
    let kept_first = |index: usize, block: usize| {
        let blocks = || vars[index].map(|var| before_use(function, var));
        early[index]
            .get_or_init(|| blocks().unwrap_or_default())
            .get(block)
            != Some(&false)
    };
    let body = function.blocks.iter().flat_map(|block| &block.body);
    let places = (function.blocks.iter().enumerate())
        .flat_map(|(at, block)| block.body.iter().map(move |&id| (at, id)));
    for (block, id) in places {
        if let Op::Store { addr, v, .. } = function.value(id).op {
            let held = received(v);
            stored |= held;
            let offset = sp.and_then(|sp| deep_stack_offset(function, addr, sp));
            if offset.is_some_and(|offset| may_be_for_va_arg(convention, offset, reads)) {
                let kept = (0..end).find(|&at| held >> at & 1 != 0 && kept_first(at, block));
                end = kept.unwrap_or(end);
            }
        }
        if let Op::Intrinsic { name, args } = &function.value(id).op
            && let Some(IntrinsicDef::Effect { effect, .. }) =
                function.intrinsics.get(*name as usize)
            && calls_the_system(effect)
        {
            end = args
                .iter()
                .fold(end, |end, &arg| end.min(first(received(arg))));
        }
    }
    if stored == (1 << registers.len()) - 1 {
        end = 0;
    }
    let mut read = reads.taken & !reads.rest | reads.moved;
    if convention != CallConvention::Aapcs64 {
        read &= needed(function, &vars, sp);
    }
    let mut shown = Shown {
        read: read & ((1u32 << end) - 1),
        handed: Vec::new(),
    };
    let uses: OnceCell<u32> = OnceCell::new();
    let used =
        |index: usize| *uses.get_or_init(|| uses_received(function, &vars)) >> index & 1 != 0;
    let mut hand = |to: u64, holds: &dyn Fn(usize) -> Holds| {
        let mut mask = 0u32;
        for index in 0..end {
            // Only the first register may be one that the body does not use.
            let front = index.wrapping_sub(1);
            let gap = index > 1 && (read | mask) >> front & 1 == 0 && !used(front);
            if index > 0 && holds(front) == Holds::Number || gap {
                break;
            }
            mask |= u32::from(holds(index) == Holds::Received) << index;
        }
        if mask != 0 {
            shown.handed.push((to, mask));
        }
    };
    let of_value = |index: usize, value: ValueId| match function.value(value).op {
        Op::LiveIn(var) if vars[index] == Some(var) => Holds::Received,
        _ if can_be_tag(function, value, convention) => Holds::Number,
        _ => Holds::Other,
    };
    for &id in body {
        if let Op::Call(site) = &function.value(id).op
            && let Target::Direct { address } = site.target
            && site.convention == Some(convention)
        {
            hand(address, &|index| {
                let of = |var| (site.args.iter()).find(|arg| arg.loc == ArgLoc::Register(var));
                let arg = vars[index].and_then(of);
                arg.map_or(Holds::Other, |arg| of_value(index, arg.value))
            });
        }
    }
    for (at, block) in function.blocks.iter().enumerate() {
        let Terminator::Unrecovered {
            target: Some(destination),
            targets,
            values,
        } = &block.term
        else {
            continue;
        };
        let jump = block
            .insn_count
            .checked_sub(1)
            .and_then(|last| function.insns.get((block.first_insn + last) as usize));
        if !targets.is_empty() || !jump.is_some_and(|jump| tail_jumps.contains(&jump.address)) {
            continue;
        }
        let kept = !unnamed_may_change(function, at);
        hand(*destination, &|index| match vars[index] {
            // The body never names it.
            None if kept => Holds::Received,
            None => Holds::Other,
            Some(var) => (values.iter())
                .find(|(loc, _)| loc.var() == var)
                .map_or(Holds::Other, |&(_, value)| of_value(index, value)),
        });
    }
    // Behind a register that has no use, one that is read only where paths join
    // can be a variable that had no first value.
    let kept = (shown.handed.iter()).fold(read, |kept, &(_, mask)| kept | mask);
    let gap = (1..end).find(|&index| kept >> index & 1 == 0);
    for index in gap.unwrap_or(end)..end {
        if shown.read >> index & 1 != 0 && !used(index) {
            shown.read &= !(1 << index);
        }
    }
    shown
}
