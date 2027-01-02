//! Indexed frame addresses, with their constant part at the frame address (0.2.7).
//!
//! `mov [rbp + rax - 0x80], cl` adds the index to RBP first, so the address is
//! `(rsp - 8 + i) - 0x80`. Which object it is in shows `rsp - 0x88 + i`: `rsp - 8`, the
//! saved RBP, has nothing to do with it. A layer that looks at the frame addresses
//! inside a stack buffer did not see the first form, declared the buffer apart, and the
//! text then wrote one memory and read another. Both are the same sum.

use super::calls::entry_stack_offset;
use super::hir::{Function, Op, Value, ValueId, VarId};
use crate::ir::BinaryOp;
use crate::ssa::Variable;

/// Indexes of one address, `frame + i + j * 8 + constant`.
const MAX_INDEXES: usize = 4;

/// Operations looked at behind one index.
const MAX_DEPTH: usize = 6;

/// Moves the constants; whether there was one.
pub(super) fn run(function: &mut Function) -> bool {
    let root = function
        .vars
        .iter()
        .position(|var| matches!(&var.variable, Variable::Register { root } if root == "rsp"));
    let Some(sp) = root.and_then(|root| VarId::try_from(root).ok()) else {
        return false;
    };
    let mut changed = false;
    for block in 0..function.blocks.len() {
        let mut position = 0;
        while position < function.blocks[block].body.len() {
            let id = function.blocks[block].body[position];
            if let Some((sum, constant)) = stepped(function, id)
                && let Some(address) = frame_part(function, sum, sp, MAX_INDEXES)
                && entry_stack_offset(function, sum, sp).is_none()
                && let Some(offset) = address.offset.checked_add(constant)
            {
                let mut made = Vec::new();
                let value = function.value(id).clone();
                let mut push = |function: &mut Function, op: Op| {
                    let new = function.values.len() as ValueId;
                    let leaf = op.is_leaf();
                    function.values.push(Value {
                        op,
                        uses: 0,
                        ..value.clone()
                    });
                    if !leaf {
                        made.push(new);
                    }
                    new
                };
                let constant = push(function, Op::constant(u128::from(offset as u64)));
                let mut at = push(function, Op::Bin(BinaryOp::Add, address.pointer, constant));
                let last = address.indexes.len() - 1;
                for (order, &index) in address.indexes.iter().rev().enumerate() {
                    let op = Op::Bin(BinaryOp::Add, at, index);
                    if order == last {
                        function.values[id as usize].op = op;
                    } else {
                        at = push(function, op);
                    }
                }
                let count = made.len();
                function.blocks[block].body.splice(position..position, made);
                position += count;
                changed = true;
            }
            position += 1;
        }
    }
    if changed {
        function.recount();
    }
    changed
}

/// The value `id` adds a constant to, and the constant.
pub(super) fn stepped(function: &Function, id: ValueId) -> Option<(ValueId, i64)> {
    let value = function.value(id);
    if value.bits != 64 {
        return None;
    }
    let constant = |id: ValueId| match function.value(id).op {
        Op::Const(constant) => Some(constant.get() as u64 as i64),
        _ => None,
    };
    match value.op {
        Op::Bin(BinaryOp::Add, a, b) => match (constant(a), constant(b)) {
            (None, Some(step)) => Some((a, step)),
            (Some(step), None) => Some((b, step)),
            _ => None,
        },
        Op::Bin(BinaryOp::Subtract, a, b) => Some((a, constant(b)?.checked_neg()?)),
        _ => None,
    }
}

struct FrameSum {
    /// The entry stack pointer.
    pointer: ValueId,
    offset: i64,
    /// What is added to the frame address, the last one first.
    indexes: smallvec::SmallVec<[ValueId; MAX_INDEXES]>,
}

/// `id` as a frame address and up to `room` indexes.
fn frame_part(function: &Function, id: ValueId, sp: VarId, room: usize) -> Option<FrameSum> {
    if let Some(offset) = entry_stack_offset(function, id, sp) {
        let is_pointer =
            |id: &ValueId| matches!(function.value(*id).op, Op::LiveIn(var) if var == sp);
        let pointer = match function.value(id).op {
            Op::Bin(_, a, b) => [a, b].into_iter().find(is_pointer)?,
            _ => id,
        };
        return Some(FrameSum {
            pointer,
            offset,
            indexes: smallvec::SmallVec::new(),
        });
    }
    let Op::Bin(BinaryOp::Add, a, b) = function.value(id).op else {
        return None;
    };
    let room = room.checked_sub(1)?;
    if function.value(id).bits != 64 {
        return None;
    }
    let (mut sum, index) = match frame_part(function, a, sp, room) {
        Some(sum) => (sum, b),
        None => (frame_part(function, b, sp, room)?, a),
    };
    sum.indexes.insert(0, index);
    Some(sum)
}

/// The most `id` can be, where its operations show it.
pub(super) fn largest(function: &Function, id: ValueId) -> Option<u128> {
    largest_within(function, id, MAX_DEPTH)
}

fn largest_within(function: &Function, id: ValueId, depth: usize) -> Option<u128> {
    let value = function.value(id);
    let all = (1..64)
        .contains(&value.bits)
        .then(|| (1_u128 << value.bits) - 1);
    let Some(depth) = depth.checked_sub(1) else {
        return all;
    };
    let of = |id: ValueId| largest_within(function, id, depth);
    let known = match value.op {
        Op::Const(constant) => Some(constant.get()),
        Op::Ext { signed: false, v } => of(v),
        Op::Bin(BinaryOp::And, a, b) => match (of(a), of(b)) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        },
        Op::Bin(BinaryOp::Add, a, b) => of(a).and_then(|a| a.checked_add(of(b)?)),
        Op::Bin(BinaryOp::Multiply, a, b) => of(a).and_then(|a| a.checked_mul(of(b)?)),
        Op::Bin(BinaryOp::ShiftLeft, a, b) => match function.value(b).op {
            Op::Const(by) if by.get() < 8 => of(a).filter(|&a| a < 1 << 64).map(|a| a << by.get()),
            _ => None,
        },
        _ => None,
    };
    // A result of more bits than the value has wraps.
    match (known, all) {
        (Some(known), Some(all)) => Some(known.min(all)),
        (Some(known), None) => Some(known).filter(|&known| known < 1 << 64),
        (None, all) => all,
    }
}

#[cfg(test)]
#[path = "frame_index_tests.rs"]
mod tests;
