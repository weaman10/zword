//! Branches whose answer an earlier branch on every way to them gave (0.2.7).
//!
//! `for (i = 0; i < n; i++) return g(x); return p[4];` tests `n` in front of the
//! loop and, where a compiler stops early, again behind it. One side of the second
//! test never runs. It matters where it goes to the return of the result: the
//! return register is not set on that side, or holds a byte of the test, so the return
//! seemed to have a value on some paths alone, or a narrow one, and the text lost it,
//! cut it or called it doubtful.
//!
//! Only a function with such a return is looked at. What never runs is removed by
//! constant propagation, as behind any branch on a constant.

use super::hir::{BlockId, Function, Op, RetLoc, Terminator, Value, ValueId, VarId};
use super::rules::negate;

/// Branches looked at in front of one.
const MAX_ABOVE: usize = 64;

/// Values looked at behind one return.
const MAX_VALUES: usize = 4096;

/// Rounds of both steps: a side that is gone can leave one way to the next test.
const MAX_ROUNDS: usize = 4;

/// Settles such branches, each round with `simplify` behind it, which answers
/// whether another may follow.
pub(super) fn run(function: &mut Function, mut simplify: impl FnMut(&mut Function) -> bool) {
    let open = function.blocks.iter().any(|block| {
        let Terminator::Return { values, .. } = &block.term else {
            return false;
        };
        values.iter().any(|&(loc, value)| {
            matches!(loc, RetLoc::Integer(var)
                if function.var_is(var, "rax") && has_leftover(function, var, value))
        })
    });
    for _ in 0..MAX_ROUNDS {
        if !open || !settle(function) || !simplify(function) {
            break;
        }
    }
}

/// Makes the condition of each such branch a constant; whether there was one.
fn settle(function: &mut Function) -> bool {
    let known: Vec<(usize, bool)> = (0..function.blocks.len())
        .filter_map(|block| Some((block, answer(function, block)?)))
        .collect();
    for &(block, holds) in &known {
        let Terminator::Branch { cond, .. } = function.blocks[block].term else {
            continue;
        };
        let value = Value {
            op: Op::constant(u128::from(holds)),
            uses: 0,
            ..function.value(cond).clone()
        };
        let id = function.values.len() as ValueId;
        function.values.push(value);
        if let Terminator::Branch { cond, .. } = &mut function.blocks[block].term {
            *cond = id;
        }
    }
    if !known.is_empty() {
        function.recount();
    }
    !known.is_empty()
}

/// Whether some path brings the return a value of the function in `var`, and another
/// what the register held at the entry or behind a call, in whole or in its upper
/// part.
fn has_leftover(function: &Function, var: VarId, value: ValueId) -> bool {
    let (mut own, mut left) = (false, false);
    let mut seen = std::collections::HashSet::new();
    // With each value, whether it is the rest of a register a part was written in.
    let mut work = vec![(value, false)];
    while let Some((id, rest)) = work.pop() {
        if !seen.insert((id, rest)) {
            continue;
        }
        if seen.len() > MAX_VALUES {
            return false;
        }
        match &function.value(id).op {
            Op::LiveIn(same) if *same == var => left = true,
            Op::Unknown { .. } => left = true,
            Op::Phi { inputs, .. } => work.extend(inputs.iter().map(|&(_, input)| (input, rest))),
            Op::Insert { into, .. } => {
                own = true;
                work.push((*into, true));
            }
            _ => own |= !rest,
        }
    }
    own && left
}

/// Whether the condition of the branch at the end of `block` holds, where one
/// branch in front of it says so. Each value has one definition, and every way from
/// it to `block` leads over that branch, so both conditions read the same.
fn answer(function: &Function, block: usize) -> Option<bool> {
    let Terminator::Branch { cond, .. } = function.blocks[block].term else {
        return None;
    };
    if let Op::Const(_) = function.value(cond).op {
        return None;
    }
    let mut below = block as BlockId;
    for _ in 0..MAX_ABOVE {
        let above = function.blocks[below as usize].idom;
        if above == below {
            return None;
        }
        // The edge itself has to be on every way.
        if let Terminator::Branch {
            cond: earlier,
            then_,
            else_,
        } = function.blocks[above as usize].term
            && then_ != else_
            && function.blocks[below as usize].preds[..] == [above]
            && let Some(same) = compared(function, cond, earlier)
        {
            return Some((below == then_) == same);
        }
        below = above;
    }
    None
}

/// Whether two conditions are the same, or each the opposite of the other.
fn compared(function: &Function, one: ValueId, other: ValueId) -> Option<bool> {
    if one == other {
        return Some(true);
    }
    let same = |one: ValueId, other: ValueId| {
        let (left, right) = (function.value(one), function.value(other));
        one == other
            || left.bits == right.bits
                && left.class == right.class
                && matches!((&left.op, &right.op), (Op::Const(a), Op::Const(b)) if a == b)
    };
    match (&function.value(one).op, &function.value(other).op) {
        (Op::Not(inner), _) if *inner == other => Some(false),
        (_, Op::Not(inner)) if *inner == one => Some(false),
        (
            &Op::Cmp { pred, a, b },
            &Op::Cmp {
                pred: earlier,
                a: c,
                b: d,
            },
        ) if same(a, c) && same(b, d) => match pred {
            _ if pred == earlier => Some(true),
            _ if negate(pred) == earlier => Some(false),
            _ => None,
        },
        _ => None,
    }
}

#[cfg(test)]
#[path = "implied_branches_tests.rs"]
mod tests;
