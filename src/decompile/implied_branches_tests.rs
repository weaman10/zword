//! Returns behind a branch whose answer is known, by profile.

use crate::decompile::DecompilationStatus;
use crate::decompile::emit::tests::{run_profile, side, text};
use crate::decompile::profile::{self, SemanticProfile};
use crate::decompile::system_float_values_tests::graph;

const RET: &[u8] = &[0xc3];
const TEST_EDI: &[u8] = &[0x85, 0xff];
/// mov eax, [rdx+16]
const LOAD: &[u8] = &[0x8b, 0x42, 0x10];

fn answer(
    units: &[(&[&[u8]], &[usize])],
    profile: &'static SemanticProfile,
) -> (DecompilationStatus, String) {
    let graph = graph("elf", "x86_64", 0x1100, units);
    let selected = profile::for_graph(profile, &graph);
    let ir = crate::ir::lift_function_for_schema(&graph, selected.ir_schema);
    let output = run_profile(&ir, Some(side("elf", "x86_64")), selected);
    (output.decompilation.status, text(&output))
}

/// `for (i = 0; i < a; i++) return c >> 4; return p[4];` as Clang has it at `-O1`:
///
/// ```text
/// 0: test edi, edi; je 2
/// 1: mov eax, esi; sar eax, 4; mov eax, eax; jmp 3
/// 2: test edi, edi; jne 4; jmp 5   (`second`: the register tested)
/// 3: test edi, edi; je 5
/// 4: ret
/// 5: mov eax, [rdx+16]; ret
/// ```
fn text_with(
    second: &'static [u8],
    profile: &'static SemanticProfile,
) -> (DecompilationStatus, String) {
    let shift: &[&[u8]] = &[&[0x89, 0xf0], &[0xc1, 0xf8, 4], &[0x89, 0xc0], &[0xeb, 6]];
    let units: &[(&[&[u8]], &[usize])] = &[
        (&[TEST_EDI, &[0x74, 9]], &[2, 1]),
        (shift, &[4]),
        (&[second, &[0x75, 6]], &[5, 3]),
        (&[&[0xeb, 5]], &[6]),
        (&[TEST_EDI, &[0x74, 1]], &[6, 5]),
        (&[RET], &[]),
        (&[LOAD, RET], &[]),
    ];
    answer(units, profile)
}

#[test]
fn a_result_behind_a_path_that_never_runs_is_returned() {
    let (status, now) = text_with(TEST_EDI, profile::current());
    assert_eq!(status, DecompilationStatus::Complete, "{now}");
    assert!(now.contains(">> 4"), "{now}");
    assert!(!now.contains("received it"), "{now}");
    assert!(!now.contains("return;"), "{now}");
    assert_eq!(now.matches("if (").count(), 1, "{now}");
    let (_, before) = text_with(TEST_EDI, profile::before_outputs_027());
    assert!(!before.contains(">> 4"), "{before}");
}

/// A test of something else can go either way: the value is shown and its doubt said.
#[test]
fn another_test_stays() {
    // test ecx, ecx
    let (status, now) = text_with(&[0x85, 0xc9], profile::current());
    assert_eq!(status, DecompilationStatus::Partial, "{now}");
    assert!(now.contains(">> 4"), "{now}");
    assert!(now.contains("received it"), "{now}");
}

/// The side that never runs leaves a byte in the register: the result keeps its width.
#[test]
fn a_byte_left_by_a_path_that_never_runs_sets_no_width() {
    // test edi, edi; sete al; je 2
    let first: &[&[u8]] = &[TEST_EDI, &[0x0f, 0x94, 0xc0], &[0x74, 6]];
    let units: &[(&[&[u8]], &[usize])] = &[
        (first, &[2, 1]),
        // lea eax, [rsi+rsi*4]; nop; jmp 3
        (&[&[0x8d, 0x04, 0xb6], &[0x90], &[0xeb, 4]], &[3]),
        (&[TEST_EDI, &[0x74, 5]], &[5, 3]),
        (&[TEST_EDI, &[0x74, 1]], &[5, 4]),
        (&[RET], &[]),
        (&[LOAD, RET], &[]),
    ];
    let (status, now) = answer(units, profile::current());
    assert_eq!(status, DecompilationStatus::Complete, "{now}");
    assert!(now.contains("rsi + rsi * 4"), "{now}");
    assert!(!now.contains("uint8_t"), "{now}");
    assert_eq!(now.matches("if (").count(), 1, "{now}");
}
