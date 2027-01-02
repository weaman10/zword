//! An indexed access to a stack buffer names the buffer, or none is declared.

use crate::decompile::calls::{Callee, CalleeSource, Prototype};
use crate::decompile::pipeline::{GraphSideInfo, build_options, native};
use crate::decompile::system_float_values_tests::graph;
use crate::decompile::{profile, protos};
use crate::ir::lift_function_for_profile;

/// The function at 0x10000 is `memset`.
struct Memset;

impl CalleeSource for Memset {
    fn name(&self, address: u64) -> Option<String> {
        (address == 0x10000).then(|| "memset".to_owned())
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        let Callee::Address(0x10000) = *callee else {
            return None;
        };
        let found = protos::lookup(protos::Family::for_format("elf")?, None, "memset")?;
        crate::decompile::callees::convert(found.prototype, "elf", "x86_64")
    }
}

/// The text of one block that starts at 0x8000, where `CALL` stands for the call of
/// `memset`.
fn text(code: &[&[u8]], dispatcher: &'static profile::SemanticProfile) -> String {
    blocks(&[(code, &[])], dispatcher)
}

/// The text of several blocks, one behind the other, with the successors of each.
fn blocks(code: &[(&[&[u8]], &[usize])], dispatcher: &'static profile::SemanticProfile) -> String {
    let mut at = 0x8000;
    let mut whole: Vec<Vec<Vec<u8>>> = Vec::new();
    for (instructions, _) in code {
        let mut block = Vec::new();
        for &bytes in *instructions {
            let mut bytes = bytes.to_vec();
            if bytes == CALL {
                bytes.extend((0x10000_u32 - (at + 5)).to_le_bytes());
            }
            at += bytes.len() as u32;
            block.push(bytes);
        }
        whole.push(block);
    }
    let whole: Vec<Vec<&[u8]>> = whole
        .iter()
        .map(|block| block.iter().map(Vec::as_slice).collect())
        .collect();
    let units: Vec<(&[&[u8]], &[usize])> = whole
        .iter()
        .zip(code)
        .map(|(block, &(_, next))| (block.as_slice(), next))
        .collect();
    let graph = graph("elf", "x86_64", 0x8000, &units);
    let profile = profile::for_graph(dispatcher, &graph);
    let ir = lift_function_for_profile(&graph, profile);
    let side = GraphSideInfo::for_semantics(&graph, profile, &Memset);
    let output = native(ir, side, profile, &build_options(profile), &Memset);
    output.decompilation.text()
}

const CALL: &[u8] = &[0xe8];

/// `uint8_t a[16]; memset(a, 0, 16); a[i] = v; return a[3];` as `gcc -O0` has it, with
/// `index` what makes the index of RAX.
fn unoptimized(index: &'static [u8], dispatcher: &'static profile::SemanticProfile) -> String {
    let code: [&[u8]; 16] = [
        &[0x55],                   // push rbp
        &[0x48, 0x89, 0xe5],       // mov rbp, rsp
        &[0x48, 0x83, 0xec, 0x20], // sub rsp, 0x20
        &[0x48, 0x89, 0x7d, 0xe8], // mov [rbp - 0x18], rdi
        &[0x40, 0x88, 0x75, 0xe4], // mov [rbp - 0x1c], sil
        &[0x48, 0x8d, 0x7d, 0xf0], // lea rdi, [rbp - 0x10]
        &[0xba, 0x10, 0, 0, 0],    // mov edx, 0x10
        &[0xbe, 0, 0, 0, 0],       // mov esi, 0
        CALL,                      // call memset
        &[0x48, 0x8b, 0x45, 0xe8], // mov rax, [rbp - 0x18]
        index,                     // and eax, ...
        &[0x0f, 0xb6, 0x4d, 0xe4], // movzx ecx, byte [rbp - 0x1c]
        &[0x88, 0x4c, 0x05, 0xf0], // mov [rbp + rax - 0x10], cl
        &[0x0f, 0xb6, 0x45, 0xf3], // movzx eax, byte [rbp - 0xd]
        &[0xc9],                   // leave
        &[0xc3],                   // ret
    ];
    text(&code, dispatcher)
}

/// The store and the load are of one array. The text of 0.2.6 stored to
/// `rsp - 8 + i - 0x10` and read a `var_10` that nothing had changed.
#[test]
fn an_indexed_store_names_the_buffer_it_is_in() {
    let and_15 = &[0x83, 0xe0, 0x0f]; // and eax, 0xf
    let old = unoptimized(and_15, profile::before_outputs_027());
    assert!(old.contains("uint8_t var_10[0x10];"), "{old}");
    assert!(old.contains("(rsp - 8 + "), "{old}");
    let text = unoptimized(and_15, profile::current());
    assert!(text.contains("uint8_t var_10[0x10];"), "{text}");
    assert!(text.contains("*(uint8_t*)(var_10 + (uint64_t)("), "{text}");
    assert!(text.contains("*(uint8_t*)(var_10 + 3)"), "{text}");
}

/// Nothing shows that the index stays in the array, so every access is printed at the
/// stack pointer.
#[test]
fn an_index_that_may_leave_the_buffer_declares_none() {
    for index in [
        &[0x83, 0xe0, 0x1f][..], // and eax, 0x1f
        &[0x48, 0xff, 0xc8],     // dec rax
        &[0x48, 0x98],           // cdqe
    ] {
        let text = unoptimized(index, profile::current());
        assert!(!text.contains("uint8_t var_10["), "{text}");
        assert!(text.contains("memset(rsp - 0x18, 0, 0x10)"), "{text}");
        assert!(text.contains("*(uint8_t*)(rsp - 0x18 + "), "{text}");
        assert!(text.contains("*(uint8_t*)(rsp - 0x15)"), "{text}");
    }
}

/// `a[i - 1] = v` of an optimized function adds `i` to the address below the array. An
/// index from behind the array that is never negative does not reach it.
#[test]
fn an_index_from_outside_the_buffer_counts_where_it_can_reach_it() {
    // mov [rsp + rbx * 4 + displacement], ebp
    for (mask, store, declared) in [
        // mov ebx, ebx; a[i - 1]
        (&[0x89, 0xdb][..], &[0x89, 0x6c, 0x9c, 0xfc], false),
        // and ebx, 7; a[i + 1]
        (&[0x83, 0xe3, 0x07], &[0x89, 0x6c, 0x9c, 0x04], true),
        // and ebx, 7; the array behind it
        (&[0x83, 0xe3, 0x07], &[0x89, 0x6c, 0x9c, 0x40], true),
    ] {
        let code: [&[u8]; 16] = [
            &[0x55],                // push rbp
            &[0xba, 0x40, 0, 0, 0], // mov edx, 0x40
            &[0x89, 0xf5],          // mov ebp, esi
            &[0x31, 0xf6],          // xor esi, esi
            &[0x53],                // push rbx
            &[0x89, 0xfb],          // mov ebx, edi
            mask,
            &[0x48, 0x83, 0xec, 0x68], // sub rsp, 0x68
            &[0x48, 0x89, 0xe7],       // mov rdi, rsp
            CALL,                      // call memset
            store,
            &[0x8b, 0x44, 0x24, 0x0c], // mov eax, [rsp + 0xc]
            &[0x48, 0x83, 0xc4, 0x68], // add rsp, 0x68
            &[0x5b],                   // pop rbx
            &[0x5d],                   // pop rbp
            &[0xc3],                   // ret
        ];
        let text = text(&code, profile::current());
        assert_eq!(text.contains("[0x40]; /* rsp - 0x78"), declared, "{text}");
    }
}

/// `for (p = a + 4; p-- != a;) sum += *p;` reaches the first element, which the call
/// that clears it names as a buffer of its own.
#[test]
fn a_pointer_that_steps_down_into_the_buffer_declares_none() {
    for (step, declared) in [
        (&[0x48, 0x83, 0xe9, 0x08], false), // sub rcx, 8
        (&[0x48, 0x83, 0xc1, 0x08], true),  // add rcx, 8
    ] {
        let entry: [&[u8]; 6] = [
            &[0x48, 0x83, 0xec, 0x48],       // sub rsp, 0x48
            &[0x48, 0x89, 0xe7],             // mov rdi, rsp
            &[0xba, 0x08, 0, 0, 0],          // mov edx, 8
            &[0x31, 0xf6],                   // xor esi, esi
            CALL,                            // call memset
            &[0x48, 0x8d, 0x4c, 0x24, 0x18], // lea rcx, [rsp + 0x18]
        ];
        let end = if declared { 0x38 } else { 0xf8 };
        let compare = [0x48, 0x8d, 0x54, 0x24, end]; // lea rdx, [rsp + end]
        let body: [&[u8]; 5] = [
            &[0x48, 0x03, 0x01], // add rax, [rcx]
            step,
            &compare,
            &[0x48, 0x39, 0xd1], // cmp rcx, rdx
            &[0x75, 0xef],       // jne body
        ];
        let out: [&[u8]; 2] = [&[0x48, 0x83, 0xc4, 0x48], &[0xc3]]; // add rsp, 0x48; ret
        let text = blocks(
            &[(&entry, &[1]), (&body, &[1, 2]), (&out, &[])],
            profile::current(),
        );
        assert!(text.contains("while"), "{text}");
        assert_eq!(text.contains("[0x8]; /* rsp - 0x48"), declared, "{text}");
    }
}
