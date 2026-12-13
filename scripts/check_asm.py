#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hot-loop assembly audit for AureliaDSP (AArch64 NEON and x86-64 AVX2+FMA).

Reads `llvm-objdump -d --demangle` of the release build of
`crates/aurelia-host/examples/asm_hotloops.rs`. The roots are its `aurelia_hotloop_*` functions,
one per stage the audio thread runs. From each root the audit follows direct calls (`bl`, `b`,
`call`, `jmp` to a symbol) into functions of `aurelia_core` itself, transitively: a root that only
calls its module would otherwise audit nothing. Dependencies (`rtconv_simd`, `timeless_fft`,
`fearless_simd`, `libm`) are not followed; they carry their own audits. Nor is
`HybridNupcConvolver`, a thin wrapper whose loops are those of `rtconv-simd`, inlined into it.
Calls through a vtable (`blr`, `call *%reg`) cannot be followed; every module reached that way
has its own root. What is not followed is listed, so nothing leaves the audit unseen.

For every function reached:
1. zero calls to an allocator (`__rust_alloc`, `malloc`, `free`, ...), anywhere in it;
2. zero panic edges inside a loop (`--check-hot-panics`): no instruction inside a backward
   branch range `[target, branch]` calls a panic symbol or branches to a cold panic block. Only a
   genuine cycle is a loop: the target must reach the branch again in the control-flow graph,
   where returns, unconditional jumps, traps and calls to a (noreturn) panic end a path. A jump
   back into a block LLVM merged above, or one placed after a panic call, is not a loop;
3. its stack frame (prologue `sub sp` / `stp ..., [sp, #-n]!` on AArch64, `sub $n, %rsp` on
   x86-64) is at most `--max-stack` bytes.

Usage:
  python3 scripts/check_asm.py --self-test
  python3 scripts/check_asm.py --arch aarch64 --max-stack 2048 --check-hot-panics target/hotloops.asm
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

FUNC_HDR_RE = re.compile(r"^([0-9a-fA-F]+)\s+<(.+)>:\s*$")
INSN_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+(?:[0-9a-fA-F]{2}\s+|[0-9a-fA-F]{8}\s+)+(.+)$")
# The target is the last operand, before the optional `<symbol>`: `b.ne 0x..`, `cbz x0, 0x..`,
# `tbnz w0, #3, 0x..`, `jne 0x.. <f+0x..>`.
BRANCH_TARGET_RE = re.compile(
    r"^(?:b(?:\.[a-z]+)?|cbn?z|tbn?z|j[a-z]+|jmpq?)\s+(?:.*?,\s*)?(?:0x)?([0-9a-fA-F]+)\s*(?:<.*)?$"
)
DIRECT_CALL_RE = re.compile(r"^(?:bl|b|callq?|jmpq?)\s+(?:0x)?[0-9a-fA-F]+\s+<(.+)>\s*$")
OFFSET_RE = re.compile(r"\+0x[0-9a-fA-F]+$")

ROOT_RE = re.compile(r"(?:^|::)aurelia_hotloop_[a-z0-9_]+$")
FOLLOW_RE = re.compile(r"\b(?:aurelia_core|aurelia_host::convolver)::")
# Wrappers of a dependency's engine: their loops are the dependency's (`rtconv-simd`).
DEPENDENCY_RE = re.compile(r"HybridNupcConvolver")
HASH_RE = re.compile(r"::h[0-9a-f]{16}$")

PANIC_SYM_RE = re.compile(
    r"(core::panicking|panic_bounds_check|slice_index_fail|slice_end_index_len_fail|slice_start_index_len_fail"
    r"|slice_index_order_fail|index_len_fail|len_mismatch_fail|unwrap_failed|expect_failed|panic_const"
    r"|core::panic::|rust_begin_unwind|panic_fmt)"
)
ALLOC_SYM_RE = re.compile(
    r"(__rust_alloc|__rust_dealloc|__rust_realloc|__rdl_alloc|alloc::raw_vec|handle_alloc_error"
    r"|alloc::alloc::|\bmalloc\b|\bcalloc\b|\brealloc\b|\bfree\b|posix_memalign)"
)
# No fall-through after these. The AArch64 and x86-64 mnemonics do not collide.
TERMINATOR_RE = re.compile(r"^(?:retq?\b|b\s|br\s|brk\b|udf\b|jmpq?\s|ud2\b)")
CONTROL_RE = re.compile(r"^(ret|b|b\.[a-z]+|bl|blr|br|cbn?z|tbn?z|jmpq?|j[a-z]+|callq?|ud2|brk|retq)\b")

AARCH64_SUB_SP_RE = re.compile(r"^sub\s+sp,\s*sp,\s*#(?:0x([0-9a-fA-F]+)|(\d+))(?:,\s*lsl\s*#12)?")
AARCH64_STP_PRE_RE = re.compile(r"^stp\s+[^,]+,\s*[^,]+,\s*\[sp,\s*#-(?:0x([0-9a-fA-F]+)|(\d+))\]!")
AARCH64_STR_PRE_RE = re.compile(r"^str\s+[^,]+,\s*\[sp,\s*#-(?:0x([0-9a-fA-F]+)|(\d+))\]!")
X86_SUB_RSP_RE = re.compile(r"^subq?\s+\$(?:0x([0-9a-fA-F]+)|(\d+)),\s*%rsp")

Insns = list[tuple[int, str]]


def parse_objdump(text: str) -> dict[str, Insns]:
    """Functions by demangled name, hash dropped (several monomorphizations share one name)."""
    funcs: dict[str, Insns] = {}
    name: str | None = None
    for line in text.splitlines():
        header = FUNC_HDR_RE.match(line)
        if header:
            name = HASH_RE.sub("", header.group(2))
            funcs.setdefault(name, [])
            continue
        if name is None:
            continue
        if not line.strip():
            name = None
            continue
        insn = INSN_LINE_RE.match(line)
        if insn:
            funcs[name].append((int(insn.group(1), 16), insn.group(2).strip()))
    return funcs


def call_target(insn: str) -> str | None:
    """The symbol a direct call or tail call goes to, without `+0x..` (a jump inside a function)."""
    m = DIRECT_CALL_RE.match(insn)
    if not m or OFFSET_RE.search(m.group(1)):
        return None
    return HASH_RE.sub("", m.group(1))


def branch_target(insn: str) -> int | None:
    m = BRANCH_TARGET_RE.match(insn)
    return int(m.group(1), 16) if m else None


def falls_through(insn: str) -> bool:
    # Only a call to a panic ends a path: an `adrp`/`lea` that names a panic location does not.
    callee = call_target(insn)
    return not TERMINATOR_RE.match(insn) and not (callee and PANIC_SYM_RE.search(callee))


def backward_loops(insns: Insns) -> list[tuple[int, int]]:
    """Backward branches `(target, branch)` whose target reaches the branch again: real cycles."""
    index = {addr: i for i, (addr, _) in enumerate(insns)}
    succ: list[list[int]] = []
    for i, (_, insn) in enumerate(insns):
        nxt = [i + 1] if i + 1 < len(insns) and falls_through(insn) else []
        target = branch_target(insn)
        if target in index:
            nxt.append(index[target])
        succ.append(nxt)
    loops = []
    for i, (addr, insn) in enumerate(insns):
        target = branch_target(insn)
        if target is None or target >= addr or target not in index:
            continue
        seen = {index[target]}
        stack = [index[target]]
        while stack and i not in seen:
            for j in succ[stack.pop()]:
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        if i in seen:
            loops.append((target, addr))
    return loops


def panic_blocks(insns: Insns) -> set[int]:
    """Addresses of cold panic stubs: the panic call and the setup just before it."""
    addrs: set[int] = set()
    for i, (addr, insn) in enumerate(insns):
        if PANIC_SYM_RE.search(insn):
            addrs.add(addr)
            for back in range(1, min(5, i + 1)):
                prev_addr, prev = insns[i - back]
                if CONTROL_RE.match(prev):
                    break
                addrs.add(prev_addr)
    return addrs


def loop_panic_edges(insns: Insns) -> list[str]:
    loops = backward_loops(insns)
    if not loops:
        return []
    stubs = panic_blocks(insns)
    edges = []
    for addr, insn in insns:
        if not any(lo <= addr <= hi for lo, hi in loops):
            continue
        if PANIC_SYM_RE.search(insn):
            edges.append(f"0x{addr:x}: {insn}")
            continue
        target = branch_target(insn)
        if target is not None and target in stubs:
            edges.append(f"0x{addr:x}: {insn} -> cold panic block 0x{target:x}")
    return edges


def stack_bytes(arch: str, insns: Insns) -> int:
    total = 0
    for _, insn in insns[:32]:
        if arch == "aarch64":
            for rx in (AARCH64_SUB_SP_RE, AARCH64_STP_PRE_RE, AARCH64_STR_PRE_RE):
                m = rx.match(insn)
                if m:
                    value = int(m.group(1), 16) if m.group(1) else int(m.group(2))
                    total += value << 12 if "lsl" in insn else value
        else:
            m = X86_SUB_RSP_RE.match(insn)
            if m:
                total += int(m.group(1), 16) if m.group(1) else int(m.group(2))
    return total


def reach(funcs: dict[str, Insns]) -> tuple[dict[str, str], set[str]]:
    """Every function the roots reach through direct calls into `aurelia_core`, with its root,
    and the wrappers of a dependency's engine that were not followed."""
    seen: dict[str, str] = {}
    skipped: set[str] = set()
    stack = [(name, name) for name in funcs if ROOT_RE.search(name)]
    while stack:
        name, root = stack.pop()
        if name in seen or name not in funcs:
            continue
        if DEPENDENCY_RE.search(name):
            skipped.add(name)
            continue
        seen[name] = root
        for _, insn in funcs[name]:
            target = call_target(insn)
            if target and FOLLOW_RE.search(target) and not PANIC_SYM_RE.search(target):
                stack.append((target, root))
    return seen, skipped


def audit(
    text: str, arch: str, max_stack: int, check_hot_panics: bool, verbose: bool = False
) -> tuple[list[str], list[tuple[int, str, str]]]:
    funcs = parse_objdump(text)
    reached, skipped = reach(funcs)
    for name in sorted(skipped):
        print(f"  not followed (loops of a dependency): {name}")
    errors: list[str] = []
    rows = []
    roots = [name for name in reached if ROOT_RE.search(name)]
    if not roots:
        errors.append("no aurelia_hotloop_* function in the disassembly (check the build and the symbol filter)")
    for name, root in sorted(reached.items()):
        insns = funcs[name]
        stack = stack_bytes(arch, insns)
        rows.append((stack, name, root))
        where = f"`{name}` (from `{root}`)"
        if stack > max_stack:
            errors.append(f"{where}: stack frame {stack} B > {max_stack} B")
        for addr, insn in insns:
            if ALLOC_SYM_RE.search(insn):
                errors.append(f"{where}: allocator call at 0x{addr:x}: {insn}")
                break
        if check_hot_panics:
            edges = loop_panic_edges(insns)
            if edges:
                shown = "\n    ".join(edges) if verbose else f"first {edges[0]}"
                errors.append(f"{where}: {len(edges)} panic edge(s) inside a loop, {shown}")
    return errors, rows


def self_test() -> int:
    arm = (
        "0000000000010000 <asm_hotloops::aurelia_hotloop_eq>:\n"
        "   10000: d10103ff     sub sp, sp, #0x40\n"
        "   10004: 94000010     bl 0x10040 <aurelia_core::dsp::eq::ParametricEqBank::process_in_place::h0123456789abcdef>\n"
        "   10008: 94000020     bl 0x10080 <rtconv_simd::thing::h0123456789abcdef>\n"
        "   1000c: d65f03c0     ret\n"
        "\n"
        "0000000000010040 <aurelia_core::dsp::eq::ParametricEqBank::process_in_place::h0123456789abcdef>:\n"
        "   10040: d14007ff     sub sp, sp, #0x1, lsl #12\n"
        "   10044: eb01001f     cmp x0, x1\n"
        "   10048: 540000c3     b.lo 0x10060\n"
        "   1004c: 4e20cc00     fmla v0.4s, v1.4s, v2.4s\n"
        "   10050: f1000442     subs x2, x2, #0x1\n"
        "   10054: 54ffffc1     b.ne 0x1004c\n"
        "   10058: d65f03c0     ret\n"
        "   10060: 94000010     bl 0x100a0 <core::panicking::panic_bounds_check::h0123456789abcdef>\n"
        "\n"
        "0000000000010080 <rtconv_simd::thing::h0123456789abcdef>:\n"
        "   10080: 94000010     bl 0x100c0 <__rust_alloc>\n"
    )
    errors, rows = audit(arm, "aarch64", 8192, True)
    assert not errors, errors
    assert [(s, n) for s, n, _ in rows] == [
        (64, "asm_hotloops::aurelia_hotloop_eq"),
        (4096, "aurelia_core::dsp::eq::ParametricEqBank::process_in_place"),
    ], rows
    errors, _ = audit(arm, "aarch64", 2048, True)
    assert len(errors) == 1 and "4096 B > 2048 B" in errors[0], errors

    # A bounds check inside the loop of a callee is found through the call.
    bad = arm.replace("b.ne 0x1004c", "b.ne 0x10044").replace("b.lo 0x10060", "b.hs 0x10060")
    errors, _ = audit(bad, "aarch64", 8192, True)
    assert len(errors) == 1 and "panic edge" in errors[0] and "ParametricEqBank" in errors[0], errors

    # An allocation in followed code fails; in a dependency it is not this audit's business.
    alloc = arm.replace("bl 0x10080 <rtconv_simd::thing", "bl 0x10080 <aurelia_core::thing")
    alloc = alloc.replace("<rtconv_simd::thing::h0123456789abcdef>:", "<aurelia_core::thing::h0123456789abcdef>:")
    errors, _ = audit(alloc, "aarch64", 8192, True)
    assert len(errors) == 1 and "allocator" in errors[0], errors

    x86 = (
        "0000000000020000 <asm_hotloops::aurelia_hotloop_limiter>:\n"
        "   20000: 48 81 ec 00 09 00 00  subq $0x900, %rsp\n"
        "   20007: c4 e2 75 b8 c2        vfmadd231ps %ymm2, %ymm1, %ymm0\n"
        "   2000c: 48 ff c8              decq %rax\n"
        "   2000f: 75 f6                 jne 0x20007 <asm_hotloops::aurelia_hotloop_limiter+0x7>\n"
        "   20011: e9 00 00 00 00        jmp 0x20020 <aurelia_core::dsp::limiter::TruePeakLimiter::reset::h0123456789abcdef>\n"
        "\n"
        "0000000000020020 <aurelia_core::dsp::limiter::TruePeakLimiter::reset::h0123456789abcdef>:\n"
        "   20020: c3                    retq\n"
    )
    errors, rows = audit(x86, "x86_64", 2048, True)
    assert len(errors) == 1 and "2304 B > 2048 B" in errors[0], errors
    assert len(rows) == 2, rows
    for insn, target in [("cbz x0, 0x1234", 0x1234), ("tbnz w3, #5, 0x10", 0x10), ("jne 0x2f <f+0x7>", 0x2F)]:
        assert branch_target(insn) == target, insn
    assert branch_target("bl 0x10 <f>") is None and branch_target("jmpq *%rax") is None
    wrapper = arm.replace("ParametricEqBank::process_in_place", "HybridNupcConvolver<F>::process_block")
    errors, rows = audit(wrapper.replace("b.ne 0x1004c", "b.ne 0x10044").replace("b.lo 0x10060", "b.hs 0x10060"), "aarch64", 8192, True)
    assert not errors and len(rows) == 1, (errors, rows)
    errors, _ = audit("", "x86_64", 2048, True)
    assert errors and "no aurelia_hotloop_" in errors[0], errors

    # The jump back after the noreturn panic call closes no cycle, so the bounds check it spans is
    # outside every loop; the real loop `[0x30008, 0x30010]` is panic-free.
    merged = (
        "0000000000030000 <asm_hotloops::aurelia_hotloop_gain>:\n"
        "   30000: eb01001f     cmp x0, x1\n"
        "   30004: 540000e2     b.hs 0x30020\n"
        "   30008: 4e20cc00     fmla v0.4s, v1.4s, v2.4s\n"
        "   3000c: f1000442     subs x2, x2, #0x1\n"
        "   30010: 54ffffc1     b.ne 0x30008\n"
        "   30014: d65f03c0     ret\n"
        "   30020: 94000038     bl 0x30100 <core::panicking::panic_bounds_check::h0123456789abcdef>\n"
        "   30024: 17fffff7     b 0x30000\n"
    )
    assert backward_loops(parse_objdump(merged)["asm_hotloops::aurelia_hotloop_gain"]) == [(0x30008, 0x30010)]
    errors, _ = audit(merged, "aarch64", 2048, True)
    assert not errors, errors
    # A genuine back-edge over the same bounds check still fails.
    errors, _ = audit(merged.replace("b.ne 0x30008", "b.ne 0x30000"), "aarch64", 2048, True)
    assert len(errors) == 1 and "1 panic edge(s) inside a loop" in errors[0], errors
    print("check_asm: self-test PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit the hot loops of AureliaDSP in a disassembly.")
    ap.add_argument("--self-test", action="store_true", help="run the auditor's own tests and exit")
    ap.add_argument("--arch", choices=("aarch64", "x86_64"))
    ap.add_argument("--max-stack", type=int, default=2048, help="largest stack frame allowed, in bytes")
    ap.add_argument("--check-hot-panics", action="store_true", help="fail on a panic edge inside a loop")
    ap.add_argument("--verbose", action="store_true", help="list every panic edge, not only the first")
    ap.add_argument("input", nargs="?", help="`llvm-objdump -d --demangle` output, or '-' for stdin")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.arch or not args.input:
        ap.error("--arch and an input are required unless --self-test is given")

    text = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8", errors="replace")
    errors, rows = audit(text, args.arch, args.max_stack, args.check_hot_panics, args.verbose)
    print(f"check_asm: {len(rows)} function(s) reached from the aurelia_hotloop_* roots, arch={args.arch}")
    for stack, name, root in sorted(rows, reverse=True):
        print(f"  stack={stack:5d} B  {name}  [{root.rsplit('::', 1)[-1]}]")
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"check_asm: PASS (no allocator call, no panic edge in a loop, stack <= {args.max_stack} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
