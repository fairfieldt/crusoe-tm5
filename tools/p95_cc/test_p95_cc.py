#!/usr/bin/env python3
"""Unit & integration tests for the Transmeta Crusoe P95 (TM5800) GCC backend & VLIW bundler."""

from __future__ import annotations

from pathlib import Path
import struct
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tm5"))

import tm5  # noqa: E402
from tools.cms_lift.isa import decode_bundle  # noqa: E402
from tools.p95_cc.p95_as import (  # noqa: E402
    FENCE_ATOM,
    ILLEGAL_PAD_WORDS,
    assemble,
    audit_p95_blob,
)
from tools.p95_cc.p95_cc import DEFAULT_CC1, compile_c  # noqa: E402


def _exec_standalone(
    code: bytes,
    *,
    base: int = 0x08E000,
    entry: int | None = None,
    regs: dict[int, int] | None = None,
    ram_init: dict[int, bytes] | None = None,
    read_ranges: list[tuple[int, int]] | None = None,
    max_steps: int = 50000,
) -> tuple[int, dict[int, int], dict[tuple[int, int], bytes]]:
    sentinel = 0x002F8000
    mem = tm5.Memory()
    mem.map(tm5.CODE, base, code)
    ram = bytearray(0x00300000 - base)
    ram[: len(code)] = code
    if ram_init:
        for addr, data in ram_init.items():
            ram[addr - base : addr - base + len(data)] = data
    mem.map(tm5.RAM, base, bytes(ram))

    init_regs = {i: 0 for i in range(62)}
    init_regs[47] = 0x002F0000
    if regs:
        init_regs.update(regs)
    init_csrs: dict[object, int] = {
        tm5.LINK: sentinel,
        (0x460, 0): 0x202,
    }
    for bank in (4, 5):
        for idx in range(256):
            init_csrs[(tm5.LOCAL + bank, idx)] = 0

    cpu = tm5.CPU(mem, base if entry is None else entry, regs=init_regs, csrs=init_csrs, sony=True)
    for _ in range(max_steps):
        if cpu.pc == sentinel:
            break
        cpu.step()
    assert cpu.pc == sentinel, f"Did not return to sentinel; pc=0x{cpu.pc:x} after {cpu.steps} steps"
    for addr, val in cpu.pending.items():
        if addr <= tm5.MASK:
            data, i = mem.locate(tm5.RAM, addr, 4)
            struct.pack_into("<I", data, i, val)
    slices = {rng: mem.read(tm5.RAM, rng[0], rng[1]) for rng in (read_ranges or [])}
    return cpu.regs[40], dict(cpu.regs), slices


class P95AssemblerBundlerTests(unittest.TestCase):
    def test_alu1_only_placement_and_pvs_variable_shift(self) -> None:
        asm = """
        .globl vshift
        vshift:
            pvs r1, r41, 11
            shl r2, r40, r1
            pvs r3, r41, 15
            shr r4, r40, r3
            sh2add r5, r2, r4
            or r40, r5, r63
            ret
        """
        res = assemble(asm, base=0x08E000, commit=True, use_iram_trampoline=False)
        st = audit_p95_blob("vshift", res.code, base=0x08E000)
        self.assertGreater(st["bundles"], 0)
        ret, _, _ = _exec_standalone(res.code, regs={40: 0x000000F0, 41: 4})
        # (0xF0 << 4) = 0xF00; (0xF0 >> 4) = 0x0F; sh2add = (0xF00 << 2) + 0x0F = 0x3C0F
        self.assertEqual(ret, 0x3C0F)

    def test_lsu_delay_2_and_16b_zero_cycle_alignment(self) -> None:
        asm = """
        .globl sha1_iv_seq
        sha1_iv_seq:
            ori r8, r63, 0x67452301
            ori r6, r63, 0xefcdab89
            add r7, r40, 4
            ori r4, r63, 0x98badcfe
            add r5, r40, 8
            st [r40], r8
            ori r2, r63, 0x10325476
            add r3, r40, 12
            st [r7], r6
            ori r0, r63, 0xc3d2e1f0
            add r1, r40, 16
            st [r5], r4
            st [r3], r2
            st [r1], r0
            ret
        """
        res = assemble(asm, base=0x0AE690, commit=True, schedule_reorder=False)
        self.assertEqual(len(res.bundles), 7)
        self.assertEqual(len(res.code), 112)
        audit_p95_blob("sha1_iv_seq", res.code, base=0x0AE690)
        _, _, mem = _exec_standalone(
            res.code, base=0x0AE690, regs={40: 0x200000}, read_ranges=[(0x200000, 20)]
        )
        self.assertEqual(
            struct.unpack("<5I", mem[(0x200000, 20)]),
            (0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0),
        )

    def test_imuls_5_cycle_latency_and_local5_scratchpad(self) -> None:
        asm = """
        .globl mul_hi_lo
        mul_hi_lo:
            st.local [local5+0x8], r40
            fild.local.64 w16, [local5+0x8]
            st.local [local5+0x8], r41
            fild.local.64 w17, [local5+0x8]
            imuls w18, w16, w17
            fist.local.64 [local5+0x8], w18
            ldr.local r40, [local5+0x8]
            ldr.local r41, [local5+0x9]
            ret
        """
        res = assemble(asm, base=0x08E000, commit=True, use_iram_trampoline=False)
        audit_p95_blob("mul_hi_lo", res.code, base=0x08E000)
        # Verify exact 5-cycle gap between IMULS and FIST, >=2 cycles after FILD, and 64-bit form
        fild_indices = [i for i, b in enumerate(res.bundles) if b.lsu and b.lsu.mnemonic == "fild.local.64"]
        imuls_idx = next(i for i, b in enumerate(res.bundles) if b.alu1 and b.alu1.is_imuls)
        fist_idx = next(i for i, b in enumerate(res.bundles) if b.lsu and b.lsu.mnemonic == "fist.local.64")
        self.assertGreaterEqual(imuls_idx - max(fild_indices), 2)
        self.assertEqual(fist_idx - imuls_idx, 5)
        self.assertEqual(res.bundles[imuls_idx].size, 8)
        ret, regs, _ = _exec_standalone(res.code, regs={40: 100000, 41: 100000})
        prod = 100000 * 100000
        self.assertEqual(ret, prod & 0xFFFFFFFF)
        self.assertEqual(regs[41], prod >> 32)

    def test_call_mflr_and_mtlr_standalone_fence(self) -> None:
        asm = """
        .globl caller
        caller:
            add r47, r47, -16
            st [r47], r11
            mflr r11
            call callee
            mtlr r11
            ldr r11, [r47]
            add r47, r47, 16
            ret
        .globl callee
        callee:
            add r40, r40, 7
            ret
        """
        # Standalone mode (no IRAM): enforces CALL->MFLR>=1 and MTLR + 3 NOPs + FENCE + RET
        res = assemble(asm, base=0x08E000, commit=True, use_iram_trampoline=False)
        st = audit_p95_blob("caller_standalone", res.code, base=0x08E000)
        self.assertGreaterEqual(st["fence"], 1)
        self.assertEqual(st["calls"], 1)
        ret, regs, _ = _exec_standalone(
            res.code, entry=res.symbols["caller"], regs={40: 35, 11: 0xDEADBEEF}
        )
        self.assertEqual(ret, 42)
        self.assertEqual(regs[11], 0xDEADBEEF)
        self.assertEqual(regs[47], 0x002F0000)

    def test_iram_link_slide_relaxation_formula(self) -> None:
        asm = """
        .globl leaf_mtlr
        leaf_mtlr:
            mtlr r40
            ret
        """
        res = assemble(asm, base=0x08E000, commit=True, use_iram_trampoline=True)
        audit_p95_blob("leaf_mtlr", res.code, base=0x08E000)
        # local_dist=0 -> BR IRAM+0x410 (4 NOPs + RET | CMIT)
        raw = res.bundles[0].encode(res.symbols)
        words = struct.unpack(f"<{len(raw)//4}I", raw)
        db = decode_bundle(words, pc=0x08E000)
        self.assertIsNotNone(db.branch)
        self.assertEqual(db.branch.branch_kind, "iram_trampoline")
        self.assertEqual(db.branch.branch_target, 0x410)

    def test_non_cmit_store_to_ret_delay(self) -> None:
        asm = """
        .globl boot_st
        boot_st:
            st [r40], r41
            ret
        """
        res = assemble(asm, base=0x046000, commit=False, use_iram_trampoline=False)
        audit_p95_blob("boot_st", res.code, base=0x046000)
        st_idx = next(i for i, b in enumerate(res.bundles) if b.lsu and b.lsu.is_ram_store)
        ret_idx = next(i for i, b in enumerate(res.bundles) if b.bru and b.bru.is_ret)
        self.assertGreaterEqual(ret_idx - st_idx, 2)

    def test_imuls_never_in_128b_form0_including_alignment_expansion(self) -> None:
        # Place IMULS at pc % 16 == 8 immediately followed by a 128-bit bundle (lit32 + alu1)
        # to verify BOTH scheduler packing AND Pass-2 16B alignment expansion keep IMULS in 64-bit form!
        asm = """
        .globl imul_align
        imul_align:
            add r1, r40, 1
            imuls w18, w16, w17
            ori r2, r63, 0x12345678
            shl r3, r41, 3
            add r4, r40, 2
            ret
        """
        res = assemble(asm, base=0x08E000, commit=True, schedule_reorder=False, use_iram_trampoline=False)
        audit_p95_blob("imul_align", res.code, base=0x08E000)
        for b in res.bundles:
            if b.alu1 and b.alu1.is_imuls:
                self.assertEqual(b.size, 8, "IMULS must stay 64-bit, never form=0")
        # Also verify audit_p95_blob rejects a hand-crafted 128-bit form=0 IMULS bundle
        bad_w0 = 0x14B00000
        bad_w1 = 0x14B00000  # form=0
        bad_w2 = (0x860 << 20) | (18 << 14) | (16 << 8) | (17 << 2) | 3
        bad_w3 = 0x80000000 | 0x03B00600
        bad_blob = struct.pack("<4I", bad_w0, bad_w1, bad_w2, bad_w3)
        with self.assertRaises(AssertionError):
            audit_p95_blob("bad_imuls_128", bad_blob, base=0x08E000)

    def test_load_to_lsu_and_local_load_to_lsu_latency_2(self) -> None:
        asm = """
        .globl ld_st_lat
        ld_st_lat:
            ldr r1, [r40]
            st [r41], r1
            ldr.local r2, [local5+0x8]
            st [r41], r2
            ret
        """
        res = assemble(asm, base=0x08E000, commit=True, load_delay=1, use_iram_trampoline=False)
        audit_p95_blob("ld_st_lat", res.code, base=0x08E000)
        ld_ram_idx = next(i for i, b in enumerate(res.bundles) if b.lsu and b.lsu.is_ram_load)
        st_idxs = [i for i, b in enumerate(res.bundles) if b.lsu and b.lsu.is_ram_store]
        ld_loc_idx = next(i for i, b in enumerate(res.bundles) if b.lsu and b.lsu.mnemonic == "ldr.local")
        # LD.ram -> ST(store-data) >= 2 even with load_delay=1
        self.assertGreaterEqual(st_idxs[0] - ld_ram_idx, 2)
        # LDR.local -> ST(store-data) >= 2
        self.assertGreaterEqual(st_idxs[1] - ld_loc_idx, 2)


@unittest.skipUnless(DEFAULT_CC1.exists(), "GCC 3.0.4 p95 cc1 not built in build/gcc-p95/gcc/cc1")
class P95GccIntegrationTests(unittest.TestCase):
    def test_magic_div_synth_mult_and_tm5_execution(self) -> None:
        src = """
        int div10(int x) { return x / 10; }
        unsigned div100(unsigned x) { return x / 100u; }
        int mul40_add(int x, int b) { return x * 40 + b; }
        """
        res = compile_c(src, base=0x08E000, commit=True, iram_trampoline=False)
        audit_p95_blob("gcc_arith", res.assembled.code, base=0x08E000)
        self.assertIn("1717986919", res.asm)  # 0x66666667
        self.assertIn("1374389535", res.asm)  # 0x51eb851f
        self.assertIn("sh2add", res.asm)
        self.assertIn("sh3add", res.asm)

        r1, _, _ = _exec_standalone(res.assembled.code, entry=res.assembled.symbols["div10"], regs={40: 12345})
        self.assertEqual(r1, 1234)
        r2, _, _ = _exec_standalone(res.assembled.code, entry=res.assembled.symbols["div100"], regs={40: 98765})
        self.assertEqual(r2, 987)
        r3, _, _ = _exec_standalone(res.assembled.code, entry=res.assembled.symbols["mul40_add"], regs={40: 7, 41: 13})
        self.assertEqual(r3, 293)

    def test_preserve_guest_fixes_r0_to_r24(self) -> None:
        src = """
        void fill4(unsigned *p, unsigned v) {
            p[0] = v; p[1] = v + 1; p[2] = v + 2; p[3] = v + 3;
        }
        """
        res = compile_c(src, base=0x08E000, commit=True, preserve_guest=True, iram_trampoline=False)
        audit_p95_blob("guest_fill4", res.assembled.code, base=0x08E000)
        # Verify zero mentions of r0..r24 in emitted assembly
        for r in range(25):
            self.assertNotRegex(res.asm, rf"\br{r}\b")
        _, regs, mem = _exec_standalone(
            res.assembled.code,
            regs={**{i: 0x100 + i for i in range(25)}, 40: 0x200000, 41: 10},
            read_ranges=[(0x200000, 16)],
        )
        self.assertEqual(struct.unpack("<4I", mem[(0x200000, 16)]), (10, 11, 12, 13))
        for i in range(25):
            self.assertEqual(regs[i], 0x100 + i)

    def test_byte_match_experiment_all_9_targets(self) -> None:
        from tools.p95_cc.experiments.byte_match import run_experiment

        results = run_experiment(verbose=False)
        self.assertEqual(len(results), 9)
        by_name = {r["name"]: r for r in results}
        for r in results:
            self.assertEqual(r["vectors_passed"], r["vectors_total"])
        # Verify 100.0% byte-equality on __get_cms_version_ptr & >=75% on sha1_init
        self.assertEqual(by_name["__get_cms_version_ptr"]["byte_pct"], 100.0)
        self.assertGreaterEqual(by_name["sha1_init"]["byte_pct"], 75.0)
        self.assertGreaterEqual(by_name["boot_zero_state"]["byte_pct"], 60.0)


if __name__ == "__main__":
    unittest.main()
