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
from tools.cms_lift.loader import DEFAULT_EVIDENCE_DIR  # noqa: E402
from tools.p95_cc.p95_as import (  # noqa: E402
    FENCE_ATOM,
    ILLEGAL_PAD_WORDS,
    P95Object,
    assemble,
    assemble_object,
    audit_p95_blob,
)
from tools.p95_cc.p95_cc import DEFAULT_CC1, compile_c  # noqa: E402
from tools.p95_cc.p95_ld import link_objects, link_ship_of_theseus  # noqa: E402


def _exec_standalone(
    code: bytes,
    *,
    base: int = 0x08E000,
    entry: int | None = None,
    regs: dict[int, int] | None = None,
    ram_init: dict[int, bytes] | None = None,
    code_segments: list[tuple[int, bytes]] | None = None,
    read_ranges: list[tuple[int, int]] | None = None,
    max_steps: int = 50000,
) -> tuple[int, dict[int, int], dict[tuple[int, int], bytes]]:
    sentinel = 0x002F8000
    mem = tm5.Memory()
    mem.map(tm5.CODE, base, code)
    if code_segments:
        for seg_va, seg_bytes in code_segments:
            mem.map(tm5.CODE, seg_va, seg_bytes)
            if seg_va >= 0x00300000:
                mem.map(tm5.RAM, seg_va, seg_bytes)
    ram = bytearray(0x00300000 - base)
    ram[: len(code)] = code
    if code_segments:
        for seg_va, seg_bytes in code_segments:
            if base <= seg_va and seg_va + len(seg_bytes) <= 0x00300000:
                ram[seg_va - base : seg_va - base + len(seg_bytes)] = seg_bytes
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
        # Verify exact 5-cycle gap between IMULS and FIST
        imuls_idx = next(i for i, b in enumerate(res.bundles) if b.alu1 and b.alu1.is_imuls)
        fist_idx = next(i for i, b in enumerate(res.bundles) if b.lsu and b.lsu.mnemonic == "fist.local.64")
        self.assertEqual(fist_idx - imuls_idx, 5)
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

    def test_relocatable_p95o_multi_tu_linking_and_execution(self) -> None:
        asm_a = """
            .text
            .globl caller
        caller:
            add r47, r47, -16
            mflr r34
            add r40, r40, 1
            call add_ten
            mtlr r34
            add r47, r47, 16
            ret
        """
        asm_b = """
            .text
            .globl add_ten
        add_ten:
            add r40, r40, 10
            ret
        """
        obj_a = assemble_object(asm_a, name="tu_a", commit=True, use_iram_trampoline=False)
        obj_b = assemble_object(asm_b, name="tu_b", commit=True, use_iram_trampoline=False)
        obj_a_rt = P95Object.from_dict(obj_a.to_dict())
        linked = link_objects([obj_a_rt, obj_b], base=0x08E000, pinned=False)
        audit_p95_blob("multi_tu", linked.image, base=0x08E000)
        ret, _, _ = _exec_standalone(linked.image, base=0x08E000, entry=linked.symbols["caller"], regs={40: 31})
        self.assertEqual(ret, 42)

    def test_ship_of_theseus_in_place_and_trampoline_swap(self) -> None:
        base_asm = """
            .p95_base 0x08e000
            .text
            .globl main_fn
        main_fn:
            add r47, r47, -16
            mflr r34
            call helper_fn
            mtlr r34
            add r47, r47, 16
            ret
            .globl helper_fn
        helper_fn:
            add r40, r40, 1
            ret
        """
        base_obj = assemble_object(base_asm, name="base", commit=True, use_iram_trampoline=False)
        ov_small = assemble_object(
            ".text\n.globl helper_fn\nhelper_fn:\n  add r40, r40, 5\n  ret\n",
            name="ov_small", commit=True, use_iram_trampoline=False,
        )
        linked1 = link_ship_of_theseus([base_obj], [ov_small], base=0x08E000, overflow_base=0x340000)
        self.assertEqual(linked1.overrides[0].placement, "in-place")
        ret1, _, _ = _exec_standalone(linked1.image, base=0x08E000, entry=linked1.symbols["main_fn"], regs={40: 10})
        self.assertEqual(ret1, 15)

        ov_big = assemble_object(
            ".text\n.globl helper_fn\nhelper_fn:\n  add r0, r40, 3\n  add r1, r0, 4\n  add r2, r1, 5\n  add r40, r2, 6\n  ret\n",
            name="ov_big", commit=True, use_iram_trampoline=False,
        )
        linked2 = link_ship_of_theseus([base_obj], [ov_big], base=0x08E000, overflow_base=0x340000)
        self.assertEqual(linked2.overrides[0].placement, "trampoline")
        ret2, _, _ = _exec_standalone(
            linked2.image, base=0x08E000, entry=linked2.symbols["main_fn"],
            regs={40: 10}, code_segments=linked2.overflow_segments,
        )
        self.assertEqual(ret2, 28)

    @unittest.skipUnless(
        (DEFAULT_EVIDENCE_DIR / "transmeta-flash-bank0-run1-20261213.bin").exists(),
        "Read-only VAIO flash dumps not present",
    )
    def test_cms_and_boot_rom_baseline_sha256_roundtrip(self) -> None:
        import tempfile
        from tools.cms_lift.loader import load_boot_image, load_cms_image
        from tools.p95_cc.ship_of_theseus import verify_baseline_roundtrip

        with tempfile.TemporaryDirectory(prefix="p95_sot_test_") as td:
            cms = load_cms_image()
            info, linked, _ = verify_baseline_roundtrip(cms, Path(td) / "cms", allow_any_path=True)
            self.assertEqual(len(linked.image), len(cms.data))
            self.assertEqual(linked.sha256, cms.sha256)
            self.assertEqual(info.num_bundles, 98500)

            boot = load_boot_image()
            binfo, blinked, _ = verify_baseline_roundtrip(boot, Path(td) / "boot", allow_any_path=True)
            self.assertEqual(len(blinked.image), len(boot.data))
            self.assertEqual(blinked.sha256, boot.sha256)
            self.assertEqual(binfo.num_bundles, 3320)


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
        # Verify 100.0% byte-equality on __get_cms_version_ptr AND sha1_init from pure C!
        self.assertEqual(by_name["__get_cms_version_ptr"]["byte_pct"], 100.0)
        self.assertEqual(by_name["sha1_init"]["byte_pct"], 100.0)
        self.assertGreaterEqual(by_name["boot_zero_state"]["byte_pct"], 85.0)

    def test_umulsidi3_imulus_and_bit_test_combine(self) -> None:
        src = """
        unsigned long long mul_u64(unsigned int a, unsigned int b) {
            return (unsigned long long)a * (unsigned long long)b;
        }
        int test_mask(unsigned int x, unsigned int m) {
            if (x & m) return 10;
            return 20;
        }
        """
        res = compile_c(src, base=0x08E000, commit=True, iram_trampoline=False)
        audit_p95_blob("imulus_bittest", res.assembled.code, base=0x08E000)
        self.assertIn("imulus", res.asm)
        self.assertIn("aand r62", res.asm)
        self.assertIn("asele", res.asm)
        lo, regs, _ = _exec_standalone(
            res.assembled.code,
            entry=res.assembled.symbols["mul_u64"],
            regs={40: 0x12345678, 41: 0x9ABCDEF0},
        )
        prod = ((regs[41] & 0xFFFFFFFF) << 32) | (lo & 0xFFFFFFFF)
        self.assertEqual(prod, 0x12345678 * 0x9ABCDEF0)
        r1, _, _ = _exec_standalone(res.assembled.code, entry=res.assembled.symbols["test_mask"], regs={40: 0x102, 41: 0x3})
        self.assertEqual(r1, 10)
        r2, _, _ = _exec_standalone(res.assembled.code, entry=res.assembled.symbols["test_mask"], regs={40: 0x104, 41: 0x3})
        self.assertEqual(r2, 20)

    @unittest.skipUnless(
        (DEFAULT_EVIDENCE_DIR / "transmeta-flash-bank0-run1-20261213.bin").exists(),
        "Read-only VAIO flash dumps not present",
    )
    def test_ship_of_theseus_libgcc_and_boot_rom_full_image(self) -> None:
        import tempfile
        from tools.cms_lift.loader import load_boot_image, load_cms_image
        from tools.p95_cc.ship_of_theseus import (
            COverrideSpec,
            build_ship_of_theseus,
            generate_baseline_tree,
        )

        c_dir = REPO_ROOT / "tools" / "p95_cc" / "cms_c"
        with tempfile.TemporaryDirectory(prefix="p95_sot_libgcc_") as td:
            cms = load_cms_image()
            cms_tree = Path(td) / "cms"
            generate_baseline_tree(cms, cms_tree, allow_any_path=True)
            linked = build_ship_of_theseus(
                cms,
                cms_tree,
                [
                    COverrideSpec(
                        name="libgcc_mem",
                        c_source=(c_dir / "libgcc_mem.c").read_text(encoding="utf-8"),
                        opt_level="-O2",
                        commit=True,
                        preserve_guest=True,
                        iram_trampoline=False,
                    ),
                    COverrideSpec(
                        name="libgcc_arith",
                        c_source=(c_dir / "libgcc_arith.c").read_text(encoding="utf-8"),
                        opt_level="-O2",
                        commit=False,
                        preserve_guest=True,
                        iram_trampoline=False,
                    ),
                ],
                external_symbols={"cms_version_ptr_global": 0x1A89C8},
                allow_any_path=True,
            )
            by_name = {r.name: r for r in linked.overrides}
            self.assertEqual(len(by_name), 11)
            self.assertTrue(by_name["__get_cms_version_ptr"].identical)

            guest_sentinel = {i: 0xAA00 + i for i in range(25)}

            def run_img(img_b: bytes, va: int, regs: dict[int, int], *, segs=None, ram=None, reads=None):
                r_in = dict(guest_sentinel)
                r_in.update(regs)
                ret, out_r, sl = _exec_standalone(
                    img_b, base=cms.base, entry=va, regs=r_in,
                    code_segments=segs, ram_init=ram, read_ranges=reads, max_steps=200000,
                )
                for g in range(25):
                    self.assertEqual(out_r[g], 0xAA00 + g)
                return ret, out_r, sl

            # Differential verification across all 11 replaced 15_libgcc_runtime functions
            self.assertEqual(
                run_img(cms.data, 0x175480, {})[0],
                run_img(linked.image, 0x175480, {}, segs=linked.overflow_segments)[0],
            )
            src_b = bytes((i * 37 + 11) & 0xFF for i in range(17))
            self.assertEqual(
                run_img(cms.data, 0x1754B0, {40: 0x200100, 41: 0x200000, 42: 17}, ram={0x200000: src_b}, reads=[(0x200100, 17)])[2],
                run_img(linked.image, 0x1754B0, {40: 0x200100, 41: 0x200000, 42: 17}, segs=linked.overflow_segments, ram={0x200000: src_b}, reads=[(0x200100, 17)])[2],
            )
            self.assertEqual(
                run_img(cms.data, 0x175560, {40: 0x200100, 41: 0xAB, 42: 23}, reads=[(0x200100, 32)])[2],
                run_img(linked.image, 0x175560, {40: 0x200100, 41: 0xAB, 42: 23}, segs=linked.overflow_segments, reads=[(0x200100, 32)])[2],
            )
            for dst, src, n in ((0x200000, 0x200003, 10), (0x200003, 0x200000, 10)):
                init = b"0123456789abcdefXYZ"
                self.assertEqual(
                    run_img(cms.data, 0x175620, {40: dst, 41: src, 42: n}, ram={0x200000: init}, reads=[(0x200000, 20)])[2],
                    run_img(linked.image, 0x175620, {40: dst, 41: src, 42: n}, segs=linked.overflow_segments, ram={0x200000: init}, reads=[(0x200000, 20)])[2],
                )
            self.assertEqual(
                run_img(linked.image, 0x175740, {40: 0x200000}, segs=linked.overflow_segments, ram={0x200000: b"Transmeta!\x00"})[0],
                10,
            )
            self.assertEqual(run_img(linked.image, 0x174CD0, {40: 100000, 41: 7}, segs=linked.overflow_segments)[0], 14285)
            self.assertEqual(run_img(linked.image, 0x174B20, {40: 100000, 41: 7}, segs=linked.overflow_segments)[0], 5)
            self.assertEqual(
                run_img(cms.data, 0x174928, {40: (-100000) & 0xFFFFFFFF, 41: 7})[0],
                run_img(linked.image, 0x174928, {40: (-100000) & 0xFFFFFFFF, 41: 7}, segs=linked.overflow_segments)[0],
            )
            # Note: CMS 4.3.0#7 0x174e80 computes the 64-bit product in (r27, r28) but its epilogue
            # only copies low 32 bits to r40 (clobbering r41 with sp+8). Verify exact low32 match
            # against CMS AND exact full 64-bit product from our C __muldi3!
            lo0, _, _ = run_img(cms.data, 0x174E80, {40: 0x3456789A, 41: 0x12, 42: 0xFEDCBA98, 43: 0})
            lo1, rg1, _ = run_img(linked.image, 0x174E80, {40: 0x3456789A, 41: 0x12, 42: 0xFEDCBA98, 43: 0}, segs=linked.overflow_segments)
            self.assertEqual(lo0, lo1)
            self.assertEqual(((rg1[41] & 0xFFFFFFFF) << 32) | lo1, (0x123456789A * 0xFEDCBA98) & ((1 << 64) - 1))
            for va in (0x174F60, 0x175200):
                lo0, rg0, _ = run_img(cms.data, va, {40: (10**12) & 0xFFFFFFFF, 41: (10**12) >> 32, 42: 1234567, 43: 0})
                lo1, rg1, _ = run_img(linked.image, va, {40: (10**12) & 0xFFFFFFFF, 41: (10**12) >> 32, 42: 1234567, 43: 0}, segs=linked.overflow_segments)
                self.assertEqual((lo0, rg0[41]), (lo1, rg1[41]))

            # Boot ROM 3/3 helpers
            boot = load_boot_image()
            boot_tree = Path(td) / "boot"
            generate_baseline_tree(boot, boot_tree, allow_any_path=True)
            blinked = build_ship_of_theseus(
                boot,
                boot_tree,
                [
                    COverrideSpec(
                        name="boot_helpers",
                        c_source=(c_dir / "boot_helpers.c").read_text(encoding="utf-8"),
                        opt_level="-O2",
                        commit=False,
                        preserve_guest=False,
                        iram_trampoline=False,
                    ),
                ],
                external_symbols={
                    "boot_state_47a00": 0x47A00,
                    "boot_reg_475d0": 0x475D0,
                    "boot_reg_47a04": 0x47A04,
                    "boot_buf_data_47a18": 0x47A18,
                },
                allow_any_path=True,
            )
            b_by_name = {r.name: r for r in blinked.overrides}
            self.assertEqual(len(b_by_name), 6)
            self.assertTrue(b_by_name["boot_zero_state"].identical)
            self.assertEqual(
                _exec_standalone(boot.data, base=boot.base, entry=0x0461C0, ram_init={0x479F8: b"\xFF" * 12}, read_ranges=[(0x479F8, 12)])[2],
                _exec_standalone(blinked.image, base=boot.base, entry=0x0461C0, code_segments=blinked.overflow_segments, ram_init={0x479F8: b"\xFF" * 12}, read_ranges=[(0x479F8, 12)])[2],
            )
            self.assertEqual(
                _exec_standalone(boot.data, base=boot.base, entry=0x0469C0, read_ranges=[(0x475D0, 4), (0x47A04, 4)])[2],
                _exec_standalone(blinked.image, base=boot.base, entry=0x0469C0, code_segments=blinked.overflow_segments, read_ranges=[(0x475D0, 4), (0x47A04, 4)])[2],
            )
            self.assertEqual(
                _exec_standalone(boot.data, base=boot.base, entry=0x046030, regs={40: 0x050100, 41: 0x050000, 42: 11}, ram_init={0x050000: b"HELLO WORLD"}, read_ranges=[(0x050100, 11)])[2],
                _exec_standalone(blinked.image, base=boot.base, entry=0x046030, code_segments=blinked.overflow_segments, regs={40: 0x050100, 41: 0x050000, 42: 11}, ram_init={0x050000: b"HELLO WORLD"}, read_ranges=[(0x050100, 11)])[2],
            )
            self.assertEqual(
                _exec_standalone(boot.data, base=boot.base, entry=0x046200, regs={40: 0x5A}, ram_init={0x47A00: struct.pack("<I", 7), 0x47A18: bytes(32)}, read_ranges=[(0x47A00, 4), (0x47A18, 16)])[2],
                _exec_standalone(blinked.image, base=boot.base, entry=0x046200, code_segments=blinked.overflow_segments, regs={40: 0x5A}, ram_init={0x47A00: struct.pack("<I", 7), 0x47A18: bytes(32)}, read_ranges=[(0x47A00, 4), (0x47A18, 16)])[2],
            )
            for n in (0, 1, 2, 3, 4):
                self.assertEqual(
                    _exec_standalone(boot.data, base=boot.base, entry=0x04A7B0, regs={40: 0x050000, 41: n}, ram_init={0x050000: bytes([0x12, 0x34, 0x56, 0x78])})[0],
                    _exec_standalone(blinked.image, base=boot.base, entry=0x04A7B0, code_segments=blinked.overflow_segments, regs={40: 0x050000, 41: n}, ram_init={0x050000: bytes([0x12, 0x34, 0x56, 0x78])})[0],
                )
                self.assertEqual(
                    _exec_standalone(boot.data, base=boot.base, entry=0x04AF58, regs={40: 0x050000, 41: n, 42: 0x12345678}, ram_init={0x050000: b"\xFF" * 8}, read_ranges=[(0x050000, 8)])[2],
                    _exec_standalone(blinked.image, base=boot.base, entry=0x04AF58, code_segments=blinked.overflow_segments, regs={40: 0x050000, 41: n, 42: 0x12345678}, ram_init={0x050000: b"\xFF" * 8}, read_ranges=[(0x050000, 8)])[2],
                )

    @unittest.skipUnless(
        (DEFAULT_EVIDENCE_DIR / "transmeta-flash-bank0-run1-20261213.bin").exists(),
        "Read-only VAIO flash dumps not present",
    )
    def test_ship_of_theseus_updater_crypto_sha1_bignum_dsa1024(self) -> None:
        import tempfile
        from tools.cms_lift.loader import IRAM_OVERLAYS, load_cms_image
        from tools.cms_lift.verify import run_tm5_function
        from tools.p95_cc.ship_of_theseus import (
            COverrideSpec,
            build_ship_of_theseus,
            generate_baseline_tree,
        )

        c_dir = REPO_ROOT / "tools" / "p95_cc" / "cms_c"
        with tempfile.TemporaryDirectory(prefix="p95_sot_crypto_") as td:
            cms = load_cms_image()
            cms_tree = Path(td) / "cms"
            generate_baseline_tree(cms, cms_tree, allow_any_path=True)
            linked = build_ship_of_theseus(
                cms,
                cms_tree,
                [
                    COverrideSpec(
                        name="sha1",
                        c_source=(c_dir / "sha1.c").read_text(encoding="utf-8"),
                        opt_level="-O2",
                        commit=True,
                        preserve_guest=False,
                        x86_flags=True,
                        iram_trampoline=True,
                    ),
                    COverrideSpec(
                        name="bignum",
                        c_source=(c_dir / "bignum.c").read_text(encoding="utf-8"),
                        opt_level="-O2",
                        commit=True,
                        preserve_guest=False,
                        x86_flags=True,
                        iram_trampoline=True,
                    ),
                ],
                external_symbols={
                    "cms_abort": 0x0AAC50,
                    "cms_bn_arena": 0x1BC974,
                    "cms_dsa_p": 0x179ED0,
                    "cms_dsa_q": 0x179EE0,
                    "cms_dsa_g": 0x179EF0,
                    "cms_dsa_y": 0x179F00,
                },
                allow_any_path=True,
            )
            by_name = {r.name: r for r in linked.overrides}
            self.assertEqual(len(by_name), 25)
            self.assertTrue(by_name["sha1_init"].identical)

            def exec_sot(pc: int, regs: dict[int, int], *, ram_patches=None, read_ranges=None, max_steps=2000000):
                sentinel = 0x002F8000
                mem = tm5.Memory()
                ram = bytearray(0x00300000 - cms.base)
                ram[: len(linked.image)] = linked.image
                if ram_patches:
                    for addr, data in ram_patches.items():
                        ram[addr - cms.base : addr - cms.base + len(data)] = data
                iram0_lo, iram0_hi, _ = IRAM_OVERLAYS[0]
                iram0_bytes = linked.image[iram0_lo - cms.base : iram0_hi - cms.base]
                mem.map(tm5.CODE, cms.base, linked.image)
                mem.map(tm5.CODE, tm5.IRAM_BASE, iram0_bytes)
                for seg_va, seg_bytes in linked.overflow_segments:
                    mem.map(tm5.CODE, seg_va, seg_bytes)
                    mem.map(tm5.RAM, seg_va, seg_bytes)
                mem.map(tm5.RAM, 0, bytes(0x1000))
                mem.map(tm5.RAM, cms.base, bytes(ram))

                init_regs = {i: 0 for i in range(62)}
                init_regs[47] = 0x002F0000
                init_regs.update(regs)
                init_csrs: dict[object, int] = {tm5.LINK: sentinel, (0x460, 0): 0x202, tm5.IRAM_IMAGE: 0}
                for idx, (qw,) in enumerate(struct.iter_unpack("<Q", iram0_bytes)):
                    init_csrs[(tm5.IRAM, idx)] = qw
                for bank in (4, 5):
                    for idx in range(256):
                        init_csrs[(tm5.LOCAL + bank, idx)] = 0

                cpu = tm5.CPU(mem, pc, regs=init_regs, csrs=init_csrs, sony=True)
                for _ in range(max_steps):
                    if cpu.pc == sentinel:
                        break
                    cpu.step()
                self.assertEqual(cpu.pc, sentinel)
                slices = {rng: mem.read(tm5.RAM, rng[0], rng[1]) for rng in (read_ranges or [])}
                return cpu.regs[40], slices

            # 1. SHA-1 (sha1_init + sha1_compress + sha1_final across 1-block & 2-block padding)
            ctx_addr, blk_addr = 0x2E0000, 0x2E0100
            _, sl_init = exec_sot(0x0AE690, {40: ctx_addr}, read_ranges=[(ctx_addr, 20)])
            iv = sl_init[(ctx_addr, 20)]
            for wc in (0, 3, 14, 15, 17):
                tb = struct.pack("<16I", *[0x61626364 + i * 0x01020304 for i in range(16)])
                ref = run_tm5_function(cms, 0x0AE700, {40: ctx_addr, 41: blk_addr, 42: wc}, ram_patches={ctx_addr: iv, blk_addr: tb}, read_ranges=[(ctx_addr, 20)])
                _, got_sl = exec_sot(0x0AE700, {40: ctx_addr, 41: blk_addr, 42: wc}, ram_patches={ctx_addr: iv, blk_addr: tb}, read_ranges=[(ctx_addr, 20)])
                self.assertEqual(got_sl[(ctx_addr, 20)], ref.mem_slices[(ctx_addr, 20)])

            # 2. Bignum (plus, minus, times, Knuth D divide, exp_rem, inverse_rem)
            def int_to_limbs(v: int) -> list[int]:
                out = []
                while v:
                    out.append(v & 0xFFFFFFFF)
                    v >>= 32
                return out or [0]

            def pack_bn(lptr: int, vals: list[int], cap: int = 16, sign: int = 1):
                length = 0 if (len(vals) == 1 and vals[0] == 0) else len(vals)
                return (
                    struct.pack("<IIiI", cap, length, sign, lptr),
                    struct.pack(f"<{cap}I", *(vals + [0] * (cap - len(vals)))),
                )

            def read_bn(db: bytes, lb: bytes) -> int:
                _, length, sign, _ = struct.unpack_from("<IIiI", db, 0)
                val = sum(struct.unpack_from("<I", lb, i * 4)[0] << (32 * i) for i in range(length))
                return val if sign >= 0 else -val

            arena_hdr = struct.pack("<3I", 0x2E4000, 0x2E4000, 0x2EC000)
            bn_dst, bn_a, bn_b, bn_c, bn_rem = 0x2E1000, 0x2E1020, 0x2E1040, 0x2E1060, 0x2E1080
            l_dst, l_a, l_b, l_c, l_rem = 0x2E1100, 0x2E1300, 0x2E1500, 0x2E1700, 0x2E1900

            a_int = 0x123456789ABCDEF123456789
            b_int = 0x0FEDCBA9876543210FEDCBA9
            m_int = 0xFFFFFFFF000000010000000000000001
            dd, ld = pack_bn(l_dst, [0], 16)
            da, la = pack_bn(l_a, int_to_limbs(a_int), 8)
            db, lb = pack_bn(l_b, int_to_limbs(b_int), 8)
            dc, lc = pack_bn(l_c, int_to_limbs(m_int), 8)
            dr, lr = pack_bn(l_rem, [0], 16)
            base_p = {0x1BC974: arena_hdr, bn_dst: dd, l_dst: ld, bn_a: da, l_a: la, bn_b: db, l_b: lb, bn_c: dc, l_c: lc, bn_rem: dr, l_rem: lr}

            for va, exp_v in ((0x0AF9B0, a_int + b_int), (0x0AFB90, a_int - b_int), (0x0AFD30, a_int * b_int)):
                _, sl = exec_sot(va, {40: bn_dst, 41: bn_a, 42: bn_b}, ram_patches=base_p, read_ranges=[(bn_dst, 16), (l_dst, 64)])
                self.assertEqual(read_bn(sl[(bn_dst, 16)], sl[(l_dst, 64)]), exp_v)

            _, sl = exec_sot(0x0B0140, {40: bn_dst, 41: bn_rem, 42: bn_a, 43: bn_b}, ram_patches=base_p, read_ranges=[(bn_dst, 16), (l_dst, 64), (bn_rem, 16), (l_rem, 64)])
            self.assertEqual(read_bn(sl[(bn_dst, 16)], sl[(l_dst, 64)]), a_int // b_int)
            self.assertEqual(read_bn(sl[(bn_rem, 16)], sl[(l_rem, 64)]), a_int % b_int)

            de, le = pack_bn(l_b, [17], 4)
            p_exp = dict(base_p)
            p_exp[bn_b], p_exp[l_b] = de, le
            _, sl = exec_sot(0x0B0B30, {40: bn_dst, 41: bn_a, 42: bn_b, 43: bn_c}, ram_patches=p_exp, read_ranges=[(bn_dst, 16), (l_dst, 64)])
            self.assertEqual(read_bn(sl[(bn_dst, 16)], sl[(l_dst, 64)]), pow(a_int, 17, m_int))

            da_i, la_i = pack_bn(l_a, [17], 4)
            dm_i, lm_i = pack_bn(l_b, [0xFFFFFFFB], 4)
            p_inv = dict(base_p)
            p_inv[bn_a], p_inv[l_a], p_inv[bn_b], p_inv[l_b] = da_i, la_i, dm_i, lm_i
            _, sl = exec_sot(0x0B1398, {40: bn_dst, 41: bn_a, 42: bn_b}, ram_patches=p_inv, read_ranges=[(bn_dst, 16), (l_dst, 64)])
            self.assertEqual(read_bn(sl[(bn_dst, 16)], sl[(l_dst, 64)]), pow(17, -1, 0xFFFFFFFB))

            # 2b. Remaining bignum primitives (times_step, less_shifted, minus_scaled, gcd)
            d_ts, l_ts = pack_bn(l_dst, [0x11111111, 0x22222222, 0x33333333, 0, 0], 8)
            d_ts = struct.pack("<IIiI", 8, 5, 1, l_dst)
            d_s, l_s = pack_bn(l_a, [0xDEADBEEF, 0xCAFEBABE, 0x80000001], 8)
            p_ts = {0x1BC974: arena_hdr, bn_dst: d_ts, l_dst: l_ts, bn_a: d_s, l_a: l_s}
            _, sl_ts = exec_sot(0x0AF160, {40: bn_dst, 41: 0xFEDCBA98, 42: bn_a, 43: 1}, ram_patches=p_ts, read_ranges=[(bn_dst, 16), (l_dst, 32)])
            exp_ts = (0x11111111 + (0x22222222 << 32) + (0x33333333 << 64)) + (((0xDEADBEEF + (0xCAFEBABE << 32) + (0x80000001 << 64)) * 0xFEDCBA98) << 32)
            self.assertEqual(read_bn(sl_ts[(bn_dst, 16)], sl_ts[(l_dst, 32)]), exp_ts)

            for av, bv, sh in (([1, 2, 3], [2, 3], 1), ([1, 2, 3], [2, 4], 1), ([1, 2], [1, 2, 3], 0)):
                da_ls, la_ls = pack_bn(l_a, av, 8)
                db_ls, lb_ls = pack_bn(l_b, bv, 8)
                p_ls = {bn_a: da_ls, l_a: la_ls, bn_b: db_ls, l_b: lb_ls}
                ref_ls = run_tm5_function(cms, 0x0AFE90, {40: bn_a, 41: bn_b, 42: sh}, ram_patches=p_ls)
                ret_ls, _ = exec_sot(0x0AFE90, {40: bn_a, 41: bn_b, 42: sh}, ram_patches=p_ls)
                self.assertEqual(ret_ls, ref_ls.ret)

            da_ms, la_ms = pack_bn(l_a, [0x55555555, 0x10000000, 0x00000000, 0x00000005], 8)
            db_ms, lb_ms = pack_bn(l_b, [0x20000000, 0x00000001], 8)
            p_ms = {0x1BC974: arena_hdr, bn_a: da_ms, l_a: la_ms, bn_b: db_ms, l_b: lb_ms}
            ref_ms = run_tm5_function(cms, 0x0AFF60, {40: bn_a, 41: bn_b, 42: 1}, ram_patches=p_ms, read_ranges=[(bn_a, 16), (l_a, 32)])
            _, got_ms = exec_sot(0x0AFF60, {40: bn_a, 41: bn_b, 42: 1}, ram_patches=p_ms, read_ranges=[(bn_a, 16), (l_a, 32)])
            self.assertEqual(got_ms[(bn_a, 16)], ref_ms.mem_slices[(bn_a, 16)])
            self.assertEqual(got_ms[(l_a, 32)], ref_ms.mem_slices[(l_a, 32)])

            a_g, b_g = 0x123456789ABCDEF12345, 0x0FEDCBA987654321
            dg, lg = pack_bn(l_dst, [0], 16)
            du, lu = pack_bn(l_a, [0], 16)
            dv, lv = pack_bn(l_b, [0], 16)
            da_g, la_g = pack_bn(l_c, int_to_limbs(a_g), 16)
            db_g, lb_g = pack_bn(l_rem, int_to_limbs(b_g), 16)
            p_g = {0x1BC974: arena_hdr, bn_dst: dg, l_dst: lg, bn_a: du, l_a: lu, bn_b: dv, l_b: lv, bn_c: da_g, l_c: la_g, bn_rem: db_g, l_rem: lb_g}
            rr_g = [(bn_dst, 16), (l_dst, 64), (bn_a, 16), (l_a, 64), (bn_b, 16), (l_b, 64)]
            _, sl_g = exec_sot(0x0B0F60, {40: bn_dst, 41: bn_a, 42: bn_b, 43: bn_c, 44: bn_rem}, ram_patches=p_g, read_ranges=rr_g)
            gv = read_bn(sl_g[(bn_dst, 16)], sl_g[(l_dst, 64)])
            uv = read_bn(sl_g[(bn_a, 16)], sl_g[(l_a, 64)])
            vv = read_bn(sl_g[(bn_b, 16)], sl_g[(l_b, 64)])
            self.assertEqual(gv, 15)
            self.assertEqual(uv * a_g + vv * b_g, gv)

            # 3. End-to-end 1024-bit DSA signature verification over the real CMS (p, q, g) group
            def read_ro_bn(va: int) -> int:
                _, length, _, lptr = struct.unpack_from("<IIiI", cms.read_bytes(va, 16), 0)
                lb_ro = cms.read_bytes(lptr, length * 4)
                return sum(struct.unpack_from("<I", lb_ro, i * 4)[0] << (32 * i) for i in range(length))

            p_val, q_val, g_val = read_ro_bn(0x179ED0), read_ro_bn(0x179EE0), read_ro_bn(0x179EF0)
            y_limbs_va = struct.unpack_from("<IIiI", cms.read_bytes(0x179F00, 16), 0)[3]
            x_test = 0x123456789ABCDEF0123456789ABCDEF01234567 % (q_val - 2) + 1
            y_test = pow(g_val, x_test, p_val)
            u1, u2 = 3, 5
            k_equiv = (u1 + x_test * u2) % q_val
            r_sig = pow(g_val, k_equiv, p_val) % q_val
            s_sig = (r_sig * pow(u2, -1, q_val)) % q_val
            h_test = (u1 * s_sig) % q_val
            yl = int_to_limbs(y_test)
            yl_b = struct.pack("<32I", *(yl + [0] * (32 - len(yl))))
            dh, lh = pack_bn(l_a, int_to_limbs(h_test), 5)
            drs, lrs = pack_bn(l_b, int_to_limbs(r_sig), 5)
            dss, lss = pack_bn(l_c, int_to_limbs(s_sig), 5)
            p_dsa = {0x1BC974: arena_hdr, y_limbs_va: yl_b, bn_a: dh, l_a: lh, bn_b: drs, l_b: lrs, bn_c: dss, l_c: lss}

            ret_ok, _ = exec_sot(0x0AE840, {40: bn_a, 41: bn_b, 42: bn_c}, ram_patches=p_dsa)
            self.assertEqual(ret_ok, 1)
            dh_t, lh_t = pack_bn(l_a, int_to_limbs(((u1 + 1) * s_sig) % q_val), 5)
            p_t = dict(p_dsa)
            p_t[bn_a], p_t[l_a] = dh_t, lh_t
            ret_bad, _ = exec_sot(0x0AE840, {40: bn_a, 41: bn_b, 42: bn_c}, ram_patches=p_t)
            self.assertEqual(ret_bad, 0)

    def test_exact_sha256_preserved_with_all_100pct_c_functions(self):
        """Swapping 11 CMS + 1 Boot ROM 100%-exact pure-C functions compiled by real
        GNU GCC 3.0.4 into the symbolic baseline tree preserves the EXACT SHA-256
        of both full images (0 bytes changed out of 1,165,345 B + 29,472 B)!
        """
        if not DEFAULT_CC1.exists():
            self.skipTest("GCC 3.0.4 p95 cc1 not built")
        try:
            from tools.cms_lift.loader import (
                BOOT_EXPECTED_SHA256,
                CMS_EXPECTED_SHA256,
                load_boot_image,
                load_cms_image,
            )
            cms = load_cms_image()
            boot = load_boot_image()
        except FileNotFoundError:
            self.skipTest("VAIO flash dumps not present")

        import tempfile
        from tools.p95_cc.ship_of_theseus import COverrideSpec, build_ship_of_theseus

        c_dir = Path(__file__).resolve().parent / "cms_c"
        with tempfile.TemporaryDirectory() as td:
            cms_tree = Path(td) / "cms_tree"
            boot_tree = Path(td) / "boot_tree"
            cms_linked = build_ship_of_theseus(
                cms,
                cms_tree,
                [
                    COverrideSpec(
                        name="cms_leaf_exact_p1",
                        c_source=(c_dir / "cms_leaf_exact_p1.c").read_text(encoding="utf-8"),
                        opt_level="-O2",
                        commit=True,
                        preserve_guest=False,
                        x86_flags=True,
                        iram_trampoline=True,
                    ),
                    COverrideSpec(
                        name="cms_leaf_exact_p2",
                        c_source=(c_dir / "cms_leaf_exact_p2.c").read_text(encoding="utf-8"),
                        opt_level="-O2",
                        commit=True,
                        preserve_guest=True,
                        x86_flags=False,
                        iram_trampoline=False,
                    ),
                    COverrideSpec(
                        name="sha1_exact",
                        c_source=(c_dir / "sha1.c").read_text(encoding="utf-8"),
                        opt_level="-O2",
                        commit=True,
                        preserve_guest=False,
                        x86_flags=True,
                        iram_trampoline=True,
                        only_functions={"sha1_init"},
                    ),
                    COverrideSpec(
                        name="libgcc_exact",
                        c_source=(c_dir / "libgcc_mem.c").read_text(encoding="utf-8"),
                        opt_level="-O2",
                        commit=True,
                        preserve_guest=True,
                        x86_flags=False,
                        iram_trampoline=False,
                        only_functions={"__get_cms_version_ptr"},
                    ),
                    COverrideSpec(
                        name="hal_exact",
                        c_source=(c_dir / "hal_cpuid.c").read_text(encoding="utf-8"),
                        opt_level="-O2",
                        commit=False,
                        preserve_guest=True,
                        x86_flags=False,
                        iram_trampoline=True,
                        only_functions={"fn_0a7c10"},
                    ),
                ],
                external_symbols={
                    "cms_version_ptr_global": 0x1A89C8,
                    "fn_0a0730": 0x0A0730,
                    "g_opt_flag_1c81f8": 0x1C81F8,
                    "g_opt_1c81f0": 0x1C81F0,
                    "g_sched_1cca00": 0x1CCA00,
                    "g_sched_1a91a0": 0x1A91A0,
                    "g_sched_1a9900": 0x1A9900,
                    "g_sched_1aa0c0": 0x1AA0C0,
                    "fn_0e5920": 0x0E5920,
                    "g_tcache_256418": 0x256418,
                    "cpuid_std_table": 0x00183980,
                    "cpuid_ext_table": 0x001839C0,
                    "cpuid_tm_table": 0x00183A30,
                },
                allow_any_path=True,
            )
            self.assertEqual(len(cms_linked.overrides), 15)
            for rep in cms_linked.overrides:
                self.assertTrue(rep.identical, f"{rep.name} not 100% byte-exact: {rep.exact_bytes}/{rep.total_bytes}")
            self.assertEqual(cms_linked.sha256, CMS_EXPECTED_SHA256)
            self.assertEqual(cms_linked.image, cms.data)

            boot_linked = build_ship_of_theseus(
                boot,
                boot_tree,
                [
                    COverrideSpec(
                        name="boot_exact",
                        c_source=(c_dir / "boot_helpers.c").read_text(encoding="utf-8"),
                        opt_level="-O2",
                        commit=False,
                        preserve_guest=False,
                        iram_trampoline=False,
                        only_functions={"boot_zero_state"},
                    ),
                ],
                external_symbols={
                    "boot_state_47a00": 0x47A00,
                    "boot_reg_475d0": 0x475D0,
                    "boot_reg_47a04": 0x47A04,
                    "boot_buf_data_47a18": 0x47A18,
                },
                allow_any_path=True,
            )
            self.assertEqual(len(boot_linked.overrides), 1)
            self.assertTrue(boot_linked.overrides[0].identical)
            self.assertEqual(boot_linked.sha256, BOOT_EXPECTED_SHA256)
            self.assertEqual(boot_linked.image, boot.data)

    def test_ship_of_theseus_tcache_helpers_in_tm5(self):
        """Differentially verify clean-room C 07_tcache_gc helpers in tm5/tm5.py."""
        if not DEFAULT_CC1.exists():
            self.skipTest("GCC 3.0.4 p95 cc1 not built")
        try:
            from tools.cms_lift.loader import load_cms_image
            cms = load_cms_image()
        except FileNotFoundError:
            self.skipTest("VAIO flash dumps not present")

        from tools.cms_lift.verify import run_tm5_function
        import tempfile
        from tools.p95_cc.ship_of_theseus import COverrideSpec, build_ship_of_theseus

        c_dir = Path(__file__).resolve().parent / "cms_c"
        with tempfile.TemporaryDirectory() as td:
            linked = build_ship_of_theseus(
                cms,
                Path(td) / "cms_tree",
                [
                    COverrideSpec(
                        name="cms_leaf_exact_p2",
                        c_source=(c_dir / "cms_leaf_exact_p2.c").read_text(encoding="utf-8"),
                        opt_level="-O2",
                        commit=True,
                        preserve_guest=True,
                        x86_flags=False,
                        iram_trampoline=False,
                    ),
                    COverrideSpec(
                        name="tcache_helpers",
                        c_source=(c_dir / "tcache_helpers.c").read_text(encoding="utf-8"),
                        opt_level="-O2",
                        commit=True,
                        preserve_guest=True,
                        x86_flags=False,
                        iram_trampoline=False,
                    ),
                ],
                external_symbols={
                    "g_tcache_256418": 0x256418,
                    "g_tcache_242a9c": 0x242A9C,
                    "g_tcache_0f4a30": 0x0F4A30,
                    "g_tcache_2563f0": 0x2563F0,
                    "fn_0eb750": 0x0EB750,
                },
                override_va_map={"fn_0ef230": (0x0EF230, 32)},
                allow_any_path=True,
            )
            by_name = {r.name: r for r in linked.overrides}
            self.assertEqual(len(by_name), 6)
            for rep in linked.overrides:
                self.assertEqual(rep.placement, "in-place", f"{rep.name} should fit in-place")
            self.assertTrue(by_name["fn_0f11f0"].identical)
            self.assertTrue(by_name["fn_0f5190"].identical)
            self.assertGreaterEqual(by_name["fn_0ef230"].byte_match_pct, 90.0)

            sot_img = type(cms)(
                name=cms.name,
                base=cms.base,
                code_start=cms.code_start,
                code_end=cms.code_end,
                data=linked.image,
                sha256=linked.sha256,
            )
            # Differential verify fn_0ef230 (low-24-bit test) and fn_0ef250 (5-slot struct clear)
            for word in (0x00000000, 0xFF000000, 0x00000001, 0x00ABCDEF, 0xFFFFFFFF):
                p = {0x2E0000: struct.pack("<I", word)}
                ref = run_tm5_function(cms, 0x0EF230, {40: 0x2E0000}, ram_patches=p)
                got = run_tm5_function(sot_img, 0x0EF230, {40: 0x2E0000}, ram_patches=p)
                self.assertEqual(got.ret, ref.ret)
            init_slots = b"\xAA" * 40
            ref2 = run_tm5_function(cms, 0x0EF250, {}, ram_patches={0x2563F0: init_slots}, read_ranges=[(0x2563F0, 40)])
            got2 = run_tm5_function(sot_img, 0x0EF250, {}, ram_patches={0x2563F0: init_slots}, read_ranges=[(0x2563F0, 40)])
            self.assertEqual(got2.mem_slices[(0x2563F0, 40)], ref2.mem_slices[(0x2563F0, 40)])
            ref3 = run_tm5_function(cms, 0x0F3650, {}, ram_patches={0x242A9C: b"\x55" * 0x1308}, read_ranges=[(0x242A9C, 0x1308)])
            got3 = run_tm5_function(sot_img, 0x0F3650, {}, ram_patches={0x242A9C: b"\x55" * 0x1308}, read_ranges=[(0x242A9C, 0x1308)])
            self.assertEqual(got3.mem_slices[(0x242A9C, 0x1308)], ref3.mem_slices[(0x242A9C, 0x1308)])

    def test_ship_of_theseus_hal_cpuid_in_tm5(self):
        """Differentially verify clean-room C 02_hal_cpuid_msr (cpuid_handler + fn_0a7c10)
        across all 23 standard/extended/Transmeta CPUID leaves in tm5/tm5.py."""
        if not DEFAULT_CC1.exists():
            self.skipTest("GCC 3.0.4 p95 cc1 not built")
        try:
            from tools.cms_lift.loader import load_cms_image
            cms = load_cms_image()
        except FileNotFoundError:
            self.skipTest("VAIO flash dumps not present")

        import tempfile
        from tools.cms_lift.symbols import IRAM_OVERLAYS
        from tools.cms_lift.verify import run_tm5_function
        from tools.p95_cc.ship_of_theseus import COverrideSpec, build_ship_of_theseus

        c_dir = Path(__file__).resolve().parent / "cms_c"
        with tempfile.TemporaryDirectory() as td:
            linked = build_ship_of_theseus(
                cms,
                Path(td) / "cms_tree",
                [
                    COverrideSpec(
                        name="hal_cpuid",
                        c_source=(c_dir / "hal_cpuid.c").read_text(encoding="utf-8"),
                        opt_level="-O2",
                        commit=False,
                        preserve_guest=True,
                        x86_flags=False,
                        iram_trampoline=True,
                    ),
                ],
                external_symbols={
                    "cpuid_std_table": 0x00183980,
                    "cpuid_ext_table": 0x001839C0,
                    "cpuid_tm_table": 0x00183A30,
                },
                override_va_map={"cpuid_handler": (0x0A6820, 0x0A6950 - 0x0A6820)},
                allow_any_path=True,
            )
            by_name = {r.name: r for r in linked.overrides}
            self.assertEqual(len(by_name), 2)
            self.assertEqual(by_name["cpuid_handler"].placement, "in-place")
            self.assertTrue(by_name["fn_0a7c10"].identical)

            def exec_sot(pc: int, regs: dict[int, int], ram_patches: dict[int, bytes]):
                sentinel = 0x002F8000
                mem = tm5.Memory()
                ram = bytearray(0x00300000 - cms.base)
                ram[: len(linked.image)] = linked.image
                for addr, data in ram_patches.items():
                    ram[addr - cms.base : addr - cms.base + len(data)] = data
                iram0_lo, iram0_hi, _ = IRAM_OVERLAYS[0]
                iram0_bytes = linked.image[iram0_lo - cms.base : iram0_hi - cms.base]
                mem.map(tm5.CODE, cms.base, linked.image)
                mem.map(tm5.CODE, tm5.IRAM_BASE, iram0_bytes)
                for seg_va, seg_bytes in linked.overflow_segments:
                    mem.map(tm5.CODE, seg_va, seg_bytes)
                    mem.map(tm5.RAM, seg_va, seg_bytes)
                mem.map(tm5.RAM, 0, bytes(0x1000))
                mem.map(tm5.RAM, cms.base, bytes(ram))
                init_regs = {i: 0 for i in range(62)}
                init_regs[47] = 0x002F0000
                init_regs.update(regs)
                init_csrs: dict[object, int] = {tm5.LINK: sentinel, (0x460, 0): 0x202, tm5.IRAM_IMAGE: 0}
                for idx, (qw,) in enumerate(struct.iter_unpack("<Q", iram0_bytes)):
                    init_csrs[(tm5.IRAM, idx)] = qw
                for bank in (4, 5):
                    for idx in range(256):
                        init_csrs[(tm5.LOCAL + bank, idx)] = 0
                cpu = tm5.CPU(mem, pc, regs=init_regs, csrs=init_csrs, sony=True)
                for _ in range(100000):
                    if cpu.pc == sentinel:
                        break
                    cpu.step()
                self.assertEqual(cpu.pc, sentinel)
                return cpu.regs

            leaves = (
                0x00000000, 0x00000001, 0x00000002, 0x00000003, 0x00000004,
                0x80000000, 0x80000001, 0x80000002, 0x80000003, 0x80000004,
                0x80000005, 0x80000006, 0x80000007,
                0x80860000, 0x80860001, 0x80860002, 0x80860003, 0x80860004,
                0x80860005, 0x80860006, 0x80860007, 0x80860008, 0xDEADBEEF,
            )
            oem_patch = {0x24BE24: struct.pack("<I", 0x2E4000)}
            for leaf in leaves:
                init_r = {0: leaf, 1: 0x11111111, 2: 0x22222222, 3: 0x33333333, 25: 0xCAFE0025, 26: 0xCAFE0026}
                for gr in range(4, 25):
                    init_r[gr] = 0xA0000000 + gr
                ref = run_tm5_function(cms, 0x0A6820, init_r, ram_patches=oem_patch)
                got_r = exec_sot(0x0A6820, init_r, ram_patches=oem_patch)
                self.assertEqual(
                    (got_r[0], got_r[3], got_r[1], got_r[2]),
                    (ref.regs[0], ref.regs[3], ref.regs[1], ref.regs[2]),
                    f"CPUID leaf 0x{leaf:08x} mismatch",
                )
                for gr in list(range(4, 25)) + [25, 26]:
                    self.assertEqual(got_r[gr], init_r[gr], f"CPUID leaf 0x{leaf:08x} clobbered r{gr}")

    def test_ship_of_theseus_cms_utils_in_tm5(self):
        """Differentially verify clean-room C utility functions (ceil_log2, bitset
        set/clear, big-endian N-byte read/write) across 06/11/13 subsystems in tm5.py."""
        if not DEFAULT_CC1.exists():
            self.skipTest("GCC 3.0.4 p95 cc1 not built")
        try:
            from tools.cms_lift.loader import load_cms_image
            cms = load_cms_image()
        except FileNotFoundError:
            self.skipTest("VAIO flash dumps not present")

        import tempfile
        from tools.cms_lift.symbols import IRAM_OVERLAYS
        from tools.cms_lift.verify import run_tm5_function
        from tools.p95_cc.ship_of_theseus import COverrideSpec, build_ship_of_theseus

        c_dir = Path(__file__).resolve().parent / "cms_c"
        with tempfile.TemporaryDirectory() as td:
            linked = build_ship_of_theseus(
                cms,
                Path(td) / "cms_tree",
                [
                    COverrideSpec(
                        name="cms_utils_p1",
                        c_source=(c_dir / "cms_utils.c").read_text(encoding="utf-8"),
                        opt_level="-O2",
                        commit=True,
                        preserve_guest=False,
                        x86_flags=True,
                        iram_trampoline=True,
                    ),
                    COverrideSpec(
                        name="cms_utils_p2",
                        c_source="#define P95_PARTITION2 1\n" + (c_dir / "cms_utils.c").read_text(encoding="utf-8"),
                        opt_level="-O2",
                        commit=True,
                        preserve_guest=True,
                        x86_flags=False,
                        iram_trampoline=False,
                    ),
                ],
                external_symbols={
                    "g_bitset_1f9eb0": 0x1F9EB0,
                    "g_bitset_1f9eb8": 0x1F9EB8,
                },
                allow_any_path=True,
            )
            self.assertEqual(len(linked.overrides), 6)

            def exec_sot(pc: int, regs: dict[int, int], ram_patches=None, read_ranges=None):
                sentinel = 0x002F8000
                mem = tm5.Memory()
                ram = bytearray(0x00300000 - cms.base)
                ram[: len(linked.image)] = linked.image
                for addr, data in (ram_patches or {}).items():
                    ram[addr - cms.base : addr - cms.base + len(data)] = data
                iram0_lo, iram0_hi, _ = IRAM_OVERLAYS[0]
                iram0_bytes = linked.image[iram0_lo - cms.base : iram0_hi - cms.base]
                mem.map(tm5.CODE, cms.base, linked.image)
                mem.map(tm5.CODE, tm5.IRAM_BASE, iram0_bytes)
                for seg_va, seg_bytes in linked.overflow_segments:
                    mem.map(tm5.CODE, seg_va, seg_bytes)
                    mem.map(tm5.RAM, seg_va, seg_bytes)
                mem.map(tm5.RAM, 0, bytes(0x1000))
                mem.map(tm5.RAM, cms.base, bytes(ram))
                init_r = {i: 0 for i in range(62)}
                init_r[47] = 0x002F0000
                init_r.update(regs)
                init_csrs: dict[object, int] = {tm5.LINK: sentinel, (0x460, 0): 0x202, tm5.IRAM_IMAGE: 0}
                for idx, (qw,) in enumerate(struct.iter_unpack("<Q", iram0_bytes)):
                    init_csrs[(tm5.IRAM, idx)] = qw
                cpu = tm5.CPU(mem, pc, regs=init_r, csrs=init_csrs, sony=True)
                for _ in range(50000):
                    if cpu.pc == sentinel:
                        break
                    cpu.step()
                self.assertEqual(cpu.pc, sentinel)
                return cpu.regs[40], {rng: mem.read(tm5.RAM, rng[0], rng[1]) for rng in (read_ranges or [])}

            # 1. fn_0ddd60 (ceil_log2)
            for x in (0, 1, 2, 3, 4, 5, 16, 17, 1024, 1025):
                ref = run_tm5_function(cms, 0x0DDD60, {40: x})
                got_v, _ = exec_sot(0x0DDD60, {40: x})
                self.assertEqual(got_v, ref.ret, f"ceil_log2({x}) mismatch")

            # 2. fn_1376c8, fn_13ac10, fn_13ac70 (bitset set / bounded set / bounded clear)
            for idx in (0, 7, 31, 32, 63):
                ref = run_tm5_function(cms, 0x1376C8, {40: idx}, ram_patches={0x1F9EB0: bytes(8)}, read_ranges=[(0x1F9EB0, 8)])
                _, sl = exec_sot(0x1376C8, {40: idx}, ram_patches={0x1F9EB0: bytes(8)}, read_ranges=[(0x1F9EB0, 8)])
                self.assertEqual(sl[(0x1F9EB0, 8)], ref.mem_slices[(0x1F9EB0, 8)])
            for idx in (0, 31, 32, 63, 64, 100):
                ref_s = run_tm5_function(cms, 0x13AC10, {40: idx}, ram_patches={0x1F9EB8: bytes(8)}, read_ranges=[(0x1F9EB8, 8)])
                _, sl_s = exec_sot(0x13AC10, {40: idx}, ram_patches={0x1F9EB8: bytes(8)}, read_ranges=[(0x1F9EB8, 8)])
                self.assertEqual(sl_s[(0x1F9EB8, 8)], ref_s.mem_slices[(0x1F9EB8, 8)])
                ref_c = run_tm5_function(cms, 0x13AC70, {40: idx}, ram_patches={0x1F9EB8: b"\xFF" * 8}, read_ranges=[(0x1F9EB8, 8)])
                _, sl_c = exec_sot(0x13AC70, {40: idx}, ram_patches={0x1F9EB8: b"\xFF" * 8}, read_ranges=[(0x1F9EB8, 8)])
                self.assertEqual(sl_c[(0x1F9EB8, 8)], ref_c.mem_slices[(0x1F9EB8, 8)])

            # 3. fn_1616d0 & fn_161e78 (big-endian N-byte read/write)
            for n in (0, 1, 2, 3, 4):
                buf = bytes([0x12, 0x34, 0x56, 0x78])
                ref_r = run_tm5_function(cms, 0x1616D0, {40: 0x2E0000, 41: n}, ram_patches={0x2E0000: buf})
                got_r, _ = exec_sot(0x1616D0, {40: 0x2E0000, 41: n}, ram_patches={0x2E0000: buf})
                self.assertEqual(got_r, ref_r.ret)
                ref_w = run_tm5_function(cms, 0x161E78, {40: 0x2E0000, 41: n, 42: 0x12345678}, ram_patches={0x2E0000: b"\xFF" * 8}, read_ranges=[(0x2E0000, 8)])
                _, sl_w = exec_sot(0x161E78, {40: 0x2E0000, 41: n, 42: 0x12345678}, ram_patches={0x2E0000: b"\xFF" * 8}, read_ranges=[(0x2E0000, 8)])
                self.assertEqual(sl_w[(0x2E0000, 8)], ref_w.mem_slices[(0x2E0000, 8)])

    def test_automated_c_reconstructor_exact_sha256_tree(self):
        """Automated P95-to-C reconstructor sweeps all 1,101 CMS + 40 Boot ROM functions,
        auto-lifts >= 16 100%-exact zero-asm C functions, builds a standalone Makefile tree,
        and verifies 100.000000% exact SHA-256 rebuild of both images via GNU GCC 3.0.4."""
        if not DEFAULT_CC1.exists():
            self.skipTest("GCC 3.0.4 p95 cc1 not built")
        try:
            from tools.cms_lift.loader import (
                BOOT_EXPECTED_SHA256,
                CMS_EXPECTED_SHA256,
                load_boot_image,
                load_cms_image,
            )
            cms = load_cms_image()
            boot = load_boot_image()
        except FileNotFoundError:
            self.skipTest("VAIO flash dumps not present")

        import tempfile
        from tools.p95_cc.cms_c_reconstruct import build_reconstructed_tree, verify_reconstructed_tree

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "reconstructed"
            rep = build_reconstructed_tree(cms, boot, out_dir, allow_any_path=True)
            self.assertTrue(rep["cms"]["exact_sha256_match"])
            self.assertTrue(rep["boot"]["exact_sha256_match"])
            self.assertGreaterEqual(rep["cms"]["exact_c_functions_count"], 15)
            self.assertGreaterEqual(rep["boot"]["exact_c_functions_count"], 1)
            self.assertTrue((out_dir / "Makefile").exists())
            cms_sha, boot_sha = verify_reconstructed_tree(out_dir)
            self.assertEqual(cms_sha, CMS_EXPECTED_SHA256)
            self.assertEqual(boot_sha, BOOT_EXPECTED_SHA256)


if __name__ == "__main__":
    unittest.main()
