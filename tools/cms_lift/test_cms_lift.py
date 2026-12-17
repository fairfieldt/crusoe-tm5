"""Clean-room unit tests and evidence-backed differential tests for tools/cms_lift."""

from __future__ import annotations

import ctypes
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from .cfg import analyze_program
from .codegen import emit_function_c, emit_module_c
from .flatten import TempDecl, flatten_block, structure_function
from .isa import decode_bundle, format_bundle
from .loader import (
    DEFAULT_EVIDENCE_DIR,
    BinaryImage,
    load_boot_image,
    load_cms_image,
    load_isa_table,
)
from .symbols import CMS_SUBSYSTEMS, build_map_data, recover_symbols
from .verify import (
    RUNTIME_DIR,
    verify_crypto_subsystem,
    verify_hal_cpuid_subsystem,
    verify_libgcc_subsystem,
    verify_tcache_gc_subsystem,
)


def _has_evidence() -> bool:
    return (DEFAULT_EVIDENCE_DIR / "transmeta-flash-bank0-run1-20261213.bin").is_file()


def _enc_alu(op: int, d: int, x: int, y_or_imm: int, *, imm: bool = False, width: int = 3) -> int:
    if imm:
        return (op << 20) | (d << 14) | (x << 8) | (y_or_imm & 0xFF)
    return (op << 20) | (d << 14) | (x << 8) | (y_or_imm << 2) | (width & 3)


def _bundle_alu_pair(alu1: int, alu0: int, *, commit: bool = True) -> tuple[int, int]:
    """Form 2: (alu1, alu0) with form bits [30:29] = 2 and optional CMIT bit 31."""
    b = (alu0 & 0x1FFFFFFF) | (2 << 29) | ((1 << 31) if commit else 0)
    return (alu1, b)


def _bundle_bru_alu0(bru: int, alu0: int, *, commit: bool = True) -> tuple[int, int]:
    """Form 3: (bru, alu0) with form bits [30:29] = 3 and optional CMIT bit 31."""
    b = (alu0 & 0x1FFFFFFF) | (3 << 29) | ((1 << 31) if commit else 0)
    return (bru, b)


def _bundle_lit_alu0(lit: int, alu0: int, *, commit: bool = True) -> tuple[int, int]:
    """Form 2 with 32-bit literal in word 0 and ALU0 imm-lit op in word 1."""
    b = (alu0 & 0x1FFFFFFF) | (2 << 29) | ((1 << 31) if commit else 0)
    return (lit & 0xFFFFFFFF, b)


class TestIsaAndDecoder(unittest.TestCase):
    """Clean-room tests requiring NO proprietary evidence."""

    def test_embedded_isa_table_has_249_mnemonics(self) -> None:
        isa = load_isa_table()
        self.assertEqual(len(isa.entries), 249)
        self.assertIn("ADD", isa.by_mnemonic)
        self.assertIn("ASUB", isa.by_mnemonic)
        self.assertIn("SH2ADD", isa.by_mnemonic)
        self.assertIn("IMULUS", isa.by_mnemonic)
        self.assertIn("RDCSR", isa.by_mnemonic)
        self.assertIn("WRCSR", isa.by_mnemonic)
        self.assertIn("SHLD", isa.by_mnemonic)
        self.assertIn("CATNE20", isa.by_mnemonic)

    def test_decode_nop_and_commit(self) -> None:
        nop = 0x14800003
        bnd = decode_bundle(_bundle_alu_pair(nop, nop, commit=True), pc=0x1000)
        self.assertTrue(bnd.is_nop_only)
        self.assertTrue(bnd.commit)
        self.assertEqual(bnd.size, 8)
        self.assertIn("CMIT", format_bundle(bnd))

    def test_decode_iram_link_trampolines(self) -> None:
        nop = 0x14800003
        # BR IRAM+0x410 (bit 31=1, bit 23=1, target = 0x410 >> 3 = 0x82)
        w_tramp = 0x80800000 | (0x410 >> 3)
        bnd = decode_bundle(_bundle_bru_alu0(w_tramp, nop, commit=True), pc=0x2000)
        self.assertIsNotNone(bnd.branch)
        assert bnd.branch is not None
        self.assertEqual(bnd.branch.branch_kind, "iram_trampoline")
        self.assertEqual(bnd.branch.branch_target, 0x410)
        self.assertTrue(bnd.branch.is_iram)


class TestParallelFlatteningAndCodegen(unittest.TestCase):
    """Clean-room tests verifying VLIW parallel-read hazards, structuring, and C compilation."""

    def test_parallel_register_swap_and_compile(self) -> None:
        # Synthetic VLIW function at 0x10000:
        #   0x10000: OR r40, r63, r41 | OR r41, r63, r40   (parallel swap!)
        #   0x10008: NOP | NOP                             (delay bundle -> stripped!)
        #   0x10010: ADD r40, r40, r41 | SUB r40, r40, r41 (parallel RAW hazard!) -> actually let's compute r40 = r40 * 3 + r41:
        #   0x10010: SH1ADD r40, r40, r40 | NOP            (r40 = 3 * old_r41)
        #   0x10018: RET | ADD r40, r40, r41               (r40 = 3 * old_r41 + old_r40; return!)
        nop = 0x14800003
        or_40_41 = _enc_alu(0x138, 40, 63, 41)
        or_41_40 = _enc_alu(0x138, 41, 63, 40)
        sh1add = _enc_alu(0x048, 40, 40, 40)
        add_40_41 = _enc_alu(0x100, 40, 40, 41)

        words = [
            *_bundle_alu_pair(or_41_40, or_40_41),
            *_bundle_alu_pair(nop, nop),
            *_bundle_alu_pair(sh1add, nop),
            *_bundle_bru_alu0(0x00000000, add_40_41),
        ]
        raw = struct.pack(f"<{len(words)}I", *words)
        img = BinaryImage(
            name="synthetic_swap",
            base=0x10000,
            data=raw,
            code_start=0x10000,
            code_end=0x10000 + len(raw),
            sha256="0" * 64,
        )
        prog = analyze_program(img)
        self.assertIn(0x10000, prog.functions)
        fn = prog.functions[0x10000]
        fblocks, _, _ = structure_function(fn)
        # Parallel swap MUST emit a TempDecl snapshot so swap doesn't clobber!
        bb0 = fblocks[0x10000]
        self.assertTrue(any(isinstance(s, TempDecl) for s in bb0.stmts))

        # Compile lifted C and verify execution: f(a=5, b=10) -> swap -> (10, 5) -> 3*10 + 5 = 35!
        c_src = emit_module_c("synth", [fn], runtime_header="tm5_runtime.h")
        driver = """
uint32_t run_test(uint32_t a, uint32_t b) {
    tm5_ctx_t ctx;
    tm5_ctx_init(&ctx, NULL, 0, 0);
    ctx.r[40] = a;
    ctx.r[41] = b;
    return sub_010000(&ctx);
}
"""
        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "synth.c"
            ext = ".dylib" if sys.platform == "darwin" else ".so"
            sopath = Path(td) / f"synth{ext}"
            cpath.write_text(c_src + driver, encoding="utf-8")
            res = subprocess.run(
                ["cc", "-O2", "-shared", "-fPIC", f"-I{RUNTIME_DIR}", str(cpath), "-o", str(sopath)],
                capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            lib = ctypes.CDLL(str(sopath))
            lib.run_test.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
            lib.run_test.restype = ctypes.c_uint32
            self.assertEqual(lib.run_test(5, 10), 35)
            self.assertEqual(lib.run_test(100, 7), 121)

    def test_same_bundle_flag_write_and_branch_uses_old_flags(self) -> None:
        # 0x10000: ASUB r62, r40, 0 | NOP                  (flags = (r40 == 0))
        # 0x10008: ASUB r62, r41, 0 | ABRCC_E 0x10018      (tests OLD flags (r40 == 0) while setting NEW flags!)
        # 0x10010: RET | OR r40, r63, 1                    (r40 != 0 -> return 1)
        # 0x10018: RET | OR r40, r63, 2                    (r40 == 0 -> return 2)
        nop = 0x14800003
        asub_40 = _enc_alu(0x173, 62, 40, 0, imm=True)
        asub_41 = _enc_alu(0x173, 62, 41, 0, imm=True)
        abrcc_e_10018 = (5 << 29) | (4 << 25) | (0x10018 >> 3)
        or_1 = _enc_alu(0x13B, 40, 63, 1, imm=True)
        or_2 = _enc_alu(0x13B, 40, 63, 2, imm=True)
        words = [
            *_bundle_alu_pair(nop, asub_40),
            *_bundle_bru_alu0(abrcc_e_10018, asub_41),
            *_bundle_bru_alu0(0x00000000, or_1),
            *_bundle_bru_alu0(0x00000000, or_2),
        ]
        raw = struct.pack(f"<{len(words)}I", *words)
        img = BinaryImage(
            name="synthetic_flag_hazard",
            base=0x10000,
            data=raw,
            code_start=0x10000,
            code_end=0x10000 + len(raw),
            sha256="0" * 64,
        )
        prog = analyze_program(img)
        fn = prog.functions[0x10000]
        c_src = emit_module_c("synth_flags", [fn], runtime_header="tm5_runtime.h")
        self.assertIn("_cc = ", c_src)
        driver = """
uint32_t run_test(uint32_t a, uint32_t b) {
    tm5_ctx_t ctx;
    tm5_ctx_init(&ctx, NULL, 0, 0);
    ctx.r[40] = a;
    ctx.r[41] = b;
    return sub_010000(&ctx);
}
"""
        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "sf.c"
            ext = ".dylib" if sys.platform == "darwin" else ".so"
            sopath = Path(td) / f"sf{ext}"
            cpath.write_text(c_src + driver, encoding="utf-8")
            res = subprocess.run(
                ["cc", "-O2", "-shared", "-fPIC", f"-I{RUNTIME_DIR}", str(cpath), "-o", str(sopath)],
                capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            lib = ctypes.CDLL(str(sopath))
            lib.run_test.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
            lib.run_test.restype = ctypes.c_uint32
            # If r40 == 0 and r41 == 99 -> MUST take branch on OLD flags (r40==0) and return 2!
            self.assertEqual(lib.run_test(0, 99), 2)
            # If r40 == 99 and r41 == 0 -> MUST NOT take branch on OLD flags (r40!=0) and return 1!
            self.assertEqual(lib.run_test(99, 0), 1)


@unittest.skipUnless(_has_evidence(), "VAIO CMS evidence directory not present locally")
class TestCms430EndToEnd(unittest.TestCase):
    """Evidence-backed whole-binary analysis & 4-subsystem differential verification vs tm5/tm5.py."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cms = load_cms_image(DEFAULT_EVIDENCE_DIR)
        cls.boot = load_boot_image(DEFAULT_EVIDENCE_DIR)
        cls.prog = analyze_program(cls.cms)
        cls.bprog = analyze_program(cls.boot)
        cls.sym_names = {pc: name for pc, (name, _) in recover_symbols(cls.prog).items()}

    def test_whole_binary_cfg_switches_and_abi_partitions(self) -> None:
        self.assertGreater(len(self.prog.bundles), 95000)
        self.assertGreater(len(self.prog.functions), 1500)
        self.assertGreaterEqual(len(self.prog.switches_by_table), 18)
        self.assertGreaterEqual(len(self.sym_names), 80)
        self.assertGreater(len(self.bprog.functions), 40)

        data = build_map_data(self.prog, self.bprog)
        self.assertEqual(len(data["subsystems"]), len(CMS_SUBSYSTEMS))
        # Every single stack-frame function must be strictly 16-byte aligned!
        self.assertEqual(
            data["summary"]["frame_16b_aligned"],
            data["summary"]["frame_functions"],
        )
        # All 3 compile-time ABI partitions must be populated
        abi = data["summary"]["abi_breakdown"]
        self.assertGreater(abi["full-reg+CMIT"], 400)
        self.assertGreater(abi["guest-preserving+CMIT"], 350)
        self.assertGreater(abi["guest-preserving-no-CMIT"], 900)

    def test_differential_libgcc_runtime(self) -> None:
        res = verify_libgcc_subsystem(self.prog, self.sym_names)
        self.assertGreaterEqual(res["cases_passed"], 50)

    def test_differential_updater_sha1_dsa_bignum(self) -> None:
        res = verify_crypto_subsystem(self.prog, self.sym_names)
        self.assertGreaterEqual(res["cases_passed"], 18)

    def test_differential_hal_cpuid_msr(self) -> None:
        res = verify_hal_cpuid_subsystem(self.prog, self.sym_names)
        self.assertEqual(res["cpuid_vendor"], "GenuineTMx86")
        self.assertEqual(res["cpuid_tm_vendor"], "TransmetaCPU")
        self.assertGreaterEqual(res["cases_passed"], 20)

    def test_differential_tcache_gc(self) -> None:
        res = verify_tcache_gc_subsystem(self.prog, self.sym_names)
        self.assertGreaterEqual(res["cases_passed"], 6)


if __name__ == "__main__":
    unittest.main()
