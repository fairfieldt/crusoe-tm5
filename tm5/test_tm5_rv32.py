#!/usr/bin/env python3

import copy
from pathlib import Path
import random
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rv32_frontend import MASK, Reference, State, decode, run, sext, step
from rv32_tm5 import Native


def r(f, top=0, d=3):
    return 0x33 | d << 7 | f << 12 | 1 << 15 | 2 << 20 | top << 25


def i(imm, f=0, opcode=0x13, d=3):
    return opcode | d << 7 | f << 12 | 1 << 15 | (imm & 4095) << 20


def b(f, off):
    return (0x63 | (off >> 11 & 1) << 7 | (off & 30) << 7 | f << 12 | 1 << 15
            | 2 << 20 | (off >> 5 & 63) << 25 | (off >> 12 & 1) << 31)


def s(f, off):
    return 0x23 | (off & 31) << 7 | f << 12 | 1 << 15 | 2 << 20 | (off & 0xFE0) << 20


def j(off, d=3):
    return (0x6F | d << 7 | (off >> 12 & 255) << 12 | (off >> 11 & 1) << 20
            | (off >> 1 & 1023) << 21 | (off >> 20 & 1) << 31)


def program(*words):
    return State(bytearray(struct.pack(f"<{len(words)}I", *words)).ljust(128, b"\0"))


class TestRV32(unittest.TestCase):
    def diff(self, word, a, v, *, expect=None):
        ref = program(word)
        ref.regs[1:3] = [a, v]
        ref.ram[64:68] = bytes.fromhex("efcdab89")
        native = copy.deepcopy(ref)
        expected = step(ref, Reference())
        result = step(native, Native())
        self.assertEqual(result, expected, (hex(word), a, v))
        self.assertEqual(native, ref)
        if expect is not None:
            self.assertEqual(result.result[1], expect)
        return result, native

    def test_all_base_operations(self):
        words = [r(f) for f in range(8)] + [r(0, 32), r(5, 32)]
        words.extend(i(31 if f in (1, 5) else -29, f) for f in range(8))
        words += [i(0x400 | 5, 5), j(16), i(-4, opcode=0x67), 0x800001B7,
                  0x80000197, 0xFF0000F, 0x73, 0x100073]
        words.extend(b(f, -8) for f in (0, 1, 4, 5, 6, 7))
        words.extend(i(-4, f, 3) for f in (0, 1, 2, 4, 5))
        words.extend(s(f, -4) for f in (0, 1, 2))
        self.assertEqual(len({decode(w).name for w in words}), 40)
        rand = random.Random(5800)
        for w in words:
            for a, v in ((68, 0), (0, 31), (MASK, 0x80000000), (0x80000000, MASK),
                         (0x7FFFFFFF, 0x80000000), (68, 68)):
                self.diff(w, a, v)
            for _ in range(20):
                self.diff(w, rand.getrandbits(32), rand.getrandbits(32))

    def test_immediate_decoding(self):
        for off in range(-4096, 4096, 2):
            self.assertEqual(decode(b(0, off)).imm, off)
        for off in (-1048576, -524288, -2048, -2, 0, 2, 1024, 4096, 1048574):
            self.assertEqual(decode(j(off)).imm, off)
        for off in range(-2048, 2048):
            self.assertEqual(decode(i(off)).imm, off)
            self.assertEqual(decode(s(2, off)).imm, off)
        self.assertEqual(decode(i(-1, 3)).name, "sltiu")
        self.diff(i(-1, 3), 0x80000000, 0, expect=1)
        self.diff(i(-1), 0, 0, expect=MASK)
        self.diff(r(5, 32), 0xF0000000, 36, expect=0xFF000000)
        self.diff(r(1), 1, 63, expect=0x80000000)

    def test_traps_and_control(self):
        for w in [0, 0xFFFFFFFF, r(0, 1), i(32, 1), i(0x400, 1), b(2, 0),
                  i(0, 3, 3), 0x0000100F, 0x30001073]:
            result, state = self.diff(w, 1, 2)
            self.assertEqual(result.trap, ("illegal-instruction", w))
            self.assertEqual((state.pc, state.retired), (0, 0))
        result, state = self.diff(i(0, opcode=0x67, d=1), 17, 2)
        self.assertEqual((result.next_pc, state.regs[1]), (16, 4))
        for w in (i(0, opcode=0x67, d=1), j(2), b(0, 2)):
            result, state = self.diff(w, 2, 2)
            self.assertEqual(result.trap, ("instruction-misaligned", 2))
            self.assertEqual(state.regs[1], 2)
        self.assertEqual(self.diff(b(0, 2), 1, 2)[0].next_pc, 4)
        result, state = self.diff(j(256), 1, 2)
        self.assertFalse(result.trap)
        self.assertEqual(step(state, Native()).trap, ("instruction-access", 256))
        state.pc = 2
        self.assertEqual(step(state, Native()).trap, ("instruction-misaligned", 2))
        for w, reason in ((0x73, "ecall"), (0x100073, "ebreak")):
            self.assertEqual(self.diff(w, 0, 0)[0].trap, (reason, 0))

    def test_memory(self):
        for f, val in ((0, 0xFFFFFFEF), (1, 0xFFFFCDEF), (2, 0x89ABCDEF),
                       (4, 0xEF), (5, 0xCDEF)):
            self.diff(i(0, f, 3), 64, 0, expect=val)
        res, state = self.diff(i(0, 2, 3, d=0), 128, 0)
        self.assertEqual(res.trap, ("load-access", 128))
        self.assertEqual(state.regs[0], 0)
        self.assertEqual(self.diff(i(0, 2, 3), 65, 0)[0].trap, ("load-misaligned", 65))
        for f, expected in ((0, "11cdab89"), (1, "1122ab89"), (2, "11223344")):
            state = self.diff(s(f, -4), 68, 0x44332211)[1]
            self.assertEqual(state.ram[64:68].hex(), expected)
        for addr, reason in ((65, "store-misaligned"), (128, "store-access")):
            res, state = self.diff(s(2, 0), addr, 42)
            self.assertEqual(res.trap, (reason, addr))
            self.assertEqual(state.ram[64:68].hex(), "efcdab89")
        # Wrap at XLEN. The load sees the first word.
        word = i(1, 2, 3)
        self.diff(word, MASK, 0, expect=word)

    def test_metamorphic(self):
        rand = random.Random(32)
        for _ in range(64):
            a, bval = rand.getrandbits(32), rand.getrandbits(32)
            xor = self.diff(r(4), a, bval)[0].result[1]
            self.diff(r(4), xor, bval, expect=a)
            plus = self.diff(r(0), a, bval)[0].result[1]
            self.diff(r(0, 32), plus, bval, expect=a)
            self.assertEqual(self.diff(i(123, d=0), a, bval)[1].regs[0], 0)

    def test_loop_store_fault(self):
        # x1=3, x2 += x1 until x1=0, x1=64, store sum, then misaligned LW.
        init = program(0x00300093, 0x00110133, 0xFFF08093, 0xFE009CE3,
                       0x04000093, 0x0020A023, 0x0010A183)
        actual = copy.deepcopy(init)
        backend = Native()
        self.assertEqual(run(init, Reference(), budget=20), run(actual, backend, budget=20))
        self.assertEqual(actual, init)
        self.assertEqual((actual.retired, actual.pc, actual.regs[2]), (12, 24, 6))
        self.assertEqual(actual.ram[64:68], bytes.fromhex("06000000"))
        self.assertEqual(backend.histogram["st.ram"], 1)
        self.assertGreater(backend.histogram["addil"], 0)
        with self.assertRaisesRegex(RuntimeError, "budget"):
            run(program(j(0)), Native(), budget=32)


class TestRV32GCAndCMS(unittest.TestCase):
    """M4a RV32GC + Zicsr + Zifencei + Sv32 + TM5 BlockTranslator / Tcache differential tests."""

    def _diff_gc(self, words_or_bytes, regs=None, fregs=None, *, ram_patch=None, steps=1):
        if isinstance(words_or_bytes, (bytes, bytearray)):
            raw = bytes(words_or_bytes)
        else:
            raw = struct.pack(f"<{len(words_or_bytes)}I", *words_or_bytes)
        ref = State(bytearray(raw.ljust(256, b"\0")), extensions="GC")
        if regs:
            for k, v in regs.items():
                ref.regs[k] = v & MASK
        if fregs:
            for k, v in fregs.items():
                ref.fregs[k] = v
        if ram_patch:
            for off, data in ram_patch.items():
                ref.ram[off:off + len(data)] = data
        nat = copy.deepcopy(ref)
        ref_be, nat_be = Reference(), Native()
        last_ref = last_nat = None
        for _ in range(steps):
            last_ref = step(ref, ref_be)
            last_nat = step(nat, nat_be)
            self.assertEqual(last_nat, last_ref)
            self.assertEqual(nat, ref)
        return last_nat, nat

    def test_rv32m_native_tm5(self):
        # All 8 RV32M instructions lowered natively to TM5 loops and compared bit-for-bit.
        ops = [r(f, top=1, d=3) for f in range(8)]
        self.assertEqual(
            [decode(w, extensions="GC").name for w in ops],
            ["mul", "mulh", "mulhsu", "mulhu", "div", "divu", "rem", "remu"],
        )
        edge_pairs = [
            (0, 0), (0, 1), (1, 0), (7, 0), (0x80000000, 0),
            (0x80000000, MASK), (0x80000000, 1), (0x7FFFFFFF, 0x7FFFFFFF),
            (MASK, MASK), (0x80000000, 0x80000000), (123456789, 987654321),
            (0xFFFFFFF9, 2), (7, 0xFFFFFFFE), (0xFFFFFFF9, 0xFFFFFFFE),
        ]
        rand = random.Random(32001)
        for _ in range(12):
            edge_pairs.append((rand.getrandbits(32), rand.getrandbits(32)))
        for w in ops:
            for a, bval in edge_pairs:
                self._diff_gc([w], {1: a, 2: bval})

    def test_rv32a_atomics_native_tm5(self):
        def amo(f5, rd=3, rs1=1, rs2=2):
            return 0x2F | (rd << 7) | (2 << 12) | (rs1 << 15) | (rs2 << 20) | (f5 << 27)

        # All 9 AMO word operations across signed/unsigned edge values.
        for f5 in (0x00, 0x01, 0x04, 0x08, 0x0C, 0x10, 0x14, 0x18, 0x1C):
            for old, src in ((0x80000000, 1), (0x7FFFFFFF, 0x80000000), (0x12345678, 0xF0F00F0F)):
                self._diff_gc(
                    [amo(f5)],
                    {1: 128, 2: src},
                    ram_patch={128: old.to_bytes(4, "little")},
                )

        # LR.W + SC.W success (returns 0 and writes), followed by second SC.W failure (returns 1).
        code = [amo(0x02, rd=3, rs1=1, rs2=0), amo(0x03, rd=4, rs1=1, rs2=2), amo(0x03, rd=5, rs1=1, rs2=6)]
        _, st = self._diff_gc(
            code,
            {1: 128, 2: 0xCAFEBABE, 6: 0xDEADBEEF},
            ram_patch={128: (0x11223344).to_bytes(4, "little")},
            steps=3,
        )
        self.assertEqual(st.regs[3], 0x11223344)
        self.assertEqual(st.regs[4], 0)
        self.assertEqual(st.regs[5], 1)
        self.assertEqual(int.from_bytes(st.ram[128:132], "little"), 0xCAFEBABE)

    def test_rv32c_compressed_and_halfword_pc(self):
        from rv32_frontend import decode_compressed
        # c.li x8, 7 (0x441d), c.addi x8, 5 (0x0415), c.add x9, x8 (0x94a2),
        # c.sub x9, x8 (0x8c81 -> rd'=x9, rs2'=x8), c.sw x8, 0(x10) (0xc100),
        # c.lw x11, 0(x10) (0x410c), c.bnez x8, +4 (0xe011), c.nop (0x0001), c.ebreak (0x9002)
        c_insns = [
            0x441D,  # c.li x8, 7
            0x0415,  # c.addi x8, 5  -> x8 = 12
            0x94A2,  # c.add x9, x8  -> x9 = 12
            0xC100,  # c.sw x8, 0(x10)
            0x410C,  # c.lw x11, 0(x10) -> x11 = 12
            0xE011,  # c.bnez x8, +4 (skips c.nop)
            0x0001,  # c.nop (skipped)
            0x9002,  # c.ebreak
        ]
        for hw in c_insns:
            self.assertEqual(decode_compressed(hw).size, 2)
        raw = struct.pack(f"<{len(c_insns)}H", *c_insns)
        res, st = self._diff_gc(raw, {10: 128}, steps=7)
        self.assertEqual(res.trap, ("ebreak", 0))
        self.assertEqual((st.regs[8], st.regs[9], st.regs[11]), (12, 12, 12))
        self.assertEqual(st.pc, 14)

    def test_rv32fd_fp_and_nan_boxing(self):
        from rv32_frontend import NAN_BOX
        # flw f1, 0(x1); fld f2, 8(x1); fsw f1, 16(x1); fsd f2, 24(x1);
        # fmv.x.w x3, f1; fsgnjn.d f3, f2, f2; fadd.d f4, f2, f3 (should be +0.0)
        flw = 0x07 | (1 << 7) | (2 << 12) | (1 << 15)
        fld = 0x07 | (2 << 7) | (3 << 12) | (1 << 15) | (8 << 20)
        fsw = 0x27 | (16 << 7) | (2 << 12) | (1 << 15) | (1 << 20)
        fsd = 0x27 | (24 << 7) | (3 << 12) | (1 << 15) | (2 << 20)
        fmv_x_w = 0x53 | (3 << 7) | (0 << 12) | (1 << 15) | (0x70 << 25)
        fsgnjn_d = 0x53 | (3 << 7) | (1 << 12) | (2 << 15) | (2 << 20) | (0x11 << 25)
        fadd_d = 0x53 | (4 << 7) | (0 << 12) | (2 << 15) | (3 << 20) | (0x01 << 25)
        f32_bits = struct.unpack("<I", struct.pack("<f", 3.5))[0]
        f64_bits = struct.unpack("<Q", struct.pack("<d", -42.25))[0]
        _, st = self._diff_gc(
            [flw, fld, fsw, fsd, fmv_x_w, fsgnjn_d, fadd_d],
            {1: 128},
            ram_patch={128: struct.pack("<I4xQ", f32_bits, f64_bits)},
            steps=7,
        )
        self.assertEqual(st.fregs[1], NAN_BOX | f32_bits)
        self.assertEqual(st.fregs[2], f64_bits)
        self.assertEqual(st.regs[3], f32_bits)
        self.assertEqual(st.fregs[4], 0)
        self.assertEqual(struct.unpack_from("<I", st.ram, 144)[0], f32_bits)
        self.assertEqual(struct.unpack_from("<Q", st.ram, 152)[0], f64_bits)

    def test_block_translator_tcache_rollback_and_fence_i(self):
        from rv32_tm5 import BlockTranslator

        # Self-modifying code test (CMS-FRONTEND.md item 4):
        # 0: addi x1, x0, 1
        # 4: jal  x0, +8  -> jumps to 12
        # 8: ebreak
        # 12: lui x2, 0x00001 -> patch word at addr 0 to `addi x1, x0, 99` (0x06300093),
        #     execute fence.i, jump back to 0 once, then ebreak!
        addi_x1_1 = 0x13 | (1 << 7) | (1 << 20)
        addi_x1_99 = 0x13 | (1 << 7) | (99 << 20)
        # Program:
        # 0:  addi x1, x0, 1        (will be patched to addi x1, x0, 99!)
        # 4:  bne  x1, x3, +8       (if x1 != 99, go to 12; else fallthrough to 8 = ebreak)
        # 8:  ebreak
        # 12: sw   x4, 0(x0)        (overwrite addr 0 with addi_x1_99)
        # 16: fence.i               (must invalidate Tcache entry for pc=0!)
        # 20: jal  x0, -20          (jump back to pc=0!)
        bne_x1_x3 = 0x63 | (8 << 7) | (1 << 12) | (1 << 15) | (3 << 20)
        sw_x4_0 = 0x23 | (2 << 12) | (0 << 15) | (4 << 20)
        fence_i = 0x0000100F
        code = [addi_x1_1, bne_x1_x3, 0x00100073, sw_x4_0, fence_i, j(-20, d=0)]
        raw = struct.pack(f"<{len(code)}I", *code)

        ref = State(bytearray(raw.ljust(256, b"\0")), extensions="GC")
        ref.regs[3] = 99
        ref.regs[4] = addi_x1_99
        blk = copy.deepcopy(ref)

        bt = BlockTranslator()
        ex_ref = run(ref, Reference(), budget=64)
        ex_blk = bt.run_blocks(blk, budget=64)
        self.assertEqual(ex_blk.trap, ("ebreak", 0))
        self.assertEqual(ex_blk.trap, ex_ref.trap)
        self.assertEqual(blk, ref)
        self.assertEqual(blk.regs[1], 99)
        self.assertEqual(blk.code_epoch, 1)
        self.assertGreaterEqual(bt.blocks_executed, 2)

        # Speculative store rollback test: store followed by misaligned load in one block
        # must roll back, replay single-step, commit the store, and trap precisely on the load.
        prog2 = struct.pack("<7I", 0x00300093, 0x00110133, 0xFFF08093, 0xFE009CE3,
                            0x04000093, 0x0020A023, 0x0010A183)
        r2 = State(bytearray(prog2.ljust(256, b"\0")), extensions="GC")
        b2 = copy.deepcopy(r2)
        bt2 = BlockTranslator()
        e_r2 = run(r2, Reference(), budget=64)
        e_b2 = bt2.run_blocks(b2, budget=64)
        self.assertEqual(e_b2.trap, e_r2.trap)
        self.assertEqual(b2, r2)
        self.assertEqual(bt2.rollbacks, 1)
        self.assertGreaterEqual(bt2.hits, 1)

    def test_tm5t_fixture_export(self):
        from rv32_tm5 import BlockTranslator
        from tm5 import CODE, CPU, Memory

        # Compile an RV32M+RV32I loop block and verify its TM5T fixture matches tm5.CPU directly.
        mul_x3_x1_x2 = r(0, top=1, d=3)
        add_x4_x3_x1 = 0x33 | (4 << 7) | (3 << 15) | (1 << 20)
        st = State(bytearray(struct.pack("<2I", mul_x3_x1_x2, add_x4_x3_x1).ljust(64, b"\0")), extensions="GC")
        bt = BlockTranslator()
        blk = bt.compile_block(st, 0)
        self.assertIsNotNone(blk)
        regs = {i: 0 for i in range(1, 32)}
        regs[1], regs[2], regs[50] = 7, 9, 0
        blob = blk.program.to_tm5t_fixture(regs=regs, budget=4096)
        self.assertEqual(blob[:4], b"TM5T")
        magic, start, clen, entry, stop, budget = struct.unpack_from("<4s5I", blob, 0)
        self.assertEqual((magic, start, clen, entry, stop), (b"TM5T", 0, len(blk.code), 0, len(blk.code)))
        m = Memory()
        m.map(CODE, 0, blob[296:296 + clen])
        cpu = CPU(m, entry, regs)
        cpu.run((stop,), budget=budget)
        self.assertEqual(cpu.read_reg(3), 63)
        self.assertEqual(cpu.read_reg(4), 70)

    def test_sv32_paging_and_smode_umode_sbi_machine(self):
        from rv32_cms import RAM_BASE, RV32Machine, UART_BASE, build_fdt
        from rv32_frontend import CSR_SATP, CSR_SEPC, CSR_SSTATUS, CSR_STVEC, PRIV_S, SSTATUS_FS

        # Verify FDT blob header magic & basic nodes.
        fdt = build_fdt(ram_size=16 << 20)
        self.assertEqual(struct.unpack_from(">I", fdt, 0)[0], 0xD00DFEED)
        self.assertIn(b"riscv,sv32", fdt)
        self.assertIn(b"ns16550a", fdt)

        # Build a small Sv32 S-mode kernel in RAM that:
        # 1. Installs an Sv32 root table mapping 0x8000_0000 (4 MiB RWX), 0xc000_0000 -> 0x8000_0000 (4 MiB RWX),
        #    and 0x1000_0000 -> UART (4 MiB RW).
        # 2. Enables Sv32 (`csrw satp`), writes 'O', 'K' to UART at 0x1000_0000, and executes SBI SRST shutdown!
        m = RV32Machine(ram_size=8 << 20, backend="blocks")
        root_pa = RAM_BASE + 0x0010_0000  # 0x8010_0000
        # PTEs in root table:
        # VPN1[512] (0x8000_0000) -> 0x8000_0000 RWX (V|R|W|X|A|D = 0xcf)
        # VPN1[768] (0xc000_0000) -> 0x8000_0000 RWX
        # VPN1[64]  (0x1000_0000) -> 0x1000_0000 RW  (V|R|W|A|D   = 0xc7)
        struct.pack_into("<I", m.state.ram, root_pa - RAM_BASE + 512 * 4, ((0x80000000 >> 12) << 10) | 0xCF)
        struct.pack_into("<I", m.state.ram, root_pa - RAM_BASE + 768 * 4, ((0x80000000 >> 12) << 10) | 0xCF)
        struct.pack_into("<I", m.state.ram, root_pa - RAM_BASE + 64 * 4, ((0x10000000 >> 12) << 10) | 0xC7)

        satp_val = (1 << 31) | (root_pa >> 12)
        # Tiny S-mode program at 0x8000_0000:
        #   lui t0, hi(satp); addi t0, t0, lo(satp); csrw satp, t0; sfence.vma
        #   lui t1, 0x10000 (UART); addi t2, x0, 'O'; sb t2, 0(t1); addi t2, x0, 'K'; sb t2, 0(t1)
        #   lui a7, 0x53525; addi a7, a7, 0x354 (SRST); addi a6, x0, 0; addi a0, x0, 0; addi a1, x0, 0; ecall
        def lui_addi(reg, val):
            lo = sext(val & 0xFFF, 12)
            hi = (val - lo) & MASK
            return [0x37 | (reg << 7) | hi, i(lo, 0, 0x13, d=reg) & ~(31 << 15) | (reg << 15)]

        prog = []
        prog += lui_addi(5, satp_val)
        prog.append(0x73 | (1 << 12) | (5 << 15) | (CSR_SATP << 20))     # csrw satp, t0
        prog.append(0x12000073)                                          # sfence.vma
        prog.append(0x37 | (6 << 7) | UART_BASE)                         # lui t1, 0x10000
        prog.append(0x13 | (7 << 7) | (ord("O") << 20))                  # addi t2, x0, 'O'
        prog.append(0x23 | (0 << 12) | (6 << 15) | (7 << 20))            # sb t2, 0(t1)
        prog.append(0x13 | (7 << 7) | (ord("K") << 20))                  # addi t2, x0, 'K'
        prog.append(0x23 | (0 << 12) | (6 << 15) | (7 << 20))            # sb t2, 0(t1)
        prog += lui_addi(17, 0x53525354)                                 # a7 = SRST
        prog.append(0x13 | (16 << 7))                                    # a6 = 0
        prog.append(0x13 | (10 << 7))                                    # a0 = 0 (shutdown)
        prog.append(0x13 | (11 << 7))                                    # a1 = 0 (no reason)
        prog.append(0x00000073)                                          # ecall (SBI SRST)

        code_bytes = struct.pack(f"<{len(prog)}I", *prog)
        m.state.ram[:len(code_bytes)] = code_bytes
        m.state.pc = RAM_BASE
        m.state.priv = PRIV_S
        m.state.csrs[CSR_SSTATUS] = SSTATUS_FS
        reason = m.run(max_steps=1000)
        self.assertEqual(reason, "srst:0:0")
        self.assertEqual(m.bus.uart_out, b"OK")
        self.assertEqual(m.state.satp(), satp_val)
        self.assertEqual(m.sbi_calls, 1)

        # Also verify S-mode -> U-mode sret, U-mode ecall -> stvec (scause=8),
        # and Sv32 unmapped load-page-fault (scause=13) with stval = faulting VA.
        m2 = RV32Machine(ram_size=8 << 20, backend="blocks")
        root2 = RAM_BASE + 0x0010_0000
        # Map 0x8000_0000 -> 0x8000_0000 (S-mode RWX) and 0x0040_0000 -> 0x8040_0000 (U-mode RWX, U=0x10)
        struct.pack_into("<I", m2.state.ram, root2 - RAM_BASE + 512 * 4, ((0x80000000 >> 12) << 10) | 0xCF)
        struct.pack_into("<I", m2.state.ram, root2 - RAM_BASE + 1 * 4, ((0x80400000 >> 12) << 10) | 0xDF)
        satp2 = (1 << 31) | (root2 >> 12)

        # User code at 0x0040_0000 (PA 0x8040_0000):
        #   0: addi a0, x0, 42
        #   4: ecall                (traps to S-mode stvec with scause=8)
        #   8: lw t0, 0(x0)         (VA 0 unmapped -> load-page-fault, scause=13, stval=0)
        u_prog = [
            0x13 | (10 << 7) | (42 << 20),
            0x00000073,
            0x03 | (5 << 7) | (2 << 12),
        ]
        u_bytes = struct.pack(f"<{len(u_prog)}I", *u_prog)
        m2.state.ram[0x0040_0000:0x0040_0000 + len(u_bytes)] = u_bytes

        # S-mode entry at 0x8000_0000: enable Sv32, set stvec = 0x8000_0100, sepc = 0x0040_0000, sret to U-mode.
        s_prog = []
        s_prog += lui_addi(5, satp2)
        s_prog.append(0x73 | (1 << 12) | (5 << 15) | (CSR_SATP << 20))    # csrw satp, t0
        s_prog.append(0x12000073)                                         # sfence.vma
        s_prog += lui_addi(5, RAM_BASE + 0x100)
        s_prog.append(0x73 | (1 << 12) | (5 << 15) | (CSR_STVEC << 20))   # csrw stvec, t0
        s_prog += lui_addi(5, 0x0040_0000)
        s_prog.append(0x73 | (1 << 12) | (5 << 15) | (CSR_SEPC << 20))    # csrw sepc, t0
        s_prog.append(0x10200073)                                         # sret -> U-mode!
        s_bytes = struct.pack(f"<{len(s_prog)}I", *s_prog)
        m2.state.ram[:len(s_bytes)] = s_bytes

        # S-mode trap handler at 0x8000_0100:
        #   csrr t1, scause
        #   addi t2, x0, 8          (ecall from U-mode?)
        #   bne  t1, t2, +20        (if not 8 -> page fault: exit via SBI SRST with a0=scause, a1=stval)
        #   csrr t3, sepc
        #   addi t3, t3, 4          (advance past ecall to faulting lw)
        #   csrw sepc, t3
        #   sret
        #   csrr a0, scause         (at +28 from handler start, wait: offset from bne at +8 is +20!)
        #   csrr a1, stval
        #   lui/addi a7, SRST; addi a6, x0, 0; ecall
        from rv32_frontend import CSR_SCAUSE, CSR_STVAL
        h_prog = [
            0x73 | (6 << 7) | (2 << 12) | (CSR_SCAUSE << 20),             # +0:  csrr t1, scause
            0x13 | (7 << 7) | (8 << 20),                                  # +4:  addi t2, x0, 8
            0x63 | (20 << 7) | (1 << 12) | (6 << 15) | (7 << 20),         # +8:  bne t1, t2, +20 (-> +28)
            0x73 | (28 << 7) | (2 << 12) | (CSR_SEPC << 20),              # +12: csrr t3, sepc
            0x13 | (28 << 7) | (28 << 15) | (4 << 20),                    # +16: addi t3, t3, 4
            0x73 | (1 << 12) | (28 << 15) | (CSR_SEPC << 20),             # +20: csrw sepc, t3
            0x10200073,                                                   # +24: sret
            0x73 | (10 << 7) | (2 << 12) | (CSR_SCAUSE << 20),            # +28: csrr a0, scause
            0x73 | (11 << 7) | (2 << 12) | (CSR_STVAL << 20),             # +32: csrr a1, stval
        ]
        h_prog += lui_addi(17, 0x53525354)
        h_prog.append(0x13 | (16 << 7))                                   # a6 = 0
        h_prog.append(0x00000073)                                         # ecall (SBI SRST)
        h_bytes = struct.pack(f"<{len(h_prog)}I", *h_prog)
        m2.state.ram[0x100:0x100 + len(h_bytes)] = h_bytes

        m2.state.pc = RAM_BASE
        m2.state.priv = PRIV_S
        m2.state.csrs[CSR_SSTATUS] = SSTATUS_FS  # SPP=0 -> sret enters U-mode
        reason2 = m2.run(max_steps=1000)
        self.assertEqual(reason2, "srst:13:0")
        self.assertEqual(m2.traps_taken, 2)

    def test_qemu_tm5_daemon_differential(self):
        """Run RV32M/C/BlockTranslator and Sv32 U-mode machine directly on real qemu-system-tm5 daemon."""
        import os
        from pathlib import Path
        from rv32_tm5 import BlockTranslator, QemuTM5Daemon
        from rv32_cms import RAM_BASE, RV32Machine
        from rv32_frontend import CSR_SATP, CSR_SCAUSE, CSR_SEPC, CSR_SSTATUS, CSR_STVAL, CSR_STVEC, PRIV_S, SSTATUS_FS

        qemu = os.environ.get("TM5_QEMU")
        if not qemu:
            cand = Path(os.environ.get("QEMU_TM5", str(Path(__file__).resolve().parents[1] / "qemu/build/qemu-system-tm5")))
            if cand.exists():
                qemu = str(cand)
        if not qemu or not Path(qemu).exists():
            self.skipTest("qemu-system-tm5 binary not built")

        # 1. Differential test: compiled RV32GC+M+C block loop on qemu-system-tm5 vs Reference!
        prog = [
            0x00700093,  # addi x1, x0, 7
            0x00600113,  # addi x2, x0, 6
            0x022081B3,  # mul  x3, x1, x2      -> 42
            0x0211C233,  # div  x4, x3, x1      -> 6
            0x0211E2B3,  # rem  x5, x3, x1      -> 0
            0x00218333,  # add  x6, x3, x2      -> 48
            0x00100073,  # ebreak
        ]
        code = struct.pack(f"<{len(prog)}I", *prog).ljust(4096, b"\0")
        s_ref = State(bytearray(code), extensions="GC")
        s_q = State(bytearray(code), extensions="GC")
        ref = Reference()
        while True:
            ex = step(s_ref, ref)
            if ex.trap:
                break
        with QemuTM5Daemon(qemu) as daemon:
            bt = BlockTranslator(max_insns=32, qemu=daemon)
            ex_q = bt.run_blocks(s_q, budget=256)
            self.assertEqual(ex_q.trap, ("ebreak", 0))
            self.assertEqual(s_q.regs, s_ref.regs)
            self.assertEqual(s_q.regs[3], 42)
            self.assertEqual(s_q.regs[4], 6)
            self.assertEqual(s_q.regs[6], 48)
            self.assertGreater(bt.native_bundles, 0)

        # 2. Full Sv32 + UART + SBI SRST smoke test on RV32Machine backed by qemu-system-tm5!
        m = RV32Machine(ram_size=8 << 20, backend="blocks", qemu_path=qemu)
        try:
            def lui_addi(rd, val):
                lo = ((val + 0x800) & 0xFFF) - 0x800
                hi = (val - lo) & MASK
                return [
                    0x37 | (rd << 7) | (hi & 0xFFFFF000),
                    0x13 | (rd << 7) | (rd << 15) | ((lo & 0xFFF) << 20),
                ]
            root = RAM_BASE + 0x0010_0000
            struct.pack_into("<I", m.state.ram, root - RAM_BASE + 512 * 4, ((0x80000000 >> 12) << 10) | 0xCF)
            struct.pack_into("<I", m.state.ram, root - RAM_BASE + 64 * 4, ((0x10000000 >> 12) << 10) | 0xC7)
            satp_val = (1 << 31) | (root >> 12)
            p2 = []
            p2 += lui_addi(5, satp_val)
            p2.append(0x73 | (1 << 12) | (5 << 15) | (CSR_SATP << 20))
            p2.append(0x12000073)
            p2 += lui_addi(6, 0x10000000)
            p2.append(0x13 | (7 << 7) | (ord("Q") << 20))
            p2.append(0x23 | (6 << 15) | (7 << 20))
            p2 += lui_addi(17, 0x53525354)
            p2.append(0x13 | (16 << 7))
            p2.append(0x13 | (10 << 7))
            p2.append(0x13 | (11 << 7))
            p2.append(0x00000073)
            cb = struct.pack(f"<{len(p2)}I", *p2)
            m.state.ram[:len(cb)] = cb
            m.state.pc = RAM_BASE
            m.state.priv = PRIV_S
            m.state.csrs[CSR_SSTATUS] = SSTATUS_FS
            reason = m.run(max_steps=1000)
            self.assertEqual(reason, "srst:0:0")
            self.assertEqual(m.bus.uart_out, b"Q")
            self.assertGreater(m.bt.native_bundles, 0)
        finally:
            m.close()

    def test_linux_rv32_elf_rebase_fdt_uart_plic_and_sbi(self):
        """Verify 0-based Linux ELF32 rebasing, FDT bootargs/clock-freq, 16550A+PLIC SEIP, and SBI v2/DBCN/legacy."""
        from rv32_cms import PLIC_BASE, RAM_BASE, RV32Machine, UART_BASE, UART_IRQ, VirtBus, build_fdt, load_elf32
        from rv32_frontend import (
            CSR_SCAUSE, CSR_SENVCFG, CSR_SIE, CSR_SSTATUS, CSR_STVEC, CSR_TIME,
            IRQ_SEIP, PRIV_S, SSTATUS_FS, SSTATUS_SIE,
        )

        # 1. FDT bootargs, clock-frequency, zicntr.
        fdt = build_fdt(ram_size=64 << 20, bootargs="console=ttyS0,115200 earlycon=sbi rdinit=/init")
        self.assertIn(b"console=ttyS0,115200 earlycon=sbi rdinit=/init\0", fdt)
        self.assertIn(b"clock-frequency\0", fdt)
        self.assertIn(b"zicntr\0", fdt)

        # 2. 0-based Linux-style ELF32 rebasing to RAM_BASE + 0x00400000.
        payload = struct.pack("<I", 0x00000013)  # nop
        ehdr = struct.pack(
            "<16sHHIIIIIHHHHHH",
            b"\x7fELF\x01\x01\x01" + bytes(9),
            2, 243, 1, 0xC0000000, 52, 0, 0, 52, 32, 1, 0, 0, 0,
        )
        phdr = struct.pack("<8I", 1, 84, 0xC0000000, 0x00000000, 4, 8, 5, 0x1000)
        ram = bytearray(8 << 20)
        entry = load_elf32(ram, RAM_BASE, ehdr + phdr + payload)
        self.assertEqual(entry, RAM_BASE + 0x00400000)
        self.assertEqual(ram[0x00400000:0x00400004], payload)

        # 3. 16550A DLAB isolation, FIFO IIR, THRI/RDA + SiFive PLIC claim/complete.
        bus = VirtBus()
        bus.write(UART_BASE + 3, bytes([0x83]))  # LCR: DLAB=1, 8N1
        bus.write(UART_BASE + 0, bytes([0x0C]))  # DLL (must NOT emit UART TX byte!)
        bus.write(UART_BASE + 1, bytes([0x00]))  # DLM
        self.assertEqual(bus.uart_out, b"")
        self.assertEqual(bus.read(UART_BASE + 0, 1), 0x0C)
        bus.write(UART_BASE + 3, bytes([0x03]))  # LCR: DLAB=0
        bus.write(UART_BASE + 2, bytes([0x01]))  # FCR: FIFO enable
        self.assertEqual(bus.read(UART_BASE + 2, 1), 0xC1)  # FIFO enabled, no IRQ
        bus.write(UART_BASE + 1, bytes([0x02]))  # IER: ETBEI -> THRI pending
        self.assertFalse(bus.s_ext_irq_pending())  # PLIC not enabled yet
        bus.write(PLIC_BASE + 4 * UART_IRQ, (1).to_bytes(4, "little"))      # prio=1
        bus.write(PLIC_BASE + 0x2080, (1 << UART_IRQ).to_bytes(4, "little"))  # ctx 1 (S-mode) enable
        bus.write(PLIC_BASE + 0x201000, (0).to_bytes(4, "little"))          # ctx 1 threshold=0
        self.assertTrue(bus.s_ext_irq_pending())
        self.assertEqual(bus.read(PLIC_BASE + 0x201004, 4), UART_IRQ)       # claim
        self.assertFalse(bus.s_ext_irq_pending())
        self.assertEqual(bus.read(UART_BASE + 2, 1), 0xC2)                  # THRI cleared on IIR read
        bus.write(PLIC_BASE + 0x201004, UART_IRQ.to_bytes(4, "little"))     # complete
        self.assertFalse(bus.s_ext_irq_pending())
        bus.write(UART_BASE + 0, b"A")
        self.assertEqual(bus.uart_out, b"A")
        self.assertTrue(bus.s_ext_irq_pending())

        # 4. CSR_SENVCFG read/write + read-only CSR write raises precise illegal-instruction trap.
        st = State(bytearray(struct.pack("<2I",
                                         0x73 | (1 << 12) | (1 << 15) | (CSR_SENVCFG << 20),
                                         0x73 | (1 << 12) | (1 << 15) | (CSR_TIME << 20),
                                         ).ljust(64, b"\0")), extensions="GC")
        st.regs[1] = 0x10
        ex1 = step(st, Reference())
        self.assertIsNone(ex1.trap)
        self.assertEqual(st.read_csr(CSR_SENVCFG), 0x10)
        ex2 = step(st, Reference())
        self.assertEqual(ex2.trap, ("illegal-instruction", CSR_TIME))

        # 5. OpenSBI legacy putchar (0x01), DBCN write (0x4442434E), HSM status (0x48534D), SRST.
        def lui_addi(reg, val):
            lo = sext(val & 0xFFF, 12)
            hi = (val - lo) & MASK
            return [0x37 | (reg << 7) | hi, (i(lo, 0, 0x13, d=reg) & ~(31 << 15)) | (reg << 15)]

        m = RV32Machine(ram_size=8 << 20, backend="reference")
        m.state.ram[0x2000:0x2004] = b"DBCN"
        prog = []
        # Legacy putchar('L')
        prog += [0x13 | (17 << 7) | (1 << 20), 0x13 | (10 << 7) | (ord("L") << 20), 0x73]
        # DBCN write("DBCN") from RAM_BASE + 0x2000
        prog += lui_addi(17, 0x4442434E)
        prog += [0x13 | (16 << 7), 0x13 | (10 << 7) | (4 << 20)]
        prog += lui_addi(11, RAM_BASE + 0x2000)
        prog += [0x13 | (12 << 7), 0x73]
        # HSM get_status(hart=0) -> a0=0, a1=0 (STARTED)
        prog += lui_addi(17, 0x48534D)
        prog += [0x13 | (16 << 7) | (2 << 20), 0x13 | (10 << 7), 0x73]
        # Legacy shutdown (eid=8)
        prog += [0x13 | (17 << 7) | (8 << 20), 0x73]
        raw = struct.pack(f"<{len(prog)}I", *prog)
        m.state.ram[:len(raw)] = raw
        m.state.pc = RAM_BASE
        m.state.priv = PRIV_S
        m.state.csrs[CSR_SSTATUS] = SSTATUS_FS
        reason = m.run(max_steps=500)
        self.assertEqual(reason, "srst:0:0")
        self.assertEqual(m.bus.uart_out, b"LDBCN")
        self.assertEqual(m.sbi_calls, 4)

    def test_block_translator_subword_mem_and_sv32_linear_window(self):
        """Differential test for lb/lbu/lh/lhu/sb/sh/fence inside BlockTranslator & Sv32 4 MiB linear window."""
        from rv32_cms import RAM_BASE
        from rv32_frontend import CSR_SATP, CSR_SSTATUS, PRIV_S, SSTATUS_FS
        from rv32_tm5 import BlockTranslator

        # Exercise sb/sh/lb/lbu/lh/lhu across all 4 byte offsets and both halfword offsets,
        # plus misaligned lh rollback, both in bare mode and under Sv32 0xC0000000 superpages!
        def ld(f, rd, rs1, imm12):
            return 0x03 | (rd << 7) | (f << 12) | (rs1 << 15) | ((imm12 & 0xFFF) << 20)

        def st(f, rs1, rs2, imm12):
            lo, hi = imm12 & 0x1F, (imm12 >> 5) & 0x7F
            return 0x23 | (lo << 7) | (f << 12) | (rs1 << 15) | (rs2 << 20) | (hi << 25)

        prog = [
            st(0, 1, 2, 0),       # sb x2, 0(x1)
            st(0, 1, 3, 1),       # sb x3, 1(x1)
            st(0, 1, 4, 2),       # sb x4, 2(x1)
            st(0, 1, 5, 3),       # sb x5, 3(x1)
            0x0FF0000F,           # fence
            ld(0, 6, 1, 0),       # lb  x6, 0(x1)
            ld(4, 7, 1, 1),       # lbu x7, 1(x1)
            ld(0, 8, 1, 2),       # lb  x8, 2(x1)
            ld(4, 9, 1, 3),       # lbu x9, 3(x1)
            ld(1, 10, 1, 0),      # lh  x10, 0(x1)
            ld(5, 11, 1, 2),      # lhu x11, 2(x1)
            st(1, 1, 12, 4),      # sh  x12, 4(x1)
            st(1, 1, 13, 6),      # sh  x13, 6(x1)
            ld(1, 14, 1, 4),      # lh  x14, 4(x1)
            ld(5, 15, 1, 6),      # lhu x15, 6(x1)
            ld(2, 16, 1, 0),      # lw  x16, 0(x1)
            ld(2, 17, 1, 4),      # lw  x17, 4(x1)
            ld(1, 18, 1, 1),      # misaligned lh -> must roll back & trap precisely!
        ]
        code_bytes = struct.pack(f"<{len(prog)}I", *prog)

        # Bare mode check
        ref = State(bytearray(code_bytes.ljust(4096, b"\0")), extensions="GC")
        ref.regs[1] = 256
        ref.regs[2], ref.regs[3], ref.regs[4], ref.regs[5] = 0x81, 0x7F, 0xFE, 0x05
        ref.regs[12], ref.regs[13] = 0x8001, 0x7FFE
        blk = copy.deepcopy(ref)
        bt = BlockTranslator(max_insns=32)
        ex_r = run(ref, Reference(), budget=64)
        ex_b = bt.run_blocks(blk, budget=64)
        self.assertEqual(ex_b.trap, ("load-misaligned", 257))
        self.assertEqual(ex_b.trap, ex_r.trap)
        self.assertEqual(blk, ref)
        self.assertEqual(blk.regs[6], 0xFFFFFF81)
        self.assertEqual(blk.regs[7], 0x7F)
        self.assertEqual(blk.regs[8], 0xFFFFFFFE)
        self.assertEqual(blk.regs[9], 0x05)
        self.assertEqual(blk.regs[10], 0x7F81)
        self.assertEqual(blk.regs[11], 0x05FE)
        self.assertEqual(blk.regs[14], 0xFFFF8001)
        self.assertEqual(blk.regs[15], 0x7FFE)
        self.assertEqual(blk.regs[16], 0x05FE7F81)
        self.assertEqual(blk.regs[17], 0x7FFE8001)
        self.assertEqual(bt.rollbacks, 1)

        # Sv32 4 MiB linear superpage check (0xC0000000 -> 0x80000000) without rollback (stop on ebreak)
        prog_ok = prog[:-1] + [0x00100073]  # replace misaligned lh with ebreak
        ram_sv = bytearray(8 << 20)
        ram_sv[:len(prog_ok) * 4] = struct.pack(f"<{len(prog_ok)}I", *prog_ok)
        root_off = 0x0010_0000
        struct.pack_into("<I", ram_sv, root_off + 768 * 4, ((RAM_BASE >> 12) << 10) | 0xCF)
        satp_val = (1 << 31) | ((RAM_BASE + root_off) >> 12)
        ref_sv = State(ram_sv, pc=0xC0000000, extensions="GC", priv=PRIV_S, ram_base=RAM_BASE)
        ref_sv.csrs[CSR_SATP] = satp_val
        ref_sv.csrs[CSR_SSTATUS] = SSTATUS_FS
        ref_sv.regs[1] = 0xC0000100
        ref_sv.regs[2], ref_sv.regs[3], ref_sv.regs[4], ref_sv.regs[5] = 0x81, 0x7F, 0xFE, 0x05
        ref_sv.regs[12], ref_sv.regs[13] = 0x8001, 0x7FFE
        blk_sv = copy.deepcopy(ref_sv)
        bt_sv = BlockTranslator(max_insns=32)
        ex_r2 = run(ref_sv, Reference(), budget=64)
        ex_b2 = bt_sv.run_blocks(blk_sv, budget=64)
        self.assertEqual(ex_b2.trap, ("ebreak", 0))
        self.assertEqual(ex_b2.trap, ex_r2.trap)
        self.assertEqual(blk_sv, ref_sv)
        self.assertEqual(bt_sv.blocks_executed, 1)
        self.assertEqual(bt_sv.rollbacks, 0)


if __name__ == "__main__":
    unittest.main()
