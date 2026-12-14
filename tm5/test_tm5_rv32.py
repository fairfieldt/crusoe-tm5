#!/usr/bin/env python3

import copy
from pathlib import Path
import random
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rv32_frontend import MASK, Reference, State, decode, run, step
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


if __name__ == "__main__":
    unittest.main()
