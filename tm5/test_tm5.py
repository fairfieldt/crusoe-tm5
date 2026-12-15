#!/usr/bin/env python3

import hashlib
import os
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tm5 import CODE, LINK, RAM, ROM, CPU, Flags, Memory, MASK, NOP, Stop, decode, trace_line
from tm5_boot import Board, baseline, compressor_case, probes


def rr(op, d, a, b):
    return op << 20 | d << 14 | a << 8 | b << 2 | 3


def ri(op, d, a, imm):
    return op << 20 | d << 14 | a << 8 | (imm & 255)


def alu(op, second=NOP, commit=True):
    return (second, op | 0x40000000 | (int(commit) << 31))


def cpu(*bundles, regs=None, trace=None):
    m = Memory()
    m.map(CODE, 0, b"".join(struct.pack(f"<{len(b)}I", *b) for b in bundles))
    m.map(RAM, 0, bytes(12))
    return CPU(m, 0, regs, trace=trace)


class TestTM5(unittest.TestCase):
    def test_forms(self):
        self.assertEqual(decode((7, 0xD8303F00)).literal, 7)
        self.assertEqual(decode((NOP, 0xE0000000)).branch, NOP)
        self.assertEqual(decode((0, NOP, NOP, 0x83B00600)).literal, 0)
        self.assertEqual(decode((0, NOP | 1 << 31, NOP, 0x83B00600)).branch, 0)
        for words in [(), (NOP,), (NOP, NOP), (0, 0xD4B00000, 0, 0)]:
            with self.assertRaisesRegex(Stop, "truncated"):
                decode(words)

    def test_integer(self):
        for op, val in {0x100: 4, 0x110: 2, 0x118: 2, 0x120: 1, 0x130: 2,
                        0x138: 3, 0x170: 2}.items():
            c = cpu(alu(rr(op, 2, 0, 1)), regs={0: 3, 1: 1})
            c.step()
            self.assertEqual(c.read_reg(2), val)
        for op, x, v, expected in [(0x103, 0, -1, MASK), (0x123, 15, -8, 8),
                                   (0x13B, 15, 16, 31), (0x163, 7, 8, 0),
                                   (0x173, 5, -1, 6), (0x93, 3, 31, 1 << 31),
                                   (0x9B, MASK, 31, 1), (0xA3, 0x80000001, 1, 3),
                                   (0xA3, 0xFFFFFFFF, 0, MASK)]:
            c = cpu(alu(ri(op, 2, 0, v)), regs={0: x})
            c.step()
            self.assertEqual(c.read_reg(2), expected)
            if op == 0x163:
                self.assertTrue(c.flags.z)
        for op, val in {0x183: 0, 0x1A3: 0, 0x1F3: 2, 0x1BB: MASK}.items():
            reg = 63 if op == 0x1BB else 0
            c = cpu(alu(ri(op, 1, reg, 0), MASK), regs={0: 1})
            c.step()
            self.assertEqual(c.read_reg(1), val if op != 0x1A3 else 1)
        c = cpu(alu(rr(0x139, 1, 63, 63)))
        c.step()
        self.assertEqual(c.read_reg(1), MASK)

    def test_comparisons(self):
        for a in (0, 1, 0x7FFFFFFF, 0x80000000, MASK):
            for b in (0, 1, 0x7FFFFFFF, 0x80000000, MASK):
                f = Flags.sub(a, b)
                sa, sb = [int.from_bytes(v.to_bytes(4, "little"), "little", signed=True)
                          for v in (a, b)]
                for cc, expect in ((2, a < b), (4, a == b), (6, a <= b),
                                   (8, bool((a - b) & (1 << 31))), (12, sa < sb), (14, sa <= sb)):
                    self.assertEqual(f.condition(cc), expect)
                    self.assertNotEqual(f.condition(cc + 1), expect)
        with self.assertRaisesRegex(Stop, "condition"):
            f.condition(10)

    def test_parallel_and_prior_flags(self):
        c = cpu(alu(ri(0x103, 0, 0, 1), ri(0x103, 1, 0, 2)),
                (0xA8000003, 0xE0000000 | ri(0x173, 62, 0, 1)), regs={0: 1})
        c.flags = Flags.sub(1, 1)
        c.step()
        self.assertEqual(c.regs, {0: 2, 1: 3})
        c.step()
        self.assertEqual(c.pc, 24)
        self.assertFalse(c.flags.z)

    def test_memory_commit_forward_and_rollback(self):
        store = (ri(0x103, 0, 0, 4), 0x20000000 | rr(0x44, 12, 1, 0))
        load = (NOP, 0x20000000 | rr(0x50, 2, 4, 63))
        c = cpu(store, load, alu(NOP), regs={0: 0, 1: 0x44332211})
        c.step()
        c.step()
        self.assertEqual(c.read_reg(2), 0x44332211)
        self.assertEqual(c.mem.read(RAM, 0, 4), bytes(4))
        c.rollback()
        self.assertEqual((c.pc, c.regs, c.pending), (0, {0: 0, 1: 0x44332211}, {}))
        c.run((24,), 3)
        c.rollback()
        self.assertEqual(c.mem.read(RAM, 0, 4), bytes.fromhex("11223344"))
        self.assertEqual(c.pc, 24)

    def test_indirect_and_direct(self):
        c = cpu((0x82000002, 0xF4B00000), (0x80000004, 0xF4B00000),
                (0, 0xF4B00000), (0, 0xF4B00000), (0x02000000, 0xF4B00000))
        for pc in (16, 8, 32, 8):
            c.step()
            self.assertEqual(c.pc, pc)
        self.assertEqual(c.read_link(), 40)
        c = cpu(alu(NOP, 0x46803A03), alu(NOP, 0x46007A03), regs={0: 24})
        c.run((16,), 2)
        self.assertEqual(c.read_reg(1), 24)

    def test_csr_and_spaces(self):
        c = cpu(alu(NOP, 0x56803603), alu(NOP, 0x56007603),
                (NOP, 0xA40081FF), regs={0: 9})
        c.csrs[(0x560, 54)] = 3
        c.mem.map(ROM, 0, bytes.fromhex("decafbad"))
        c.run((24,), 3)
        self.assertEqual(c.regs[1], 9)
        self.assertEqual(c.regs[2], 0xADFBCADE)

    def test_faults_do_not_publish(self):
        for words, reason in [
            (alu(0xFFFFFFFF), "unknown-alu"),
            (alu(NOP, 0x5E8037FF), "unmodeled-csr"),
            (alu(ri(0x103, 0, 1, 1)), "uninitialized-register"),
            (alu(ri(0x103, 0, 0, 1), ri(0x103, 0, 0, 2)), "destination"),
            (alu(ri(0x173, 62, 0, 1), ri(0x173, 62, 0, 2)), "flags-collision"),
            ((0xA8000002, 0xF4B00000), "uninitialized-flags"),
            ((0x80800003, 0xF4B00000), "unknown-branch"),
            ((0, 0xF4B00000), "pc-alignment"),
            ((NOP, 0xA2C00003), "unknown-lsu"),
            ((NOP, 0xA0000000 | rr(0x50, 1, 4, 0)), "alignment"),
            ((NOP, 0xA0000000 | rr(0x50, 1, 0, 63)), "memory-space"),
            ((ri(0x103, 0, 0, 1), 0xA0000000 | rr(0x44, 28, 0, 2)), "unmapped"),
            ((1, NOP, NOP, 0x83B00600), "unconsumed-literal"),
        ]:
            with self.subTest(words=words):
                c = cpu(words, regs={0: 1, 2: 12})
                c.csrs[LINK] = 7
                old = c.regs.copy()
                with self.assertRaisesRegex(Stop, reason):
                    c.step()
                self.assertEqual((c.pc, c.steps, c.regs), (0, 0, old))
                self.assertEqual(c.stops[reason], 1)
                self.assertFalse(c.pending)
                self.assertEqual(c.mem.read(RAM, 0, 12), bytes(12))

    def test_scheduler_atoms(self):
        def sony(*words, regs=None):
            c = cpu(*words, regs=regs or {0: 0, 1: 0x1234FFFF, 2: 0xAABB8000})
            c.sony = True
            c.csrs[0x460, 0] = 2
            return c

        for cmp, select in ((0x136, 0x1A0), (0x172, 0x1A8)):
            c = sony(alu(ri(cmp, 62, 1, -1)), alu(rr(select, 3, 1, 2) & ~1))
            c.run((16,))
            self.assertEqual(c.regs[3], 65535)
        for value, expected in ((0xFFFF, 0x46), (0, 0x13), (0x7FFF, 0x887)):
            c = sony(alu(ri(0x136, 62, 1, -1)), regs={1: value})
            c.step()
            self.assertEqual(c.csrs[0x460, 0], expected)
        for value in (7, 8, 9, MASK):
            c = sony(alu(ri(0x173, 62, 1, 8)), alu(NOP, ri(0x1FB, 2, 1, 8)),
                     regs={1: value})
            c.run((16,))
            self.assertEqual(c.regs[2], value if value == MASK else min(value, 8))
        for off in range(-16, 16):
            atom = rr(8 + ((off & 31) >> 2), 3, 1, 2) & ~3 | (off & 3)
            c = sony(alu(atom), regs={1: 23, 2: 16})
            c.step()
            self.assertEqual(c.regs[3], 39 + off)
        c = sony(alu(NOP, 0x740EC08F), regs={59: 0, 35: 0x7F8})
        with self.assertRaisesRegex(Stop, "selector"):
            c.step()
        c.csrs[0x740, 0x7F8] = 1
        c.step()
        self.assertEqual(c.regs[59], 1)
        c = sony((NOP, 0xA0000000 | rr(0x54, 28, 1, 0)), regs={0: 1, 1: 0x11223344})
        c.mem.locate(RAM, 0, 4)[0][0] = 0xAA
        c.step()
        self.assertEqual(c.mem.read(RAM, 0, 4), bytes.fromhex("aa443322"))
        for op, lower in ((0x033, 15), (0x03B, 16)):
            c = sony(alu(ri(op, 31, 0, 15)), regs={0: lower - 1})
            with self.assertRaisesRegex(Stop, "guest-limit"):
                c.step()
            c.regs[0] = lower
            c.step()

    def test_software_check_and_restore(self):
        from tm5 import IRAM_BASE, LOCAL
        raw = (0xAA80012E, 0x8235DD00, 0x4680248B, 0x03B00600)
        seed = {(0x460, 59): 0x302708, (0x5E0, 55): 0x1078, (LOCAL + 5, 0x65): MASK,
                (LOCAL + 5, 0xA4): 0x1000000, (0x4E0, 48): 0x1000000, LINK: 0x302998}
        c = CPU(Memory(), IRAM_BASE + 0x8B8, {29: 5}, seed, sony=True)
        c.pc, c.regs[29] = IRAM_BASE + 0x940, 1
        c.csrs[LINK], c.csrs[LOCAL + 5, 0x65] = 0, MASK - 1
        c.pending[8] = 99
        with self.assertRaisesRegex(Stop, "profile-context"):
            c.execute(decode(raw))
        self.assertEqual((c.steps, c.pc, c.pending), (0, IRAM_BASE + 0x940, {8: 99}))
        c.pending.clear()
        c.execute(decode(raw))
        self.assertEqual((c.steps, c.commits, c.pc, c.regs), (1, 0, 0x11A8A0, {29: 5, 48: 23}))
        self.assertEqual(c.csrs, seed | {(0x4E0, 59): 0x40008B8, (0x4E0, 56): 0x4000940})
        self.assertEqual(c.last["rollback"], IRAM_BASE + 0x8B8)

    def test_dirty_csr_rollback(self):
        # An uncommitted write must neither leak nor disappear across a
        # later commit. Verify the fast path with two committed changes.
        c = cpu(alu(NOP), alu(NOP, 0x4EB03102, False), alu(NOP),
                alu(NOP, 0x4EB03103, False))
        c.sony = True
        c.csrs[0x4E0, 49] = 0
        c.run((16,))
        c.rollback()
        self.assertEqual(c.csrs[0x4E0, 49], 0)
        c.run((32,))
        c.rollback()
        self.assertEqual(c.csrs[0x4E0, 49], 2)

    def test_signed_wide_and_restart(self):
        from tm5 import IRAM, IRAM_IMAGE, WIDE
        op = decode(alu(NOP, rr(0x860, 2, 0, 1)))
        for a, b in ((2600, -1431655765), (-1, -2147483648), (-7, 3), (2, 2147483647)):
            c = CPU(Memory(), 0, {}, {(WIDE, 0): a & MASK, (WIDE, 1): b & MASK}, sony=True)
            c.execute(op)
            self.assertEqual(c.csrs[WIDE, 2], a * b & ((1 << 64) - 1))
        check = decode(alu(ri(0x073, 31, 0, -1)))
        for a in (-2, -1, 0, 1):
            c = CPU(Memory(), 0, {0: a & MASK}, {}, sony=True)
            if a <= -1:
                with self.assertRaisesRegex(Stop, "signed-limit"):
                    c.execute(check)
            else:
                c.execute(check)
        for pc, atom in ((0x11AE10, 0x79800003), (0x11AE20, 0x31300000)):
            c = CPU(Memory(), pc, {}, {IRAM_IMAGE: 0, (0x4E0, 49): 0}, sony=True)
            op = decode(alu(NOP, atom))
            with self.assertRaisesRegex(Stop, "restart-control"):
                c.execute(op)
            c.csrs[IRAM, 1001] = 1
            c.csrs[0x4E0, 49] = 1
            with self.assertRaisesRegex(Stop, "restart-control"):
                c.execute(op)
            c.csrs[0x4E0, 49] = 0
            c.execute(op)

    def test_speculative_pci_output_rollback(self):
        from tm5 import LOCAL
        csrs = {(0x460, 0): 0x246, (0x460, 59): 0x1C0C40, (0x5E0, 55): 0x1FFD,
                (0x4E0, 48): 0x1000000, (LOCAL + 5, 0xA4): 0x1000000}
        c = CPU(Memory(), 0x302090, {8: 0xA31B}, csrs, sony=True)
        c.pc = 0xA2760
        c.regs.update({8: 0xA33C, 36: 0x3020D0})
        c.csrs.update({(0x460, 0): 0x46, (0x460, 59): 0x3020D0, (LOCAL + 5, 0x85): 1})
        b = decode((0x45000000, 0x4207A4FF))
        c.pending[0] = 1
        with self.assertRaisesRegex(Stop, "output-context"):
            c.execute(b)
        self.assertEqual((c.pc, c.regs[8]), (0xA2760, 0xA33C))
        c.pending.clear()
        c.execute(b)
        self.assertEqual((c.pc, c.regs[48], c.regs[8]), (0x11A8A0, 30, 0xA31B))
        self.assertEqual(c.csrs[0x460, 0], 0x246)
        self.assertEqual(c.csrs[0x460, 59], 0x1C0C40)
        self.assertNotIn((LOCAL + 5, 0x85), c.csrs)
        self.assertEqual((c.csrs[0x4E0, 59], c.csrs[0x4E0, 56]), (0x302090, 0xA2760))

    def test_keyboard_version(self):
        c = CPU(Memory(), 0, {0: 0x12345600}, sony=True)

        def write(port, value):
            c.regs.update({40: port, 41: value})
            c.execute(decode((NOP, 0xAC4680A1)))
            c.execute(decode((NOP, 0xA442A9A1)))

        def read(port):
            c.regs[40] = port
            c.execute(decode((NOP, 0xA40012A1)))
            self.assertEqual(c.regs[0] >> 8, 0x123456)
            return c.regs[0] & 255

        for command in (0xA7, 0xAD):
            write(0x64, command)
            self.assertEqual(read(0x64), 0x18)
        self.assertEqual(read(0x60), 0)
        with self.assertRaisesRegex(Stop, "kbd-data"):
            write(0x60, 0x88)
        write(0x64, 0xBE)
        write(0x60, 0x88)
        for value in b"       \x00":
            self.assertEqual(read(0x64), 0x19)
            self.assertEqual(read(0x60), value)
        self.assertEqual(read(0x64), 0x18)
        with self.assertRaisesRegex(Stop, "kbd-command"):
            write(0x64, 0x00)
        write(0x64, 0xAA)
        self.assertEqual(read(0x64), 0x1D)
        self.assertEqual(read(0x60), 0x55)
        self.assertEqual(read(0x64), 0x1C)
        write(0x64, 0x60)
        write(0x60, 0x55)
        write(0x64, 0xB1)
        write(0x64, 0xBE)
        write(0x60, 0x8C)
        write(0x64, 0xFF)
        self.assertEqual(read(0x64), 0x1C)
        self.assertEqual(read(0x60), 0x55)
        write(0x64, 0xB2)
        write(0x60, 0xFF)
        for value in (0xFA, 0xAA):
            self.assertEqual(read(0x64), 0x1D)
            self.assertEqual(read(0x60), value)
        self.assertEqual(read(0x64), 0x1C)

    def test_smbus(self):
        from tm5 import EEPROM
        c = CPU(Memory(), 0, {0: 0xABCD1234}, sony=True)

        def write(port, value):
            c.regs.update({40: port, 41: value})
            c.execute(decode((NOP, 0xAC4680A1)))
            c.execute(decode((NOP, 0xA442A9A1)))

        def read(port):
            c.regs[40] = port
            c.execute(decode((NOP, 0xA40012A1)))
            self.assertEqual(c.regs[0] >> 8, 0xABCD12)
            return c.regs[0] & 255

        write(0x8040, 255)
        self.assertEqual(read(0x8040), 4)
        write(0x8041, 4)
        self.assertEqual(read(0x8040), 0x80)
        write(0x8041, 0x20)
        write(0x8047, 2)
        for address, status in ((0xA1, 0x10), (0xAF, 0x14), (0xAE, 0x14), (0xAF, 0x14)):
            write(0x8043, address)
            write(0x8044, 0xC7 if address == 0xAE else 0)
            write(0x8042, 255)
            self.assertEqual(read(0x8040), status)
            if address == 0xAF:
                self.assertEqual(read(0x8044), c.csrs.get((EEPROM, 2), 255))
        self.assertEqual(c.csrs[EEPROM, 2], 0xC7)
        with self.assertRaisesRegex(Stop, "unmodeled-port"):
            write(0x8048, 1)

    def test_data_descriptor(self):
        from tm5 import DESCRIPTOR, GUEST, LOCAL
        c = CPU(Memory(), 0, {40: 8}, {(LOCAL + 5, 0x23): 0x60000011,
                                       (0x460, 30): 23, (0x4E0, 30): 0xF573C}, sony=True)
        c.mem.map(GUEST, 0xF5744, bytes.fromhex("ffff000000938f00"))
        for op in (0x5109BFA3, 0x5009A6A3):
            c.execute(decode(alu(NOP, op)))
        self.assertEqual(c.regs[38], 0xF5744)
        c.execute(decode((NOP, 0x2780309B)))
        load = decode(alu(NOP, rr(0x538, 13, 3, 40)))
        c.csrs[DESCRIPTOR, 0] ^= 1 << 55
        with self.assertRaisesRegex(Stop, "descriptor-type"):
            c.execute(load)
        self.assertNotIn(13, c.regs)
        c.csrs[DESCRIPTOR, 0] ^= 1 << 55
        c.execute(load)
        self.assertEqual((c.regs[13], c.csrs[0x460, 19], c.csrs[0x460, 27]), (0, 8, MASK))
        c.mem.map(GUEST, 0xF574C, bytes.fromhex("ffff000000930000"))
        c.regs[40] = 16
        for op in (0x5109BFA3, 0x5009A6A3):
            c.execute(decode(alu(NOP, op)))
        self.assertEqual(c.regs[38], 0xF574C)
        c.execute(decode((NOP, 0x2780309B)))
        c.execute(load)
        self.assertEqual((c.regs[13], c.csrs[0x460, 19], c.csrs[0x460, 27],
                          c.csrs[0x4E0, 19]), (0, 16, 0xFFFF, 0x93))
        for selector, limit in ((8, 14), (16, 22), (12, 23), (0, 23)):
            c.regs[40], c.csrs[0x460, 30] = selector, limit
            with self.assertRaisesRegex(Stop, "descriptor-selector"):
                c.execute(decode(alu(NOP, 0x5109BFA3)))

    def test_generated_constraint_retry(self):
        from tm5 import LOCAL, POOL_BASE
        csrs = {(LOCAL + 5, 0xA4): 0x40000, (0x4E0, 48): 0x40000,
                (0x460, 59): 0xEC1EA0, (0x5E0, 55): 0x1FFD}
        checks = decode((0x0233D400, 0x4233D601))
        c = CPU(Memory(), POOL_BASE, {20: 0, 22: 1}, csrs, sony=True)
        c.execute(checks)
        self.assertEqual(c.pc, POOL_BASE + 8)
        for reg in (20, 22):
            c = CPU(Memory(), POOL_BASE, {20: 0, 22: 1}, csrs, sony=True)
            c.regs[reg] = MASK
            c.pc += 264
            with self.assertRaisesRegex(Stop, "output-context"):
                c.execute(checks)
            c.pc = POOL_BASE + 8
            c.execute(checks)
            self.assertEqual((c.pc, c.regs[48], c.csrs[0x4E0, 59]), (0x11A8A0, 15, POOL_BASE))
            self.assertEqual((c.regs[20], c.regs[22]), (0, 1))

    def test_memory_probe_retry(self):
        from tm5 import LOCAL, POOL_BASE, VAIO_TOM
        addr = VAIO_TOM << 16
        regs = {0: 1, 7: addr, 8: 0x566A, 10: 0, 11: 0x70D90, 26: addr + 4, 28: addr}
        csrs = {(LOCAL + 6, 0x29): 0x08000000, (LOCAL + 5, 0x23): 0x10,
                (LOCAL + 5, 0xA4): 0x40000, (0x4E0, 48): 0x40000, (0x460, 59): 0xEC1EA0,
                (0x5E0, 55): 0x1FFD}
        c = CPU(Memory(), POOL_BASE, regs, csrs, sony=True)
        probe = decode((0x134F8003, 0x34400073))
        with self.assertRaisesRegex(Stop, "memory-probe-context"):
            c.execute(probe)
        c.pc += 8
        c.execute(probe)
        self.assertEqual((c.pc, c.regs[48], c.csrs[0x4E0, 59]), (0x11A8A0, 30, POOL_BASE))
        self.assertFalse(c.pending)
        for p in (addr, addr + 4):
            c.regs[28] = p
            c.execute(decode((NOP, 0x20000000 | rr(0x44, 56, 0, 28))))
            self.assertFalse(c.pending)
            self.assertEqual(c.guest_data(p, 4), 0)
        for p, size in ((addr, 1), (addr + 8, 4)):
            with self.assertRaisesRegex(Stop, "guest-ram"):
                c.guest_data(p, size)
        c.csrs[LOCAL + 5, 0x23] |= 1 << 31
        with self.assertRaisesRegex(Stop, "guest-paging"):
            c.guest_data(addr, 4)

    def test_word_and_dword_carry(self):
        for bits, width in ((16, 2), (32, 3)):
            mask = (1 << bits) - 1
            sign = 1 << (bits - 1)
            for a, b in ((0, 0), (mask, 1), (sign - 1, 0), (sign, mask), (0, mask)):
                for carry in (0, 1):
                    for sub, op in ((False, 0x10C), (True, 0x12C)):
                        c = CPU(Memory(), 0xFE260, {3: 0xABCD0000, 27: b, 28: a},
                                {(0x460, 0): 0x202 | carry}, sony=True)
                        c.execute(decode(alu(NOP, rr(op, 3, 28, 27) & ~3 | width)))
                        mult = -1 if sub else 1
                        total = a + mult * (b + carry)
                        value = total & mask
                        signed = ((a ^ sign) - sign) + mult * ((b ^ sign) - sign + carry)
                        flags = 0x202 | int(not 0 <= total <= mask)
                        flags |= int((value & 255).bit_count() % 2 == 0) << 2
                        flags |= int(not 0 <= (a & 15) + mult * ((b & 15) + carry) <= 15) << 4
                        flags |= int(value == 0) << 6 | int(value >= sign) << 7
                        flags |= int(not -sign <= signed < sign) << 11
                        self.assertEqual(c.regs[3], value | (0xABCD0000 & ~mask))
                        self.assertEqual(c.csrs[0x460, 0], flags)

    def test_reverse_split_read(self):
        from tm5 import LOCAL
        for offset in range(4):
            c = CPU(Memory(), 0x179358, {27: 0x104 + offset, 41: 0x100 + offset, 35: MASK},
                    {(LOCAL + 6, 0x29): 0x08000000, (LOCAL + 5, 0x23): 0x10}, sony=True)
            c.guest_words = {0x100: 0x03020100, 0x104: 0x07060504}
            c.execute(decode((NOP, 0x20000000 | rr(0x58, 35, 48, 27))))
            c.execute(decode((NOP, 0x20000000 | rr(0x50, 35, 48, 41))))
            self.assertEqual(c.regs[35], int.from_bytes(bytes(range(offset, offset + 4)), "little"))

    def test_fnstcw(self):
        from tm5 import FP, LOCAL
        c = CPU(Memory(), 0x10F0B0, {34: 0x467, 58: 0x67},
                {(LOCAL + 6, 0x29): 0x08000000, (LOCAL + 5, 0x23): 0x10,
                 (0x5E0, 0): 0x0830C001, (0x460, 27): 0x67, (FP, 1): 0x37F, LINK: 0x71000}, sony=True)
        op = decode((0, 0x9C003A00, NOP, 0x0BCE0089))
        with self.assertRaisesRegex(Stop, "guest-limit"):
            c.execute(op)
        self.assertFalse(c.pending)
        c.csrs[0x460, 27] = 0x68
        c.execute(op)
        self.assertEqual(c.guest_data(0x467, 2), 0x37F)
        self.assertFalse(c.guest_words)
        self.assertIn(("guest-store", 0x467, 0x37F), c.last["reads"])
        c.execute(decode(alu(NOP)))
        self.assertEqual(c.guest_data(0x467, 2), 0x37F)
        with self.assertRaisesRegex(Stop, "guest-uninitialized"):
            c.guest_data(0x469, 1)

    def test_guest_geometry(self):
        from tm5 import LOCAL
        c = CPU(Memory(), 0, {46: 0, 36: 0xC3C3C3C3},
                {(LOCAL + 6, 0x29): 0x40000000, (LOCAL + 5, 0x23): 0x60000010}, sony=True)
        store = decode((NOP, 0x20000000 | rr(0x44, 56, 36, 46)))
        load = decode((NOP, 0x20000000 | rr(0x40, 32, 48, 46)))
        c.execute(store)
        self.assertEqual(c.guest_words, {})
        for address in (0, 32 << 20, 128 << 20):
            c.regs[46] = address
            c.execute(load)
            self.assertEqual(c.regs[32], 0xC3C3C3C3)
        c.rollback()
        with self.assertRaisesRegex(Stop, "guest-uninitialized"):
            c.execute(load)
        c.execute(store)
        c.execute(decode(alu(NOP)))
        self.assertEqual(c.guest_words, {0: 0xC3C3C3C3})
        for address, fault in ((2, "guest-uninitialized"), (4 << 20, "guest-uninitialized"),
                               (0x40000000, "guest-ram")):
            c.regs[46] = address
            with self.assertRaisesRegex(Stop, fault):
                c.execute(load)
        c.csrs[LOCAL + 5, 0x23] |= 0x80000000
        with self.assertRaisesRegex(Stop, "guest-paging"):
            c.execute(store)

    def test_guest_partial_stores(self):
        from tm5 import LOCAL
        for width, n in enumerate((1, 2, 4), 1):
            for offset in range(4):
                c = CPU(Memory(), 0, {46: offset, 36: 0x44332211},
                        {(LOCAL + 6, 0x29): 0x08000000, (LOCAL + 5, 0x23): 0x10}, sony=True)
                c.guest_words = {0: 0x76543210, 4: 0xFEDCBA98}
                before = c.guest_words.copy()
                expected = bytearray.fromhex("1032547698badcfe")
                expected[offset:offset+n] = bytes.fromhex("11223344")[:n]
                store = decode((NOP, 0x20000000 | (rr(0x44, 56, 36, 46) & ~3) | width))
                c.execute(store)
                self.assertEqual(c.guest_words, before)
                self.assertEqual(c.guest_data(offset, n), 0x44332211 & ((1 << (8*n))-1))
                c.rollback()
                self.assertEqual(c.guest_words, before)
                self.assertFalse(c.pending)
                c.execute(store)
                c.execute(decode(alu(NOP)))
                self.assertEqual(struct.pack("<II", *c.guest_words.values()), expected)

    def test_decompressor_indexes(self):
        # Effective address arithmetic for both LODSB (N FF5D0) and STOSB
        # (N FF6A0) wraps the low word and preserves the guest high half.
        for reg in (6, 7):
            c = CPU(Memory(), 0xFF6A0, {reg: 0xF4401, 22: 1}, sony=True)
            c.execute(decode(alu(rr(0x100, reg, reg, 22) & ~1)))
            self.assertEqual(c.regs[reg], 0xF4402)
            c.regs[reg] = 0xF0000
            c.execute(decode(alu(rr(0x130, reg, reg, 22) & ~1)))
            self.assertEqual(c.regs[reg], 0xFFFFF)
        c = CPU(Memory(), 0, {0: 0xABCD1234, 1: 0xABCD0010}, {(0x460, 0): 2}, sony=True)
        c.execute(decode(alu(ri(0x097, 0, 0, 16))))
        self.assertEqual(c.regs[0], 0x12340000)
        self.assertEqual(c.csrs[0x460, 0] & 1, 1)
        c.execute(decode(alu(ri(0x09E, 1, 1, 2))))
        self.assertEqual(c.regs[1], 0xABCD0004)
        c.execute(decode(alu(ri(0x153, 62, 1, 31))))
        self.assertFalse(c.flags.z)

    def test_decompressor_split_dword(self):
        from tm5 import LOCAL
        c = CPU(Memory(), 0x178C90, {0: 0xABCD1234, 41: 2, 37: 6, 7: 0x4540E, 22: 1},
                {(LOCAL + 6, 0x29): 0x08000000, (LOCAL + 5, 0x23): 0x10}, sony=True)
        c.guest_words = {0: 0, 4: 0}
        c.execute(decode((0, 0x14800003, 0x0501D61F, 0x054E00A7)))
        self.assertEqual(c.guest_data(2, 4), 0xABCD1234)
        self.assertEqual(c.guest_words, {0: 0, 4: 0})
        c.execute(decode((0x050A56A7, 0x25CE0097)))
        c.execute(decode(alu(NOP)))
        self.assertEqual(c.guest_words, {0: 0x12340000, 4: 0xABCD})
        self.assertEqual((c.regs[7], c.regs[41]), (0x45412, 6))

    def test_partial_uninitialized(self):
        from tm5 import LOCAL
        c = CPU(Memory(), 0, {46: 3, 36: 0x2211},
                {(LOCAL + 6, 0x29): 0x08000000, (LOCAL + 5, 0x23): 0x10}, sony=True)
        c.execute(decode((NOP, 0x20000000 | rr(0x44, 56, 36, 46) & ~1)))
        for commit in (False, True):
            if commit:
                c.execute(decode(alu(NOP)))
            self.assertEqual(c.guest_data(3, 2), 0x2211)
            for addr in (2, 5):
                with self.assertRaisesRegex(Stop, "guest-uninitialized"):
                    c.guest_data(addr, 1)

    def test_shadow(self):
        from tm5 import GUEST, LOCAL
        c = CPU(Memory(), 0, {}, {(LOCAL + 6, 0x29): 0x08000000,
                                 (LOCAL + 5, 0x23): 0x10}, sony=True)
        c.mem.map(RAM, 0x221DF9, bytes.fromhex("1f213300000002"))
        self.assertEqual([c.shadow(i << 14) for i in range(48, 64)],
                         [1, 2, 3, 3, 0, 0, 0, 0, 0, 0, 2, 0, 1, 1, 1, 1])
        c.mem.map(GUEST, 0xE8000, b"rom!")
        c.guest_words = {0xE8000: 1, 0xF0000: 2}
        self.assertEqual(c.guest_data(0xE8000, 4), int.from_bytes(b"rom!", "little"))
        self.assertEqual(c.guest_data(0xF0000, 4), 2)
        self.assertEqual(c.guest_word(0xE8000), 0xE8000)
        with self.assertRaisesRegex(Stop, "guest-ram"):
            c.guest_word(0xF0000)
        c.regs.update({36: 0xBEEF, 38: 0xF0001})
        c.execute(decode((NOP, 0xAC4E009A)))
        c.execute(decode((NOP, 0xA44E249A)))
        self.assertEqual(c.guest_data(0xF0000, 4), 2)
        self.assertEqual(c.last["reads"], [("guest-store", 0xF0001, 0xBEEF)])
        self.assertFalse(c.pending)
        self.assertFalse(c.readonly_shadow(0xC3FFF, 2))

    def test_generated_not8(self):
        from tm5 import POOL_BASE
        c = CPU(Memory(), POOL_BASE, {1: 0x12340302, 35: 0x14203}, sony=True)
        # G 14210, the CMS lowers NOT CL after loading the table mask.
        c.execute(decode(alu(0x0E106300)))
        self.assertEqual(c.regs[1], 0x123403FC)

    def test_iram_tagged_return(self):
        from tm5 import IRAM_BASE, PUBLISHED, TAG_PC, POOL_BASE
        c = CPU(Memory(), IRAM_BASE + 0x780, {8: 0x5633, 11: 0xC0000},
                {(0x4B0, 0): 0, (0x460, 35): 23, (0x4B8, 23): 0xC5633,
                 (TAG_PC, 23): POOL_BASE}, sony=True)
        read = decode(alu(NOP, rr(0x4B0, 40, 0, 0)))
        with self.assertRaisesRegex(Stop, "return-tag"):
            c.execute(read)
        c.csrs[PUBLISHED, POOL_BASE] = True
        c.execute(read)
        self.assertEqual((c.csrs[LINK], c.regs[40]), (POOL_BASE, 0xC5633))

    def test_vbe_sbb_and_post_xor(self):
        from tm5 import POOL_BASE
        for carry in (0, 1):
            c = CPU(Memory(), 0xFDEC0, {18: 0, 36: 255},
                    {(0x460, 0): 0x202 | carry}, sony=True)
            c.execute(decode(alu(rr(0x12C, 40, 18, 36) & ~2)))
            self.assertEqual(c.regs[40], 1 - carry)
            self.assertEqual(c.csrs[0x460, 0] & 65, 1 | (carry << 6))
        c.pc = POOL_BASE
        c.regs.update({8: 0x12340000, 18: 0x10})
        c.execute(decode(alu(NOP, 0x11D21210)))
        self.assertEqual(c.regs[8], 0x12340000)
        self.assertEqual(c.csrs[0x460, 0] & 65, 64)

    def test_mov_ss_retirement(self):
        # N f8b98 after MOV SS at G c569b, then N 10b578.
        c = CPU(Memory(), 0xF8B98, {60: 0x10000D}, {(0x460, 33): 0x100001}, sony=True)
        c.execute(decode((0x468021F3, 0x54B00000)))
        self.assertEqual(c.csrs[0x460, 33], 0x10000D)
        c.pc = 0x10B578
        c.execute(decode((0x57B0220C, 0x54800003)))
        self.assertEqual(c.csrs[0x460, 33], 0x100001)

    def test_cmos_field_rotate(self):
        from tm5 import POOL_BASE
        # G f5ae5 ROR AL,CL then AND AL,AH. AL=97 and AH=ff must
        # leave 97 for the SMM configuration lookup at G f6637.
        for count in (0, 1, 4, 8):
            c = CPU(Memory(), POOL_BASE, {0: 0x1234FF97, 19: count},
                    {(0x460, 0): 0x246}, sony=True)
            c.execute(decode(alu(NOP, rr(0x0AC, 0, 0, 19) & ~2)))
            rotated = (0x97 >> count | 0x97 << (8 - count)) & 255
            self.assertEqual(c.regs[0], 0x1234FF00 | rotated)

    def test_smi_delivery_and_parity(self):
        from tm5 import LOCAL, IO, IRAM_BASE, IRAM_IMAGE, PCI, SMI
        c = CPU(Memory(), 0x8F5D0, {0: 0x6501, 25: 0xB1, 8: 0x70C5, 11: 0xF0000, 30: 1, 38: 2},
                {(PCI, 0x80008843): 0, (0x460, 0): 0x46, (0x460, 59): 0, (0x4E0, 49): 3,
                 IRAM_IMAGE: 0, (LOCAL + 5, 0x23): 0x10}, sony=True)
        c.execute(decode((NOP, 0xA0000000 | (rr(0x44, 10, 0, 25) & ~2))))
        self.assertEqual((c.csrs[IO, 0xB1], c.csrs[PCI, 0x80008843], c.csrs[SMI]), (1, 64, 1))
        c.flags = Flags(True, False, False, False)
        c.pc = 0x109B50
        c.execute(decode((0x800216B2, 0x9387FFFF, 0x1A879E9B, 0x03B00600)))
        self.assertEqual((c.pc, c.csrs[SMI], c.csrs[0x4E0, 49]), (IRAM_BASE + 0x38, 0, 0x43))
        self.assertEqual((c.csrs[0x4E0, 59], c.csrs[0x4E0, 56]), (0x10B590, 0x109B50))
        c.pc = 0xB6068
        c.execute(decode(alu(NOP, 0x73300001)))
        self.assertTrue(c.x86cc(10))
        c.csrs[0x460, 0] = 0x42
        self.assertFalse(c.x86cc(10))
        self.assertTrue(c.x86cc(11))

    def test_smi_aperture_and_page_check(self):
        from tm5 import LOCAL, POOL_BASE
        for ctrl, active, visible in ((0x48, 0, True), (8, 1, True), (8, 0, False), (0, 1, False)):
            c = CPU(Memory(), POOL_BASE, {32: 0x8FE0764},
                    {(LOCAL + 6, 0x29): 0x08000000, (LOCAL + 5, 0x23): 0x10,
                     (LOCAL + 5, 0x28): active, (LOCAL + 4, 0x4D): 0xFF00,
                     (LOCAL + 4, 0x4E): 0x8F40000, (LOCAL + 4, 0x4F): 0, (LOCAL + 4, 0x50): 0},
                    sony=True)
            c.mem.map(RAM, 0x221E12, bytes([ctrl]))
            self.assertEqual(c.page_address(0xA0764), 0x8FE0764 if visible else 0xA0764)
            if visible:
                self.assertEqual(c.guest_data(0xA8000, 4), 0)
                with self.assertRaisesRegex(Stop, "guest-uninitialized"):
                    c.guest_data(0xA8010, 1)
                c.csrs[LOCAL + 4, 0x4E] ^= 0x4000
                with self.assertRaisesRegex(Stop, "smram-window"):
                    c.page_address(0xA0764)
            else:
                with self.assertRaisesRegex(Stop, "guest-ram"):
                    c.guest_data(0xA8000, 4)
            c.execute(decode(alu(0x06B08FE0)))
            c.regs[32] = 0xE0000
            with self.assertRaisesRegex(Stop, "page-check"):
                c.execute(decode(alu(0x06B08FE0)))

    def test_iram_patch_requires_paired_stores(self):
        from tm5 import LOCAL, IRAM, IRAM_IMAGE
        pair = 0x73BC7F2180022DEC
        c = CPU(Memory(), 0x127CF0, {42: 0x11013},
                {IRAM_IMAGE: 0, (LOCAL + 6, 0x59): 0xBC, (0x4E0, 60): pair & MASK,
                 (0x4E0, 61): pair >> 32}, sony=True)
        c.mem.map(RAM, 0x17587C, struct.pack("<I", pair >> 32))
        c.pending.update({0x20A65C: 2, 0x175878: pair & MASK, 0x179AA8: 0x80022DC4})
        b = decode((0x4E8033AB, 0x54800003))
        with self.assertRaisesRegex(Stop, "iram-image"):
            c.execute(b)
        self.assertNotIn((IRAM, 19), c.csrs)
        c.pending[0x179AA8] = pair & MASK
        c.execute(b)
        self.assertEqual(c.csrs[IRAM, 19], pair)
        self.assertEqual(c.csrs[IRAM_IMAGE], 0)

    def test_generated_planar_rotate(self):
        from tm5 import POOL_BASE
        for value in (0x00, 0x7F, 0x80, 0xFF):
            for carry in (0, 1):
                flags = 0x246 | carry
                c = CPU(Memory(), POOL_BASE, {38: value, 36: 0x12340000, 8: 0x11223300, 18: value},
                        {(0x460, 0): flags}, sony=True)
                c.execute(decode(alu(NOP, 0x0B192601)))
                byte = (value << 1 | carry) & 255
                self.assertEqual((c.regs[36], c.csrs[0x460, 0]), (0x12340000 | byte, flags))
                c.execute(decode(alu(NOP, 0x0B521201)))
                self.assertEqual(c.regs[8], 0x11223300 | byte)
                self.assertEqual(c.csrs[0x460, 0] & 0x801,
                                 (value >> 7) | (((value ^ byte) >> 7) << 11))

    def test_vga_store_commit(self):
        from tm5 import LOCAL, PCI, VGA
        c = CPU(Memory(), 0x100AC0, {33: 0xA0000, 0: 0x1122},
                {(LOCAL + 6, 0x29): 0x08000000, (LOCAL + 5, 0x23): 0x10, (PCI, 0x80006004): 3,
                 (VGA, 0x3C402): 15, (VGA, 0x3C404): 6, (VGA, 0x3D414): 0,
                 (VGA, 0x3CE01): 0, (VGA, 0x3CE03): 0, (VGA, 0x3CE05): 0,
                 (VGA, 0x3CE06): 5, (VGA, 0x3CE08): 255}, sony=True)
        c.mem.map(RAM, 0x221E12, bytes(1))
        store = decode((NOP, 0x20000000 | (rr(0x44, 56, 0, 33) & ~1)))
        c.execute(store)
        self.assertFalse(c.guest_words)
        c.rollback()
        self.assertFalse(c.pending)
        c.execute(store)
        c.execute(decode(alu(NOP)))
        self.assertEqual(c.guest_words, {0x40000000: 0x22222222, 0x40000004: 0x11111111})
        c.csrs[VGA, 0x3C402] = 4
        c.regs[0] = 0xABCD
        c.execute(store)
        c.execute(decode(alu(NOP)))
        self.assertEqual(c.guest_words, {0x40000000: 0x22CD2222, 0x40000004: 0x11AB1111})
        c.csrs[VGA, 0x3CE05] = 1
        with self.assertRaisesRegex(Stop, "vga-mode"):
            c.execute(store)
        from tm5 import VBE
        c.csrs.update({(VBE, 4): 1, (VGA, 0x3C404): 14,
                       (VGA, 0x3CE05): 0x40, (VGA, 0x3D414): 0x40})
        for bank in (0, 9):
            c.csrs[VBE, 5] = bank
            c.regs[0] = 0x4100 + bank
            c.execute(store)
            c.execute(decode(alu(NOP)))
        self.assertEqual(c.guest_words[0x40000000], 0x22CD4100)
        self.assertEqual(c.guest_words[0x40090000] & 0xFFFF, 0x4109)
        c.csrs[VBE, 5] = 10
        with self.assertRaisesRegex(Stop, "vga-mode"):
            c.execute(store)

    def test_vbe_ports_and_edid(self):
        from tm5 import PCI, VAIO_EDID
        c = CPU(Memory(), 0x97EF0, {25: 0x1CE, 0: 4}, {(PCI, 0x80006004): 2,
                (PCI, 0x8000601A): 0x10, (PCI, 0x8000601B): 0xFC}, sony=True)
        for addr, value in ((0x1CE, 4), (0x1CF, 2), (0x1CE, 1)):
            c.pc = 0x97EF0
            c.regs.update({25: addr, 0: value})
            c.execute(decode((NOP, 0xA5428066)))
        c.pc = 0x97960
        c.regs.update({25: 0x1CF, 0: 0x12340000})
        c.execute(decode((NOP, 0xA5001266)))
        self.assertEqual(c.regs[0], 0x12343E80)
        self.assertEqual(bytes(c.guest_data(0xFC100000 + i, 1) for i in range(256)), VAIO_EDID)
        self.assertEqual(hashlib.sha256(VAIO_EDID).hexdigest(),
                         "e2020bcce3f0c2edfbd7be364150dd7d45e737f75df86433308bcba84f9079c1")
        c.csrs[PCI, 0x80006004] = 0
        with self.assertRaisesRegex(Stop, "pci-edid"):
            c.guest_data(0xFC100000, 1)

    def test_generated_isapnp_loop(self):
        from tm5 import POOL_BASE
        # G 52bd9..52be4. The CMS rotates the byte into bits 24..31 of
        # r16 before shifting the low byte. The other lanes must survive.
        raw = [(0x0A900001, 0x57204101), (0x0AB4C008, 0x54B00000),
               (0x1394C000, 0x54B00000), (0x13B41300, 0x54B00000),
               (0x09141307, 0x54B00000), (0x0AB01018, 0x54B00000),
               (0xAB016A2E, 0x71C00041)]
        c = CPU(Memory(), POOL_BASE, {0: 0x8000006A, 1: 32}, {(0x460, 0): 0x46}, sony=True)
        key = 0x6A
        for i in range(32):
            c.pc = POOL_BASE
            for pair in raw:
                c.execute(decode(pair))
            key = (key >> 1) | (((key ^ (key >> 1)) & 1) << 7)
            self.assertEqual(c.regs[0] & 255, key)
            self.assertEqual(c.regs[1], 31 - i)
            self.assertEqual(c.pc, 0xB5170 if i != 31 else POOL_BASE + 56)

    def test_generated_constants(self):
        from tm5 import POOL_BASE
        c = CPU(Memory(), POOL_BASE, {3: 0x1234D680, 7: 0x11223344}, {(0x460, 0): 0x42}, sony=True)
        c.execute(decode((128, 0x5860C300)))
        self.assertEqual(c.regs[3], 0x1234D700)
        c.execute(decode(alu(NOP, 0x0DA1FF01)))
        self.assertEqual(c.regs[7], 0x11228000)

    def test_cmos_arithmetic(self):
        from tm5 import POOL_BASE
        for base in (0x7F, 0xFF, 0x80, 0):
            for carry in (0, 1):
                flags = 0x202 | carry
                c = CPU(Memory(), POOL_BASE, {28: 0x11223300 | base, 27: 0},
                        {(0x460, 0): flags}, sony=True)
                c.execute(decode(alu(0x10971C00)))
                self.assertEqual(c.regs[28], 0x11223300 | ((base + carry) & 255))
                self.assertEqual(c.csrs[0x460, 0], flags)
                c.regs[28] = base
                c.pc = 0xFDF10
                c.execute(decode(alu(NOP, rr(0x10C, 36, 28, 27) & ~2)))
                self.assertEqual(c.regs[36], (base + carry) & 255)
                self.assertEqual(c.csrs[0x460, 0] & 0x801,
                                 carry * (0x800 if base == 0x7F else int(base == 0xFF)))
        c = CPU(Memory(), POOL_BASE, {2: 0xCAFE1235}, {(0x460, 0): 2}, sony=True)
        # G FF071 ROR DX,1 then XOR DX,A001 on carry.
        c.execute(decode(alu(NOP, 0x0AE08201)))
        self.assertEqual((c.regs[2], c.csrs[0x460, 0]), (0xCAFE891A, 0x803))
        c.execute(decode((0xFFFFA001, 0x59E08200)))
        self.assertEqual((c.regs[2], c.csrs[0x460, 0] & 0x801), (0xCAFE291B, 0))
        c.regs.update({0: 0x80000000, 16: 0x87B8})
        c.execute(decode((0xFFFF842E, 0x5B201000)))
        self.assertEqual(c.regs[0], 0x8000038A)
        c.regs.update({1: 0xC1200BE6, 34: 0x34000020, 32: 0x34000020})
        c.execute(decode(alu(NOP, 0x09906204)))
        c.execute(decode(alu(0x1218220F)))
        self.assertEqual((c.regs[1], c.regs[32]), (0xC1200B02, 0x34000000))

    def test_rotate_carry(self):
        for left in (True, False):
            for count in (0, 1, 2, 31, 32, 33):
                for carry in (0, 1):
                    value = 0xDABC0001
                    flags = 0x8D6 | carry
                    c = CPU(Memory(), 0, {0: value, 1: count}, {(0x460, 0): flags}, sony=True)
                    c.execute(decode(alu(rr(0x0B4 if left else 0x0BC, 2, 0, 1))))
                    for _ in range(count & 31):
                        if left:
                            value, carry = ((value << 1) | carry) & MASK, value >> 31
                        else:
                            value, carry = (value >> 1) | (carry << 31), value & 1
                    flags = flags & ~1 | carry
                    if count & 31 == 1:
                        overflow = (value >> 31) ^ (carry if left else value >> 30 & 1)
                        flags = (flags & ~0x800) | (overflow << 11)
                    self.assertEqual((c.regs[2], c.csrs[0x460, 0]), (value, flags))

    def test_carry_and_shift16(self):
        for count in (0, 1, 2, 8, 16, 17, 18, 31, 32):
            c = CPU(Memory(), 0, {0: 0x56788203, 1: count, 2: 0x12340000},
                    {(0x460, 0): 0x8D7}, sony=True)
            c.execute(decode(alu(rr(0x0B4, 2, 0, 1) & ~1)))
            value, carry = 0x8203, 1
            for _ in range((count & 31) % 17):
                value, carry = ((value << 1) | carry) & 65535, value >> 15
            self.assertEqual((c.regs[2], c.csrs[0x460, 0] & 1), (0x12340000 | value, carry))
        for op in (0x094, 0x09C):
            c = CPU(Memory(), 0, {0: 0x12340001, 1: 0}, {(0x460, 0): 0x8D7}, sony=True)
            c.execute(decode(alu(rr(op, 0, 0, 1) & ~1)))
            self.assertEqual((c.regs[0], c.csrs[0x460, 0]), (0x12340001, 0x8D7))

    def test_remainder16(self):
        for value, divisor in ((0, 1), (424, 76), (65535, 3), (0xF0F0, 251)):
            c = CPU(Memory(), 0xEE570, {0: (value << 1) & 65535, 1: 0, 2: divisor},
                    {(0x460, 0): value >> 15}, sony=True)
            for i in range(16):
                op = 0x0D6 if i < 15 else 0x0D2
                c.execute(decode(alu(ri(op, 0, 0, 1), rr(0x068, 1, 1, 2) & ~1)))
            self.assertEqual((c.regs[0], c.regs[1]), divmod(value, divisor))

    def test_code_publication(self):
        from tm5 import PUBLISHED
        address = 0x302000
        publish = (NOP, 0xA0000000 | rr(0x024, 12, 0, 1))
        c = cpu(publish, regs={0: 0x1234001F, 1: address})
        c.sony = True
        c.csrs[0x460, 0] = 0x8D7
        branch = 0x83000000 | (0x8F440 >> 3)
        raw = struct.pack("<2I", branch, 0x73D00080).ljust(32, b"\0")
        c.mem.map(RAM, address, raw)
        c.pc = address
        with self.assertRaisesRegex(Stop, "uninstalled-code"):
            c.step()
        c.pc, c.regs[1] = 0, address + 8
        with self.assertRaisesRegex(Stop, "code-line"):
            c.step()
        c.regs[1] = address
        c.step()
        self.assertEqual(c.csrs[PUBLISHED, address], int.from_bytes(raw[:8], "little"))
        c.pc = address
        c.step()
        self.assertEqual((c.pc, c.regs[0]), (0x8F440, 0x1234009F))
        self.assertEqual(c.csrs[0x460, 0], 0x86)
        self.assertEqual((c.csrs[LINK], c.csrs[0x460, 59]), (address + 8, address))
        c.mem.locate(RAM, address, 32)[0][0] ^= 1
        c.pc = 0
        self.assertEqual(c.csrs[PUBLISHED, address], int.from_bytes(raw[:8], "little"))
        c.step()
        self.assertEqual(c.csrs[PUBLISHED, address], int.from_bytes(raw[:8], "little") ^ 1)
        c.pc = address
        c.step()
        self.assertEqual(c.pc, 0x8F448)

    def test_cold_flash_window(self):
        from tm5 import RESET_MODE
        from tm5_boot import cms_path
        m = Memory()
        m.flash = b"".join(bytes([v]) * 0x80000 for v in (0x11, 0x22, 0x33))
        m.map(ROM, 0xFFF80000, m.flash[:0x80000])
        c = CPU(m, 0x52550, {0: 0xFFF80000}, {RESET_MODE: 1, (0x560, 54): 6}, sony=True)
        read = decode((NOP, 0xA0000000 | rr(0x40, 1, 17, 0)))
        c.execute(read)
        self.assertEqual(c.regs[1], 0x11111111)
        for bank in (1, 2, 0):
            c.csrs[0x560, 54] = bank * 2
            for offset in (0, 0x7FFFC):
                c.regs[0] = 0xFFF80000 + offset
                c.execute(read)
                self.assertEqual(c.regs[1], 0x11111111 * (bank + 1))
                self.assertEqual(c.last["reads"][0], ("flash", bank * 0x80000 + offset, c.regs[1]))
        for selector, addr in ((2, 0xFFF7FFFC), (6, 0xFFF80000)):
            c.csrs[0x560, 54] = selector
            c.regs[0] = addr
            with self.assertRaisesRegex(Stop, "flash-window"):
                c.execute(read)
        with self.assertRaisesRegex(ValueError, "four banks"):
            cms_path(m.flash, bytes(1))
        with self.assertRaisesRegex(ValueError, "clock"):
            cms_path(m.flash, bytes(0x80000), clock=1 << 32)

    def test_cold_reset_atoms(self):
        from tm5 import LOCAL, RESET_MODE, RESET_TICKS, WIDE
        c = CPU(Memory(), 0x116608, {25: 0x4DC}, {RESET_MODE: 1}, sony=True)
        c.execute(decode((NOP, 0xA443BF67)))
        self.assertEqual(c.csrs[RESET_TICKS], 1)
        c.execute(decode((NOP, 0xA0000000 | rr(0x040, 15, 6, 25))))
        self.assertEqual(c.read_reg(15), 0)
        c.execute(decode((NOP, 0xA0000000 | rr(0x040, 15, 6, 25))))
        self.assertEqual(c.read_reg(15), 1)
        c.pc = 0x116788
        c.regs[45] = 8
        c.csrs[WIDE, 8] = 0
        clear = decode((0x103B6D20, 0xA9C748B7))
        with self.assertRaisesRegex(Stop, "local-clear"):
            c.execute(clear)
        self.assertNotIn((LOCAL + 5, 0), c.csrs)
        c.regs[45] = 0
        c.execute(clear)
        self.assertEqual((c.csrs[LOCAL + 5, 0], c.csrs[LOCAL + 5, 1], c.regs[45]), (0, 0, 32))
        c.pc = 0x9E788
        c.csrs[WIDE, 0] = (1 << 80) - 1
        with self.assertRaisesRegex(Stop, "x87-reset"):
            c.execute(decode((NOP, 0x29301400)))
        c.csrs[LOCAL + 4, 0] = c.csrs[LOCAL + 4, 1] = 0
        c.execute(decode((NOP, 0x29301400)))
        self.assertEqual(c.csrs[WIDE, 0], 0xFFFF << 64)
        c.pc = 0x9E7C8
        c.execute(decode((NOP, 0x29101400)))
        self.assertEqual(c.csrs[WIDE, 0], 0)
        c.pc = 0xB5148
        for count in (0, 17):
            c.regs[40] = count
            with self.assertRaisesRegex(Stop, "call-stack-reset"):
                c.execute(decode((0x88016A2B, 0x773A2801)))
            self.assertEqual(c.read_reg(40), count)
        c.regs[40] = 16
        c.execute(decode((0x88016A2B, 0x773A2801)))
        self.assertEqual((c.pc, c.regs[40]), (0xB5158, 15))

    def test_cold_code_sync(self):
        from tm5 import RESET_MODE
        c = CPU(Memory(), 0x116810, {44: 0x1AA840}, {RESET_MODE: 1}, sony=True)
        stub = decode((0x1B0D70, 0x183A3F00, 0x46803AB3, 0x824300B3))
        c.mem.map(RAM, 0x11AE30, b"abcdefgh")
        c.mem.map(RAM, 0x1AA840, b"abcdefgh" * 3 + b"abcdEfgh")
        with self.assertRaisesRegex(Stop, "stub-code"):
            c.execute(stub)
        self.assertEqual(c.counts["publish-stub"], 0)
        c.mem.locate(RAM, 0x1AA840, 32)[0][28] = ord("e")
        c.execute(stub)
        self.assertEqual(c.counts["publish-stub"], 1)
        c.pc = 0x8E298
        c.regs.update({58: 0x1757FC, 38: 0x1757E0, 39: 0x1757E0})
        c.mem.map(RAM, 0x1757C0, bytes(64))
        with self.assertRaisesRegex(Stop, "sync-template"):
            c.execute(decode((NOP, 0xA243009B)))
        c.regs[38] -= 32
        c.execute(decode((NOP, 0xA243009B)))
        c.execute(decode((NOP, 0xA243009F)))
        self.assertEqual(c.counts["sync-template"], 2)

    def test_bounds_and_traces(self):
        hashes = []
        for _ in range(2):
            log = []
            c = cpu((0x80000000, 0xF4B00000), trace=log.append)
            with self.assertRaisesRegex(Stop, "budget"):
                c.run(budget=5)
            self.assertEqual(len(log), 6)
            hashes.append(c.report()["sha256"])
            with self.assertRaises(ValueError):
                c.mem.map(CODE, 0, b"x")
            with self.assertRaises(ValueError):
                c.mem.map(ROM, MASK, b"xx")
        self.assertEqual(hashes[0], hashes[1])


@unittest.skipUnless(os.environ.get("VAIO_CMS_EVIDENCE"), "requires local Sony evidence")
class TestSonyBoot(unittest.TestCase):
    def test_rom_to_relocated_code(self):
        from tm5 import LOCAL, IRAM_BASE
        from tm5_boot import reset_path
        from tm5_sony import NATIVE_CONFIG
        bank = baseline(Path(os.environ["VAIO_CMS_EVIDENCE"]))[:0x80000]
        for cfg, count, changes in ((NATIVE_CONFIG, 11252, 1),
                                    ((0x40190188, 0x1D0000, 0x02180B5E), 11308, 13)):
            for selector in (0, 1):
                c = reset_path(bank, cfg, selector=selector)
                self.assertEqual((c.pc, c.steps, c.commits), (0x506F0, count + 84 * (1 - selector), 4828))
                self.assertEqual(c.csrs[LOCAL + 6, 0x47C], 0x100000)
                self.assertEqual(c.pcs[0x03FF0550], changes)
                self.assertEqual((c.pcs[0x03FF0840], c.pcs[0x03FF12A0]), (1739, 8))
                self.assertEqual(tuple(c.csrs[LOCAL + 6, i] for i in (9, 0x53, 1, 0x59)),
                                 (0x7000000, 0x7000000, 0x7100000, 0x8C))
                self.assertEqual((c.pcs[0x03FFE000], c.pcs[IRAM_BASE], c.pcs[IRAM_BASE+16]), (1, 1, 1))
                self.assertEqual(c.pcs[0x50070], 1607)
                with self.assertRaisesRegex(Stop, "unmapped"):
                    c.mem.read(CODE, 0x50010, 8)

    def test_reset_faults(self):
        from tm5 import LOCAL, RESET_TAG
        from tm5_boot import reset_cpu
        from tm5_sony import NATIVE_CONFIG
        bank = baseline(Path(os.environ["VAIO_CMS_EVIDENCE"]))[:0x80000]
        for offset, failure in ((0x71B2C, 0x03FF0958), (0x71B50, 0x03FF1430), (0x71C04, 0x03FF1880)):
            raw = bytearray(bank)
            raw[offset] ^= 1
            c = reset_cpu(raw, NATIVE_CONFIG)
            c.run((failure, 0x506F0))
            self.assertEqual(c.pc, failure)
            self.assertFalse(c.pcs[0x50010])
        for key, stop, address in (((LOCAL + 6, 0x49C), "config-read", 0x03FF0100),
                                   ((RESET_TAG, 0x2400), "reset-tag", 0x03FF12A0)):
            c = reset_cpu(bank, NATIVE_CONFIG)
            del c.csrs[key]
            with self.assertRaisesRegex(Stop, stop):
                c.run((0x506F0,))
            self.assertEqual(c.pc, address)

    def test_rom_inflates_boot(self):
        from tm5 import EventSink, IRAM_BASE, LOCAL
        from tm5_boot import loader_path
        from tm5_sony import NATIVE_CONFIG
        bank = baseline(Path(os.environ["VAIO_CMS_EVIDENCE"]))[:0x80000]
        for selector in (0, 1):
            c = loader_path(bank, NATIVE_CONFIG, selector=selector, trace=EventSink(lambda e: None))
            self.assertEqual((c.pc, c.csrs[LINK], c.last["pc"]), (0x463A8, 0x52410, 0x52400))
            self.assertEqual((c.steps, c.commits), ((1209969, 1202569), (1204999, 1197683))[selector])
            self.assertEqual(c.counts["st.extended"], 64)
            self.assertEqual(c.counts["cache-query"], 20480)
            self.assertEqual(c.counts["read-reset-tag"], 9216)
            self.assertEqual(c.counts["reset-pattern"], 0 if selector else 512)
            self.assertEqual(c.pcs[IRAM_BASE + 0x3D0], 0 if selector else 24)
            self.assertEqual(c.pcs[0x51840], 0 if selector else 83)
            if not selector:
                self.assertEqual(struct.unpack("<II", c.mem.read(RAM, 0x663A8, 8)),
                                 (NATIVE_CONFIG[0], NATIVE_CONFIG[2]))
            self.assertEqual((c.pcs[0x52120], c.pcs[0x520C0], c.pcs[0x55C58]), (512, 159, 231))
            self.assertEqual(c.csrs[LOCAL + 6, 0x814], 1)
            self.assertEqual(c.pcs[0x52D58], 0x7320)
            self.assertEqual(c.regs[51] ^ MASK, 0x399335E9)
            self.assertEqual(hashlib.sha256(c.mem.read(RAM, 0x46000, 0x7320)).hexdigest(),
                             "b889d64d4e49d908cc7969c5db3f34c80891486fb9c00e303111b3a45821ee1d")
            self.assertEqual(c.mem.read(RAM, 0x52740, 32), bank[0x7FFD0:0x7FFF0])
            self.assertFalse(c.pending)
            with self.assertRaisesRegex(Stop, "unmapped"):
                c.mem.read(CODE, 0x463A8, 8)

    def test_bad_boot_crc(self):
        from tm5 import EventSink
        from tm5_boot import loader_cpu
        from tm5_sony import NATIVE_CONFIG
        bank = bytearray(baseline(Path(os.environ["VAIO_CMS_EVIDENCE"]))[:0x80000])
        bank[0x7BDB3] ^= 1
        c = loader_cpu(bank, NATIVE_CONFIG, selector=1, trace=EventSink(lambda e: None))
        c.run((0x52370, 0x463A8), budget=1300000)
        self.assertEqual((c.pc, c.regs[40], c.pcs[0x52D58]), (0x52370, 0, 0x7320))
        self.assertFalse(c.pcs[0x55BB8] or c.pcs[0x52400])

    def test_cms_recovery_cpuid(self):
        board = Board(baseline(Path(os.environ["VAIO_CMS_EVIDENCE"])))
        # Observe A66C0..A6720 in isolation. The EDX input has bit 6 clear.
        for flags in range(8):
            c = board.cpu(0xA66C0, {37: 0x45000}, sony=True)
            for addr, value in ((0x45000, 0x80000), (0x80438, flags), (0x183A4C, 0x0E)):
                data, off = c.mem.locate(RAM, addr, 4)
                struct.pack_into("<I", data, off, value)
            c.run((0xB4F30,), budget=20)
            self.assertEqual(c.pcs[0xA6700], flags >> 2)
            self.assertEqual(c.mem.read(RAM, 0x183A4C, 4), struct.pack("<I", 0x4E | flags >> 2))

    def test_boot_diagnostic_inputs(self):
        from tm5 import EventSink, RESET_CONFIG, WIDE
        from tm5_boot import loader_cpu
        from tm5_sony import NATIVE_CONFIG
        bank = baseline(Path(os.environ["VAIO_CMS_EVIDENCE"]))[:0x80000]
        for key, reason, pc in (((WIDE, 2), "reset-wide", 0x50DE0),
                                ((RESET_CONFIG, 0x20), "reset-snapshot", 0x51840)):
            c = loader_cpu(bank, NATIVE_CONFIG, trace=EventSink(lambda e: None))
            del c.csrs[key]
            with self.assertRaisesRegex(Stop, reason):
                c.run((0x50810,))
            self.assertEqual(c.pc, pc)

    def test_aam(self):
        board = Board(baseline(Path(os.environ["VAIO_CMS_EVIDENCE"])))
        for divisor in (2, 10, 16):
            for value in range(256):
                c = board.cpu(0x8E468, {0: 0x1234AB00 | value, 40: divisor}, sony=True,
                              csrs={LINK: 0x71000, (0x460, 0): 0x246})
                c.run((0x71000,), budget=16)
                q, rem = divmod(value, divisor)
                self.assertEqual(c.regs[0], 0x12340000 | q << 8 | rem)
                self.assertEqual(c.csrs[0x460, 0] & 0xC4,
                                 int(rem == 0) << 6 | (rem.bit_count() % 2 == 0) << 2 | rem & 128)

    def test_mul8_div16(self):
        from tm5 import LOCAL
        board = Board(baseline(Path(os.environ["VAIO_CMS_EVIDENCE"])))
        for lo, factor in ((0, 0), (15, 17), (16, 16), (240, 4), (255, 255)):
            c = board.cpu(0x96DB0, {0: 0xABCD1200 | lo, 40: factor}, sony=True,
                          csrs={LINK: 0x71000, (0x460, 0): 0x246})
            c.run((0x71000,), budget=32)
            self.assertEqual(c.regs[0], 0xABCD0000 | lo * factor)
            self.assertEqual(c.csrs[0x460, 0], 0x246 | (0x801 if lo * factor > 255 else 0))
            self.assertEqual((c.csrs[LOCAL + 5, 0x68], c.csrs[LOCAL + 5, 0x69]), (0, 0))
        for hi, lo, divisor in ((0, 0, 1), (0, 65535, 256), (1, 0x5678, 0x300),
                                (0xAB00, 0xCDEF, 0xE000), (0, 1, 0), (5, 4, 5)):
            c = board.cpu(0x974F8, {0: 0x12340000 | lo, 2: 0x56780000 | hi, 40: 0xABCD0000 | divisor},
                          sony=True, csrs={LINK: 0x71000, (0x460, 0): 0x246})
            if hi >= divisor:
                with self.assertRaisesRegex(Stop, "guest-check|divide-range"):
                    c.run((0x71000,), budget=32)
                quotient, rem = lo, hi
            else:
                c.run((0x71000,), budget=32)
                quotient, rem = divmod(hi << 16 | lo, divisor)
            self.assertEqual((c.regs[0], c.regs[2]), (0x12340000 | quotient, 0x56780000 | rem))
            self.assertEqual(c.csrs[0x460, 0], 0x246)

    def test_div8_mul32(self):
        board = Board(baseline(Path(os.environ["VAIO_CMS_EVIDENCE"])))
        for ax, divisor in ((0, 1), (0x1234, 0x56), (0xFEFF, 0xFF), (0xFF00, 255), (0, 0)):
            c = board.cpu(0x96BC0, {0: 0xABCD0000 | ax, 40: divisor}, sony=True,
                          csrs={LINK: 0x71000, (0x460, 0): 0x807})
            if ax >> 8 >= divisor:
                with self.assertRaisesRegex(Stop, "guest-check|divide-range"):
                    c.run((0x71000,), budget=32)
                continue
            c.run((0x71000,), budget=32)
            q, rem = divmod(ax, divisor)
            self.assertEqual(c.regs[0], 0xABCD0000 | rem << 8 | q)
            self.assertEqual(c.csrs[0x460, 0], 0x807)
        for a, b in ((17, 9), (MASK, MASK), (0x80000000, 2), (0, 1)):
            c = board.cpu(0x97000, {0: a, 2: 0, 40: b}, sony=True,
                          csrs={LINK: 0x71000, (0x460, 0): 0x246})
            c.run((0x71000,), budget=32)
            self.assertEqual((c.regs[2], c.regs[0]), divmod(a * b, 1 << 32))
            self.assertEqual(c.csrs[0x460, 0], 0x246 | (0x801 if a * b > MASK else 0))

    def test_div32(self):
        board = Board(baseline(Path(os.environ["VAIO_CMS_EVIDENCE"])))
        for hi, lo, divisor in ((0, 0, 1), (0, 255, 17), (0, 65535, 256),
                                (1, 0xFF123456, 0xFFFFFFF0), (0, 0x10C90, 16),
                                (0x80000001, 0xABC, 0xB0000001), (0, 1, 0), (5, 4, 5)):
            c = board.cpu(0x98710, {0: lo, 2: hi, 40: divisor}, sony=True,
                          csrs={LINK: 0x71000, (0x460, 0): 0x246})
            if hi >= divisor:
                with self.assertRaisesRegex(Stop, "guest-check|divide-range|guest-event"):
                    c.run((0x71000,), budget=64)
                self.assertEqual((c.regs[0], c.regs[2]), (lo, hi))
            else:
                c.run((0x71000,), budget=64)
                self.assertEqual((c.regs[0], c.regs[2]), divmod(hi << 32 | lo, divisor))
                self.assertEqual(c.csrs[0x460, 0], 0x246)

    def test_longrun_timestamp(self):
        from fractions import Fraction
        from tm5 import FP, WIDE, extended_ratio
        board = Board(baseline(Path(os.environ["VAIO_CMS_EVIDENCE"])))
        stack, slot, factor = 0x20E8E4, 0x20E640, 0x2225A0
        f0, f1 = extended_ratio(17, 11), extended_ratio(1, 31)
        for value, numerator, denominator in ((0, 26, 11), (1234567, 26, 11),
                                               (-1234567, 26, 11), (5, 1, 2), (7, 1, 2),
                                               (-5, 1, 2), (1 << 62, 26, 11)):
            c = board.cpu(0x11BA00, {47: stack, 48: slot, 49: factor}, sony=True,
                          csrs={LINK: 0x71000, (FP, 1): 0x37F, (WIDE, 0): f0, (WIDE, 1): f1})
            c.mem.map(RAM, stack - 32, b"\xA5" * 32)
            c.mem.map(RAM, slot, struct.pack("<q", value))
            c.mem.map(RAM, factor, extended_ratio(numerator, denominator).to_bytes(10, "little"))
            if value == 1 << 62:
                with self.assertRaisesRegex(Stop, "timestamp-conversion"):
                    c.run((0x71000,), budget=25)
                self.assertEqual(c.mem.read(RAM, slot, 8), struct.pack("<q", value))
                continue
            c.run((0x71000,), budget=25)
            expected = round(Fraction(value * numerator, denominator))
            self.assertEqual(c.mem.read(RAM, slot, 8), struct.pack("<q", expected))
            self.assertEqual((c.csrs[WIDE, 0], c.csrs[WIDE, 1]), (f0, f1))
            self.assertEqual(c.mem.read(RAM, stack - 32, 2), f1.to_bytes(10, "little")[8:])
            self.assertEqual(c.mem.read(RAM, stack - 30, 6), b"\xA5" * 6)

    def test_longrun_power_and_fninit(self):
        from tm5 import FP, LOCAL
        from tm5_sony import image, install, reset_interpreter, setup_longrun
        raw = image(Path(os.environ["VAIO_CMS_EVIDENCE"]))
        board = Board(raw[:0x180000])
        c = reset_interpreter(board, raw[0x180000:], install(board))
        setup_longrun(c)
        data, off = c.mem.locate(RAM, 0x219B54 + 2 * 16, 2)
        self.assertEqual(struct.unpack_from("<H", data, off)[0], 45)
        for count, expected in ((44, 21641), (45, 0x5675), (46, 22625)):
            struct.pack_into("<H", data, off, count)
            c.pc = 0x122B20
            c.regs.update({40: 16, 41: 1})
            c.csrs[LINK] = 0x71000
            c.run((0x71000,))
            self.assertEqual(c.regs[40], expected)
            self.assertEqual((c.csrs[FP, 1], c.csrs[FP, 2]), (0x37F, 0))
        c.pc = 0x10B770
        c.regs.update(dict.fromkeys(range(48), 0))
        c.regs.update({40: 0x3E3, 41: 3, 42: 3, 47: 0x1CC360, 17: 0x257BB4})
        c.csrs.update({LINK: 0x71000, (LOCAL + 5, 0x22): 0, (LOCAL + 5, 0x52): 0x93})
        c.run((0x71000,))
        self.assertEqual(c.regs[23] & 255, 255)
        self.assertEqual((c.csrs[FP, 1], c.csrs[FP, 2]), (0x37F, 0))
        self.assertEqual(c.csrs[LOCAL + 6, 0x47C] & 1, 0)

    def test_decompressed_module_math(self):
        from tm5 import LOCAL, IRAM
        board = Board(baseline(Path(os.environ["VAIO_CMS_EVIDENCE"])))
        for x, y in ((0, 18), (7, 18), (-1, 18), (-32768, -1), (32767, 32767)):
            csrs = {LINK: 0x71000, (0x460, 0): 0xA47,
                    (LOCAL + 5, 8): 0xAAAA0000, (LOCAL + 5, 9): 0xBBBB0000}
            c = board.cpu(0x97088, {40: x & MASK, 41: y & MASK}, sony=True, csrs=csrs)
            c.run((0x71000,))
            self.assertEqual(c.regs[40], (x * y) & MASK)
            overflow = not -32768 <= x * y <= 32767
            self.assertEqual(c.csrs[0x460, 0], 0x246 | (0x801 if overflow else 0))
        for high, low in ((0x10E30001, 0x08000000), (0xA5A55A5A, 0x55AA0000)):
            for count in (1, 16, 31):
                c = board.cpu(0xFAD98, {28: high, 27: low, 36: count},
                              sony=True, csrs={LINK: 0x71000, (0x460, 0): 2,
                                               (IRAM, 128): int.from_bytes(board.cms[0x87BE0:0x87BE8], "little")})
                c.run((0x71000,), budget=40)
                self.assertEqual(c.regs[36], ((high << count) | low >> (32 - count)) & MASK)
                self.assertEqual(c.csrs[0x460, 0] & 1, high >> (32 - count) & 1)
                c = board.cpu(0xFAEF8, {28: low, 27: high, 36: count},
                              sony=True, csrs={LINK: 0x71000, (0x460, 0): 2,
                                               (IRAM, 128): int.from_bytes(board.cms[0x87BE0:0x87BE8], "little")})
                c.run((0x71000,), budget=40)
                self.assertEqual(c.regs[36], ((high << 32 | low) >> count) & MASK)
                self.assertEqual(c.csrs[0x460, 0] & 1, low >> (count - 1) & 1)
        for addr, index in ((0x972B0, 9), (0x97300, 14), (0x984A0, 9), (0x984F0, 14)):
            for bits in ((0, 0x5200) if addr < 0x98000 else (0, 0x5200, 0x80000000)):
                c = board.cpu(addr, {40: bits, 41: 0}, sony=True,
                              csrs={LINK: 0x71000, (0x460, 0): 0x203})
                c.run((0x71000,), budget=120)
                self.assertEqual(c.csrs[0x460, 0], 0x203 if bits else 0x243)
                if bits:
                    self.assertEqual(c.regs[40], 31 if bits == 0x80000000 else index)

    def test_reset_interpreter(self):
        from tm5_sony import CONFIG, image, run
        events, result = run(image(Path(os.environ["VAIO_CMS_EVIDENCE"])), page_count=4, until=(0xD8D98,))
        self.assertEqual(events[:12], [
            "seed 0011ae10 001164e0 5030 5030",
            "seed 001167e0 000ed300 17999 17999",
            "seed 000b3c48 000ed900 52847 31211",
            "seed 000ed940 00129e28 52938 31302",
            "seed 000b3d30 00125560 105956 80047",
            "config-read 00125580 045c 40190188",
            "config-read 00125628 049c 04381ad6",
            "config-read 00124e60 045c 40190188",
            "config-read 001259c0 049c 04381ad6",
            "config-read 00125f90 047c 000e0000",
            "config-write 00125fe0 047c 00ae2000",
            "seed 001258c0 00109b20 109349 82427",
        ])
        self.assertEqual(result["pairs"], 1002)
        self.assertEqual(result["path"],
                         "297c0db3d0946cee73eac4d11fe56db7b470e41b9f94e2a7b01cbf5e55b3bdb8")
        self.assertEqual((result["stop"], result["pc"]), ("boundary", 0xD8D98))
        self.assertEqual((result["bundles"], result["commits"]), (119570, 82995))
        fetched = []
        ports = []
        for line in events[12:]:
            if line.startswith(("cr0 ", "segment ")):
                continue
            if not line.startswith("fetch"):
                ports.append(line)
                continue
            _, pc, addr, size, value = line.split()
            for i, b in enumerate(int(value, 16).to_bytes(int(size), "little")):
                fetched.append((int(addr, 16) + i, b))
        prefix = bytes.fromhex("FA 0F20C0 6625D1FFFA7F 0F22C0 6633C0 0F22D8 E9DEFB")
        loop = bytes.fromhex("0C80 E670 86E0 E471 02D8 86E0 FEC0 3CAD 76EE")
        self.assertEqual(fetched,
                         list(enumerate(bytes.fromhex("EA6A5500F0"), 0xFFFFFFF0)) +
                         list(enumerate(prefix, 0xF556A)) +
                         list(enumerate(bytes.fromhex("66C1E210 BB6851 E9ABE4"), 0xF515E)) +
                         list(enumerate(bytes.fromhex("660FCB B81000 33DB"), 0xF3613)) +
                         list(enumerate(loop, 0xF361B)) * 15)
        expected = []
        for i in range(15):
            expected += [f"out 0008f5d0 0070 {0x90+i:02x}",
                         f"in 0008ea60 0071 {0x10+i:02x} {CONFIG[i]:02x}"]
        self.assertEqual(ports, expected)
        self.assertEqual(sum(CONFIG[:30]), int.from_bytes(CONFIG[30:32], "big"))
        self.assertEqual(result["cs"], 0xF000)
        self.assertEqual(result["saved"][:4],
                         [0xD69F, 0, 0x05430000, 0x68510000 | (sum(CONFIG[:15]) & 255)])
        self.assertEqual(result["eflags"], 0x83)
        self.assertEqual(result["regs"]["8"], 0x361B)
        self.assertEqual(result["regs"]["11"], 0xF0000)

    def test_optimization_decoder(self):
        from tm5_sony import image, run
        events, result = run(image(Path(os.environ["VAIO_CMS_EVIDENCE"])), page_count=4, until=(0xD87A0,))
        self.assertEqual(result["path"],
                         "f1a8a02ef7f94003c1dd17ce4c1c66bc5d3cf13cea70b8ad285e81c98ce5d69d")
        self.assertEqual((result["bundles"], result["commits"]), (126861, 90286))
        self.assertEqual((result["pending"], result["saved_flags"]), (0, 0x83))
        self.assertEqual(events[-6:], [
            "fetch 000bcb08 000f361b 1 0000000c",
            "fetch 000d9af0 000f361b 1 0000000c",
            "fetch 000d9668 000f361c 1 00000080",
            "fetch 000bcb08 000f361d 1 000000e6",
            "fetch 000d9af0 000f361d 1 000000e6",
            "fetch 000d9668 000f361e 1 00000070",
        ])
        records = bytes.fromhex(result["records"])
        block = struct.unpack_from("<9I", records)
        self.assertEqual(block[:5], (0x1BD348, 0x1BD3DC, 0, 0x361B, 0xF361B))
        self.assertEqual(block[8], 2)
        for i, opcode, imm in ((0, 0x0C, 0xFFFFFF80), (1, 0xE6, 0x70)):
            words = struct.unpack_from("<37I", records, 36 + 148 * i)
            pc = 0x361B + i * 2
            self.assertEqual(words[:3], (pc, 0xF0000 + pc, pc + 2))
            self.assertEqual(words[0x24 // 4], 2)
            self.assertEqual(words[0x38 // 4], 0x18415C + 40 * opcode)
            self.assertEqual(words[0x44 // 4] >> 16 & 255, opcode)
            self.assertEqual(words[0x4C // 4], imm)
            self.assertEqual(words[(0x7C if i == 0 else 0x84) // 4],
                             0x1BD3DC if i == 0 else 0x1BD348)

    def test_allocator(self):
        from tm5_sony import image, install, reset_interpreter, setup_allocator
        flash = image(Path(os.environ["VAIO_CMS_EVIDENCE"]))
        board = Board(flash[:0x180000])
        c = reset_interpreter(board, flash[0x180000:], install(board))
        classes, pages = setup_allocator(c, page_count=4)
        self.assertEqual((classes.steps, pages.steps), (34848, 91))
        expected = {4080 // size: size for size in range(36, 2048, 8)}
        expected[1] = 2048
        self.assertEqual(len(expected), 40)
        for addr, value in ((0x256E28, 40), (0x2563D8, 4), (0x2563DC, 0x303000),
                            (0x303FF8, 0x302000), (0x302FF8, 0x301000), (0x301FF8, 0x300000)):
            self.assertEqual(c.mem.read(RAM, addr, 4), struct.pack("<I", value))
        for i, (cells, size) in enumerate(expected.items()):
            self.assertEqual(c.mem.read(RAM, 0x25641C + i * 2, 2), struct.pack("<H", size))
            self.assertEqual(c.mem.read(RAM, 0x256620 + i * 8, 2), struct.pack("<H", cells))

    def test_optimizer_initialization(self):
        from tm5_sony import image, install, reset_interpreter, fill_return_stubs, setup_optimizer
        from tm5 import LOCAL
        flash = image(Path(os.environ["VAIO_CMS_EVIDENCE"]))
        board = Board(flash[:0x180000])
        code = install(board)
        tables = []
        for policy in (0, 1):
            c = reset_interpreter(board, flash[0x180000:], code)
            stub = fill_return_stubs(c)
            self.assertEqual(stub.steps, 12969)
            self.assertEqual(c.mem.read(RAM, 0x1AA830, 0x6540),
                             struct.pack("<II", 0x8080007D, 0x74800003) * 3240)
            opt = setup_optimizer(c, copy_policy=policy)
            self.assertEqual((opt.steps, opt.commits), (53018 + 2 * policy, 48745 + 2 * policy))
            self.assertEqual(opt.pcs[0x1ACA60], 1)
            self.assertEqual(c.csrs[LOCAL + 4, 0x8B], 0x10000)
            tables.append(c.mem.read(RAM, 0x1A9900, 0xF20))
        self.assertEqual(tables[0], tables[1])

    def test_lowering(self):
        from tm5_sony import image, run
        events, r = run(image(Path(os.environ["VAIO_CMS_EVIDENCE"])), page_count=4, until=(0xC9600,))
        self.assertEqual((r["pc"], r["bundles"], r["commits"]), (0xC9600, 129457, 92882))
        self.assertEqual(r["path"],
                         "a292a01dcac3711e74f293c00e8b85e4da7dde51fcd483499559d50bc43c9d45")
        self.assertEqual(sum(line.startswith("out ") for line in events), 15)
        pool = bytes.fromhex(r["pool"])
        self.assertEqual(struct.unpack_from("<4I", pool, 80), (0, 0x361B, 0xF361B, 1))
        self.assertEqual(struct.unpack_from("<I", pool, 80 + 36), (0x361F,))
        self.assertEqual(struct.unpack_from("<IIIHBB", pool, len(pool) - 16),
                         (0x303034, 0x303000, 0x303000, 77, 2, 1))
        ir = bytes.fromhex(r["ir"])
        self.assertEqual(ir[::76], bytes.fromhex("84 0a 08 20 20 31"))
        for i, addr in enumerate((0x21020C, 0x210258, 0x2102A4, 0x2102F0, 0, 0x2101C0)):
            self.assertEqual(struct.unpack_from("<I", ir, 76 * i + 8), (addr,))
        self.assertEqual(struct.unpack_from("<I", ir, 20), (0xFFFFFF80,))
        self.assertEqual(struct.unpack_from("<I", ir, 76 + 20), (0x361D,))
        self.assertEqual(struct.unpack_from("<I", ir, 152 + 20), (0x70,))

    def test_first_translation(self):
        from tm5_sony import CONFIG, image, run
        raw = image(Path(os.environ["VAIO_CMS_EVIDENCE"]))
        for selector, path in enumerate((
                "1dc40de80aa4d59c4631aebfd3f0a182c01810738f27c3c843577e7c196623ca",
                "2196233236c2695a096603332db92fbd70fa6c6839b9db3a1302684aca0f8856")):
            events, r = run(raw, page_count=4, until=(0x1C0B70,), selector=selector)
            self.assertEqual((r["stop"], r["pc"]), ("boundary", 0x1C0B70))
            self.assertEqual((r["bundles"], r["commits"], r["path"]),
                             (137231 + selector * 6, 100136 + selector * 6, path))
            self.assertEqual(events[-21:-14], [
                "publish 000e8410 00302000", "publish 000e8420 00302020",
                "native 00302000 00302010", "native 00302010 0008f440",
                "out 0008f5d0 0070 9f", "native 00302018 000b5170",
                "fetch 0010b5b0 000f361f 1 00000086",
            ])
            self.assertIn("in 0008ea60 0071 1f 47", events[-14:])
            self.assertEqual(r["regs"]["3"], 0x68510000 | (sum(CONFIG[:16]) & 255))
            self.assertEqual(r["compiled"], "1d360000003f3218703f1a100006b083"
                                           "881e01838000d0732e6a01810000b074")
            self.assertEqual(struct.unpack("<I", bytes.fromhex(r["page"])), (0x301000,))
            self.assertEqual(struct.unpack_from("<4I", bytes.fromhex(r["cache"])),
                             (0x302000, 0xF361B, 1, 0xFFFF))

    def test_second_translation_and_pmu_setup(self):
        from tm5_sony import CONFIG, image, run
        raw = image(Path(os.environ["VAIO_CMS_EVIDENCE"]))
        events, r = run(raw, page_count=4, until=(0x109C10,))
        self.assertEqual((r["stop"], r["pc"], r["bundles"], r["commits"]),
                         ("boundary", 0x109C10, 168751, 114740))
        self.assertEqual(r["path"], "c25d1b8050508ab47cdcc70eccf8eb2f9553a097b9c99d44ff63dc0fb5103961")
        self.assertEqual(r["compiled2"], "21360000003f3218000080450006b083"
                                        "0b1d0183713f1a900800a00a0006b0032e6a01810000b074")
        self.assertEqual(events.count("native 00302000 00302010"), 15)
        self.assertEqual(events.count("native 00302020 00302030"), 1)
        self.assertEqual([e for e in events if e.startswith("in ")],
                         [f"in 0008ea60 0071 {i:02x} {CONFIG[i - 16]:02x}"
                          for i in (*range(16, 46), 47)])
        self.assertEqual(sum(CONFIG[:30]) & 255, CONFIG[31])
        self.assertLess(events.index("fetch 0010b5b0 000f3635 1 00000074"),
                        events.index("fetch 0010b5b0 000f364d 1 00000066"))
        self.assertEqual([e for e in events if e.startswith("pci-")], [
            "pci-read 000a48e8 80008880 00000000",
            "pci-write 000a4ad0 80008880 00",
            "pci-write 000a4ad0 800088e1 80",
            "pci-write 000a4ad0 800088e0 00",
            "pci-write 000a4ad0 800088e3 80",
            "pci-write 000a4ad0 800088e2 40",
            "pci-read 000a48e8 800088d0 00000000",
            "pci-write 000a4ad0 800088d1 06",
        ])

    def test_translated_cs_table_read(self):
        from tm5_sony import image, run, pci_reset, PCI
        raw = image(Path(os.environ["VAIO_CMS_EVIDENCE"]))
        bios = raw[0x180000:]
        events, r = run(raw, page_count=4, until=(0xDCE58,))
        self.assertEqual((r["stop"], r["pc"], r["bundles"], r["commits"]),
                         ("boundary", 0xDCE58, 310941, 211704))
        self.assertEqual(r["path"], "7fb694e13acc303acd63b486501eec39f533c9e2f48b0a93d9520cd6d9fd57ae")
        self.assertEqual(hashlib.sha256(bytes.fromhex(r["compiled3"])).hexdigest(),
                         "5dcd073952490d84563f4788e4376a4a4ce8c056fbe4181d8c12c03fadc50fd8")
        self.assertEqual([e for e in events if e.startswith("fetch 00302")], [
            "fetch 00302080 000f5077 1 000000ff",
            "fetch 00302090 000f5073 2 00006073",
            "fetch 003020a0 000f5076 1 00000000",
        ])
        self.assertIn("native 00302110 000b51d0", events)
        self.assertLess(events.index("native 00302110 000b51d0"),
                        events.index("pci-write 000a4ad0 80003845 00"))
        writes = [e.split()[2:] for e in events if e.startswith("pci-write ")]
        cfg = pci_reset(bios)
        for addr, value in writes[:6]:
            cfg[PCI, int(addr, 16)] = int(value, 16)
        expected = []
        for read, _, reg, value, mask in struct.iter_unpack("<HHBBB", bios[0x7500F:0x75078]):
            addr = (0x80008800 if read == 0x6E66 else 0x80003800) + reg
            cfg[PCI, addr] = (cfg[PCI, addr] & ~mask) | (value & mask)
            expected.append([f"{addr:08x}", f"{cfg[PCI, addr]:02x}"])
        self.assertEqual(writes[6:], expected)

    def test_patched_native_chaining_and_all_pci_records(self):
        from tm5_sony import image, run, pci_reset, PCI
        raw = image(Path(os.environ["VAIO_CMS_EVIDENCE"]))
        bios = raw[0x180000:]
        events, r = run(raw, until=(0xFC540,))
        self.assertEqual((r["stop"], r["pc"], r["bundles"], r["commits"]),
                         ("boundary", 0xFC540, 475389, 328338))
        self.assertEqual(r["path"], "5fbd341f006d543ee657db00509a074398d3db1e5e1d2c38072859aebc9a06b5")
        self.assertEqual(r["regs"]["5"], 0x5119)
        self.assertEqual(r["regs"]["3"], 0x518A51D3)
        code = bytes.fromhex(r["compiled3"])
        self.assertEqual(hashlib.sha256(code).hexdigest(),
                         "14051c720017ce60cf55d336a44bf6ae4c3415bdb7bf6af7c8b1b5f857920a48")
        self.assertEqual(struct.unpack_from("<I", code, 0xA0 - 0x48), (0x6E69,))
        self.assertEqual(struct.unpack_from("<I", code, 0x100 - 0x48), (0xA9060434,))
        self.assertEqual(events.count("native 00302100 00302110"), 22)
        self.assertEqual(events.count("native 00302100 003021a0"), 2)
        self.assertEqual(events.count("native 00302140 000b5170"), 1)
        self.assertEqual(events.count("native 00302198 000b51d8"), 23)
        self.assertEqual(events.count("native 003021f0 00099490"), 4)
        cfg = pci_reset(bios)
        writes = [e.split()[2:] for e in events if e.startswith("pci-write ")]
        for addr, value in writes[:6]:
            cfg[PCI, int(addr, 16)] = int(value, 16)
        expected = []
        for read, _, reg, value, mask in struct.iter_unpack("<HHBBB", bios[0x7500F:0x75119]):
            addr = (0x80008800 if read == 0x6E66 else 0x80003800) + reg
            cfg[PCI, addr] = (cfg[PCI, addr] & ~mask) | (value & mask)
            expected.append([f"{addr:08x}", f"{cfg[PCI, addr]:02x}"])
        self.assertEqual(writes[6:], expected)

    def test_phoenix_protected_mode_and_post(self):
        from tm5_sony import image, run
        raw = image(Path(os.environ["VAIO_CMS_EVIDENCE"]))
        events, r = run(raw, until=(0xD1940,))
        self.assertEqual((r["stop"], r["pc"], r["bundles"], r["commits"]),
                         ("boundary", 0xD1940, 797430, 500713))
        self.assertEqual(r["path"], "aebaf5d138a2665cd62110b3c7ee48d3269ed91ddf624307d3bc8e254c17a5e2")
        limit, base = struct.unpack_from("<HI", raw, 0x180000 + 0x75754)
        self.assertEqual((limit, base & 0xFFFFFF), (0x17, 0xF573C))
        modes = [e for e in events if e.startswith(("cr0 ", "segment ", "gdtr "))]
        self.assertEqual(modes[:16], [
            "segment 000f9e68 1 f000", "cr0 00093b10 60000010",
            "segment 000f9e68 1 f000", f"gdtr 000f9650 base {base & 0xFFFFFF:08x}",
            f"gdtr 000f9660 limit {limit:08x}", "cr0 00093b10 60000011",
            "segment 000a5990 3 0008", "segment 000a58e0 0 0008",
            "segment 000a5a40 4 0008", "segment 000a5af0 5 0008",
            "cr0 00093b10 60000010", "segment 000f9e68 1 f000",
            "segment 000f8d28 3 0000", "segment 000f8c88 0 0000",
            "segment 000f8d78 4 0000", "segment 000f8dc8 5 0000",
        ])
        self.assertEqual(r["segment_limits"], [MASK, 65535, 65535, MASK, MASK, MASK])
        desc = struct.unpack_from("<II", raw, 0x180000 + 0x75744)
        self.assertEqual(desc, (65535, 0x8F9300))
        for pc in (0xA5988, 0xA58D8, 0xA5A38, 0xA5AE8):
            for i, value in enumerate(desc):
                self.assertIn(f"fetch {pc:08x} {0xF5744 + 4*i:08x} 4 {value:08x}", events)
        self.assertEqual(events.count("in 0008ea60 0064 18"), 2)
        self.assertEqual(events.count("in 0008ecb0 8005 00"), 2)
        self.assertLess(events.index("in 0008ea60 0071 35 13"),
                        events.index("in 0008ea60 0071 35 03"))
        self.assertEqual([e[-2:] for e in events if e.startswith("out 0008f720 0080 ")],
                         ["c3", "c2", "02", "c8", "c9", "24", "04"])
        self.assertEqual(events.count("native 00302290 003022a0"), 5)
        cmos = events.index("in 0008ea60 0071 34 97")
        self.assertIn("out 0008f5d0 0071 97", events[cmos:])

    def test_isa_setup_and_recompiled_exit(self):
        from tm5_sony import host_reset, image, run
        raw = image(Path(os.environ["VAIO_CMS_EVIDENCE"]))
        events, r = run(raw, until=(0x302998,))
        self.assertEqual((r["stop"], r["pc"], r["bundles"], r["commits"]),
                         ("boundary", 0x302998, 1705162, 1247494))
        self.assertEqual(r["path"], "242dba9f1d749701c3ac80ec9675b56543ac2510547efe4152e8b351e40e2ebf")
        self.assertEqual([e[-2:] for e in events if e.startswith("out 0008f720 0080 ")],
                         "c3 c2 02 c8 c9 24 04 06 18 07 08 c4 11".split())
        self.assertEqual(r["pit"], [65536, raw[0x1F7FE7], 65536])
        self.assertEqual([e.split()[::2] + e.split()[-1:] for e in events
                          if e.startswith(("in ", "out ")) and " 0061 " in e],
                         [["out", "0061", "fd"], ["in", "0061", "31"], ["out", "0061", "30"]])
        self.assertEqual(r["host"], host_reset()[0x58:0x60].hex())
        self.assertEqual(r["attributes"], [0, 0])
        self.assertEqual(bytes.fromhex(r["page_flags"]), bytes(96) + bytes([8]) * 32)
        # Super I/O command 2e enters configuration. The remaining records
        # perform indexed read/modify/write cycles at the captured port.
        port, = struct.unpack_from("<H", raw, 0x1F8113)
        expected = [("out", port, 0x51), ("out", port, 0x23)]
        self.assertEqual(raw[0x1F35CC:0x1F35D0], bytes.fromhex("01 2e 00 00"))
        for kind, index, mask, value in struct.iter_unpack("<4B", raw[0x1F35D0:0x1F360C]):
            self.assertEqual(kind, 1)
            if mask != 255:
                expected += [("out", port, index), ("in", port+1, 255)]
            expected += [("out", port, index), ("out", port+1, 255 & ~mask | value)]
        actual = [(kind, int(p, 16), int(v, 16)) for kind, _, p, v in
                  (e.split() for e in events if e.startswith(("in ", "out "))
                   and e.split()[2] in ("0370", "0371"))]
        self.assertEqual(actual, expected)
        self.assertEqual(sum(e.startswith("native 003027e0 ") for e in events), 17)

    def test_phoenix_checksum_and_far_jump(self):
        from tm5_sony import image, run
        raw = image(Path(os.environ["VAIO_CMS_EVIDENCE"]))
        events, r = run(raw, until=(0xA4B40,))
        self.assertEqual((r["stop"], r["bundles"], r["commits"], r["cs"]),
                         ("boundary", 2465207, 1746419, 0xE002))
        self.assertEqual(r["path"], "5a14cf68caa010d8d8c6b8eda60a8994462672da214d0ad760ea4641399e3cd3")
        self.assertEqual([e for e in events if e.startswith("trap ")],
                         ["trap 001c0940 001c08b8 0011a8a0 23"])
        self.assertEqual(r["profile_remaining"], 3997)
        self.assertEqual(r["cache_state"], [3, 0xFC, 0x5FFE, 4096])
        self.assertEqual([e[-2:] for e in events if e.startswith("out 0008f720 0080 ")][-5:],
                         ["0e", "0c", "16", "17", "28"])
        # The three data loads are interpreter, compiled and optimized.
        reads = [e.split() for e in events if e.startswith(
            ("fetch 00101ec0 ", "fetch 00302c08 ", "fetch 00302cd8 "))]
        start = struct.unpack_from("<H", raw, 0x1F7F4D)[0] << 4
        self.assertEqual([int(e[2], 16) for e in reads], list(range(start, 0x100000, 4)))
        self.assertEqual([sum(e[1] == p for e in reads)
                          for p in ("00101ec0", "00302c08", "00302cd8")], [29, 31, 13496])
        data = b"".join(struct.pack("<I", int(e[4], 16)) for e in reads)
        self.assertEqual(data, raw[start + 0x100000:])
        self.assertEqual(sum(data) & 255, 0)
        self.assertIn("fetch 0010b5b0 000e0020 1 0000008e", events)
        self.assertEqual([e for e in events if e.startswith(("iram ", "idle ",
                          "config-write 001c", "config-read 00117828", "config-read 001c1d"))], [
            "config-read 00117828 04bc 003e1f5a",
            "iram 0011b748 14b0000014b00000",
            "config-write 001c0570 04bc 002c416b",
            "config-write 001c0578 047c 00ae203c",
            "config-write 001c05d0 047c 00ae2008",
            *(e for vid in range(16, 30) for e in (
                f"config-write 001c0648 047c 00{0xA0 + vid:02x}2008",
                "idle 001c0660 443904")),
            "iram 0011b748 74800003800234c0",
            "config-read 001c1d78 04dc 0082c06d",
            "config-read 001c1d80 04fc 00000000",
        ])

    def test_dram_overlay(self):
        from tm5 import DRAM, IRAM, IRAM_BASE, IRAM_IMAGE, LOCAL, WIDE
        from tm5_sony import image, install
        raw = image(Path(os.environ["VAIO_CMS_EVIDENCE"]))
        board = Board(raw[:0x180000])
        c = install(board)
        # The DRAM routine calls offset 2180. The default image cannot
        # satisfy this, even if the physical slot contains programmed data.
        c.pc = 0xA57A0
        with self.assertRaisesRegex(Stop, "missing-overlay"):
            c.step()
        c.pc = 0x11B700
        c.regs.update({48: 0x177730, 49: 0x177A10})
        c.csrs[LINK] = 0xA57A0
        c.run((0xA57A0,))
        self.assertEqual(c.csrs[IRAM_IMAGE], 1)
        c.step()
        self.assertEqual(c.pc, IRAM_BASE + 0x180)
        self.assertEqual(c.csrs[LINK], 0xA57A8)

        # One complete cycle of 8 distinct 32-byte lines. Deliberately
        # scale down the geometry, using the original native loop.
        c.pc = IRAM_BASE + 0x70
        c.regs.update({25: 256, 26: 32, 31: 0x100020, 32: 0x100008,
                       33: 0x100100, 34: 0x100000, 49: 0x100010})
        data = bytes(range(256))
        c.mem.map(DRAM, 0x100000, data)
        before = c.steps
        c.run((IRAM_BASE + 0x130,), budget=64)
        self.assertEqual(c.steps - before, 64)
        self.assertEqual(c.mem.read(DRAM, 0x100000, 256), data[-32:] + data[:-32])
        self.assertEqual((c.counts["ld64.dram"], c.counts["st64.dram"]), (32, 32))
        self.assertEqual(c.csrs[WIDE, 8], int.from_bytes(data[-32:-24], "little"))
        self.assertEqual(c.csrs[LOCAL + 6, 0x59], 0xFC)

        # A partial overlay cannot execute and a bad source pair cannot commit.
        c.pc = 0x11B700
        c.regs.update({48: 0x1757E0, 49: 0x177730})
        c.run((0x11B748,))
        c.step()
        c.pc = IRAM_BASE
        with self.assertRaisesRegex(Stop, "missing-overlay"):
            c.step()
        c.pc = 0x11B750
        c.run((0x11B748,))
        c.csrs[0x4E0, 60] ^= 1
        old = c.csrs[IRAM, 1]
        with self.assertRaisesRegex(Stop, "iram-image"):
            c.step()
        self.assertEqual(c.csrs[IRAM, 1], old)

    def test_native_clock_table(self):
        from argparse import ArgumentTypeError
        from tm5 import LOCAL
        from tm5_sony import NATIVE_CONFIG, image, install, native_config, reset_interpreter, setup_longrun
        raw = image(Path(os.environ["VAIO_CMS_EVIDENCE"]))
        board = Board(raw[:0x180000])
        installer = install(board)
        self.assertEqual(native_config("40190188:000e0000:04381AD6"), NATIVE_CONFIG)
        self.assertEqual(native_config("40190188:000e0000:04381AD6:003E1F5A"),
                         (*NATIVE_CONFIG, 0x3E1F5A))
        self.assertEqual(native_config("40190188:000e0000:04381AD6:003E1F5A:12345678:9abcdef0"),
                         (*NATIVE_CONFIG, 0x3E1F5A, 0x12345678, 0x9ABCDEF0))
        for text in ("", "40190188:000e0000", "40190188:000e0000:04381adx",
                     "40190188:000e0000:04381ad60", "40190188:000e0000:04381ad6:0000000",
                     "40190188:000e0000:04381ad6:003e1f5a:00000000"):
            with self.assertRaises(ArgumentTypeError):
                native_config(text)
        low = native_config("40190188:001d0000:02180b5e")
        for config, mhz3, mv, divisor in ((NATIVE_CONFIG, 2600, 1300, 8), (low, 1100, 950, 4)):
            for selector in (0, 1):
                with self.subTest(config=config, selector=selector):
                    c = reset_interpreter(board, raw[0x180000:], installer,
                                          config=config, selector=selector)
                    clock = setup_longrun(c)
                    self.assertEqual(clock.steps, 3393 if config == NATIVE_CONFIG else 3254)
                    self.assertEqual(c.mem.read(RAM, 0x219BCC, 4), struct.pack("<I", 5))
                    table = c.mem.read(RAM, 0x222260, 5 * 0xD0)
                    self.assertEqual(hashlib.sha256(table).hexdigest(),
                                     "389c8a704e0be13486afd7b61e66473a2cf7218eedcdcc1907745abab5773a96")
                    # Independent on-machine kernel log, desktop-1-kernel.log line 11.
                    self.assertEqual([(struct.unpack_from("<H", table, i + 0xBC)[0],
                                       struct.unpack_from("<I", table, i + 0xA8)[0],
                                       table[i + 0xC1]) for i in range(0, len(table), 0xD0)],
                                     [(867, 1300, 100), (800, 1250, 86), (667, 1200, 60),
                                      (533, 1100, 33), (367, 950, 0)])
                    c.pc = 0x122E80
                    c.csrs[LINK] = 0x71000
                    c.regs.update(dict.fromkeys(range(25, 48), 0))
                    c.regs.update({40: 1, 47: 0x1CC360})
                    c.run((0x120640,))
                    self.assertEqual([c.regs[i] for i in range(41, 45)],
                                     [mhz3, mv, mv, divisor])
                    self.assertEqual(c.pcs[0x122F70], 1 - selector)
                    self.assertEqual(c.pcs[0x123110], selector)
                    c.run((0x120788,))
                    self.assertEqual((c.csrs[LOCAL + 5, 9] << 32) | c.csrs[LOCAL + 5, 8],
                                     mv * 0x66666667)

    def test_positive_extended_ratio(self):
        from tm5 import extended_ratio
        self.assertEqual(extended_ratio(1, 1), 0x3FFF8000000000000000)
        self.assertEqual(extended_ratio(26, 24), 0x3FFF8AAAAAAAAAAAAAAB)
        self.assertEqual(extended_ratio(26, 11), 0x40009745D1745D1745D1)
        self.assertEqual(extended_ratio(1, 3), 0x3FFDAAAAAAAAAAAAAAAB)
        with self.assertRaises(Stop):
            extended_ratio(0, 0)

    def test_compressor(self):
        board = Board(baseline(Path(os.environ["VAIO_CMS_EVIDENCE"])))
        for msg in (b"", b"abc", bytes(range(55))):
            c = board.cpu(0xAE420, {40: 0x60000, 41: 0x60020}, csrs={LINK: 0x71000})
            c.mem.map(RAM, 0x60000, compressor_case(msg))
            c.run((0x71000,))
            words = struct.unpack("<5I", c.mem.read(RAM, 0x60000, 20))
            self.assertEqual(struct.pack(">5I", *words), hashlib.sha1(msg).digest())
            self.assertEqual(c.steps, 1173)
            self.assertEqual(c.pcs[0xAE440], 64)
            for pc in (0xAE4C0, 0xAE518, 0xAE580, 0xAE5E8):
                self.assertEqual(c.pcs[pc], 20)
            self.assertNotEqual(c.read_reg(58), c.read_link())

    def test_boot(self):
        x = probes(Board(baseline(Path(os.environ["VAIO_CMS_EVIDENCE"]))))
        self.assertEqual(hashlib.sha256(trace_line(x).encode()).hexdigest(),
                         "ef4679873ef76f29eb166ba5c8b3f4506cc743276db9ecc05d33c6ff83795003")
        cases = x["cases"]
        self.assertTrue(cases["footer"]["footer_equal"])
        for i in (0, 1):
            self.assertTrue(cases[f"relocate-{i}"]["copy_equal"])
            self.assertFalse(cases[f"relocate-{i}-bad"]["copy_equal"])
        for key in ("boot", "normal", "recovery"):
            self.assertEqual(cases["magic-" + key]["pc"], "0x55a98")
            self.assertEqual(cases["magic-" + key + "-bad"]["pc"], "0x55a80")
        self.assertEqual(cases["handoff-normal"]["working_flags"], 0)
        self.assertEqual(cases["handoff-recovery"]["working_flags"], 4)
        self.assertEqual(cases["cms-cpuid"]["leaf2"], ["0x0", "0x4030009", "0xc5", "0x0"])
        self.assertEqual(cases["loader-normal"]["header"][2:], ["0x8e000", "0x11c821", "0x11add0"])
        self.assertEqual(cases["loader-recovery"]["header"][2:], cases["loader-normal"]["header"][2:])


if __name__ == "__main__":
    unittest.main()
