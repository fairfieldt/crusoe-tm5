"""A bounded functional model for the recovered TM5xxx integer/ROM subset.

Each step samples operands once. A bundle publishes no effects until every slot
has been checked. Unknown encodings, addresses and registers are explicit stops.
No mapping, input or callback connects to a physical machine.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import struct

MASK = 0xFFFFFFFF
SIGN = 1 << 31
LINK = (0x460, 58)  # Separate special-register file, distinct from integer r58.
NOP = 0x14B00000
LSU_NOP = 0x03B00600
ROM = "rom"
RAM = "ram"
CODE = "code"


class Stop(Exception):
    def __init__(self, reason, *fields):
        super().__init__(reason, *fields)
        self.reason, self.fields = reason, fields


def signed(value, bits=32):
    bit = 1 << (bits - 1)
    return (value ^ bit) - bit


@dataclass(frozen=True)
class Bundle:
    words: tuple[int, ...]
    alu: tuple[tuple[str, int], ...]
    memory: int | None
    branch: int | None
    literal: int | None

    @property
    def commit(self):
        return bool(self.words[-1] & SIGN)


def decode(words):
    """Structural decoding does not imply the individual atoms are known."""
    if len(words) not in (2, 4):
        raise Stop("truncated")
    a, b = words[:2]
    form = (b >> 29) & 3
    if len(words) != (4 if form == 0 else 2):
        raise Stop("truncated")
    literal = branch = memory = None
    alu = []
    if form == 0:
        if b & SIGN:
            branch = a
        else:
            literal = a
        alu = [("alu0", b), ("alu1", words[2])]
        memory = words[3]
    elif form == 1:
        alu = [("alu1", a)]
        memory = b
    elif form == 2:
        alu = [("alu0", b)]
        if ((b >> 20) & 0x187) == 0x183:
            literal = a
        else:
            alu.append(("alu1", a))
    else:
        branch = a
        alu = [("alu0", b)]
    return Bundle(tuple(words), tuple(alu), memory, branch, literal)


class Memory:
    """Disjoint spaces. No implicit RAM, device defaults or wrap-around."""

    def __init__(self):
        self.banks = {CODE: [], ROM: [], RAM: []}

    def map(self, space, base, data):
        if not data or base < 0 or base + len(data) > 1 << 32:
            raise ValueError("bad region")
        for lo, region in self.banks[space]:
            if base < lo + len(region) and lo < base + len(data):
                raise ValueError("overlapping regions")
        self.banks[space].append((base, bytearray(data) if space == RAM else bytes(data)))

    def locate(self, space, addr, length):
        for lo, region in self.banks[space]:
            if lo <= addr and addr + length <= lo + len(region):
                return region, addr - lo
        raise Stop("unmapped", space, addr, length)

    def read(self, space, addr, length):
        data, i = self.locate(space, addr, length)
        return bytes(data[i:i + length])

    def fetch(self, pc):
        if pc & 7:
            raise Stop("pc-alignment", pc)
        raw = self.read(CODE, pc, 8)
        a, b = struct.unpack("<2I", raw)
        if (b >> 29) & 3 == 0:
            return decode((a, b, *struct.unpack("<2I", self.read(CODE, pc + 8, 8))))
        return decode((a, b))


@dataclass(frozen=True)
class Flags:
    z: bool
    s: bool
    c: bool
    o: bool

    @staticmethod
    def sub(a, b):
        diff = (a - b) & MASK
        return Flags(diff == 0, bool(diff & SIGN), a < b, bool((a ^ b) & (a ^ diff) & SIGN))

    def condition(self, cc):
        # Unsigned <, ==, !sign and complements have recovered examples.
        # Signed comparisons use the same subtract flags as the guest.
        tests = {2: self.c, 4: self.z, 6: self.c or self.z, 8: self.s,
                 12: self.s != self.o, 14: self.z or self.s != self.o}
        if cc & ~1 not in tests:
            raise Stop("condition", cc)
        return tests[cc & ~1] != bool(cc & 1)


def trace_line(event):
    return json.dumps(event, sort_keys=True, separators=(",", ":"))


class CPU:
    """All state, trace and coverage counters are per instance."""

    def __init__(self, memory, pc, regs=None, csrs=None, trace=None):
        self.mem, self.pc = memory, pc
        self.regs = dict(regs or {})
        self.csrs = dict(csrs or {})
        if any(not 0 <= r < 62 or not 0 <= v <= MASK for r, v in self.regs.items()):
            raise ValueError("invalid register seed")
        self.flags = None
        self.pending = {}
        self.saved = (pc, self.regs.copy(), self.flags, self.csrs.copy())
        self.steps = self.commits = 0
        self.counts = Counter()
        self.pcs = Counter()
        self.stops = Counter()
        self.trace = trace
        self.digest = hashlib.sha256()
        self.last = None

    def event(self, item):
        self.last = item
        line = trace_line(item)
        self.digest.update((line + "\n").encode())
        if self.trace is not None:
            self.trace(line)

    def read_reg(self, index):
        if index == 63:
            return 0
        if index not in self.regs:
            raise Stop("uninitialized-register", index)
        return self.regs[index]

    def read_link(self):
        if LINK not in self.csrs:
            raise Stop("uninitialized-link")
        return self.csrs[LINK]

    def rollback(self):
        """Harness-level restart at the last commit, never an implicit fault handler."""
        self.pc, regs, self.flags, csrs = self.saved
        self.regs, self.csrs = regs.copy(), csrs.copy()
        self.pending.clear()
        self.event({"rollback": self.pc})

    def run(self, end=(), budget=20000):
        """An address in end is an explicit boundary. Nothing else implies success."""
        for _ in range(budget):
            if self.pc in end:
                return self.pc
            self.step()
        if self.pc not in end:
            self.stop(Stop("budget", budget), ())
        return self.pc

    def stop(self, err, raw):
        self.stops[err.reason] += 1
        self.event({"pc": self.pc, "raw": raw, "stop": err.reason, "fields": err.fields})
        raise err

    def step(self):
        raw = ()
        try:
            b = self.mem.fetch(self.pc)
            raw = b.words
            self.execute(b)
        except Stop as err:
            self.stop(err, raw)

    def execute(self, b):
        next_pc = self.pc + len(b.words) * 4
        writes, stores, csr_writes = {}, {}, {}
        ops, reads = [], []
        new_flags = None

        def put(reg, value):
            if reg == 62:
                return
            if reg == 63 or reg in writes:
                raise Stop("destination", reg)
            writes[reg] = value & MASK

        def set_link(value):
            if LINK in csr_writes:
                raise Stop("link-collision")
            csr_writes[LINK] = value

        for slot, raw in b.alu:
            # ALU1 uses upper bits as opcode extensions, unlike ALU0.
            atom = raw if slot == "alu1" else raw & 0x1FFFFFFF
            op = atom >> 20
            d, x, y = (atom >> 14) & 63, (atom >> 8) & 63, (atom >> 2) & 63
            imm = signed(atom & 255, 8)
            if atom in (NOP, 0x14800003) or atom == 0x118FFFFF:
                ops.append("nop")
                continue
            if slot == "alu1" and atom & 0xFFF03FFF == 0x46003A03:
                put(d, self.read_link())
                ops.append("read-link")
                continue
            if slot == "alu1" and atom & ~0xFC == 0x46803A03:
                set_link(self.read_reg(y))
                ops.append("write-link")
                continue
            if slot == "alu1" and op in (0x4E0, 0x560, 0x5E0) and atom & 255 == 3:
                key = (op, x)
                if key not in self.csrs:
                    raise Stop("unmodeled-csr", *key)
                put(d, self.csrs[key])
                ops.append("read-csr")
                continue
            if slot == "alu1" and op in (0x4E8, 0x568, 0x5E8) and not d and atom & 3 == 3:
                key = (op - 8, x)
                if key not in self.csrs:
                    raise Stop("unmodeled-csr", *key)
                csr_writes[key] = self.read_reg(y)
                ops.append("write-csr")
                continue
            if op in (0x100, 0x110, 0x118, 0x120, 0x130, 0x138, 0x170) and atom & 3 == 3:
                a, rhs = ((0, 0) if op == 0x118 and x == y
                          else (self.read_reg(x), self.read_reg(y)))
                name, value = {0x100: ("add", a + rhs), 0x120: ("and", a & rhs),
                               0x110: ("andn", a & ~rhs), 0x118: ("xor", a ^ rhs),
                               0x130: ("sub", a - rhs),
                               0x138: ("or", a | rhs), 0x170: ("sub.c", a - rhs)}[op]
            elif op == 0x137 and d == 62:
                a, rhs = self.read_reg(x), atom & 255
                name, value = "cmpu.c", a - rhs
            elif op == 0x0A3 and 0 <= imm < 32:
                a = self.read_reg(x)
                name, value = "roli", (a << imm) | (a >> (32 - imm))
            elif op in (0x103, 0x123, 0x13B, 0x163, 0x173):
                a, rhs = self.read_reg(x), imm & MASK
                name, value = {0x103: ("addi", a + rhs), 0x123: ("andi", a & rhs),
                               0x13B: ("ori", a | rhs), 0x163: ("andi.c", a & rhs),
                               0x173: ("subi.c", a - rhs)}[op]
            elif op in (0x093, 0x09B) and 0 <= imm < 32:
                a = self.read_reg(x)
                name, value = ("slli", a << imm) if op == 0x093 else ("srli", a >> imm)
            elif (op in (0x183, 0x1A3, 0x1BB, 0x1F3) and slot == "alu0"
                  and b.literal is not None and atom & 255 == 0):
                a, rhs = self.read_reg(x), b.literal
                name, value = {0x183: ("addil", a + rhs), 0x1A3: ("andil", a & rhs),
                               0x1BB: ("oril", a | rhs), 0x1F3: ("subil.c", a - rhs)}[op]
            elif op == 0x139 and x == y == 63 and atom & 3 == 3:
                name, value = "ones", MASK
            else:
                raise Stop("unknown-alu", slot, hex(op), hex(atom))
            if name.endswith(".c"):
                if new_flags is not None:
                    raise Stop("flags-collision")
                new_flags = Flags.sub(value & MASK, 0) if op == 0x163 else Flags.sub(a, rhs)
            put(d, value)
            ops.append(name)

        if (b.literal is not None and b.literal != NOP
                and not any(name in ops for name in ("addil", "andil", "oril", "subil.c"))):
            raise Stop("unconsumed-literal", hex(b.literal))
        if b.memory is not None:
            if len(b.words) == 4 and b.memory & 0x60000000:
                raise Stop("unknown-lsu", "extension", hex(b.memory))
            atom = b.memory & 0x1FFFFFFF
            op, d, x, y = atom >> 20, (atom >> 14) & 63, (atom >> 8) & 63, (atom >> 2) & 63
            if atom == LSU_NOP:
                ops.append("nop.lsu")
            elif op in (0x40, 0x50, 0x44) and atom & 3 == 3:
                addr = self.read_reg(y)
                if addr & 3:
                    raise Stop("alignment", addr)
                if op == 0x44 and d in (12, 28):
                    self.mem.locate(RAM, addr, 4)
                    stores[addr] = self.read_reg(x)
                    ops.append("st.ram")
                elif (op == 0x40 and x in (1, 17)) or (op == 0x50 and x in (4, 20)):
                    space = ROM if op == 0x40 else RAM
                    value = (self.pending[addr] if space == RAM and addr in self.pending
                             else int.from_bytes(self.mem.read(space, addr, 4), "little"))
                    reads.append((space, addr, value))
                    put(d, value)
                    ops.append("ld." + space)
                else:
                    raise Stop("memory-space", op, d, x)
            else:
                raise Stop("unknown-lsu", hex(op), hex(atom))

        if b.branch is not None:
            w = b.branch
            target = (w & 0x7FFFFF) << 3
            if w in (0, 0x02000000):
                target = self.read_link()
                if target & 7:
                    raise Stop("pc-alignment", target)
                if w:
                    set_link(next_pc)
                ops.append("call-link" if w else "jump-link")
                next_pc = target
            elif w >> 23 in (0x100, 0x104):
                if w & (1 << 25):
                    set_link(next_pc)
                    ops.append("bl")
                else:
                    ops.append("br")
                next_pc = target
            elif (w >> 29 == 5 or w >> 23 == 0x1D8) and not w & 0x01800000:
                if self.flags is None:
                    raise Stop("uninitialized-flags")
                cc = (w >> 25) & 15
                if self.flags.condition(cc):
                    next_pc = target
                ops.append("br.cc")
            else:
                raise Stop("unknown-branch", hex(w))

        if not 0 <= next_pc <= MASK:
            raise Stop("pc-overflow")
        # All faulting operations above are complete. Publish the local transaction.
        pc = self.pc
        self.pc = next_pc
        self.regs.update(writes)
        self.csrs.update(csr_writes)
        if new_flags is not None:
            self.flags = new_flags
        self.pending.update(stores)
        if b.commit:
            for addr, value in self.pending.items():
                data, i = self.mem.locate(RAM, addr, 4)
                struct.pack_into("<I", data, i, value)
            self.pending.clear()
            self.saved = (self.pc, self.regs.copy(), self.flags, self.csrs.copy())
            self.commits += 1
        self.steps += 1
        self.counts.update(ops)
        self.pcs[pc] += 1
        self.event({"pc": pc, "raw": b.words, "ops": ops, "reads": reads, "writes": writes,
                    "stores": stores, "csr": list(csr_writes.items()),
                    "commit": b.commit, "next": self.pc,
                    "flags": list(vars(new_flags).values()) if new_flags else None})

    def report(self):
        return {"pc": hex(self.pc), "bundles": self.steps, "commits": self.commits,
                "unique_pcs": len(self.pcs), "operations": dict(sorted(self.counts.items())),
                "stops": dict(self.stops), "sha256": self.digest.hexdigest(),
                "last": self.last}
