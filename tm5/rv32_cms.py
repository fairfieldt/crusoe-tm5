#!/usr/bin/env python3
"""Full-system RV32GC + Sv32 CMS frontend host (OpenSBI shim, FDT, 16550 UART, PLIC, timer).

Loads a real compiled RV32GC ELF32 kernel (such as Dross's `selftest.kernel`) and optional
initrd bundle, synthesizes a matching FDT, and executes the guest either through the
`Reference` model or through the TM5 native `BlockTranslator` / `Native` backend.
"""

from __future__ import annotations

from pathlib import Path
import struct
import sys

from rv32_frontend import (
    CAUSE_IRQ_BIT, CSR_SATP, CSR_SIE, CSR_SIP, CSR_SSTATUS, CSR_STVEC,
    IRQ_SEIP, IRQ_SSIP, IRQ_STIP, MASK, PRIV_S, PRIV_U, SSTATUS_FS, SSTATUS_SIE,
    TRAP_CAUSE, Reference, State, step,
)
from rv32_tm5 import BlockTranslator, Native

RAM_BASE = 0x80000000
UART_BASE = 0x10000000
PLIC_BASE = 0x0C000000
PLIC_SIZE = 0x00600000
TIMEBASE_HZ = 10_000_000


# --- Minimal FDT v17 binary builder ---

class _FdtBuilder:
    FDT_BEGIN_NODE = 1
    FDT_END_NODE = 2
    FDT_PROP = 3
    FDT_END = 9

    def __init__(self):
        self.struct = bytearray()
        self.strings = bytearray()
        self.str_off: dict[str, int] = {}

    def _str(self, name: str) -> int:
        if name not in self.str_off:
            self.str_off[name] = len(self.strings)
            self.strings.extend(name.encode("ascii") + b"\0")
        return self.str_off[name]

    def _pad4(self) -> None:
        rem = len(self.struct) & 3
        if rem:
            self.struct.extend(b"\0" * (4 - rem))

    def begin(self, name: str) -> None:
        self.struct.extend(struct.pack(">I", self.FDT_BEGIN_NODE))
        self.struct.extend(name.encode("ascii") + b"\0")
        self._pad4()

    def end(self) -> None:
        self.struct.extend(struct.pack(">I", self.FDT_END_NODE))

    def prop(self, name: str, data: bytes) -> None:
        off = self._str(name)
        self.struct.extend(struct.pack(">III", self.FDT_PROP, len(data), off))
        self.struct.extend(data)
        self._pad4()

    def prop_u32(self, name: str, *vals: int) -> None:
        self.prop(name, b"".join(struct.pack(">I", v & MASK) for v in vals))

    def prop_str(self, name: str, *vals: str) -> None:
        self.prop(name, b"".join(s.encode("ascii") + b"\0" for s in vals))

    def build(self) -> bytes:
        self.struct.extend(struct.pack(">I", self.FDT_END))
        header_size = 40
        rsv_size = 16  # terminating (0, 0) memrsv entry
        off_rsv = header_size
        off_struct = off_rsv + rsv_size
        off_strings = off_struct + len(self.struct)
        total = off_strings + len(self.strings)
        hdr = struct.pack(
            ">10I",
            0xD00DFEED, total, off_struct, off_strings, off_rsv,
            17, 16, 0, len(self.strings), len(self.struct),
        )
        return hdr + b"\0" * rsv_size + bytes(self.struct) + bytes(self.strings)


def build_fdt(
    *,
    ram_base: int = RAM_BASE,
    ram_size: int = 32 << 20,
    initrd: tuple[int, int] | None = None,
    seed: bytes = b"TM5-RV32-CMS-ENTROPY-SEED-32BYTE",
    model: str = "riscv-virtio,qemu",
) -> bytes:
    """Build a valid FDT v17 blob matching Dross's `platform/riscv32` expectations."""
    f = _FdtBuilder()
    f.begin("")
    f.prop_u32("#address-cells", 2)
    f.prop_u32("#size-cells", 2)
    f.prop_str("compatible", "riscv-virtio")
    f.prop_str("model", model)

    f.begin("chosen")
    f.prop_str("stdout-path", "/soc/serial@10000000")
    f.prop("rng-seed", seed[:32].ljust(32, b"\x5a"))
    if initrd is not None:
        f.prop_u32("linux,initrd-start", initrd[0])
        f.prop_u32("linux,initrd-end", initrd[1])
    f.end()

    f.begin(f"memory@{ram_base:x}")
    f.prop_str("device_type", "memory")
    f.prop_u32("reg", 0, ram_base, 0, ram_size)
    f.end()

    f.begin("cpus")
    f.prop_u32("#address-cells", 1)
    f.prop_u32("#size-cells", 0)
    f.prop_u32("timebase-frequency", TIMEBASE_HZ)
    f.begin("cpu@0")
    f.prop_u32("phandle", 1)
    f.prop_str("device_type", "cpu")
    f.prop_u32("reg", 0)
    f.prop_str("status", "okay")
    f.prop_str("compatible", "riscv")
    f.prop_str("riscv,isa", "rv32imafdc_zicsr_zifencei")
    f.prop_str("riscv,isa-extensions", "i", "m", "a", "f", "d", "c", "zicsr", "zifencei")
    f.prop_str("mmu-type", "riscv,sv32")
    f.begin("interrupt-controller")
    f.prop_u32("#interrupt-cells", 1)
    f.prop("interrupt-controller", b"")
    f.prop_str("compatible", "riscv,cpu-intc")
    f.prop_u32("phandle", 2)
    f.end()
    f.end()
    f.end()

    f.begin("soc")
    f.prop_u32("#address-cells", 2)
    f.prop_u32("#size-cells", 2)
    f.prop_str("compatible", "simple-bus")
    f.prop("ranges", b"")

    f.begin("serial@10000000")
    f.prop_str("compatible", "ns16550a")
    f.prop_u32("reg", 0, UART_BASE, 0, 0x100)
    f.prop_u32("interrupt-parent", 5)
    f.prop_u32("interrupts", 10)
    f.end()

    f.begin("interrupt-controller@c000000")
    f.prop_u32("phandle", 5)
    f.prop_u32("riscv,ndev", 95)
    f.prop_u32("reg", 0, PLIC_BASE, 0, PLIC_SIZE)
    f.prop_u32("interrupts-extended", 2, 11, 2, 9)
    f.prop("interrupt-controller", b"")
    f.prop_str("compatible", "sifive,plic-1.0.0", "riscv,plic0")
    f.prop_u32("#address-cells", 0)
    f.prop_u32("#interrupt-cells", 1)
    f.end()

    f.end()  # soc
    f.end()  # root
    return f.build()


# --- Virtual MMIO devices (16550 UART + PLIC) ---

class VirtBus:
    def __init__(self, *, on_uart_byte=None):
        self.uart_out = bytearray()
        self.uart_rx = bytearray()
        self.uart_regs = bytearray(8)
        self.on_uart_byte = on_uart_byte
        self.plic_regs: dict[int, int] = {}

    def contains(self, pa: int, width: int) -> bool:
        if UART_BASE <= pa and pa + width <= UART_BASE + 0x1000:
            return True
        if PLIC_BASE <= pa and pa + width <= PLIC_BASE + PLIC_SIZE:
            return True
        return False

    def read(self, pa: int, width: int) -> int:
        if UART_BASE <= pa < UART_BASE + 0x1000:
            off = pa - UART_BASE
            if off == 0:
                return self.uart_rx.pop(0) if self.uart_rx else 0
            if off == 5:
                return 0x60 | (1 if self.uart_rx else 0)  # THRE | TEMT | DR
            return self.uart_regs[off] if off < 8 else 0
        if PLIC_BASE <= pa < PLIC_BASE + PLIC_SIZE:
            off = pa - PLIC_BASE
            return self.plic_regs.get(off, 0) & ((1 << (width * 8)) - 1)
        return 0

    def write(self, pa: int, data: bytes) -> None:
        if UART_BASE <= pa < UART_BASE + 0x1000:
            off = pa - UART_BASE
            b = data[0]
            if off == 0:
                self.uart_out.append(b)
                if self.on_uart_byte is not None:
                    self.on_uart_byte(b)
            elif off < 8:
                self.uart_regs[off] = b
            return
        if PLIC_BASE <= pa < PLIC_BASE + PLIC_SIZE:
            off = pa - PLIC_BASE
            self.plic_regs[off] = int.from_bytes(data, "little")


# --- ELF32 loader ---

def load_elf32(ram: bytearray, ram_base: int, elf: bytes) -> int:
    """Load an ELF32 RISC-V executable into `ram` at each PT_LOAD's p_paddr; return e_entry."""
    if len(elf) < 52 or elf[:6] != b"\x7fELF\x01\x01":
        raise ValueError("expected little-endian ELF32")
    e_type, e_machine = struct.unpack_from("<HH", elf, 16)
    if e_type != 2 or e_machine != 243:
        raise ValueError(f"expected static EM_RISCV executable, got type={e_type} machine={e_machine}")
    e_entry, e_phoff = struct.unpack_from("<II", elf, 24)
    e_phentsize, e_phnum = struct.unpack_from("<HH", elf, 42)
    for i in range(e_phnum):
        p_type, p_off, _p_va, p_pa, p_filesz, p_memsz, _p_flags, _p_align = struct.unpack_from(
            "<8I", elf, e_phoff + i * e_phentsize
        )
        if p_type != 1 or p_memsz == 0:
            continue
        dst = p_pa - ram_base
        if dst < 0 or dst + p_memsz > len(ram):
            raise ValueError(f"segment p_pa={p_pa:#x} size={p_memsz:#x} outside RAM")
        ram[dst:dst + p_filesz] = elf[p_off:p_off + p_filesz]
        if p_memsz > p_filesz:
            ram[dst + p_filesz:dst + p_memsz] = bytes(p_memsz - p_filesz)
    return e_entry


# --- Full-system RV32GC + Sv32 CMS Machine ---

class RV32Machine:
    """Full-system single-hart RV32GC + Sv32 machine with OpenSBI shim & virtual devices."""

    def __init__(
        self,
        *,
        ram_size: int = 32 << 20,
        backend: str = "reference",
        on_uart_byte=None,
    ):
        self.ram_base = RAM_BASE
        self.bus = VirtBus(on_uart_byte=on_uart_byte)
        self.state = State(
            bytearray(ram_size),
            pc=RAM_BASE + 0x400000,
            extensions="GC",
            priv=PRIV_S,
            ram_base=RAM_BASE,
            mmio=self.bus,
        )
        self.state.csrs[CSR_SSTATUS] = SSTATUS_FS
        self.stimecmp = (1 << 64) - 1
        self.halted: tuple[int, int] | None = None
        self.sbi_calls = 0
        self.traps_taken = 0
        self.backend_name = backend
        if backend == "reference":
            self.ref = Reference()
            self.bt = None
        elif backend == "native":
            self.ref = Native()
            self.bt = None
        elif backend == "blocks":
            self.ref = None
            self.bt = BlockTranslator(max_insns=32)
        else:
            raise ValueError("backend must be reference, native, or blocks")

    def load_kernel(self, kernel_elf: bytes, *, bundle: bytes | None = None) -> None:
        entry = load_elf32(self.state.ram, self.ram_base, kernel_elf)
        initrd = None
        if bundle is not None:
            initrd_pa = self.ram_base + 0x01000000  # +16 MiB
            off = initrd_pa - self.ram_base
            self.state.ram[off:off + len(bundle)] = bundle
            initrd = (initrd_pa, initrd_pa + len(bundle))
        dtb = build_fdt(ram_base=self.ram_base, ram_size=len(self.state.ram), initrd=initrd)
        dtb_pa = self.ram_base + len(self.state.ram) - 0x00100000
        dtb_off = dtb_pa - self.ram_base
        self.state.ram[dtb_off:dtb_off + len(dtb)] = dtb
        self.state.pc = entry
        self.state.regs[10] = 0       # a0 = boot hart 0
        self.state.regs[11] = dtb_pa  # a1 = DTB physical address

    def _handle_sbi(self) -> None:
        self.sbi_calls += 1
        s = self.state
        eid = s.regs[17]
        fid = s.regs[16]
        a0, a1 = s.regs[10], s.regs[11]
        err, val = 0, 0
        if eid == 0x10:  # BASE
            if fid == 0:
                val = 0x02000000
            elif fid == 3:
                val = 1 if a0 in (0x10, 0x54494D45, 0x735049, 0x52464E43, 0x48534D, 0x53525354) else 0
            else:
                val = 0
        elif eid == 0x54494D45 and fid == 0:  # TIME
            self.stimecmp = a0 | (a1 << 32)
            s.csrs[CSR_SIP] = s.csrs.get(CSR_SIP, 0) & ~IRQ_STIP
        elif eid == 0x735049 and fid == 0:  # sPI
            if (a0 & 1) and a1 == 0:
                s.csrs[CSR_SIP] = s.csrs.get(CSR_SIP, 0) | IRQ_SSIP
        elif eid == 0x52464E43:  # RFNC
            s.flush_tlb()
            s.code_epoch += 1
        elif eid == 0x48534D and fid == 0:  # HSM
            err = (-3) & MASK  # SBI_ERR_INVALID_PARAM (single hart)
        elif eid == 0x53525354 and fid == 0:  # SRST
            self.halted = (a0, a1)
        else:
            err = (-2) & MASK  # SBI_ERR_NOT_SUPPORTED
        s.regs[10] = err & MASK
        s.regs[11] = val & MASK
        s.pc = (s.pc + 4) & MASK
        s.retired += 1
        s.time_ticks += 1

    def _check_interrupts(self) -> bool:
        s = self.state
        if s.time_ticks >= self.stimecmp:
            s.csrs[CSR_SIP] = s.csrs.get(CSR_SIP, 0) | IRQ_STIP
        pending = s.csrs.get(CSR_SIP, 0) & s.csrs.get(CSR_SIE, 0)
        if not pending:
            return False
        sstatus = s.csrs.get(CSR_SSTATUS, 0)
        if s.priv == PRIV_S and not (sstatus & SSTATUS_SIE):
            return False
        for bit, cause in ((IRQ_SEIP, 9), (IRQ_SSIP, 1), (IRQ_STIP, 5)):
            if pending & bit:
                self.traps_taken += 1
                s.take_trap(CAUSE_IRQ_BIT | cause, 0)
                return True
        return False

    def run(self, *, max_steps: int = 500_000, stop_on_uart: bytes | None = None) -> str:
        """Run up to `max_steps` guest instructions; returns stop reason."""
        start_retired = self.state.retired
        while self.state.retired - start_retired < max_steps:
            if self.halted is not None:
                return f"srst:{self.halted[0]}:{self.halted[1]}"
            if stop_on_uart is not None and stop_on_uart in self.bus.uart_out:
                return "uart-marker"
            if self._check_interrupts():
                continue
            if self.bt is not None:
                ex = self.bt.step_block(self.state)
            else:
                ex = step(self.state, self.ref)
            if ex.trap is None:
                continue
            reason, val = ex.trap
            if reason == "ecall" and self.state.priv == PRIV_S:
                self._handle_sbi()
                continue
            cause = TRAP_CAUSE[reason]
            self.traps_taken += 1
            self.state.take_trap(cause, val)
        return "budget"


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path, help="RV32GC ELF32 kernel")
    parser.add_argument("--initrd", type=Path, help="optional Dross boot bundle")
    parser.add_argument("--backend", choices=["reference", "native", "blocks"], default="blocks")
    parser.add_argument("--ram-mb", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=2_000_000)
    parser.add_argument("--stop-on", default=None, help="stop once this UART substring appears")
    args = parser.parse_args()

    def emit(b: int) -> None:
        sys.stdout.buffer.write(bytes([b]))
        sys.stdout.buffer.flush()

    m = RV32Machine(ram_size=args.ram_mb << 20, backend=args.backend, on_uart_byte=emit)
    m.load_kernel(args.kernel.read_bytes(), bundle=args.initrd.read_bytes() if args.initrd else None)
    reason = m.run(max_steps=args.max_steps, stop_on_uart=args.stop_on.encode() if args.stop_on else None)
    print(f"\n[rv32_cms] stop={reason} retired={m.state.retired} pc={m.state.pc:#x} "
          f"satp={m.state.satp():#x} sbi={m.sbi_calls} traps={m.traps_taken}", file=sys.stderr)
    if m.bt is not None:
        print(f"[rv32_cms] tcache hits={m.bt.hits} misses={m.bt.misses} "
              f"blocks={m.bt.blocks_executed} rollbacks={m.bt.rollbacks} "
              f"single={m.bt.single_steps} native_bundles={m.bt.native_bundles}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
