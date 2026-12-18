#!/usr/bin/env python3
"""Full-system RV32GC + Sv32 CMS frontend host (OpenSBI shim, FDT, 16550 UART, PLIC, timer).

Loads a real compiled RV32GC ELF32 kernel (such as Dross's `selftest.kernel`) and optional
initrd bundle, synthesizes a matching FDT, and executes the guest either through the
`Reference` model or through the TM5 native `BlockTranslator` / `Native` backend.
"""

from __future__ import annotations

from pathlib import Path
import mmap
import struct
import sys
import tempfile

from rv32_frontend import (
    CAUSE_IRQ_BIT, CSR_SATP, CSR_SIE, CSR_SIP, CSR_SSTATUS, CSR_STVEC,
    IRQ_SEIP, IRQ_SSIP, IRQ_STIP, MASK, PRIV_S, PRIV_U, SSTATUS_FS, SSTATUS_SIE,
    TRAP_CAUSE, Reference, State, step,
)
from rv32_tm5 import BlockTranslator, Native, QemuTM5Daemon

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
    bootargs: str | None = None,
    seed: bytes = b"TM5-RV32-CMS-ENTROPY-SEED-32BYTE",
    model: str = "riscv-virtio,qemu",
    fb: tuple[int, int, int, int, str] | None = None,
    i8042: bool = False,
    pci: bool = False,
    ram_guest_base: int = 0x01000000,
    timebase_hz: int = TIMEBASE_HZ,
) -> bytes:
    """Build a valid FDT v17 blob matching Dross `platform/riscv32` and RV32 Linux expectations."""
    f = _FdtBuilder()
    f.begin("")
    f.prop_u32("#address-cells", 2)
    f.prop_u32("#size-cells", 2)
    f.prop_str("compatible", "riscv-virtio")
    f.prop_str("model", model)

    f.begin("chosen")
    f.prop_str("stdout-path", "/soc/serial@10000000")
    if bootargs:
        f.prop_str("bootargs", bootargs)
    f.prop("rng-seed", seed[:32].ljust(32, b"\x5a"))
    if initrd is not None:
        f.prop_u32("linux,initrd-start", initrd[0])
        f.prop_u32("linux,initrd-end", initrd[1])
    if pci:
        f.prop_u32("linux,pci-probe-only", 1)
    f.end()

    f.begin(f"memory@{ram_base:x}")
    f.prop_str("device_type", "memory")
    f.prop_u32("reg", 0, ram_base, 0, ram_size)
    f.end()

    f.begin("cpus")
    f.prop_u32("#address-cells", 1)
    f.prop_u32("#size-cells", 0)
    f.prop_u32("timebase-frequency", timebase_hz)
    f.begin("cpu@0")
    f.prop_u32("phandle", 1)
    f.prop_str("device_type", "cpu")
    f.prop_u32("reg", 0)
    f.prop_str("status", "okay")
    f.prop_str("compatible", "riscv")
    f.prop_str("riscv,isa", "rv32imafdc_zicsr_zifencei_zicntr")
    f.prop_str("riscv,isa-extensions", "i", "m", "a", "f", "d", "c", "zicsr", "zifencei", "zicntr")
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
    f.prop_u32("clock-frequency", 3686400)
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

    if fb is not None:
        fb_base, fb_w, fb_h, fb_stride, fb_fmt = fb
        fb_size = (fb_stride * fb_h + 0xFFF) & ~0xFFF
        f.begin(f"framebuffer@{fb_base:x}")
        f.prop_str("compatible", "simple-framebuffer")
        f.prop_u32("reg", 0, fb_base, 0, fb_size)
        f.prop_u32("width", fb_w)
        f.prop_u32("height", fb_h)
        f.prop_u32("stride", fb_stride)
        f.prop_str("format", fb_fmt)
        f.prop_str("status", "okay")
        f.end()

    if i8042:
        f.begin("i8042@10001000")
        f.prop_str("compatible", "dross,i8042-mmio")
        f.prop_u32("reg", 0, 0x10001000, 0, 0x1000)
        f.prop_u32("interrupt-parent", 5)
        f.prop_u32("interrupts", 12)
        f.prop_str("status", "okay")
        f.end()

    if pci:
        f.begin("pci@30000000")
        f.prop_str("compatible", "pci-host-ecam-generic")
        f.prop_str("device_type", "pci")
        f.prop_u32("reg", 0, 0x30000000, 0, 0x00100000)
        f.prop_u32("#address-cells", 3)
        f.prop_u32("#size-cells", 2)
        f.prop_u32("#interrupt-cells", 1)
        f.prop_u32("bus-range", 0, 0)
        f.prop_u32("linux,pci-domain", 0)
        f.prop("dma-coherent", b"")
        f.prop_u32(
            "ranges",
            # Non-prefetchable 32-bit MMIO: ALi M5237 OHCI #2 (00:14.0 BAR0 @ 0x000E0000 -> CPU 0x000E0000)
            0x02000000, 0, 0x000E0000, 0, 0x000E0000, 0, 0x00001000,
            # Non-prefetchable 32-bit MMIO: PCI 0xE8000000..0xE82FFFFF -> CPU 0x40000000..0x402FFFFF
            # (below RV32 Linux's 0xC03FF000..0xFFFFFFFF reserved range!)
            0x02000000, 0, 0xE8000000, 0, 0x40000000, 0, 0x00300000,
            # Prefetchable 32-bit MMIO: Radeon M6 BAR0 PCI 0xF0000000..0xF7FFFFFF -> CPU 0x48000000..0x4FFFFFFF
            0x42000000, 0, 0xF0000000, 0, 0x48000000, 0, 0x08000000,
        )
        f.prop_u32(
            "dma-ranges",
            # PCI Bus DMA address [ram_guest_base .. +ram_size) <-> RV32 CPU PA [ram_base .. +ram_size)
            0x02000000, 0, ram_guest_base, 0, ram_base, 0, ram_size,
        )
        f.prop_u32("interrupt-map-mask", 0, 0, 0, 7)
        f.prop_u32(
            "interrupt-map",
            0, 0, 0, 1, 5, 11,
            0, 0, 0, 2, 5, 11,
            0, 0, 0, 3, 5, 11,
            0, 0, 0, 4, 5, 11,
        )
        f.prop_str("status", "okay")
        f.end()

    f.end()  # soc
    f.end()  # root
    return f.build()


# --- Virtual MMIO devices (16550A UART + SiFive PLIC) ---

UART_IRQ = 10


class VirtBus:
    def __init__(self, *, on_uart_byte=None):
        self.uart_out = bytearray()
        self.uart_rx = bytearray()
        self.uart_ier = 0
        self.uart_fcr = 0
        self.uart_lcr = 0
        self.uart_mcr = 0
        self.uart_scr = 0
        self.uart_dll = 1
        self.uart_dlm = 0
        self.uart_thre_irq = False
        self.on_uart_byte = on_uart_byte
        # SiFive PLIC state (96 sources, 2 contexts: 0=M, 1=S).
        self.plic_prio = [0] * 128
        self.plic_enable: dict[tuple[int, int], int] = {}
        self.plic_threshold = [0, 0]
        self.plic_claimed = [0, 0]
        self.plic_regs: dict[int, int] = {}

    def emit_console_byte(self, b: int) -> None:
        b &= 0xFF
        self.uart_out.append(b)
        if self.on_uart_byte is not None:
            self.on_uart_byte(b)

    def _uart_iir(self) -> int:
        fifo_bits = 0xC0 if (self.uart_fcr & 1) else 0x00
        if (self.uart_ier & 1) and self.uart_rx:
            return fifo_bits | 0x04  # RDA
        if (self.uart_ier & 2) and self.uart_thre_irq:
            return fifo_bits | 0x02  # THRI
        return fifo_bits | 0x01  # no interrupt pending

    def _uart_irq_asserted(self) -> bool:
        return bool(((self.uart_ier & 1) and self.uart_rx) or ((self.uart_ier & 2) and self.uart_thre_irq))

    def _plic_pending_for(self, ctx: int) -> int:
        if self.plic_claimed[ctx] != 0:
            return 0
        if not self._uart_irq_asserted():
            return 0
        irq = UART_IRQ
        if self.plic_prio[irq] <= self.plic_threshold[ctx]:
            return 0
        en_word = self.plic_enable.get((ctx, irq >> 5), 0)
        if en_word & (1 << (irq & 31)):
            return irq
        return 0

    def s_ext_irq_pending(self) -> bool:
        return self._plic_pending_for(1) != 0

    def contains(self, pa: int, width: int) -> bool:
        if UART_BASE <= pa and pa + width <= UART_BASE + 0x1000:
            return True
        if PLIC_BASE <= pa and pa + width <= PLIC_BASE + PLIC_SIZE:
            return True
        return False

    def read(self, pa: int, width: int) -> int:
        if UART_BASE <= pa < UART_BASE + 0x1000:
            off = pa - UART_BASE
            dlab = bool(self.uart_lcr & 0x80)
            if off == 0:
                if dlab:
                    return self.uart_dll
                return self.uart_rx.pop(0) if self.uart_rx else 0
            if off == 1:
                return self.uart_dlm if dlab else self.uart_ier
            if off == 2:
                iir = self._uart_iir()
                if (iir & 0x0F) == 0x02:
                    self.uart_thre_irq = False
                return iir
            if off == 3:
                return self.uart_lcr
            if off == 4:
                return self.uart_mcr
            if off == 5:
                return 0x60 | (1 if self.uart_rx else 0)  # THRE | TEMT | DR
            if off == 6:
                return 0xB0  # CTS | DSR | DCD
            if off == 7:
                return self.uart_scr
            return 0
        if PLIC_BASE <= pa < PLIC_BASE + PLIC_SIZE:
            off = pa - PLIC_BASE
            mask = (1 << (width * 8)) - 1
            if off < 0x1000:
                idx = off >> 2
                return (self.plic_prio[idx] if idx < len(self.plic_prio) else 0) & mask
            if 0x1000 <= off < 0x1080:
                word = (off - 0x1000) >> 2
                val = (1 << (UART_IRQ & 31)) if (word == (UART_IRQ >> 5) and self._uart_irq_asserted()) else 0
                return val & mask
            if 0x2000 <= off < 0x200000:
                rel = off - 0x2000
                ctx, word = rel // 0x80, (rel % 0x80) >> 2
                return self.plic_enable.get((ctx, word), 0) & mask
            if off >= 0x200000:
                rel = off - 0x200000
                ctx, reg = rel // 0x1000, rel % 0x1000
                if ctx < 2:
                    if reg == 0:
                        return self.plic_threshold[ctx] & mask
                    if reg == 4:
                        irq = self._plic_pending_for(ctx)
                        if irq:
                            self.plic_claimed[ctx] = irq
                        return irq & mask
            return self.plic_regs.get(off, 0) & mask
        return 0

    def write(self, pa: int, data: bytes) -> None:
        if UART_BASE <= pa < UART_BASE + 0x1000:
            off = pa - UART_BASE
            b = data[0]
            dlab = bool(self.uart_lcr & 0x80)
            if off == 0:
                if dlab:
                    self.uart_dll = b
                else:
                    self.emit_console_byte(b)
                    self.uart_thre_irq = True
            elif off == 1:
                if dlab:
                    self.uart_dlm = b
                else:
                    was_etbei = bool(self.uart_ier & 2)
                    self.uart_ier = b & 0x0F
                    if (self.uart_ier & 2) and not was_etbei:
                        self.uart_thre_irq = True
                    elif not (self.uart_ier & 2):
                        self.uart_thre_irq = False
            elif off == 2:
                self.uart_fcr = b
                if b & 2:
                    self.uart_rx.clear()
            elif off == 3:
                self.uart_lcr = b
            elif off == 4:
                self.uart_mcr = b
            elif off == 7:
                self.uart_scr = b
            return
        if PLIC_BASE <= pa < PLIC_BASE + PLIC_SIZE:
            off = pa - PLIC_BASE
            val = int.from_bytes(data, "little")
            if off < 0x1000:
                idx = off >> 2
                if 1 <= idx < len(self.plic_prio):
                    self.plic_prio[idx] = val & 7
                return
            if 0x2000 <= off < 0x200000:
                rel = off - 0x2000
                ctx, word = rel // 0x80, (rel % 0x80) >> 2
                self.plic_enable[(ctx, word)] = val
                return
            if off >= 0x200000:
                rel = off - 0x200000
                ctx, reg = rel // 0x1000, rel % 0x1000
                if ctx < 2:
                    if reg == 0:
                        self.plic_threshold[ctx] = val & 7
                        return
                    if reg == 4:
                        if self.plic_claimed[ctx] == val:
                            self.plic_claimed[ctx] = 0
                        return
            self.plic_regs[off] = val


# --- ELF32 loader ---

def load_elf32(ram: bytearray, ram_base: int, elf: bytes, *, load_offset: int = 0x00400000) -> int:
    """Load an ELF32 RISC-V executable into `ram`; return physical entry address.

    Supports both directly physical-addressed kernels (e.g. Dross, `p_paddr >= ram_base`)
    and Linux-style 0-based `vmlinux` kernels (`p_paddr < ram_base`, rebased to `ram_base + load_offset`).
    """
    if len(elf) < 52 or elf[:6] != b"\x7fELF\x01\x01":
        raise ValueError("expected little-endian ELF32")
    e_type, e_machine = struct.unpack_from("<HH", elf, 16)
    if e_type != 2 or e_machine != 243:
        raise ValueError(f"expected static EM_RISCV executable, got type={e_type} machine={e_machine}")
    e_entry, e_phoff = struct.unpack_from("<II", elf, 24)
    e_phentsize, e_phnum = struct.unpack_from("<HH", elf, 42)
    segs = []
    for i in range(e_phnum):
        p_type, p_off, p_va, p_pa, p_filesz, p_memsz, _p_flags, _p_align = struct.unpack_from(
            "<8I", elf, e_phoff + i * e_phentsize
        )
        if p_type == 1 and p_memsz > 0:
            segs.append((p_off, p_va, p_pa, p_filesz, p_memsz))
    if not segs:
        raise ValueError("ELF32 has no PT_LOAD segments")
    min_pa = min(s[2] for s in segs)
    reloc = (ram_base + load_offset - min_pa) if min_pa < ram_base else 0
    phys_entry = e_entry
    for p_off, p_va, p_pa, p_filesz, p_memsz in segs:
        pa = (p_pa + reloc) & MASK
        dst = pa - ram_base
        if dst < 0 or dst + p_memsz > len(ram):
            raise ValueError(f"segment p_pa={pa:#x} size={p_memsz:#x} outside RAM")
        if p_filesz:
            ram[dst:dst + p_filesz] = elf[p_off:p_off + p_filesz]
        if p_memsz > p_filesz:
            ram[dst + p_filesz:dst + p_memsz] = bytes(p_memsz - p_filesz)
        if reloc and p_va <= e_entry < p_va + p_memsz:
            phys_entry = (pa + (e_entry - p_va)) & MASK
    return phys_entry


# --- Full-system RV32GC + Sv32 CMS Machine ---

class RV32Machine:
    """Full-system single-hart RV32GC + Sv32 machine with OpenSBI shim & virtual devices."""

    def __init__(
        self,
        *,
        ram_size: int = 32 << 20,
        backend: str = "reference",
        qemu_path: str | Path | None = None,
        on_uart_byte=None,
    ):
        self.ram_base = RAM_BASE
        self.bus = VirtBus(on_uart_byte=on_uart_byte)
        self._ram_tmp = None
        self._ram_mmap = None
        self.qemu: QemuTM5Daemon | None = None
        if qemu_path is not None and backend == "blocks":
            self._ram_tmp = tempfile.NamedTemporaryFile(prefix="tm5-rv32-ram-", suffix=".bin")
            self._ram_tmp.truncate(ram_size)
            self._ram_tmp.flush()
            self._ram_mmap = mmap.mmap(self._ram_tmp.fileno(), ram_size, access=mmap.ACCESS_WRITE)
            ram_buf = self._ram_mmap
            self.qemu = QemuTM5Daemon(qemu_path, ram_file=Path(self._ram_tmp.name))
        else:
            ram_buf = bytearray(ram_size)
        self.state = State(
            ram_buf,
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
            self.bt = BlockTranslator(max_insns=64, qemu=self.qemu)
        else:
            raise ValueError("backend must be reference, native, or blocks")

    def close(self) -> None:
        if self.qemu is not None:
            self.qemu.close()
            self.qemu = None
        if self._ram_mmap is not None:
            self._ram_mmap.close()
            self._ram_mmap = None
        if self._ram_tmp is not None:
            self._ram_tmp.close()
            self._ram_tmp = None

    def load_kernel(
        self,
        kernel_elf: bytes,
        *,
        bundle: bytes | None = None,
        bootargs: str | None = None,
    ) -> None:
        entry = load_elf32(self.state.ram, self.ram_base, kernel_elf)
        initrd = None
        if bundle is not None:
            initrd_pa = self.ram_base + 0x01000000  # +16 MiB
            off = initrd_pa - self.ram_base
            self.state.ram[off:off + len(bundle)] = bundle
            initrd = (initrd_pa, initrd_pa + len(bundle))
        dtb = build_fdt(
            ram_base=self.ram_base,
            ram_size=len(self.state.ram),
            initrd=initrd,
            bootargs=bootargs,
        )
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
        a0, a1, a2 = s.regs[10], s.regs[11], s.regs[12]
        err, val = 0, 0
        if eid == 0x00:  # Legacy SET_TIMER
            self.stimecmp = a0 | (a1 << 32)
            s.csrs[CSR_SIP] = s.csrs.get(CSR_SIP, 0) & ~IRQ_STIP
        elif eid == 0x01:  # Legacy CONSOLE_PUTCHAR
            self.bus.emit_console_byte(a0)
        elif eid == 0x02:  # Legacy CONSOLE_GETCHAR
            err = self.bus.uart_rx.pop(0) if self.bus.uart_rx else MASK
        elif eid == 0x03:  # Legacy CLEAR_IPI
            s.csrs[CSR_SIP] = s.csrs.get(CSR_SIP, 0) & ~IRQ_SSIP
        elif eid == 0x04:  # Legacy SEND_IPI
            s.csrs[CSR_SIP] = s.csrs.get(CSR_SIP, 0) | IRQ_SSIP
        elif eid in (0x05, 0x06, 0x07):  # Legacy REMOTE_FENCE_I / SFENCE_VMA
            s.flush_tlb()
            s.code_epoch += 1
        elif eid == 0x08:  # Legacy SHUTDOWN
            self.halted = (0, 0)
        elif eid == 0x10:  # BASE
            if fid == 0:
                val = 0x02000000
            elif fid == 1:
                val = 1  # OpenSBI impl ID
            elif fid == 2:
                val = 0x00010006
            elif fid == 3:
                supported = (
                    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
                    0x10, 0x54494D45, 0x735049, 0x52464E43, 0x48534D, 0x53525354, 0x4442434E,
                )
                val = 1 if a0 in supported else 0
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
        elif eid == 0x48534D:  # HSM
            if fid == 2 and a0 == 0:
                val = 0  # SBI_HSM_STATE_STARTED
            else:
                err = (-3) & MASK  # SBI_ERR_INVALID_PARAM (single hart)
        elif eid == 0x53525354 and fid == 0:  # SRST
            self.halted = (a0, a1)
        elif eid == 0x4442434E:  # DBCN (Debug Console)
            if fid == 0:  # write(num_bytes=a0, base_lo=a1, base_hi=a2)
                off = a1 - self.ram_base
                if a2 == 0 and 0 <= off and off + a0 <= len(s.ram):
                    for b in s.ram[off:off + a0]:
                        self.bus.emit_console_byte(b)
                    val = a0
                else:
                    err = (-3) & MASK
            elif fid == 1:  # read(num_bytes=a0, base_lo=a1, base_hi=a2)
                off = a1 - self.ram_base
                if a2 == 0 and 0 <= off and off + a0 <= len(s.ram):
                    n = min(a0, len(self.bus.uart_rx))
                    if n:
                        s.ram[off:off + n] = self.bus.uart_rx[:n]
                        del self.bus.uart_rx[:n]
                    val = n
                else:
                    err = (-3) & MASK
            elif fid == 2:  # write_byte(byte=a0)
                self.bus.emit_console_byte(a0)
            else:
                err = (-2) & MASK
        else:
            err = (-2) & MASK  # SBI_ERR_NOT_SUPPORTED
        s.regs[10] = err & MASK
        if eid >= 0x10:
            s.regs[11] = val & MASK
        s.pc = (s.pc + 4) & MASK
        s.retired += 1
        s.time_ticks += 1

    def _check_interrupts(self) -> bool:
        s = self.state
        sip = s.csrs.get(CSR_SIP, 0)
        if s.time_ticks >= self.stimecmp:
            sip |= IRQ_STIP
        if self.bus.s_ext_irq_pending():
            sip |= IRQ_SEIP
        else:
            sip &= ~IRQ_SEIP
        s.csrs[CSR_SIP] = sip
        pending = sip & s.csrs.get(CSR_SIE, 0)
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
                if ex.op == "wfi" and self.state.time_ticks < self.stimecmp < (1 << 64) - 1:
                    self.state.time_ticks = self.stimecmp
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
    parser.add_argument("--initrd", type=Path, help="optional initrd / Dross boot bundle")
    parser.add_argument("--bootargs", default=None, help="optional FDT chosen/bootargs command line")
    parser.add_argument("--backend", choices=["reference", "native", "blocks", "tm5"], default="blocks")
    parser.add_argument("--qemu", type=Path, default=None, help="path to qemu-system-tm5 for real C execution")
    parser.add_argument("--ram-mb", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=2_000_000)
    parser.add_argument("--stop-on", default=None, help="stop once this UART substring appears")
    parser.add_argument("--uart-in", default=None, help="optional initial bytes queued on UART RX")
    args = parser.parse_args()

    backend = "blocks" if args.backend == "tm5" else args.backend
    qemu_path = args.qemu
    if args.backend == "tm5" and qemu_path is None:
        cand = Path(os.environ.get("QEMU_TM5", str(Path(__file__).resolve().parents[1] / "qemu/build/qemu-system-tm5")))
        if not cand.exists():
            parser.error(f"default qemu-system-tm5 not found at {cand}; pass --qemu")
        qemu_path = cand

    def emit(b: int) -> None:
        sys.stdout.buffer.write(bytes([b]))
        sys.stdout.buffer.flush()

    m = RV32Machine(
        ram_size=args.ram_mb << 20,
        backend=backend,
        qemu_path=qemu_path,
        on_uart_byte=emit,
    )
    if args.uart_in:
        m.bus.uart_rx.extend(args.uart_in.encode())
    try:
        m.load_kernel(
            args.kernel.read_bytes(),
            bundle=args.initrd.read_bytes() if args.initrd else None,
            bootargs=args.bootargs,
        )
        reason = m.run(max_steps=args.max_steps, stop_on_uart=args.stop_on.encode() if args.stop_on else None)
        print(f"\n[rv32_cms] stop={reason} retired={m.state.retired} pc={m.state.pc:#x} "
              f"satp={m.state.satp():#x} sbi={m.sbi_calls} traps={m.traps_taken}", file=sys.stderr)
        if m.bt is not None:
            print(f"[rv32_cms] tcache hits={m.bt.hits} misses={m.bt.misses} "
                  f"blocks={m.bt.blocks_executed} rollbacks={m.bt.rollbacks} "
                  f"single={m.bt.single_steps} native_bundles={m.bt.native_bundles}", file=sys.stderr)
    finally:
        m.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
