#!/usr/bin/env python3
"""Emulator harness for the native (Stage-2, TM5800) Quadra 800 platform.

* `build_quadra_disk(...)`   bootable IDE master image for `qemu-system-tm5 -M vaio-c1msx`:
  MBR loader (optionally Bochs VBE 32bpp) + load table: Stage-2 descriptor (where the VAIO loader puts
  it: quadra_stage2_common.quadra_stage2_pkg_pa), boot
  config (0x10000: 64-byte Mac block + QCFG + QSYS), guest RAM (Q_GUEST_RAM_PA, zero-filled to
  the configured size), ROM (Q_GUEST_ROM_PA), zeroed VRAM (Q_GUEST_VRAM_PA).
* `run_quadra_native(...)`   boots it (snapshot-accelerated), optional .hda on IDE slave,
  optional QMP screendump; returns the parsed core report + "Q:CK" checkpoints.
* `run_quadra_python(...)`   same machine on the Python model (`quadra.py`, batch=1 lockstep).
* `differential(...)`        runs a small 68k program (guest RAM image + a synthetic ROM that only
  holds the reset vectors) on both and diffs registers + a RAM window.

CLI:  PYTHONPATH=tm5 python3 tm5/quadra_stage2_harness.py rom [--insns N] [--trace-every N]
      [--screendump out.png] [--python]    -- real-ROM run (default ROM path below; never commit it)
"""

from __future__ import annotations

import argparse
import re
import struct
import sys
import tempfile
from pathlib import Path

from cms_mod_loader import STAGE2_FLAG_TAKEOVER, build_stage2_descriptor
from m68k040_jit_audit import audit_cache
from m68k040_stage2 import M040_CODE_BASE
from m68k_stage2_bus import CFG_FLAG_NO_QEMU_EXIT, MAC_CONFIG_GUEST_ADDR
from m68k_stage2_cms import build_mac_config
from quadra_stage2_common import (
    Q_GUEST_RAM_MAX,
    Q_GUEST_RAM_PA,
    Q_GUEST_ROM_PA,
    Q_GUEST_ROM_SIZE,
    Q_GUEST_VRAM_PA,
    Q_GUEST_VRAM_SIZE,
    QCFG_ADDR,
    QCFG_F_FB,
    QCFG_F_QEMU_EXIT,
    QCFG_OFF,
    QDISK_IDE_SLAVE,
    QDISK_NONE,
    build_quadra_config,
    pram_addr32,
    quadra_stage2_pkg_pa,
)
from quadra_stage2_sys import QSYS_DEFAULT_RTC, build_quadra_sys_config
from test_m68k_stage2_cms import (
    DEFAULT_QEMU,
    build_m68k_loader_mbr,
    ensure_vaio_mbr_snapshot,
    ppm_to_png,
    qemu_machine_options,
    run_m68k_on_tm5,
)
from test_m68k040_stage2 import parse_040_report
from test_rv32_stage2_cms import LOAD_TABLE_GUEST_ADDR, STAGE2_DESC_GUEST_ADDR  # noqa: F401

DEFAULT_ROM = Path("~/.local/state/crusoe-tm5/roms/Quadra800-F1ACAD13.ROM").expanduser()
MACROM_ADDR = 0x40800000
NS_PER_INSN = 32
VBE_W, VBE_H = 800, 600

_BIN: dict[str, tuple[bytes, dict[str, int]]] = {}


def quadra_binary(*, with_io: bool = True, addr32: bool = False,
                  panel8: bool = False, s4_deadline_s: int = 0) -> tuple[bytes, dict[str, int]]:
    key = (("io" if with_io else "sys") + ("32" if addr32 else "") + ("p8" if panel8 else "")
           + (f"-s4d{s4_deadline_s}" if s4_deadline_s else ""))
    if key not in _BIN:
        from quadra_stage2_platform import build_quadra_stage2_binary

        raw, syms = build_quadra_stage2_binary(with_io=with_io, addr32=addr32, panel8=panel8,
                                               s4_deadline_s=s4_deadline_s)
        if len(raw) & 7:
            raw += bytes(8 - (len(raw) & 7))
        _BIN[key] = (raw, syms)
    return _BIN[key]


def build_quadra_boot_config(
    *,
    max_insns: int = 0,
    poll_every: int = 1000,
    qflags: int = QCFG_F_QEMU_EXIT,
    ram_size: int = Q_GUEST_RAM_MAX,
    disk_mode: int = QDISK_NONE,
    disk_blocks: int = 0,
    fb: tuple[int, int] | None = None,
    rtc_unix: int = QSYS_DEFAULT_RTC,
    trace_every: int = 0,
    dump: tuple[int, int] = (0, 0),
    mac_flags: int = 0,
    mac_screen: tuple[int, int] = (640, 480),
) -> bytes:
    mac = build_mac_config(mode=2, flags=mac_flags, max_insns=max_insns, vbl_every=poll_every)
    fbw, fbh = fb if fb else (0, 0)
    qcfg = build_quadra_config(
        flags=qflags | (QCFG_F_FB if fb else 0),
        ram_size=ram_size,
        ns_per_insn=NS_PER_INSN,
        disk_mode=disk_mode,
        disk_blocks=disk_blocks,
        fb_phys=0xE0000000 if fb else 0,  # patched by the MBR with the real BAR0
        fb_stride=fbw * 4,
        fb_width=fbw,
        fb_height=fbh,
        mac_width=mac_screen[0],
        mac_height=mac_screen[1],
    )
    qsys = build_quadra_sys_config(rtc_unix=rtc_unix, trace_every=trace_every,
                                   dump_addr=dump[0], dump_len=dump[1])
    return mac + qcfg + qsys


def build_quadra_disk(
    *,
    stage2_code: bytes,
    config_bytes: bytes,
    ram_init: bytes = b"",
    ram_size: int = Q_GUEST_RAM_MAX,
    rom_bytes: bytes = b"",
    vbe: tuple[int, int] | None = None,
    zero_fill: bool = True,
    extra: tuple[tuple[int, bytes], ...] = (),
) -> bytes:
    """`zero_fill=False` skips the loader's (slow, ~1 s/MiB under TCG) zeroing of guest RAM beyond
    `ram_init` and of VRAM: in the emulator that memory is still zero from power-on."""
    desc = build_stage2_descriptor(stage2_code, dest_cms_addr=M040_CODE_BASE, entry_offset=0,
                                   flags=STAGE2_FLAG_TAKEOVER)
    if vbe:
        mbr = bytearray(build_m68k_loader_mbr(vga_mode=2, vbe_width=vbe[0], vbe_height=vbe[1]))
        # the m68k loader stores the VGA BAR0 into the Mac block's fb_phys; point it at QCFG's
        old = b"\xA3" + struct.pack("<I", MAC_CONFIG_GUEST_ADDR + 0x30)
        i = bytes(mbr).find(old)
        assert i >= 0
        mbr[i + 1:i + 5] = struct.pack("<I", QCFG_ADDR + QCFG_OFF["fb_phys"])
        mbr = bytes(mbr)
    else:
        mbr = build_m68k_loader_mbr()
    # the descriptor goes where vaio_warm_loader.c puts it on the VAIO (0x20000 below the VGA hole if it fits)
    pkg_pa = quadra_stage2_pkg_pa(len(desc), len(config_bytes), len(rom_bytes) or Q_GUEST_ROM_SIZE)
    old = b"\xB8" + struct.pack("<I", STAGE2_DESC_GUEST_ADDR)     # (mov eax, descriptor)
    assert bytes(mbr).count(old) == 1
    mbr = bytes(mbr).replace(old, b"\xB8" + struct.pack("<I", pkg_pa))
    table = bytearray(512)
    payload = bytearray()
    entries: list[tuple[int, int, int, int]] = []
    lba = 2

    def add(data: bytes, dst: int, zero: int = 0) -> None:
        nonlocal lba
        padded = data + bytes(-len(data) % 512)
        entries.append((lba, len(padded) // 512, dst, zero))
        payload.extend(padded)
        lba += len(padded) // 512

    add(desc, pkg_pa)
    add(config_bytes, MAC_CONFIG_GUEST_ADDR)
    ram = bytes(ram_init) or bytes(512)
    ram = ram + bytes(-len(ram) % 512)
    add(ram, Q_GUEST_RAM_PA, max(0, ram_size - len(ram)) if zero_fill else 0)
    if rom_bytes:
        used = len(rom_bytes.rstrip(b"\0")) or 1
        used = (used + 511) & ~511
        add(rom_bytes[:used], Q_GUEST_ROM_PA, len(rom_bytes) - used)
    for pa, data in extra:
        add(data, pa)
    if zero_fill:
        add(b"", Q_GUEST_VRAM_PA, Q_GUEST_VRAM_SIZE)
    assert len(entries) <= 31
    for k, e in enumerate(entries):
        struct.pack_into("<4I", table, 16 * k, *e)
    disk = mbr + bytes(table) + bytes(payload)
    return disk + bytes(max(0, (2 << 20) - len(disk)))


_CK_RE = re.compile(r"Q:CK ([0-9A-F]{8}) ([0-9A-F]{8}) ([0-9A-F]{8}) ([0-9A-F]{8}) ([0-9A-F]{8}) "
                    r"([0-9A-F]{8}) ([0-9A-F]{8})", re.I)


def parse_checkpoints(serial: str) -> list[tuple[int, ...]]:
    return [tuple(int(g, 16) for g in m.groups()) for m in _CK_RE.finditer(serial)]


def run_quadra_native(
    *,
    ram_init: bytes = b"",
    rom: bytes,
    max_insns: int,
    poll_every: int = 1000,
    trace_every: int = 0,
    dump: tuple[int, int] = (0, 0),
    rtc_unix: int = QSYS_DEFAULT_RTC,
    qflags: int = QCFG_F_QEMU_EXIT,
    hda: Path | None = None,
    screendump_png: Path | None = None,
    with_io: bool = True,
    timeout_s: float = 120.0,
    stream: bool = False,
    zero_fill: bool = False,
    qmp_callback=None,
    qmp_on_marker: bytes = b"M68K:GO",
    keep_ppm: Path | None = None,
    mac_screen: tuple[int, int] = (640, 480),
    addr32: bool = False,
    panel8: bool = False,
    extra: tuple[tuple[int, bytes], ...] = (),
    qemu_args: tuple[str, ...] = (),
) -> dict[str, object]:
    """`mac_screen` is QCFG mac_width x mac_height; a native panel size (quadra_panel) needs the
    patched ROM (quadra.patch_quadra_rom) and gets a VBE framebuffer of the same size (full-bleed).
    `addr32`: PRAM preset to 32-bit addressing, as vaio_quadra_boot builds it.  `panel8`: quadra_stage2_panel8."""
    import quadra_panel

    code, syms = quadra_binary(with_io=with_io, addr32=addr32, panel8=panel8)
    disk_mode = QDISK_IDE_SLAVE if hda else QDISK_NONE
    blocks = hda.stat().st_size // 512 if hda else 0
    vbe = mac_screen if quadra_panel.is_panel_size(*mac_screen) else (VBE_W, VBE_H)
    fb = vbe if screendump_png else None
    cfg = build_quadra_boot_config(max_insns=max_insns, poll_every=poll_every, qflags=qflags,
                                   disk_mode=disk_mode, disk_blocks=blocks, fb=fb, rtc_unix=rtc_unix,
                                   trace_every=trace_every, dump=dump, mac_screen=mac_screen,
                                   # keep the emulator alive after the report so QMP can screendump
                                   mac_flags=CFG_FLAG_NO_QEMU_EXIT if screendump_png else 0)
    disk = build_quadra_disk(stage2_code=code, config_bytes=cfg, ram_init=ram_init, rom_bytes=rom, vbe=fb,
                             zero_fill=zero_fill, extra=extra)
    from m68k_stage2_cms import build_m68k_stage2_binary

    snap = ensure_vaio_mbr_snapshot(stage2_code=build_m68k_stage2_binary()[0])
    with tempfile.TemporaryDirectory(prefix="quadra-s2-") as td:
        ppm = Path(td) / "screen.ppm" if screendump_png else None
        mem = Path(td) / "code.bin" if "code-dump" in qemu_machine_options(DEFAULT_QEMU) else None
        res = run_m68k_on_tm5(disk_bytes=disk, load_mbr=snap, slave_disk_path=hda, stop_marker=b"M68K:END",
                              screendump_ppm=ppm, timeout_s=timeout_s, stream_serial=stream, code_dump=mem,
                              qemu_args=qemu_args,
                              qmp_callback=qmp_callback, qmp_on_marker=qmp_on_marker if qmp_callback else None)
        if ppm is not None and res.get("screendump_ok") and ppm.exists():
            ppm_to_png(ppm, screendump_png)
            if keep_ppm is not None:
                Path(keep_ppm).write_bytes(ppm.read_bytes())
        if mem is not None and mem.exists() and "jm_ss4" in syms:       # what the JIT emitted
            m = re.search(r"HOT=([0-9A-F]{8}) COLD=([0-9A-F]{8})", str(res["serial"]))
            kw = {"hot": int(m.group(1), 16), "cold": int(m.group(2), 16)} if m else {}
            _n, loads, bad = audit_cache(mem.read_bytes(), syms, **kw)
            res["jit_audit"] = loads, bad
    serial = str(res["serial"])
    res["report"] = parse_040_report(serial)
    res["checkpoints"] = parse_checkpoints(serial)
    return res


def compare_checkpoints(native: list[tuple[int, ...]], python: list[tuple[int, ...]],
                        max_insns: int) -> tuple[int, object]:
    """-> (number of matching checkpoints, first mismatch (python, native) or None).
    The native core reports at max_insns instead of printing a last checkpoint."""
    ncks = {c[0]: c for c in native}
    good = 0
    for c in python:
        if c[0] >= max_insns:
            break
        want = tuple(x & 0xFFFFFFFF for x in c)
        if ncks.get(c[0]) != want:
            return good, (want, ncks.get(c[0]))
        good += 1
    return good, None


def qmp_send(sock_path: Path, cmds: list[dict[str, object]], delay_s: float = 0.15) -> list[dict[str, object]]:
    """Run QMP commands (e.g. send-key / input-send-event) against a running emulator."""
    import time

    from test_m68k_stage2_cms import _qmp_cmd, _qmp_connect

    for _ in range(50):
        try:
            s, f = _qmp_connect(sock_path)
            break
        except OSError:
            time.sleep(0.1)
    else:
        return []
    out = []
    try:
        for c in cmds:
            out.append(_qmp_cmd(f, c))
            time.sleep(delay_s)
    finally:
        f.close()
        s.close()
    return out


def make_test_rom(entry: int, sp: int) -> bytes:
    """1 MiB ROM holding only the reset vectors (SP, PC = MACROM_ADDR + [4])."""
    rom = bytearray(1 << 20)
    struct.pack_into(">II", rom, 0, sp, (entry - MACROM_ADDR) & 0xFFFFFFFF)
    return bytes(rom)


def run_quadra_python(
    *,
    ram_init: bytes = b"",
    rom: bytes,
    max_insns: int,
    trace_every: int = 0,
    dump: tuple[int, int] = (0, 0),
    rtc_unix: int = QSYS_DEFAULT_RTC,
    ram_mb: int = Q_GUEST_RAM_MAX >> 20,
    screen: tuple[int, int] = (640, 480),
    addr32: bool = False,
) -> dict[str, object]:
    import quadra

    bus = quadra.QuadraBus(rom, ram_mb=ram_mb, ns_per_insn=NS_PER_INSN, rtc_time=rtc_unix,
                           width=screen[0], height=screen[1], pram=pram_addr32() if addr32 else None)
    if ram_init:
        # keep the reset-vector words QuadraBus wrote at 0..7
        bus.ram[8:len(ram_init)] = ram_init[8:]
    state = quadra._make_state(bus)
    cks: list[tuple[int, ...]] = []
    reason = "max_insns"
    if trace_every:
        while state.retired < max_insns:
            n = min(trace_every - state.retired % trace_every, max_insns - state.retired)
            r = quadra.run(state, bus, n, batch=1)
            reason = r.reason
            if r.reason != "max_insns":
                break
            if state.retired % trace_every == 0:
                cks.append((state.retired, state.pc, state.sr, state.d[0], state.d[1], state.a[7],
                            bus.glue.pending_level))
    else:
        reason = quadra.run(state, bus, max_insns, batch=1).reason
    return {
        "d": list(state.d), "a": list(state.a), "pc": state.pc, "sr": state.sr, "ret": state.retired,
        "reason": reason, "mem": bytes(bus.ram[dump[0]:dump[0] + dump[1]]) if dump[1] else b"",
        "vbr": getattr(state, "vbr", 0), "checkpoints": cks, "bus": bus, "state": state,
    }


def differential(ram_init: bytes, *, entry: int, sp: int, max_insns: int, dump: tuple[int, int],
                 poll_every: int = 1000, rtc_unix: int = QSYS_DEFAULT_RTC, with_io: bool = False,
                 timeout_s: float = 120.0,
                 addr32: bool = False) -> tuple[dict[str, object], dict[str, object], list[str]]:
    """Run the same program natively and on quadra.py; return (native, python, diffs)."""
    rom = make_test_rom(entry, sp)
    py = run_quadra_python(ram_init=ram_init, rom=rom, max_insns=max_insns, dump=dump, rtc_unix=rtc_unix,
                           addr32=addr32)
    nat = run_quadra_native(ram_init=ram_init, rom=rom, max_insns=max_insns, poll_every=poll_every,
                            dump=dump, rtc_unix=rtc_unix, with_io=with_io, timeout_s=timeout_s,
                            addr32=addr32)
    rep = nat["report"]
    diffs: list[str] = []
    if rep is None:
        diffs.append("native: no report\n" + str(nat["serial"])[-3000:])
        return nat, py, diffs
    for k in ("pc", "sr", "ret"):
        if rep[k] != py[k]:
            diffs.append(f"{k}: native={rep[k]:08x} python={py[k]:08x}")
    for nm in ("d", "a"):
        for i in range(8):
            if rep[nm][i] != py[nm][i] & 0xFFFFFFFF:
                diffs.append(f"{nm.upper()}{i}: native={rep[nm][i]:08x} python={py[nm][i]:08x}")
    if rep["mem"] != py["mem"]:
        nm_, pm = rep["mem"], py["mem"]
        for off in range(0, max(len(nm_), len(pm)), 4):
            x, y = nm_[off:off + 4], pm[off:off + 4]
            if x != y:
                diffs.append(f"mem[{dump[0] + off:#x}]: native={x.hex()} python={y.hex()}")
    return nat, py, diffs


def _main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rom"])
    ap.add_argument("--rom", default=str(DEFAULT_ROM))
    ap.add_argument("--insns", type=int, default=5_000_000)
    ap.add_argument("--trace-every", type=int, default=0)
    ap.add_argument("--poll-every", type=int, default=1000)
    ap.add_argument("--hda", default=None)
    ap.add_argument("--screendump", default=None)
    ap.add_argument("--python", action="store_true", help="also run quadra.py and compare checkpoints")
    ap.add_argument("--sys-only", action="store_true")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--addr32", action="store_true", help="PRAM preset to 32-bit addressing (vaio_quadra_boot's default)")
    ap.add_argument("--screen", default="640x480",
                    help="Mac screen WxH; a native panel size (1280x600) patches the ROM like vaio_quadra_boot")
    args = ap.parse_args()
    import quadra

    screen = tuple(int(x) for x in args.screen.lower().split("x"))
    rom = quadra.patch_quadra_rom(Path(args.rom).expanduser().read_bytes(), width=screen[0], height=screen[1])
    nat = run_quadra_native(rom=rom, max_insns=args.insns, poll_every=args.poll_every,
                            trace_every=args.trace_every, hda=Path(args.hda) if args.hda else None,
                            screendump_png=Path(args.screendump) if args.screendump else None,
                            with_io=not args.sys_only, timeout_s=args.timeout, stream=True,
                            mac_screen=screen, addr32=args.addr32)
    print(f"\nnative: stopped={nat['stopped']} elapsed={nat['elapsed_s']:.1f}s report={nat['report'] and hex(nat['report']['pc'])}")
    loads, bad = nat.get("jit_audit", (0, []))  # type: ignore[misc]
    if loads:
        print(f"translated code: {loads} sub-word loads, {len(bad)} with unmasked uses", *bad[:20], sep="\n  ")
    if nat["stopped"] == "EXIT" or nat.get("returncode"):
        # qemu exited on its own: show why (TM5 `finish()` reasons etc. go to stderr)
        print(f"qemu returncode={nat.get('returncode')} stderr:\n{str(nat.get('stderr', ''))[-4000:]}")
    if args.python and args.trace_every:
        py = run_quadra_python(rom=rom, max_insns=args.insns, trace_every=args.trace_every, screen=screen,
                               addr32=args.addr32)
        good, bad = compare_checkpoints(nat["checkpoints"], py["checkpoints"], args.insns)
        print(f"python: reason={py['reason']} pc={py['pc']:#x}; {good} checkpoints match; first mismatch: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(_main())
