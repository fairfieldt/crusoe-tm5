#!/usr/bin/env python3
"""Lockstep trace comparer: QEMU `-M q800` vs the Python Quadra 800 model.

QEMU is run deterministically with
    -icount shift=5,sleep=off -accel tcg,one-insn-per-tb=on -d exec,nochain
so every executed instruction produces one `Trace` line carrying its PC; the
log is streamed through a FIFO while our model is stepped one instruction at a
time (`quadra.run(..., trace=cb)`), so the first divergence is found without
storing either trace.

Phase 1 (always): compare PCs, report the first divergent instruction index N
               with the last few PCs of both sides.
Phase 2 (--regs): re-run both from reset with QEMU `-d exec,cpu` and compare
               D0-D7/A0-A7/SR/PC before every instruction in [N-window, N],
               reporting the first instruction whose *state* differs (usually
               the real culprit, earlier than the PC divergence).

Example:
  PYTHONPATH=tm5 python3 tm5/quadra_trace.py --insns 3000000 --regs
  PYTHONPATH=tm5 python3 tm5/quadra_trace.py --disk ~/.local/state/crusoe-tm5/m68k040-disks/sys753-retail.hda
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import quadra

DEFAULT_ROM = "~/.local/state/crusoe-tm5/roms/Quadra800-F1ACAD13.ROM"
DEFAULT_RTC = 1704067200  # 2024-01-01T00:00:00Z
TRACE_RE = re.compile(rb"^Trace \d+: 0x[0-9a-f]+ \[[0-9a-f]+/([0-9a-f]+)/")
REG_RE = re.compile(rb"([DA][0-7]) = ([0-9a-f]{8})")
PCSR_RE = re.compile(rb"PC = ([0-9a-f]{8})\s+SR = ([0-9a-f]{4})")


class Divergence(Exception):
    pass


def qemu_cmd(rom: str, disk: str | None, logpath: str, *, cpu: bool, ns_shift: int, rtc: int,
             mode: str, ram_mb: int, extra: list[str]) -> list[str]:
    rtc_iso = _dt.datetime.fromtimestamp(rtc, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    cmd = ["qemu-system-m68k", "-M", "q800", "-m", str(ram_mb), "-bios", str(Path(rom).expanduser()),
           "-display", "none", "-g", mode, "-icount", f"shift={ns_shift},sleep=off",
           "-accel", "tcg,one-insn-per-tb=on", "-d", "exec,cpu,nochain" if cpu else "exec,nochain",
           "-D", logpath, "-rtc", f"base={rtc_iso}", "-audiodev", "none,id=snd0",
           "-machine", "audiodev=snd0", "-serial", "none", "-monitor", "none"]
    if disk:
        cmd += ["-drive", f"file={Path(disk).expanduser()},format=raw,if=none,id=hd0,snapshot=on",
                "-device", "scsi-hd,scsi-id=0,drive=hd0"]
    return cmd + extra


class QemuStream:
    """Spawn QEMU logging into a FIFO; iterate over per-instruction records."""

    def __init__(self, cmd_builder, *, cpu: bool):
        self.tmp = tempfile.mkdtemp(prefix="q800trace-")
        self.fifo = os.path.join(self.tmp, "log.fifo")
        os.mkfifo(self.fifo)
        self.cpu = cpu
        self.proc = subprocess.Popen(cmd_builder(self.fifo), stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        self.f = open(self.fifo, "rb", buffering=1 << 20)

    def close(self) -> None:
        try:
            self.proc.kill()
            self.proc.wait(timeout=5)
        except Exception:
            pass
        try:
            self.f.close()
        except Exception:
            pass
        try:
            os.unlink(self.fifo)
            os.rmdir(self.tmp)
        except OSError:
            pass

    def pcs(self):
        """Yield the PC of each executed instruction (exec log)."""
        for line in self.f:
            m = TRACE_RE.match(line)
            if m:
                yield int(m.group(1), 16) & 0xFFFFFFFF

    def records(self):
        """Yield (pc, regs dict) records from an exec,cpu log."""
        cur = None
        for line in self.f:
            if line.startswith(b"Trace "):
                if cur is not None:
                    yield cur
                m = TRACE_RE.match(line)
                cur = {"pc_tb": int(m.group(1), 16) & 0xFFFFFFFF} if m else {}
                continue
            if cur is None:
                continue
            for name, val in REG_RE.findall(line):
                cur[name.decode()] = int(val, 16)
            m = PCSR_RE.search(line)
            if m:
                cur["PC"] = int(m.group(1), 16)
                cur["SR"] = int(m.group(2), 16)
        if cur is not None:
            yield cur


def model(args):
    w, h, d = (int(x) for x in args.mode.split("x"))
    return quadra.create_quadra(args.rom, disk_path=args.disk, ram_mb=args.ram_mb, width=w, height=h,
                                depth=d, ns_per_insn=1 << args.shift, rtc_time=args.rtc)


def our_regs(st) -> dict:
    r = {f"D{i}": st.d[i] & 0xFFFFFFFF for i in range(8)}
    r.update({f"A{i}": st.a[i] & 0xFFFFFFFF for i in range(8)})
    r["PC"] = st.pc & 0xFFFFFFFF
    r["SR"] = st.sr & 0xFFFF
    return r


def phase1(args) -> int | None:
    builder = lambda log: qemu_cmd(args.rom, args.disk, log, cpu=False, ns_shift=args.shift, rtc=args.rtc,
                                   mode=args.mode, ram_mb=args.ram_mb, extra=args.qemu_arg)
    qs = QemuStream(builder, cpu=False)
    state, bus = model(args)
    it = qs.pcs()
    ours = collections.deque(maxlen=args.context)
    theirs = collections.deque(maxlen=args.context)
    idx = [0]
    raw = [0]          # raw QEMU record index
    prev_q = [None]
    replays: set[int] = set()

    def next_q():
        try:
            q = next(it)
        except StopIteration:
            raise Divergence("qemu-ended")
        raw[0] += 1
        return q

    def cb(st):
        i = idx[0]
        q = next_q()
        # QEMU logs a TB at entry, before the icount check; when the
        # budget (<= 0xFFFF insns, or the next timer deadline) runs out
        # the TB exits unexecuted and is logged again on re-entry.  Drop
        # such replays: a repeated PC that the model did not repeat.
        while q != st.pc and q == prev_q[0]:
            replays.add(raw[0] - 1)
            q = next_q()
        prev_q[0] = q
        ours.append(st.pc)
        theirs.append(q)
        if q != st.pc:
            raise Divergence(i)
        idx[0] = i + 1
        if args.progress and i and i % args.progress == 0:
            print(f"  ... {i:,} insns in lockstep (pc={st.pc:08x}, t={bus.clock.now_ns() / 1e9:.3f}s)",
                  file=sys.stderr)

    result = None
    try:
        res = quadra.run(state, bus, args.insns, trace=cb)
        print(f"no divergence in {idx[0]:,} instructions ({res.reason})")
    except Divergence as dv:
        if dv.args[0] == "qemu-ended":
            print(f"QEMU log ended after {idx[0]:,} instructions")
        else:
            n = dv.args[0]
            result = n
            print(f"FIRST PC DIVERGENCE at instruction #{n:,} (virtual t={bus.clock.now_ns()} ns)")
            print(f"{'idx':>12}  {'qemu':>8}  {'model':>8}")
            base = n - len(ours) + 1
            for k, (q, o) in enumerate(zip(theirs, ours)):
                mark = "  <==" if q != o else ""
                print(f"{base + k:>12}  {q:08x}  {o:08x}{mark}")
            print("model state:", " ".join(f"{k}={v:08x}" for k, v in our_regs(state).items()))
            print(f"glue ipl={bus.glue.pending_level} via1 ifr={bus.via1.ifr:02x} ier={bus.via1.ier:02x} "
                  f"via2 ifr={bus.via2.ifr:02x} ier={bus.via2.ier:02x}")
    finally:
        qs.close()
    if replays:
        print(f"({len(replays)} QEMU icount-budget TB replays skipped)")
    return result, replays


def phase2(args, n: int, replays: set[int]) -> None:
    start = max(0, n - args.window)
    print(f"phase 2: comparing registers for instructions [{start:,}, {n:,}] ...")
    builder = lambda log: qemu_cmd(args.rom, args.disk, log, cpu=True, ns_shift=args.shift, rtc=args.rtc,
                                   mode=args.mode, ram_mb=args.ram_mb, extra=args.qemu_arg)
    qs = QemuStream(builder, cpu=True)
    try:
        state, bus = model(args)
        if start:
            quadra.run(state, bus, start, trace=lambda st: None)
        # skip QEMU records before `start`
        recs = (r for k, r in enumerate(qs.records()) if k not in replays)
        for _ in range(start):
            next(recs)
        keys = [f"D{i}" for i in range(8)] + [f"A{i}" for i in range(8)] + ["PC", "SR"]
        idx = [start]
        hist = collections.deque(maxlen=8)

        def cb(st):
            q = next(recs)
            o = our_regs(st)
            diffs = [k for k in keys if k in q and q[k] != o[k]]
            hist.append((idx[0], o["PC"]))
            if diffs:
                print(f"FIRST STATE DIVERGENCE before instruction #{idx[0]:,} (pc qemu={q.get('PC', 0):08x} "
                      f"model={o['PC']:08x})")
                for k in keys:
                    if k in q:
                        mark = "  <==" if k in diffs else ""
                        print(f"   {k:>2}: qemu={q[k]:08x} model={o[k]:08x}{mark}")
                print("   previous model PCs:", " ".join(f"#{i}:{p:08x}" for i, p in hist))
                raise Divergence(idx[0])
            idx[0] += 1
            if idx[0] > n:
                raise Divergence(None)

        try:
            quadra.run(state, bus, n - start + 1, trace=cb)
            print("no register divergence in window")
        except Divergence as dv:
            if dv.args[0] is None:
                print("registers identical through the PC divergence (divergence is in the PC itself)")
    finally:
        qs.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rom", default=DEFAULT_ROM)
    ap.add_argument("--disk", default=None)
    ap.add_argument("--ram-mb", type=int, default=32)
    ap.add_argument("--mode", default="640x480x8")
    ap.add_argument("--insns", type=int, default=2_000_000)
    ap.add_argument("--shift", type=int, default=5, help="icount shift (ns/insn = 2**shift)")
    ap.add_argument("--rtc", type=int, default=DEFAULT_RTC, help="RTC base, unix seconds (both sides)")
    ap.add_argument("--context", type=int, default=24)
    ap.add_argument("--regs", action="store_true", help="phase 2: register comparison window")
    ap.add_argument("--window", type=int, default=5000)
    ap.add_argument("--progress", type=int, default=250_000)
    ap.add_argument("--qemu-arg", action="append", default=[], help="extra QEMU argument (repeatable)")
    args = ap.parse_args(argv)
    n, replays = phase1(args)
    if n is not None and args.regs:
        phase2(args, n, replays)
    return 0 if n is None else 1


if __name__ == "__main__":
    sys.exit(main())
