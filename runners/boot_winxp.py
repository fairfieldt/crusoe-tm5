#!/usr/bin/env python3
"""Boot the Windows XP installer ISO on vaio-c1msx (qemu-system-i386 or qemu-system-tm5).

Uses QMP over a Unix socket to capture VGA screendumps and inject F1 (i386)
and F7 (Standard PC non-ACPI HAL at Windows Setup's "Press F6..." banner).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time


class QMP:
    def __init__(self, sock_path: Path, timeout: float = 15.0) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(5.0)
        deadline = time.monotonic() + timeout
        while True:
            try:
                self.sock.connect(str(sock_path))
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        self._buf = b""
        self._recv_line()  # greeting
        self.cmd("qmp_capabilities")

    def _recv_line(self) -> dict:
        while b"\n" not in self._buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise EOFError("QMP closed")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return json.loads(line.decode("utf-8", "replace"))

    def cmd(self, execute: str, arguments: dict | None = None) -> dict:
        payload: dict = {"execute": execute}
        if arguments:
            payload["arguments"] = arguments
        self.sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        while True:
            msg = self._recv_line()
            if "event" in msg:
                continue
            return msg

    def send_key(self, key: str) -> None:
        resp = self.cmd("send-key", {"keys": [{"type": "qcode", "data": key}]})
        if "error" in resp:
            print(f"QMP send-key {key} error: {resp}", flush=True)

    def screendump(self, out_ppm: Path) -> bool:
        resp = self.cmd("screendump", {"filename": str(out_ppm)})
        return "return" in resp and out_ppm.exists()

    def vga_text_i386(self, tmp_bin: Path) -> str:
        resp = self.cmd("pmemsave", {"val": 0xB8000, "size": 4000, "filename": str(tmp_bin)})
        if "return" not in resp or not tmp_bin.exists():
            return ""
        raw = tmp_bin.read_bytes()
        lines = []
        for row in range(25):
            chars = []
            for col in range(80):
                idx = (row * 80 + col) * 2
                ch = raw[idx] if idx < len(raw) else 32
                chars.append(chr(ch) if 32 <= ch < 127 else " ")
            lines.append("".join(chars).rstrip())
        return "\n".join(lines)

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def ppm_stats(ppm_path: Path) -> tuple[int, int, float, float, str]:
    """Return (w, h, blue_ratio, nonblack_ratio, sha256_prefix) for a P6 PPM."""
    data = ppm_path.read_bytes()
    if not data.startswith(b"P6"):
        return 0, 0, 0.0, 0.0, ""
    i = 2
    tokens = []
    while len(tokens) < 3 and i < len(data):
        while i < len(data) and data[i] in b" \t\r\n":
            i += 1
        if i < len(data) and data[i] == ord("#"):
            while i < len(data) and data[i] != ord("\n"):
                i += 1
            continue
        start = i
        while i < len(data) and data[i] not in b" \t\r\n":
            i += 1
        tokens.append(int(data[start:i]))
    i += 1  # single whitespace byte after maxval
    w, h, _ = tokens
    pixels = data[i:]
    step = max(1, (w * h) // 4000)
    total = 0
    blue = 0
    nonblack = 0
    for p in range(0, min(len(pixels), w * h * 3) - 2, step * 3):
        r, g, b = pixels[p], pixels[p + 1], pixels[p + 2]
        total += 1
        if r > 8 or g > 8 or b > 8:
            nonblack += 1
        if r < 20 and g < 20 and b > 120:
            blue += 1
    digest = hashlib.sha256(pixels).hexdigest()[:12]
    return w, h, (blue / total if total else 0.0), (nonblack / total if total else 0.0), digest


def load_vga_font(vgabios_path: Path) -> dict[bytes, str]:
    if not vgabios_path.exists():
        return {}
    rom = vgabios_path.read_bytes()
    pat_a = bytes([0x00, 0x00, 0x10, 0x38, 0x6c, 0xc6, 0xc6, 0xfe,
                   0xc6, 0xc6, 0xc6, 0xc6, 0x00, 0x00, 0x00, 0x00])
    pos = rom.find(pat_a)
    if pos < 0x41 * 16:
        return {}
    font_off = pos - 0x41 * 16
    glyphs: dict[bytes, str] = {}
    for ch in range(32, 127):
        glyphs[rom[font_off + ch * 16 : font_off + (ch + 1) * 16]] = chr(ch)
    return glyphs


def decode_vga_text_ppm(ppm_path: Path, glyphs: dict[bytes, str]) -> str:
    if not glyphs:
        return ""
    data = ppm_path.read_bytes()
    if not data.startswith(b"P6"):
        return ""
    i = 2
    tokens = []
    while len(tokens) < 3 and i < len(data):
        while i < len(data) and data[i] in b" \t\r\n":
            i += 1
        if i < len(data) and data[i] == ord("#"):
            while i < len(data) and data[i] != ord("\n"):
                i += 1
            continue
        start = i
        while i < len(data) and data[i] not in b" \t\r\n":
            i += 1
        tokens.append(int(data[start:i]))
    i += 1
    w, h, _ = tokens
    if w != 720 or h != 400 or len(data) - i < w * h * 3:
        return ""
    pix = data[i:]
    lines = []
    for row in range(25):
        chars = []
        y0 = row * 16
        for col in range(80):
            x0 = col * 9
            counts: dict[tuple[int, int, int], int] = {}
            for dy in range(16):
                row_off = ((y0 + dy) * w + x0) * 3
                for dx in range(8):
                    p = row_off + dx * 3
                    c = (pix[p], pix[p + 1], pix[p + 2])
                    counts[c] = counts.get(c, 0) + 1
            if len(counts) == 1:
                chars.append(" ")
                continue
            bg = max(counts, key=counts.get)
            bits = bytearray(16)
            for dy in range(16):
                row_off = ((y0 + dy) * w + x0) * 3
                b = 0
                for dx in range(8):
                    p = row_off + dx * 3
                    if (pix[p], pix[p + 1], pix[p + 2]) != bg:
                        b |= 0x80 >> dx
                bits[dy] = b
            ch = glyphs.get(bytes(bits))
            if ch is None:
                ch = glyphs.get(bytes(x ^ 0xff for x in bits), " ")
            chars.append(ch)
        lines.append("".join(chars).rstrip())
    return "\n".join(lines)


def save_png(ppm_path: Path, png_path: Path) -> None:
    if shutil.which("sips"):
        subprocess.run(
            ["sips", "-s", "format", "png", str(ppm_path), "--out", str(png_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    if not png_path.exists():
        shutil.copy2(ppm_path, png_path.with_suffix(".ppm"))


def ocr_image(ocr_bin: Path | None, img_path: Path) -> str:
    if not ocr_bin or not ocr_bin.exists() or not img_path.exists():
        return ""
    res = subprocess.run(
        [str(ocr_bin), str(img_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else ""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("qemu", type=Path)
    p.add_argument("--arch", choices=("i386", "tm5"), required=True)
    p.add_argument("--evidence", type=Path, default=os.getenv("VAIO_CMS_EVIDENCE"),
                   required="VAIO_CMS_EVIDENCE" not in os.environ)
    p.add_argument("--iso", type=Path, required=True)
    p.add_argument("--hdd", type=Path, help="Optional raw HDD path (default: temporary 2 GiB sparse raw)")
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--cold-reset", action="store_true")
    p.add_argument("--load-mbr", type=Path)
    p.add_argument("--screenshots-dir", type=Path)
    p.add_argument("--no-f7", action="store_true", help="Do not send F7 Standard PC HAL key")
    p.add_argument("--no-reboot", action="store_true", help="Pass -no-reboot to QEMU")
    p.add_argument("--ocr-bin", type=Path, help="Optional Vision OCR binary for non-80x25 frames")
    p.add_argument("--install-phase1", action="store_true",
                   help="Automate Text-mode Setup onto --hdd and exit on reboot")
    p.add_argument("--boot-hdd", action="store_true",
                   help="Boot from --hdd (GUI Setup / installed XP; skips F7 and stops on reboot or timeout)")
    p.add_argument("--key-queue", type=Path,
                   help="Optional file to watch for newline-separated QMP keys to inject live")
    p.add_argument("--icount", type=str, default=None,
                   help="Optional QEMU -icount spec (e.g. shift=0,sleep=off) to pace PIT/RTC to bundles")
    p.add_argument("--save-snap", type=Path, default=None,
                   help="Auto-save full VM+HDD snapshot (<prefix>.mig + <prefix>.hdd) when --save-snap-on text appears")
    p.add_argument("--save-snap-on", type=str, default="collecting",
                   help="Lowercase OCR substring that triggers --save-snap (default: 'collecting')")
    p.add_argument("--load-snap", type=Path, default=None,
                   help="Resume from full VM+HDD snapshot (<prefix>.mig + <prefix>.hdd) in ~2s")
    args = p.parse_args()

    qemu = args.qemu.resolve()
    ev = args.evidence.resolve()
    iso = args.iso.resolve()
    if not iso.exists():
        raise SystemExit(f"ISO not found: {iso}")
    if args.screenshots_dir:
        args.screenshots_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=qemu.parent, prefix="winxp-") as td_s:
        td = Path(td_s)
        if args.hdd:
            hdd = args.hdd.resolve()
        else:
            hdd = td / "xp-hdd.raw"
            with hdd.open("wb") as f:
                f.truncate(2 << 30)  # 2 GiB sparse raw
        if args.load_snap:
            snap_hdd = Path(f"{args.load_snap}.hdd").resolve()
            snap_mig = Path(f"{args.load_snap}.mig").resolve()
            if not snap_hdd.exists() or not snap_mig.exists():
                raise SystemExit(f"Snapshot files not found: {snap_mig} / {snap_hdd}")
            if hdd.exists():
                hdd.unlink()
            subprocess.run(["cp", "-c", str(snap_hdd), str(hdd)], check=True)
        qmp_sock = Path(tempfile.gettempdir()) / f"wxp-{os.getpid()}.sock"
        qmp_sock.unlink(missing_ok=True)
        ppm = td / "screen.ppm"
        vga_bin = td / "vga.bin"
        qout = td / "qemu.stdout"
        qerr = td / "qemu.stderr"

        if args.arch == "i386":
            bios = ev / "transmeta-system-rom-20261213.bin"
            vga = qemu.parents[1] / "pc-bios" / "vgabios-stdvga.bin"
            cmd = [
                str(qemu), "-M", "vaio-c1msx,acpi=off,usb=off",
                "-cpu", "pentium3,model=4,family=5,stepping=3,vendor=GenuineTMx86,apic=off",
                "-accel", "tcg", "-nodefaults", "-display", "none", "-no-reboot",
                "-bios", str(bios), "-device", f"VGA,addr=0xc,romfile={vga}",
                "-drive", f"file={hdd},format=raw,if=ide,index=0",
                "-drive", f"file={iso},media=cdrom,if=ide,index=2,readonly=on",
                "-qmp", f"unix:{qmp_sock},server=on,wait=off",
            ]
        else:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tm5"))
            from tm5_sony import image
            bios = td / "sony.rom"
            bios.write_bytes(image(ev))
            mopt = "vaio-c1msx,send-f1=on,trace=off,strict=off,bundle-limit=0"
            if args.cold_reset:
                mopt += ",cold-reset=on"
            if args.load_mbr:
                mopt += f",load-mbr={args.load_mbr.resolve()}"
            cmd = [
                str(qemu), "-M", mopt,
                "-L", str(qemu.parents[1] / "pc-bios"), "-bios", str(bios),
                "-drive", f"file={hdd},format=raw,if=ide,index=0",
                "-drive", f"file={iso},media=cdrom,if=ide,index=2,readonly=on",
                "-accel", "tcg", "-nodefaults", "-display", "none",
                "-qmp", f"unix:{qmp_sock},server=on,wait=off",
            ]
            if args.no_reboot or args.install_phase1 or args.boot_hdd:
                cmd.append("-no-reboot")
            if args.icount:
                cmd.extend(["-icount", args.icount])
            if args.load_snap:
                cmd.extend(["-incoming", f"exec:cat {Path(f'{args.load_snap}.mig').resolve()}"])

        def do_save_snap(qmp_conn: QMP, prefix: Path, cur_dt: float) -> None:
            mig_p = Path(f"{prefix}.mig").resolve()
            hdd_p = Path(f"{prefix}.hdd").resolve()
            mig_p.parent.mkdir(parents=True, exist_ok=True)
            print(f"[{cur_dt:6.1f}s] SNAP: stopping VM for {prefix}...", flush=True)
            qmp_conn.cmd("stop")
            time.sleep(0.2)
            if hdd_p.exists():
                hdd_p.unlink()
            subprocess.run(["cp", "-c", str(hdd), str(hdd_p)], check=True)
            qmp_conn.cmd("migrate", {"uri": f"exec:cat > {mig_p}"})
            for _ in range(120):
                st = qmp_conn.cmd("query-migrate").get("return", {}).get("status")
                if st == "completed":
                    break
                if st in ("failed", "cancelled"):
                    raise RuntimeError(f"migrate failed: {st}")
                time.sleep(0.25)
            qmp_conn.cmd("cont")
            print(f"[{cur_dt:6.1f}s] SNAP: saved {mig_p} ({mig_p.stat().st_size >> 20} MiB) + {hdd_p}", flush=True)

        auto_snap_saved = False

        t0 = time.monotonic()
        deadline = t0 + args.timeout
        vga_glyphs = load_vga_font(qemu.parents[1] / "pc-bios" / "vgabios-stdvga.bin")
        sent_f1 = False
        sent_f1_tm5_count = 0
        sent_f7_count = 0
        last_digest = ""
        last_frame_at = 0.0
        last_text = ""
        shot_idx = 0
        reached_welcome = False
        blue_seen_at: float | None = None
        phase1_sent: set[str] = set()
        key_queue_offset = 0
        if args.key_queue:
            args.key_queue.parent.mkdir(parents=True, exist_ok=True)
            args.key_queue.write_text("")

        with qout.open("wb") as fout, qerr.open("wb") as ferr:
            with subprocess.Popen(cmd, cwd=td, stdout=fout, stderr=ferr) as proc:
                qmp = None
                try:
                    qmp = QMP(qmp_sock, timeout=20.0)
                    if args.load_snap:
                        for _ in range(120):
                            st = qmp.cmd("query-status").get("return", {}).get("status")
                            if st == "paused":
                                break
                            time.sleep(0.25)
                        qmp.cmd("cont")
                        print(f"[{time.monotonic() - t0:6.1f}s] SNAP: resumed from {args.load_snap}", flush=True)
                    while proc.poll() is None and time.monotonic() < deadline:
                        dt = time.monotonic() - t0
                        if args.arch == "i386":
                            txt = qmp.vga_text_i386(vga_bin)
                            if txt != last_text and txt.strip():
                                last_text = txt
                                non_empty = [l for l in txt.splitlines() if l.strip()]
                                summary = " | ".join(non_empty[:4])[:140]
                                print(f"[{dt:6.1f}s] VGA: {summary}", flush=True)
                                if not sent_f1 and ("Press <F1>" in txt or "F1 to resume" in txt):
                                    qmp.send_key("f1")
                                    sent_f1 = True
                                    print(f"[{dt:6.1f}s] Sent F1 (VGA text)", flush=True)
                                if not args.no_f7 and sent_f7_count < 3 and ("Press F6" in txt or "Windows Setup" in txt):
                                    qmp.send_key("f7")
                                    sent_f7_count += 1
                                    print(f"[{dt:6.1f}s] Sent F7 ({sent_f7_count})", flush=True)
                                if "Welcome to Setup" in txt:
                                    reached_welcome = True
                                    if qmp.screendump(ppm) and args.screenshots_dir:
                                        save_png(ppm, args.screenshots_dir / f"{args.arch}-welcome.png")
                                    print(f"[{dt:6.1f}s] REACHED: Welcome to Setup!", flush=True)
                                    break
                            if not sent_f1 and dt >= 3.0:
                                qmp.send_key("f1")
                                sent_f1 = True
                                print(f"[{dt:6.1f}s] Sent F1 (graphics POST)", flush=True)
                        if qmp.screendump(ppm):
                            w, h, blue, nonblk, digest = ppm_stats(ppm)
                            if digest != last_digest and nonblk > 0.001:
                                last_digest = digest
                                last_frame_at = dt
                                shot_idx += 1
                                print(f"[{dt:6.1f}s] FRAME #{shot_idx}: {w}x{h} blue={blue:.2f} nonblk={nonblk:.2f} sha={digest}", flush=True)
                                png_out = None
                                if args.screenshots_dir:
                                    png_out = args.screenshots_dir / f"{args.arch}-{shot_idx:03d}-{int(dt)}s.png"
                                    save_png(ppm, png_out)
                                txt = ""
                                if args.arch == "tm5" and w == 720 and h == 400:
                                    txt = decode_vga_text_ppm(ppm, vga_glyphs)
                                    non_empty = [l.strip() for l in txt.splitlines() if l.strip()]
                                    if non_empty:
                                        print(f"[{dt:6.1f}s] TM5 VGA: {' | '.join(non_empty[:6])[:160]}", flush=True)
                                elif args.arch == "tm5" and args.ocr_bin:
                                    ocr_target = png_out
                                    if ocr_target is None:
                                        ocr_target = td / "ocr.png"
                                        save_png(ppm, ocr_target)
                                    txt = ocr_image(args.ocr_bin, ocr_target)
                                    non_empty = [l.strip() for l in txt.splitlines() if l.strip()]
                                    if non_empty:
                                        print(f"[{dt:6.1f}s] TM5 OCR: {' | '.join(non_empty[:8])[:220]}", flush=True)
                                if txt and "Welcome to Setup" in txt:
                                    if not reached_welcome:
                                        reached_welcome = True
                                        if args.screenshots_dir:
                                            save_png(ppm, args.screenshots_dir / f"{args.arch}-welcome.png")
                                        print(f"[{dt:6.1f}s] REACHED: Welcome to Setup!", flush=True)
                                    if not args.install_phase1 and not args.boot_hdd:
                                        break
                                if args.install_phase1 and txt:
                                    low = txt.lower()
                                    if "welcome to setup" in low and "welcome" not in phase1_sent:
                                        phase1_sent.add("welcome")
                                        time.sleep(0.5)
                                        qmp.send_key("ret")
                                        print(f"[{dt:6.1f}s] PHASE1: Welcome -> Sent RET", flush=True)
                                    elif ("licensing agreement" in low or "i agree" in low) and "eula" not in phase1_sent:
                                        phase1_sent.add("eula")
                                        time.sleep(0.5)
                                        qmp.send_key("f8")
                                        print(f"[{dt:6.1f}s] PHASE1: EULA -> Sent F8", flush=True)
                                    elif ("unpartitioned space" in low or "enter=install" in low) and "part" not in phase1_sent:
                                        phase1_sent.add("part")
                                        time.sleep(0.5)
                                        qmp.send_key("ret")
                                        print(f"[{dt:6.1f}s] PHASE1: Partition -> Sent RET", flush=True)
                                    elif ("ntfs file system" in low and "quick" in low) and "format" not in phase1_sent:
                                        phase1_sent.add("format")
                                        time.sleep(0.5)
                                        qmp.send_key("ret")
                                        print(f"[{dt:6.1f}s] PHASE1: Format NTFS (Quick) -> Sent RET", flush=True)
                                    elif ("will reboot" in low or "restart your computer" in low) and "reboot" not in phase1_sent:
                                        phase1_sent.add("reboot")
                                        time.sleep(0.5)
                                        qmp.send_key("ret")
                                        print(f"[{dt:6.1f}s] PHASE1: Reboot prompt -> Sent RET", flush=True)
                                if args.save_snap and not auto_snap_saved and txt and args.save_snap_on.lower() in txt.lower():
                                    auto_snap_saved = True
                                    do_save_snap(qmp, args.save_snap, dt)
                            if args.key_queue and args.key_queue.exists():
                                raw_keys = args.key_queue.read_text()
                                if len(raw_keys) > key_queue_offset:
                                    chunk = raw_keys[key_queue_offset:]
                                    key_queue_offset = len(raw_keys)
                                    for line in chunk.splitlines():
                                        k = line.strip()
                                        if not k or k.startswith("#"):
                                            continue
                                        if k.startswith("sleep:"):
                                            time.sleep(float(k.split(":", 1)[1]))
                                        elif k.startswith("snap:"):
                                            do_save_snap(qmp, Path(k.split(":", 1)[1]), dt)
                                        elif k.startswith("text:"):
                                            for ch in k.split(":", 1)[1]:
                                                if ch == " ":
                                                    qmp.send_key("spc")
                                                elif ch == "-":
                                                    qmp.send_key("minus")
                                                elif ch.isupper():
                                                    qmp.cmd("send-key", {"keys": [
                                                        {"type": "qcode", "data": "shift"},
                                                        {"type": "qcode", "data": ch.lower()},
                                                    ]})
                                                elif ch.isalnum():
                                                    qmp.send_key(ch)
                                                time.sleep(0.15)
                                            print(f"[{dt:6.1f}s] KEYQUEUE: text ({len(k) - 5} chars)", flush=True)
                                        elif k.startswith("chord:"):
                                            parts = k.split(":", 1)[1].split("+")
                                            qmp.cmd("send-key", {"keys": [{"type": "qcode", "data": p} for p in parts]})
                                            print(f"[{dt:6.1f}s] KEYQUEUE: chord {parts}", flush=True)
                                        else:
                                            qmp.send_key(k)
                                            print(f"[{dt:6.1f}s] KEYQUEUE: {k}", flush=True)
                                        time.sleep(0.2)
                            if args.arch == "tm5" and w == 640 and h == 480 and blue < 0.05 and shot_idx >= 3 and sent_f1_tm5_count < 3 and (dt - last_frame_at) >= (3.0 if sent_f1_tm5_count == 0 else 8.0):
                                qmp.send_key("f1")
                                sent_f1_tm5_count += 1
                                last_frame_at = dt
                                print(f"[{dt:6.1f}s] POST prompt stalled -> Sent F1 ({sent_f1_tm5_count})", flush=True)
                            if args.arch == "tm5" and not args.no_f7 and not args.boot_hdd and blue > 0.35:
                                if blue_seen_at is None:
                                    blue_seen_at = dt
                                if sent_f7_count < 5 and (dt - blue_seen_at) < 20.0:
                                    qmp.send_key("f7")
                                    sent_f7_count += 1
                                    print(f"[{dt:6.1f}s] Blue setup screen detected -> Sent F7 ({sent_f7_count})", flush=True)
                        time.sleep(0.5 if args.arch == "i386" else 1.5)
                except Exception as exc:
                    print(f"QMP loop ended: {exc}", flush=True)
                finally:
                    if qmp:
                        qmp.close()
                    qmp_sock.unlink(missing_ok=True)
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()

        dt = time.monotonic() - t0
        print(f"{args.arch} done dt={dt:.2f}s rc={proc.returncode} welcome={reached_welcome} frames={shot_idx}")
        if qerr.exists() and qerr.stat().st_size:
            if args.screenshots_dir:
                shutil.copy2(qerr, args.screenshots_dir / "qemu.stderr")
            err_s = qerr.read_text(errors="replace")
            print("stderr:", err_s[-6000:] if len(err_s) > 6000 else err_s)


if __name__ == "__main__":
    main()
