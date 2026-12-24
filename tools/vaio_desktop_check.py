#!/usr/bin/env python3
"""Desktop check on the VAIO: boot an RV32 Linux Fluxbox image, let X start by itself and watch that the desktop stays up.

    python3 tools/vaio_desktop_check.py IMAGE.elf OUTDIR [--camera CMD]

Run this before calling an RV32 Stage-2 or JIT change verified: X uses paths (Radeon ring DMA, mapped VRAM, signals during
FP code) that the simulator, the benchmarks and the stress test do not.

The image must have the watchdog armed (`vaio_warm_boot.py --wdt-min N`): Stage-2 then ends the run with an S4 power cycle
20 s before the watchdog, also if Linux has crashed (tm5/rv32_stage2_s4.py). An image without it is refused. A hang of the
processor below Linux still ends in the watchdog reset, and that one usually stops at the BIOS F1 prompt.

40 s after fluxbox starts, one xterm scrolls all the time and others open and close.

Passes if fluxbox runs, the guest keeps answering for --hold seconds after that, windows were opened and the VAIO is back
at netboot at the end. Look at the pictures as well: OUTDIR gets one every 15 s if --camera is given (`CMD FILE.jpg` takes one).
"""

from __future__ import annotations

import argparse
import re
import shlex
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HOST = "192.168.77.2"
# One session only: the guest's shell server does not take a second connection.
WATCH = b"""
while :; do read u r </proc/uptime; f=$(pidof fluxbox); echo "HB $u fluxbox=${f:-none}"; sleep 2; done &
cat /dev/kmsg &
export DISPLAY=:0 HOME=/root
until pidof fluxbox >/dev/null; do sleep 1; done; sleep 40
xterm -geometry 80x20+420+260 -e sh -c 'while :; do cat /proc/interrupts /proc/meminfo; ls -lR /usr/lib | head -400; done' &
n=0; while :; do
  n=$((n+1)); xsetroot -solid "#1b28$((30+n%60))"
  xterm -geometry 60x12+$((n*37%600))+$((n*23%300)) -e sh -c 'dmesg | tail -100; sleep 2' && echo "WINDOW $n"
done &
"""


def netboot_ready() -> bool:
    try:
        return b"cpuid_vendor" in urllib.request.urlopen(f"http://{HOST}:8099/status", timeout=2).read()
    except OSError:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--hold", type=float, default=60, help="seconds the guest must keep answering with fluxbox up")
    ap.add_argument("--limit", type=float, default=600, help="give up after this many seconds")
    ap.add_argument("--camera", type=shlex.split, help="command that takes a picture; gets the file name as last argument")
    args = ap.parse_args()

    image = args.image.read_bytes()
    if b"s4-deadline" not in image:
        sys.exit("refused: this image has no Stage-2 S4 deadline (build it with --wdt-min N); a freeze would end at F1")
    if not netboot_ready():
        sys.exit(f"refused: no netboot agent at {HOST}:8099")
    args.out.mkdir(parents=True)
    url = f"http://{HOST}:8099/stage-cycle?once=2&next=netboot&args=mode=stage1-install"
    urllib.request.urlopen(urllib.request.Request(url, data=image, method="POST"), timeout=60).read()
    t0 = time.monotonic()
    log = (args.out / "stream.log").open("wb")
    sock, buf, last, picture = None, b"", 0.0, 60.0
    first = newest = None  # uptime of the first and the latest heartbeat with fluxbox
    windows = 0
    back = False
    while (t := time.monotonic() - t0) < args.limit:
        if args.camera and t > picture:
            picture = t + 15
            subprocess.Popen([*args.camera, str(args.out / f"t{t:03.0f}.jpg")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if sock is None:
            time.sleep(1)
            if t > 60 and netboot_ready():
                back = True
                break
            try:
                sock = socket.create_connection((HOST, 2323), 2)
                sock.settimeout(1)
                if t > 60 and netboot_ready():  # netboot has a shell on the same port
                    back = True
                    break
                sock.sendall(WATCH)
                last = t
            except OSError:
                sock = None
            continue
        try:
            data = sock.recv(65536)
        except TimeoutError:
            data = None
        except OSError:
            data = b""
        if data:
            last = t
            log.write(data)
            log.flush()
            buf = (buf + data)[-4096:]
            for up in re.findall(rb"HB ([\d.]+) fluxbox=\d", buf):
                newest = float(up)
                first = first or newest
            windows = max([windows, *map(int, re.findall(rb"WINDOW (\d+)", buf))])
        elif data == b"" or t - last > 20:
            print(f"guest silent since +{last:.0f} s", flush=True)
            sock.close()
            sock = None
    held = (newest or 0) - (first or 0)
    print(f"fluxbox up: {first is not None}, guest answered for {held:.0f} s after that, {windows} windows opened, "
          f"back at netboot: {back}")
    return 0 if held >= args.hold and windows and back else 1


if __name__ == "__main__":
    raise SystemExit(main())
