#!/usr/bin/env python3
"""One-time installer & HTTP controller for the Sony VAIO PCG-C1MSX Linux netboot agent.

Subcommands:
  install            One-time drop of netboot.vmlinuz, netboot.initrd.gz, and updated
                     grub.cfg onto C:\\dross\\ while VAIO is in Windows XP, then clean
                     DrossRestart straight into netboot (XP stays untouched as recovery).
  status             Query GET http://192.168.77.2:8099/status.
  run ELF            POST ELF to /stage-cycle, wait for VAIO to cycle through Bank-0
                     back into netboot, and print GET /status.
  boot-xp            POST /boot-xp to reboot cleanly back into Windows XP.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

VAIO_IP = "192.168.77.2"
AGENT_URL = f"http://{VAIO_IP}:8099"
ROOT = Path(__file__).resolve().parents[1]
VMLINUZ_DEFAULT = ROOT / "build" / "netboot.vmlinuz"
INITRD_DEFAULT = ROOT / "build" / "netboot.initrd.gz"


def build_netboot_grub_cfg() -> str:
    """GRUB2 menu supporting netboot (default), one/two-pass kits, and Windows XP recovery."""
    return """\
set timeout=3
set default=netboot

set dross_kernel=kit.kernel
set dross_bundle=kit.bundle
load_env -f /dross/grubenv dross_once dross_args dross_watchdog dross_default dross_next dross_kernel dross_bundle dross_tried dross_xp_seen dross_vga

menuentry 'VAIO Netboot Agent (Linux 6.12 i586)' --id netboot {
    # Do NOT touch ALi M7101 00:11.0:CC here: vaio-agent captures Pre-WDT regCC first, then disarms it!
    linux /dross/netboot.vmlinuz console=tty0 panic=5
    initrd /dross/netboot.initrd.gz
}

menuentry 'Zero-Flash VLIW / RV32 Loader (once)' --id once {
    multiboot /dross/${dross_kernel} end=reset restart=cycle font=large ${dross_args}
    set gfxpayload=text
}

menuentry 'Windows XP' --id xp {
    setpci -d 10b9:7101 cc.l=0:020000ff
    ntldr /dross/xpldr
}

menuentry 'Windows XP, through its own boot menu' {
    setpci -d 10b9:7101 cc.l=0:020000ff
    ntldr /ntldr
}

if [ "${dross_once}" = "2" ]; then
    set dross_once=1
    save_env -f /dross/grubenv dross_once
    if [ -n "${dross_watchdog}" ]; then
        setpci -d 10b9:7101 cc.l=${dross_watchdog}:020000ff
    fi
    set default=once
    set timeout=0
elif [ "${dross_once}" = "1" ]; then
    set dross_once=0
    save_env -f /dross/grubenv dross_once
    if [ "${dross_args}" = "mode=vliw-hello" ]; then
        # When chained from once=2, run Pass 2 visual readback (emerald-green LCD);
        # when invoked standalone as once=1 with mode=vliw-hello, use dross_args as-is unless once_pass2=1.
        set dross_args="${dross_args}"
    fi
    if [ -n "${dross_watchdog}" ]; then
        setpci -d 10b9:7101 cc.l=${dross_watchdog}:020000ff
    fi
    set default=once
    set timeout=0
else
    if [ "${dross_next}" = "xp" ]; then
        set dross_next=
        save_env -f /dross/grubenv dross_next
        setpci -d 10b9:7101 cc.l=0:020000ff
        set default=xp
        set timeout=1
    elif [ "${dross_next}" = "netboot" ]; then
        set dross_next=
        save_env -f /dross/grubenv dross_next
        set default=netboot
        set timeout=1
    elif [ "${dross_default}" = "xp" ]; then
        setpci -d 10b9:7101 cc.l=0:020000ff
        set default=xp
        set timeout=2
    else
        set default=netboot
        set timeout=2
    fi
fi
"""


def build_netboot_grub_cfg_v2() -> str:
    """Clean GRUB2 menu:
      - dross_once=2: Pass 1 runs ${dross_args}, sets dross_once=9 -> Pass 2 runs mode=readback (30s emerald LCD) -> default
      - dross_once=1: Single pass runs ${dross_args}, sets dross_once=0 -> after CPURST#, boots netboot directly (~6s)!
    """
    return """\
set timeout=2
set default=netboot

set dross_kernel=kit.kernel
load_env -f /dross/grubenv dross_once dross_args dross_watchdog dross_default dross_next dross_kernel dross_bundle dross_tried dross_xp_seen dross_vga

menuentry 'VAIO Netboot Agent (Linux 6.12 i586)' --id netboot {
    linux /dross/netboot.vmlinuz console=tty0 panic=5
    initrd /dross/netboot.initrd.gz
}

menuentry 'Zero-Flash VLIW / RV32 Loader (once)' --id once {
    multiboot /dross/${dross_kernel} end=reset restart=cycle font=large ${dross_args}
    set gfxpayload=text
}

menuentry 'Windows XP' --id xp {
    setpci -d 10b9:7101 cc.l=0:020000ff
    ntldr /dross/xpldr
}

menuentry 'Windows XP, through its own boot menu' {
    setpci -d 10b9:7101 cc.l=0:020000ff
    ntldr /ntldr
}

if [ "${dross_once}" = "2" ]; then
    set dross_once=9
    save_env -f /dross/grubenv dross_once
    if [ -n "${dross_watchdog}" ]; then
        setpci -d 10b9:7101 cc.l=${dross_watchdog}:020000ff
    fi
    set default=once
    set timeout=0
elif [ "${dross_once}" = "9" ]; then
    set dross_once=0
    set dross_args="mode=readback"
    save_env -f /dross/grubenv dross_once
    if [ -n "${dross_watchdog}" ]; then
        setpci -d 10b9:7101 cc.l=${dross_watchdog}:020000ff
    fi
    set default=once
    set timeout=0
elif [ "${dross_once}" = "1" ]; then
    set dross_once=0
    save_env -f /dross/grubenv dross_once
    if [ -n "${dross_watchdog}" ]; then
        setpci -d 10b9:7101 cc.l=${dross_watchdog}:020000ff
    fi
    set default=once
    set timeout=0
else
    if [ "${dross_next}" = "xp" ]; then
        set dross_next=
        save_env -f /dross/grubenv dross_next
        setpci -d 10b9:7101 cc.l=0:020000ff
        set default=xp
        set timeout=1
    elif [ "${dross_next}" = "netboot" ]; then
        set dross_next=
        save_env -f /dross/grubenv dross_next
        set default=netboot
        set timeout=1
    elif [ "${dross_default}" = "xp" ]; then
        setpci -d 10b9:7101 cc.l=0:020000ff
        set default=xp
        set timeout=2
    else
        set default=netboot
        set timeout=2
    fi
fi
"""


def wait_for_agent(timeout_s: int = 90) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{AGENT_URL}/status", timeout=3) as r:
                return r.read().decode("utf-8", errors="replace")
        except Exception:
            time.sleep(2)
    raise TimeoutError(f"VAIO netboot agent did not answer at {AGENT_URL}/status within {timeout_s}s")


def cmd_install(args: argparse.Namespace) -> int:
    sys.path.insert(0, "/Users/fairfieldt/dev/dross/dross/vaio")
    import xp  # type: ignore

    vmlinuz = Path(args.vmlinuz)
    initrd = Path(args.initrd)
    if not vmlinuz.is_file() or not initrd.is_file():
        raise FileNotFoundError(f"Missing netboot files: {vmlinuz}, {initrd}")

    conn = xp.connect(xp.HOST)
    try:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "grub.cfg"
            cfg.write_text(build_netboot_grub_cfg_v2(), encoding="ascii")
            xp.put(
                conn,
                {
                    vmlinuz: r"C:\dross\netboot.vmlinuz",
                    initrd: r"C:\dross\netboot.initrd.gz",
                    cfg: xp.FILES["grub.cfg"],
                },
            )
        env = xp.update_grubenv(
            conn,
            dross_default="netboot",
            dross_once="0",
            dross_next="netboot",
            dross_watchdog="",
        )
        print("Installed netboot.vmlinuz, netboot.initrd.gz, grub.cfg; grubenv:", env)
        xp.load_restart_driver(conn, xp.RESTART_DRIVER_BUILT)
        conn.check(f"shutdown -r -f -t {xp.RESTART_DELAY}", 30)
        print("Scheduled clean DrossRestart -> VAIO Netboot Agent!")
    finally:
        conn.close()

    if args.wait:
        print("Waiting for VAIO Netboot Agent on 192.168.77.2:8099...")
        time.sleep(25)
        status = wait_for_agent(120)
        print(status)
    return 0


def cmd_status(_args: argparse.Namespace) -> int:
    with urllib.request.urlopen(f"{AGENT_URL}/status", timeout=5) as r:
        print(r.read().decode("utf-8", errors="replace"))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    elf_bytes = Path(args.elf).read_bytes()
    params = urllib.parse.urlencode(
        {
            "once": str(args.once),
            "next": "netboot",
            "args": args.args,
            "wdt": args.wdt,
            "wake": str(args.wake),
        }
    )
    req = urllib.request.Request(
        f"{AGENT_URL}/stage-cycle?{params}",
        data=elf_bytes,
        method="POST",
        headers={"Content-Type": "application/octet-stream"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        print("Stage reply:", r.read().decode("utf-8", errors="replace").strip())

    if args.wait:
        print("Waiting for VAIO to cycle through Bank-0 and return to netboot...")
        time.sleep(20)
        status = wait_for_agent(args.timeout)
        print("=== POST-CYCLE STATUS ===")
        print(status)
    return 0


def cmd_boot_xp(_args: argparse.Namespace) -> int:
    req = urllib.request.Request(f"{AGENT_URL}/boot-xp", data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=15) as r:
        print(r.read().decode("utf-8", errors="replace").strip())
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("install")
    p_ins.add_argument("--vmlinuz", default=str(VMLINUZ_DEFAULT))
    p_ins.add_argument("--initrd", default=str(INITRD_DEFAULT))
    p_ins.add_argument("--wait", action="store_true", default=True)
    p_ins.set_defaults(func=cmd_install)

    p_st = sub.add_parser("status")
    p_st.set_defaults(func=cmd_status)

    p_run = sub.add_parser("run")
    p_run.add_argument("elf")
    p_run.add_argument("--once", type=int, choices=(1, 2), default=1)
    p_run.add_argument("--args", default="mode=vliw-hello")
    p_run.add_argument("--wdt", default="")
    p_run.add_argument("--wake", type=int, default=8)
    p_run.add_argument("--wait", action="store_true", default=True)
    p_run.add_argument("--no-wait", action="store_false", dest="wait")
    p_run.add_argument("--timeout", type=int, default=120)
    p_run.set_defaults(func=cmd_run)

    p_xp = sub.add_parser("boot-xp")
    p_xp.set_defaults(func=cmd_boot_xp)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
