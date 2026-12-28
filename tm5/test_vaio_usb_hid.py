"""The loader's USB keyboard and mouse setup (vaio_usb_hid.h) against QEMU's OHCI controllers, hub and boot devices.

A small multiboot program runs usb_hid_setup() in qemu-system-i386 and then prints every report, using the queues the way
Stage-2 does (quadra_stage2_usb.py)."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
HUB = ("pci-ohci,id=o1", "pci-ohci,id=o2", "usb-hub,bus=o2.0,port=1,id=h", "usb-mouse,bus=o2.0,port=1.4,usb_version=1",
       "usb-kbd,bus=o2.0,port=1.2,usb_version=1", "usb-tablet,bus=o1.0,port=2,usb_version=1")  # the tablet: no boot mouse
ROOT = ("pci-ohci,id=o1", "usb-kbd,bus=o1.0,port=1,usb_version=1", "usb-mouse,bus=o1.0,port=2,usb_version=1")

LD = """ENTRY(_start)
SECTIONS { . = 0x100000; .text : { KEEP(*(.multiboot)) *(.text*) } .rodata : { *(.rodata*) } .data : { *(.data*) }
           .bss : { *(.bss*) *(COMMON) } }
"""
C = r"""
#include <stddef.h>
#include <stdint.h>
__attribute__((section(".multiboot"), aligned(4), used)) static const uint32_t mb[3] = {
    0x1BADB002U, 3U, (uint32_t)-(0x1BADB002U + 3U)};
static inline void outb(uint16_t p, uint8_t v) { __asm__ volatile("outb %0,%1" ::"a"(v), "Nd"(p)); }
static inline void outl(uint16_t p, uint32_t v) { __asm__ volatile("outl %0,%1" ::"a"(v), "Nd"(p)); }
static inline void outw(uint16_t p, uint16_t v) { __asm__ volatile("outw %0,%1" ::"a"(v), "Nd"(p)); }
static inline uint32_t inl(uint16_t p) { uint32_t v; __asm__ volatile("inl %1,%0" : "=a"(v) : "Nd"(p)); return v; }
static uint32_t pci_read32(uint8_t b, uint8_t d, uint8_t f, uint8_t o) {
    (void)b;
    outl(0xCF8, 0x80000000U | ((uint32_t)d << 11) | ((uint32_t)f << 8) | (o & 0xFCU));
    return inl(0xCFC);
}
static uint16_t pci_read16(uint8_t b, uint8_t d, uint8_t f, uint8_t o) {
    return (uint16_t)(pci_read32(b, d, f, o) >> ((o & 2U) * 8U));
}
static void pci_write16(uint8_t b, uint8_t d, uint8_t f, uint8_t o, uint16_t v) {
    pci_read32(b, d, f, o);
    outw((uint16_t)(0xCFC + (o & 2U)), v);
}
static uint64_t rdtsc(void) { uint32_t a, d; __asm__ volatile("rdtsc" : "=a"(a), "=d"(d)); return ((uint64_t)d << 32) | a; }
static void io_delay_ms(uint32_t ms) { /* -icount shift=0: 1 GHz */
    uint64_t e = rdtsc() + (uint64_t)ms * 1000000U;
    while (rdtsc() < e) {}
}
static void ps(const char *s) { while (*s) outb(0x3F8, (uint8_t)*s++); }
static void ph(uint32_t v) { for (int i = 28; i >= 0; i -= 4) outb(0x3F8, (uint8_t)"0123456789abcdef"[(v >> i) & 15]); ps(" "); }
static void print_hc(void) {
    for (uint8_t d = 0; d < 32; d++) {
        if ((pci_read32(0, d, 0, 0x00) & 0xFFFFU) == 0xFFFFU) continue;
        if ((pci_read32(0, d, 0, 0x08) >> 8) != 0x0C0310U) continue;
        uint32_t bar = pci_read32(0, d, 0, 0x10) & ~0xFU;
        ps("HCTL "); ph(d);
        ph(bar ? *(volatile uint32_t *)(uintptr_t)(bar + 4U) : 0U);
        ph(bar ? *(volatile uint32_t *)(uintptr_t)(bar + 0x34U) : 0U);
        ph(bar ? *(volatile uint32_t *)(uintptr_t)(bar + 0x40U) : 0U);
        ps("\n");
    }
}
#include "vaio_usb_hid.h"
static const uint8_t composite[] = {
    9, 2, 0x4B, 0, 3, 1, 0, 0x80, 2,                       /* config */
    9, 4, 0, 0, 2, 2, 0, 0, 0,                             /* interface 0: CDC ECM (not HID) */
    7, 5, 0x81, 2, 8, 0, 0,                               /* its bulk endpoint */
    9, 4, 1, 0, 1, 3, 1, 1, 0,                             /* interface 1: HID keyboard, boot */
    9, 0x21, 0x11, 1, 0, 1, 0x22, 0x35, 0,                 /* HID descriptor */
    7, 5, 0x81, 3, 8, 0, 10,                              /* keyboard interrupt IN */
    9, 4, 2, 0, 1, 3, 1, 2, 0,                             /* interface 2: HID mouse, boot */
    9, 0x21, 0x11, 1, 0, 1, 0x22, 0x2A, 0,                 /* HID descriptor */
    7, 5, 0x82, 3, 4, 0, 10,                              /* mouse interrupt IN */
};
void _start(void) {
    uint32_t pa = 0x00A00000U, n = usb_hid_setup(pa), at[4] = {0, 0, 0, 0};
    vu32 *h = (vu32 *)(pa + 0x200U);
    ps("M5237 "); ph(usb_is_m5237(0x523710B9U)); ph(usb_is_m5237(0x52371B36U)); ph(usb_is_m5237(0x523710B9U));
    ps("\n");
    uint32_t cls = 2;
    usb_hid_iface_t ifs[USB_HID_EPS];
    uint32_t ni = usb_parse_config(composite, sizeof(composite), &cls, ifs, USB_HID_EPS);
    ps("PARSE "); ph(ni); ph(cls);
    for (uint32_t i = 0; i < ni; i++) { ph(ifs[i].type); ph(ifs[i].iface); ph(ifs[i].ep); ph(ifs[i].mps); }
    ps("\n");
    ps("FOUND "); ph(n); ph(usb_hid_devices); ph(h[2]); ph(h[3]); ps("\n");
    print_hc();
    ps("READY\n");
    for (;;) for (uint32_t k = 0; k < n; k++) {
        vu32 *e = (vu32 *)(pa + 0x210U + 16U * k), *ed = (vu32 *)e[1];
        uint32_t h = ed[2];
        if (h & 1U) { ps("HALTED\n"); for (;;) {} }
        if ((h & ~0xFU) == e[2] + 16U * at[k]) continue;
        vu32 *b = (vu32 *)(e[3] + 64U * at[k]);
        ps("R "); ph(e[0]); ph(b[0]); ph(b[1]); ps("\n");
        uint32_t p = (at[k] + 7U) & 7U, buf = e[3] + 64U * p;
        vu32 *t = (vu32 *)(e[2] + 16U * p);
        t[0] = 0xF0F40000U; t[1] = buf; t[2] = e[2] + 16U * at[k]; t[3] = buf + (ed[0] >> 16) - 1U;
        ed[1] = e[2] + 16U * at[k];
        at[k] = (at[k] + 1U) & 7U;
    }
}
"""


@unittest.skipUnless(shutil.which("zig") and shutil.which("qemu-system-i386"), "needs zig and qemu-system-i386")
class TestVaioUsbHid(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        (self.dir / "t.c").write_text(C)
        (self.dir / "l.ld").write_text(LD)
        subprocess.run(["zig", "cc", "-target", "x86-freestanding-none", "-mcpu=i586", "-O2", "-ffreestanding", "-fno-pic",
                        "-fno-pie", "-nostdlib", "-Wall", "-Wextra", "-Werror", f"-I{HERE}", f"-Wl,-T,{self.dir}/l.ld",
                        "-Wl,--build-id=none", str(self.dir / "t.c"), "-o", str(self.dir / "t.elf")], check=True,
                       capture_output=True, text=True)

    def run_with(self, devices: tuple[str, ...], rounds: int) -> str:
        """Presses Ctrl+Alt+F11 and moves the mouse `rounds` times; returns the program's output."""
        out = self.dir / f"serial-{len(devices)}"
        proc = subprocess.Popen(
            ["qemu-system-i386", "-M", "pc,usb=off", "-m", "128", "-icount", "shift=0,sleep=off", "-display", "none",
             "-kernel", str(self.dir / "t.elf"), "-serial", f"file:{out}", "-qmp", f"unix:{self.dir}/q,server,nowait"]
            + [x for d in devices for x in ("-device", d)])
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)

        def wait(text: str, count: int = 1) -> None:
            end = time.monotonic() + 30
            while not out.exists() or out.read_text().count(text) < count:
                self.assertLess(time.monotonic(), end, f"no {count} x {text!r}: {out.exists() and out.read_text()}")
                time.sleep(0.01)

        with socket.socket(socket.AF_UNIX) as s:
            for _ in range(500):
                if (self.dir / "q").exists():
                    break
                time.sleep(0.01)
            s.connect(f"{self.dir}/q")
            f = s.makefile("rw")
            f.readline()

            def cmd(name: str, **args: object) -> None:
                f.write(json.dumps({"execute": name, "arguments": args}) + "\n")
                f.flush()
                while "event" in json.loads(f.readline()):
                    pass

            cmd("qmp_capabilities")
            wait("READY")
            for i in range(rounds):
                for j, (key, down) in enumerate((("ctrl", True), ("alt", True), ("f11", True), ("f11", False),
                                                 ("alt", False), ("ctrl", False)), 1):
                    cmd("input-send-event", events=[{"type": "key", "data": {
                        "down": down, "key": {"type": "qcode", "data": key}}}])
                    wait("R 00000001", 6 * i + j)
                cmd("input-send-event", events=[{"type": "rel", "data": {"axis": "x", "value": 5 + i}},
                                                {"type": "rel", "data": {"axis": "y", "value": -3}}])
                wait("R 00000002", i + 1)
        proc.kill()
        proc.wait()
        (self.dir / "q").unlink()
        return out.read_text()

    def test_reports(self) -> None:
        """Behind a hub and on the root ports; ten rounds, so that both queues of eight wrap."""
        for name, devices, found, active, ncs in (("hub", HUB, 4, 1, 2), ("root", ROOT, 2, 1, 1)):
            with self.subTest(name):
                text = self.run_with(devices, 10)
                self.assertIn("M5237 00000001 00000000 00000001 ", text)
                self.assertIn("PARSE 00000002 00000002 00000001 00000001 00000001 00000008 "
                              "00000002 00000002 00000002 00000004 ", text)
                self.assertIn(f"FOUND 00000002 {found:08x} {active:08x} 00002000 ", text)
                hctls = [int(x.split()[2], 16) for x in text.splitlines() if x.startswith("HCTL ")]
                self.assertEqual(len(hctls), ncs, text)
                self.assertEqual(sum(1 for v in hctls if v & 0xC0 == 0x80), active, [hex(v) for v in hctls])
                self.assertEqual(sum(1 for v in hctls if v & 0xC0 == 0), ncs - active, [hex(v) for v in hctls])
                for line in text.splitlines():
                    if line.startswith("HCTL ") and int(line.split()[2], 16) & 0xC0 == 0x80:
                        fmi, pstart = (int(v, 16) for v in line.split()[3:5])
                        self.assertEqual((fmi >> 16) & 0x3FFF, 0x2778, line)
                        self.assertEqual(fmi & 0x3FFF, 0x2EDF, line)
                        self.assertEqual(pstart & 0x3FFF, 0x2A2F, line)
                self.assertNotIn("HALTED", text)
                lines = [x.split()[1:] for x in text.splitlines() if x.startswith("R ")]
                self.assertEqual([x[1] for x in lines if x[0] == "00000001"],
                                 ["00000001", "00000005", "00440005", "00000005", "00000001", "00000000"] * 10)
                self.assertEqual([x[1] for x in lines if x[0] == "00000002"], [f"00fd{5 + i:02x}00" for i in range(10)])

    def test_no_devices(self) -> None:
        text = self.run_with(("pci-ohci,id=o1",), 0)
        self.assertIn("M5237 00000001 00000000 00000001 ", text)
        self.assertIn("PARSE 00000002 00000002 00000001 00000001 00000001 00000008 "
                      "00000002 00000002 00000002 00000004 ", text)
        self.assertIn("FOUND 00000000 00000000 00000000 00002000 ", text)
        hctls = [int(x.split()[2], 16) for x in text.splitlines() if x.startswith("HCTL ")]
        self.assertEqual(len(hctls), 1, text)
        self.assertEqual(hctls[0] & 0xC0, 0, hex(hctls[0]))

    def test_m5237_init_reset_quirk_present(self) -> None:
        """The ALi M5237 needs OHCI_QUIRK_INITRESET statically; bogus frame-register readback retries once."""
        src = (HERE / "vaio_usb_hid.h").read_text(encoding="utf-8")
        self.assertIn("OHCI_QUIRK_INITRESET", src)
        self.assertIn("0x3FFF0000U", src)
        self.assertIn("0x5237U", src)
        self.assertIn("0x10B9U", src)
        self.assertIn("usb_hid_init_resets", src)


if __name__ == "__main__":
    unittest.main()
