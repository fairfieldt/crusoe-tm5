#!/usr/bin/env python3
"""Native Quadra 800 ASC -> VAIO ALi M5451 ring output tests (QCFG_F_AUDIO).

The VAIO x86 loader (vaio_warm_loader.c, M68K_AUDIO_ENABLE) resets the ALi M5451 + YMF753
AC'97 and starts channel 0 in its proven 8-bit unsigned mono looping mode over a private
4 KiB DMA ring at PA 0x00060000, publishing BAR0/ring at 0x0001FF28/0x0001FF2C.  With
QCFG_F_AUDIO the Quadra stage-2 streams the emulated ASC's generated U8 stereo frames
(mixed (L+R)>>1) into that ring.  These tests run the real stage-2 on qemu-system-tm5 and
use the Mac Plus/emulator SW-ring sentinel BAR0=0xFFFF (no BAR0 I/O; ring placed inside
guest RAM so the guest 68040 can inspect it) with small synthetic calibration frames.
They verify the stage-2 data path, silence/reset behaviour and the hardware-mode ring
validation; they do not claim audible output or M5451 register qualification (parent owns
physical VAIO verification).

    QEMU_TM5=/path/qemu-system-tm5 PYTHONPATH=tm5 python3 -m unittest tm5/test_vaio_quadra_audio.py -v
"""

from __future__ import annotations

import struct
import unittest

from m68k_stage2_bus import (
    MAC_CONFIG_GUEST_ADDR,
    VAIO_AUDIO_BAR0_ADDR,
    VAIO_AUDIO_MAGIC,
    VAIO_AUDIO_MAGIC_ADDR,
    VAIO_AUDIO_RING_ADDR,
)
from m68k_stage2_cms import build_m68k_stage2_binary
from quadra_stage2_common import Q_GUEST_RAM_PA, QCFG_F_AUDIO, QCFG_F_QEMU_EXIT
from quadra_stage2_harness import build_quadra_boot_config, build_quadra_disk, make_test_rom, quadra_binary
from test_m68k040_stage2 import parse_040_report
from test_m68k_stage2_cms import ensure_vaio_mbr_snapshot, run_m68k_on_tm5
from test_quadra_stage2_io import (
    HAVE_TOOLS,
    LOG,
    LOG_LEN,
    RTC,
    STACK,
    QEMU_TM5,
    compile_prog,
    make_ram,
)

# Inside 32 MiB guest RAM (guest PA 0x00300000 -> host PA Q_GUEST_RAM_PA + 0x00300000), so
# the guest 68040 can read back exactly what the stage-2 streamed to the ring in SW-test mode.
RING_GUEST_PA = 0x00300000
RING_HOST_PA = Q_GUEST_RAM_PA + RING_GUEST_PA
SW_TEST_BAR0 = 0xFFFF


def _run_audio_native(code: bytes, entry: int, *, bar0: int, ring_pa: int,
                      qflags: int = QCFG_F_AUDIO, max_insns: int = 3_000_000,
                      timeout_s: float = 240.0, magic: int = VAIO_AUDIO_MAGIC) -> dict[str, object]:
    ram = make_ram(code)
    rom = make_test_rom(entry, STACK)
    stage2_code, _ = quadra_binary(with_io=True)
    cfg = build_quadra_boot_config(max_insns=max_insns, poll_every=1000,
                                   qflags=QCFG_F_QEMU_EXIT | qflags, rtc_unix=RTC,
                                   trace_every=0, dump=(LOG, LOG_LEN))
    # Carry the loader telemetry (0x0001FF28/0x0001FF2C) inside the config payload at 0x00010000,
    # exactly as the Mac Plus SW-ring test does (the x86 loader writes the same addresses).
    cfg_b = bytearray(cfg)
    tele = VAIO_AUDIO_BAR0_ADDR - MAC_CONFIG_GUEST_ADDR
    magic_off = VAIO_AUDIO_MAGIC_ADDR - MAC_CONFIG_GUEST_ADDR
    assert VAIO_AUDIO_RING_ADDR - MAC_CONFIG_GUEST_ADDR == tele + 4
    if len(cfg_b) < tele + 8:
        cfg_b.extend(bytes(tele + 8 - len(cfg_b)))
    struct.pack_into("<I", cfg_b, magic_off, magic & 0xFFFFFFFF)
    struct.pack_into("<II", cfg_b, tele, bar0 & 0xFFFFFFFF, ring_pa & 0xFFFFFFFF)
    img = build_quadra_disk(stage2_code=stage2_code, config_bytes=bytes(cfg_b), ram_init=ram, rom_bytes=rom,
                            zero_fill=False)
    snap = ensure_vaio_mbr_snapshot(stage2_code=build_m68k_stage2_binary()[0])
    res = run_m68k_on_tm5(disk_bytes=img, load_mbr=snap, stop_marker=b"M68K:END", timeout_s=timeout_s)
    res["report"] = parse_040_report(str(res["serial"]))
    return res


ASC_H = r"""
#define ASC8(o) (*(volatile u8 *)(0x50014000UL + (o)))
"""


def _prog_raw(left: list[int], right: list[int]) -> str:
    assert len(left) == len(right) == 256
    fill = "\n".join(
        f"    ASC8(0x000 + {i}) = {left[i]}; ASC8(0x400 + {i}) = {right[i]};" for i in range(256))
    last = (left[255] + right[255]) >> 1
    return ASC_H + f"""
#define RING ((volatile u8 *){RING_GUEST_PA:#x})
int main(void) {{
    u32 i, n, sum = 0, pad = 1, fsum = 0;
    ASC8(0x801) = 1;                 /* FIFO mode: clean-reset ring to 0x80, arm 10 ms audio timer */
{fill}
    for (n = 0; n < 300000 && RING[255] != {last}; n++) {{ }}
    for (i = 0; i < 256; i++) sum = (sum * 33U) ^ (u32)RING[i];
    for (i = 256; i < 320; i++) if (RING[i] != 0x80) pad = 0;
    L(0xA5); L32(n); L32(sum); L(pad);
    L(RING[0]); L(RING[1]); L(RING[2]); L(RING[254]); L(RING[255]); L(RING[256]); L(RING[257]);
    ASC8(0x801) = 0;                 /* mode 0: clean reset flushes the whole ring to silence */
    for (i = 0; i < 4096; i++) fsum = (fsum * 33U) ^ (u32)RING[i];
    L32(fsum); L(RING[0]); L(RING[4095]);
    return 0xA5D;
}}
"""


PROG_WAVETABLE = ASC_H + f"""
#define RING ((volatile u8 *){RING_GUEST_PA:#x})
#define ASC32(o) (*(volatile u32 *)(0x50014000UL + (o)))
int main(void) {{
    u32 i, n, sum = 0;
    /* mode 0: FIFO RAM directly addressable; place 4 wavetable samples:
       ch0 fifo0[1]=0x40, ch1 fifo0[2]=0x80, ch2 fifo1[0x200+3]=0xC0, ch3 fifo1[0x200+4]=0x00.
       sum = 0x180, (sum >> 2) = 0x60 on both left and right -> mono mix 0x60. */
    ASC8(0x001) = 0x40;
    ASC8(0x002) = 0x80;
    ASC8(0x400 + 0x200 + 3) = 0xC0;
    ASC8(0x400 + 0x200 + 4) = 0x00;
    ASC32(0x810) = 1U << 15;         /* phase 0 -> offset 1 */
    ASC32(0x818) = 2U << 15;         /* phase 1 -> offset 2 */
    ASC32(0x820) = 3U << 15;         /* phase 2 -> offset 3 */
    ASC32(0x828) = 4U << 15;         /* phase 3 -> offset 4 */
    ASC8(0x801) = 2;                 /* wavetable mode: flush ring, arm 10 ms audio timer */
    for (n = 0; n < 300000 && RING[8] != 0x60; n++) {{ }}
    for (i = 0; i < 256; i++) sum = (sum * 33U) ^ (u32)RING[i];
    L(0xD5); L32(n); L32(sum); L(RING[0]); L(RING[516]); L(RING[517]);
    ASC8(0x801) = 0;
    return 0xD5D;
}}
"""

PROG_FIFO_CLEAR = ASC_H + f"""
#define RING ((volatile u8 *){RING_GUEST_PA:#x})
int main(void) {{
    u32 i, n;
    ASC8(0x801) = 1;
    for (i = 0; i < 8; i++) {{ ASC8(0x000 + i) = 0xC0; ASC8(0x400 + i) = 0xC0; }}
    for (n = 0; n < 300000 && RING[7] != 0xC0; n++) {{ }}
    L(0xE5); L(RING[0]); L(RING[7]);
    ASC8(0x803) = 0x80;              /* FIFO clear: clean-reset ring to silence */
    L(RING[0]); L(RING[7]);
    ASC8(0x801) = 0;
    return 0xE5D;
}}
"""

PROG_SILENCE = ASC_H + f"""
#define RING ((volatile u8 *){RING_GUEST_PA:#x})
int main(void) {{
    u32 n;
    ASC8(0x801) = 1;                 /* FIFO mode active, FIFOs empty -> silentbuf workaround */
    RING[700] = 0xAA; RING[701] = 0xAA; RING[0] = 0xAB;
    for (n = 0; n < 400000 && RING[700] != 0x80; n++) {{ }}
    L(0xB5); L32(n); L(RING[700]); L(RING[701]); L(RING[0]);
    ASC8(0x801) = 0;
    return 0xB5D;
}}
"""


PROG_REJECT_RING = ASC_H + f"""
#define RING ((volatile u8 *){RING_GUEST_PA:#x})
int main(void) {{
    u32 i, sum = 0;
    for (i = 0; i < 16; i++) RING[i] = 0xAA;
    RING[700] = 0xAA;
    ASC8(0x801) = 1;
    for (i = 0; i < 64; i++) {{ ASC8(0x000 + i) = 0xC0; ASC8(0x400 + i) = 0xC0; }}
    for (i = 0; i < 150000; i++) {{ __asm__ volatile("nop"); }}
    for (i = 0; i < 16; i++) sum += RING[i];
    L(0xC5); L32(sum); L(RING[0]); L(RING[15]); L(RING[700]);
    ASC8(0x801) = 0;
    return 0xC5D;
}}
"""


@unittest.skipUnless(HAVE_TOOLS and QEMU_TM5.exists(), "m68k-elf toolchain / qemu-system-tm5 missing")
class VaioQuadraAudio(unittest.TestCase):
    maxDiff = None

    def _report(self, res):
        rep = res.get("report")
        self.assertIsNotNone(rep, f"no 040 report:\n{str(res.get('serial'))[-2000:]}")
        return rep

    @staticmethod
    def _csum(data: bytes) -> int:
        s = 0
        for b in data:
            s = ((s * 33) & 0xFFFFFFFF) ^ b
        return s

    def test_asc_raw_fifo_streams_into_sw_ring_and_mode0_flushes(self) -> None:
        left, right = [], []
        for i in range(256):
            lv = 0x40 if (i & 1) else 0xC0
            rv = 0x48 if (i & 1) else 0xC8      # distinct channels prove the (L+R)>>1 downmix
            if i == 255:
                lv, rv = 0x5A, 0x5C
            left.append(lv)
            right.append(rv)
        samples = [(l + r) >> 1 for l, r in zip(left, right)]
        code, entry = compile_prog(_prog_raw(left, right))
        res = _run_audio_native(code, entry, bar0=SW_TEST_BAR0, ring_pa=RING_HOST_PA,
                                max_insns=3_000_000)
        rep = self._report(res)
        self.assertEqual(rep["d"][7], 0xA5D, f"program did not finish: {rep.get('pc')}")
        mem = rep["mem"]
        self.assertEqual(mem[0], 0xA5)
        n = struct.unpack_from(">I", mem, 1)[0]
        self.assertLess(n, 300000, "last sample never reached ring[255]")
        self.assertEqual(struct.unpack_from(">I", mem, 5)[0], self._csum(bytes(samples)),
                         "ring[0..255] must carry the 256 ASC frames in order")
        self.assertEqual(mem[9], 1, "ring[256..319] must be the 0x80 trailing silence pad")
        self.assertEqual(mem[10], samples[0])
        self.assertEqual(mem[11], samples[1])
        self.assertEqual(mem[12], samples[2])
        self.assertEqual(mem[13], samples[254])
        self.assertEqual(mem[14], samples[255])
        self.assertEqual(mem[15], 0x80)
        self.assertEqual(mem[16], 0x80)
        self.assertEqual(struct.unpack_from(">I", mem, 17)[0], self._csum(bytes([0x80] * 4096)),
                         "mode 0 flush must silence the whole 4 KiB ring")
        self.assertEqual(mem[21], 0x80)
        self.assertEqual(mem[22], 0x80)

    def test_asc_fifo_clear_bit_flushes_ring_to_silence(self) -> None:
        code, entry = compile_prog(PROG_FIFO_CLEAR)
        res = _run_audio_native(code, entry, bar0=SW_TEST_BAR0, ring_pa=RING_HOST_PA,
                                max_insns=3_000_000)
        rep = self._report(res)
        self.assertEqual(rep["d"][7], 0xE5D, f"program did not finish: {rep.get('pc')}")
        mem = rep["mem"]
        self.assertEqual(mem[0], 0xE5)
        self.assertEqual(mem[1:3], b"\xC0\xC0", "8 frames must reach ring[0] and ring[7] before clear")
        self.assertEqual(mem[3:5], b"\x80\x80", "ASC_FIFOMODE clear (0x80) must flush ring to 0x80")

    def test_empty_fifo_silentbuf_workaround_writes_silence_into_ring(self) -> None:
        code, entry = compile_prog(PROG_SILENCE)
        res = _run_audio_native(code, entry, bar0=SW_TEST_BAR0, ring_pa=RING_HOST_PA,
                                max_insns=3_000_000)
        rep = self._report(res)
        self.assertEqual(rep["d"][7], 0xB5D, f"program did not finish: {rep.get('pc')}")
        mem = rep["mem"]
        self.assertEqual(mem[0], 0xB5)
        self.assertLess(struct.unpack_from(">I", mem, 1)[0], 400000, "silence feed never reached ring[700]")
        self.assertEqual(mem[5:8], b"\x80\x80\x80", "silence feed / pad must overwrite dirty ring bytes with 0x80")

    def test_asc_wavetable_streams_into_sw_ring(self) -> None:
        code, entry = compile_prog(PROG_WAVETABLE)
        res = _run_audio_native(code, entry, bar0=SW_TEST_BAR0, ring_pa=RING_HOST_PA,
                                max_insns=3_000_000)
        rep = self._report(res)
        self.assertEqual(rep["d"][7], 0xD5D, f"program did not finish: {rep.get('pc')}")
        mem = rep["mem"]
        self.assertEqual(mem[0], 0xD5)
        self.assertLess(struct.unpack_from(">I", mem, 1)[0], 300000, "wavetable output never reached the ring")
        self.assertEqual(struct.unpack_from(">I", mem, 5)[0], self._csum(bytes([0x60] * 256)),
                         "wavetable output must be the 4-channel (sum >> 2) mix")
        self.assertEqual(mem[9:12], b"\x60\x60\x80", "ring[0] and ring[516] are audio, ring[517] is pad")

    def test_qcfg_audio_clear_leaves_ring_untouched(self) -> None:
        code, entry = compile_prog(PROG_REJECT_RING)
        res = _run_audio_native(code, entry, bar0=SW_TEST_BAR0, ring_pa=RING_HOST_PA,
                                qflags=0, max_insns=2_000_000)
        rep = self._report(res)
        self.assertEqual(rep["d"][7], 0xC5D, f"program did not finish: {rep.get('pc')}")
        mem = rep["mem"]
        self.assertEqual(mem[0], 0xC5)
        self.assertEqual(struct.unpack_from(">I", mem, 1)[0], 16 * 0xAA,
                         "QCFG_F_AUDIO clear must not flush/write the ring")
        self.assertEqual(mem[5:8], b"\xAA\xAA\xAA")

    def test_missing_loader_magic_disables_audio(self) -> None:
        code, entry = compile_prog(PROG_REJECT_RING)
        res = _run_audio_native(code, entry, bar0=SW_TEST_BAR0, ring_pa=RING_HOST_PA,
                                max_insns=2_000_000, magic=0)
        rep = self._report(res)
        self.assertEqual(rep["d"][7], 0xC5D, f"program did not finish: {rep.get('pc')}")
        mem = rep["mem"]
        self.assertEqual(mem[0], 0xC5)
        self.assertEqual(struct.unpack_from(">I", mem, 1)[0], 16 * 0xAA,
                         "missing loader M5451 handshake magic must disable audio")
        self.assertEqual(mem[5:8], b"\xAA\xAA\xAA")

    def test_hardware_mode_rejects_unvalidated_ring(self) -> None:
        # Hardware BAR0 (not the SW sentinel) with a ring other than the loader's private 0x00060000
        # must disable VAIO output before any port I/O or ring write.
        code, entry = compile_prog(PROG_REJECT_RING)
        res = _run_audio_native(code, entry, bar0=0x1800, ring_pa=RING_HOST_PA,
                                max_insns=2_000_000)
        rep = self._report(res)
        self.assertEqual(rep["d"][7], 0xC5D, f"program did not finish: {rep.get('pc')}")
        mem = rep["mem"]
        self.assertEqual(mem[0], 0xC5)
        self.assertEqual(struct.unpack_from(">I", mem, 1)[0], 16 * 0xAA, "unvalidated ring must not be flushed/written")
        self.assertEqual(mem[5:8], b"\xAA\xAA\xAA", "unvalidated ring bytes must stay untouched")


if __name__ == "__main__":
    unittest.main(verbosity=2)
