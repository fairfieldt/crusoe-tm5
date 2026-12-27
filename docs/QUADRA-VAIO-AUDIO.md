# Quadra stage-2 → VAIO ALi M5451 audio (QCFG_F_AUDIO)

Status: source-level offline implementation. Local tests cover the stage-2 ASC → ring data
path, silence/reset and validation gates. M5451 silicon init/reset/AC97/DMA and audible
output were **not** re-qualified locally (qemu-system-tm5 has no M5451 model); the hardware
path reuses the loader initialisation already used by the Mac Plus VAIO runtime.

## Hand-off

- `vaio_warm_loader.c` (`M68K_AUDIO_ENABLE`, enabled by default by `vaio_quadra_boot.py`,
  `--no-audio` to disable) calls the existing `m5451_init_mac_audio()`:
  finds PCI 10b9:5451, halts channels, resets the AC-link (PCI 0x44), initialises the YMF753
  AC'97 registers, fills the private 4 KiB DMA ring at PA `0x00060000` with 0x80 silence and
  starts channel 0 as **8-bit unsigned mono looping @ 22,253.91 Hz** (`DELTA=0x076B`,
  `ESO=4095`, LBA=`0x60000`). This is the same proven Mac Plus configuration; no new M5451
  register programming was introduced.
- Loader telemetry (`m68k_stage2_bus.py`): `VAIO_AUDIO_MAGIC_ADDR` `0x1FF1C` = `0x4D353435`
  only after successful M5451 start, `VAIO_AUDIO_BAR0_ADDR` `0x1FF28` = BAR0 I/O port,
  `VAIO_AUDIO_RING_ADDR` `0x1FF2C` = ring PA. The magic is cleared at the start of the init.
- QCFG: only the existing `QCFG_F_AUDIO = 1 << 5` flag is used. No QCFG fields or offsets
  change (coordinated with #2864); `build_vaio_quadra_boot_config` sets it by default.

## Stage-2 (`quadra_stage2_io.py`, `emit_asc`)

- `asc_generate_fifo` (raw FIFO mode) and `asc_generate_wavetable` stage the QEMU-equivalent
  U8 stereo frames in the private IO-state buffer `asc_mixbuf`. CD-XA BRR keeps its existing
  simplified consumption; its decoded value is emitted as `0x80` silence (no Quadra CD source).
- `asc_out_cb` mirrors generated frames, and QEMU's `silentbuf` underflow workaround, into
  the ring through `va_audio_stream`: mono sample `(L + R) >> 1`, written with uncached
  `st8_vga` (#86a) + FLUSHB so M5451 PCI DMA sees it.
- `va_audio_init` enables output only when `QCFG_F_AUDIO` is set, the loader magic matches,
  BAR0 is a valid 16-bit I/O port and the ring PA is exactly the loader's private
  `0x00060000` in hardware mode. `BAR0 == 0xFFFF` is the Mac Plus/emulator SW-ring test
  sentinel (no BAR0 I/O; ring must be a 4 KiB-aligned window in host DRAM below `0x06E00000`).
  Invalid telemetry disables audio before any port or ring access.
- Hardware lead discipline (same as `mac_audio_vbl`): select channel 0, read CSO from
  BAR0+0xE0 via `in32_r0`; resync if lead `< 370` or `> 2048` bytes by clearing
  `[CSO, CSO+740)` to 0x80 and placing `WPOS = CSO + 740`. Each write pads 740 bytes of 0x80
  after WPOS (without advancing WPOS) so stalls play silence, not stale audio.
- Clean reset: `asc_init`, any ASC mode change (including mode 0) and FIFO clear (0x803 bit 7)
  flush the whole 4 KiB ring to 0x80 and reset WPOS/sync. With `QCFG_F_AUDIO` clear, no ring
  or port is touched.
- DMA confinement: stage 2 never reprograms M5451 LBA/ESO/control; it only reads CSO and
  writes inside the validated 4 KiB ring.

## Local verification (`tm5/test_vaio_quadra_audio.py`)

Runs the real stage-2 on `qemu-system-tm5` with small synthetic calibration frames and the
SW-ring sentinel so the guest 68040 can read the ring:

- raw FIFO stereo frames (distinct L/R) → `(L+R)>>1` bytes in order + 0x80 pad;
  mode 0 and ASC FIFO clear (0x803 bit 7) flushes silence all 4096 bytes;
- wavetable 4-channel mix → ring + pad;
- empty-FIFO silentbuf workaround overwrites dirty ring bytes with 0x80;
- `QCFG_F_AUDIO` clear / missing loader magic / hardware BAR0 with a non-private ring leave
  the ring untouched and perform no BAR0 I/O.

Existing `test_quadra_stage2_io.py` ASC differential timing test still passes (QCFG_F_AUDIO
clear path). What remains for hardware verification: M5451/AC97 init and speaker/headphone
audible output, CSO lead sync with real PCI DMA, and microphone/capture (not implemented).
