# Sony VAIO PictureBook PCG-C1MSX: hardware and how Linux supports it

Survey of 2026-12-11, from the web, then corrected on 2026-12-12 with what another project measured on our machine
under Windows XP (section "Our machine", which wins wherever the two disagree). Phase 2 (first boot on the hardware)
replaces the remaining "sibling" entries with what the machine itself reports.

## Dross support on the physical C1MSX

This table distinguishes measurements on the VAIO from the Linux survey below. A device ID, a QEMU pass
or an XP driver is not an end-to-end Dross test.

| Subsystem | Verified on this VAIO | Boundary of that result |
|---|---|---|
| Boot and internal disk | Resident Dross boots through GRUB from D:; SSH install, trial confirmation and restart work. | Build `7d54815ee` installed its 19 app entries and confirmed on hardware, Terminal ready 57 s after restart. Both failed-trial rollback paths were tested in QEMU. XP remains the recovery path; no repartitioning. |
| ALi IDE | Sustained UDMA5 reads matched PIO across 64 MiB, with 0 retries/resets. | Resident UDMA5 reads and writes. First 16 MiB written checked against PIO; 96 MiB scratch test passed. |
| Keyboard and pointing stick | i8042d reports both devices; the installed desktop accepts input. | This does not certify every Japanese/Fn key combination. |
| Radeon M6 | Native 1280×600 scanout and the hardware pointer, including cursor restart. | VRAM acceleration reduced window-drag p95 by 34–37%. No GART uploads. |
| USB and network | Both OHCI controllers enumerate; AX88179 cable SSH, and CDC-ECM over the Pi with DHCP, DNS and Internet access. | The internal Memory Stick reader enumerates; that alone does not verify a card's contents. |
| Power and memory | Restart via ACPI and RTC wake; watchdog reset; LongRun boosts on input. Dross sees 112 MiB of 128 MiB fitted. | No native-VLIW execution or access to the 16 MiB CMS reserve is implied. |
| Motion Eye | Camera captured 320×240; after a driver restart Photobooth captured 640×480. On `49060bcb6` the apps reported 10.5 and 11.3 fps respectively. | Colour fidelity and saved strips still need testing. See [CAMERA.md](CAMERA.md). |
| Bluetooth | With the slider on, btd powered the CSR controller and completed two classic discovery cycles. | Classic keyboard pairing, encrypted input and reconnect passed with a simulated peer only. See [btd](../user/btd/README.md). |
| Audio | audiod identified M5451 rev 02 and YMF753; the codec and service reported ready. | Enumeration is not proof of audible speaker output or a microphone recording. |
| Other interfaces | PCI inventory includes FireWire, CardBus and the modem. | No end-to-end Dross result here. The replicator, its Ethernet jack/tuner, and bundled WLAN card are not fitted. |

## Our machine

Measured under Windows XP on 2026-12-11:

- **128 MB fitted, 112 MB visible.** No module in the slot. The Code Morphing Software keeps 0x07000000-0x08000000;
  the CPU reads that range as 0xff. So every RAM budget here is 112 MB, not 240.
- **CPU:** `GenuineTMx86`, Crusoe TM5800 at 867 MHz, Code Morphing Software 4.3.0-9-197. BIOS Sony/Phoenix R0248E0.
  Under XP, CPUID leaf 1 reads family 5, model 4, stepping 3 (EAX 0x543) with EDX 0x0080893f: FPU, VME, DE, PSE, TSC,
  MSR, CX8, SEP, CMOV and MMX; no SSE. Transmeta's leaves run to 0x80860007 (task #2609's capture).
- **Disk:** Toshiba MK8026GAX, 80 GB, with **no 48-bit LBA** (IDENTIFY word 83 bit 10 clear): every command is
  LBA28. It aborts SET FEATURES for multiword DMA modes; UDMA 5 is its only DMA. Programmed I/O on the M5229 is
  proven byte-exact. Task #2609's DMA attempts from XP kernel drivers ended in two hard freezes (only a power cycle
  recovered) and one stall that cleared by itself; every one of them set the engine's direction backwards and ran
  beside XP's own disk driver, and both freezes followed a write to the ISA bridge's 0x79 (section "IDE DMA"). They
  don't show that DMA can't work, but a driver must start with programmed I/O and treat DMA as a separate, guarded
  step.
- **Layout:** MBR partition 1 NTFS (Windows XP Professional SP2, `C:`, bootable) at LBA 63, 0x4A89182 sectors;
  partition 2 an extended partition up to sector 0x950E4C0, holding one logical NTFS volume, `D:` (partition 5 to
  Dross; 40,007,729,152 bytes, empty but for `RECYCLER` and `System Volume Information` before Dross). The user's
  rule: the MBR, the extended partition's tables and the partition types are never changed and `D:` is not
  reformatted; GRUB's loader and menu are files on `C:` beside XP, and Dross's boot slots and data disk
  (`D:\dross\boot.img`, `data.img`, from `vaio/xp.py resident`) are files XP made on `D:`, written only inside
  their clusters (user/filedisk).
- **No port replicator.** So the RTL8139's jack and the replicator's USB port are absent; the network is a USB
  Ethernet adapter with a hub (ASIX AX88179) in one of the two body USB ports, both on the left edge.
- **Clock:** the RTC's battery is dead; the clock reads 2000-01-01 after power-up.
- **Restarts, the watchdog and the clock's alarm** (2026-12-12, runs with nobody there, `vaio/xp.py boot`):
  - The M7101's watchdog (configuration register 0xcc, as Linux's `alim1535_wdt`) resets the machine. Armed from
    GRUB for 2 minutes, it reset an idle Dross after 117 s, and POST, NTLDR and GRUB ran as after any restart.
  - Every warm restart after XP has run stops in POST at "0211: Keyboard error, press <F1> to resume", with nothing
    on the keyboard (seven of seven; the user had seen it now and then before). That includes XP's own restart and
    the watchdog's restart from the end of XP's shutdown (`vaio/xp-restart/drossrst.c`). It still happens with the
    keyboard reset and the stick stopped first, with ACPI mode handed back (SMI 0xf1), and with both OHCI
    controllers woken and reset to their power-on state (the driver's lights showed XP leaves both running in D0).
    Dross's own restart (the FADT reset register, 0xfe to port 0x64) never stops there, nor does the watchdog's
    from Dross, with or without i8042d, nor does a power-on. So the cause is still unknown. `xp.py probe` (DrossProbe,
    a read-only driver) ruled out a Simple Boot Flag (the RSDT lists only FACP and SSDT) and a warm-boot flag (XP
    leaves 0x472 at 0).
  - A switch-off clears it. The clock's alarm switches the machine on from ACPI S4 (`_S4` 4, PM1a control 0x8086,
    RTC_EN in PM1 enable 0x8002) when its day-of-month alarm is set too. That alarm is in CMOS register 0x0d's bits
    0-5 (the FADT's DAY_ALRM); the BIOS leaves 0x0d (13) there, which never matches. With only hour, minute and
    second set, a switch-off into S5 stayed off. With the day set too, S4 woke 10 s later into a clean POST (round
    trips 7 and 8). So `boot` has XP end its shutdown that way.
  - It isn't XP's alone: after Dross's usbd had taken 00:14.0 and set up what is behind it (the adapter's hub,
    2109:2817, with the AX88179, a flash drive and 2109:8817), Dross's own warm restart stopped at 0211 too
    (usb-restart-1). What survives a warm restart and trips the BIOS looks like the USB devices' state; their
    power, which a switch-off cuts, clears it. So the kernel's `end=cycle` (i586/README.md) ends a run the same way,
    and `boot` asks for it: with usbd in the kit, XP to Dross to XP needed no hand (usb-cycle-1, 236 s).
  - After a cold start the BIOS leaves 00:0f.0 with no interrupt line (255), command 0x12 and HcControl 0xc0
    (suspended), so usbd-0f can't start; under XP, and after XP's warm restarts, it is on line 9 like 00:14.0.
    00:14.0 comes up with the BIOS's keyboard emulation on (legacy register 0x119), which usbd ends (0x100).
    00:0f.0's pin A is the DSDT's `LNK5` (`\_SB.PCI0._PRT`), whose router setting is the low half of the ISA
    bridge's register 0x4a (`PIR5`, the value as Linux's `pirq_ali_set` maps it: 1 is line 9). XP leaves 0x48-0x4b at
    11 01 01 11 and 0x74 (`LNKU`, 00:14.0's) at 01: every link with a device behind it on line 9, LNK4 (slot 0x0e,
    empty) off. Every link's `_PRS` offers line 9 alone (level, active low, shared). So acpid gives 00:0f.0 its line
    before usbd starts (`acpi_runtime::links`, user/acpid/src/pc.rs).
  - On the machine after a cold start (usb-pirq-1, the switch-off and the clock's alarm before it): the links are
    on, and only the functions' Interrupt Line registers say 255. acpid found five such, all on line 9: 00:06.0
    (LNK8), 00:08.0 (LNK7), 00:0a.0 and 00:12.0 (LNK3), 00:0f.0 (LNK5): "5 functions given a line (0 links set),
    0 left without". usbd-0f then started and found the one device on 00:0f.0, a UFI reader with no medium (the
    Memory Stick slot), and said input ready; usbd-14 had the hub, the flash drive (961 MiB) and the AX88179 (link
    up, 1000 Mb/s). The kit ended by `end=cycle` and XP was back 238 s after its restart, with no hand.
- **The desktop** (2026-12-12, build 8d3070df7722, `cargo xtask install|run|stop vaio` with nobody there; logs in
  `results/vaio-c1msx-desktop-20261212/`): every service up once, no restarts (powerd, acpid, both usbd, i8042d,
  atad, filedisk, audiod, fsd, netd, dropbear, logd, resourced, settingsd, session, launcher, tray). The first
  frame 3.4 s after the kernel started, at 800x600 (the BIOS's only VBE mode; the panel is 1280x600), the Terminal
  open. The AX88179 had link at 9.2 s; DHCP from the controller (`vaio/cable_dhcp.py`) gave 192.168.77.2, and SSH
  with the build's key answered 97 s after XP went down (run 2). At 60 s: 23 MiB free of 110, CPU 26% busy at
  533 MHz, 136 wakes/s. `stop`'s reboot ended the session and switched the machine off within 7 s; XP was back
  about 130 s after it. Ping over the adapter took 107 ms: **line 9 counted no interrupts** (vitals: `line 9 0.0`,
  `line 14 9.0`), so both usbd ran on their 100 ms poll and acpid found its events "without an interrupt". Line 9
  has four owners here (acpid's SCI, both usbd, audiod), and the kernel opens a shared line only when every owner
  has answered.
  - The owner that never answered was acpid: while it waited on `bios-usb` it took the SCI's first interrupt and
    didn't answer, so the line stayed shut all session (QEMU reproduction and fix on `port/vaio-irq9`, 9ea475142;
    acpid now answers on every wake and on its 1 s look). On the machine (2026-12-12, `vaio/line9.conf`, logs and
    frames in `results/vaio-c1msx-irq9-20261212/line9-hw-1*`): 64 one-block reads from the flash drive behind
    00:14.0 took a median 5992 us (min 4300, 90th percentile 8375, one of 278 ms) where the poll gave about 100 ms;
    vitals at 60 s: `line 9 6.3`, `line 9 longest shut 142.40 ms (acpid's answer)`, `line 11 longest shut 29.46 ms
    (acpid's answer)`, nothing unanswered, no undriven function holding the line. The desktop with both fixes
    (build f7e83c0ea757, `results/vaio-c1msx-desktop-20261212/*-f7e83*`): 1280x600, first frame at 3.8 s, SSH 104 s
    after XP went down; ping 10.7 ms average over 20 (6.2-19.3), where it was 107; vitals at 60 s: `line 9 8.7`,
    `line 9 longest shut 36.39 ms (usbd-14's answer)`, 21 MiB free of 110, 62 threads, 38% busy. Still to explain, from the
    same vitals: `line 14 longest shut 4239.09 ms (atad's answer)`, `line 1 longest shut 313.28 ms` and `line 12
    longest shut 244.87 ms (i8042d's answer)`; the figures cover the whole session, the start included.
- **The panel** (2026-12-12, build 6f088fb42698, `cargo xtask install|run vaio`; logs and a camera frame in
  `results/vaio-c1msx-desktop-20261212/radeond-desktop-2*`): the BIOS drives the LVDS panel at its own timing (PLL
  8/77/4, 64969 kHz, 1688 x 640 total, 60.14 Hz) with an 800x600 picture in the middle (FP_HORZ_STRETCH and
  FP_VERT_STRETCH 0: no scaling). The video BIOS's panel table ("1280x600") has the same dividers and totals, so
  radeond takes the table's mode, 1280x600 at 65000 kHz, syncs 1432-1544 and 604-610, 60.17 Hz, and sets it on a
  surface at the end of video memory (0x50f000). The window server drew 1280x600, its first frame 3.7 s after the
  kernel started, and the camera showed the desktop filling the panel edge to edge. The first try, which refused any
  running mode smaller than the table's, kept 800x600 (`radeond-desktop-1`).
- **The panel's colours** (read from the same run's log): the BIOS left LVDS_GEN_CNTL 0x083dffa1: LVDS on, panel
  format bit 0, and frame modulation (bits 4-5) 2, four grey levels, the FRC a panel of 6 bits a channel takes (Linux's
  `radeon_combios.c` fills those bits from the panel table's setup word at offset 0x39). So the panel shows 18 bits:
  6 a channel at once, nearer 8 over time through the FRC. radeond reads that and scans out RGB565 (CRTC_PIX_WIDTH 4,
  port/vaio-pixels16): 5 bits of red and blue, a bit short of the panel, made up over area by the window server's 4x4
  ordered dither (flat 565 colours, black and white never dither); half the bytes over PCI and in video memory (1.5
  MB a frame, not 3); and the window server composes at 16 bits, its screen and window copies at half the memory
  (on vaio-vm with the Terminal open, 2.2 MiB more free; vaio.toml has the census). The first run of that radeond on
  the machine should log `radeond: the panel shows 18 bits: ...` with the table's setup word beside it.
- **The EC's speed** (2026-12-12): in two desktop starts at f7e83c0ea757 one EC transaction missed the shared EC
  driver's 50 ms limit (SPIC._STA during namespace initialization, which ended acpid's run, and BAT1._STA at 3.4 s).
  The driver then refused every later transaction on the late answer's unread byte, so 209 battery and adapter reads
  failed in 74 s and the lid and power button went too. With ff2c8567f37c (the unread byte read away, the status
  looked at before the deadline, 500 ms a transaction as Linux allows) acpid logged the slow ones: reads of 0x96,
  0xa4 and 0xa5 took 48.7, 52.4 and 31.8 ms during the start, none after, and nothing failed in the session. A
  restarted acpid waited for `bios-usb`, which init sends once (`initctl restart acpid` at ff2c8: run 2 still waiting
  after 20 s); since f4a773259 a later run that finds ACPI mode on goes on (at 42c9fa4e2: run 2 owned the EC, read
  the battery and was ready 0.3 s after the restart). In that session's first minute line 9 was shut
  once for 1013 ms on acpid's answer, during its start; 13.75 ms (usbd-14) the minute after. atad's "longest shut"
  (5.8 s) is the gap between disk commands: it answers its last interrupt when it next waits, by design, and line 14
  is edge-triggered and only its own.
- **Battery and AC.** Once the USB drivers own both controllers, the EC's `_REG` sets `ECOK`. `BAT1` and `ACAD` then
  read through the EC rather than the BIOS's SMI mailbox: EC 0x81 bit 0 is pack present, bit 2 adapter online.
  `BAT1._BIF` reports mWh, not mAh. `_BST` turns signed EC current into rate magnitude in mW and preserves the unknown
  rate (0xffff becomes 0xffffffff). Charge percentage is remaining / last full; powerd's signed mA comes from rate
  and measured voltage, negative if discharging. In the operator's 20261213T054940Z boot, the first batch took
  298 ms and reported 100%, 12525 mV, 7 mA, online and charging. This is a reading from the machine, not a
  calibration or evidence of an AC disconnect.

  acpid formerly made each poll a new timed reading but changed its generation only on Notify. Two different
  readings of that generation are invalid to powerd, which retires the source until restarted. With `5843fd8ba`,
  each new AML batch gets its own generation; replies for five seconds can reuse the original batch unchanged.
  AC or battery Notify expires it sooner. A steady pack does not need an interrupt to stay fresh. From the
  ordinary shell, `cat /dev/kmsg | grep 'powerd: ACPI sample'` follows the validated samples (one per minute;
  stop with Ctrl-C). Compare `started_ns` and `generation`, not just percentage. A field is known only if its
  bit is set in `valid`; `flags` bit 10 is adapter online and bit 8 system charging.

  `cargo test -p acpi-runtime --test vaio_c1msx` exercises these methods and `_Q50`/`_Q51` on this DSDT with
  modelled EC values. A timeout reading EC 0x81 during the battery's `_STA` makes uACPI omit the device in that
  discovery pass; a later pass finds it. acpid retries missing battery/adapter discovery on this Sony. The ordinary
  vaio-vm graph can check service restart and absence of fabricated measurements, not battery readings.
- **Dross resident on D:** (2026-12-12, build 42c9fa4e2ba9; logs in
  `results/vaio-c1msx-resident-20261212/`). `vaio/xp.py resident` from XP laid out `D:\dross\boot.img` and
  `data.img` (boot.img in 2 pieces on the disk, which filedisk serves) and made GRUB's default Dross from D:; after
  `xp.py restart` Dross answered SSH with 38.6 s of uptime. From then on `cargo xtask install vaio` found the build in
  the boot slot ("already the VAIO's boot image") and `cargo xtask run vaio` restarted it over SSH, ready 53 s after
  the reboot, with no XP: GRUB's command line `restart=cycle dross-boot-slot=boot`, ali-watchdog left the M7101
  stopped (not a trial), boot-update "nothing pending". The vitals at 60 s: 15 MiB free (21 at f7e83, which had no
  filedisk for D:, boot-update, ali-watchdog or the bridge's driver), 76 threads, 34% busy, the CPU at 367 MHz.
- **IDE DMA reads** (stage 2, `results/vaio-era-20261212/ide-dma-2-1-screen/`, frames 334, 394 and 418).
  The Toshiba disk on the ALi M5229 read 131072 sectors at Ultra DMA 5 and every byte matched programmed I/O.
  The separate 64 MiB timed read reached 35.65 MB/s at 36% CPU busy (8.78 MB/s for stage 0 programmed I/O).
  The survey passed 6/6. At shutdown atad reported 1095 DMA operations, no resets or retries, and bus mastering
  off. This proves sustained reads, not writes, and is not a measurement of application launch time.
- **Physical desktop response** (same `7d54815ee` desktop; `results/vaio-c1msx-takeover-20261212/physical-perf-7d54815ee-1`).
  10900 trace records, none lost. Injected-key to estimated last damaged scanline p95 24.34 ms; scroll 18.73 ms;
  drag 57.89 ms; pointer to hardware-cursor update 0.32 ms. Scanline timing is an estimate, not a light sensor
  measurement. Idle free memory 48552 KiB; idle CPU busy 9.2%; warm Terminal first frame 1.43 s.
  Drag, idle and warm launch missed the 33 ms, 5% and 0.5 s goals respectively.
- **Radeon M6 desktop acceleration** (`results/vaio-c1msx-takeover-20261212/render-abba-1/physical-radeon.md`).
  Four fresh starts on the physical machine, control `f3df25653` / engine `cfc9eba2e` / engine / control.
  Same binaries with just the session's VRAM engine grant changed. `python3 vaio/perf/perf.py run --target vaio
  --slow 3 --scenarios typing,drag,pointer,launcher` measured drag p95 58.56 / 36.91 / 37.47 / 56.79 ms;
  missed refreshes 97 / 55 / 56 / 105. CPU busy during drag fell from 57.6–58.7% to 48.2–48.4%.
  Typing did not improve. Both accelerated samples still missed the 33 ms drag goal.
- **Shell launch wakeup** (`results/vaio-c1msx-takeover-20261212/physical-launch-1`). On one boot of
  `7d54815ee`, run `python3 vaio/perf/perf.py run --target vaio --slow 3 --scenarios apps --apps
  terminal,notepad,settings,terminal,terminal` before and after shipping the launcher from `6db123e30`
  through `desktop/tools/ship.py`. Service run 2 was verified shipped. Median warm first frame for Terminal
  (three launches each) fell from 1348.8 to 482.1 ms. Single warm samples: Notepad 1891.0 → 933.7 ms,
  Settings 2230.8 → 1344.2 ms. No cold-start comparison: both runs shared a boot and its caches.
- **IDE writes, physical scratch test** (`results/vaio-c1msx-takeover-20261212/`, `scratch-pio-1-screen`
  frames 366, 456, 486 and 510; `scratch-dma-1-screen` frames 340, 696, 948 and 1092).
  On a separate 192 MiB ext4 image on D:, programmed I/O wrote and synced 64 MiB in 9.704 s and
  read and compared every byte in 12.621 s, both at 99% CPU busy. The 32 MiB check also passed;
  both files were removed, the filesystem unmounted cleanly and XP's resident data file was unchanged.
  The first DMA write trial did **not** reach a write. While atad was qualifying reads against PIO, filedisk
  timed out waiting for RESET and the filesystem never mounted. The 515 DMA operations accounted for all
  131072 read sectors. No timed files were written; at shutdown the drive was flushed, parked and quiet,
  with no resets or resends and bus mastering off.
- **IDE DMA writes and resident startup** (`results/vaio-dma-20261213/qual-desktop.log`, `b2382b2d4`).
  After the delayed provider fix, the physical ALi M5229 and Toshiba MK8026GAX proved 131072 sectors
  by matching each DMA read against PIO. The first 32768 sectors written by DMA were read back in PIO
  before acknowledging each command. The writes alone took 832807 µs and the separate PIO check
  3066576 µs. Before serving the desktop, filedisk wrote, flushed and checked a disposable NTFS file on
  D: with guards at each end. 32 MiB: 5792806 µs write including the PIO check, 1806182 µs full compare.
  64 MiB: 4684737 µs write, 3587842 µs full compare. These are not ext4 file-speed timings. The guarded
  benchmark exists only on `measure/vaio-dma-disposable`; see `test/vaio-dma-qualified-ntfs` for its
  synthetic disk regression tests. The desktop enables the same atad mode with only its normal clients.
  On every atad start the driver checks reads again before exposing the disk, and checks the first 16 MiB
  of actual writes. A read proof failure blocks publication; a write mismatch ends DMA and requires verified
  PIO repair. The driver never writes a pattern to a user file to qualify DMA.
- **Resident disk acceptance** (`49060bcb6`, `results/vaio-dma-20261213/`). The installed desktop, with no
  scratch benchmark or dependency on the test file, confirmed 63 s from restart. On the normal `/disk`
  filesystem both 32 and 64 MiB files matched host SHA-256 after sync (`resident-fs-roundtrip.log`).
  The Toshiba's first 32826 sectors written by DMA matched independent PIO readback. After `sync` and
  `initctl restart atad`, the old driver reported flushed, parked, quiet, bus mastering off, memory
  returned, 8349 DMA commands and zero retries or resets. The new driver verified 64 MiB again. Neither
  filedisk nor fsd restarted. A fresh 256 KiB file synced and read back unchanged (`driver-restart.log`).
  `python3 vaio/perf/perf.py run --target vaio --slow 3 --scenarios idle,typing,output,scroll,clear,drag,pointer,launcher,apps
  --apps terminal,notepad,settings` recorded 11251 events, none lost. Over 90 s idle CPU was 6.6%
  vs 9.7% at `ced3194be`; this comparison includes both disk and Terminal changes.
- **The Raspberry Pi bridge** (same run): a Pi Zero 2 W as a USB CDC-ECM gadget (1d6b:0104) in the AX88179's hub at
  port 1.4. usbd-14 set it up in 45 ms on `ethernet2` beside the AX88179 on `ethernet`; the gadget said 12 Mb/s; netd
  had DHCP 192.168.78.28/24 from the Pi 8.7 s after the kernel started, with its DNS. From the VAIO: the Pi 31 ms
  (4/4), 1.1.1.1 70 ms through the Pi's Wi-Fi, example.com resolved and fetched with wget, the cable to pinkerton
  26 ms at the same time; no bad or dropped frames in the driver's 5 s counts.
- **The hardware cursor** (2026-12-12, port/vaio-radeon-accel's kit at f2b8f752f, merged a602bebaa; camera frames in
  `results/vaio-radeon-accel-20261212/cursor-1*`): radeond's cursor shapes in ARGB at the end of video memory showed
  the arrow at (200,100), the resize arrows cut off at the top-left corner (the hotspot clipping), the arrow at
  (1000,500), the same arrow still there after radeond's restart and after its crash, and no pointer after the
  release, in that order, with no black square or jumble (so the image is read in the right mode).
- **The camera chip** (2026-12-12, port/vaio-camera's stage 1 kit; camera frames in
  `results/vaio-c1msx-camera-20261212/camera-1*`): the MB86393 at 00:0a.0 (10cf:2011) answered in D0 on line 9, its
  GPIO read 0xc8e7beba after the reset, and in 70 s on the shared line it raised none of the line's 205 wakes (all
  other devices'), so a camera driver that answers line 9 doesn't steal or lose anyone's interrupt. Every check
  passed. Stage 2c then measured the read-to-acquire mailbox and identified the SAA7115. Capture is stages 3–4.
- **Bluetooth** (2026-12-12, the installed desktop after XP with the machine's Bluetooth slider at ON;
  `results/vaio-c1msx-resident-20261212/kmsg-bt-switch-on.log`): the module (044e:3001) is on **OHCI 00:0f.0 root
  port 2**, beside the Memory Stick reader on port 1, as XP's registry also says (its root hub's parent is PCI device
  15, function 0). Powered at the start, it enumerated 2.1 s after the kernel started: full speed, class e0/01/01,
  interfaces e0/01/01 (HCI), e0/01/01 (SCO) and fe/01/00 (DFU, a CSR BlueCore's). usbd had no driver for it; 0.11 s
  later acpid's SPIC start switched Bluetooth off (its default, `%bluetooth=on` to change), and usbd-0f saw the port
  drop and removed the device. Later, the bt-1 kit exercised power and discovery twice: see the support table above.
- **LongRun** (2026-12-12, `vaio/longrun.conf` at 564ba695b, no display driver; crops and frames in
  `results/vaio-era-20261212/longrun-1-*`): five speeds 367-867 MHz, the kernel's boot window 0-100% leaning to
  performance (powerd: "power source not known"). LongRun alone took a fully loaded CPU from 367 to 867 MHz in a median
  86.37 ms (84.49-97.72, 5 of 5; 533 at 18.83, 667 at 45.64, 800 at 71.96 ms) leaning to performance and 116.99 ms
  (116.57-126.45) leaning to economy, and never climbed for keystroke-sized work: 5 ms of work at 867 MHz every 100 ms
  took a median 11.72 ms, about 867/367 times 5 ms, the speeds read after it 367 MHz 24 times and 533 6 times (26 and 4 leaning to economy). With
  powerd's hold, an input at idle reached 867 MHz in a median 2.66 ms (1.71-3.75, 5 of 5) and under full load 2.34 ms
  (1.45-5.13); the same 5 ms of work took 4.95 ms (4.94-7.13), at 867 all 30 times, 2.4 times sooner; the hold let go
  after 1504.48 ms (1502.08-1505.51). The hold's own reading of the speed every 0.1 ms didn't reach 867 MHz in 2000 ms
  without an input, so those times are the hold's. Idle, under either leaning: 99.9% of the time at 367 MHz, 2 speed
  changes a minute, the floor held 0.0%, 19.9 wakes/s from halt, all of them the timer.
- **OHCI:** XP keeps its descriptors below 1 MiB. Descriptors injected beside XP's driver halted; with Dross owning
  the controller alone this says little, but every field must be a physical address.
- **PCI** (XP's `Enum\PCI`, IDs and revisions; every function with Sony's subsystem 104d:80ec except the ISA bridge
  and 1279:0395): 1002:4c59 Radeon, 104c:8023 FireWire, 10b9:1533 ISA bridge, 10b9:5229 rev c4 IDE, 10b9:5237
  rev 03 OHCI, 10b9:5451 rev 02 audio, 10b9:5457 modem, 10b9:7101 PMU, 10cf:2011 camera, 10ec:8139 rev 10, 1180:0475
  rev 80 CardBus, 1279:0395 (XP has met rev 02 and rev 03), 1279:0396, 1279:0397. The same set as the C1MHP's, so
  the inventory below stands; BARs still come from config space.
- **USB devices XP has met:** 054c:0069 "Sony Memory Stick Reader/Writer" (internal), **044e:3001 "USB Bluetooth
  Driver (CSR)"** (the internal module), 0b95:1790 AX88179 Ethernet behind 2109:2817 (VIA Labs "Generic USB Hub";
  2109:8817 is the same hub's billboard device), and passing visitors: sticks, an HP printer, a Canon scanner, an ATI
  TV Wonder.
- **Disks XP has met:** the Toshiba above, and a Hitachi DK23EA-60 (the machine's earlier disk).
- **ACPI devices** (XP's `Enum\ACPI`): ACPI0003 AC adapter, PNP0C0A battery, PNP0C0C power button, PNP0C0D lid,
  PNP0C0B fan, PNP0C09 embedded controller, thermal zone, SNY5001 "Sony Notebook Control", SNY6001 "Sony
  Programmable I/O Control" (the SPIC), and SNY9004 "Sony Stick-type Pointing Device". The DSDT's `MSE0` gives
  SNY9004 with compatible ID PNP0F13 and IRQ 12, and `KBC0` (PNP0303) ports 60/64 and IRQ 1: the stick is a PS/2
  mouse on the i8042 under Sony's own ID.
- **ACPI tables:** in `acpi/tests/vaio-c1msx/`, exported from XP's registry with `vaio/xp.py acpi`. DSDT revision 1,
  14289 bytes, OEM SONY "E0", with `_S0`, `_S3`, `_S4`, `_S5` (sleep type 5), the EC at `\_SB.PCI0.ISA.EC0`, `SPIC`,
  `SNC` and `\_OSI` calls. FADT revision 2 (132 bytes): SCI 9, SMI command port 0xb1 with ACPI_ENABLE 0xf0, PM1a
  event 0x8000, PM1a control 0x8086, PM2 control 0x8030, PM timer 0x8008, GPE0 at 0x8018 (16 bytes), reset by 0xfe to
  I/O port 0x64, century register 50, boot flags 0x2 (an i8042 is present). `acpi/tests/vaio_c1msx.rs` checks the
  kernel's parsing of them.

## Where the facts come from

No `lspci` or `dmesg` from a C1MSX was found. What is confirmed for the C1MSX itself comes from Sony Japan's spec
sheet and manual [S1][S2] and one owner's PCI dump of the camera encoder [S3]. Everything else is from its siblings,
mainly the European PCG-C1MHP (the C1MSX is the Japanese version of the same generation), whose complete `lspci -vv`,
`dmesg` and `/proc/cpuinfo` are on the kernel list [S5][S6]. The camera encoder's dump has the same IDs, the same
BARs and the same Sony subsystem ID (104d:80ec) as the C1MHP, and the C1MHP, C1MV, C1MRX and C1MZX all list the
same fifteen PCI functions at the same addresses, so the C1MHP's inventory is taken as the C1MSX's until the
machine says otherwise.

The **Evidence** column says which: `C1MSX` (Sony's documents or the owner's dump) or `sibling`.

## What shapes the port

- **A 32-bit CPU with no SSE.** Transmeta Crusoe TM5800, 867 MHz. It has `fpu vme de pse tsc msr cx8 sep cmov mmx`
  and Transmeta's `longrun lrti`. It has no PAE, PGE, MTRR, PAT, local APIC, machine check, CLFLUSH, FXSR, SSE,
  SYSCALL, NX or long mode. CPUID's highest basic leaf is 1. Family reads 6 on one sibling and 5 on another (firmware
  can set it), so features are tested by their bits, never by family.
- **One interrupt controller pair and one line for all of PCI.** Two 8259s, no APIC of either kind, no MADT. Every
  PCI function is on IRQ 9, shared with the ACPI SCI. IDE is on 14, the keyboard on 1, the stick on 12, Sony's
  programmable I/O controller on 11, the RTC on 8.
- **Timers:** the 8254, the RTC, and a 32-bit ACPI PM timer at port 0x8008. No HPET table. The TSC is documented as
  counting at the nominal rate whatever LongRun does [S26], but one sibling calibrated it at two different rates on
  two boots [S15]: measure it.
- **RAM: 112 MB visible on ours (above).** 128 MB soldered and a slot for a module, at most 384 MB [S1]. The Code Morphing
  Software keeps the top 16 MB; that range is missing from the BIOS memory map rather than marked reserved, so PCI
  memory must never be assigned just above the map's end (a sibling's CardBus bridge was put there by Linux 2.4)
  [S12]. Host bridge config 0x4A-0x4B has bits 31-16 of where it starts [S27].
- **BIOS boot.** Phoenix BIOS, PCI BIOS 2.10, config mechanism 1, ACPI 1.0 (`PTLTD`), APM 1.2 that worked for nobody.
  It boots the internal disk, Sony's USB floppy drive and three Sony CD drives (two i.LINK, one PC Card) [S2];
  siblings were also PXE-booted. There is no serial, parallel or infrared port [S1].
- **Code Morphing.** Transmeta advises against self-modifying code and against code and data sharing a page, and
  says there is no write-combining [S28].

## Inventory

| Device | Chip | PCI ID @ address (sibling) | Resources (sibling) | Linux driver | Linux status and quirks | Evidence |
|---|---|---|---|---|---|---|
| CPU | Transmeta Crusoe TM5800, 867 MHz; L1 64K+64K, L2 512K | | | `arch/x86/kernel/cpu/transmeta.c`; LongRun: `drivers/cpufreq/longrun.c` | works | C1MSX [S1][S2]; flags sibling [S5] |
| Host bridge | Transmeta virtual north bridge | 1279:0395 @00:00.0, 1279:0396 @00:00.1, 1279:0397 @00:00.2 | mem e8000000 (1 MB) | none needed | | sibling [S5] |
| South bridge | ALi M1535+ (says M1533) | 10b9:1533 @00:07.0 | PIRQ router | `arch/x86/pci/irq.c` (ALi router) | **never write config 0x79** (hangs the machine) | sibling [S5][S9] |
| Hard disk | ALi M5229 IDE rev c4, UDMA100; 40 GB 2.5" disk | 10b9:5229 @00:10.0, prog-if a0 | legacy 1f0/3f6, IRQ 14; bus master I/O 1400 | `drivers/ata/pata_ali.c` | works; 2.4's `alim15x3` hung on the 0x79 write; the C1MRX ran UDMA(100) without it [S10] | sibling [S5]; disk C1MSX [S1] |
| USB | two ALi M5237 OHCI (USB 1.1), two ports each | 10b9:5237 rev 03 @00:0f.0 and @00:14.0 | mem e8103000 and **000e0000**; IRQ 9 | `drivers/usb/host/ohci-pci.c` (+ BIOS handoff in `pci-quirks.c`) | works; take both from the BIOS early | sibling [S5][S6]; one port on the body and one on the replicator C1MSX [S1] |
| Video | ATI Mobility Radeon M6 LY (RV100), PCI, 8 MB | 1002:4c59 @00:0c.0 | FB f0000000 (128 MB BAR), I/O 2800, MMIO e8110000 (64K), IRQ 9 | `drivers/video/fbdev/aty/radeon_base.c`; DRM `drivers/gpu/drm/radeon` | works; reports 0 MB of video memory (assume 8); DDC fails, panel comes from the video BIOS table; needs re-POST after S3 | sibling [S5][S8]; "MOBILITY RADEON-M, 8 MB" C1MSX [S1] |
| Panel | 8.9" 1280x600 TFT | | | timing from the video BIOS panel table | no published modeline | C1MSX [S1]; sibling [S22] |
| Keyboard, stick | i8042 interface of the embedded controller (Hitachi H8S/2149) | ACPI PNP0303; stick SNY9004 (compatible PNP0F13) | ports 60/64, IRQ 1 and 12 | `i8042`, `atkbd`, `psmouse` | works; plain PS/2 mouse | IDs and resources C1MSX (DSDT); sibling [S5][S6][S15] |
| Jog dial, Fn keys, capture button, Bluetooth power | Sony programmable I/O controller (SPIC), `sonypi` type 2 | | I/O 1080 and 1084, IRQ 11 | `drivers/char/sonypi.c`, `drivers/platform/x86/sony-laptop.c` | works; shares the EC's ports with ACPI | sibling [S6][S12][S15] |
| Embedded controller | ACPI EC (the H8S) | | ports 62/66, GPE 1 | `drivers/acpi/ec.c` | brightness, battery, fan, temperature registers | sibling [S12][S15] |
| Battery, AC, lid, power button, thermal | ACPI objects (BAT1, ACAD, LID, PWRB, ...) | | SCI on IRQ 9 | ACPI battery, AC, button, thermal | works; APM unusable; power-off needs ACPI | sibling [S12][S18] |
| Power management | ALi M7101 PMU | 10b9:7101 @00:11.0 | I/O 8000-803f, 8040-805f | ACPI core | PM timer at 8008 | sibling [S5][S15] |
| Audio | ALi M5451 with a Yamaha YMF753 AC'97 codec | 10b9:5451 rev 02 @00:06.0 | I/O 1800, mem e8100000, IRQ 9 | `sound/pci/ali5451/ali5451.c` | works | sibling [S5][S8] |
| Ethernet | Realtek RTL8100BL (says RTL-8139C); the jack is on the port replicator | 10ec:8139 rev 10 @00:0b.0 | I/O 2400, mem e8102800, IRQ 9 | `8139too` | works | sibling [S5]; replicator jack C1MSX [S1] |
| FireWire | TI TSB43AB22 OHCI-1394, S400, one 4-pin port | 104c:8023 @00:09.0 | mem e8102000 (2K), e8104000 (16K), IRQ 9 | `drivers/firewire/ohci.c` | works; two siblings have 104c:8021 | sibling [S5][S11]; port C1MSX [S1] |
| CardBus | Ricoh R5C475, one Type II slot | 1180:0475 rev 80 @00:12.0 | mem 10000000, IRQ 9 | `yenta_socket` | works | sibling [S5]; slot C1MSX [S1] |
| Memory Stick | internal USB reader (Sony MSC-U03) | USB 054c:0069 | internal USB port | `usb-storage` with an `unusual_devs.h` entry: UFI over control/bulk, single LUN | works with the entry; hung 2.4 without it | sibling [S8]; slot C1MSX [S1] |
| Bluetooth 1.1 | USB module, CSR-based | USB 044e:3001 | internal USB port | `btusb` | off the bus until powered through the SPIC | USB ID and CSR C1MSX (XP's device list); sibling [S23][S8]; built in C1MSX [S1] |
| Modem | ALi M5457 AC-link soft modem | 10b9:5457 @00:08.0 | mem e8101000, I/O 1c00, IRQ 9 | **none in mainline** (out-of-tree Smart Link `slmodem` only) | unsupported | sibling [S5][S8] |
| Camera and MPEG-2 encoder | Fujitsu MB86393 with a Philips SAA7115 | 10cf:2011 @00:0a.0, class 0480 | I/O 2000, mem e8200000 (1 MB), IRQ 9 | **none**: `meye` never supported this chip (it drove the older Kawasaki one) and left mainline in 6.3 | unsupported | C1MSX [S3]; sibling [S5][S6] |
| TV tuner (in the bundled port replicator), bundled wireless LAN PC card | not identified | | | | | C1MSX [S1] |

BARs are whatever the BIOS assigned and differ between siblings: read them from config space.

## Quirks a driver has to know

1. **ALi IDE.** Linux 2.4's `alim15x3` wrote ISA bridge config 0x79 and locked up the C1MV, C1MRX and C1MHP
   [S9][S10][S8]. `pata_ali` skips it when the north bridge isn't ALi's. A driver here never writes the ISA bridge.
   In programmed I/O atad leaves the BIOS's timings alone; only with `%dma=once`, `reads` or `udma` does it set the
   M5229's FIFO and Ultra DMA timing registers (0x4a, 0x4b, 0x53, 0x54-0x57) as `pata_ali` does for revision C4,
   never the PIO timings (0x58-0x5b). Section "IDE DMA" has the rest.
2. **EC and USB legacy emulation.** With ACPI on and no OHCI driver, reading the battery produced spurious
   keystrokes; with USB loaded, `sonypi`'s direct EC reads failed [S6]. Both drivers were using ports 62/66. Take
   both OHCI controllers from the BIOS first (this ends its keyboard emulation), and let one program own the EC.
3. **Radeon M6.** Reports 0 MB of video memory; assume 8 MB as `radeonfb` does [S8]. DDC fails, so the panel comes
   from the video BIOS at C000:0 ("Panel ID string: 1280x600") [S22]; the table's layout is in
   `radeon_get_panel_info_BIOS` (`drivers/video/fbdev/aty/radeon_monitor.c`). The picture sat a few millimetres high
   until both syncs were driven active-high [S8][S21]. DPMS doesn't switch the backlight off [S8]. XFree86 logged
   `PLL parameters: rf=2700 rd=60 min=12000 max=35000; xclk=16600` and a 65 MHz clock for the panel mode [S22].
4. **Hidden RAM** (above): PCI memory goes above installed RAM, not above the memory map's end. `e0000-e3fff` is in
   no memory map entry, and the BIOS parks the second OHCI's BAR there [S5][S15].
5. **SPIC, type 2** (`drivers/char/sonypi.c`). Set up through the EC: register 0x9d = port high byte, 0x9c = low
   byte, 0x9b = IRQ select (0x80 = IRQ 11). Ports tried are 1080, 10a0, 10c0, 10e0; the second port is base + 4 and
   its bit 1 is "busy". Events: data = `inb(base)`, type = `inb(base + 0x12)`. Bluetooth power is call 0x96.
   Measured (2026-12-24): the event registers keep the last event until the next one, so polling without the interrupt
   loses nothing; bit 0 of the type means "not read yet". Capture button: type 6x, data 05 half pressed, 07 pressed, 01
   half released, 00 released, unchanged while held. Jog dial: type 1x, data 40 pressed, 00 released, 01 and 1f turned.
   Brightness is EC register 0x96, the battery EC 0xa0-0xb2.
6. **Memory Stick reader** needs UFI over control/bulk and single LUN.
7. **Camera.** Early work [S3] traced the camera, decoder and MB86393 over I2C and GPIO. On this machine Dross stage 2c measured a SAA7115 (`1f7115d0e` at 0x42) and 40/40 mailbox replies; that is control-path evidence, not a picture. The
   BIOS leaves the device with I/O and memory decoding off [S5]. What the chip needs, from Sony's XP driver, and
   Dross's driver for it (`user/mb86393`) are in `vaio/CAMERA.md`.
8. **Suspend.** ACPI offers S3, S4 and S5 [S12]. S3 resume worked on Linux 2.6.10 apart from the Radeon re-POST
   [S8] and failed on FreeBSD [S15].

## IDE DMA

**What was tried before** (task #2609, 2026-12-12): Windows XP kernel drivers (`hardware/dumptools/` in the
transmeta-exploration project), each started while XP's own IDE driver owned the channel, spinning with interrupts
off, with no watchdog armed.

- `cmside2`: one READ and one WRITE DMA. The read came back zeros; the machine stopped answering and was back a minute
  or two later with no power cycle: a stall.
- `cmsidediag` (tests E1-E16, reads only) ran to its end. Under XP: PCI command and status 0x02900005, bus-master
  ports at 0x1400 with status 0x00 (neither "DMA capable" bit set), the secondary channel's engine all ones; config
  0x4a 0x20, 0x4b 0xc1, 0x53 0x8b, FIFO 0x54 0x55 (programmed I/O), Ultra DMA 0x56 0x0f (mode 5); IDENTIFY word 88
  0x203f (Ultra DMA 5 set). Its DMA reads moved nothing or ended with status 0xd1 (BSY DRDY DSC ERR as Status: the
  disk still busy, likely). E16 read the ISA bridge's 0x79 as 0x80, set bit 1, and read back 0xff.
- `cmsdiga2` (the same with gated reads, E17 and E18): hard freeze, no log.
- `cmsmin1`: 0x79 |= 0x02, then one 512-byte READ DMA: hard freeze.

What they got wrong, from their sources: Bus Master Command bit 3 backwards in every command (0x01 for a disk read;
bit 3 set means the engine writes memory, which a disk read needs: SFF-8038i section 2.1, and libata's
`if (!rw) dmactl |= ATA_DMA_WR`); Start set before the ATA command everywhere but E15 (the specification and libata
start the engine after it); the FIFO left at programmed I/O under Ultra DMA timing; 0x79 written in the same run
before both hard freezes (the write that hung 2.4 on the C1MV [S9], and which `pata_ali` makes only beside ALi's own
north bridge); and XP's driver on the same channel throughout. "Revision 0xa0" in that session's notes is the
programming interface byte; the chip is revision c4. No log shows which access hung. The C1MRX, with this machine's
Transmeta north bridge (1279:0395) and an M5229 at c4, ran its disk at UDMA(100) under 2.4 once the 0x79 write was
taken out [S10].

**atad's way, a stage at a time** (user/atad/src/main.rs, `%dma`): the setup is `pata_ali`'s for revision C4 beside
a north bridge that isn't ALi's (0x4a |= 0x20, 0x4b |= 0x09, 0x53 |= 0x01, the primary engine's simplex bit cleared,
the cable read from 0x4a, FIFO 0x08 and Ultra DMA timing per disk, the controller before SET FEATURES, a latency
timer below 16 raised to 64 as `pci_set_master` does), never the ISA bridge; each command goes table, direction with Start clear, ATA command, Start, and only the engine is read until it
latches the interrupt or the command's 30 s are up, as libata does; and before any request goes by DMA each disk's
first sectors are read both ways and must match byte for byte, or DMA ends for the run. The first three kits (stages 0–2) run without USB
drivers (so a watchdog restart after a hang doesn't stop at "0211"), with the M7101 watchdog armed and the disk never
written, and puts each step that could stop the machine on the screen before it takes it:

0. `vaio/ide-dma-0.conf`, `%dma=survey`: the controller's configuration and the engine's registers read, what the
   setup would write said, nothing written; 64 MiB timed in programmed I/O with the processor's busy share.
1. `vaio/ide-dma-1.conf`, `%dma=once`: the setup and one READ DMA of sector 0 against programmed I/O; then
   programmed I/O.
2. `vaio/ide-dma-2.conf`, `%dma=reads %dma-proof=131072`: 64 MiB proven both ways, then 64 MiB timed by DMA.
3. `vaio/ide-dma-3-pio.conf`, then `vaio/ide-dma-3.conf` (`%dma=udma %dma-proof=131072 %dma-write-proof=32768`):
   writes, only into `D:\dross\data.img`'s own clusters. atad's only client is filedisk, which writes only inside the
   file's clusters (as on the desktop's line); a write's sector address is the same by DMA as in programmed I/O. fsd
   mounts data.img and file-speed writes a 32 MiB file and then a 64 MiB one through it, each synced, read back,
   compared and removed. The first 16 MiB written by DMA are each read back in programmed I/O before the request is
   answered; sectors that read back other than asked end DMA and are written again in programmed I/O. The
   programmed-I/O run comes first: its file-speed lines are what stage 3's are compared with.

**CMS capture kit:** `vaio/cms-dump.conf` tests the period report that an IDE controller can fetch TM5800 CMS memory
which x86 loads cannot see (https://www.realworldtech.com/crusoe-exposed/3/). It targets only the observed
0x07000000-0x08000000 range. atad parses the disk's MBR and extended-partition chain and selects a 255-sector scratch
range after every partition and a 16-sector guard (0x950e4d1 on this disk). It PIO-saves that range, proves the
ordinary host-memory-to-disk DMA direction there, writes one physical-memory chunk at a time and PIO-reads it back,
then ends DMA and PIO-restores, flushes and verifies the saved range. Only after restoration passes does `cms-save`
receive read-only memory and exclusively create `cms-4.3.0-9-197.bin` and its report inside `D:\dross\data.img`; it
syncs, reopens and compares each file. Unit tests cover a full multi-chunk capture, control mismatch, physical bus
failure, and restore mismatch.

**CMS result (2026-12-13):** two cold-boot runs completed without a disk difference and produced identical 16 MiB
files containing only `ff` (SHA-256 `dffab0dd410657cb30c7b2fd7f2586a4792e8472e58882b3532581f8111a646d`). The
second run recorded host TOM 0x0700, unchanged IDE PCI status 0x0290, and bus-master status 0x20 to 0x24: the transfer
completed without the engine's failure bit, but the protected range was returned as ones. The vendor CMS MSR mailbox
was then tested read-only and likewise exposed no resident CMS image. `vaio/CMS.md` has the exact evidence, updater
format and the recovery-first path toward booting a modified CMS.

**On the machine** (2026-12-12, kits from port/vaio-era run by the integrator; crops in
`results/vaio-era-20261212/ide-dma-{0,1}-1-*`): stages 0 and 1 passed, with no freeze and XP back without a hand
each time (294 s, 287 s).

- Stage 0, after a switch-off and the BIOS's start (`xp.py boot`): PCI command 0x0005 (I/O, bus mastering on),
  status 0x0290, latency timer already 64, BAR4 0x1401, line 255 pin 1. 0x4a 0x20, 0x4b 0xc1, 0x53 0x81, FIFO 0x54
  0x09, Ultra DMA 0x56 0x0f: 0x53 and 0x54 differ from what `cmsidediag` read under XP (0x8b, 0x55). The primary
  engine: command 0x00, status 0xa0 (simplex and drive 0 DMA-capable set), table 0x0009b368; the secondary's all
  ones. 0x4a bit 0 reads 0: an 80-wire cable as pata_ali reads it. The disk: words 49 0x2f00, 53 0x0007, 63 0x0007,
  88 0x203f (Ultra DMA 5 set). 64 MiB read from the start in programmed I/O: 7643 ms, 8780 kB/s, the processor 99%
  busy.
- Stage 1: the setup wrote 0x4b 0xc1 to 0xc9 (0x4a and 0x53 already as pata_ali wants them) and the master's timing
  0x54 0x09 to 0x08, 0x56 0x0f kept; sector 0 by DMA matched programmed I/O. Its times, DMA 1206 us and programmed
  I/O 58431 us, are one sector each, the DMA read right after the programmed one of the same sector: they say how long
  the disk took to answer, not how fast either moves data, and one pair doesn't say why the first took 58 ms. Then
  the controller back to programmed I/O, pata_ali's way for an ATA disk (FIFO nibble 0x05, Ultra DMA nibble 0: 0x54
  0x05, 0x56 0x00, not the BIOS's 0x09 and 0x0f), and 64 MiB in programmed I/O took 7649 ms, 8772 kB/s, 99% busy,
  against stage 0's 7643 ms under the BIOS's values: no difference that matters to programmed I/O.

DMA becomes the desktop's default only after the stages pass on the machine, and only by the integrator's merge.

## Reference boot log (C1MHP, Linux 2.4.20-pre10) [S5]

```
BIOS-e820: 0000000000000000 - 000000000009b000 (usable)
BIOS-e820: 000000000009b000 - 00000000000a0000 (reserved)
BIOS-e820: 00000000000c0000 - 00000000000d0000 (reserved)
BIOS-e820: 00000000000dc000 - 00000000000e0000 (reserved)
BIOS-e820: 00000000000e4000 - 0000000000100000 (reserved)
BIOS-e820: 0000000000100000 - 000000000eef0000 (usable)
BIOS-e820: 000000000eef0000 - 000000000eefc000 (ACPI data)
BIOS-e820: 000000000eefc000 - 000000000ef00000 (ACPI NVS)
BIOS-e820: 000000000ef00000 - 000000000f000000 (usable)
BIOS-e820: 00000000fff80000 - 0000000100000000 (reserved)
CPU: Processor revision 1.4.1.0, 867 MHz
CPU: Code Morphing Software revision 4.3.0-9-197
CPU:     After generic, caps: 0080893f 0081813f 0000004e 00000000
mtrr: detected mtrr type: none
PCI: Using IRQ router ALI [10b9/1533] at 00:07.0
PCI: No IRQ known for interrupt pin A of device 00:10.0.
ALI15X3: chipset revision 196
ide0: ALI15X3 Bus-Master DMA disabled (BIOS)

flags           : fpu vme de pse tsc msr cx8 sep cmov mmx longrun lrti

  0:      64839          XT-PIC  timer
  1:        487          XT-PIC  keyboard
  2:          0          XT-PIC  cascade
  8:          3          XT-PIC  rtc
  9:       4414          XT-PIC  acpi, eth0, Ricoh Co Ltd RL5c475, ALi Audio Accelerator
 12:        993          XT-PIC  PS/2 Mouse
 14:       9315          XT-PIC  ide0
```

## Open firmware and accessory questions

- Its BARs and IRQ routing as Dross sees them; what CPUID shows before Dross unhides the BIOS's mask.
- Which VBE modes the video BIOS offers beyond what GRUB took from its list (VBE 2.0 on siblings), and the panel's
  exact timing. On the machine (2026-12-12) GRUB set 800x600x32, so the BIOS offers neither 1280x600 nor 1024x600
  in 32-bit colour: the loader's framebuffer is the middle 800 columns of the panel. radeond now sets the full width
  (above, "The panel"). The video BIOS couldn't be dumped from XP over telnet (NTVDM's `debug` fails there).
- INT 13h extensions, PXE on this model, and USB boot beyond Sony's floppy drive.
- Changes to battery readings and the tray during a physical AC disconnect/reconnect. See “Battery and AC” above
  for the measured startup reading and interpreted DSDT tests.
- The TV tuner in the port replicator and the bundled wireless LAN card (this machine has neither).

## Sources

- [S1] Sony Japan, PCG-C1MSX specification: https://www.sony.jp/products/Consumer/PCOM/PCG-C1MSX/spec.html
- [S2] Sony Japan, PCG-C1MS manual: https://contents.sony.jp/support/vaio/download/man/4662753011.pdf
- [S3] r-engine list, a C1MSX owner's dump: https://sourceforge.net/p/r-engine/mailman/message/142091/
- [S5] C1MHP `lspci -vv`, `dmesg`, `cpuinfo`: https://lkml.iu.edu/hypermail/linux/kernel/0211.0/1334.html
- [S6] its follow-ups in the same directory: 1339 (interrupts, ACPI and the keyboard), 1349 (USB), 1350 (sonypi),
  1407 (meye), 1416 (EC ports), 1470 and 1729 (the OHCI fix)
- [S8] C1MHP notes: https://silicon-verl.de/home/flo/software/c1mhp/
- [S9] C1MV IDE hang: https://lkml.iu.edu/hypermail/linux/kernel/0203.3/0635.html
- [S10] C1MRX: https://lkml.iu.edu/hypermail/linux/kernel/0208.0/0989.html
- [S11] C1MZX `lspci`: https://lkml.iu.edu/hypermail/linux/kernel/0408.1/0620.html
- [S12] C1MZX page with `dmesg`: http://web.archive.org/web/20030405232218/http://groebert.org:80/felix/c1mzx/
- [S15] FreeBSD 5.4 on a C1MVP: http://web.archive.org/web/20060101211118/http://boontheekul.com:80/picturebook/
- [S16] C1MV/C1MVP service manual (chip names, block diagram):
  https://www.informaticanapoli.it/download/MANUALI/Sony/Sony-Vaio-PCG-C1MV-MVP.pdf
- [S18] C1MV: http://web.archive.org/web/20020829035711/http://kitenet.net:80/~joey/picturebook-c1mv/
- [S21] C1MRX sync polarity: https://sakurapup.com/forum1/viewtopic.php?f=14&start=165&t=128
- [S22] XFree86 log with the panel and PLL lines: https://lists.debian.org/debian-x/2002/10/msg00155.html
- [S23] BlueZ's VAIO notes: http://web.archive.org/web/2004/http://www.holtmann.org/linux/bluetooth/vaio.html
- [S25] Transmeta, Crusoe CPUID:
  http://web.archive.org/web/20050316094916/http://www.cs.auc.dk:80/~fleury/bug_cms/CMS_Reverse/TM5800/Crusoe_CPUID_5-7-02.pdf
- [S26] Transmeta, Crusoe MSRs:
  http://web.archive.org/web/20050316102703/http://www.cs.auc.dk:80/~fleury/bug_cms/CMS_Reverse/TM5800/Crusoe_MSR_4-10-02.pdf
- [S27] Transmeta, TM5800 BIOS guide: http://datasheets.chipdb.org/Transmeta/Crusoe/TM5800/TM5800_BIOSGuide_6-14-02.pdf
- [S28] Transmeta, software optimisation guide:
  http://web.archive.org/web/20050316101445/http://www.cs.auc.dk:80/~fleury/bug_cms/CMS_Reverse/TM5800/Crusoe_SWOptGuide_8-3-01.pdf
- Linux mainline for every driver path named above.
