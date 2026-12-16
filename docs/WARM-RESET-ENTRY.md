# Zero-Flash Native VLIW Entry on Sony VAIO PCG-C1MSX (CMS 4.3.0#7)

Using the northbridge reservation-shrink + warm-reset resume-descriptor technique first demonstrated on CMS 4.5.2 by [`xoreaxeaxeax/brainfuck-inside`](https://github.com/xoreaxeaxeax/brainfuck-inside), we verified that the exact same **zero-flash, RAM-only** native VLIW entry path exists on our Sony VAIO PCG-C1MSX (Crusoe TM5800, CMS 4.3.0#7).

Because no flash sectors are erased or programmed, a power cycle restores the stock VAIO completely—**zero brick risk**.

## Verified addresses in Sony VAIO PCG-C1MSX firmware

### 1. Northbridge PCI `00:00.0` offset `0x4c` (CMS DRAM reservation)

In decompressed normal CMS 4.3.0#7 (`base = 0x0008e000`):
- **`0x0a2cc0` (`NB Write`):** tests `pci_reg == 0x4c` (`ASUBI r62, r45, 0x4c`) and branches to `0x0a3270`.
- **`0x0a3270..0x0a3300`:** loads minimum reservation floor **`0x00800000` (8 MiB = `0x0080` in 64 KiB units)** at `0x0a3290`, clamps the guest-written value to `[8 MiB, top_of_dram]` aligned to 1 MiB, writes the new 16-bit value straight to northbridge offset `0x4c` (`0x0a3300`), and jumps to `0x0a5050` to update the top-of-memory fence.
- On a 256 MiB VAIO (stock `0x4c = 0x0100` = 16 MiB CMS reservation at `0x0f000000..0x10000000`), writing **`0x0080`** to PCI `00:00.0` offset `0x4c` moves the guest top-of-memory fence to `0x0f800000`, exposing the lower **8 MiB** of CMS private SDRAM (`CMS 0x000000..0x7fffff`) as ordinary guest physical memory at `0x0f000000..0x0f7fffff`.

### 2. Bank-0 Boot ROM resume descriptor check (`0x3ff1190..0x3ff1850`)

In Bank-0 top 64 KiB (`bank0[0x70000:0x80000]`, mapped at `0x03ff0000`):
- **`0x3ff1190..0x3ff1220`:** reads four 32-bit words from CMS `0x000400..0x00040c` and compares them against the fixed 128-bit magic:
  - `+0x00` (`CMS 0x000400`): `0xce4907ed`
  - `+0x04` (`CMS 0x000404`): `0x4f3eca44`
  - `+0x08` (`CMS 0x000408`): `0x6d446f31`
  - `+0x0c` (`CMS 0x00040c`): `0x12eb5b6d`
- **`0x3ff1570..0x3ff15f8`:** on magic match, reads:
  - `+0x10` (`CMS 0x000410`): `flags` (bit 0 = erase magic `0x400..0x40c` so the following reset is cold; CMS normally writes `7`)
  - `+0x14` (`CMS 0x000414`): `resume_addr` (loaded into `r52`, then moved into `r40` at `0x3ff1840`)
- **`0x3ff1630..0x3ff1658`:** copies Resume Trampoline B from ROM `0xffff1b64..0xffff1c04` to `0x050000`.

### 3. Unchecked branch in Resume Trampoline B (`0xffff1b64..0xffff1c04` → `0x050000`)

```asm
0x050018: ASUB   r62, r40, r63    ; test if resume_addr ([0x414]) == 0
0x050028: BR.EQ  0x050040         ; zero -> cold-boot ROM copy loop
0x050030: WRCSR  %link, r40       ; %link (s58) = guest-written resume_addr
0x050030: BR     0x057070         ; branch directly to guest-writable CMS RAM 0x057070!
```

Notice that **`0x057070`** (unlike `0x057270` on CMS 4.5.2) is the exact target on Sony VAIO CMS 4.3.0#7, and both `0x000400`, `0x057070`, and our Stage-2 RV32 CMS base `0x00400000` all lie comfortably inside the exposed lower 8 MiB window (`0x000000..0x7fffff`).

## Direct Stage-2 RV32 Takeover Flow (Zero Flash)

1. From ring-0 on the VAIO (e.g., Linux or DOS/Dross before warm reset), load the RV32 kernel, initrd/bundle, and FDT into low guest physical DRAM (`0x01000000..0x03000000`, matching `rv32_stage2_cms.py`'s `RV_RAM_OFF = 0x7F000000`), and write the 64-byte `"CMS2"` boot metadata / entry args.
2. Shrink PCI `00:00.0` offset `0x4c` from `0x0100` → `0x0080`.
3. Map physical `0x0f000000..0x0f7fffff` (the exposed lower 8 MiB of CMS SDRAM) and write:
   - **`0x0f400000`** (CMS `0x00400000`): Stage-2 Native TM5800 VLIW RV32GC + Sv32 CMS binary (`19,672` bytes from `tm5/rv32_stage2_cms.py`).
   - **`0x0f057070`** (CMS `0x057070`): a 2-bundle native TM5800 shim that initializes `r40..r44` (Stage-2 entry args) and executes `RET` (or direct `BR 0x00400000`), jumping straight into Stage-2.
   - **`0x0f000400`** (CMS `0x000400`): the 6-word resume descriptor (`ce4907ed`, `4f3eca44`, `6d446f31`, `12eb5b6d`, `flags = 7`, `resume_addr = 0x00400000`).
4. Flush caches and trigger a warm reset (e.g., `outb(0xfe, 0x64)`).
5. The Bank-0 boot ROM resets `0x4c` back to `0x0100`, verifies the magic at `0x400`, erases it (`flags & 1`), sets `%link = 0x00400000`, and branches to `0x057070` → Stage-2 RV32 CMS → boots RV32 Dross or RV32 Linux directly on VAIO COM1 (`0x3f8`).

## Next step

Model dynamic PCI `00:00.0:0x4c` reservation shrink + warm-reset SDRAM persistence in `qemu-tm5` (in `!strict` mode so strict differential mode remains unchanged) and add an automated cold-reset → warm-reset E2E test before running on physical VAIO hardware.
