# Running Crusoe TM5 on AWS EC2 F2 (`f2.6xlarge`, AMD Virtex UltraScale+ `VU47P`)

This directory contains everything needed to synthesize, build an AFI, and boot real RV32GC Linux 6.12.20 natively on the Crusoe TM5 VLIW RTL on an AWS EC2 F2 instance (`xcvu47p-fsvh2892-2-e`).

## Contents

- `design/cl_tm5_top.sv` — AWS F2 Custom Logic wrapper connecting:
  - AppPF BAR0 OCL AXI4-Lite (`sh_ocl_*`) → `tm5_axi_top` control, aperture, register seed, perf counters, and 256-byte hardware COM1 TX FIFO.
  - 512-bit DDR4 AXI4 (`cl_ddr_*`) ← `tm5_axi_w512` width bridge ← `tm5_axi_top` (64 KiB banked L1I + 64 KiB 2-way Write-Back L1D; 32 / 2,016 BRAM36 = 1.6% of VU47P).
- `build/constraints/cl_tm5_timing.xdc` — 200 MHz (`5.0 ns`) timing constraints for `clk_main_a0`.
- `build/scripts/synth_cl_tm5.tcl` — Standalone Vivado out-of-context synthesis, P&R, utilization, and timing report script (`xcvu47p-fsvh2892-2-e`).
- `software/tm5_f2_boot.c` — Linux host loader using AWS `fpga_pci` + XDMA to upload Stage-2 CMS + Linux kernel + initrd + FDT to F2 DDR4, start TM5, stream live COM1 console output, and report hardware performance counters.

## Step-by-Step AWS F2 Runbook

### 1. Out-of-context Vivado timing & utilization check (cheap CPU build box or `c7i.4xlarge` with AWS FPGA Developer AMI)
```sh
vivado -mode batch -source rtl/aws_f2/build/scripts/synth_cl_tm5.tcl
cat build/vivado-f2/reports/post_route_util.rpt
cat build/vivado-f2/reports/post_route_timing.rpt
```

### 2. Build AWS F2 AFI DCP inside `aws-fpga` HDK
1. Clone `https://github.com/aws/aws-fpga` and source `hdk_setup.sh`.
2. Create `$HDK_DIR/cl/developer_designs/cl_tm5` starting from `cl_dram_hbm_dma` (which already wires `sh_ddr` DDR4 + PCIS XDMA + OCL BAR0).
3. Instantiate `cl_tm5_top` inside `cl_tm5.sv`, wiring `sh_ocl_*` to OCL BAR0 and `cl_ddr_*` to `sh_ddr` port 1 (leaving port 0 on PCIS for host XDMA uploads).
4. Run the AWS F2 DCP build & create the AFI:
```sh
cd $HDK_DIR/cl/developer_designs/cl_tm5/build/scripts
python3 aws_build_dcp_from_cl.py -clock_recipe_a A0 -cl cl_tm5
aws s3 cp ../checkpoints/to_aws/*.Developer_CL.tar s3://<your-bucket>/cl_tm5/
aws ec2 create-fpga-image \
    --name crusoe-tm5-vu47p \
    --input-storage-location Bucket=<your-bucket>,Key=cl_tm5/<tarball> \
    --logs-storage-location Bucket=<your-bucket>,Key=cl_tm5/logs/
```

### 3. Boot RV32GC Linux 6.12.20 on real `f2.6xlarge` silicon
```sh
# Load the AFI onto FPGA slot 0
sudo fpga-load-local-image -S 0 -I agfi-xxxxxxxxxxxxxxxxx

# Build the host loader
gcc -O2 -Wall -Wextra rtl/aws_f2/software/tm5_f2_boot.c -lfpga_mgmt -o tm5_f2_boot

# Extract stage2_cms.bin, kernel.bin, initrd.bin, fdt.bin (or use standalone binaries) and boot!
sudo ./tm5_f2_boot \
    --slot 0 \
    --cms stage2_cms.bin \
    --kernel kernel.bin \
    --initrd initrd.bin \
    --fdt fdt.bin \
    --kernel-pa 0x80400000 \
    --initrd-pa 0x806a3000 \
    --fdt-pa 0x806ef000 \
    --stop-marker "=== RV32 LINUX BOOT PASSED ==="
```

At 200 MHz and the measured **`1.194–1.196` cycles/bundle (`0.836–0.837` BPC, `~167M` TM5 bundles/sec)**, the full 1.93-billion-bundle Linux 6.12.20 RV32GC + BusyBox boot (`2,307,936,491` cycles on BRAM, `99.997%` L1I / `99.49%` L1D on DDR4) completes in **~11.5–13 seconds** of real wall-clock time on the VU47P.
