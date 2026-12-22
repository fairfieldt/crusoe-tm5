# SPDX-License-Identifier: GPL-3.0-or-later
# Vivado out-of-context synthesis & P&R script for AMD Kria KV260 (Zynq UltraScale+ XCK26).
#
# Uses 64 KiB L1I + 64 KiB 2-way Write-Back L1D (32 / 144 BRAM36 = 22%, 0 / 64 URAM)
# and `tm5_axi_w512` parameterized to M_DATA_W=128 for Zynq PS S_AXI_HP0 DDR4.
#
# Usage:
#   vivado -mode batch -source rtl/kv260/synth_kv260.tcl

set script_dir [file dirname [file normalize [info script]]]
set repo_root  [file normalize "$script_dir/../.."]
set out_dir    "$repo_root/build/vivado-kv260"
file mkdir "$out_dir/reports"

set part "xck26-sfvc784-2LV-c"
puts "==> Synthesizing tm5_axi_top for AMD Kria KV260 ($part) at 150 MHz"

read_verilog -sv [list \
    "$repo_root/rtl/src/tm5_pkg.sv" \
    "$repo_root/rtl/src/tm5_decode.sv" \
    "$repo_root/rtl/src/tm5_btb.sv" \
    "$repo_root/rtl/src/tm5_regfile.sv" \
    "$repo_root/rtl/src/tm5_csr.sv" \
    "$repo_root/rtl/src/tm5_fpu.sv" \
    "$repo_root/rtl/src/tm5_alu.sv" \
    "$repo_root/rtl/src/tm5_bru.sv" \
    "$repo_root/rtl/src/tm5_gsb.sv" \
    "$repo_root/rtl/src/tm5_lsu.sv" \
    "$repo_root/rtl/src/tm5_core.sv" \
    "$repo_root/rtl/src/tm5_icache.sv" \
    "$repo_root/rtl/src/tm5_dcache.sv" \
    "$repo_root/rtl/src/tm5_axi_top.sv" \
]

synth_design -top tm5_axi_top -part $part -mode out_of_context -directive PerformanceOptimized
create_clock -name clk_i -period 6.667 [get_ports clk_i]
set_false_path -from [get_ports rst_ni]

opt_design -directive Explore
place_design -directive Explore
phys_opt_design -directive Explore
route_design -directive Explore

report_utilization -hierarchical -file "$out_dir/reports/kv260_util.rpt"
report_timing_summary -delay_type max -max_paths 20 -file "$out_dir/reports/kv260_timing.rpt"
write_checkpoint -force "$out_dir/tm5_kv260_routed.dcp"

puts "==> Done! See $out_dir/reports/kv260_{util,timing}.rpt"
