# SPDX-License-Identifier: GPL-3.0-or-later
# Standalone Vivado batch synthesis & implementation script for Crusoe TM5 on AWS EC2 F2 (VU47P).
#
# Usage on AWS FPGA Developer AMI (Vivado 2024.1+):
#   vivado -mode batch -source rtl/aws_f2/build/scripts/synth_cl_tm5.tcl
#
# Reports utilization (LUTs, FFs, BRAM36, DSP48E2) and worst negative slack (WNS)
# to build/vivado-f2/reports/ and writes a post-route checkpoint `cl_tm5_routed.dcp`.
# For full AFI generation inside `aws-fpga/hdk/cl/developer_designs/cl_tm5`, drop these
# RTL files into `design/` and run `$HDK_DIR/common/shell_stable/build/scripts/aws_build_dcp_from_cl.py`.

set script_dir [file dirname [file normalize [info script]]]
set repo_root  [file normalize "$script_dir/../../../.."]
set out_dir    "$repo_root/build/vivado-f2"
file mkdir "$out_dir/reports"

set part "xcvu47p-fsvh2892-2-e"
puts "==> Synthesizing cl_tm5_top for AWS F2 ($part)"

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
    "$repo_root/rtl/src/tm5_axi_w512.sv" \
    "$repo_root/rtl/aws_f2/design/cl_tm5_top.sv" \
]

read_xdc "$repo_root/rtl/aws_f2/build/constraints/cl_tm5_timing.xdc"

synth_design -top cl_tm5_top -part $part -mode out_of_context -directive PerformanceOptimized
report_utilization -hierarchical -file "$out_dir/reports/post_synth_util.rpt"
report_timing_summary -delay_type max -max_paths 20 -file "$out_dir/reports/post_synth_timing.rpt"
write_checkpoint -force "$out_dir/cl_tm5_synth.dcp"

opt_design -directive Explore
place_design -directive Explore
phys_opt_design -directive AggressiveExplore
route_design -directive Explore

report_utilization -hierarchical -file "$out_dir/reports/post_route_util.rpt"
report_timing_summary -delay_type max -max_paths 20 -file "$out_dir/reports/post_route_timing.rpt"
write_checkpoint -force "$out_dir/cl_tm5_routed.dcp"

puts "==> Done! See $out_dir/reports/post_route_{util,timing}.rpt"
