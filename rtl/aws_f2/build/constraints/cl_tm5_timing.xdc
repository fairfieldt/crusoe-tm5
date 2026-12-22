# SPDX-License-Identifier: GPL-3.0-or-later
# Timing & implementation constraints for Crusoe TM5 on AWS EC2 F2 (xcvu47p-fsvh2892-2-e).
# Default target: 200 MHz (5.0 ns period, AWS F2 Recipe A0/B0); change to 4.0 ns for 250 MHz (Recipe A1).

create_clock -name clk_main_a0 -period 5.000 [get_ports clk_main_a0]

# Async active-low shell reset into 2-stage synchronizer (rst_sync1_q -> rst_sync2_q)
set_false_path -from [get_ports rst_main_n] -to [get_cells -hier -filter {NAME =~ *rst_sync1_q*}]

# Relax virtual LED status outputs
set_false_path -to [get_ports {cl_sh_status_vled[*] tm5_halted_o tm5_io_exit_o}]
