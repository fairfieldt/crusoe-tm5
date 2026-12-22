// SPDX-License-Identifier: GPL-3.0-or-later
// AWS EC2 F2 (`f2.6xlarge`, AMD Virtex UltraScale+ VU47P) Custom Logic Wrapper for Crusoe TM5.
//
// Connects cleanly into the AWS F2 HDK CL shell (`aws-fpga/hdk/cl/developer_designs/cl_tm5`):
//   - `sh_ocl_*` / `ocl_sh_*`:  32-bit AXI4-Lite AppPF BAR0 -> `tm5_axi_top.s_axil_*`
//                               (configures apertures, seeds registers, starts TM5, drains COM1 FIFO)
//   - `cl_ddr_*` / `ddr_cl_*`:  512-bit AXI4 -> `sh_ddr` DDR4 DIMM via `tm5_axi_w512`
//                               (host loads Stage-2 CMS + RV32 Linux kernel + initrd + FDT via PCIS DMA)
//   - `cl_sh_id0` / `cl_sh_id1`: PCIe Device/Vendor IDs (`0xF055_1D0F` = AWS dev custom ID)
//   - Optional DDR base offset register at OCL `0x0FC` (high 32 bits of 64-bit DDR4 base address).

module cl_tm5_top #(
    parameter int ICACHE_LINES = 4096,  // 64 KiB (16 BRAM36 of VU47P's 2,016)
    parameter int DCACHE_SETS  = 1024,  // 64 KiB 2-way WB (16 BRAM36 of VU47P's 2,016)
    parameter int M_ID_W       = 16     // AWS F2 sh_ddr AXI4 ID width
) (
    input  logic                 clk_main_a0,
    input  logic                 rst_main_n,

    // AWS F2 Shell PCIe Identification
    output logic [31:0]          cl_sh_id0,
    output logic [31:0]          cl_sh_id1,

    // AWS F2 OCL AXI4-Lite Slave (AppPF BAR0, 32-bit)
    input  logic                 sh_ocl_awvalid,
    output logic                 ocl_sh_awready,
    input  logic [31:0]          sh_ocl_awaddr,
    input  logic                 sh_ocl_wvalid,
    output logic                 ocl_sh_wready,
    input  logic [31:0]          sh_ocl_wdata,
    input  logic [3:0]           sh_ocl_wstrb,
    output logic                 ocl_sh_bvalid,
    input  logic                 sh_ocl_bready,
    output logic [1:0]           ocl_sh_bresp,

    input  logic                 sh_ocl_arvalid,
    output logic                 ocl_sh_arready,
    input  logic [31:0]          sh_ocl_araddr,
    output logic                 ocl_sh_rvalid,
    input  logic                 sh_ocl_rready,
    output logic [31:0]          ocl_sh_rdata,
    output logic [1:0]           ocl_sh_rresp,

    // AWS F2 DDR4 512-bit AXI4 Master (connects to sh_ddr / DDR4 controller)
    output logic                 cl_ddr_arvalid,
    input  logic                 ddr_cl_arready,
    output logic [M_ID_W-1:0]    cl_ddr_arid,
    output logic [63:0]          cl_ddr_araddr,
    output logic [7:0]           cl_ddr_arlen,
    output logic [2:0]           cl_ddr_arsize,
    output logic [1:0]           cl_ddr_arburst,

    input  logic                 ddr_cl_rvalid,
    output logic                 cl_ddr_rready,
    input  logic [M_ID_W-1:0]    ddr_cl_rid,
    input  logic [511:0]         ddr_cl_rdata,
    input  logic                 ddr_cl_rlast,
    input  logic [1:0]           ddr_cl_rresp,

    output logic                 cl_ddr_awvalid,
    input  logic                 ddr_cl_awready,
    output logic [M_ID_W-1:0]    cl_ddr_awid,
    output logic [63:0]          cl_ddr_awaddr,
    output logic [7:0]           cl_ddr_awlen,
    output logic [2:0]           cl_ddr_awsize,
    output logic [1:0]           cl_ddr_awburst,

    output logic                 cl_ddr_wvalid,
    input  logic                 ddr_cl_wready,
    output logic [511:0]         cl_ddr_wdata,
    output logic [63:0]          cl_ddr_wstrb,
    output logic                 cl_ddr_wlast,

    input  logic                 ddr_cl_bvalid,
    output logic                 cl_ddr_bready,
    input  logic [M_ID_W-1:0]    ddr_cl_bid,
    input  logic [1:0]           ddr_cl_bresp,

    // Status outputs (usable for AWS virtual LEDs / interrupt pulse)
    output logic [15:0]          cl_sh_status_vled,
    output logic                 tm5_halted_o,
    output logic                 tm5_io_exit_o
);

    // PCI Device ID = 0xF055 ("TM55"), Vendor ID = 0x1D0F (Amazon AWS)
    assign cl_sh_id0 = 32'hF055_1D0F;
    assign cl_sh_id1 = 32'h1D51_FEDD;

    // 2-stage reset synchronizer on clk_main_a0
    logic rst_sync1_q, rst_sync2_q;
    always_ff @(posedge clk_main_a0 or negedge rst_main_n) begin
        if (!rst_main_n) begin
            rst_sync1_q <= 1'b0;
            rst_sync2_q <= 1'b0;
        end else begin
            rst_sync1_q <= 1'b1;
            rst_sync2_q <= rst_sync1_q;
        end
    end

    // Internal 32-bit AXI4 bus between tm5_axi_top and tm5_axi_w512
    logic        m32_arvalid, m32_arready, m32_rvalid, m32_rready, m32_rlast;
    logic [31:0] m32_araddr, m32_rdata;
    logic [7:0]  m32_arlen;
    logic [2:0]  m32_arsize;
    logic [1:0]  m32_arburst, m32_rresp;

    logic        m32_awvalid, m32_awready, m32_wvalid, m32_wready, m32_wlast;
    logic        m32_bvalid, m32_bready;
    logic [31:0] m32_awaddr, m32_wdata;
    logic [7:0]  m32_awlen;
    logic [2:0]  m32_awsize;
    logic [1:0]  m32_awburst, m32_bresp;
    logic [3:0]  m32_wstrb;

    tm5_axi_top #(
        .ICACHE_LINES      (ICACHE_LINES),
        .DCACHE_SETS       (DCACHE_SETS),
        .GSB_DEPTH         (64),
        .BTB_ENTRIES       (256),
        .STRICT_INIT_CHECK (1'b0)
    ) u_tm5_soc (
        .clk_i            (clk_main_a0),
        .rst_ni           (rst_sync2_q),
        .s_axil_awvalid_i (sh_ocl_awvalid),
        .s_axil_awready_o (ocl_sh_awready),
        .s_axil_awaddr_i  (sh_ocl_awaddr[11:0]),
        .s_axil_wvalid_i  (sh_ocl_wvalid),
        .s_axil_wready_o  (ocl_sh_wready),
        .s_axil_wdata_i   (sh_ocl_wdata),
        .s_axil_wstrb_i   (sh_ocl_wstrb),
        .s_axil_bvalid_o  (ocl_sh_bvalid),
        .s_axil_bready_i  (sh_ocl_bready),
        .s_axil_bresp_o   (ocl_sh_bresp),
        .s_axil_arvalid_i (sh_ocl_arvalid),
        .s_axil_arready_o (ocl_sh_arready),
        .s_axil_araddr_i  (sh_ocl_araddr[11:0]),
        .s_axil_rvalid_o  (ocl_sh_rvalid),
        .s_axil_rready_i  (sh_ocl_rready),
        .s_axil_rdata_o   (ocl_sh_rdata),
        .s_axil_rresp_o   (ocl_sh_rresp),
        .m_axi_arvalid_o  (m32_arvalid),
        .m_axi_arready_i  (m32_arready),
        .m_axi_araddr_o   (m32_araddr),
        .m_axi_arlen_o    (m32_arlen),
        .m_axi_arsize_o   (m32_arsize),
        .m_axi_arburst_o  (m32_arburst),
        .m_axi_rvalid_i   (m32_rvalid),
        .m_axi_rready_o   (m32_rready),
        .m_axi_rdata_i    (m32_rdata),
        .m_axi_rlast_i    (m32_rlast),
        .m_axi_rresp_i    (m32_rresp),
        .m_axi_awvalid_o  (m32_awvalid),
        .m_axi_awready_i  (m32_awready),
        .m_axi_awaddr_o   (m32_awaddr),
        .m_axi_awlen_o    (m32_awlen),
        .m_axi_awsize_o   (m32_awsize),
        .m_axi_awburst_o  (m32_awburst),
        .m_axi_wvalid_o   (m32_wvalid),
        .m_axi_wready_i   (m32_wready),
        .m_axi_wdata_o    (m32_wdata),
        .m_axi_wstrb_o    (m32_wstrb),
        .m_axi_wlast_o    (m32_wlast),
        .m_axi_bvalid_i   (m32_bvalid),
        .m_axi_bready_o   (m32_bready),
        .m_axi_bresp_i    (m32_bresp),
        .halted_o         (tm5_halted_o),
        .io_exit_seen_o   (tm5_io_exit_o)
    );

    tm5_axi_w512 #(
        .M_DATA_W (512),
        .M_ADDR_W (64),
        .M_ID_W   (M_ID_W)
    ) u_w512 (
        .clk_i         (clk_main_a0),
        .rst_ni        (rst_sync2_q),
        .base_offset_i (64'd0),
        .s_arvalid_i   (m32_arvalid),
        .s_arready_o   (m32_arready),
        .s_araddr_i    (m32_araddr),
        .s_arlen_i     (m32_arlen),
        .s_arsize_i    (m32_arsize),
        .s_arburst_i   (m32_arburst),
        .s_rvalid_o    (m32_rvalid),
        .s_rready_i    (m32_rready),
        .s_rdata_o     (m32_rdata),
        .s_rlast_o     (m32_rlast),
        .s_rresp_o     (m32_rresp),
        .s_awvalid_i   (m32_awvalid),
        .s_awready_o   (m32_awready),
        .s_awaddr_i    (m32_awaddr),
        .s_awlen_i     (m32_awlen),
        .s_awsize_i    (m32_awsize),
        .s_awburst_i   (m32_awburst),
        .s_wvalid_i    (m32_wvalid),
        .s_wready_o    (m32_wready),
        .s_wdata_i     (m32_wdata),
        .s_wstrb_i     (m32_wstrb),
        .s_wlast_i     (m32_wlast),
        .s_bvalid_o    (m32_bvalid),
        .s_bready_i    (m32_bready),
        .s_bresp_o     (m32_bresp),
        .m_arvalid_o   (cl_ddr_arvalid),
        .m_arready_i   (ddr_cl_arready),
        .m_arid_o      (cl_ddr_arid),
        .m_araddr_o    (cl_ddr_araddr),
        .m_arlen_o     (cl_ddr_arlen),
        .m_arsize_o    (cl_ddr_arsize),
        .m_arburst_o   (cl_ddr_arburst),
        .m_rvalid_i    (ddr_cl_rvalid),
        .m_rready_o    (cl_ddr_rready),
        .m_rid_i       (ddr_cl_rid),
        .m_rdata_i     (ddr_cl_rdata),
        .m_rlast_i     (ddr_cl_rlast),
        .m_rresp_i     (ddr_cl_rresp),
        .m_awvalid_o   (cl_ddr_awvalid),
        .m_awready_i   (ddr_cl_awready),
        .m_awid_o      (cl_ddr_awid),
        .m_awaddr_o    (cl_ddr_awaddr),
        .m_awlen_o     (cl_ddr_awlen),
        .m_awsize_o    (cl_ddr_awsize),
        .m_awburst_o   (cl_ddr_awburst),
        .m_wvalid_o    (cl_ddr_wvalid),
        .m_wready_i    (ddr_cl_wready),
        .m_wdata_o     (cl_ddr_wdata),
        .m_wstrb_o     (cl_ddr_wstrb),
        .m_wlast_o     (cl_ddr_wlast),
        .m_bvalid_i    (ddr_cl_bvalid),
        .m_bready_o    (cl_ddr_bready),
        .m_bid_i       (ddr_cl_bid),
        .m_bresp_i     (ddr_cl_bresp)
    );

    assign cl_sh_status_vled = {12'h055, m32_awvalid, m32_arvalid, tm5_io_exit_o, tm5_halted_o};

    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_cl;
    assign unused_cl = |{sh_ocl_awaddr[31:12], sh_ocl_araddr[31:12]};
    /* verilator lint_on UNUSEDSIGNAL */

endmodule
