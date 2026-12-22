// SPDX-License-Identifier: GPL-3.0-or-later
// FPGA SoC Top Wrapper for Transmeta Crusoe TM5 (`tm5_axi_top`).
//
// Targets both AMD Kria KV260 (Zynq UltraScale+ XCK26 + Quad A53 PS over AXI HP0/GP0)
// and AWS EC2 f2.6xlarge (Virtex UltraScale+ VU47P CL shell over OCL AXI-Lite + PCIS/DDR4 AXI4):
//   - s_axil_*: 32-bit AXI4-Lite control/debug slave (start, rollback, aperture config,
//               register file seed/read, perf counters, 256-byte COM1 UART TX FIFO)
//   - m_axi_*:  32-bit AXI4 master with INCR bursts connecting L1I cache (16/64 KiB),
//               L1D cache (16/64 KiB), ROM reads, and GSB committed writes to DDR4/HBM.

module tm5_axi_top
    import tm5_pkg::*;
#(
    parameter int ICACHE_LINES      = 4096,  // 4096 x 16B = 64 KiB (real TM5800 L1I size)
    parameter int DCACHE_SETS       = 1024,  // 1024 x 2-way x 32B = 64 KiB (real TM5800 L1D size)
    parameter int GSB_DEPTH         = 64,
    parameter int BTB_ENTRIES       = 256,
    parameter bit STRICT_INIT_CHECK = 1'b1
) (
    input  logic        clk_i,
    input  logic        rst_ni,

    // -------------------------------------------------------------------------
    // AXI4-Lite Control & Debug Slave (connects to KV260 PS M_AXI_HPM0 / AWS F2 OCL)
    // -------------------------------------------------------------------------
    input  logic        s_axil_awvalid_i,
    output logic        s_axil_awready_o,
    input  logic [11:0] s_axil_awaddr_i,
    input  logic        s_axil_wvalid_i,
    output logic        s_axil_wready_o,
    input  logic [31:0] s_axil_wdata_i,
    input  logic [3:0]  s_axil_wstrb_i,
    output logic        s_axil_bvalid_o,
    input  logic        s_axil_bready_i,
    output logic [1:0]  s_axil_bresp_o,

    input  logic        s_axil_arvalid_i,
    output logic        s_axil_arready_o,
    input  logic [11:0] s_axil_araddr_i,
    output logic        s_axil_rvalid_o,
    input  logic        s_axil_rready_i,
    output logic [31:0] s_axil_rdata_o,
    output logic [1:0]  s_axil_rresp_o,

    // -------------------------------------------------------------------------
    // AXI4 Memory Master (connects to KV260 PS S_AXI_HP0 DDR4 / AWS F2 DDR4)
    // -------------------------------------------------------------------------
    output logic        m_axi_arvalid_o,
    input  logic        m_axi_arready_i,
    output logic [31:0] m_axi_araddr_o,
    output logic [7:0]  m_axi_arlen_o,
    output logic [2:0]  m_axi_arsize_o,
    output logic [1:0]  m_axi_arburst_o,

    input  logic        m_axi_rvalid_i,
    output logic        m_axi_rready_o,
    input  logic [31:0] m_axi_rdata_i,
    input  logic        m_axi_rlast_i,
    input  logic [1:0]  m_axi_rresp_i,

    output logic        m_axi_awvalid_o,
    input  logic        m_axi_awready_i,
    output logic [31:0] m_axi_awaddr_o,
    output logic [7:0]  m_axi_awlen_o,
    output logic [2:0]  m_axi_awsize_o,
    output logic [1:0]  m_axi_awburst_o,

    output logic        m_axi_wvalid_o,
    input  logic        m_axi_wready_i,
    output logic [31:0] m_axi_wdata_o,
    output logic [3:0]  m_axi_wstrb_o,
    output logic        m_axi_wlast_o,

    input  logic        m_axi_bvalid_i,
    output logic        m_axi_bready_o,
    input  logic [1:0]  m_axi_bresp_i,

    // Optional live status interrupt / LED outputs
    output logic        halted_o,
    output logic        io_exit_seen_o
);

    // -------------------------------------------------------------------------
    // AXI4-Lite Control Registers & UART TX FIFO
    // -------------------------------------------------------------------------
    logic        start_pulse_q, rollback_pulse_q, rollback_halt_q, cfg_stage2_q, cache_flush_q;
    logic [31:0] entry_pc_q, stop_pc_q;
    logic [63:0] budget_q;
    logic [31:0] code_start_q, code_end_q;
    logic [31:0] rom_base_q, rom_len_q;
    logic [31:0] ram_base_q, ram_len_q;
    logic [31:0] guest_len_q;
    logic [31:0] axi_code_base_q, axi_rom_base_q, axi_ram_base_q, axi_guest_base_q;

    logic        seed_we_q;
    logic [5:0]  seed_idx_q;
    logic [31:0] seed_val_q;
    logic        seed_init_q;

    // 256-byte COM1 (port 0x03F8) TX FIFO + ISA port 0x00F4 exit latch
    logic [7:0]  uart_fifo [0:255];
    logic [8:0]  uart_wr_q, uart_rd_q;
    logic [8:0]  uart_count;
    logic        io_exit_seen_q;
    logic [7:0]  io_exit_code_q;

    assign uart_count     = uart_wr_q - uart_rd_q;
    assign io_exit_seen_o = io_exit_seen_q;

    // Core wires
    logic         imem_req, imem_req_ready, imem_rvalid;
    logic [31:0]  imem_off;
    logic [127:0] imem_rdata;

    logic         rom_rd_req, rom_rd_rvalid;
    logic [31:0]  rom_rd_off, rom_rd_rdata;

    logic         dmem_rd_req, dmem_rd_is_guest, dmem_rd_rvalid;
    logic [31:0]  dmem_rd_off, dmem_rd_rdata;

    logic         dmem_wr_valid, dmem_wr_is_guest, dmem_wr_ready;
    logic [31:0]  dmem_wr_off, dmem_wr_data;
    logic [3:0]   dmem_wr_strb;

    logic         io_wr_valid;
    logic [15:0]  io_wr_port;
    logic [7:0]   io_wr_data;

    logic [5:0]   dbg_reg_idx;
    logic [31:0]  dbg_reg_val;
    logic [63:0]  init_mask;

    logic         core_halted;
    tm5_stop_e    stop_code;
    logic [31:0]  core_pc, core_pending, core_link;
    logic [63:0]  core_bundles, core_commits, core_cycles;
    logic [4:0]   core_flags;
    logic         core_link_valid;

    logic         wb_flushed_q;
    logic         dc_wb_flush_req;
    logic         dc_wb_flush_done;

    assign dc_wb_flush_req = core_halted && !wb_flushed_q && !start_pulse_q;
    assign halted_o        = core_halted && wb_flushed_q && (wr_state_q == WR_IDLE);

    tm5_core #(
        .GSB_DEPTH         (GSB_DEPTH),
        .BTB_ENTRIES       (BTB_ENTRIES),
        .STRICT_INIT_CHECK (STRICT_INIT_CHECK)
    ) u_core (
        .clk_i              (clk_i),
        .rst_ni             (rst_ni),
        .start_i            (start_pulse_q),
        .rollback_i         (rollback_pulse_q),
        .rollback_halt_i    (rollback_halt_q),
        .cfg_stage2_en_i    (cfg_stage2_q),
        .entry_pc_i         (entry_pc_q),
        .stop_pc_i          (stop_pc_q),
        .budget_i           (budget_q),
        .code_start_i       (code_start_q),
        .code_end_i         (code_end_q),
        .rom_base_i         (rom_base_q),
        .rom_len_i          (rom_len_q),
        .ram_base_i         (ram_base_q),
        .ram_len_i          (ram_len_q),
        .guest_len_i        (guest_len_q),
        .seed_we_i          (seed_we_q),
        .seed_idx_i         (seed_idx_q),
        .seed_val_i         (seed_val_q),
        .seed_init_i        (seed_init_q),
        .dbg_reg_idx_i      (dbg_reg_idx),
        .dbg_reg_val_o      (dbg_reg_val),
        .init_mask_o        (init_mask),
        .imem_req_o         (imem_req),
        .imem_off_o         (imem_off),
        .imem_req_ready_i   (imem_req_ready),
        .imem_rvalid_i      (imem_rvalid),
        .imem_rdata_i       (imem_rdata),
        .rom_rd_req_o       (rom_rd_req),
        .rom_rd_off_o       (rom_rd_off),
        .rom_rd_rvalid_i    (rom_rd_rvalid),
        .rom_rd_rdata_i     (rom_rd_rdata),
        .dmem_rd_req_o      (dmem_rd_req),
        .dmem_rd_is_guest_o (dmem_rd_is_guest),
        .dmem_rd_off_o      (dmem_rd_off),
        .dmem_rd_rvalid_i   (dmem_rd_rvalid),
        .dmem_rd_rdata_i    (dmem_rd_rdata),
        .dmem_wr_valid_o    (dmem_wr_valid),
        .dmem_wr_is_guest_o (dmem_wr_is_guest),
        .dmem_wr_off_o      (dmem_wr_off),
        .dmem_wr_data_o     (dmem_wr_data),
        .dmem_wr_strb_o     (dmem_wr_strb),
        .dmem_wr_ready_i    (dmem_wr_ready),
        .io_wr_valid_o      (io_wr_valid),
        .io_wr_port_o       (io_wr_port),
        .io_wr_data_o       (io_wr_data),
        .halted_o           (core_halted),
        .stop_code_o        (stop_code),
        .pc_o               (core_pc),
        .bundles_o          (core_bundles),
        .commits_o          (core_commits),
        .cycles_o           (core_cycles),
        .pending_o          (core_pending),
        .flags_o            (core_flags),
        .link_o             (core_link),
        .link_valid_o       (core_link_valid)
    );

    // -------------------------------------------------------------------------
    // L1I & L1D Caches
    // -------------------------------------------------------------------------
    logic        ic_mem_req, ic_mem_gnt, ic_mem_rvalid, ic_mem_rlast;
    logic [31:0] ic_mem_addr, ic_mem_rdata;
    logic [31:0] ic_hits, ic_misses;

    tm5_icache #(.LINES(ICACHE_LINES)) u_icache (
        .clk_i        (clk_i),
        .rst_ni       (rst_ni),
        .flush_i      (cache_flush_q || start_pulse_q),
        .req_i        (imem_req),
        .off_i        (imem_off),
        .req_ready_o  (imem_req_ready),
        .rvalid_o     (imem_rvalid),
        .rdata_o      (imem_rdata),
        .mem_req_o    (ic_mem_req),
        .mem_addr_o   (ic_mem_addr),
        .mem_gnt_i    (ic_mem_gnt),
        .mem_rvalid_i (ic_mem_rvalid),
        .mem_rdata_i  (ic_mem_rdata),
        .mem_rlast_i  (ic_mem_rlast),
        .hits_o       (ic_hits),
        .misses_o     (ic_misses)
    );

    logic        dc_core_rvalid;
    logic [1:0]  dc_core_rspace;
    logic [31:0] dc_core_rdata;

    logic        dc_rd_req, dc_rd_gnt, dc_rd_rvalid, dc_rd_rlast;
    logic [1:0]  dc_rd_space;
    logic [31:0] dc_rd_addr, dc_rd_rdata;

    logic        dc_wr_req, dc_wr_gnt, dc_wr_wvalid, dc_wr_wlast, dc_wr_wready, dc_wr_done;
    logic [1:0]  dc_wr_space;
    logic [31:0] dc_wr_addr, dc_wr_wdata;
    logic [31:0] dc_hits, dc_misses;

    assign rom_rd_rvalid  = dc_core_rvalid && (dc_core_rspace == 2'd2);
    assign rom_rd_rdata   = dc_core_rdata;
    assign dmem_rd_rvalid = dc_core_rvalid && (dc_core_rspace != 2'd2);
    assign dmem_rd_rdata  = dc_core_rdata;

    tm5_dcache #(.SETS(DCACHE_SETS)) u_dcache (
        .clk_i            (clk_i),
        .rst_ni           (rst_ni),
        .flush_i          (cache_flush_q || start_pulse_q),
        .wb_flush_start_i (dc_wb_flush_req),
        .wb_flush_done_o  (dc_wb_flush_done),
        .rd_req_i         (rom_rd_req || dmem_rd_req),
        .rd_space_i       (rom_rd_req ? 2'd2 : (dmem_rd_is_guest ? 2'd1 : 2'd0)),
        .rd_off_i         (rom_rd_req ? rom_rd_off : dmem_rd_off),
        .rd_rvalid_o      (dc_core_rvalid),
        .rd_rspace_o      (dc_core_rspace),
        .rd_rdata_o       (dc_core_rdata),
        .wr_valid_i       (dmem_wr_valid),
        .wr_space_i       (dmem_wr_is_guest ? 2'd1 : 2'd0),
        .wr_off_i         (dmem_wr_off),
        .wr_data_i        (dmem_wr_data),
        .wr_strb_i        (dmem_wr_strb),
        .wr_ready_o       (dmem_wr_ready),
        .mem_rd_req_o     (dc_rd_req),
        .mem_rd_space_o   (dc_rd_space),
        .mem_rd_addr_o    (dc_rd_addr),
        .mem_rd_gnt_i     (dc_rd_gnt),
        .mem_rd_rvalid_i  (dc_rd_rvalid),
        .mem_rd_rdata_i   (dc_rd_rdata),
        .mem_rd_rlast_i   (dc_rd_rlast),
        .mem_wr_req_o     (dc_wr_req),
        .mem_wr_space_o   (dc_wr_space),
        .mem_wr_addr_o    (dc_wr_addr),
        .mem_wr_gnt_i     (dc_wr_gnt),
        .mem_wr_wvalid_o  (dc_wr_wvalid),
        .mem_wr_wdata_o   (dc_wr_wdata),
        .mem_wr_wlast_o   (dc_wr_wlast),
        .mem_wr_wready_i  (dc_wr_wready),
        .mem_wr_done_i    (dc_wr_done),
        .hits_o           (dc_hits),
        .misses_o         (dc_misses)
    );

    // -------------------------------------------------------------------------
    // AXI4 Read Channel Arbiter (priority: D-Cache > I-Cache)
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        RD_IDLE,
        RD_AR,
        RD_DATA
    } rd_arb_e;

    typedef enum logic [1:0] {
        SRC_NONE = 2'd0,
        SRC_DC   = 2'd1,
        SRC_IC   = 2'd2
    } rd_src_e;

    rd_arb_e     rd_state_q;
    rd_src_e     rd_src_q;
    logic [31:0] rd_araddr_q;
    logic [7:0]  rd_arlen_q;

    // AXI4 Write Channel (8-beat 32-byte writeback bursts from 2-way L1D)
    typedef enum logic [1:0] {
        WR_IDLE,
        WR_AW,
        WR_W,
        WR_RESP
    } wr_fsm_e;

    wr_fsm_e     wr_state_q;
    logic [31:0] wr_addr_q;

    always_comb begin
        // Grant signals for L1D/L1I read refills (wait for any in-flight AXI write before DC refill)
        dc_rd_gnt  = (rd_state_q == RD_IDLE) && (wr_state_q == WR_IDLE) && dc_rd_req;
        ic_mem_gnt = (rd_state_q == RD_IDLE) && !(dc_rd_req && (wr_state_q == WR_IDLE)) && ic_mem_req;

        m_axi_arvalid_o = (rd_state_q == RD_AR);
        m_axi_araddr_o  = rd_araddr_q;
        m_axi_arlen_o   = rd_arlen_q;
        m_axi_arsize_o  = 3'b010;  // 4 bytes/beat
        m_axi_arburst_o = 2'b01;   // INCR
        m_axi_rready_o  = (rd_state_q == RD_DATA);

        dc_rd_rvalid  = (rd_state_q == RD_DATA) && (rd_src_q == SRC_DC) && m_axi_rvalid_i;
        dc_rd_rdata   = m_axi_rdata_i;
        dc_rd_rlast   = m_axi_rlast_i;
        ic_mem_rvalid = (rd_state_q == RD_DATA) && (rd_src_q == SRC_IC) && m_axi_rvalid_i;
        ic_mem_rdata  = m_axi_rdata_i;
        ic_mem_rlast  = m_axi_rlast_i;

        // Write channel (8-beat INCR burst)
        dc_wr_gnt       = (wr_state_q == WR_IDLE) && dc_wr_req;
        dc_wr_wready    = (wr_state_q == WR_W) && m_axi_wready_i;
        dc_wr_done      = (wr_state_q == WR_RESP) && m_axi_bvalid_i;

        m_axi_awvalid_o = (wr_state_q == WR_AW);
        m_axi_awaddr_o  = wr_addr_q;
        m_axi_awlen_o   = 8'd7;    // 8 beats = 32 bytes
        m_axi_awsize_o  = 3'b010;  // 4 bytes/beat
        m_axi_awburst_o = 2'b01;   // INCR
        m_axi_wvalid_o  = (wr_state_q == WR_W) && dc_wr_wvalid;
        m_axi_wdata_o   = dc_wr_wdata;
        m_axi_wstrb_o   = 4'hF;
        m_axi_wlast_o   = dc_wr_wlast;
        m_axi_bready_o  = (wr_state_q == WR_RESP);
    end

    always_ff @(posedge clk_i) begin
        if (!rst_ni) begin
            rd_state_q   <= RD_IDLE;
            rd_src_q     <= SRC_NONE;
            rd_araddr_q  <= 32'd0;
            rd_arlen_q   <= 8'd0;
            wr_state_q   <= WR_IDLE;
            wr_addr_q    <= 32'd0;
            wb_flushed_q <= 1'b0;
        end else begin
            if (start_pulse_q || cache_flush_q) begin
                wb_flushed_q <= 1'b0;
            end else if (dc_wb_flush_done) begin
                wb_flushed_q <= 1'b1;
            end

            // AXI4 Read FSM
            unique case (rd_state_q)
                RD_IDLE: begin
                    if (dc_rd_req && (wr_state_q == WR_IDLE)) begin
                        rd_src_q    <= SRC_DC;
                        rd_araddr_q <= ((dc_rd_space == 2'd2) ? axi_rom_base_q
                                      : (dc_rd_space == 2'd1) ? axi_guest_base_q
                                      : axi_ram_base_q) + dc_rd_addr;
                        rd_arlen_q  <= 8'd7;  // 8 beats = 32 bytes
                        rd_state_q  <= RD_AR;
                    end else if (ic_mem_req) begin
                        rd_src_q    <= SRC_IC;
                        rd_araddr_q <= axi_code_base_q + ic_mem_addr;
                        rd_arlen_q  <= 8'd3;  // 4 beats = 16 bytes
                        rd_state_q  <= RD_AR;
                    end
                end

                RD_AR: begin
                    if (m_axi_arready_i) begin
                        rd_state_q <= RD_DATA;
                    end
                end

                RD_DATA: begin
                    if (m_axi_rvalid_i && m_axi_rlast_i) begin
                        rd_state_q <= RD_IDLE;
                        rd_src_q   <= SRC_NONE;
                    end
                end

                default: rd_state_q <= RD_IDLE;
            endcase

            // AXI4 Write FSM (8-beat writeback burst)
            unique case (wr_state_q)
                WR_IDLE: begin
                    if (dc_wr_req) begin
                        wr_addr_q  <= ((dc_wr_space == 2'd1) ? axi_guest_base_q : axi_ram_base_q)
                                    + dc_wr_addr;
                        wr_state_q <= WR_AW;
                    end
                end

                WR_AW: begin
                    if (m_axi_awready_i) begin
                        wr_state_q <= WR_W;
                    end
                end

                WR_W: begin
                    if (dc_wr_wvalid && m_axi_wready_i && dc_wr_wlast) begin
                        wr_state_q <= WR_RESP;
                    end
                end

                WR_RESP: begin
                    if (m_axi_bvalid_i) begin
                        wr_state_q <= WR_IDLE;
                    end
                end

                default: wr_state_q <= WR_IDLE;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // AXI4-Lite Slave FSM
    // -------------------------------------------------------------------------
    logic        axil_aw_hold_q, axil_w_hold_q;
    logic [11:0] axil_awaddr_q;
    logic [31:0] axil_wdata_q;
    logic        axil_bvalid_q;
    logic        axil_rvalid_q;
    logic [31:0] axil_rdata_q;

    logic        axil_wr_fire;
    logic [11:0] axil_wr_addr;
    logic [31:0] axil_wr_data;

    always_comb begin
        s_axil_awready_o = !axil_aw_hold_q && !axil_bvalid_q;
        s_axil_wready_o  = !axil_w_hold_q  && !axil_bvalid_q;
        s_axil_bvalid_o  = axil_bvalid_q;
        s_axil_bresp_o   = 2'b00;

        s_axil_arready_o = !axil_rvalid_q;
        s_axil_rvalid_o  = axil_rvalid_q;
        s_axil_rdata_o   = axil_rdata_q;
        s_axil_rresp_o   = 2'b00;

        axil_wr_fire = (axil_aw_hold_q || (s_axil_awvalid_i && s_axil_awready_o))
                    && (axil_w_hold_q  || (s_axil_wvalid_i  && s_axil_wready_o));
        axil_wr_addr = axil_aw_hold_q ? axil_awaddr_q : s_axil_awaddr_i;
        axil_wr_data = axil_w_hold_q  ? axil_wdata_q  : s_axil_wdata_i;

        // Drive debug register read port directly from ARADDR[7:2]
        dbg_reg_idx = s_axil_araddr_i[7:2];
    end

    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_axi;
    assign unused_axi = |{s_axil_wstrb_i, m_axi_rresp_i, m_axi_bresp_i,
                          axil_wr_addr[1:0], s_axil_araddr_i[1:0]};
    /* verilator lint_on UNUSEDSIGNAL */

    always_ff @(posedge clk_i) begin
        if (!rst_ni) begin
            axil_aw_hold_q   <= 1'b0;
            axil_w_hold_q    <= 1'b0;
            axil_awaddr_q    <= 12'd0;
            axil_wdata_q     <= 32'd0;
            axil_bvalid_q    <= 1'b0;
            axil_rvalid_q    <= 1'b0;
            axil_rdata_q     <= 32'd0;
            start_pulse_q    <= 1'b0;
            rollback_pulse_q <= 1'b0;
            rollback_halt_q  <= 1'b0;
            cfg_stage2_q     <= 1'b0;
            cache_flush_q    <= 1'b0;
            entry_pc_q       <= 32'd0;
            stop_pc_q        <= 32'd0;
            budget_q         <= 64'd0;
            code_start_q     <= 32'd0;
            code_end_q       <= 32'd0;
            rom_base_q       <= 32'd0;
            rom_len_q        <= 32'd0;
            ram_base_q       <= 32'd0;
            ram_len_q        <= 32'd0;
            guest_len_q      <= 32'd0;
            axi_code_base_q  <= 32'd0;
            axi_rom_base_q   <= 32'd0;
            axi_ram_base_q   <= 32'd0;
            axi_guest_base_q <= 32'd0;
            seed_we_q        <= 1'b0;
            seed_idx_q       <= 6'd0;
            seed_val_q       <= 32'd0;
            seed_init_q      <= 1'b0;
            uart_wr_q        <= 9'd0;
            uart_rd_q        <= 9'd0;
            io_exit_seen_q   <= 1'b0;
            io_exit_code_q   <= 8'd0;
        end else begin
            // Clear 1-cycle strobes
            start_pulse_q    <= 1'b0;
            rollback_pulse_q <= 1'b0;
            cache_flush_q    <= 1'b0;
            seed_we_q        <= 1'b0;

            // Capture ISA I/O writes from core (COM1 0x03F8 -> UART FIFO, 0x00F4 -> exit)
            if (io_wr_valid) begin
                if (io_wr_port == 16'h03F8 && (uart_count < 9'd256)) begin
                    uart_fifo[uart_wr_q[7:0]] <= io_wr_data;
                    uart_wr_q <= uart_wr_q + 9'd1;
                end else if (io_wr_port == 16'h00F4) begin
                    io_exit_seen_q <= 1'b1;
                    io_exit_code_q <= io_wr_data;
                end
            end

            // AXI4-Lite Write handling
            if (axil_bvalid_q && s_axil_bready_i) begin
                axil_bvalid_q <= 1'b0;
            end
            if (axil_wr_fire) begin
                axil_aw_hold_q <= 1'b0;
                axil_w_hold_q  <= 1'b0;
                axil_bvalid_q  <= 1'b1;

                if (axil_wr_addr >= 12'h100 && axil_wr_addr < 12'h1F8) begin
                    seed_we_q   <= 1'b1;
                    seed_idx_q  <= axil_wr_addr[7:2];
                    seed_val_q  <= axil_wr_data;
                    seed_init_q <= 1'b1;
                end else begin
                    case (axil_wr_addr[11:2])
                        10'h000: begin // CTRL
                            start_pulse_q    <= axil_wr_data[0];
                            rollback_pulse_q <= axil_wr_data[1];
                            rollback_halt_q  <= axil_wr_data[2];
                            cfg_stage2_q     <= axil_wr_data[3];
                            cache_flush_q    <= axil_wr_data[4];
                            if (axil_wr_data[0]) begin
                                uart_wr_q      <= 9'd0;
                                uart_rd_q      <= 9'd0;
                                io_exit_seen_q <= 1'b0;
                                io_exit_code_q <= 8'd0;
                            end
                        end
                        10'h002: entry_pc_q       <= axil_wr_data;
                        10'h003: stop_pc_q        <= axil_wr_data;
                        10'h004: budget_q[31:0]   <= axil_wr_data;
                        10'h005: budget_q[63:32]  <= axil_wr_data;
                        10'h006: code_start_q     <= axil_wr_data;
                        10'h007: code_end_q       <= axil_wr_data;
                        10'h008: rom_base_q       <= axil_wr_data;
                        10'h009: rom_len_q        <= axil_wr_data;
                        10'h00A: ram_base_q       <= axil_wr_data;
                        10'h00B: ram_len_q        <= axil_wr_data;
                        10'h00C: guest_len_q      <= axil_wr_data;
                        10'h00D: axi_code_base_q  <= axil_wr_data;
                        10'h00E: axi_rom_base_q   <= axil_wr_data;
                        10'h00F: axi_ram_base_q   <= axil_wr_data;
                        10'h010: axi_guest_base_q <= axil_wr_data;
                        default: ;
                    endcase
                end
            end else begin
                if (s_axil_awvalid_i && s_axil_awready_o) begin
                    axil_aw_hold_q <= 1'b1;
                    axil_awaddr_q  <= s_axil_awaddr_i;
                end
                if (s_axil_wvalid_i && s_axil_wready_o) begin
                    axil_w_hold_q <= 1'b1;
                    axil_wdata_q  <= s_axil_wdata_i;
                end
            end

            // AXI4-Lite Read handling
            if (axil_rvalid_q && s_axil_rready_i) begin
                axil_rvalid_q <= 1'b0;
            end
            if (s_axil_arvalid_i && s_axil_arready_o) begin
                axil_rvalid_q <= 1'b1;
                if (s_axil_araddr_i >= 12'h100 && s_axil_araddr_i < 12'h1F8) begin
                    axil_rdata_q <= dbg_reg_val;
                end else begin
                    case (s_axil_araddr_i[11:2])
                        10'h001: axil_rdata_q <= {core_flags, 2'b00, core_link_valid,
                                                  io_exit_code_q, uart_count[6:0], io_exit_seen_q,
                                                  2'b00, stop_code, halted_o};
                        10'h011: axil_rdata_q <= core_pc;
                        10'h012: axil_rdata_q <= core_link;
                        10'h013: axil_rdata_q <= core_pending;
                        10'h014: axil_rdata_q <= core_bundles[31:0];
                        10'h015: axil_rdata_q <= core_bundles[63:32];
                        10'h016: axil_rdata_q <= core_commits[31:0];
                        10'h017: axil_rdata_q <= core_commits[63:32];
                        10'h018: axil_rdata_q <= core_cycles[31:0];
                        10'h019: axil_rdata_q <= core_cycles[63:32];
                        10'h01A: axil_rdata_q <= ic_hits;
                        10'h01B: axil_rdata_q <= ic_misses;
                        10'h01C: axil_rdata_q <= dc_hits;
                        10'h01D: axil_rdata_q <= dc_misses;
                        10'h01E: begin // UART_POP
                            if (uart_count != 9'd0) begin
                                axil_rdata_q <= {1'b1, 23'd0, uart_fifo[uart_rd_q[7:0]]};
                                uart_rd_q    <= uart_rd_q + 9'd1;
                            end else begin
                                axil_rdata_q <= 32'd0;
                            end
                        end
                        10'h020: axil_rdata_q <= init_mask[31:0];
                        10'h021: axil_rdata_q <= init_mask[63:32];
                        default: axil_rdata_q <= 32'd0;
                    endcase
                end
            end
        end
    end

endmodule
