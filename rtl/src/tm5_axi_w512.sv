// SPDX-License-Identifier: GPL-3.0-or-later
// Synthesizable 32-bit AXI4 Slave -> Wide (128-bit / 512-bit) AXI4 Master Width Adapter.
//
// Bridges `tm5_axi_top`'s 32-bit INCR burst master (4-beat 16B L1I refills, 8-beat 32B
// L1D refills & writebacks) onto wide FPGA DDR4 controllers:
//   - AWS EC2 f2.6xlarge (`VU47P` sh_ddr): M_DATA_W = 512 (64 bytes/beat)
//   - AMD Kria KV260 (`XCK26` S_AXI_HP0):  M_DATA_W = 128 (16 bytes/beat)
//
// Assumes bursts are naturally aligned to their transfer size (16B or 32B) and <= M_DATA_W/8
// bytes (for M_DATA_W=512, every L1I/L1D refill or writeback is a SINGLE 1-beat wide transfer;
// for M_DATA_W=128, 32B bursts automatically split cleanly into 2 wide beats!).

module tm5_axi_w512 #(
    parameter int M_DATA_W = 512,   // 512 for AWS F2 DDR4, 128 for KV260 HP0
    parameter int M_ADDR_W = 64,    // 64 for AWS F2 DDR4, 32/49 for KV260 HP0
    parameter int M_ID_W   = 6
) (
    input  logic                    clk_i,
    input  logic                    rst_ni,
    input  logic [M_ADDR_W-1:0]     base_offset_i, // upper DDR base added to 32-bit addr

    // 32-bit AXI4 Slave (from tm5_axi_top m_axi_*)
    input  logic                    s_arvalid_i,
    output logic                    s_arready_o,
    input  logic [31:0]             s_araddr_i,
    input  logic [7:0]              s_arlen_i,
    input  logic [2:0]              s_arsize_i,
    input  logic [1:0]              s_arburst_i,

    output logic                    s_rvalid_o,
    input  logic                    s_rready_i,
    output logic [31:0]             s_rdata_o,
    output logic                    s_rlast_o,
    output logic [1:0]              s_rresp_o,

    input  logic                    s_awvalid_i,
    output logic                    s_awready_o,
    input  logic [31:0]             s_awaddr_i,
    input  logic [7:0]              s_awlen_i,
    input  logic [2:0]              s_awsize_i,
    input  logic [1:0]              s_awburst_i,

    input  logic                    s_wvalid_i,
    output logic                    s_wready_o,
    input  logic [31:0]             s_wdata_i,
    input  logic [3:0]              s_wstrb_i,
    input  logic                    s_wlast_i,

    output logic                    s_bvalid_o,
    input  logic                    s_bready_i,
    output logic [1:0]              s_bresp_o,

    // Wide AXI4 Master (to AWS F2 sh_ddr / KV260 S_AXI_HP0)
    output logic                    m_arvalid_o,
    input  logic                    m_arready_i,
    output logic [M_ID_W-1:0]       m_arid_o,
    output logic [M_ADDR_W-1:0]     m_araddr_o,
    output logic [7:0]              m_arlen_o,
    output logic [2:0]              m_arsize_o,
    output logic [1:0]              m_arburst_o,

    input  logic                    m_rvalid_i,
    output logic                    m_rready_o,
    input  logic [M_ID_W-1:0]       m_rid_i,
    input  logic [M_DATA_W-1:0]     m_rdata_i,
    input  logic                    m_rlast_i,
    input  logic [1:0]              m_rresp_i,

    output logic                    m_awvalid_o,
    input  logic                    m_awready_i,
    output logic [M_ID_W-1:0]       m_awid_o,
    output logic [M_ADDR_W-1:0]     m_awaddr_o,
    output logic [7:0]              m_awlen_o,
    output logic [2:0]              m_awsize_o,
    output logic [1:0]              m_awburst_o,

    output logic                    m_wvalid_o,
    input  logic                    m_wready_i,
    output logic [M_DATA_W-1:0]     m_wdata_o,
    output logic [M_DATA_W/8-1:0]   m_wstrb_o,
    output logic                    m_wlast_o,

    input  logic                    m_bvalid_i,
    output logic                    m_bready_o,
    input  logic [M_ID_W-1:0]       m_bid_i,
    input  logic [1:0]              m_bresp_i
);

    localparam int M_STRB_W   = M_DATA_W / 8;
    localparam int M_WORDS    = M_DATA_W / 32;
    localparam int M_OFF_W    = $clog2(M_STRB_W);
    localparam int M_WIDX_W   = $clog2(M_WORDS);
    localparam logic [2:0] M_AXSIZE = 3'($clog2(M_STRB_W));

    // -------------------------------------------------------------------------
    // Read Channel: fetch 1 wide beat at a time and unpack 32-bit beats to slave
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        R_IDLE,
        R_AR,
        R_WAIT_DATA,
        R_UNPACK
    } r_state_e;

    r_state_e              r_state_q;
    logic [31:0]           r_cur_addr_q;
    logic [7:0]            r_beats_rem_q;
    logic [M_DATA_W-1:0]   r_buf_q;
    logic [1:0]            r_resp_q;

    logic [M_WIDX_W-1:0]   r_widx;
    logic [M_ADDR_W-1:0]   r_full_addr;

    // -------------------------------------------------------------------------
    // Write Channel: pack 32-bit beats into wide beat(s), issue wide AW/W/B
    // -------------------------------------------------------------------------
    typedef enum logic [2:0] {
        W_IDLE,
        W_GATHER,
        W_AW,
        W_W,
        W_B,
        W_S_RESP
    } w_state_e;

    w_state_e              w_state_q;
    logic [31:0]           w_cur_addr_q;
    logic [31:0]           w_beat_addr_q;
    logic [7:0]            w_beats_rem_q;
    logic [M_DATA_W-1:0]   w_buf_q;
    logic [M_STRB_W-1:0]   w_strb_q;
    logic [1:0]            w_resp_q;
    logic                  w_s_done_q;

    logic [M_WIDX_W-1:0]   w_widx;
    logic [M_ADDR_W-1:0]   w_full_addr;

    always_comb begin
        r_widx      = r_cur_addr_q[2 + M_WIDX_W - 1 : 2];
        r_full_addr = base_offset_i + {{(M_ADDR_W-32){1'b0}}, r_cur_addr_q[31:M_OFF_W], {M_OFF_W{1'b0}}};

        s_arready_o = (r_state_q == R_IDLE);
        m_arvalid_o = (r_state_q == R_AR);
        m_arid_o    = '0;
        m_araddr_o  = r_full_addr;
        m_arlen_o   = 8'd0;      // 1 wide beat per cache-line slice
        m_arsize_o  = M_AXSIZE;
        m_arburst_o = 2'b01;
        m_rready_o  = (r_state_q == R_WAIT_DATA);

        s_rvalid_o  = (r_state_q == R_UNPACK);
        s_rdata_o   = r_buf_q[r_widx * 32 +: 32];
        s_rlast_o   = (r_beats_rem_q == 8'd0);
        s_rresp_o   = r_resp_q;

        w_widx      = w_cur_addr_q[2 + M_WIDX_W - 1 : 2];
        w_full_addr = base_offset_i + {{(M_ADDR_W-32){1'b0}}, w_beat_addr_q[31:M_OFF_W], {M_OFF_W{1'b0}}};

        s_awready_o = (w_state_q == W_IDLE);
        s_wready_o  = (w_state_q == W_GATHER);
        s_bvalid_o  = (w_state_q == W_S_RESP);
        s_bresp_o   = w_resp_q;

        m_awvalid_o = (w_state_q == W_AW);
        m_awid_o    = '0;
        m_awaddr_o  = w_full_addr;
        m_awlen_o   = 8'd0;
        m_awsize_o  = M_AXSIZE;
        m_awburst_o = 2'b01;
        m_wvalid_o  = (w_state_q == W_W);
        m_wdata_o   = w_buf_q;
        m_wstrb_o   = w_strb_q;
        m_wlast_o   = 1'b1;
        m_bready_o  = (w_state_q == W_B);
    end

    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_w512;
    assign unused_w512 = |{s_arsize_i, s_arburst_i, s_awsize_i, s_awburst_i,
                           m_rid_i, m_rlast_i, m_bid_i,
                           r_cur_addr_q[1:0], w_cur_addr_q[1:0], w_beat_addr_q[M_OFF_W-1:0]};
    /* verilator lint_on UNUSEDSIGNAL */

    always_ff @(posedge clk_i) begin
        if (!rst_ni) begin
            r_state_q     <= R_IDLE;
            r_cur_addr_q  <= 32'd0;
            r_beats_rem_q <= 8'd0;
            r_buf_q       <= '0;
            r_resp_q      <= 2'b00;
            w_state_q     <= W_IDLE;
            w_cur_addr_q  <= 32'd0;
            w_beat_addr_q <= 32'd0;
            w_beats_rem_q <= 8'd0;
            w_buf_q       <= '0;
            w_strb_q      <= '0;
            w_resp_q      <= 2'b00;
            w_s_done_q    <= 1'b0;
        end else begin
            // Read FSM
            unique case (r_state_q)
                R_IDLE: begin
                    if (s_arvalid_i) begin
                        r_cur_addr_q  <= s_araddr_i;
                        r_beats_rem_q <= s_arlen_i;
                        r_state_q     <= R_AR;
                    end
                end
                R_AR: begin
                    if (m_arready_i) begin
                        r_state_q <= R_WAIT_DATA;
                    end
                end
                R_WAIT_DATA: begin
                    if (m_rvalid_i) begin
                        r_buf_q   <= m_rdata_i;
                        r_resp_q  <= m_rresp_i;
                        r_state_q <= R_UNPACK;
                    end
                end
                R_UNPACK: begin
                    if (s_rready_i) begin
                        if (r_beats_rem_q == 8'd0) begin
                            r_state_q <= R_IDLE;
                        end else begin
                            logic [31:0] next_a;
                            next_a = r_cur_addr_q + 32'd4;
                            r_cur_addr_q  <= next_a;
                            r_beats_rem_q <= r_beats_rem_q - 8'd1;
                            // Crossed wide beat boundary? Fetch next wide beat!
                            if (next_a[31:M_OFF_W] != r_cur_addr_q[31:M_OFF_W]) begin
                                r_state_q <= R_AR;
                            end
                        end
                    end
                end
                default: r_state_q <= R_IDLE;
            endcase

            // Write FSM
            unique case (w_state_q)
                W_IDLE: begin
                    if (s_awvalid_i) begin
                        w_cur_addr_q  <= s_awaddr_i;
                        w_beat_addr_q <= s_awaddr_i;
                        w_beats_rem_q <= s_awlen_i;
                        w_buf_q       <= '0;
                        w_strb_q      <= '0;
                        w_resp_q      <= 2'b00;
                        w_s_done_q    <= 1'b0;
                        w_state_q     <= W_GATHER;
                    end
                end
                W_GATHER: begin
                    if (s_wvalid_i) begin
                        logic [31:0] next_a;
                        logic        is_last;
                        w_buf_q[w_widx * 32 +: 32] <= s_wdata_i;
                        w_strb_q[w_widx * 4 +: 4]  <= s_wstrb_i;
                        next_a  = w_cur_addr_q + 32'd4;
                        is_last = s_wlast_i || (w_beats_rem_q == 8'd0);
                        w_cur_addr_q <= next_a;
                        if (!is_last) begin
                            w_beats_rem_q <= w_beats_rem_q - 8'd1;
                        end
                        if (is_last) begin
                            w_s_done_q <= 1'b1;
                            w_state_q  <= W_AW;
                        end else if (next_a[31:M_OFF_W] != w_cur_addr_q[31:M_OFF_W]) begin
                            // Flush current wide beat before gathering next wide beat
                            w_s_done_q <= 1'b0;
                            w_state_q  <= W_AW;
                        end
                    end
                end
                W_AW: begin
                    if (m_awready_i) begin
                        w_state_q <= W_W;
                    end
                end
                W_W: begin
                    if (m_wready_i) begin
                        w_state_q <= W_B;
                    end
                end
                W_B: begin
                    if (m_bvalid_i) begin
                        w_resp_q <= w_resp_q | m_bresp_i;
                        if (w_s_done_q) begin
                            w_state_q <= W_S_RESP;
                        end else begin
                            w_beat_addr_q <= w_cur_addr_q;
                            w_buf_q       <= '0;
                            w_strb_q      <= '0;
                            w_state_q     <= W_GATHER;
                        end
                    end
                end
                W_S_RESP: begin
                    if (s_bready_i) begin
                        w_state_q <= W_IDLE;
                    end
                end
                default: w_state_q <= W_IDLE;
            endcase
        end
    end

endmodule
