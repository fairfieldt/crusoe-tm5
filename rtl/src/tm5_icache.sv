// SPDX-License-Identifier: GPL-3.0-or-later
// Synthesizable Direct-Mapped 128-bit Banked L1 Instruction Cache for TM5 VLIW.
//
// Stores LINES x 16-byte lines (default 1024 lines = 16 KiB; 4096 = 64 KiB) split into
// Even/Odd 64-bit BRAM banks so ANY 8-byte aligned 64-bit or 128-bit VLIW bundle
// (even one straddling a 16-byte line boundary at offset +8!) hits in 1 cycle.
// On a miss, refills the missing 16-byte line via a 4-beat 32-bit burst request.

module tm5_icache #(
    parameter int LINES = 1024  // 1024 x 16B = 16 KiB (4096 = 64 KiB TM5800 full size)
) (
    input  logic         clk_i,
    input  logic         rst_ni,
    input  logic         flush_i,

    // Core pipelined 128-bit IF interface
    input  logic         req_i,
    input  logic [31:0]  off_i,       // 8-byte aligned byte offset from code_start
    output logic         req_ready_o,
    output logic         rvalid_o,
    output logic [127:0] rdata_o,

    // External 32-bit 4-beat burst refill interface (to AXI4 master arbiter)
    output logic         mem_req_o,
    output logic [31:0]  mem_addr_o,  // 16-byte aligned byte offset
    input  logic         mem_gnt_i,
    input  logic         mem_rvalid_i,
    input  logic [31:0]  mem_rdata_i,
    input  logic         mem_rlast_i,

    // Performance counters
    output logic [31:0]  hits_o,
    output logic [31:0]  misses_o
);

    localparam int IDX_W = $clog2(LINES);
    localparam int TAG_W = 32 - 4 - IDX_W;

    typedef enum logic [2:0] {
        IC_IDLE,
        IC_FILL_REQ,
        IC_FILL_DATA,
        IC_RECHECK
    } ic_state_e;

    ic_state_e state_q;

    // Even (addr[3]==0) and Odd (addr[3]==1) 64-bit data banks + tag/valid arrays
    logic [LINES-1:0] valid_q;
    logic [TAG_W-1:0] tag_mem   [0:LINES-1];
    logic [63:0]      bank0_mem [0:LINES-1];  // bytes [7:0] of 16B line
    logic [63:0]      bank1_mem [0:LINES-1];  // bytes [15:8] of 16B line

    // Registered lookup state (1-cycle synchronous BRAM pipeline)
    logic             pend_q;
    logic [31:0]      pend_off_q;
    logic [63:0]      rd_b0_cur_q, rd_b1_cur_q, rd_b0_nxt_q;
    logic [TAG_W-1:0] rd_tag_cur_q, rd_tag_nxt_q;
    logic             rd_vld_cur_q, rd_vld_nxt_q;

    // Refill line buffer (4 x 32-bit beats = 16 bytes)
    logic [31:0]      fill_line_addr_q;  // 16-byte aligned offset being refilled
    logic [1:0]       fill_beat_q;
    logic [31:0]      fill_w0_q, fill_w1_q, fill_w2_q;

    logic [31:0]      hits_q, misses_q;

    // Next-cycle lookup indices (computed from off_i on new req, or pend_off_q on recheck)
    logic [IDX_W-1:0] lk_idx0, lk_idx1;
    logic [27:0]      pend_line1;
    logic [TAG_W-1:0] pend_tag0, pend_tag1;
    logic             pend_is_odd;
    logic             hit0, hit1, needs_line1, full_hit;
    logic [63:0]      low64, high64;
    logic             is_128_bundle;

    always_comb begin
        lk_idx0       = (state_q == IC_RECHECK)
                      ? pend_off_q[4 + IDX_W - 1 : 4]
                      : off_i[4 + IDX_W - 1 : 4];
        lk_idx1       = lk_idx0 + IDX_W'(1);

        pend_is_odd   = pend_off_q[3];
        pend_line1    = pend_off_q[31:4] + 28'd1;
        pend_tag0     = pend_off_q[31 : 4 + IDX_W];
        pend_tag1     = pend_line1[27 : IDX_W];

        hit0          = rd_vld_cur_q && (rd_tag_cur_q == pend_tag0);
        hit1          = rd_vld_nxt_q && (rd_tag_nxt_q == pend_tag1);

        low64         = pend_is_odd ? rd_b1_cur_q : rd_b0_cur_q;
        high64        = pend_is_odd ? rd_b0_nxt_q : rd_b1_cur_q;
        // Form 0 (128-bit bundle) has word1[30:29] == 2'b00 (bits [62:61] of low64)
        is_128_bundle = (low64[62:61] == 2'b00);
        needs_line1   = pend_is_odd && is_128_bundle;
        full_hit      = hit0 && (!needs_line1 || hit1);

        // Ready to accept a new pipelined fetch whenever idle AND not stalling on a miss
        req_ready_o = (state_q == IC_IDLE) && (!pend_q || full_hit);
        rvalid_o    = (state_q == IC_IDLE) && pend_q && full_hit;
        rdata_o     = {high64, low64};

        mem_req_o   = (state_q == IC_FILL_REQ);
        mem_addr_o  = fill_line_addr_q;

        hits_o      = hits_q;
        misses_o    = misses_q;
    end

    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_ic;
    assign unused_ic = |{off_i[2:0], pend_off_q[2:0], pend_line1[IDX_W-1:0]};
    /* verilator lint_on UNUSEDSIGNAL */

    always_ff @(posedge clk_i) begin
        if (!rst_ni || flush_i) begin
            state_q          <= IC_IDLE;
            valid_q          <= '0;
            pend_q           <= 1'b0;
            pend_off_q       <= 32'd0;
            rd_b0_cur_q      <= 64'd0;
            rd_b1_cur_q      <= 64'd0;
            rd_b0_nxt_q      <= 64'd0;
            rd_tag_cur_q     <= '0;
            rd_tag_nxt_q     <= '0;
            rd_vld_cur_q     <= 1'b0;
            rd_vld_nxt_q     <= 1'b0;
            fill_line_addr_q <= 32'd0;
            fill_beat_q      <= 2'd0;
            fill_w0_q        <= 32'd0;
            fill_w1_q        <= 32'd0;
            fill_w2_q        <= 32'd0;
            if (!rst_ni) begin
                hits_q   <= 32'd0;
                misses_q <= 32'd0;
            end
        end else begin
            unique case (state_q)
                IC_IDLE: begin
                    if (pend_q && !full_hit) begin
                        // Miss on line0 (or line1 for odd 128-bit straddle)
                        misses_q         <= misses_q + 32'd1;
                        fill_line_addr_q <= !hit0 ? {pend_off_q[31:4], 4'b0000}
                                                  : {(pend_off_q[31:4] + 28'd1), 4'b0000};
                        fill_beat_q      <= 2'd0;
                        state_q          <= IC_FILL_REQ;
                    end else begin
                        if (pend_q && full_hit) begin
                            hits_q <= hits_q + 32'd1;
                        end
                        if (req_i) begin
                            pend_q       <= 1'b1;
                            pend_off_q   <= off_i;
                            rd_b0_cur_q  <= bank0_mem[lk_idx0];
                            rd_b1_cur_q  <= bank1_mem[lk_idx0];
                            rd_b0_nxt_q  <= bank0_mem[lk_idx1];
                            rd_tag_cur_q <= tag_mem[lk_idx0];
                            rd_tag_nxt_q <= tag_mem[lk_idx1];
                            rd_vld_cur_q <= valid_q[lk_idx0];
                            rd_vld_nxt_q <= valid_q[lk_idx1];
                        end else begin
                            pend_q <= 1'b0;
                        end
                    end
                end

                IC_FILL_REQ: begin
                    if (mem_gnt_i) begin
                        fill_beat_q <= 2'd0;
                        state_q     <= IC_FILL_DATA;
                    end
                end

                IC_FILL_DATA: begin
                    if (mem_rvalid_i) begin
                        unique case (fill_beat_q)
                            2'd0: fill_w0_q <= mem_rdata_i;
                            2'd1: fill_w1_q <= mem_rdata_i;
                            2'd2: fill_w2_q <= mem_rdata_i;
                            2'd3: begin
                                logic [IDX_W-1:0] fidx;
                                fidx = fill_line_addr_q[4 + IDX_W - 1 : 4];
                                bank0_mem[fidx] <= {fill_w1_q, fill_w0_q};
                                bank1_mem[fidx] <= {mem_rdata_i, fill_w2_q};
                                tag_mem[fidx]   <= fill_line_addr_q[31 : 4 + IDX_W];
                                valid_q[fidx]   <= 1'b1;
                            end
                        endcase
                        fill_beat_q <= fill_beat_q + 2'd1;
                        if (mem_rlast_i || fill_beat_q == 2'd3) begin
                            state_q <= IC_RECHECK;
                        end
                    end
                end

                IC_RECHECK: begin
                    // Re-read BRAM banks for pend_off_q and return to IC_IDLE
                    rd_b0_cur_q  <= bank0_mem[lk_idx0];
                    rd_b1_cur_q  <= bank1_mem[lk_idx0];
                    rd_b0_nxt_q  <= bank0_mem[lk_idx1];
                    rd_tag_cur_q <= tag_mem[lk_idx0];
                    rd_tag_nxt_q <= tag_mem[lk_idx1];
                    rd_vld_cur_q <= valid_q[lk_idx0];
                    rd_vld_nxt_q <= valid_q[lk_idx1];
                    state_q      <= IC_IDLE;
                end

                default: state_q <= IC_IDLE;
            endcase
        end
    end

endmodule
