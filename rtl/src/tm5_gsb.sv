// SPDX-License-Identifier: GPL-3.0-or-later
// TM5 Gated Store Buffer (GSB) with per-byte lane enables and dual CMS/Guest spaces.
//
// Buffers speculative uncommitted stores (word-aligned offset + 4-bit byte mask),
// supports per-byte associative store-to-load forwarding, merges/coalesces repeated
// writes to the same (space, word) entry, drains entries in-order on commit with
// AXI4-compatible byte strobes, and flushes in 1 cycle on rollback.

module tm5_gsb #(
    parameter int DEPTH = 64
) (
    input  logic        clk_i,
    input  logic        rst_ni,

    // Speculative store enqueue
    input  logic        enq_valid_i,
    input  logic        enq_is_guest_i,
    input  logic [31:0] enq_off_i,     // word-aligned offset (bits [1:0] == 0)
    input  logic [31:0] enq_data_i,
    input  logic [3:0]  enq_strb_i,

    // Associative per-byte lookup for LSU load forwarding
    input  logic        fwd_is_guest_i,
    input  logic [31:0] fwd_off_i,     // word-aligned offset (bits [1:0] == 0)
    output logic [3:0]  fwd_be_o,
    output logic [31:0] fwd_data_o,

    // Coalescing check for enq_off_i (so store-limit isn't triggered on overwrite)
    output logic        enq_matches_o,

    // Drain pop interface (in-order oldest-first drain to RAM/AXI on commit)
    input  logic        drain_pop_i,
    output logic        drain_valid_o,
    output logic        drain_last_o,
    output logic        drain_is_guest_o,
    output logic [31:0] drain_off_o,
    output logic [31:0] drain_data_o,
    output logic [3:0]  drain_strb_o,

    // 1-cycle rollback flush
    input  logic        flush_i,

    output logic [$clog2(DEPTH+1)-1:0] count_o,
    output logic                       full_o,
    output logic                       near_full_o
);

    localparam int IDX_W = $clog2(DEPTH);
    localparam int CNT_W = $clog2(DEPTH + 1);

    logic              entry_guest [0:DEPTH-1];
    logic [31:0]       entry_off   [0:DEPTH-1];
    logic [31:0]       entry_data  [0:DEPTH-1];
    logic [3:0]        entry_strb  [0:DEPTH-1];
    logic [CNT_W-1:0]  count_q;
    logic [IDX_W-1:0]  drain_ptr_q;

    logic              enq_hit;
    logic [IDX_W-1:0]  enq_hit_idx;

    always_comb begin
        fwd_be_o    = 4'b0000;
        fwd_data_o  = 32'd0;
        enq_hit     = 1'b0;
        enq_hit_idx = '0;

        for (int i = 0; i < DEPTH; i++) begin
            if (CNT_W'(i) < count_q) begin
                if ((entry_guest[i] == fwd_is_guest_i) && (entry_off[i] == fwd_off_i)) begin
                    fwd_be_o   = entry_strb[i];
                    fwd_data_o = entry_data[i];
                end
                if ((entry_guest[i] == enq_is_guest_i) && (entry_off[i] == enq_off_i)) begin
                    enq_hit     = 1'b1;
                    enq_hit_idx = IDX_W'(i);
                end
            end
        end

        enq_matches_o    = enq_hit;
        count_o          = count_q;
        full_o           = (count_q == CNT_W'(DEPTH));
        near_full_o      = (count_q >= CNT_W'(DEPTH - 1));
        drain_valid_o    = (CNT_W'(drain_ptr_q) < count_q);
        drain_last_o     = drain_valid_o && (CNT_W'(drain_ptr_q) + CNT_W'(1) >= count_q);
        drain_is_guest_o = entry_guest[drain_ptr_q];
        drain_off_o      = entry_off[drain_ptr_q];
        drain_data_o     = entry_data[drain_ptr_q];
        drain_strb_o     = entry_strb[drain_ptr_q];
    end

    always_ff @(posedge clk_i) begin
        if (!rst_ni || flush_i) begin
            count_q     <= '0;
            drain_ptr_q <= '0;
        end else if (drain_pop_i) begin
            if (CNT_W'(drain_ptr_q) + CNT_W'(1) >= count_q) begin
                count_q     <= '0;
                drain_ptr_q <= '0;
            end else begin
                drain_ptr_q <= drain_ptr_q + IDX_W'(1);
            end
        end else if (enq_valid_i) begin
            if (enq_hit) begin
                for (int b = 0; b < 4; b++) begin
                    if (enq_strb_i[b]) begin
                        entry_data[enq_hit_idx][b*8 +: 8] <= enq_data_i[b*8 +: 8];
                        entry_strb[enq_hit_idx][b]        <= 1'b1;
                    end
                end
            end else if (count_q < CNT_W'(DEPTH)) begin
                entry_guest[count_q[IDX_W-1:0]] <= enq_is_guest_i;
                entry_off[count_q[IDX_W-1:0]]   <= enq_off_i;
                entry_data[count_q[IDX_W-1:0]]  <= enq_data_i;
                entry_strb[count_q[IDX_W-1:0]]  <= enq_strb_i;
                count_q <= count_q + CNT_W'(1);
            end
        end
    end

endmodule
