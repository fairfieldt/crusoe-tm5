// SPDX-License-Identifier: GPL-3.0-or-later
// TM5 Gated Store Buffer (GSB).
//
// Buffers speculative uncommitted 32-bit stores, supports associative
// store-to-load forwarding, coalesces repeated writes to the same pending
// address (matching tm5.py's dict semantics and conserving GSB slots),
// drains entries in-order on commit, and flushes in 1 cycle on rollback.

module tm5_gsb #(
    parameter int DEPTH = 64
) (
    input  logic        clk_i,
    input  logic        rst_ni,

    // Speculative store enqueue (on bundle retire when !commit, or commit drain)
    input  logic        enq_valid_i,
    input  logic [31:0] enq_off_i,
    input  logic [31:0] enq_data_i,

    // Associative lookup for LSU load forwarding (and coalescing check)
    input  logic [31:0] fwd_off_i,
    output logic        fwd_hit_o,
    output logic [31:0] fwd_data_o,

    // Coalescing check for enq_off_i (so store-limit isn't triggered on overwrite)
    output logic        enq_matches_o,

    // Drain pop interface (in-order oldest-first drain to RAM/AXI on commit)
    input  logic        drain_pop_i,
    output logic        drain_valid_o,
    output logic        drain_last_o,
    output logic [31:0] drain_off_o,
    output logic [31:0] drain_data_o,

    // 1-cycle rollback flush
    input  logic        flush_i,

    output logic [$clog2(DEPTH+1)-1:0] count_o,
    output logic                       full_o
);

    localparam int IDX_W = $clog2(DEPTH);
    localparam int CNT_W = $clog2(DEPTH + 1);

    logic [31:0]       entry_off  [0:DEPTH-1];
    logic [31:0]       entry_data [0:DEPTH-1];
    logic [CNT_W-1:0]  count_q;
    logic [IDX_W-1:0]  drain_ptr_q;

    logic              enq_hit;
    logic [IDX_W-1:0]  enq_hit_idx;

    always_comb begin
        fwd_hit_o     = 1'b0;
        fwd_data_o    = 32'd0;
        enq_hit       = 1'b0;
        enq_hit_idx   = '0;

        for (int i = 0; i < DEPTH; i++) begin
            if (CNT_W'(i) < count_q) begin
                if (entry_off[i] == fwd_off_i) begin
                    fwd_hit_o  = 1'b1;
                    fwd_data_o = entry_data[i];
                end
                if (entry_off[i] == enq_off_i) begin
                    enq_hit     = 1'b1;
                    enq_hit_idx = IDX_W'(i);
                end
            end
        end

        enq_matches_o = enq_hit;
        count_o       = count_q;
        full_o        = (count_q == CNT_W'(DEPTH));
        drain_valid_o = (CNT_W'(drain_ptr_q) < count_q);
        drain_last_o  = drain_valid_o && (CNT_W'(drain_ptr_q) + CNT_W'(1) >= count_q);
        drain_off_o   = entry_off[drain_ptr_q];
        drain_data_o  = entry_data[drain_ptr_q];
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
                entry_data[enq_hit_idx] <= enq_data_i;
            end else if (count_q < CNT_W'(DEPTH)) begin
                entry_off[count_q[IDX_W-1:0]]  <= enq_off_i;
                entry_data[count_q[IDX_W-1:0]] <= enq_data_i;
                count_q <= count_q + CNT_W'(1);
            end
        end
    end

endmodule
