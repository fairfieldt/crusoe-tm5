// SPDX-License-Identifier: GPL-3.0-or-later
// TM5 Non-Blocking 3-Pointer Gated Store Buffer (GSB) with per-byte lane enables.
//
// Partitioned circular FIFO [drain_ptr .. commit_ptr .. tail_ptr):
//   - [drain_ptr  .. commit_ptr): committed stores draining in the background to L1D/RAM
//   - [commit_ptr .. tail_ptr  ): speculative uncommitted stores
//
// Key properties:
//   - Zero stall on commit: commit_i simply advances commit_ptr <= next_tail in 1 cycle
//     while background drain streams committed entries to dmem_wr concurrently with new bundles.
//   - Exact 1-cycle rollback: rollback_i sets tail_ptr <= commit_ptr, discarding only
//     speculative stores while preserving already-committed stores still draining.
//   - Associative oldest-to-newest per-byte forwarding across BOTH committed and speculative
//     zones so loads always observe the freshest byte lanes.
//   - Speculative-zone address coalescing (matches tm5.py's dict semantics for pending count).

module tm5_gsb #(
    parameter int DEPTH = 64
) (
    input  logic        clk_i,
    input  logic        rst_ni,
    input  logic        clear_all_i,    // Full reset on fixture start_i

    // Speculative store enqueue (can happen simultaneously with commit_i and drain_pop_i!)
    input  logic        enq_valid_i,
    input  logic        enq_is_guest_i,
    input  logic [31:0] enq_off_i,      // word-aligned offset (bits [1:0] == 0)
    input  logic [31:0] enq_data_i,
    input  logic [3:0]  enq_strb_i,

    // Single-cycle commit & rollback strobes
    input  logic        commit_i,       // Promotes all speculative stores (including enq_valid_i)
    input  logic        rollback_i,     // Discards all speculative stores in 1 cycle

    // Associative per-byte forwarding lookup (scans committed + speculative oldest->newest)
    input  logic        fwd_is_guest_i,
    input  logic [31:0] fwd_off_i,
    output logic [3:0]  fwd_be_o,
    output logic [31:0] fwd_data_o,

    // Coalescing match in speculative zone for enq_off_i
    output logic        enq_matches_o,

    // Background drain port (oldest committed store -> L1D/AXI)
    input  logic        drain_pop_i,
    output logic        drain_valid_o,
    output logic        drain_is_guest_o,
    output logic [31:0] drain_off_o,
    output logic [31:0] drain_data_o,
    output logic [3:0]  drain_strb_o,

    // Occupancy & status
    output logic [$clog2(DEPTH+1)-1:0] spec_count_o,   // Uncommitted architectural pending count
    output logic                       spec_full_o,    // Speculative limit reached (store-limit)
    output logic                       spec_near_full_o,
    output logic                       buf_full_o,     // Total FIFO full (backpressure stall)
    output logic                       buf_near_full_o,
    output logic                       drain_empty_o   // True when no committed stores remain
);

    localparam int IDX_W = $clog2(DEPTH);
    localparam int CNT_W = $clog2(DEPTH + 1);
    localparam int PTR_W = IDX_W + 1;  // Extra wrap bit for full/empty distinction

    logic              entry_guest [0:DEPTH-1];
    logic [31:0]       entry_off   [0:DEPTH-1];
    logic [31:0]       entry_data  [0:DEPTH-1];
    logic [3:0]        entry_strb  [0:DEPTH-1];

    logic [PTR_W-1:0]  drain_ptr_q;
    logic [PTR_W-1:0]  commit_ptr_q;
    logic [PTR_W-1:0]  tail_ptr_q;

    logic [CNT_W-1:0]  total_count;
    logic [CNT_W-1:0]  commit_count;
    logic [CNT_W-1:0]  spec_count;

    logic              enq_hit;
    logic [IDX_W-1:0]  enq_hit_idx;

    always_comb begin
        logic [IDX_W-1:0] fslot;
        logic [IDX_W-1:0] eslot;

        total_count  = tail_ptr_q - drain_ptr_q;
        commit_count = commit_ptr_q - drain_ptr_q;
        spec_count   = tail_ptr_q - commit_ptr_q;

        // Associative oldest-to-newest per-byte forwarding across ALL live entries
        fwd_be_o   = 4'b0000;
        fwd_data_o = 32'd0;
        fslot      = '0;
        for (int k = 0; k < DEPTH; k++) begin
            fslot = IDX_W'(drain_ptr_q[IDX_W-1:0] + IDX_W'(k));
            if (CNT_W'(k) < total_count) begin
                if ((entry_guest[fslot] == fwd_is_guest_i) && (entry_off[fslot] == fwd_off_i)) begin
                    for (int b = 0; b < 4; b++) begin
                        if (entry_strb[fslot][b]) begin
                            fwd_be_o[b]            = 1'b1;
                            fwd_data_o[b*8 +: 8]   = entry_data[fslot][b*8 +: 8];
                        end
                    end
                end
            end
        end

        // Coalescing search ONLY inside speculative zone [commit_ptr .. tail_ptr)
        enq_hit     = 1'b0;
        enq_hit_idx = '0;
        eslot       = '0;
        for (int k = 0; k < DEPTH; k++) begin
            eslot = IDX_W'(commit_ptr_q[IDX_W-1:0] + IDX_W'(k));
            if (CNT_W'(k) < spec_count) begin
                if ((entry_guest[eslot] == enq_is_guest_i) && (entry_off[eslot] == enq_off_i)) begin
                    enq_hit     = 1'b1;
                    enq_hit_idx = eslot;
                end
            end
        end

        enq_matches_o    = enq_hit;
        spec_count_o     = spec_count;
        spec_full_o      = (spec_count == CNT_W'(DEPTH));
        spec_near_full_o = (spec_count >= CNT_W'(DEPTH - 1));
        buf_full_o       = (total_count == CNT_W'(DEPTH));
        buf_near_full_o  = (total_count >= CNT_W'(DEPTH - 1));
        drain_empty_o    = (commit_count == '0);

        drain_valid_o    = (commit_count != '0);
        drain_is_guest_o = entry_guest[drain_ptr_q[IDX_W-1:0]];
        drain_off_o      = entry_off[drain_ptr_q[IDX_W-1:0]];
        drain_data_o     = entry_data[drain_ptr_q[IDX_W-1:0]];
        drain_strb_o     = entry_strb[drain_ptr_q[IDX_W-1:0]];
    end

    always_ff @(posedge clk_i) begin
        if (!rst_ni || clear_all_i) begin
            drain_ptr_q  <= '0;
            commit_ptr_q <= '0;
            tail_ptr_q   <= '0;
        end else begin
            logic [PTR_W-1:0] next_drain;
            logic [PTR_W-1:0] next_tail;
            logic [PTR_W-1:0] next_commit;

            next_drain  = drain_ptr_q;
            next_tail   = tail_ptr_q;
            next_commit = commit_ptr_q;

            // 1. Background drain pop of oldest committed entry
            if (drain_pop_i && (commit_count != '0)) begin
                next_drain = drain_ptr_q + PTR_W'(1);
            end

            // 2. Rollback vs. Enqueue + Commit
            if (rollback_i) begin
                next_tail = commit_ptr_q;
            end else begin
                if (enq_valid_i) begin
                    if (enq_hit) begin
                        for (int b = 0; b < 4; b++) begin
                            if (enq_strb_i[b]) begin
                                entry_data[enq_hit_idx][b*8 +: 8] <= enq_data_i[b*8 +: 8];
                                entry_strb[enq_hit_idx][b]        <= 1'b1;
                            end
                        end
                    end else begin
                        logic [IDX_W-1:0] wslot;
                        wslot = tail_ptr_q[IDX_W-1:0];
                        entry_guest[wslot] <= enq_is_guest_i;
                        entry_off[wslot]   <= enq_off_i;
                        entry_data[wslot]  <= enq_data_i;
                        entry_strb[wslot]  <= enq_strb_i;
                        next_tail = tail_ptr_q + PTR_W'(1);
                    end
                end
                if (commit_i) begin
                    next_commit = next_tail;
                end
            end

            drain_ptr_q  <= next_drain;
            commit_ptr_q <= next_commit;
            tail_ptr_q   <= next_tail;
        end
    end

endmodule
