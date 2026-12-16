// SPDX-License-Identifier: GPL-3.0-or-later
// TM5 shadowed integer register file (64 x 32-bit, r63 hardwired zero, r62 discard sink).
//
// Synthesizes cleanly into flip-flops on UltraScale+ (~4k FFs for working + shadow)
// enabling single-cycle parallel commit (working -> shadow) and single-cycle parallel
// rollback (shadow -> working), matching Crusoe's speculative execution contract.

module tm5_regfile #(
    parameter bit STRICT_INIT_CHECK = 1'b1,
    parameter int SHADOW_COUNT      = 62  // 32 for TM5800 hardware mask, 62 for full checkpoint
) (
    input  logic        clk_i,
    input  logic        rst_ni,
    input  logic        strict_init_en_i,

    // Seed / debug load interface (active when core is idle/loading fixture)
    input  logic        seed_we_i,
    input  logic [5:0]  seed_idx_i,
    input  logic [31:0] seed_val_i,
    input  logic        seed_init_i,
    input  logic        seed_snap_i,      // Copy working -> shadow on fixture start

    // Debug read port (for testbench/AXI-Lite state inspection)
    input  logic [5:0]  dbg_idx_i,
    output logic [31:0] dbg_val_o,
    output logic [63:0] init_mask_o,

    // 6 combinational read ports (ALU0 x/y, ALU1 x/y, LSU x/y)
    input  logic [5:0]  r0_idx_i,
    output logic [31:0] r0_val_o,
    output logic        r0_init_o,

    input  logic [5:0]  r1_idx_i,
    output logic [31:0] r1_val_o,
    output logic        r1_init_o,

    input  logic [5:0]  r2_idx_i,
    output logic [31:0] r2_val_o,
    output logic        r2_init_o,

    input  logic [5:0]  r3_idx_i,
    output logic [31:0] r3_val_o,
    output logic        r3_init_o,

    input  logic [5:0]  r4_idx_i,
    output logic [31:0] r4_val_o,
    output logic        r4_init_o,

    input  logic [5:0]  r5_idx_i,
    output logic [31:0] r5_val_o,
    output logic        r5_init_o,

    // 3 parallel write ports (ALU0, ALU1, LSU — distinct destinations validated upstream)
    input  logic        w0_we_i,
    input  logic [5:0]  w0_idx_i,
    input  logic [31:0] w0_val_i,

    input  logic        w1_we_i,
    input  logic [5:0]  w1_idx_i,
    input  logic [31:0] w1_val_i,

    input  logic        w2_we_i,
    input  logic [5:0]  w2_idx_i,
    input  logic [31:0] w2_val_i,

    // Single-cycle speculative commit / rollback controls
    input  logic        commit_i,
    input  logic        rollback_i
);

    logic [31:0] work_rf   [0:61];
    logic [31:0] shadow_rf [0:SHADOW_COUNT-1];
    logic [61:0] work_init;
    logic [61:0] shadow_init;
    logic        shadow_dirty_q;

    function automatic logic [31:0] read_reg_val(input logic [5:0] idx);
        if (idx >= 6'd62) begin
            return 32'd0;
        end else begin
            return work_rf[idx];
        end
    endfunction

    function automatic logic read_reg_init(input logic [5:0] idx);
        if (idx == 6'd63) begin
            return 1'b1;
        end else if (idx == 6'd62) begin
            return 1'b0;
        end else if (!STRICT_INIT_CHECK || !strict_init_en_i) begin
            return 1'b1;
        end else begin
            return work_init[idx];
        end
    endfunction

    always_comb begin
        r0_val_o    = read_reg_val(r0_idx_i);
        r0_init_o   = read_reg_init(r0_idx_i);
        r1_val_o    = read_reg_val(r1_idx_i);
        r1_init_o   = read_reg_init(r1_idx_i);
        r2_val_o    = read_reg_val(r2_idx_i);
        r2_init_o   = read_reg_init(r2_idx_i);
        r3_val_o    = read_reg_val(r3_idx_i);
        r3_init_o   = read_reg_init(r3_idx_i);
        r4_val_o    = read_reg_val(r4_idx_i);
        r4_init_o   = read_reg_init(r4_idx_i);
        r5_val_o    = read_reg_val(r5_idx_i);
        r5_init_o   = read_reg_init(r5_idx_i);
        dbg_val_o   = read_reg_val(dbg_idx_i);
        init_mask_o = {2'b00, work_init};
    end

    always_ff @(posedge clk_i) begin
        if (!rst_ni) begin
            for (int i = 0; i < 62; i++) begin
                work_rf[i] <= 32'd0;
            end
            for (int i = 0; i < SHADOW_COUNT; i++) begin
                shadow_rf[i] <= 32'd0;
            end
            work_init      <= 62'd0;
            shadow_init    <= 62'd0;
            shadow_dirty_q <= 1'b0;
        end else if (rollback_i) begin
            if (shadow_dirty_q) begin
                for (int i = 0; i < SHADOW_COUNT; i++) begin
                    work_rf[i]   <= shadow_rf[i];
                    work_init[i] <= shadow_init[i];
                end
                shadow_dirty_q <= 1'b0;
            end
        end else if (seed_we_i) begin
            if (seed_idx_i < 6'd62) begin
                work_rf[seed_idx_i]   <= seed_val_i;
                work_init[seed_idx_i] <= seed_init_i;
                shadow_dirty_q        <= 1'b1;
            end
        end else if (seed_snap_i) begin
            for (int i = 0; i < SHADOW_COUNT; i++) begin
                shadow_rf[i]   <= work_rf[i];
                shadow_init[i] <= work_init[i];
            end
            shadow_dirty_q <= 1'b0;
        end else begin
            // Update only active write ports; gate shadow bank copy with shadow_dirty_q.
            if (w0_we_i && (w0_idx_i < 6'd62)) begin
                work_rf[w0_idx_i]   <= w0_val_i;
                work_init[w0_idx_i] <= 1'b1;
            end
            if (w1_we_i && (w1_idx_i < 6'd62)) begin
                work_rf[w1_idx_i]   <= w1_val_i;
                work_init[w1_idx_i] <= 1'b1;
            end
            if (w2_we_i && (w2_idx_i < 6'd62)) begin
                work_rf[w2_idx_i]   <= w2_val_i;
                work_init[w2_idx_i] <= 1'b1;
            end

            if (commit_i) begin
                if (shadow_dirty_q) begin
                    for (int i = 0; i < SHADOW_COUNT; i++) begin
                        shadow_rf[i]   <= work_rf[i];
                        shadow_init[i] <= work_init[i];
                    end
                    shadow_dirty_q <= 1'b0;
                end
                if (w0_we_i && (int'(w0_idx_i) < SHADOW_COUNT)) begin
                    shadow_rf[w0_idx_i]   <= w0_val_i;
                    shadow_init[w0_idx_i] <= 1'b1;
                end
                if (w1_we_i && (int'(w1_idx_i) < SHADOW_COUNT)) begin
                    shadow_rf[w1_idx_i]   <= w1_val_i;
                    shadow_init[w1_idx_i] <= 1'b1;
                end
                if (w2_we_i && (int'(w2_idx_i) < SHADOW_COUNT)) begin
                    shadow_rf[w2_idx_i]   <= w2_val_i;
                    shadow_init[w2_idx_i] <= 1'b1;
                end
            end else if ((w0_we_i && (int'(w0_idx_i) < SHADOW_COUNT)) ||
                         (w1_we_i && (int'(w1_idx_i) < SHADOW_COUNT)) ||
                         (w2_we_i && (int'(w2_idx_i) < SHADOW_COUNT))) begin
                shadow_dirty_q <= 1'b1;
            end
        end
    end

endmodule
