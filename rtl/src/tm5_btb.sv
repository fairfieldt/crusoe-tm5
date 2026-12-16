// SPDX-License-Identifier: GPL-3.0-or-later
// TM5 Branch Target Buffer (BTB) + 2-bit saturating predictor + bundle-length cache.
//
// Predicts next fetch PC in 0 extra cycles during IF:
//   - Caches whether each 8-byte aligned bundle is 128-bit (form 0) or 64-bit
//   - Predicts direct/indirect branch targets via 2-bit saturating counter
//   - Direct-mapped 256 entries -> synthesizes cleanly into LUTRAM/BRAM on UltraScale+.

module tm5_btb #(
    parameter int ENTRIES = 256
) (
    input  logic        clk_i,
    input  logic        rst_ni,
    input  logic        flush_i,

    // Combinational IF lookup
    input  logic [31:0] pc_i,
    output logic        hit_o,
    output logic        pred_taken_o,
    output logic [31:0] pred_pc_o,

    // Synchronous EX update on bundle retirement
    input  logic        upd_valid_i,
    input  logic [31:0] upd_pc_i,
    input  logic        upd_is_128_i,
    input  logic        upd_is_branch_i,
    input  logic        upd_taken_i,
    input  logic [31:0] upd_target_i
);

    localparam int IDX_W = $clog2(ENTRIES);
    localparam int TAG_W = 32 - 3 - IDX_W;

    logic [ENTRIES-1:0] valid_q;
    logic [TAG_W-1:0]   tag_mem    [0:ENTRIES-1];
    logic               len128_mem [0:ENTRIES-1];
    logic               is_br_mem  [0:ENTRIES-1];
    logic [28:0]        target_mem [0:ENTRIES-1];
    logic [1:0]         cnt_mem    [0:ENTRIES-1];

    logic [IDX_W-1:0] rd_idx, wr_idx;
    logic [TAG_W-1:0] rd_tag, wr_tag;

    assign rd_idx = pc_i[3 + IDX_W - 1 : 3];
    assign rd_tag = pc_i[31 : 3 + IDX_W];
    assign wr_idx = upd_pc_i[3 + IDX_W - 1 : 3];
    assign wr_tag = upd_pc_i[31 : 3 + IDX_W];

    // Combinational read + bypass if updating same entry this cycle
    logic        e_valid;
    logic [TAG_W-1:0] e_tag;
    logic        e_len128;
    logic        e_is_br;
    logic [28:0] e_target;
    logic        e_pred_taken;

    always_comb begin
        e_valid      = valid_q[rd_idx];
        e_tag        = tag_mem[rd_idx];
        e_len128     = len128_mem[rd_idx];
        e_is_br      = is_br_mem[rd_idx];
        e_target     = target_mem[rd_idx];
        e_pred_taken = cnt_mem[rd_idx][1];

        hit_o = e_valid && (e_tag == rd_tag);
        if (hit_o && e_is_br && e_pred_taken) begin
            pred_taken_o = 1'b1;
            pred_pc_o    = {e_target, 3'b000};
        end else if (hit_o) begin
            pred_taken_o = 1'b0;
            pred_pc_o    = pc_i + (e_len128 ? 32'd16 : 32'd8);
        end else begin
            pred_taken_o = 1'b0;
            pred_pc_o    = pc_i + 32'd8;
        end
    end

    // Unused low alignment bits of PC/target (8-byte aligned)
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_low;
    assign unused_low = |{pc_i[2:0], upd_pc_i[2:0], upd_target_i[2:0]};
    /* verilator lint_on UNUSEDSIGNAL */

    always_ff @(posedge clk_i) begin
        if (!rst_ni || flush_i) begin
            valid_q <= '0;
        end else if (upd_valid_i) begin
            logic same_entry;
            logic [1:0] old_cnt, new_cnt;
            same_entry = valid_q[wr_idx] && (tag_mem[wr_idx] == wr_tag);
            old_cnt    = same_entry ? cnt_mem[wr_idx] : (upd_taken_i ? 2'b10 : 2'b01);

            if (upd_is_branch_i) begin
                if (upd_taken_i) begin
                    new_cnt = (old_cnt == 2'b11) ? 2'b11 : (old_cnt + 2'b01);
                end else begin
                    new_cnt = (old_cnt == 2'b00) ? 2'b00 : (old_cnt - 2'b01);
                end
            end else begin
                new_cnt = 2'b00;
            end

            valid_q[wr_idx]    <= 1'b1;
            tag_mem[wr_idx]    <= wr_tag;
            len128_mem[wr_idx] <= upd_is_128_i;
            is_br_mem[wr_idx]  <= upd_is_branch_i;
            if (upd_taken_i || !same_entry) begin
                target_mem[wr_idx] <= upd_target_i[31:3];
            end
            cnt_mem[wr_idx] <= new_cnt;
        end
    end

endmodule
