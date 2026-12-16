// SPDX-License-Identifier: GPL-3.0-or-later
// TM5 Branch Unit (BRU): direct jump/call, indirect link-register jump/call,
// and 14 conditional branches testing pre-bundle NZCV flags.

module tm5_bru
    import tm5_pkg::*;
(
    input  logic        en_i,
    input  logic        cfg_stage2_en_i,
    input  logic [31:0] word_i,
    input  logic [31:0] fallthrough_pc_i,
    input  logic [4:0]  flags_i,
    input  logic [31:0] link_val_i,
    input  logic        link_valid_i,
    input  logic [31:0] disp_pc_i,
    input  logic        disp_valid_i,

    output logic [31:0] next_pc_o,
    output logic        link_we_o,
    output logic [31:0] link_wval_o,
    output logic        from_wr_o,
    output logic        fault_valid_o,
    output tm5_stop_e   fault_code_o
);

    logic [31:0] direct_target;
    logic [3:0]  cc;
    logic        flag_z, flag_s, flag_c, flag_o, flag_valid;
    logic        cond_lt, cond_base, cond_take;

    always_comb begin
        direct_target = {6'b00_0000, word_i[22:0], 3'b000};
        cc            = word_i[28:25];
        flag_z        = flags_i[FLAG_Z_BIT];
        flag_s        = flags_i[FLAG_S_BIT];
        flag_c        = flags_i[FLAG_C_BIT];
        flag_o        = flags_i[FLAG_O_BIT];
        flag_valid    = flags_i[FLAG_VALID_BIT];
        cond_lt       = flag_o ^ flag_s;
        cond_base     = 1'b0;
        cond_take     = 1'b0;

        next_pc_o     = fallthrough_pc_i;
        link_we_o     = 1'b0;
        link_wval_o   = fallthrough_pc_i;
        from_wr_o     = 1'b0;
        fault_valid_o = 1'b0;
        fault_code_o  = STOP_NONE;

        if (en_i) begin
            if (cfg_stage2_en_i && (word_i == 32'h0040_0000)) begin
                // Sony indirect branch through dispatch CSR (0x5f8 x=58)
                if (!disp_valid_i) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNINIT_LINK;
                end else begin
                    next_pc_o = disp_pc_i;
                end
            end else if (word_i == 32'h0000_0000 || word_i == 32'h0200_0000 ||
                         (cfg_stage2_en_i && word_i == 32'h0100_0000)) begin
                // Indirect branch/call through link register s58 (0x0100_0000 also sets %from)
                if (!link_valid_i) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNINIT_LINK;
                end else if (link_val_i[2:0] != 3'b000) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_PC_ALIGNMENT;
                end else begin
                    next_pc_o = link_val_i;
                    if (word_i[25]) begin
                        link_we_o = 1'b1;
                    end
                    if (word_i[24]) begin
                        from_wr_o = 1'b1;
                    end
                end
            end else if (((word_i[31:29] == 3'd5) || (word_i[31:23] == 9'h1D8)) &&
                         (word_i[24:23] == 2'b00)) begin
                // Conditional direct branch
                if (!flag_valid) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNINIT_FLAGS;
                end else begin
                    unique case (cc[3:1])
                        3'd0: cond_base = flag_o;
                        3'd1: cond_base = flag_c;
                        3'd2: cond_base = flag_z;
                        3'd3: cond_base = flag_c | flag_z;
                        3'd4: cond_base = flag_s;
                        3'd6: cond_base = cond_lt;
                        3'd7: cond_base = cond_lt | flag_z;
                        default: begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_CONDITION;
                        end
                    endcase
                    if (!fault_valid_o) begin
                        cond_take = cond_base ^ cc[0];
                        next_pc_o = cond_take ? direct_target : fallthrough_pc_i;
                    end
                end
            end else if ((word_i[31:23] == 9'h100) || (word_i[31:23] == 9'h104) ||
                         (cfg_stage2_en_i && ((word_i[31:23] == 9'h102) || (word_i[31:23] == 9'h106)))) begin
                // Unconditional direct branch / branch-and-link (0x102/0x106 also set %from)
                next_pc_o = direct_target;
                if (word_i[25]) begin
                    link_we_o = 1'b1;
                end
                if (word_i[24]) begin
                    from_wr_o = 1'b1;
                end
            end else begin
                fault_valid_o = 1'b1;
                fault_code_o  = STOP_UNKNOWN_BRANCH;
            end
        end
    end

endmodule
