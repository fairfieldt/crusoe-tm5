// SPDX-License-Identifier: GPL-3.0-or-later
// TM5 32-bit integer ALU slot (instantiated twice: SLOT1=0 for ALU0, SLOT1=1 for ALU1).
// Supports both Stage-1 strict TM5T ISA and Stage-2 native RV32GC CMS extensions
// (sh1/2/3add, sll/srl/sra, srai, not).

module tm5_alu
    import tm5_pkg::*;
#(
    parameter bit SLOT1 = 1'b0
) (
    input  logic        en_i,
    input  logic        cfg_stage2_en_i,
    input  logic [31:0] word_i,
    input  logic        has_literal_i,
    input  logic [31:0] literal_i,

    output logic [5:0]  rs1_idx_o,
    input  logic [31:0] rs1_val_i,
    input  logic        rs1_init_i,

    output logic [5:0]  rs2_idx_o,
    input  logic [31:0] rs2_val_i,
    input  logic        rs2_init_i,

    input  logic [31:0] link_val_i,
    input  logic        link_valid_i,

    output logic        rd_we_o,
    output logic [5:0]  rd_idx_o,
    output logic [31:0] rd_val_o,

    output logic        flags_we_o,
    output logic [4:0]  flags_val_o,

    output logic        link_we_o,
    output logic [31:0] link_wval_o,

    output logic        lit_consumed_o,
    output logic        fault_valid_o,
    output tm5_stop_e   fault_code_o
);

    logic [11:0] op;
    logic [5:0]  d, x, y;
    logic [31:0] imm_sext;
    logic [31:0] imm_zext;
    logic [4:0]  shamt;
    logic [31:0] res;
    logic        write_rd;

    always_comb begin
        op       = word_i[31:20];
        d        = word_i[19:14];
        x        = word_i[13:8];
        y        = word_i[7:2];
        imm_sext = {{24{word_i[7]}}, word_i[7:0]};
        imm_zext = {24'd0, word_i[7:0]};
        shamt    = word_i[4:0];

        rs1_idx_o      = x;
        rs2_idx_o      = y;
        rd_we_o        = 1'b0;
        rd_idx_o       = d;
        rd_val_o       = 32'd0;
        flags_we_o     = 1'b0;
        flags_val_o    = 5'd0;
        link_we_o      = 1'b0;
        link_wval_o    = 32'd0;
        lit_consumed_o = 1'b0;
        fault_valid_o  = 1'b0;
        fault_code_o   = STOP_NONE;

        res      = 32'd0;
        write_rd = 1'b0;

        if (en_i) begin
            if (word_i == TM5_NOP || word_i == TM5_NOP_ALT || word_i == TM5_NOP_XOR) begin
                // Explicit NOP encodings
            end else if (SLOT1 && ((word_i & 32'hFFF0_3FFF) == 32'h4600_3A03)) begin
                // Read link special register s58 into rd
                if (!link_valid_i) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNINIT_LINK;
                end else begin
                    res      = link_val_i;
                    write_rd = 1'b1;
                end
            end else if (SLOT1 && ((word_i & 32'hFFFF_FF03) == 32'h4680_3A03)) begin
                // Write link special register s58 from ry
                if (!rs2_init_i) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNINIT_REG;
                end else begin
                    link_we_o   = 1'b1;
                    link_wval_o = rs2_val_i;
                end
            end else if (SLOT1 && (op == 12'h4E0 || op == 12'h560 || op == 12'h5E0 ||
                                   op == 12'h4E8 || op == 12'h568 || op == 12'h5E8)) begin
                fault_valid_o = 1'b1;
                fault_code_o  = STOP_UNMODELED_CSR;
            end else begin
                unique case (op)
                    // Register-register 32-bit ops (low 2 bits must be 2'b11)
                    12'h100, 12'h110, 12'h118, 12'h120, 12'h130, 12'h138, 12'h170: begin
                        if (word_i[1:0] != 2'b11) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNKNOWN_ALU;
                        end else if (op == 12'h118 && (x == y)) begin
                            // Self-XOR zeroes destination even if source is uninitialized
                            res      = 32'd0;
                            write_rd = 1'b1;
                        end else if (!rs1_init_i || !rs2_init_i) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNINIT_REG;
                        end else begin
                            write_rd = 1'b1;
                            unique case (op)
                                12'h100: res = rs1_val_i + rs2_val_i;
                                12'h110: res = rs1_val_i & ~rs2_val_i;
                                12'h118: res = rs1_val_i ^ rs2_val_i;
                                12'h120: res = rs1_val_i & rs2_val_i;
                                12'h130: res = rs1_val_i - rs2_val_i;
                                12'h138: res = rs1_val_i | rs2_val_i;
                                12'h170: begin
                                    res         = rs1_val_i - rs2_val_i;
                                    flags_we_o  = 1'b1;
                                    flags_val_o = tm5_sub_flags(rs1_val_i, rs2_val_i);
                                end
                                default: res = 32'd0;
                            endcase
                        end
                    end

                    // Stage-2 scaled adds & register shifts: sh1add, sh2add, sh3add, sra, sll, srl
                    12'h048, 12'h050, 12'h058, 12'h088, 12'h090, 12'h098: begin
                        if (!cfg_stage2_en_i || (word_i[1:0] != 2'b11)) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNKNOWN_ALU;
                        end else if (!rs1_init_i || !rs2_init_i) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNINIT_REG;
                        end else begin
                            write_rd = 1'b1;
                            unique case (op)
                                12'h048: res = (rs1_val_i << 1) + rs2_val_i;
                                12'h050: res = (rs1_val_i << 2) + rs2_val_i;
                                12'h058: res = (rs1_val_i << 3) + rs2_val_i;
                                12'h088: res = $unsigned($signed(rs1_val_i) >>> rs2_val_i[4:0]);
                                12'h090: res = rs1_val_i << rs2_val_i[4:0];
                                12'h098: res = rs1_val_i >> rs2_val_i[4:0];
                                default: res = 32'd0;
                            endcase
                        end
                    end

                    // Stage-2 bitwise NOT (0x0E0, y=63, k=3)
                    12'h0E0: begin
                        if (!cfg_stage2_en_i || (word_i[1:0] != 2'b11) || (y != 6'd63)) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNKNOWN_ALU;
                        end else if (!rs1_init_i) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNINIT_REG;
                        end else begin
                            res      = ~rs1_val_i;
                            write_rd = 1'b1;
                        end
                    end

                    // Signed 8-bit immediate ops
                    12'h103: begin
                        if (!rs1_init_i) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNINIT_REG;
                        end else begin
                            res      = rs1_val_i + imm_sext;
                            write_rd = 1'b1;
                        end
                    end

                    12'h123, 12'h163: begin
                        if (!rs1_init_i) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNINIT_REG;
                        end else begin
                            res      = rs1_val_i & imm_sext;
                            write_rd = 1'b1;
                            if (op == 12'h163) begin
                                flags_we_o  = 1'b1;
                                flags_val_o = tm5_sub_flags(res, 32'd0);
                            end
                        end
                    end

                    12'h13B: begin
                        if (!rs1_init_i) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNINIT_REG;
                        end else begin
                            res      = rs1_val_i | imm_sext;
                            write_rd = 1'b1;
                        end
                    end

                    12'h137: begin
                        if (d != 6'd62) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNKNOWN_ALU;
                        end else if (!rs1_init_i) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNINIT_REG;
                        end else begin
                            res         = rs1_val_i - imm_zext;
                            flags_we_o  = 1'b1;
                            flags_val_o = tm5_sub_flags(rs1_val_i, imm_zext);
                            write_rd    = 1'b1;
                        end
                    end

                    12'h173: begin
                        if (!rs1_init_i) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNINIT_REG;
                        end else begin
                            res         = rs1_val_i - imm_sext;
                            flags_we_o  = 1'b1;
                            flags_val_o = tm5_sub_flags(rs1_val_i, imm_sext);
                            write_rd    = 1'b1;
                        end
                    end

                    // Immediate arithmetic right shift (Stage-2: 0x08B, count 0..31)
                    12'h08B: begin
                        if (!cfg_stage2_en_i || (word_i[7:5] != 3'b000)) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNKNOWN_ALU;
                        end else if (!rs1_init_i) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNINIT_REG;
                        end else begin
                            res      = $unsigned($signed(rs1_val_i) >>> shamt);
                            write_rd = 1'b1;
                        end
                    end

                    // Immediate shifts & rotate left (count must be 0..31)
                    12'h093, 12'h09B, 12'h0A3: begin
                        if (word_i[7:5] != 3'b000) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNKNOWN_ALU;
                        end else if (!rs1_init_i) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNINIT_REG;
                        end else begin
                            write_rd = 1'b1;
                            unique case (op)
                                12'h093: res = rs1_val_i << shamt;
                                12'h09B: res = rs1_val_i >> shamt;
                                12'h0A3: res = (shamt == 5'd0)
                                             ? rs1_val_i
                                             : ((rs1_val_i << shamt) | (rs1_val_i >> (6'd32 - {1'b0, shamt})));
                                default: res = 32'd0;
                            endcase
                        end
                    end

                    // Long 32-bit literal ops (ALU0 only, low byte must be 0)
                    12'h183, 12'h1A3, 12'h1E3, 12'h1BB, 12'h1F3: begin
                        if (SLOT1 || !has_literal_i || (word_i[7:0] != 8'h00)) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNKNOWN_ALU;
                        end else if (!rs1_init_i) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNINIT_REG;
                        end else begin
                            lit_consumed_o = 1'b1;
                            write_rd       = 1'b1;
                            unique case (op)
                                12'h183: res = rs1_val_i + literal_i;
                                12'h1A3: res = rs1_val_i & literal_i;
                                12'h1E3: begin
                                    res         = rs1_val_i & literal_i;
                                    flags_we_o  = 1'b1;
                                    flags_val_o = tm5_sub_flags(res, 32'd0);
                                end
                                12'h1BB: res = rs1_val_i | literal_i;
                                12'h1F3: begin
                                    res         = rs1_val_i - literal_i;
                                    flags_we_o  = 1'b1;
                                    flags_val_o = tm5_sub_flags(rs1_val_i, literal_i);
                                end
                                default: res = 32'd0;
                            endcase
                        end
                    end

                    // Constant all-ones (0x139 with low 14 bits == 0x3fff)
                    12'h139: begin
                        if (word_i[13:0] != 14'h3FFF) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNKNOWN_ALU;
                        end else begin
                            res      = 32'hFFFF_FFFF;
                            write_rd = 1'b1;
                        end
                    end

                    default: begin
                        fault_valid_o = 1'b1;
                        fault_code_o  = STOP_UNKNOWN_ALU;
                    end
                endcase
            end

            // Destination legality (r62 = discard sink, r63 = illegal write)
            if (!fault_valid_o && write_rd) begin
                if (d == 6'd63) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_DESTINATION;
                end else if (d != 6'd62) begin
                    rd_we_o  = 1'b1;
                    rd_val_o = res;
                end
            end
        end
    end

endmodule
