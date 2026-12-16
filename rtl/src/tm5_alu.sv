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

    // Stage-4 Sony CSR / Translation-Tag / Dispatch & FPU handoff (SLOT1 only)
    input  logic        fpu_claimed_i,
    output logic [1:0]  csr_rd_bank_o,
    output logic [5:0]  csr_rd_idx_o,
    input  logic [31:0] csr_rd_val_i,
    output logic        csr_wr_en_o,
    output logic [1:0]  csr_wr_bank_o,
    output logic [5:0]  csr_wr_idx_o,
    output logic [31:0] csr_wr_val_o,
    output logic        sahf_en_o,
    output logic [7:0]  sahf_val_o,
    output logic        csr33_set_en_o,
    output logic        csr33_clr_en_o,
    output logic [7:0]  csr33_mask_o,
    output logic        disp_wr_en_o,
    output logic [31:0] disp_wr_val_o,
    input  logic [31:0] tag_val_i,
    input  logic        tag_pc_valid_i,
    input  logic [31:0] tag_pc_i,
    output logic        tag_wr_en_o,
    output logic [31:0] tag_wr_val_o,
    output logic        tag_inv_en_o,
    output logic        tag_inv_all_o,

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

    // Separate pure decode address outputs from datapath always_comb (zero false cycles!)
    assign rs1_idx_o    = word_i[13:8];
    assign rs2_idx_o    = word_i[7:2];
    assign csr_rd_idx_o = word_i[13:8];
    assign csr_rd_bank_o = (word_i[31:20] == 12'h460) ? 2'd0
                         : (word_i[31:20] == 12'h4E0) ? 2'd1
                         : (word_i[31:20] == 12'h560) ? 2'd2 : 2'd3;

    always_comb begin
        op       = word_i[31:20];
        d        = word_i[19:14];
        x        = word_i[13:8];
        y        = word_i[7:2];
        imm_sext = {{24{word_i[7]}}, word_i[7:0]};
        imm_zext = {24'd0, word_i[7:0]};
        shamt    = word_i[4:0];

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

        csr_wr_en_o    = 1'b0;
        csr_wr_bank_o  = 2'd0;
        csr_wr_idx_o   = x;
        csr_wr_val_o   = 32'd0;
        sahf_en_o      = 1'b0;
        sahf_val_o     = rs1_val_i[7:0];
        csr33_set_en_o = 1'b0;
        csr33_clr_en_o = 1'b0;
        csr33_mask_o   = word_i[7:0];
        disp_wr_en_o   = 1'b0;
        disp_wr_val_o  = rs2_val_i;
        tag_wr_en_o    = 1'b0;
        tag_wr_val_o   = rs2_val_i;
        tag_inv_en_o   = 1'b0;
        tag_inv_all_o  = 1'b0;

        res      = 32'd0;
        write_rd = 1'b0;

        if (en_i) begin
            if (SLOT1 && fpu_claimed_i) begin
                // Handled by tm5_fpu
            end else if (word_i == TM5_NOP || word_i == TM5_NOP_ALT || word_i == TM5_NOP_XOR) begin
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
            end else if (SLOT1 && !cfg_stage2_en_i &&
                         (op == 12'h4E0 || op == 12'h560 || op == 12'h5E0 ||
                          op == 12'h4E8 || op == 12'h568 || op == 12'h5E8)) begin
                fault_valid_o = 1'b1;
                fault_code_o  = STOP_UNMODELED_CSR;
            end else if (SLOT1 && cfg_stage2_en_i && (word_i[7:0] == 8'h03) &&
                         (op == 12'h460 || op == 12'h4E0 || op == 12'h560 || op == 12'h5E0)) begin
                // Sony CSR Read: 0x460=csr, 0x4e0=ext, 0x560=spec, 0x5e0=extra
                res      = csr_rd_val_i;
                write_rd = 1'b1;
            end else if (SLOT1 && cfg_stage2_en_i && (d == 6'd0) && (word_i[1:0] == 2'b11) &&
                         (op == 12'h468 || op == 12'h4E8 || op == 12'h568 || op == 12'h5E8)) begin
                // Sony CSR Write from ry
                csr_wr_en_o   = 1'b1;
                csr_wr_bank_o = (op == 12'h468) ? 2'd0
                              : (op == 12'h4E8) ? 2'd1
                              : (op == 12'h568) ? 2'd2 : 2'd3;
                csr_wr_idx_o  = x;
                csr_wr_val_o  = rs2_val_i;
            end else if (SLOT1 && cfg_stage2_en_i && (d == 6'd0) &&
                         (op == 12'h46B || op == 12'h4EB || op == 12'h56B || op == 12'h5EB)) begin
                // Sony CSR Write immediate
                csr_wr_en_o   = 1'b1;
                csr_wr_bank_o = (op == 12'h46B) ? 2'd0
                              : (op == 12'h4EB) ? 2'd1
                              : (op == 12'h56B) ? 2'd2 : 2'd3;
                csr_wr_idx_o  = x;
                csr_wr_val_o  = (op == 12'h46B) ? imm_sext : imm_zext;
            end else if (SLOT1 && cfg_stage2_en_i && (d == 6'd0) && (op == 12'h57B)) begin
                // csr[33] bit-set (x=33) / bit-clear (x=34) or spec[x] = imm8
                if (x == 6'd33) begin
                    csr33_set_en_o = 1'b1;
                    csr33_mask_o   = word_i[7:0];
                end else if (x == 6'd34) begin
                    csr33_clr_en_o = 1'b1;
                    csr33_mask_o   = word_i[7:0];
                end else begin
                    csr_wr_en_o   = 1'b1;
                    csr_wr_bank_o = 2'd2;
                    csr_wr_idx_o  = x;
                    csr_wr_val_o  = imm_zext;
                end
            end else if (SLOT1 && cfg_stage2_en_i && (op == 12'h4AF) && (word_i[7:0] == 8'h1F)) begin
                // SAHF: update csr[0] low flag bits (0xD5)
                sahf_en_o  = 1'b1;
                sahf_val_o = rs1_val_i[7:0];
            end else if (SLOT1 && cfg_stage2_en_i && (op == 12'h4B0) && (x == 6'd0) && (word_i[7:0] == 8'h03)) begin
                // Hardware Translation-Tag lookup (key = csr[35]) -> rd = tag_val, %link = tag_pc
                res      = tag_val_i;
                write_rd = 1'b1;
                if (tag_pc_valid_i) begin
                    link_we_o   = 1'b1;
                    link_wval_o = tag_pc_i;
                end
            end else if (SLOT1 && cfg_stage2_en_i && (op == 12'h4B8) && (d == 6'd0) && (x == 6'd0) && (word_i[1:0] == 2'b11)) begin
                // Hardware Translation-Tag write (key = csr[35], value = ry)
                tag_wr_en_o  = 1'b1;
                tag_wr_val_o = rs2_val_i;
            end else if (SLOT1 && cfg_stage2_en_i && (op == 12'h578) && (d == 6'd0)) begin
                // Translation-tag invalidate (x=38) / ordering barrier (x=37)
                if (x == 6'd38) begin
                    tag_inv_en_o  = 1'b1;
                    tag_inv_all_o = (rs2_val_i == 32'd0);
                end
            end else if (SLOT1 && cfg_stage2_en_i && (op == 12'h5F8) && (d == 6'd0) && (x == 6'd58) && (word_i[1:0] == 2'b11)) begin
                // Indirect dispatch target write (0x5f8 x=58 -> BRU 0x0040_0000)
                disp_wr_en_o  = 1'b1;
                disp_wr_val_o = rs2_val_i;
            end else if (SLOT1 && cfg_stage2_en_i &&
                         (op == 12'h30B || word_i == 32'h7C00_0003 || word_i == 32'h7880_0003 ||
                          word_i == 32'h7980_0003 || word_i == 32'h3130_0000 ||
                          word_i == 32'h7280_0003 || word_i == 32'h7000_0003 ||
                          word_i == 32'h70B0_0000 || word_i == 32'h70B0_0001 ||
                          word_i == 32'h4400_0000 || word_i == 32'h4480_0000 ||
                          word_i == 32'h4500_0000 || word_i == 32'h4580_0000)) begin
                // Sony ordering / control ops
                if (word_i == 32'h4500_0000 || word_i == 32'h4580_0000) begin
                    csr33_clr_en_o = 1'b1;
                    csr33_mask_o   = 8'h0C;
                end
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

                    // Sony extended register-register flag-setting ops (andn.cc, and.cc, or.cc)
                    12'h150, 12'h160, 12'h178: begin
                        if (!cfg_stage2_en_i || (word_i[1:0] != 2'b11)) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNKNOWN_ALU;
                        end else begin
                            write_rd = 1'b1;
                            unique case (op)
                                12'h150: res = rs1_val_i & ~rs2_val_i;
                                12'h160: res = rs1_val_i & rs2_val_i;
                                12'h178: res = rs1_val_i | rs2_val_i;
                                default: res = 32'd0;
                            endcase
                            flags_we_o  = 1'b1;
                            flags_val_o = tm5_sub_flags(res, 32'd0);
                        end
                    end

                    // Sony extended immediate ops (subi, andni, andni.cc, ori.cc)
                    12'h133, 12'h113, 12'h153, 12'h17B: begin
                        if (!cfg_stage2_en_i) begin
                            fault_valid_o = 1'b1;
                            fault_code_o  = STOP_UNKNOWN_ALU;
                        end else begin
                            write_rd = 1'b1;
                            unique case (op)
                                12'h133: res = rs1_val_i - imm_sext;
                                12'h113: res = rs1_val_i & ~imm_sext;
                                12'h153: begin
                                    res         = rs1_val_i & ~imm_sext;
                                    flags_we_o  = 1'b1;
                                    flags_val_o = tm5_sub_flags(res, 32'd0);
                                end
                                12'h17B: begin
                                    res         = rs1_val_i | imm_sext;
                                    flags_we_o  = 1'b1;
                                    flags_val_o = tm5_sub_flags(res, 32'd0);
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
