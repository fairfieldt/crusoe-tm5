// SPDX-License-Identifier: GPL-3.0-or-later
// Combinational VLIW bundle decoder for 64-bit (forms 1..3) and 128-bit (form 0)
// Transmeta Crusoe TM5 bundles.

module tm5_decode (
    input  logic [31:0] word0_i,
    input  logic [31:0] word1_i,
    input  logic [31:0] word2_i,
    input  logic [31:0] word3_i,

    output logic [1:0]  form_o,
    output logic        is_128_o,
    output logic        commit_o,
    output logic        has_literal_o,
    output logic [31:0] literal_o,

    output logic        alu0_en_o,
    output logic [31:0] alu0_word_o,
    output logic        alu1_en_o,
    output logic [31:0] alu1_word_o,
    output logic        lsu_en_o,
    output logic [31:0] lsu_word_o,
    output logic        bru_en_o,
    output logic [31:0] bru_word_o
);

    logic [8:0] b_op;
    logic       form2_is_lit;

    always_comb begin
        form_o   = word1_i[30:29];
        is_128_o = (form_o == 2'd0);
        commit_o = is_128_o ? word3_i[31] : word1_i[31];

        b_op = word1_i[28:20];
        form2_is_lit = ((b_op & 9'h183) == 9'h183)
                    || (b_op == 9'h182) || (b_op == 9'h186) || (b_op == 9'h19E)
                    || (b_op == 9'h1A2) || (b_op == 9'h1A6) || (b_op == 9'h1B2)
                    || (b_op == 9'h1B6) || (b_op == 9'h1BA) || (b_op == 9'h1BE)
                    || (b_op == 9'h1E2) || (b_op == 9'h1F2);

        has_literal_o = (is_128_o && !word1_i[31]) || ((form_o == 2'd2) && form2_is_lit);
        literal_o     = word0_i;

        alu0_en_o     = (form_o != 2'd1);
        alu0_word_o   = {3'b000, word1_i[28:0]};

        alu1_en_o     = (form_o != 2'd3) && !((form_o == 2'd2) && form2_is_lit);
        alu1_word_o   = is_128_o ? word2_i : word0_i;

        lsu_en_o      = is_128_o || (form_o == 2'd1);
        lsu_word_o    = (form_o == 2'd1) ? {3'b000, word1_i[28:0]} : {1'b0, word3_i[30:0]};

        bru_en_o      = (form_o == 2'd3) || (is_128_o && word1_i[31]);
        bru_word_o    = word0_i;
    end

endmodule
