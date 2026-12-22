// SPDX-License-Identifier: GPL-3.0-or-later
// Transmeta Crusoe TM5 native VLIW core — shared package definitions.

package tm5_pkg;

    localparam logic [31:0] TM5_NOP     = 32'h14B0_0000;
    localparam logic [31:0] TM5_NOP_ALT = 32'h1480_0003;
    localparam logic [31:0] TM5_NOP_XOR = 32'h118F_FFFF;
    localparam logic [31:0] TM5_LSU_NOP = 32'h03B0_0600;

    // Flag bit positions matching tm5.py and qemu-system-tm5:
    //   [0]=Z, [1]=S, [2]=C, [3]=O, [4]=VALID
    localparam int FLAG_Z_BIT     = 0;
    localparam int FLAG_S_BIT     = 1;
    localparam int FLAG_C_BIT     = 2;
    localparam int FLAG_O_BIT     = 3;
    localparam int FLAG_VALID_BIT = 4;

    typedef enum logic [4:0] {
        STOP_NONE            = 5'd0,
        STOP_BOUNDARY        = 5'd1,
        STOP_BUDGET          = 5'd2,
        STOP_UNMAPPED        = 5'd3,
        STOP_PC_ALIGNMENT    = 5'd4,
        STOP_UNINIT_REG      = 5'd5,
        STOP_DESTINATION     = 5'd6,
        STOP_UNINIT_LINK     = 5'd7,
        STOP_LINK_COLLISION  = 5'd8,
        STOP_FLAGS_COLLISION = 5'd9,
        STOP_UNINIT_FLAGS    = 5'd10,
        STOP_UNKNOWN_ALU     = 5'd11,
        STOP_UNMODELED_CSR   = 5'd12,
        STOP_UNCONSUMED_LIT  = 5'd13,
        STOP_UNKNOWN_LSU     = 5'd14,
        STOP_ALIGNMENT       = 5'd15,
        STOP_MEMORY_SPACE    = 5'd16,
        STOP_STORE_LIMIT     = 5'd17,
        STOP_UNKNOWN_BRANCH  = 5'd18,
        STOP_CONDITION       = 5'd19,
        STOP_PC_OVERFLOW     = 5'd20
    } tm5_stop_e;

    // Compute TM5 NZCV flags for subtraction (a - b), plus VALID bit.
    function automatic logic [4:0] tm5_sub_flags(
        input logic [31:0] a,
        input logic [31:0] b
    );
        logic [31:0] diff;
        logic z, s, c, o;
        diff = a - b;
        z = (diff == 32'd0);
        s = diff[31];
        c = (a < b);
        o = (a[31] ^ b[31]) & (a[31] ^ diff[31]);
        return {1'b1, o, c, s, z};
    endfunction

endpackage
