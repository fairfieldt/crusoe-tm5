// SPDX-License-Identifier: GPL-3.0-or-later
// TM5 Load/Store Unit (LSU):
//   Stage-1 strict TM5T mode (cfg_stage2_en_i = 0):
//     - ROM aligned 32-bit loads (op=0x40, x in {1,17}, k=3)
//     - CMS RAM aligned 32-bit loads (op=0x50, x in {4,20}, k=3)
//     - CMS RAM aligned 32-bit stores (op=0x44, d in {12,28}, k=3)
//   Stage-2 native CMS mode (cfg_stage2_en_i = 1) adds:
//     - CMS RAM aligned 32-bit loads (op=0x40, x=4, k=3)
//     - Guest physical DRAM 1/2/4-byte loads (op=0x40, x=0, k in {1,2,3}), unaligned-capable
//     - Guest physical DRAM 1/2/4-byte stores (op=0x44, d=8, k in {1,2,3}), unaligned-capable
//     - ISA I/O 8-bit port OUT (op=0x44, d=10, k=1)

module tm5_lsu
    import tm5_pkg::*;
(
    input  logic        en_i,
    input  logic        cfg_stage2_en_i,
    input  logic [31:0] word_i,

    output logic [5:0]  rx_idx_o,
    input  logic [31:0] rx_val_i,
    input  logic        rx_init_i,

    output logic [5:0]  ry_idx_o,
    input  logic [31:0] ry_val_i,
    input  logic        ry_init_i,

    input  logic [31:0] rom_base_i,
    input  logic [31:0] rom_len_i,
    input  logic [31:0] ram_base_i,
    input  logic [31:0] ram_len_i,
    input  logic [31:0] guest_len_i,

    // GSB forwarding result for the low word (mem_w0_off_o)
    input  logic [3:0]  gsb_fwd_be_i,
    input  logic [31:0] gsb_fwd_data_i,
    input  logic        gsb_full_i,
    input  logic        gsb_near_full_i,
    input  logic        gsb_enq_matches_i,

    // Synchronously fetched word(s) already merged with GSB forwarding by tm5_core
    input  logic [31:0] mem_lo_word_i,
    input  logic [23:0] mem_hi_word_i,

    output logic        is_rom_load_o,
    output logic        is_ram_load_o,
    output logic        is_guest_o,
    output logic        is_split_ld_o,
    output logic        needs_mem_rd_o,
    output logic [31:0] mem_w0_off_o,
    output logic [31:0] mem_w1_off_o,
    output logic [3:0]  ld_be0_o,

    output logic        rd_we_o,
    output logic [5:0]  rd_idx_o,
    output logic [31:0] rd_val_o,

    output logic        st_valid_o,
    output logic        st_split_o,
    output logic [31:0] st_w0_off_o,
    output logic [31:0] st_w0_data_o,
    output logic [3:0]  st_w0_strb_o,
    output logic [31:0] st_w1_off_o,
    output logic [31:0] st_w1_data_o,
    output logic [3:0]  st_w1_strb_o,

    output logic        io_wr_valid_o,
    output logic [15:0] io_wr_port_o,
    output logic [7:0]  io_wr_data_o,

    output logic        fault_valid_o,
    output tm5_stop_e   fault_code_o
);

    logic [11:0] op;
    logic [5:0]  d, x, y;
    logic [1:0]  k;
    logic [31:0] addr;
    logic [31:0] rom_off, ram_off;
    logic        rom_in_bounds, ram_in_bounds;

    logic [2:0]  acc_size;
    logic [1:0]  boff;
    logic [3:0]  base_be;
    logic [7:0]  ext_be;
    logic [3:0]  be0, be1;
    logic        straddles;
    logic        guest_in_bounds;

    logic [31:0] ld_word_direct;
    logic [31:0] ld_lo_src;
    logic [31:0] ld_aligned;
    logic [31:0] ld_masked;
    logic [63:0] st_shifted;
    logic        gsb_full_hit_lo;

    always_comb begin
        op   = word_i[31:20];
        d    = word_i[19:14];
        x    = word_i[13:8];
        y    = word_i[7:2];
        k    = word_i[1:0];
        addr = ry_val_i;

        rom_off       = addr - rom_base_i;
        ram_off       = addr - ram_base_i;
        rom_in_bounds = (addr >= rom_base_i) && (rom_off < rom_len_i);
        ram_in_bounds = (addr >= ram_base_i) && (ram_off < ram_len_i);

        acc_size = (k == 2'd1) ? 3'd1 : (k == 2'd2) ? 3'd2 : 3'd4;
        boff     = addr[1:0];
        base_be  = (k == 2'd1) ? 4'b0001 : (k == 2'd2) ? 4'b0011 : 4'b1111;
        ext_be   = {4'b0000, base_be} << boff;
        be0      = ext_be[3:0];
        be1      = ext_be[7:4];
        straddles = (be1 != 4'b0000);
        guest_in_bounds = ({1'b0, addr} + {30'd0, acc_size}) <= {1'b0, guest_len_i};

        // Precompute shifted store lanes
        st_shifted = {32'd0, (k == 2'd1) ? {24'd0, rx_val_i[7:0]}
                           : (k == 2'd2) ? {16'd0, rx_val_i[15:0]}
                           : rx_val_i} << ({boff, 3'b000});

        // Precompute direct GSB hit for non-split loads and extract aligned/unaligned bytes
        gsb_full_hit_lo = ((gsb_fwd_be_i & be0) == be0);
        ld_word_direct  = gsb_full_hit_lo ? gsb_fwd_data_i : mem_lo_word_i;
        ld_lo_src       = straddles ? mem_lo_word_i : ld_word_direct;
        unique case (boff)
            2'd0: ld_aligned = ld_lo_src;
            2'd1: ld_aligned = {mem_hi_word_i[7:0],  ld_lo_src[31:8]};
            2'd2: ld_aligned = {mem_hi_word_i[15:0], ld_lo_src[31:16]};
            2'd3: ld_aligned = {mem_hi_word_i[23:0], ld_lo_src[31:24]};
        endcase
        ld_masked = (k == 2'd1) ? {24'd0, ld_aligned[7:0]}
                  : (k == 2'd2) ? {16'd0, ld_aligned[15:0]}
                  : ld_aligned;

        rx_idx_o       = x;
        ry_idx_o       = y;
        is_rom_load_o  = 1'b0;
        is_ram_load_o  = 1'b0;
        is_guest_o     = 1'b0;
        is_split_ld_o  = 1'b0;
        needs_mem_rd_o = 1'b0;
        mem_w0_off_o   = {ram_off[31:2], 2'b00};
        mem_w1_off_o   = {ram_off[31:2], 2'b00} + 32'd4;
        ld_be0_o       = be0;

        rd_we_o        = 1'b0;
        rd_idx_o       = d;
        rd_val_o       = 32'd0;

        st_valid_o     = 1'b0;
        st_split_o     = 1'b0;
        st_w0_off_o    = {ram_off[31:2], 2'b00};
        st_w0_data_o   = rx_val_i;
        st_w0_strb_o   = 4'b1111;
        st_w1_off_o    = {ram_off[31:2], 2'b00} + 32'd4;
        st_w1_data_o   = 32'd0;
        st_w1_strb_o   = 4'b0000;

        io_wr_valid_o  = 1'b0;
        io_wr_port_o   = addr[15:0];
        io_wr_data_o   = rx_val_i[7:0];

        fault_valid_o  = 1'b0;
        fault_code_o   = STOP_NONE;

        if (en_i && (word_i != TM5_LSU_NOP)) begin
            if (cfg_stage2_en_i && (op == 12'h044) && (d == 6'd10) && (k == 2'd1)) begin
                // Stage-2 ISA I/O 8-bit OUT (port = ry[15:0], val = rx[7:0])
                if (!ry_init_i || !rx_init_i) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNINIT_REG;
                end else begin
                    io_wr_valid_o = 1'b1;
                end
            end else if (cfg_stage2_en_i && (op == 12'h040) && (x == 6'd0) && (k != 2'd0)) begin
                // Stage-2 guest physical DRAM 1/2/4-byte load (arbitrary alignment)
                is_guest_o   = 1'b1;
                mem_w0_off_o = {addr[31:2], 2'b00};
                mem_w1_off_o = {addr[31:2], 2'b00} + 32'd4;
                if (!ry_init_i) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNINIT_REG;
                end else if (!guest_in_bounds) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNMAPPED;
                end else if (d == 6'd63) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_DESTINATION;
                end else begin
                    is_ram_load_o  = 1'b1;
                    is_split_ld_o  = straddles;
                    needs_mem_rd_o = straddles ? 1'b1 : !gsb_full_hit_lo;
                    rd_we_o        = (d != 6'd62);
                    rd_val_o       = ld_masked;
                end
            end else if (cfg_stage2_en_i && (op == 12'h044) && (d == 6'd8) && (k != 2'd0)) begin
                // Stage-2 guest physical DRAM 1/2/4-byte store (arbitrary alignment)
                is_guest_o   = 1'b1;
                mem_w0_off_o = {addr[31:2], 2'b00};
                mem_w1_off_o = {addr[31:2], 2'b00} + 32'd4;
                st_w0_off_o  = {addr[31:2], 2'b00};
                st_w0_data_o = st_shifted[31:0];
                st_w0_strb_o = be0;
                st_w1_off_o  = {addr[31:2], 2'b00} + 32'd4;
                st_w1_data_o = st_shifted[63:32];
                st_w1_strb_o = be1;
                if (!ry_init_i) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNINIT_REG;
                end else if (!guest_in_bounds) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNMAPPED;
                end else if (straddles ? gsb_near_full_i : (gsb_full_i && !gsb_enq_matches_i)) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_STORE_LIMIT;
                end else if (!rx_init_i) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNINIT_REG;
                end else begin
                    st_valid_o = 1'b1;
                    st_split_o = straddles;
                end
            end else if ((op != 12'h040 && op != 12'h050 && op != 12'h044) || (k != 2'd3)) begin
                fault_valid_o = 1'b1;
                fault_code_o  = STOP_UNKNOWN_LSU;
            end else if (!ry_init_i) begin
                fault_valid_o = 1'b1;
                fault_code_o  = STOP_UNINIT_REG;
            end else if (addr[1:0] != 2'b00) begin
                fault_valid_o = 1'b1;
                fault_code_o  = STOP_ALIGNMENT;
            end else if (op == 12'h040 && (x == 6'd1 || x == 6'd17)) begin
                // ROM 32-bit aligned load
                mem_w0_off_o = rom_off;
                if (!rom_in_bounds) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNMAPPED;
                end else if (d == 6'd63) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_DESTINATION;
                end else begin
                    is_rom_load_o  = 1'b1;
                    needs_mem_rd_o = 1'b1;
                    rd_we_o        = (d != 6'd62);
                    rd_val_o       = mem_lo_word_i;
                end
            end else if ((op == 12'h050 && (x == 6'd4 || x == 6'd20)) ||
                         (cfg_stage2_en_i && op == 12'h040 && x == 6'd4)) begin
                // CMS RAM 32-bit aligned load (checks GSB forwarding first)
                mem_w0_off_o = ram_off;
                if (!ram_in_bounds) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNMAPPED;
                end else if (d == 6'd63) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_DESTINATION;
                end else begin
                    is_ram_load_o  = 1'b1;
                    needs_mem_rd_o = !gsb_full_hit_lo;
                    rd_we_o        = (d != 6'd62);
                    rd_val_o       = gsb_full_hit_lo ? gsb_fwd_data_i : mem_lo_word_i;
                end
            end else if (op == 12'h044 && (d == 6'd12 || d == 6'd28)) begin
                // CMS RAM 32-bit aligned speculative store
                mem_w0_off_o = ram_off;
                st_w0_off_o  = ram_off;
                st_w0_data_o = rx_val_i;
                st_w0_strb_o = 4'b1111;
                if (!ram_in_bounds) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNMAPPED;
                end else if (gsb_full_i && !gsb_enq_matches_i) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_STORE_LIMIT;
                end else if (!rx_init_i) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNINIT_REG;
                end else begin
                    st_valid_o = 1'b1;
                    st_split_o = 1'b0;
                end
            end else begin
                fault_valid_o = 1'b1;
                fault_code_o  = STOP_MEMORY_SPACE;
            end
        end
    end

endmodule
