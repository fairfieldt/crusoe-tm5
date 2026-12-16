// SPDX-License-Identifier: GPL-3.0-or-later
// TM5 Load/Store Unit (LSU): decodes and validates 32-bit ROM loads (space 1/17),
// RAM loads (space 4/20) with GSB forwarding, and speculative RAM stores (space 12/28).

module tm5_lsu
    import tm5_pkg::*;
(
    input  logic        en_i,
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

    input  logic        gsb_fwd_hit_i,
    input  logic [31:0] gsb_fwd_data_i,
    input  logic        gsb_full_i,
    input  logic        gsb_enq_matches_i,

    input  logic [31:0] mem_rdata_i,

    output logic        is_rom_load_o,
    output logic        is_ram_load_o,
    output logic        needs_mem_rd_o,
    output logic [31:0] mem_off_o,

    output logic        rd_we_o,
    output logic [5:0]  rd_idx_o,
    output logic [31:0] rd_val_o,

    output logic        st_valid_o,
    output logic [31:0] st_off_o,
    output logic [31:0] st_val_o,

    output logic        fault_valid_o,
    output tm5_stop_e   fault_code_o
);

    logic [11:0] op;
    logic [5:0]  d, x, y;
    logic [31:0] addr;
    logic [31:0] rom_off, ram_off;
    logic        rom_in_bounds, ram_in_bounds;

    always_comb begin
        op   = word_i[31:20];
        d    = word_i[19:14];
        x    = word_i[13:8];
        y    = word_i[7:2];
        addr = ry_val_i;

        rom_off       = addr - rom_base_i;
        ram_off       = addr - ram_base_i;
        rom_in_bounds = (addr >= rom_base_i) && (rom_off < rom_len_i);
        ram_in_bounds = (addr >= ram_base_i) && (ram_off < ram_len_i);

        rx_idx_o       = x;
        ry_idx_o       = y;
        is_rom_load_o  = 1'b0;
        is_ram_load_o  = 1'b0;
        needs_mem_rd_o = 1'b0;
        mem_off_o      = ram_off;

        rd_we_o        = 1'b0;
        rd_idx_o       = d;
        rd_val_o       = 32'd0;

        st_valid_o     = 1'b0;
        st_off_o       = ram_off;
        st_val_o       = rx_val_i;

        fault_valid_o  = 1'b0;
        fault_code_o   = STOP_NONE;

        if (en_i && (word_i != TM5_LSU_NOP)) begin
            if ((op != 12'h040 && op != 12'h050 && op != 12'h044) || (word_i[1:0] != 2'b11)) begin
                fault_valid_o = 1'b1;
                fault_code_o  = STOP_UNKNOWN_LSU;
            end else if (!ry_init_i) begin
                fault_valid_o = 1'b1;
                fault_code_o  = STOP_UNINIT_REG;
            end else if (addr[1:0] != 2'b00) begin
                fault_valid_o = 1'b1;
                fault_code_o  = STOP_ALIGNMENT;
            end else if (op == 12'h040 && (x == 6'd1 || x == 6'd17)) begin
                // ROM 32-bit load
                mem_off_o = rom_off;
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
                    rd_val_o       = mem_rdata_i;
                end
            end else if (op == 12'h050 && (x == 6'd4 || x == 6'd20)) begin
                // RAM 32-bit load (checks GSB forwarding first)
                mem_off_o = ram_off;
                if (!ram_in_bounds) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNMAPPED;
                end else if (d == 6'd63) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_DESTINATION;
                end else begin
                    is_ram_load_o  = 1'b1;
                    needs_mem_rd_o = !gsb_fwd_hit_i;
                    rd_we_o        = (d != 6'd62);
                    rd_val_o       = gsb_fwd_hit_i ? gsb_fwd_data_i : mem_rdata_i;
                end
            end else if (op == 12'h044 && (d == 6'd12 || d == 6'd28)) begin
                // Speculative RAM 32-bit store
                mem_off_o = ram_off;
                st_off_o  = ram_off;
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
                    st_val_o   = rx_val_i;
                end
            end else begin
                fault_valid_o = 1'b1;
                fault_code_o  = STOP_MEMORY_SPACE;
            end
        end
    end

endmodule
