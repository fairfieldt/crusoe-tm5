// SPDX-License-Identifier: GPL-3.0-or-later
// TM5 Load/Store Unit (LSU):
//   Stage-1 strict TM5T mode (cfg_stage2_en_i = 0):
//     - ROM aligned 32-bit loads (op=0x40, x in {1,17}, k=3)
//     - CMS RAM aligned 32-bit loads (op=0x50, x in {4,20}, k=3)
//     - CMS RAM aligned 32-bit stores (op=0x44, d in {12,28}, k=3)
//   Stage-2/4 extended mode (cfg_stage2_en_i = 1) adds:
//     - CMS RAM aligned 32-bit loads (op=0x40, x=4, k=3)
//     - Guest physical DRAM 1/2/4-byte loads (op=0x40, x=0) & stores (op=0x44, d in {8,24})
//     - ISA I/O OUT8 (op=0x44, d=10, k=1) and OUT32 (op=0x54, d=10, k=3)
//     - FLUSHC (op=0x024) cache-sync no-op
//     - 256x32 Local / Cfg / Scratch scratchpad loads & stores (imm-indexed & reg-indexed)
//     - GPR <-> 80-bit FP register transfers via local scratchpad (0x089..0x08f, 0x099..0x09f)
//     - FP CW/SW loads & stores via local scratchpad and CMS RAM (0x0b0..0x0bd)
//     - FP memory loads/stores in CMS RAM (0x080/0x0a0 FLD32/64, 0x082 zero,
//       0x088/0x090/0x098 raw 16/32/64b load, 0x08c/0x094/0x09c raw 16/32/64b store)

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
    input  logic [31:0] mem_hi_word_i,

    // Local / Cfg / Scratch scratchpad interface (to tm5_csr)
    output logic [1:0]  loc_rd_bank_o,
    output logic [7:0]  loc_rd_idx_o,
    input  logic [31:0] loc_rd_val_i,
    input  logic [31:0] loc_rd_val_hi_i,
    output logic        loc_wr_en_o,
    output logic [1:0]  loc_wr_bank_o,
    output logic [7:0]  loc_wr_idx_o,
    output logic [31:0] loc_wr_val_o,
    output logic [3:0]  loc_wr_be_o,
    output logic        loc_wr_hi_en_o,
    output logic [31:0] loc_wr_hi_val_o,

    // 80-bit FPU register & CW/SW interface (to tm5_fpu)
    output logic [4:0]  fp_ridx_o,
    input  logic [79:0] fp_rdata_i,
    input  logic [15:0] fp_ctrl_i,
    input  logic [31:0] fp_stat_i,
    output logic        fp_we_o,
    output logic [4:0]  fp_widx_o,
    output logic [2:0]  fp_wmode_o,
    output logic [79:0] fp_wdata_o,
    output logic        fp_ctrl_we_o,
    output logic [15:0] fp_ctrl_wdata_o,
    output logic        fp_stat_we_o,
    output logic        fp_stat_hi_only_o,
    output logic [31:0] fp_stat_wdata_o,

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
    logic [5:0]  d, x;
    logic [1:0]  k;
    logic [7:0]  idx8;
    logic [31:0] addr;
    logic [31:0] rom_off, ram_off;
    logic        rom_in_bounds, ram_in_bounds, ram64_in_bounds;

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
    logic [31:0] loc_shv;
    logic [15:0] fp_v16;

    // Separate pure instruction-decode outputs from datapath always_comb (zero false cycles!)
    assign rx_idx_o  = word_i[13:8];
    assign ry_idx_o  = word_i[7:2];
    assign fp_ridx_o = word_i[12:8];

    always_comb begin
        logic [11:0] d_op;
        logic [5:0]  d_x;
        d_op = word_i[31:20];
        d_x  = word_i[13:8];
        loc_rd_bank_o = 2'd0;
        loc_rd_idx_o  = word_i[7:0];
        if ((d_op == 12'h050) && (d_x == 6'd5 || d_x == 6'd21)) begin
            loc_rd_bank_o = 2'd0;
            loc_rd_idx_o  = ry_val_i[9:2];
        end else if (d_op == 12'h041 || d_op == 12'h042 || d_op == 12'h043 ||
                     d_op == 12'h051 || d_op == 12'h052 || d_op == 12'h053) begin
            loc_rd_bank_o = (d_x == 6'd6) ? 2'd1 : (d_x == 6'd4 || d_x == 6'd20) ? 2'd2 : 2'd0;
            loc_rd_idx_o  = word_i[7:0];
        end
    end

    always_comb begin
        op   = word_i[31:20];
        d    = word_i[19:14];
        x    = word_i[13:8];
        k    = word_i[1:0];
        idx8 = word_i[7:0];
        addr = ry_val_i;

        rom_off         = addr - rom_base_i;
        ram_off         = addr - ram_base_i;
        rom_in_bounds   = (addr >= rom_base_i) && (rom_off < rom_len_i);
        ram_in_bounds   = (addr >= ram_base_i) && (ram_off < ram_len_i);
        ram64_in_bounds = (addr >= ram_base_i) && ({1'b0, ram_off} + 33'd8 <= {1'b0, ram_len_i});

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

        loc_wr_en_o       = 1'b0;
        loc_wr_bank_o     = 2'd0;
        loc_wr_idx_o      = idx8;
        loc_wr_val_o      = rx_val_i;
        loc_wr_be_o       = 4'b1111;
        loc_wr_hi_en_o    = 1'b0;
        loc_wr_hi_val_o   = 32'd0;

        fp_we_o           = 1'b0;
        fp_widx_o         = d[4:0];
        fp_wmode_o        = 3'd0;
        fp_wdata_o        = 80'd0;
        fp_ctrl_we_o      = 1'b0;
        fp_ctrl_wdata_o   = 16'd0;
        fp_stat_we_o      = 1'b0;
        fp_stat_hi_only_o = 1'b0;
        fp_stat_wdata_o   = 32'd0;
        loc_shv           = loc_rd_val_i >> {addr[1:0], 3'b000};
        fp_v16            = 16'd0;

        is_rom_load_o     = 1'b0;
        is_ram_load_o     = 1'b0;
        is_guest_o        = 1'b0;
        is_split_ld_o     = 1'b0;
        needs_mem_rd_o    = 1'b0;
        mem_w0_off_o      = {ram_off[31:2], 2'b00};
        mem_w1_off_o      = {ram_off[31:2], 2'b00} + 32'd4;
        ld_be0_o          = be0;

        rd_we_o           = 1'b0;
        rd_idx_o          = d;
        rd_val_o          = 32'd0;

        st_valid_o        = 1'b0;
        st_split_o        = 1'b0;
        st_w0_off_o       = {ram_off[31:2], 2'b00};
        st_w0_data_o      = rx_val_i;
        st_w0_strb_o      = 4'b1111;
        st_w1_off_o       = {ram_off[31:2], 2'b00} + 32'd4;
        st_w1_data_o      = 32'd0;
        st_w1_strb_o      = 4'b0000;

        io_wr_valid_o     = 1'b0;
        io_wr_port_o      = addr[15:0];
        io_wr_data_o      = rx_val_i[7:0];

        fault_valid_o     = 1'b0;
        fault_code_o      = STOP_NONE;

        if (en_i && (word_i != TM5_LSU_NOP)) begin
            if (cfg_stage2_en_i && (op == 12'h024)) begin
                // FLUSHC (I-cache/D-cache line sync no-op on coherent FPGA caches)
            end else if (cfg_stage2_en_i && (op == 12'h044) && (d == 6'd10) && (k == 2'd1)) begin
                // Stage-2 ISA I/O 8-bit OUT (port = ry[15:0], val = rx[7:0])
                if (!ry_init_i || !rx_init_i) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNINIT_REG;
                end else begin
                    io_wr_valid_o = 1'b1;
                end
            end else if (cfg_stage2_en_i && (op == 12'h054) && (d == 6'd10) && (k == 2'd3)) begin
                // Sony ISA I/O 32-bit OUTL (no-op / stub for chipset PCI ports)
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
            end else if (cfg_stage2_en_i && (op == 12'h044) && (d == 6'd8 || d == 6'd24) && (k != 2'd0)) begin
                // Stage-2 guest physical DRAM 1/2/4-byte store (sel=8 or sel=24, arbitrary alignment)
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

            // -----------------------------------------------------------------
            // Stage-4 Sony 256x32 Local / Cfg / Scratch Scratchpad Ops
            // -----------------------------------------------------------------
            end else if (cfg_stage2_en_i &&
                         (op == 12'h041 || op == 12'h042 || op == 12'h043 ||
                          op == 12'h051 || op == 12'h052 || op == 12'h053) &&
                         (x == 6'd4 || x == 6'd5 || x == 6'd6 || x == 6'd20 || x == 6'd21)) begin
                // Immediate-indexed read from local (x=5/21), cfg (x=6), scratch (x=4/20)
                if (d == 6'd63) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_DESTINATION;
                end else begin
                    rd_we_o = (d != 6'd62);
                    if (op == 12'h041 || op == 12'h051)      rd_val_o = {24'd0, loc_rd_val_i[7:0]};
                    else if (op == 12'h042 || op == 12'h052) rd_val_o = {16'd0, loc_rd_val_i[15:0]};
                    else                                     rd_val_o = loc_rd_val_i;
                end
            end else if (cfg_stage2_en_i &&
                         (op == 12'h045 || op == 12'h046 || op == 12'h047) &&
                         (d == 6'd12 || d == 6'd13 || d == 6'd14 ||
                          d == 6'd21 || d == 6'd28 || d == 6'd29)) begin
                // Immediate-indexed write to local (d=13/21/29), cfg (d=14), scratch (d=12/28)
                loc_wr_en_o   = 1'b1;
                loc_wr_bank_o = (d == 6'd14) ? 2'd1 : (d == 6'd12 || d == 6'd28) ? 2'd2 : 2'd0;
                loc_wr_idx_o  = idx8;
                loc_wr_val_o  = rx_val_i;
                loc_wr_be_o   = (op == 12'h045) ? 4'b0001 : (op == 12'h046) ? 4'b0011 : 4'b1111;
            end else if (cfg_stage2_en_i && (op == 12'h050) && (x == 6'd5 || x == 6'd21) && (k != 2'd0)) begin
                // Register-indexed local read (addr = ry[9:0], 1/2/4 bytes)
                if (d == 6'd63) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_DESTINATION;
                end else begin
                    rd_we_o  = (d != 6'd62);
                    rd_val_o = (k == 2'd1) ? {24'd0, loc_shv[7:0]}
                             : (k == 2'd2) ? {16'd0, loc_shv[15:0]}
                             : loc_shv;
                end
            end else if (cfg_stage2_en_i && (op == 12'h044) && (d == 6'd13 || d == 6'd29) && (k != 2'd0)) begin
                // Register-indexed local write (addr = ry[9:0], 1/2/4 bytes)
                loc_wr_en_o   = 1'b1;
                loc_wr_bank_o = 2'd0;
                loc_wr_idx_o  = addr[9:2];
                loc_wr_val_o  = st_shifted[31:0];
                loc_wr_be_o   = be0;

            // -----------------------------------------------------------------
            // Stage-4 x87 FPU Local / CW / SW / Memory Load & Store Ops
            // -----------------------------------------------------------------
            end else if (cfg_stage2_en_i && !d[5] && (x == 6'd5 || x == 6'd21) &&
                         (op == 12'h089 || op == 12'h08A || op == 12'h08B ||
                          op == 12'h099 || op == 12'h09A || op == 12'h09B)) begin
                // Load FP register f[d] from local[idx8] (16/32/64-bit, hi=0 or 0xFFFF for MMX)
                fp_we_o    = 1'b1;
                fp_widx_o  = d[4:0];
                fp_wmode_o = (op >= 12'h099) ? 3'd6 : 3'd1;
                if (op == 12'h089 || op == 12'h099)
                    fp_wdata_o = {16'd0, 48'd0, loc_rd_val_i[15:0]};
                else if (op == 12'h08A || op == 12'h09A)
                    fp_wdata_o = {16'd0, 32'd0, loc_rd_val_i};
                else
                    fp_wdata_o = {16'd0, loc_rd_val_hi_i, loc_rd_val_i};
            end else if (cfg_stage2_en_i && !x[5] && (d == 6'd13 || d == 6'd21 || d == 6'd29) &&
                         (op == 12'h08E || op == 12'h08F || op == 12'h09E || op == 12'h09F)) begin
                // Store FP register f[x] low 32b or 64b to local[idx8 .. idx8+1]
                loc_wr_en_o     = 1'b1;
                loc_wr_bank_o   = 2'd0;
                loc_wr_idx_o    = idx8;
                loc_wr_val_o    = fp_rdata_i[31:0];
                loc_wr_be_o     = 4'b1111;
                loc_wr_hi_en_o  = (op == 12'h08F || op == 12'h09F);
                loc_wr_hi_val_o = fp_rdata_i[63:32];
            end else if (cfg_stage2_en_i && (op == 12'h0B5 || op == 12'h0B6 || op == 12'h0BD) &&
                         (d == 6'd13 || d == 6'd21 || d == 6'd29) && (x == 6'd0)) begin
                // Store fp_control (0x0BD) or fp_status (0x0B5 hi16 / 0x0B6 full32) to local[idx8]
                loc_wr_en_o   = 1'b1;
                loc_wr_bank_o = 2'd0;
                loc_wr_idx_o  = idx8;
                loc_wr_be_o   = 4'b1111;
                loc_wr_val_o  = (op == 12'h0BD) ? {16'd0, fp_ctrl_i}
                              : (op == 12'h0B5) ? {16'd0, fp_stat_i[31:16]}
                              : fp_stat_i;
            end else if (cfg_stage2_en_i && (op == 12'h0B1 || op == 12'h0B2 || op == 12'h0B9) &&
                         (d == 6'd0) && (x == 6'd5 || x == 6'd21)) begin
                // Load fp_control (0x0B9) or fp_status (0x0B1 hi16 / 0x0B2 full32) from local[idx8]
                if (op == 12'h0B9) begin
                    fp_ctrl_we_o    = 1'b1;
                    fp_ctrl_wdata_o = loc_rd_val_i[15:0];
                end else begin
                    fp_stat_we_o      = 1'b1;
                    fp_stat_hi_only_o = (op == 12'h0B1);
                    fp_stat_wdata_o   = loc_rd_val_i;
                end
            end else if (cfg_stage2_en_i && (op == 12'h082) && !d[5] && (x == 6'd4 || x == 6'd20)) begin
                // Clear FP register f[d] = 0
                fp_we_o    = 1'b1;
                fp_widx_o  = d[4:0];
                fp_wmode_o = 3'd0;
                fp_wdata_o = 80'd0;
            end else if (cfg_stage2_en_i && (op == 12'h080 || op == 12'h0A0) &&
                         !d[5] && (x == 6'd4 || x == 6'd20) && (k == 2'd2 || k == 2'd3)) begin
                // FLD32 (k=2) / FLD64 (k=3) from CMS RAM -> convert IEEE binary32/64 to floatx80
                mem_w0_off_o = {ram_off[31:2], 2'b00};
                mem_w1_off_o = {ram_off[31:2], 2'b00} + 32'd4;
                if (addr[1:0] != 2'b00) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_ALIGNMENT;
                end else if (k == 2'd3 ? !ram64_in_bounds : !ram_in_bounds) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNMAPPED;
                end else begin
                    is_ram_load_o  = 1'b1;
                    is_split_ld_o  = (k == 2'd3);
                    needs_mem_rd_o = (k == 2'd3) ? 1'b1 : !gsb_full_hit_lo;
                    fp_we_o        = 1'b1;
                    fp_widx_o      = d[4:0];
                    fp_wmode_o     = (k == 2'd2) ? 3'd4 : 3'd5;
                    fp_wdata_o     = (k == 2'd2) ? {48'd0, ld_word_direct}
                                                 : {16'd0, mem_hi_word_i, mem_lo_word_i};
                end
            end else if (cfg_stage2_en_i && (op == 12'h088 || op == 12'h090 || op == 12'h098) &&
                         !d[5] && (x == 6'd4 || x == 6'd20) && (k != 2'd0)) begin
                // Raw FP load from CMS RAM: k=1 (16b exp/sign), k=2 (32b low), k=3 (64b low)
                mem_w0_off_o = {ram_off[31:2], 2'b00};
                mem_w1_off_o = {ram_off[31:2], 2'b00} + 32'd4;
                if (addr[1:0] != 2'b00) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_ALIGNMENT;
                end else if (k == 2'd3 ? !ram64_in_bounds : !ram_in_bounds) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNMAPPED;
                end else begin
                    is_ram_load_o  = 1'b1;
                    is_split_ld_o  = (k == 2'd3);
                    needs_mem_rd_o = (k == 2'd3) ? 1'b1 : !gsb_full_hit_lo;
                    fp_we_o        = 1'b1;
                    fp_widx_o      = d[4:0];
                    if (k == 2'd1) begin
                        fp_wmode_o = 3'd3; // write hi16, keep lo64
                        fp_wdata_o = {64'd0, ld_word_direct[15:0]};
                    end else if (k == 2'd2) begin
                        fp_wmode_o = 3'd1; // low32 zero-ext, hi=0
                        fp_wdata_o = {48'd0, ld_word_direct};
                    end else begin
                        fp_wmode_o = (op == 12'h088) ? 3'd1 : 3'd2; // 0x088 zeroes hi, 0x090/0x098 keep hi
                        fp_wdata_o = {16'd0, mem_hi_word_i, mem_lo_word_i};
                    end
                end
            end else if (cfg_stage2_en_i && (op == 12'h08C || op == 12'h094 || op == 12'h09C) &&
                         (d == 6'd12 || d == 6'd28) && !x[5] && (k != 2'd0)) begin
                // Raw FP store to CMS RAM: k=1 (16b hi), k=2 (32b lo), k=3 (64b lo)
                mem_w0_off_o = {ram_off[31:2], 2'b00};
                st_w0_off_o  = {ram_off[31:2], 2'b00};
                st_w1_off_o  = {ram_off[31:2], 2'b00} + 32'd4;
                if (addr[1:0] != 2'b00) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_ALIGNMENT;
                end else if (k == 2'd3 ? !ram64_in_bounds : !ram_in_bounds) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNMAPPED;
                end else if ((k == 2'd3) ? gsb_near_full_i : (gsb_full_i && !gsb_enq_matches_i)) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_STORE_LIMIT;
                end else begin
                    st_valid_o = 1'b1;
                    if (k == 2'd1) begin
                        st_split_o   = 1'b0;
                        st_w0_data_o = {16'd0, fp_rdata_i[79:64]};
                        st_w0_strb_o = 4'b0011;
                    end else if (k == 2'd2) begin
                        st_split_o   = 1'b0;
                        st_w0_data_o = fp_rdata_i[31:0];
                        st_w0_strb_o = 4'b1111;
                    end else begin
                        st_split_o   = 1'b1;
                        st_w0_data_o = fp_rdata_i[31:0];
                        st_w0_strb_o = 4'b1111;
                        st_w1_data_o = fp_rdata_i[63:32];
                        st_w1_strb_o = 4'b1111;
                    end
                end
            end else if (cfg_stage2_en_i && (op == 12'h0B0 || op == 12'h0B8) &&
                         (d == 6'd0) && (x == 6'd4 || x == 6'd20) && (k == 2'd1 || k == 2'd2)) begin
                // FLDCW (0x0B8) / FLDSW (0x0B0) from CMS RAM
                mem_w0_off_o = {ram_off[31:2], 2'b00};
                if (!ram_in_bounds) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNMAPPED;
                end else begin
                    is_ram_load_o  = 1'b1;
                    needs_mem_rd_o = !gsb_full_hit_lo;
                    fp_v16 = addr[1] ? ld_word_direct[31:16] : ld_word_direct[15:0];
                    if (op == 12'h0B8) begin
                        fp_ctrl_we_o    = 1'b1;
                        fp_ctrl_wdata_o = (k == 2'd1) ? fp_v16 : ld_word_direct[15:0];
                    end else begin
                        fp_stat_we_o      = 1'b1;
                        fp_stat_hi_only_o = (k == 2'd1);
                        fp_stat_wdata_o   = (k == 2'd1) ? {16'd0, fp_v16} : ld_word_direct;
                    end
                end
            end else if (cfg_stage2_en_i && (op == 12'h0B4 || op == 12'h0BC) &&
                         (d == 6'd12 || d == 6'd28) && (x == 6'd0) && (k == 2'd1 || k == 2'd2)) begin
                // FSTCW (0x0BC) / FSTSW (0x0B4) to CMS RAM
                mem_w0_off_o = {ram_off[31:2], 2'b00};
                st_w0_off_o  = {ram_off[31:2], 2'b00};
                if (!ram_in_bounds) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_UNMAPPED;
                end else if (gsb_full_i && !gsb_enq_matches_i) begin
                    fault_valid_o = 1'b1;
                    fault_code_o  = STOP_STORE_LIMIT;
                end else begin
                    st_valid_o = 1'b1;
                    st_split_o = 1'b0;
                    if (k == 2'd1) begin
                        fp_v16 = (op == 12'h0BC) ? fp_ctrl_i : fp_stat_i[31:16];
                        st_w0_data_o = addr[1] ? {fp_v16, 16'd0} : {16'd0, fp_v16};
                        st_w0_strb_o = addr[1] ? 4'b1100 : 4'b0011;
                    end else begin
                        st_w0_data_o = (op == 12'h0BC) ? {16'd0, fp_ctrl_i} : fp_stat_i;
                        st_w0_strb_o = (op == 12'h0BC) ? 4'b0011 : 4'b1111;
                    end
                end

            // -----------------------------------------------------------------
            // Base Stage-1 / Stage-2 ROM & CMS RAM 32-bit Aligned Ops
            // -----------------------------------------------------------------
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
