// SPDX-License-Identifier: GPL-3.0-or-later
// Synthesizable Transmeta Crusoe TM5 native VLIW processor core.
//
// Microarchitecture (Stage 2):
//   - 128-bit instruction fetch port (fetches 64-bit and 128-bit bundles in 1 cycle)
//   - 4 parallel execution units: ALU0, ALU1, LSU, BRU
//   - Full Stage-1 strict TM5T ISA + Stage-2 native RV32GC+Sv32 CMS ISA
//     (sh1/2/3add, sll/srl/sra/srai, not, byte/halfword/word unaligned guest DRAM
//     loads/stores, ISA I/O port OUT8)
//   - 64x32 shadowed integer register file with 1-cycle parallel commit & rollback
//   - 64-entry byte-lane Gated Store Buffer (GSB) with per-byte forwarding,
//     address coalescing, in-order commit drain, and 1-cycle rollback flush
//   - Clean ready/valid memory ports ready for BRAM/URAM or AXI4 bridge wrappers

module tm5_core
    import tm5_pkg::*;
#(
    parameter int GSB_DEPTH         = 64,
    parameter bit STRICT_INIT_CHECK = 1'b1,
    parameter int SHADOW_COUNT      = 62
) (
    input  logic        clk_i,
    input  logic        rst_ni,

    // Control & configuration (latched on start_i)
    input  logic        start_i,
    input  logic        rollback_i,
    input  logic        rollback_halt_i,
    input  logic        cfg_stage2_en_i,   // 0 = strict TM5T mode, 1 = Stage-2 CMS mode
    input  logic [31:0] entry_pc_i,
    input  logic [31:0] stop_pc_i,
    input  logic [63:0] budget_i,
    input  logic [31:0] code_start_i,
    input  logic [31:0] code_end_i,
    input  logic [31:0] rom_base_i,
    input  logic [31:0] rom_len_i,
    input  logic [31:0] ram_base_i,
    input  logic [31:0] ram_len_i,
    input  logic [31:0] guest_len_i,

    // Register seed / debug interface
    input  logic        seed_we_i,
    input  logic [5:0]  seed_idx_i,
    input  logic [31:0] seed_val_i,
    input  logic        seed_init_i,
    input  logic [5:0]  dbg_reg_idx_i,
    output logic [31:0] dbg_reg_val_o,
    output logic [63:0] init_mask_o,

    // Instruction memory port (128-bit wide, byte offset from code_start_i)
    output logic        imem_req_o,
    output logic [31:0] imem_off_o,
    input  logic        imem_rvalid_i,
    input  logic [127:0] imem_rdata_i,

    // ROM read port (32-bit aligned byte offset from rom_base_i)
    output logic        rom_rd_req_o,
    output logic [31:0] rom_rd_off_o,
    input  logic        rom_rd_rvalid_i,
    input  logic [31:0] rom_rd_rdata_i,

    // Data RAM / Guest DRAM read port (word-aligned offset; is_guest selects CMS vs Guest RAM)
    output logic        dmem_rd_req_o,
    output logic        dmem_rd_is_guest_o,
    output logic [31:0] dmem_rd_off_o,
    input  logic        dmem_rd_rvalid_i,
    input  logic [31:0] dmem_rd_rdata_i,

    // Committed Data RAM / Guest DRAM write port (AXI4-compatible 4-bit byte strobe)
    output logic        dmem_wr_valid_o,
    output logic        dmem_wr_is_guest_o,
    output logic [31:0] dmem_wr_off_o,
    output logic [31:0] dmem_wr_data_o,
    output logic [3:0]  dmem_wr_strb_o,
    input  logic        dmem_wr_ready_i,

    // Stage-2 ISA I/O 8-bit port write strobe (e.g. 0x03F8 COM1 UART, 0x00F4 debug exit)
    output logic        io_wr_valid_o,
    output logic [15:0] io_wr_port_o,
    output logic [7:0]  io_wr_data_o,

    // Status & architectural state outputs
    output logic        halted_o,
    output tm5_stop_e   stop_code_o,
    output logic [31:0] pc_o,
    output logic [63:0] bundles_o,
    output logic [63:0] commits_o,
    output logic [63:0] cycles_o,
    output logic [31:0] pending_o,
    output logic [4:0]  flags_o,
    output logic [31:0] link_o,
    output logic        link_valid_o
);

    typedef enum logic [2:0] {
        S_IDLE,
        S_FETCH,
        S_EXEC,
        S_MEM_RD,
        S_ST_HI,
        S_DRAIN,
        S_HALT
    } state_e;

    localparam int GSB_CNT_W = $clog2(GSB_DEPTH + 1);

    state_e      state_q;
    tm5_stop_e   stop_code_q;

    // Configuration registers
    logic        cfg_stage2_q;
    logic [31:0] stop_pc_q;
    logic [63:0] budget_q;
    logic [31:0] code_start_q, code_end_q;
    logic [31:0] rom_base_q, rom_len_q;
    logic [31:0] ram_base_q, ram_len_q;
    logic [31:0] guest_len_q;

    // Working architectural state
    logic [31:0] pc_q;
    logic [4:0]  flags_q;
    logic [31:0] link_q;
    logic        link_valid_q;

    // Shadow architectural checkpoint state (restored in 1 cycle on rollback_i)
    logic [31:0] shadow_pc_q;
    logic [4:0]  shadow_flags_q;
    logic [31:0] shadow_link_q;
    logic        shadow_link_valid_q;

    // Performance counters
    logic [63:0] bundles_q;
    logic [63:0] commits_q;
    logic [63:0] cycles_q;

    // Fetched bundle latch
    logic [31:0] w0_q, w1_q, w2_q, w3_q;

    // Load data latches (supports 1-word and unaligned 2-word straddling reads)
    logic        mem_rd_done_q;
    logic        mem_rd_is_rom_q;
    logic        mem_rd_is_guest_q;
    logic        mem_rd_split_q;
    logic        mem_rd_phase_hi_q;
    logic [31:0] mem_rd_w0_off_q;
    logic [31:0] mem_rd_w1_off_q;
    logic [31:0] mem_lo_word_q;
    logic [23:0] mem_hi_word_q;

    // Split store high-word pending latch
    logic        st_hi_commit_q;
    logic        st_hi_is_guest_q;
    logic [31:0] st_hi_off_q;
    logic [31:0] st_hi_data_q;
    logic [3:0]  st_hi_strb_q;

    // Decoder wires
    logic [1:0]  dec_form;
    logic        dec_is_128;
    logic        dec_commit;
    logic        dec_has_literal;
    logic [31:0] dec_literal;
    logic        dec_alu0_en, dec_alu1_en, dec_lsu_en, dec_bru_en;
    logic [31:0] dec_alu0_word, dec_alu1_word, dec_lsu_word, dec_bru_word;

    tm5_decode u_decode (
        .word0_i       (w0_q),
        .word1_i       (w1_q),
        .word2_i       (w2_q),
        .word3_i       (w3_q),
        .form_o        (dec_form),
        .is_128_o      (dec_is_128),
        .commit_o      (dec_commit),
        .has_literal_o (dec_has_literal),
        .literal_o     (dec_literal),
        .alu0_en_o     (dec_alu0_en),
        .alu0_word_o   (dec_alu0_word),
        .alu1_en_o     (dec_alu1_en),
        .alu1_word_o   (dec_alu1_word),
        .lsu_en_o      (dec_lsu_en),
        .lsu_word_o    (dec_lsu_word),
        .bru_en_o      (dec_bru_en),
        .bru_word_o    (dec_bru_word)
    );

    // Register file wires
    logic [5:0]  alu0_rs1_idx, alu0_rs2_idx, alu1_rs1_idx, alu1_rs2_idx, lsu_rx_idx, lsu_ry_idx;
    logic [31:0] alu0_rs1_val, alu0_rs2_val, alu1_rs1_val, alu1_rs2_val, lsu_rx_val, lsu_ry_val;
    logic        alu0_rs1_init, alu0_rs2_init, alu1_rs1_init, alu1_rs2_init, lsu_rx_init, lsu_ry_init;

    logic        alu0_rd_we, alu1_rd_we, lsu_rd_we;
    logic [5:0]  alu0_rd_idx, alu1_rd_idx, lsu_rd_idx;
    logic [31:0] alu0_rd_val, alu1_rd_val, lsu_rd_val;

    logic        alu0_flags_we, alu1_flags_we;
    logic [4:0]  alu0_flags_val, alu1_flags_val;
    logic        alu0_link_we_unused, alu1_link_we, bru_link_we;
    logic [31:0] alu0_link_wval_unused, alu1_link_wval, bru_link_wval;
    logic        alu0_lit_consumed, alu1_lit_consumed_unused;
    logic        alu0_fault_valid, alu1_fault_valid, lsu_fault_valid, bru_fault_valid;
    tm5_stop_e   alu0_fault_code, alu1_fault_code, lsu_fault_code, bru_fault_code;

    // Retire & control strobes
    logic        retire_bundle;
    logic        rf_commit;
    logic        gsb_enq_valid;
    logic        gsb_enq_is_guest;
    logic [31:0] gsb_enq_off;
    logic [31:0] gsb_enq_data;
    logic [3:0]  gsb_enq_strb;
    logic        gsb_drain_pop;
    logic        gsb_flush;

    tm5_regfile #(
        .STRICT_INIT_CHECK (STRICT_INIT_CHECK),
        .SHADOW_COUNT      (SHADOW_COUNT)
    ) u_regfile (
        .clk_i            (clk_i),
        .rst_ni           (rst_ni),
        .strict_init_en_i (!cfg_stage2_q),
        .seed_we_i        (seed_we_i),
        .seed_idx_i       (seed_idx_i),
        .seed_val_i       (seed_val_i),
        .seed_init_i      (seed_init_i),
        .seed_snap_i      (start_i),
        .dbg_idx_i        (dbg_reg_idx_i),
        .dbg_val_o        (dbg_reg_val_o),
        .init_mask_o      (init_mask_o),
        .r0_idx_i         (alu0_rs1_idx),
        .r0_val_o         (alu0_rs1_val),
        .r0_init_o        (alu0_rs1_init),
        .r1_idx_i         (alu0_rs2_idx),
        .r1_val_o         (alu0_rs2_val),
        .r1_init_o        (alu0_rs2_init),
        .r2_idx_i         (alu1_rs1_idx),
        .r2_val_o         (alu1_rs1_val),
        .r2_init_o        (alu1_rs1_init),
        .r3_idx_i         (alu1_rs2_idx),
        .r3_val_o         (alu1_rs2_val),
        .r3_init_o        (alu1_rs2_init),
        .r4_idx_i         (lsu_rx_idx),
        .r4_val_o         (lsu_rx_val),
        .r4_init_o        (lsu_rx_init),
        .r5_idx_i         (lsu_ry_idx),
        .r5_val_o         (lsu_ry_val),
        .r5_init_o        (lsu_ry_init),
        .w0_we_i          (retire_bundle && alu0_rd_we),
        .w0_idx_i         (alu0_rd_idx),
        .w0_val_i         (alu0_rd_val),
        .w1_we_i          (retire_bundle && alu1_rd_we),
        .w1_idx_i         (alu1_rd_idx),
        .w1_val_i         (alu1_rd_val),
        .w2_we_i          (retire_bundle && lsu_rd_we),
        .w2_idx_i         (lsu_rd_idx),
        .w2_val_i         (lsu_rd_val),
        .commit_i         (rf_commit),
        .rollback_i       (rollback_i)
    );

    // ALU0 (slot 0)
    tm5_alu #(.SLOT1(1'b0)) u_alu0 (
        .en_i            (dec_alu0_en),
        .cfg_stage2_en_i (cfg_stage2_q),
        .word_i          (dec_alu0_word),
        .has_literal_i   (dec_has_literal),
        .literal_i       (dec_literal),
        .rs1_idx_o       (alu0_rs1_idx),
        .rs1_val_i       (alu0_rs1_val),
        .rs1_init_i      (alu0_rs1_init),
        .rs2_idx_o       (alu0_rs2_idx),
        .rs2_val_i       (alu0_rs2_val),
        .rs2_init_i      (alu0_rs2_init),
        .link_val_i      (link_q),
        .link_valid_i    (link_valid_q),
        .rd_we_o         (alu0_rd_we),
        .rd_idx_o        (alu0_rd_idx),
        .rd_val_o        (alu0_rd_val),
        .flags_we_o      (alu0_flags_we),
        .flags_val_o     (alu0_flags_val),
        .link_we_o       (alu0_link_we_unused),
        .link_wval_o     (alu0_link_wval_unused),
        .lit_consumed_o  (alu0_lit_consumed),
        .fault_valid_o   (alu0_fault_valid),
        .fault_code_o    (alu0_fault_code)
    );

    // ALU1 (slot 1)
    tm5_alu #(.SLOT1(1'b1)) u_alu1 (
        .en_i            (dec_alu1_en),
        .cfg_stage2_en_i (cfg_stage2_q),
        .word_i          (dec_alu1_word),
        .has_literal_i   (1'b0),
        .literal_i       (32'd0),
        .rs1_idx_o       (alu1_rs1_idx),
        .rs1_val_i       (alu1_rs1_val),
        .rs1_init_i      (alu1_rs1_init),
        .rs2_idx_o       (alu1_rs2_idx),
        .rs2_val_i       (alu1_rs2_val),
        .rs2_init_i      (alu1_rs2_init),
        .link_val_i      (link_q),
        .link_valid_i    (link_valid_q),
        .rd_we_o         (alu1_rd_we),
        .rd_idx_o        (alu1_rd_idx),
        .rd_val_o        (alu1_rd_val),
        .flags_we_o      (alu1_flags_we),
        .flags_val_o     (alu1_flags_val),
        .link_we_o       (alu1_link_we),
        .link_wval_o     (alu1_link_wval),
        .lit_consumed_o  (alu1_lit_consumed_unused),
        .fault_valid_o   (alu1_fault_valid),
        .fault_code_o    (alu1_fault_code)
    );

    // Gated Store Buffer wires
    logic                 gsb_fwd_is_guest;
    logic [31:0]          gsb_fwd_off;
    logic [3:0]           gsb_fwd_be;
    logic [31:0]          gsb_fwd_data;
    logic                 gsb_enq_matches;
    logic                 gsb_drain_valid;
    logic                 gsb_drain_last;
    logic                 gsb_drain_is_guest;
    logic [31:0]          gsb_drain_off;
    logic [31:0]          gsb_drain_data;
    logic [3:0]           gsb_drain_strb;
    logic [GSB_CNT_W-1:0] gsb_count;
    logic                 gsb_full;
    logic                 gsb_near_full;

    // LSU wires
    logic        lsu_is_rom_load, lsu_is_ram_load, lsu_is_guest, lsu_is_split_ld, lsu_needs_mem_rd;
    logic [31:0] lsu_mem_w0_off, lsu_mem_w1_off;
    logic [3:0]  lsu_ld_be0;
    logic        lsu_st_valid, lsu_st_split;
    logic [31:0] lsu_st_w0_off, lsu_st_w0_data, lsu_st_w1_off, lsu_st_w1_data;
    logic [3:0]  lsu_st_w0_strb, lsu_st_w1_strb;
    logic        lsu_io_wr_valid;
    logic [15:0] lsu_io_wr_port;
    logic [7:0]  lsu_io_wr_data;

    // Route GSB lookup to active memory-read word during S_MEM_RD, else LSU w0
    assign gsb_fwd_is_guest = (state_q == S_MEM_RD) ? mem_rd_is_guest_q : lsu_is_guest;
    assign gsb_fwd_off      = (state_q == S_MEM_RD)
                            ? (mem_rd_phase_hi_q ? mem_rd_w1_off_q : mem_rd_w0_off_q)
                            : lsu_mem_w0_off;

    tm5_gsb #(.DEPTH(GSB_DEPTH)) u_gsb (
        .clk_i            (clk_i),
        .rst_ni           (rst_ni),
        .enq_valid_i      (gsb_enq_valid),
        .enq_is_guest_i   (gsb_enq_is_guest),
        .enq_off_i        (gsb_enq_off),
        .enq_data_i       (gsb_enq_data),
        .enq_strb_i       (gsb_enq_strb),
        .fwd_is_guest_i   (gsb_fwd_is_guest),
        .fwd_off_i        (gsb_fwd_off),
        .fwd_be_o         (gsb_fwd_be),
        .fwd_data_o       (gsb_fwd_data),
        .enq_matches_o    (gsb_enq_matches),
        .drain_pop_i      (gsb_drain_pop),
        .drain_valid_o    (gsb_drain_valid),
        .drain_last_o     (gsb_drain_last),
        .drain_is_guest_o (gsb_drain_is_guest),
        .drain_off_o      (gsb_drain_off),
        .drain_data_o     (gsb_drain_data),
        .drain_strb_o     (gsb_drain_strb),
        .flush_i          (gsb_flush),
        .count_o          (gsb_count),
        .full_o           (gsb_full),
        .near_full_o      (gsb_near_full)
    );

    tm5_lsu u_lsu (
        .en_i              (dec_lsu_en),
        .cfg_stage2_en_i   (cfg_stage2_q),
        .word_i            (dec_lsu_word),
        .rx_idx_o          (lsu_rx_idx),
        .rx_val_i          (lsu_rx_val),
        .rx_init_i         (lsu_rx_init),
        .ry_idx_o          (lsu_ry_idx),
        .ry_val_i          (lsu_ry_val),
        .ry_init_i         (lsu_ry_init),
        .rom_base_i        (rom_base_q),
        .rom_len_i         (rom_len_q),
        .ram_base_i        (ram_base_q),
        .ram_len_i         (ram_len_q),
        .guest_len_i       (guest_len_q),
        .gsb_fwd_be_i      (gsb_fwd_be),
        .gsb_fwd_data_i    (gsb_fwd_data),
        .gsb_full_i        (gsb_full),
        .gsb_near_full_i   (gsb_near_full),
        .gsb_enq_matches_i (gsb_enq_matches),
        .mem_lo_word_i     (mem_lo_word_q),
        .mem_hi_word_i     (mem_hi_word_q),
        .is_rom_load_o     (lsu_is_rom_load),
        .is_ram_load_o     (lsu_is_ram_load),
        .is_guest_o        (lsu_is_guest),
        .is_split_ld_o     (lsu_is_split_ld),
        .needs_mem_rd_o    (lsu_needs_mem_rd),
        .mem_w0_off_o      (lsu_mem_w0_off),
        .mem_w1_off_o      (lsu_mem_w1_off),
        .ld_be0_o          (lsu_ld_be0),
        .rd_we_o           (lsu_rd_we),
        .rd_idx_o          (lsu_rd_idx),
        .rd_val_o          (lsu_rd_val),
        .st_valid_o        (lsu_st_valid),
        .st_split_o        (lsu_st_split),
        .st_w0_off_o       (lsu_st_w0_off),
        .st_w0_data_o      (lsu_st_w0_data),
        .st_w0_strb_o      (lsu_st_w0_strb),
        .st_w1_off_o       (lsu_st_w1_off),
        .st_w1_data_o      (lsu_st_w1_data),
        .st_w1_strb_o      (lsu_st_w1_strb),
        .io_wr_valid_o     (lsu_io_wr_valid),
        .io_wr_port_o      (lsu_io_wr_port),
        .io_wr_data_o      (lsu_io_wr_data),
        .fault_valid_o     (lsu_fault_valid),
        .fault_code_o      (lsu_fault_code)
    );

    // Fallthrough PC and BRU
    logic [32:0] fallthrough_ext;
    logic [31:0] fallthrough_pc;
    logic        fallthrough_ovf;
    logic [31:0] bru_next_pc;

    assign fallthrough_ext = {1'b0, pc_q} + (dec_is_128 ? 33'd16 : 33'd8);
    assign fallthrough_pc  = fallthrough_ext[31:0];
    assign fallthrough_ovf = fallthrough_ext[32];

    tm5_bru u_bru (
        .en_i             (dec_bru_en),
        .word_i           (dec_bru_word),
        .fallthrough_pc_i (fallthrough_pc),
        .flags_i          (flags_q),
        .link_val_i       (link_q),
        .link_valid_i     (link_valid_q),
        .next_pc_o        (bru_next_pc),
        .link_we_o        (bru_link_we),
        .link_wval_o      (bru_link_wval),
        .fault_valid_o    (bru_fault_valid),
        .fault_code_o     (bru_fault_code)
    );

    // Bundle-level fault priority (matches execute.c / tm5.py exact ordering)
    logic      any_fault;
    tm5_stop_e exec_fault_code;

    logic alu_rd_collision;
    logic alu_flags_collision;
    logic unconsumed_lit_fault;
    logic lsu_rd_collision;
    logic link_collision;

    always_comb begin
        alu_rd_collision     = alu0_rd_we && alu1_rd_we && (alu0_rd_idx == alu1_rd_idx);
        alu_flags_collision  = alu0_flags_we && alu1_flags_we;
        unconsumed_lit_fault = dec_has_literal && !alu0_lit_consumed && (dec_literal != TM5_NOP);
        lsu_rd_collision     = lsu_rd_we && (
                                   (alu0_rd_we && (lsu_rd_idx == alu0_rd_idx)) ||
                                   (alu1_rd_we && (lsu_rd_idx == alu1_rd_idx))
                               );
        link_collision       = alu1_link_we && bru_link_we;

        any_fault       = 1'b0;
        exec_fault_code = STOP_NONE;

        if (alu0_fault_valid) begin
            any_fault       = 1'b1;
            exec_fault_code = alu0_fault_code;
        end else if (alu1_fault_valid) begin
            any_fault       = 1'b1;
            exec_fault_code = alu1_fault_code;
        end else if (alu_rd_collision) begin
            any_fault       = 1'b1;
            exec_fault_code = STOP_DESTINATION;
        end else if (alu_flags_collision) begin
            any_fault       = 1'b1;
            exec_fault_code = STOP_FLAGS_COLLISION;
        end else if (unconsumed_lit_fault) begin
            any_fault       = 1'b1;
            exec_fault_code = STOP_UNCONSUMED_LIT;
        end else if (lsu_fault_valid) begin
            any_fault       = 1'b1;
            exec_fault_code = lsu_fault_code;
        end else if (lsu_rd_collision) begin
            any_fault       = 1'b1;
            exec_fault_code = STOP_DESTINATION;
        end else if (bru_fault_valid) begin
            any_fault       = 1'b1;
            exec_fault_code = bru_fault_code;
        end else if (link_collision) begin
            any_fault       = 1'b1;
            exec_fault_code = STOP_LINK_COLLISION;
        end else if (!dec_bru_en && fallthrough_ovf) begin
            any_fault       = 1'b1;
            exec_fault_code = STOP_PC_OVERFLOW;
        end
    end

    // Next architectural values on successful bundle retirement
    logic [31:0] next_pc;
    logic [4:0]  next_flags;
    logic [31:0] next_link;
    logic        next_link_valid;

    assign next_pc         = dec_bru_en ? bru_next_pc : fallthrough_pc;
    assign next_flags      = alu0_flags_we ? alu0_flags_val
                           : alu1_flags_we ? alu1_flags_val
                           : flags_q;
    assign next_link       = bru_link_we   ? bru_link_wval
                           : alu1_link_we  ? alu1_link_wval
                           : link_q;
    assign next_link_valid = link_valid_q || bru_link_we || alu1_link_we;

    // Fetch pre-checks (boundary -> budget -> alignment -> bounds)
    logic fetch_hit_stop;
    logic fetch_hit_budget;
    logic fetch_pc_unaligned;
    logic fetch_pc_unmapped;
    logic fetch_can_req;

    assign fetch_hit_stop     = (pc_q == stop_pc_q);
    assign fetch_hit_budget   = (bundles_q >= budget_q);
    assign fetch_pc_unaligned = (pc_q[2:0] != 3'b000);
    assign fetch_pc_unmapped  = (pc_q < code_start_q) || ({1'b0, pc_q} + 33'd8 > {1'b0, code_end_q});
    assign fetch_can_req      = !fetch_hit_stop && !fetch_hit_budget
                             && !fetch_pc_unaligned && !fetch_pc_unmapped;

    // Merge synchronous RAM read word with GSB forwarding bytes
    logic [31:0] mem_rd_merged;
    always_comb begin
        for (int b = 0; b < 4; b++) begin
            if (!mem_rd_is_rom_q && gsb_fwd_be[b]) begin
                mem_rd_merged[b*8 +: 8] = gsb_fwd_data[b*8 +: 8];
            end else begin
                mem_rd_merged[b*8 +: 8] = mem_rd_is_rom_q
                                        ? rom_rd_rdata_i[b*8 +: 8]
                                        : dmem_rd_rdata_i[b*8 +: 8];
            end
        end
    end

    // Direct 1-cycle write bypass when committing a single non-split store with empty GSB
    logic direct_commit_store;

    always_comb begin
        retire_bundle       = (state_q == S_EXEC) && !any_fault
                           && (!lsu_needs_mem_rd || mem_rd_done_q);
        rf_commit           = retire_bundle && dec_commit;
        direct_commit_store = retire_bundle && dec_commit && (gsb_count == '0)
                           && lsu_st_valid && !lsu_st_split && dmem_wr_ready_i;

        // Enqueue into GSB from S_EXEC (word 0) or S_ST_HI (word 1 of unaligned split store)
        if (state_q == S_ST_HI) begin
            gsb_enq_valid    = 1'b1;
            gsb_enq_is_guest = st_hi_is_guest_q;
            gsb_enq_off      = st_hi_off_q;
            gsb_enq_data     = st_hi_data_q;
            gsb_enq_strb     = st_hi_strb_q;
        end else begin
            gsb_enq_valid    = retire_bundle && lsu_st_valid && !direct_commit_store;
            gsb_enq_is_guest = lsu_is_guest;
            gsb_enq_off      = lsu_st_w0_off;
            gsb_enq_data     = lsu_st_w0_data;
            gsb_enq_strb     = lsu_st_w0_strb;
        end

        gsb_drain_pop = (state_q == S_DRAIN) && gsb_drain_valid && dmem_wr_ready_i;
        gsb_flush     = start_i || rollback_i;

        // Instruction memory bus
        imem_req_o = (state_q == S_FETCH) && fetch_can_req;
        imem_off_o = pc_q - code_start_q;

        // Synchronous ROM / RAM read ports
        rom_rd_req_o       = (state_q == S_MEM_RD) && mem_rd_is_rom_q;
        rom_rd_off_o       = mem_rd_w0_off_q;
        dmem_rd_req_o      = (state_q == S_MEM_RD) && !mem_rd_is_rom_q;
        dmem_rd_is_guest_o = mem_rd_is_guest_q;
        dmem_rd_off_o      = mem_rd_phase_hi_q ? mem_rd_w1_off_q : mem_rd_w0_off_q;

        // Committed Data RAM / Guest DRAM write port
        if (direct_commit_store) begin
            dmem_wr_valid_o    = 1'b1;
            dmem_wr_is_guest_o = lsu_is_guest;
            dmem_wr_off_o      = lsu_st_w0_off;
            dmem_wr_data_o     = lsu_st_w0_data;
            dmem_wr_strb_o     = lsu_st_w0_strb;
        end else if (state_q == S_DRAIN && gsb_drain_valid) begin
            dmem_wr_valid_o    = 1'b1;
            dmem_wr_is_guest_o = gsb_drain_is_guest;
            dmem_wr_off_o      = gsb_drain_off;
            dmem_wr_data_o     = gsb_drain_data;
            dmem_wr_strb_o     = gsb_drain_strb;
        end else begin
            dmem_wr_valid_o    = 1'b0;
            dmem_wr_is_guest_o = 1'b0;
            dmem_wr_off_o      = 32'd0;
            dmem_wr_data_o     = 32'd0;
            dmem_wr_strb_o     = 4'b0000;
        end

        // ISA I/O port write strobe (fires once on bundle retirement)
        io_wr_valid_o = retire_bundle && lsu_io_wr_valid;
        io_wr_port_o  = lsu_io_wr_port;
        io_wr_data_o  = lsu_io_wr_data;
    end

    // Unused combinational signals (explicitly silenced for clean -Wall lint)
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_signals;
    assign unused_signals = |{dec_form, lsu_is_ram_load, lsu_ld_be0,
                              alu0_link_we_unused, alu0_link_wval_unused,
                              alu1_lit_consumed_unused};
    /* verilator lint_on UNUSEDSIGNAL */

    // Main control FSM
    always_ff @(posedge clk_i) begin
        if (!rst_ni) begin
            state_q             <= S_IDLE;
            stop_code_q         <= STOP_NONE;
            cfg_stage2_q        <= 1'b0;
            stop_pc_q           <= 32'd0;
            budget_q            <= 64'd0;
            code_start_q        <= 32'd0;
            code_end_q          <= 32'd0;
            rom_base_q          <= 32'd0;
            rom_len_q           <= 32'd0;
            ram_base_q          <= 32'd0;
            ram_len_q           <= 32'd0;
            guest_len_q         <= 32'd0;
            pc_q                <= 32'd0;
            flags_q             <= 5'd0;
            link_q              <= 32'd0;
            link_valid_q        <= 1'b0;
            shadow_pc_q         <= 32'd0;
            shadow_flags_q      <= 5'd0;
            shadow_link_q       <= 32'd0;
            shadow_link_valid_q <= 1'b0;
            bundles_q           <= 64'd0;
            commits_q           <= 64'd0;
            cycles_q            <= 64'd0;
            w0_q                <= 32'd0;
            w1_q                <= 32'd0;
            w2_q                <= 32'd0;
            w3_q                <= 32'd0;
            mem_rd_done_q       <= 1'b0;
            mem_rd_is_rom_q     <= 1'b0;
            mem_rd_is_guest_q   <= 1'b0;
            mem_rd_split_q      <= 1'b0;
            mem_rd_phase_hi_q   <= 1'b0;
            mem_rd_w0_off_q     <= 32'd0;
            mem_rd_w1_off_q     <= 32'd0;
            mem_lo_word_q       <= 32'd0;
            mem_hi_word_q       <= 24'd0;
            st_hi_commit_q      <= 1'b0;
            st_hi_is_guest_q    <= 1'b0;
            st_hi_off_q         <= 32'd0;
            st_hi_data_q        <= 32'd0;
            st_hi_strb_q        <= 4'b0000;
        end else if (start_i) begin
            state_q             <= S_FETCH;
            stop_code_q         <= STOP_NONE;
            cfg_stage2_q        <= cfg_stage2_en_i;
            stop_pc_q           <= stop_pc_i;
            budget_q            <= budget_i;
            code_start_q        <= code_start_i;
            code_end_q          <= code_end_i;
            rom_base_q          <= rom_base_i;
            rom_len_q           <= rom_len_i;
            ram_base_q          <= ram_base_i;
            ram_len_q           <= ram_len_i;
            guest_len_q         <= guest_len_i;
            pc_q                <= entry_pc_i;
            flags_q             <= 5'd0;
            link_q              <= 32'd0;
            link_valid_q        <= 1'b0;
            shadow_pc_q         <= entry_pc_i;
            shadow_flags_q      <= 5'd0;
            shadow_link_q       <= 32'd0;
            shadow_link_valid_q <= 1'b0;
            bundles_q           <= 64'd0;
            commits_q           <= 64'd0;
            cycles_q            <= 64'd0;
            mem_rd_done_q       <= 1'b0;
            mem_rd_phase_hi_q   <= 1'b0;
        end else if (rollback_i) begin
            // 1-cycle hardware rollback to last commit checkpoint
            pc_q              <= shadow_pc_q;
            flags_q           <= shadow_flags_q;
            link_q            <= shadow_link_q;
            link_valid_q      <= shadow_link_valid_q;
            stop_code_q       <= STOP_NONE;
            mem_rd_done_q     <= 1'b0;
            mem_rd_phase_hi_q <= 1'b0;
            state_q           <= rollback_halt_i ? S_HALT : S_FETCH;
        end else begin
            if (state_q != S_IDLE && state_q != S_HALT) begin
                cycles_q <= cycles_q + 64'd1;
            end

            unique case (state_q)
                S_IDLE: begin
                end

                S_FETCH: begin
                    if (fetch_hit_stop) begin
                        stop_code_q <= STOP_BOUNDARY;
                        state_q     <= S_HALT;
                    end else if (fetch_hit_budget) begin
                        stop_code_q <= STOP_BUDGET;
                        state_q     <= S_HALT;
                    end else if (fetch_pc_unaligned) begin
                        stop_code_q <= STOP_PC_ALIGNMENT;
                        state_q     <= S_HALT;
                    end else if (fetch_pc_unmapped) begin
                        stop_code_q <= STOP_UNMAPPED;
                        state_q     <= S_HALT;
                    end else if (imem_rvalid_i) begin
                        w0_q <= imem_rdata_i[31:0];
                        w1_q <= imem_rdata_i[63:32];
                        w2_q <= imem_rdata_i[95:64];
                        w3_q <= imem_rdata_i[127:96];
                        if ((imem_rdata_i[62:61] == 2'd0) &&
                            ({1'b0, pc_q} + 33'd16 > {1'b0, code_end_q})) begin
                            stop_code_q <= STOP_UNMAPPED;
                            state_q     <= S_HALT;
                        end else begin
                            mem_rd_done_q     <= 1'b0;
                            mem_rd_phase_hi_q <= 1'b0;
                            state_q           <= S_EXEC;
                        end
                    end
                end

                S_EXEC: begin
                    if (any_fault) begin
                        stop_code_q <= exec_fault_code;
                        state_q     <= S_HALT;
                    end else if (lsu_needs_mem_rd && !mem_rd_done_q) begin
                        mem_rd_is_rom_q   <= lsu_is_rom_load;
                        mem_rd_is_guest_q <= lsu_is_guest;
                        mem_rd_split_q    <= lsu_is_split_ld;
                        mem_rd_phase_hi_q <= 1'b0;
                        mem_rd_w0_off_q   <= lsu_mem_w0_off;
                        mem_rd_w1_off_q   <= lsu_mem_w1_off;
                        state_q           <= S_MEM_RD;
                    end else begin
                        // Atomic architectural publication
                        pc_q          <= next_pc;
                        flags_q       <= next_flags;
                        link_q        <= next_link;
                        link_valid_q  <= next_link_valid;
                        bundles_q     <= bundles_q + 64'd1;
                        mem_rd_done_q <= 1'b0;

                        if (dec_commit) begin
                            commits_q           <= commits_q + 64'd1;
                            shadow_pc_q         <= next_pc;
                            shadow_flags_q      <= next_flags;
                            shadow_link_q       <= next_link;
                            shadow_link_valid_q <= next_link_valid;
                        end

                        if (lsu_st_valid && lsu_st_split) begin
                            // Word 0 enqueued this cycle; enqueue word 1 next cycle
                            st_hi_commit_q   <= dec_commit;
                            st_hi_is_guest_q <= lsu_is_guest;
                            st_hi_off_q      <= lsu_st_w1_off;
                            st_hi_data_q     <= lsu_st_w1_data;
                            st_hi_strb_q     <= lsu_st_w1_strb;
                            state_q          <= S_ST_HI;
                        end else if (dec_commit &&
                                     ((gsb_count != '0) || (lsu_st_valid && !direct_commit_store))) begin
                            state_q <= S_DRAIN;
                        end else begin
                            state_q <= S_FETCH;
                        end
                    end
                end

                S_MEM_RD: begin
                    if ((mem_rd_is_rom_q && rom_rd_rvalid_i) ||
                        (!mem_rd_is_rom_q && dmem_rd_rvalid_i)) begin
                        if (!mem_rd_phase_hi_q) begin
                            mem_lo_word_q <= mem_rd_merged;
                            if (mem_rd_split_q) begin
                                mem_rd_phase_hi_q <= 1'b1;
                            end else begin
                                mem_rd_done_q <= 1'b1;
                                state_q       <= S_EXEC;
                            end
                        end else begin
                            mem_hi_word_q     <= mem_rd_merged[23:0];
                            mem_rd_phase_hi_q <= 1'b0;
                            mem_rd_done_q     <= 1'b1;
                            state_q           <= S_EXEC;
                        end
                    end
                end

                S_ST_HI: begin
                    // Word 1 of split store enqueued into GSB this cycle
                    state_q <= st_hi_commit_q ? S_DRAIN : S_FETCH;
                end

                S_DRAIN: begin
                    if (!gsb_drain_valid || (gsb_drain_last && dmem_wr_ready_i)) begin
                        state_q <= S_FETCH;
                    end
                end

                S_HALT: begin
                end

                default: state_q <= S_HALT;
            endcase
        end
    end

    // Outputs
    assign halted_o     = (state_q == S_HALT);
    assign stop_code_o  = stop_code_q;
    assign pc_o         = pc_q;
    assign bundles_o    = bundles_q;
    assign commits_o    = commits_q;
    assign cycles_o     = cycles_q;
    assign pending_o    = {{(32 - GSB_CNT_W){1'b0}}, gsb_count};
    assign flags_o      = flags_q;
    assign link_o       = link_q;
    assign link_valid_o = link_valid_q;

endmodule
