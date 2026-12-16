// SPDX-License-Identifier: GPL-3.0-or-later
// Stage-3 Pipelined Synthesizable Transmeta Crusoe TM5 Native VLIW Processor Core.
//
// Microarchitecture:
//   - 2-stage overlapped IF + EX pipeline (1.00 bundle/cycle peak throughput)
//   - 256-entry Branch Target Buffer + 2-bit predictor + 64/128-bit length cache
//   - 1-entry IF->EX skid buffer (zero-bubble streaming on 1-cycle BRAM/L1I hits,
//     clean stall/drop support for multi-cycle L1I misses)
//   - 4 parallel execution units: ALU0, ALU1, LSU, BRU (Stage-1 TM5T + Stage-2 RV32GC CMS)
//   - 64x32 shadowed integer register file with 1-cycle parallel commit & rollback
//   - Non-blocking 3-pointer byte-lane Gated Store Buffer (GSB):
//       * Zero stall cycles on commit (committed tail drains to L1D/RAM in background)
//       * Exact 1-cycle hardware rollback preserving prior committed stores
//       * Oldest-to-newest per-byte forwarding across committed + speculative zones
//   - Clean ready/valid memory ports ready for BRAM L1 caches & AXI4 FPGA wrappers.

module tm5_core
    import tm5_pkg::*;
#(
    parameter int GSB_DEPTH         = 64,
    parameter int BTB_ENTRIES       = 256,
    parameter bit STRICT_INIT_CHECK = 1'b1,
    parameter int SHADOW_COUNT      = 62
) (
    input  logic        clk_i,
    input  logic        rst_ni,

    // Control & configuration (latched on start_i)
    input  logic        start_i,
    input  logic        rollback_i,
    input  logic        rollback_halt_i,
    input  logic        cfg_stage2_en_i,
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

    // Pipelined 128-bit Instruction Memory / L1I port (byte offset from code_start_i)
    output logic         imem_req_o,
    output logic [31:0]  imem_off_o,
    input  logic         imem_req_ready_i,
    input  logic         imem_rvalid_i,
    input  logic [127:0] imem_rdata_i,

    // ROM read port (32-bit aligned byte offset from rom_base_i)
    output logic        rom_rd_req_o,
    output logic [31:0] rom_rd_off_o,
    input  logic        rom_rd_rvalid_i,
    input  logic [31:0] rom_rd_rdata_i,

    // Data RAM / Guest DRAM read port (word-aligned offset)
    output logic        dmem_rd_req_o,
    output logic        dmem_rd_is_guest_o,
    output logic [31:0] dmem_rd_off_o,
    input  logic        dmem_rd_rvalid_i,
    input  logic [31:0] dmem_rd_rdata_i,

    // Committed Data RAM / Guest DRAM write port (non-blocking background drain)
    output logic        dmem_wr_valid_o,
    output logic        dmem_wr_is_guest_o,
    output logic [31:0] dmem_wr_off_o,
    output logic [31:0] dmem_wr_data_o,
    output logic [3:0]  dmem_wr_strb_o,
    input  logic        dmem_wr_ready_i,

    // Stage-2 ISA I/O 8-bit port write strobe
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

    typedef enum logic [1:0] {
        P_IDLE,
        P_RUN,
        P_FLUSH_DRAIN,
        P_HALT
    } pipe_state_e;

    localparam int GSB_CNT_W = $clog2(GSB_DEPTH + 1);

    pipe_state_e pstate_q;
    tm5_stop_e   stop_code_q;

    // Configuration registers
    logic        cfg_stage2_q;
    logic [31:0] stop_pc_q;
    logic [63:0] budget_q;
    logic [31:0] code_start_q, code_end_q;
    logic [31:0] rom_base_q, rom_len_q;
    logic [31:0] ram_base_q, ram_len_q;
    logic [31:0] guest_len_q;

    // Architectural committed/working state (as of EX boundary)
    logic [31:0] pc_q;
    logic [4:0]  flags_q;
    logic [31:0] link_q;
    logic        link_valid_q;

    // Shadow architectural checkpoint state (1-cycle rollback)
    logic [31:0] shadow_pc_q;
    logic [4:0]  shadow_flags_q;
    logic [31:0] shadow_link_q;
    logic        shadow_link_valid_q;

    // Performance counters
    logic [63:0] bundles_q;
    logic [63:0] commits_q;
    logic [63:0] cycles_q;

    // -------------------------------------------------------------------------
    // IF stage & 1-entry IF->EX skid buffer
    // -------------------------------------------------------------------------
    logic        if_active_q;       // IF is allowed to issue fetches
    logic [31:0] if_pc_q;           // Next fetch PC to issue
    logic        if_inflight_q;     // One imem request currently in flight
    logic        if_drop_q;         // In-flight response belongs to a flushed path
    logic [31:0] if_req_pc_q;       // PC of in-flight request
    logic [31:0] if_req_pred_pc_q;  // Predicted next PC of in-flight request

    // Skid buffer (holds 1 fetched bundle or fault token if EX is stalled)
    logic        skid_valid_q;
    logic [31:0] skid_pc_q;
    logic [31:0] skid_pred_pc_q;
    logic [31:0] skid_w0_q, skid_w1_q, skid_w2_q, skid_w3_q;
    tm5_stop_e   skid_fault_q;

    // EX stage pipeline register
    logic        ex_valid_q;
    logic [31:0] ex_pc_q;
    logic [31:0] ex_pred_pc_q;
    logic [31:0] ex_w0_q, ex_w1_q, ex_w2_q, ex_w3_q;
    tm5_stop_e   ex_fetch_fault_q;

    // EX sub-state for multi-cycle loads and unaligned split stores
    logic        ex_mem_busy_q;
    logic        ex_mem_done_q;
    logic        ex_mem_is_rom_q;
    logic        ex_mem_is_guest_q;
    logic        ex_mem_split_q;
    logic        ex_mem_phase_hi_q;
    logic [31:0] ex_mem_w0_off_q;
    logic [31:0] ex_mem_w1_off_q;
    logic [31:0] ex_mem_lo_q;
    logic [31:0] ex_mem_hi_q;

    logic        ex_st_hi_q;
    logic        ex_st_hi_commit_q;
    logic        ex_st_hi_is_guest_q;
    logic [31:0] ex_st_hi_off_q;
    logic [31:0] ex_st_hi_data_q;
    logic [3:0]  ex_st_hi_strb_q;

    // -------------------------------------------------------------------------
    // Branch Target Buffer (BTB)
    // -------------------------------------------------------------------------
    logic        btb_hit_unused;
    logic        btb_pred_taken_unused;
    logic [31:0] btb_pred_pc;
    logic        retire_bundle;
    logic        dec_is_128;
    logic        dec_bru_en;
    logic [31:0] fallthrough_pc;
    logic [31:0] next_pc;

    tm5_btb #(.ENTRIES(BTB_ENTRIES)) u_btb (
        .clk_i           (clk_i),
        .rst_ni          (rst_ni),
        .flush_i         (start_i),
        .pc_i            (if_pc_q),
        .hit_o           (btb_hit_unused),
        .pred_taken_o    (btb_pred_taken_unused),
        .pred_pc_o       (btb_pred_pc),
        .upd_valid_i     (retire_bundle),
        .upd_pc_i        (ex_pc_q),
        .upd_is_128_i    (dec_is_128),
        .upd_is_branch_i (dec_bru_en),
        .upd_taken_i     (dec_bru_en && (next_pc != fallthrough_pc)),
        .upd_target_i    (next_pc)
    );

    // -------------------------------------------------------------------------
    // Bundle Decoder & Execution Units (operating on EX latch)
    // -------------------------------------------------------------------------
    logic [1:0]  dec_form;
    logic        dec_commit;
    logic        dec_has_literal;
    logic [31:0] dec_literal;
    logic        dec_alu0_en, dec_alu1_en, dec_lsu_en;
    logic [31:0] dec_alu0_word, dec_alu1_word, dec_lsu_word, dec_bru_word;

    tm5_decode u_decode (
        .word0_i       (ex_w0_q),
        .word1_i       (ex_w1_q),
        .word2_i       (ex_w2_q),
        .word3_i       (ex_w3_q),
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

    // Register File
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

    logic        rf_commit;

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

    // -------------------------------------------------------------------------
    // Stage-4 Sony CMS CSRs, Local/Cfg/Scratch, Tag Table & 80-bit x87 FPU
    // -------------------------------------------------------------------------
    logic [1:0]  csr_rd_bank, csr_wr_bank;
    logic [5:0]  csr_rd_idx, csr_wr_idx;
    logic [31:0] csr_rd_val, csr_wr_val;
    logic        csr_wr_en, sahf_en, csr33_set_en, csr33_clr_en;
    logic [7:0]  sahf_val, csr33_mask;
    logic        disp_wr_en, disp_valid;
    logic [31:0] disp_wr_val, disp_pc;
    logic        tag_hit_unused, tag_pc_valid, tag_wr_en, tag_inv_en, tag_inv_all;
    logic [31:0] tag_val, tag_pc, tag_wr_val;
    logic        bru_from_wr;

    logic [1:0]  lsu_loc_rd_bank, lsu_loc_wr_bank;
    logic [7:0]  lsu_loc_rd_idx, lsu_loc_wr_idx;
    logic [31:0] csr_loc_rd_val, csr_loc_rd_val_hi;
    logic        lsu_loc_wr_en, lsu_loc_wr_hi_en;
    logic [31:0] lsu_loc_wr_val, lsu_loc_wr_hi_val;
    logic [3:0]  lsu_loc_wr_be;

    logic        fpu_is_op, fpu_needs_stall, fpu_busy, fpu_done;
    logic        ex_start_fpu, fpu_wait;
    logic [4:0]  lsu_fp_ridx, lsu_fp_widx;
    logic [79:0] fpu_lsu_rdata, lsu_fp_wdata;
    logic [15:0] fpu_ctrl, lsu_fp_ctrl_wdata;
    logic [31:0] fpu_stat, lsu_fp_stat_wdata;
    logic        lsu_fp_we, lsu_fp_ctrl_we, lsu_fp_stat_we, lsu_fp_stat_hi_only;
    logic [2:0]  lsu_fp_wmode;

    tm5_csr #(.TAG_ENTRIES(64)) u_csr (
        .clk_i           (clk_i),
        .rst_ni          (rst_ni),
        .clear_i         (start_i),
        .cycles_i        (cycles_q),
        .commit_i        (rf_commit),
        .rollback_i      (rollback_i),
        .csr_rd_bank_i   (csr_rd_bank),
        .csr_rd_idx_i    (csr_rd_idx),
        .csr_rd_val_o    (csr_rd_val),
        .csr_wr_en_i     (retire_bundle && csr_wr_en),
        .csr_wr_bank_i   (csr_wr_bank),
        .csr_wr_idx_i    (csr_wr_idx),
        .csr_wr_val_i    (csr_wr_val),
        .sahf_en_i       (retire_bundle && sahf_en),
        .sahf_val_i      (sahf_val),
        .csr33_set_en_i  (retire_bundle && csr33_set_en),
        .csr33_clr_en_i  (retire_bundle && csr33_clr_en),
        .csr33_mask_i    (csr33_mask),
        .from_wr_en_i    (retire_bundle && bru_from_wr),
        .from_wr_val_i   (ex_pc_q),
        .disp_wr_en_i    (retire_bundle && disp_wr_en),
        .disp_wr_val_i   (disp_wr_val),
        .disp_pc_o       (disp_pc),
        .disp_valid_o    (disp_valid),
        .tag_hit_o       (tag_hit_unused),
        .tag_val_o       (tag_val),
        .tag_pc_valid_o  (tag_pc_valid),
        .tag_pc_o        (tag_pc),
        .tag_wr_en_i     (retire_bundle && tag_wr_en),
        .tag_wr_val_i    (tag_wr_val),
        .tag_inv_en_i    (retire_bundle && tag_inv_en),
        .tag_inv_all_i   (tag_inv_all),
        .loc_rd_bank_i   (lsu_loc_rd_bank),
        .loc_rd_idx_i    (lsu_loc_rd_idx),
        .loc_rd_val_o    (csr_loc_rd_val),
        .loc_rd_val_hi_o (csr_loc_rd_val_hi),
        .loc_wr_en_i     (retire_bundle && lsu_loc_wr_en),
        .loc_wr_bank_i   (lsu_loc_wr_bank),
        .loc_wr_idx_i    (lsu_loc_wr_idx),
        .loc_wr_val_i    (lsu_loc_wr_val),
        .loc_wr_be_i     (lsu_loc_wr_be),
        .loc_wr_hi_en_i  (lsu_loc_wr_hi_en),
        .loc_wr_hi_val_i (lsu_loc_wr_hi_val)
    );

    tm5_fpu u_fpu (
        .clk_i              (clk_i),
        .rst_ni             (rst_ni),
        .clear_i            (start_i),
        .commit_i           (rf_commit),
        .rollback_i         (rollback_i),
        .alu1_en_i          (dec_alu1_en),
        .cfg_en_i           (cfg_stage2_q),
        .alu1_word_i        (dec_alu1_word),
        .alu1_is_fpu_o      (fpu_is_op),
        .alu1_needs_stall_o (fpu_needs_stall),
        .fpu_start_i        (ex_start_fpu),
        .fpu_busy_o         (fpu_busy),
        .fpu_done_o         (fpu_done),
        .retire_i           (retire_bundle),
        .lsu_fp_ridx_i      (lsu_fp_ridx),
        .lsu_fp_rdata_o     (fpu_lsu_rdata),
        .lsu_fp_we_i        (lsu_fp_we),
        .lsu_fp_widx_i      (lsu_fp_widx),
        .lsu_fp_wmode_i     (lsu_fp_wmode),
        .lsu_fp_wdata_i     (lsu_fp_wdata),
        .fp_ctrl_o          (fpu_ctrl),
        .fp_stat_o          (fpu_stat),
        .lsu_ctrl_we_i      (lsu_fp_ctrl_we),
        .lsu_ctrl_wdata_i   (lsu_fp_ctrl_wdata),
        .lsu_stat_we_i      (lsu_fp_stat_we),
        .lsu_stat_hi_only_i (lsu_fp_stat_hi_only),
        .lsu_stat_wdata_i   (lsu_fp_stat_wdata)
    );

    // Unused CSR outputs from ALU0 (SLOT1=0 never drives them)
    /* verilator lint_off UNUSEDSIGNAL */
    logic [1:0]  alu0_csr_rb_u, alu0_csr_wb_u;
    logic [5:0]  alu0_csr_ri_u, alu0_csr_wi_u;
    logic [31:0] alu0_csr_wv_u, alu0_disp_wv_u, alu0_tag_wv_u;
    logic        alu0_csr_we_u, alu0_sahf_e_u, alu0_c33s_u, alu0_c33c_u, alu0_disp_e_u, alu0_tag_we_u, alu0_tag_ie_u, alu0_tag_ia_u;
    logic [7:0]  alu0_sahf_v_u, alu0_c33m_u;
    /* verilator lint_on UNUSEDSIGNAL */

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
        .fpu_claimed_i   (1'b0),
        .csr_rd_bank_o   (alu0_csr_rb_u),
        .csr_rd_idx_o    (alu0_csr_ri_u),
        .csr_rd_val_i    (32'd0),
        .csr_wr_en_o     (alu0_csr_we_u),
        .csr_wr_bank_o   (alu0_csr_wb_u),
        .csr_wr_idx_o    (alu0_csr_wi_u),
        .csr_wr_val_o    (alu0_csr_wv_u),
        .sahf_en_o       (alu0_sahf_e_u),
        .sahf_val_o      (alu0_sahf_v_u),
        .csr33_set_en_o  (alu0_c33s_u),
        .csr33_clr_en_o  (alu0_c33c_u),
        .csr33_mask_o    (alu0_c33m_u),
        .disp_wr_en_o    (alu0_disp_e_u),
        .disp_wr_val_o   (alu0_disp_wv_u),
        .tag_val_i       (32'd0),
        .tag_pc_valid_i  (1'b0),
        .tag_pc_i        (32'd0),
        .tag_wr_en_o     (alu0_tag_we_u),
        .tag_wr_val_o    (alu0_tag_wv_u),
        .tag_inv_en_o    (alu0_tag_ie_u),
        .tag_inv_all_o   (alu0_tag_ia_u),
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
        .fpu_claimed_i   (fpu_is_op),
        .csr_rd_bank_o   (csr_rd_bank),
        .csr_rd_idx_o    (csr_rd_idx),
        .csr_rd_val_i    (csr_rd_val),
        .csr_wr_en_o     (csr_wr_en),
        .csr_wr_bank_o   (csr_wr_bank),
        .csr_wr_idx_o    (csr_wr_idx),
        .csr_wr_val_o    (csr_wr_val),
        .sahf_en_o       (sahf_en),
        .sahf_val_o      (sahf_val),
        .csr33_set_en_o  (csr33_set_en),
        .csr33_clr_en_o  (csr33_clr_en),
        .csr33_mask_o    (csr33_mask),
        .disp_wr_en_o    (disp_wr_en),
        .disp_wr_val_o   (disp_wr_val),
        .tag_val_i       (tag_val),
        .tag_pc_valid_i  (tag_pc_valid),
        .tag_pc_i        (tag_pc),
        .tag_wr_en_o     (tag_wr_en),
        .tag_wr_val_o    (tag_wr_val),
        .tag_inv_en_o    (tag_inv_en),
        .tag_inv_all_o   (tag_inv_all),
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

    // -------------------------------------------------------------------------
    // Non-blocking 3-pointer Gated Store Buffer (GSB) & LSU
    // -------------------------------------------------------------------------
    logic                 gsb_enq_valid;
    logic                 gsb_enq_is_guest;
    logic [31:0]          gsb_enq_off;
    logic [31:0]          gsb_enq_data;
    logic [3:0]           gsb_enq_strb;
    logic                 gsb_commit;
    logic                 gsb_fwd_is_guest;
    logic [31:0]          gsb_fwd_off;
    logic [3:0]           gsb_fwd_be;
    logic [31:0]          gsb_fwd_data;
    logic                 gsb_enq_matches;
    logic                 gsb_drain_pop;
    logic                 gsb_drain_valid;
    logic                 gsb_drain_is_guest;
    logic [31:0]          gsb_drain_off;
    logic [31:0]          gsb_drain_data;
    logic [3:0]           gsb_drain_strb;
    logic [GSB_CNT_W-1:0] gsb_spec_count;
    logic                 gsb_spec_full;
    logic                 gsb_spec_near_full;
    logic                 gsb_buf_full;
    logic                 gsb_buf_near_full;
    logic                 gsb_drain_empty;

    logic        lsu_is_rom_load, lsu_is_ram_load, lsu_is_guest, lsu_is_split_ld, lsu_needs_mem_rd;
    logic [31:0] lsu_mem_w0_off, lsu_mem_w1_off;
    logic [3:0]  lsu_ld_be0;
    logic        lsu_st_valid, lsu_st_split;
    logic [31:0] lsu_st_w0_off, lsu_st_w0_data, lsu_st_w1_off, lsu_st_w1_data;
    logic [3:0]  lsu_st_w0_strb, lsu_st_w1_strb;
    logic        lsu_io_wr_valid;
    logic [15:0] lsu_io_wr_port;
    logic [7:0]  lsu_io_wr_data;

    assign gsb_fwd_is_guest = ex_mem_busy_q ? ex_mem_is_guest_q : lsu_is_guest;
    assign gsb_fwd_off      = ex_mem_busy_q
                            ? (ex_mem_phase_hi_q ? ex_mem_w1_off_q : ex_mem_w0_off_q)
                            : lsu_mem_w0_off;

    tm5_gsb #(.DEPTH(GSB_DEPTH)) u_gsb (
        .clk_i            (clk_i),
        .rst_ni           (rst_ni),
        .clear_all_i      (start_i),
        .enq_valid_i      (gsb_enq_valid),
        .enq_is_guest_i   (gsb_enq_is_guest),
        .enq_off_i        (gsb_enq_off),
        .enq_data_i       (gsb_enq_data),
        .enq_strb_i       (gsb_enq_strb),
        .commit_i         (gsb_commit),
        .rollback_i       (rollback_i),
        .fwd_is_guest_i   (gsb_fwd_is_guest),
        .fwd_off_i        (gsb_fwd_off),
        .fwd_be_o         (gsb_fwd_be),
        .fwd_data_o       (gsb_fwd_data),
        .enq_matches_o    (gsb_enq_matches),
        .drain_pop_i      (gsb_drain_pop),
        .drain_valid_o    (gsb_drain_valid),
        .drain_is_guest_o (gsb_drain_is_guest),
        .drain_off_o      (gsb_drain_off),
        .drain_data_o     (gsb_drain_data),
        .drain_strb_o     (gsb_drain_strb),
        .spec_count_o     (gsb_spec_count),
        .spec_full_o      (gsb_spec_full),
        .spec_near_full_o (gsb_spec_near_full),
        .buf_full_o       (gsb_buf_full),
        .buf_near_full_o  (gsb_buf_near_full),
        .drain_empty_o    (gsb_drain_empty)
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
        .gsb_full_i        (gsb_spec_full),
        .gsb_near_full_i   (gsb_spec_near_full),
        .gsb_enq_matches_i (gsb_enq_matches),
        .mem_lo_word_i     (lsu_mem_lo_mux),
        .mem_hi_word_i     (lsu_mem_hi_mux),
        .loc_rd_bank_o     (lsu_loc_rd_bank),
        .loc_rd_idx_o      (lsu_loc_rd_idx),
        .loc_rd_val_i      (csr_loc_rd_val),
        .loc_rd_val_hi_i   (csr_loc_rd_val_hi),
        .loc_wr_en_o       (lsu_loc_wr_en),
        .loc_wr_bank_o     (lsu_loc_wr_bank),
        .loc_wr_idx_o      (lsu_loc_wr_idx),
        .loc_wr_val_o      (lsu_loc_wr_val),
        .loc_wr_be_o       (lsu_loc_wr_be),
        .loc_wr_hi_en_o    (lsu_loc_wr_hi_en),
        .loc_wr_hi_val_o   (lsu_loc_wr_hi_val),
        .fp_ridx_o         (lsu_fp_ridx),
        .fp_rdata_i        (fpu_lsu_rdata),
        .fp_ctrl_i         (fpu_ctrl),
        .fp_stat_i         (fpu_stat),
        .fp_we_o           (lsu_fp_we),
        .fp_widx_o         (lsu_fp_widx),
        .fp_wmode_o        (lsu_fp_wmode),
        .fp_wdata_o        (lsu_fp_wdata),
        .fp_ctrl_we_o      (lsu_fp_ctrl_we),
        .fp_ctrl_wdata_o   (lsu_fp_ctrl_wdata),
        .fp_stat_we_o      (lsu_fp_stat_we),
        .fp_stat_hi_only_o (lsu_fp_stat_hi_only),
        .fp_stat_wdata_o   (lsu_fp_stat_wdata),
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

    // Fallthrough PC & BRU
    logic [32:0] fallthrough_ext;
    logic        fallthrough_ovf;
    logic [31:0] bru_next_pc;

    assign fallthrough_ext = {1'b0, ex_pc_q} + (dec_is_128 ? 33'd16 : 33'd8);
    assign fallthrough_pc  = fallthrough_ext[31:0];
    assign fallthrough_ovf = fallthrough_ext[32];

    tm5_bru u_bru (
        .en_i             (dec_bru_en),
        .cfg_stage2_en_i  (cfg_stage2_q),
        .word_i           (dec_bru_word),
        .fallthrough_pc_i (fallthrough_pc),
        .flags_i          (flags_q),
        .link_val_i       (link_q),
        .link_valid_i     (link_valid_q),
        .disp_pc_i        (disp_pc),
        .disp_valid_i     (disp_valid),
        .next_pc_o        (bru_next_pc),
        .link_we_o        (bru_link_we),
        .link_wval_o      (bru_link_wval),
        .from_wr_o        (bru_from_wr),
        .fault_valid_o    (bru_fault_valid),
        .fault_code_o     (bru_fault_code)
    );

    // -------------------------------------------------------------------------
    // EX bundle fault checks, stall logic, and retire control
    // -------------------------------------------------------------------------
    logic      any_fault;
    tm5_stop_e exec_fault_code;

    logic alu_rd_collision, alu_flags_collision, unconsumed_lit_fault;
    logic lsu_rd_collision, link_collision;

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

    // EX active checks (in strict architectural order)
    logic ex_active;
    logic ex_hit_stop;
    logic ex_hit_budget;
    logic ex_has_fetch_fault;
    logic ex_gsb_backpressure;
    logic ex_start_mem_rd;
    logic ex_halt_now;
    tm5_stop_e ex_halt_code;
    logic ex_stall;
    logic ex_retire_hits_stop;
    logic ex_retire_hits_budget;
    logic ex_mispredict;
    logic ex_redirect;

    // Direct 1-cycle committed store bypass (when GSB is completely empty)
    logic direct_commit_store;

    always_comb begin
        ex_active          = (pstate_q == P_RUN) && ex_valid_q && !ex_st_hi_q;
        ex_hit_stop        = ex_active && (ex_pc_q == stop_pc_q);
        ex_hit_budget      = ex_active && !ex_hit_stop && (bundles_q >= budget_q);
        ex_has_fetch_fault = ex_active && !ex_hit_stop && !ex_hit_budget
                          && (ex_fetch_fault_q != STOP_NONE);

        // Stall if total GSB FIFO is full of draining committed stores (not speculative limit)
        ex_gsb_backpressure = ex_active && !ex_hit_stop && !ex_hit_budget
                           && !ex_has_fetch_fault && !any_fault && lsu_st_valid
                           && (lsu_st_split ? gsb_buf_near_full
                                            : (gsb_buf_full && !gsb_enq_matches));

        ex_start_mem_rd = ex_active && !ex_hit_stop && !ex_hit_budget && !ex_has_fetch_fault
                       && !any_fault && lsu_needs_mem_rd && !ex_mem_done_q && !ex_mem_busy_q;

        ex_start_fpu    = ex_active && !ex_hit_stop && !ex_hit_budget && !ex_has_fetch_fault
                       && !any_fault && fpu_needs_stall && !fpu_busy && !fpu_done;
        fpu_wait        = ex_start_fpu || fpu_busy;

        ex_halt_now  = ex_hit_stop || ex_hit_budget || ex_has_fetch_fault
                    || (ex_active && !ex_mem_busy_q && !fpu_busy && any_fault);
        ex_halt_code = ex_hit_stop        ? STOP_BOUNDARY
                     : ex_hit_budget      ? STOP_BUDGET
                     : ex_has_fetch_fault ? ex_fetch_fault_q
                     : exec_fault_code;

        retire_bundle = ex_active && !ex_halt_now
                     && ((!lsu_needs_mem_rd && !ex_mem_busy_q) || ex_mem_done_q || mem_rd_finishing)
                     && !fpu_wait && !ex_gsb_backpressure;

        ex_retire_hits_stop   = retire_bundle && ((next_pc == stop_pc_q) ||
                                (cfg_stage2_q && lsu_io_wr_valid && (lsu_io_wr_port == 16'h00F4)));
        ex_retire_hits_budget = retire_bundle && !ex_retire_hits_stop
                             && ((bundles_q + 64'd1) >= budget_q);
        ex_mispredict         = retire_bundle && !ex_retire_hits_stop && !ex_retire_hits_budget
                             && (next_pc != ex_pred_pc_q);

        // Stall EX intake while performing multi-cycle mem read, FPU op, split store hi-word, or GSB wait
        ex_stall = ex_st_hi_q || (ex_mem_busy_q && !mem_rd_finishing) || ex_start_mem_rd
                || fpu_wait || ex_gsb_backpressure;

        ex_redirect = ex_mispredict || ex_halt_now || ex_retire_hits_stop || ex_retire_hits_budget;

        rf_commit = retire_bundle && dec_commit;

        // Direct store bypass if GSB has zero committed AND zero speculative entries
        direct_commit_store = retire_bundle && dec_commit && gsb_drain_empty
                           && (gsb_spec_count == '0) && lsu_st_valid && !lsu_st_split
                           && dmem_wr_ready_i;

        // GSB enqueue & commit strobes
        if (ex_st_hi_q) begin
            gsb_enq_valid    = 1'b1;
            gsb_enq_is_guest = ex_st_hi_is_guest_q;
            gsb_enq_off      = ex_st_hi_off_q;
            gsb_enq_data     = ex_st_hi_data_q;
            gsb_enq_strb     = ex_st_hi_strb_q;
            gsb_commit       = ex_st_hi_commit_q;
        end else begin
            gsb_enq_valid    = retire_bundle && lsu_st_valid && !direct_commit_store;
            gsb_enq_is_guest = lsu_is_guest;
            gsb_enq_off      = lsu_st_w0_off;
            gsb_enq_data     = lsu_st_w0_data;
            gsb_enq_strb     = lsu_st_w0_strb;
            gsb_commit       = retire_bundle && dec_commit && !(lsu_st_valid && lsu_st_split);
        end

        // Background committed drain runs EVERY cycle in P_RUN and P_FLUSH_DRAIN!
        // Note: on direct_commit_store, GSB is empty so gsb_drain_valid == 0 (zero conflict).
        gsb_drain_pop = gsb_drain_valid && dmem_wr_ready_i
                     && ((pstate_q == P_RUN) || (pstate_q == P_FLUSH_DRAIN));

        if (direct_commit_store) begin
            dmem_wr_valid_o    = 1'b1;
            dmem_wr_is_guest_o = lsu_is_guest;
            dmem_wr_off_o      = lsu_st_w0_off;
            dmem_wr_data_o     = lsu_st_w0_data;
            dmem_wr_strb_o     = lsu_st_w0_strb;
        end else if (gsb_drain_valid && ((pstate_q == P_RUN) || (pstate_q == P_FLUSH_DRAIN))) begin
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

        // Synchronous ROM / RAM read ports (single-pulse per word, zero extra cycle)
        rom_rd_req_o       = ex_start_mem_rd && lsu_is_rom_load;
        rom_rd_off_o       = lsu_mem_w0_off;
        if (ex_start_mem_rd && !lsu_is_rom_load) begin
            dmem_rd_req_o      = 1'b1;
            dmem_rd_is_guest_o = lsu_is_guest;
            dmem_rd_off_o      = lsu_mem_w0_off;
        end else if (ex_mem_busy_q && !ex_mem_is_rom_q && !ex_mem_phase_hi_q &&
                     ex_mem_split_q && dmem_rd_rvalid_i) begin
            // Immediately launch word 1 on the same cycle word 0 arrives
            dmem_rd_req_o      = 1'b1;
            dmem_rd_is_guest_o = ex_mem_is_guest_q;
            dmem_rd_off_o      = ex_mem_w1_off_q;
        end else begin
            dmem_rd_req_o      = 1'b0;
            dmem_rd_is_guest_o = 1'b0;
            dmem_rd_off_o      = 32'd0;
        end

        // ISA I/O port write strobe
        io_wr_valid_o = retire_bundle && lsu_io_wr_valid;
        io_wr_port_o  = lsu_io_wr_port;
        io_wr_data_o  = lsu_io_wr_data;
    end

    // Merge synchronous RAM read response with GSB per-byte forwarding
    logic        mem_rd_rvalid_now;
    logic        mem_rd_finishing;
    logic [31:0] mem_rd_merged;
    logic [31:0] lsu_mem_lo_mux;
    logic [31:0] lsu_mem_hi_mux;

    assign mem_rd_rvalid_now = ex_mem_busy_q && (ex_mem_is_rom_q ? rom_rd_rvalid_i : dmem_rd_rvalid_i);
    assign mem_rd_finishing  = mem_rd_rvalid_now && (!ex_mem_split_q || ex_mem_phase_hi_q);

    always_comb begin
        for (int b = 0; b < 4; b++) begin
            if (!ex_mem_is_rom_q && gsb_fwd_be[b]) begin
                mem_rd_merged[b*8 +: 8] = gsb_fwd_data[b*8 +: 8];
            end else begin
                mem_rd_merged[b*8 +: 8] = ex_mem_is_rom_q
                                        ? rom_rd_rdata_i[b*8 +: 8]
                                        : dmem_rd_rdata_i[b*8 +: 8];
            end
        end
        lsu_mem_lo_mux = (mem_rd_rvalid_now && !ex_mem_phase_hi_q) ? mem_rd_merged : ex_mem_lo_q;
        lsu_mem_hi_mux = (mem_rd_rvalid_now &&  ex_mem_phase_hi_q) ? mem_rd_merged : ex_mem_hi_q;
    end

    // -------------------------------------------------------------------------
    // IF stage request generation
    // -------------------------------------------------------------------------
    logic if_pc_unaligned;
    logic if_pc_unmapped;
    logic if_pc_is_stop;
    logic if_resp_arriving;
    logic if_can_issue_next;
    logic if_issue_imem;
    logic if_issue_fault_token;
    tm5_stop_e if_token_fault;
    tm5_stop_e imem_resp_fault;

    always_comb begin
        if_pc_is_stop   = (if_pc_q == stop_pc_q);
        if_pc_unaligned = (if_pc_q[2:0] != 3'b000);
        if_pc_unmapped  = (if_pc_q < code_start_q) || ({1'b0, if_pc_q} + 33'd8 > {1'b0, code_end_q});

        if_resp_arriving = if_inflight_q && imem_rvalid_i;

        // Check 128-bit bundle truncation on arriving response
        imem_resp_fault = ((imem_rdata_i[62:61] == 2'd0) &&
                           ({1'b0, if_req_pc_q} + 33'd16 > {1'b0, code_end_q}))
                        ? STOP_UNMAPPED : STOP_NONE;

        // Can IF launch a new fetch or token on this cycle?
        // Never issue while EX is stalled (an in-flight response may occupy skid_q).
        if_can_issue_next = (pstate_q == P_RUN) && if_active_q && !ex_redirect && !ex_stall
                         && (!if_inflight_q || if_resp_arriving)
                         && (!skid_valid_q || !ex_valid_q || retire_bundle);

        if_issue_fault_token = if_can_issue_next && !(if_resp_arriving && !if_drop_q)
                            && (if_pc_is_stop || if_pc_unaligned || if_pc_unmapped);
        if_token_fault       = if_pc_is_stop   ? STOP_NONE
                             : if_pc_unaligned ? STOP_PC_ALIGNMENT
                             : STOP_UNMAPPED;

        if_issue_imem = if_can_issue_next && !(if_pc_is_stop || if_pc_unaligned || if_pc_unmapped);

        imem_req_o = if_issue_imem;
        imem_off_o = if_pc_q - code_start_q;
    end

    // Unused combinational signals silenced for clean -Wall lint
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_signals;
    assign unused_signals = |{dec_form, btb_hit_unused, btb_pred_taken_unused,
                              lsu_is_ram_load, lsu_ld_be0, tag_hit_unused,
                              alu0_link_we_unused, alu0_link_wval_unused,
                              alu1_lit_consumed_unused};
    /* verilator lint_on UNUSEDSIGNAL */

    // -------------------------------------------------------------------------
    // Main Sequential Pipeline Update
    // -------------------------------------------------------------------------
    always_ff @(posedge clk_i) begin
        if (!rst_ni) begin
            pstate_q            <= P_IDLE;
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
            if_active_q         <= 1'b0;
            if_pc_q             <= 32'd0;
            if_inflight_q       <= 1'b0;
            if_drop_q           <= 1'b0;
            if_req_pc_q         <= 32'd0;
            if_req_pred_pc_q    <= 32'd0;
            skid_valid_q        <= 1'b0;
            skid_pc_q           <= 32'd0;
            skid_pred_pc_q      <= 32'd0;
            skid_w0_q           <= 32'd0;
            skid_w1_q           <= 32'd0;
            skid_w2_q           <= 32'd0;
            skid_w3_q           <= 32'd0;
            skid_fault_q        <= STOP_NONE;
            ex_valid_q          <= 1'b0;
            ex_pc_q             <= 32'd0;
            ex_pred_pc_q        <= 32'd0;
            ex_w0_q             <= 32'd0;
            ex_w1_q             <= 32'd0;
            ex_w2_q             <= 32'd0;
            ex_w3_q             <= 32'd0;
            ex_fetch_fault_q    <= STOP_NONE;
            ex_mem_busy_q       <= 1'b0;
            ex_mem_done_q       <= 1'b0;
            ex_mem_is_rom_q     <= 1'b0;
            ex_mem_is_guest_q   <= 1'b0;
            ex_mem_split_q      <= 1'b0;
            ex_mem_phase_hi_q   <= 1'b0;
            ex_mem_w0_off_q     <= 32'd0;
            ex_mem_w1_off_q     <= 32'd0;
            ex_mem_lo_q         <= 32'd0;
            ex_mem_hi_q         <= 32'd0;
            ex_st_hi_q          <= 1'b0;
            ex_st_hi_commit_q   <= 1'b0;
            ex_st_hi_is_guest_q <= 1'b0;
            ex_st_hi_off_q      <= 32'd0;
            ex_st_hi_data_q     <= 32'd0;
            ex_st_hi_strb_q     <= 4'b0000;
        end else if (start_i) begin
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

            if_pc_q             <= entry_pc_i;
            if_inflight_q       <= 1'b0;
            if_drop_q           <= 1'b0;
            skid_valid_q        <= 1'b0;
            ex_valid_q          <= 1'b0;
            ex_mem_busy_q       <= 1'b0;
            ex_mem_done_q       <= 1'b0;
            ex_mem_phase_hi_q   <= 1'b0;
            ex_st_hi_q          <= 1'b0;

            if (entry_pc_i == stop_pc_i) begin
                stop_code_q <= STOP_BOUNDARY;
                if_active_q <= 1'b0;
                pstate_q    <= P_HALT;
            end else if (budget_i == 64'd0) begin
                stop_code_q <= STOP_BUDGET;
                if_active_q <= 1'b0;
                pstate_q    <= P_HALT;
            end else begin
                stop_code_q <= STOP_NONE;
                if_active_q <= 1'b1;
                pstate_q    <= P_RUN;
            end
        end else if (rollback_i) begin
            // 1-cycle hardware rollback to last commit checkpoint
            pc_q              <= shadow_pc_q;
            flags_q           <= shadow_flags_q;
            link_q            <= shadow_link_q;
            link_valid_q      <= shadow_link_valid_q;
            stop_code_q       <= STOP_NONE;
            if_pc_q           <= shadow_pc_q;
            if_drop_q         <= if_inflight_q && !imem_rvalid_i;
            if_inflight_q     <= if_inflight_q && !imem_rvalid_i;
            skid_valid_q      <= 1'b0;
            ex_valid_q        <= 1'b0;
            ex_mem_busy_q     <= 1'b0;
            ex_mem_done_q     <= 1'b0;
            ex_mem_phase_hi_q <= 1'b0;
            ex_st_hi_q        <= 1'b0;
            if_active_q       <= !rollback_halt_i;
            pstate_q          <= rollback_halt_i ? P_HALT : P_RUN;
        end else begin
            if (pstate_q == P_RUN || pstate_q == P_FLUSH_DRAIN) begin
                cycles_q <= cycles_q + 64'd1;
            end

            unique case (pstate_q)
                P_IDLE, P_HALT: begin
                end

                P_FLUSH_DRAIN: begin
                    // Finish any pending split-store word 1 enqueue and drain background GSB
                    if (ex_st_hi_q) begin
                        ex_st_hi_q <= 1'b0;
                    end
                    if (if_inflight_q && imem_rvalid_i) begin
                        if_inflight_q <= 1'b0;
                        if_drop_q     <= 1'b0;
                    end
                    if (!ex_st_hi_q && gsb_drain_empty && !(if_inflight_q && !imem_rvalid_i)) begin
                        pstate_q <= P_HALT;
                    end
                end

                P_RUN: begin
                    // ---------------------------------------------------------
                    // 1. EX sub-state: multi-cycle ROM/RAM load & split store
                    // ---------------------------------------------------------
                    if (ex_st_hi_q) begin
                        ex_st_hi_q <= 1'b0;
                        if (ex_pc_q == stop_pc_q) begin
                            // Handled below on normal retire path
                        end
                    end

                    if (ex_start_mem_rd) begin
                        ex_mem_busy_q     <= 1'b1;
                        ex_mem_is_rom_q   <= lsu_is_rom_load;
                        ex_mem_is_guest_q <= lsu_is_guest;
                        ex_mem_split_q    <= lsu_is_split_ld;
                        ex_mem_phase_hi_q <= 1'b0;
                        ex_mem_w0_off_q   <= lsu_mem_w0_off;
                        ex_mem_w1_off_q   <= lsu_mem_w1_off;
                    end else if (ex_mem_busy_q) begin
                        if ((ex_mem_is_rom_q && rom_rd_rvalid_i) ||
                            (!ex_mem_is_rom_q && dmem_rd_rvalid_i)) begin
                            if (!ex_mem_phase_hi_q) begin
                                ex_mem_lo_q <= mem_rd_merged;
                                if (ex_mem_split_q) begin
                                    ex_mem_phase_hi_q <= 1'b1;
                                end else begin
                                    ex_mem_busy_q <= 1'b0;
                                    ex_mem_done_q <= !retire_bundle;
                                end
                            end else begin
                                ex_mem_hi_q       <= mem_rd_merged;
                                ex_mem_phase_hi_q <= 1'b0;
                                ex_mem_busy_q     <= 1'b0;
                                ex_mem_done_q     <= !retire_bundle;
                            end
                        end
                    end

                    // ---------------------------------------------------------
                    // 2. EX retirement / halt / mispredict redirect
                    // ---------------------------------------------------------
                    if (ex_halt_now) begin
                        pc_q          <= ex_pc_q;
                        stop_code_q   <= ex_halt_code;
                        if_active_q   <= 1'b0;
                        if_drop_q     <= if_inflight_q && !imem_rvalid_i;
                        if_inflight_q <= if_inflight_q && !imem_rvalid_i;
                        skid_valid_q  <= 1'b0;
                        ex_valid_q    <= 1'b0;
                        ex_mem_done_q <= 1'b0;
                        pstate_q      <= (gsb_drain_empty && !(if_inflight_q && !imem_rvalid_i))
                                       ? P_HALT : P_FLUSH_DRAIN;
                    end else if (retire_bundle) begin
                        pc_q          <= next_pc;
                        flags_q       <= next_flags;
                        link_q        <= next_link;
                        link_valid_q  <= next_link_valid;
                        bundles_q     <= bundles_q + 64'd1;
                        ex_mem_done_q <= 1'b0;

                        if (dec_commit) begin
                            commits_q           <= commits_q + 64'd1;
                            shadow_pc_q         <= next_pc;
                            shadow_flags_q      <= next_flags;
                            shadow_link_q       <= next_link;
                            shadow_link_valid_q <= next_link_valid;
                        end

                        if (lsu_st_valid && lsu_st_split) begin
                            ex_st_hi_q          <= 1'b1;
                            ex_st_hi_commit_q   <= dec_commit;
                            ex_st_hi_is_guest_q <= lsu_is_guest;
                            ex_st_hi_off_q      <= lsu_st_w1_off;
                            ex_st_hi_data_q     <= lsu_st_w1_data;
                            ex_st_hi_strb_q     <= lsu_st_w1_strb;
                        end

                        if (ex_retire_hits_stop || ex_retire_hits_budget) begin
                            stop_code_q   <= ex_retire_hits_stop ? STOP_BOUNDARY : STOP_BUDGET;
                            if_active_q   <= 1'b0;
                            if_drop_q     <= if_inflight_q && !imem_rvalid_i;
                            if_inflight_q <= if_inflight_q && !imem_rvalid_i;
                            skid_valid_q  <= 1'b0;
                            ex_valid_q    <= 1'b0;
                            if (!(lsu_st_valid && lsu_st_split)) begin
                                logic any_new_drain;
                                any_new_drain = dec_commit && ((gsb_spec_count != '0) ||
                                                (lsu_st_valid && !direct_commit_store));
                                pstate_q <= (gsb_drain_empty && !any_new_drain &&
                                             !(if_inflight_q && !imem_rvalid_i))
                                          ? P_HALT : P_FLUSH_DRAIN;
                            end else begin
                                // Split store will finish enqueuing word 1 on next cycle, then drain
                                pstate_q <= P_FLUSH_DRAIN;
                            end
                        end else if (ex_mispredict) begin
                            // Flush wrong-path IF & skid, redirect IF to actual next_pc
                            if_pc_q       <= next_pc;
                            if_active_q   <= 1'b1;
                            if_drop_q     <= if_inflight_q && !imem_rvalid_i;
                            if_inflight_q <= if_inflight_q && !imem_rvalid_i;
                            skid_valid_q  <= 1'b0;
                            ex_valid_q    <= 1'b0;
                        end
                    end

                    // ---------------------------------------------------------
                    // 3. Normal IF -> Skid -> EX advancement (when not redirecting)
                    // ---------------------------------------------------------
                    if (!ex_redirect) begin
                        logic        resp_good;
                        logic        ex_can_take;
                        logic        in_tok_valid;
                        logic [31:0] in_tok_pc, in_tok_pred;
                        logic [31:0] in_tok_w0, in_tok_w1, in_tok_w2, in_tok_w3;
                        tm5_stop_e   in_tok_fault;

                        resp_good = if_resp_arriving && !if_drop_q;

                        // Token arriving into pipeline this cycle (either imem response or IF fault token)
                        in_tok_valid = 1'b0;
                        in_tok_pc    = 32'd0;
                        in_tok_pred  = 32'd0;
                        in_tok_w0    = 32'd0;
                        in_tok_w1    = 32'd0;
                        in_tok_w2    = 32'd0;
                        in_tok_w3    = 32'd0;
                        in_tok_fault = STOP_NONE;

                        if (resp_good) begin
                            in_tok_valid = 1'b1;
                            in_tok_pc    = if_req_pc_q;
                            in_tok_pred  = if_req_pred_pc_q;
                            in_tok_w0    = imem_rdata_i[31:0];
                            in_tok_w1    = imem_rdata_i[63:32];
                            in_tok_w2    = imem_rdata_i[95:64];
                            in_tok_w3    = imem_rdata_i[127:96];
                            in_tok_fault = imem_resp_fault;
                        end else if (if_issue_fault_token) begin
                            in_tok_valid = 1'b1;
                            in_tok_pc    = if_pc_q;
                            in_tok_pred  = if_pc_q;
                            in_tok_fault = if_token_fault;
                        end

                        // EX can accept a new bundle if currently empty OR retiring right now (and not stalling)
                        ex_can_take = !ex_stall && (!ex_valid_q || retire_bundle);

                        if (ex_can_take) begin
                            if (skid_valid_q) begin
                                ex_valid_q       <= 1'b1;
                                ex_pc_q          <= skid_pc_q;
                                ex_pred_pc_q     <= skid_pred_pc_q;
                                ex_w0_q          <= skid_w0_q;
                                ex_w1_q          <= skid_w1_q;
                                ex_w2_q          <= skid_w2_q;
                                ex_w3_q          <= skid_w3_q;
                                ex_fetch_fault_q <= skid_fault_q;
                                // Simultaneously refill skid if a new token arrived
                                skid_valid_q     <= in_tok_valid;
                                if (in_tok_valid) begin
                                    skid_pc_q      <= in_tok_pc;
                                    skid_pred_pc_q <= in_tok_pred;
                                    skid_w0_q      <= in_tok_w0;
                                    skid_w1_q      <= in_tok_w1;
                                    skid_w2_q      <= in_tok_w2;
                                    skid_w3_q      <= in_tok_w3;
                                    skid_fault_q   <= in_tok_fault;
                                end
                            end else if (in_tok_valid) begin
                                ex_valid_q       <= 1'b1;
                                ex_pc_q          <= in_tok_pc;
                                ex_pred_pc_q     <= in_tok_pred;
                                ex_w0_q          <= in_tok_w0;
                                ex_w1_q          <= in_tok_w1;
                                ex_w2_q          <= in_tok_w2;
                                ex_w3_q          <= in_tok_w3;
                                ex_fetch_fault_q <= in_tok_fault;
                            end else begin
                                ex_valid_q <= 1'b0;
                            end
                        end else if (in_tok_valid) begin
                            // EX is stalled: park arriving token in skid buffer
                            skid_valid_q   <= 1'b1;
                            skid_pc_q      <= in_tok_pc;
                            skid_pred_pc_q <= in_tok_pred;
                            skid_w0_q      <= in_tok_w0;
                            skid_w1_q      <= in_tok_w1;
                            skid_w2_q      <= in_tok_w2;
                            skid_w3_q      <= in_tok_w3;
                            skid_fault_q   <= in_tok_fault;
                        end

                        // Update IF in-flight tracking & issue next fetch
                        if (if_resp_arriving && if_drop_q) begin
                            // Dropped response cleared; IF can fetch fresh on next cycle
                            if_inflight_q <= 1'b0;
                            if_drop_q     <= 1'b0;
                        end else if (if_issue_imem && imem_req_ready_i) begin
                            if_inflight_q    <= 1'b1;
                            if_drop_q        <= 1'b0;
                            if_req_pc_q      <= if_pc_q;
                            if_req_pred_pc_q <= btb_pred_pc;
                            if_pc_q          <= btb_pred_pc;
                        end else if (if_issue_fault_token) begin
                            // Pause speculative IF after queuing a stop/fault token
                            if_inflight_q <= 1'b0;
                            if_drop_q     <= 1'b0;
                            if_active_q   <= 1'b0;
                        end else if (if_resp_arriving) begin
                            if_inflight_q <= 1'b0;
                            if_drop_q     <= 1'b0;
                        end
                    end
                end

                default: pstate_q <= P_HALT;
            endcase
        end
    end

    // Outputs
    assign halted_o     = (pstate_q == P_HALT);
    assign stop_code_o  = stop_code_q;
    assign pc_o         = pc_q;
    assign bundles_o    = bundles_q;
    assign commits_o    = commits_q;
    assign cycles_o     = cycles_q;
    assign pending_o    = {{(32 - GSB_CNT_W){1'b0}}, gsb_spec_count};
    assign flags_o      = flags_q;
    assign link_o       = link_q;
    assign link_valid_o = link_valid_q;

endmodule
