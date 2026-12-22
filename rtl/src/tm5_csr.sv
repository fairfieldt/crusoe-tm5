// SPDX-License-Identifier: GPL-3.0-or-later
// Transmeta Crusoe TM5 Sony CMS Control/Status Registers (CSRs),
// 256x32 Local/Cfg/Scratch Memories, and 64-Entry Hardware Translation-Tag Cache.
//
// Models the full Sony VAIO CMS 4.3.0#7 CSR architecture (`qemu/target/tm5/sony.c.inc`):
//   - Primary CSR bank `csr[0..63]`    (0x460 RDCSR, 0x468 WRCSR, 0x46b WRCSRI, 0x4af SAHF)
//     * csr[0]      = x86 EFLAGS (shadowed for 1-cycle rollback)
//     * csr[1]      = saved TM5 flags
//     * csr[8]      = %pci_status (reset 0x0000_400A, bit 3 ready for off-core I/O)
//     * csr[16..23] = x86 segment selectors (shadowed)
//     * csr[24..31] = x86 segment limits (shadowed)
//     * csr[33]     = x86 mode / interrupt shadow / CS.D / SS.B (shadowed; 0x57b set/clr)
//     * csr[35]     = translation-tag lookup/write key
//     * csr[58]     = %link (managed in tm5_core)
//     * csr[59]     = %from (unshadowed; updated by from-branches or WRCSR 59)
//   - Extended CSR bank `ext[0..63]`   (0x4e0 RDEXT, 0x4e8 WREXT, 0x4eb WREXTI)
//     * ext[16..23] = x86 segment attributes (shadowed)
//     * ext[49]     = s49 mode/IRQ status (reset 0x0000_0003)
//     * ext[62..63] = live 64-bit hardware cycle counter (+ writable base offset)
//   - Special CSR bank `spec[0..63]`   (0x560 RDSPEC, 0x568 WRSPEC, 0x56b/0x57b)
//   - Extra CSR bank `extra[0..63]`    (0x5e0 RDEXTRA, 0x5e8 WREXTRA, 0x5eb)
//     * extra[55]   = mode (reset 0x0000_1FFD)
//   - Indirect dispatch target `dispatch_pc` (0x5f8 x=58 -> BRU 0x0040_0000)
//   - 64-entry hardware Translation-Tag Cache (0x4b0 lookup -> val+link, 0x4b8 write, 0x578 inv)
//   - 256x32 Local (`local[0..255]`, with 0x84/0x85 shadowed), Cfg (`cfg[0..255]`),
//     and Scratch (`scratch[0..255]`) scratchpads for LSU & GPR<->FPU transfers.

module tm5_csr #(
    parameter int TAG_ENTRIES = 64
) (
    input  logic        clk_i,
    input  logic        rst_ni,
    input  logic        clear_i,          // reset CSR state on start_i
    input  logic [63:0] cycles_i,         // live free-running core cycle counter

    // Atomic commit / 1-cycle hardware rollback
    input  logic        commit_i,
    input  logic        rollback_i,

    // ALU1 CSR read port (combinational)
    input  logic [1:0]  csr_rd_bank_i,    // 0=csr, 1=ext, 2=spec, 3=extra
    input  logic [5:0]  csr_rd_idx_i,
    output logic [31:0] csr_rd_val_o,

    // ALU1 CSR write port (applied on bundle retire)
    input  logic        csr_wr_en_i,
    input  logic [1:0]  csr_wr_bank_i,
    input  logic [5:0]  csr_wr_idx_i,
    input  logic [31:0] csr_wr_val_i,

    // Special parallel updates from ALU1 / BRU
    input  logic        sahf_en_i,        // 0x4af: csr[0] = (csr[0] & ~0xD5) | (val & 0xD5)
    input  logic [7:0]  sahf_val_i,
    input  logic        csr33_set_en_i,   // 0x57b x=33: csr[33] |= mask
    input  logic        csr33_clr_en_i,   // 0x57b x=34 / 0x450: csr[33] &= ~mask
    input  logic [7:0]  csr33_mask_i,
    input  logic        from_wr_en_i,     // BRU from-branch sets csr[59] = pc
    input  logic [31:0] from_wr_val_i,

    // Dispatch target CSR (0x5f8 x=58 -> BRU 0x0040_0000)
    input  logic        disp_wr_en_i,
    input  logic [31:0] disp_wr_val_i,
    output logic [31:0] disp_pc_o,
    output logic        disp_valid_o,

    // Hardware Translation-Tag Cache (0x4b0 lookup, 0x4b8 write, 0x578 x=38 inv)
    output logic        tag_hit_o,
    output logic [31:0] tag_val_o,
    output logic        tag_pc_valid_o,
    output logic [31:0] tag_pc_o,
    input  logic        tag_wr_en_i,
    input  logic [31:0] tag_wr_val_i,
    input  logic        tag_inv_en_i,
    input  logic        tag_inv_all_i,    // 1=clear entire table, 0=clear csr[35] entry

    // LSU Local / Cfg / Scratch scratchpad interface (combinational read, sync write)
    input  logic [1:0]  loc_rd_bank_i,    // 0=local, 1=cfg, 2=scratch
    input  logic [7:0]  loc_rd_idx_i,
    output logic [31:0] loc_rd_val_o,
    output logic [31:0] loc_rd_val_hi_o,  // local[(idx+1) & 0xFF] for 64-bit FP loads
    input  logic        loc_wr_en_i,
    input  logic [1:0]  loc_wr_bank_i,    // 0=local, 1=cfg, 2=scratch
    input  logic [7:0]  loc_wr_idx_i,
    input  logic [31:0] loc_wr_val_i,
    input  logic [3:0]  loc_wr_be_i,      // byte enables for partial writes
    input  logic        loc_wr_hi_en_i,   // write second word (idx+1) for 64-bit FP stores
    input  logic [31:0] loc_wr_hi_val_i
);

    localparam int TAG_IDX_W = $clog2(TAG_ENTRIES);

    // -------------------------------------------------------------------------
    // Primary, Extended, Special, Extra CSR Banks (4 x 64 x 32b)
    // -------------------------------------------------------------------------
    logic [31:0] csr_q   [0:63];
    logic [31:0] ext_q   [0:63];
    logic [31:0] spec_q  [0:63];
    logic [31:0] extra_q [0:63];

    // Shadow copies for 1-cycle commit/rollback of architectural x86 state
    logic [31:0] sh_eflags_q;             // csr[0]
    logic [31:0] sh_csr33_q;              // csr[33]
    logic [31:0] sh_seg_sel_q  [0:7];     // csr[16..23]
    logic [31:0] sh_seg_lim_q  [0:7];     // csr[24..31]
    logic [31:0] sh_seg_attr_q [0:7];     // ext[16..23]
    logic [31:0] sh_loc84_q, sh_loc85_q;  // local[0x84..0x85]
    logic        sh_dirty_q;

    // Writable offset for 64-bit clock counter read via ext[62..63]
    logic [63:0] clk_off_q;

    // Indirect dispatch CSR
    logic [31:0] disp_pc_q;
    logic        disp_valid_q;

    // -------------------------------------------------------------------------
    // 64-entry Hardware Translation-Tag Cache (paired val + pc per 31-bit key)
    // -------------------------------------------------------------------------
    logic [TAG_ENTRIES-1:0] tag_vld_q;
    logic [TAG_ENTRIES-1:0] tag_pc_vld_q;
    logic [30:0]            tag_key_q [0:TAG_ENTRIES-1];
    logic [31:0]            tag_val_q [0:TAG_ENTRIES-1];
    logic [31:0]            tag_pc_q  [0:TAG_ENTRIES-1];

    // -------------------------------------------------------------------------
    // 256 x 32-bit Local, Cfg, and Scratch memories
    // -------------------------------------------------------------------------
    logic [31:0] local_q   [0:255];
    logic [31:0] cfg_q     [0:255];
    logic [31:0] scratch_q [0:255];

    // -------------------------------------------------------------------------
    // Combinational Read Logic
    // -------------------------------------------------------------------------
    logic [63:0] live_clock;
    logic [31:0] csr33_composed;
    logic [31:0] key35;
    logic [TAG_IDX_W-1:0] tag_idx;
    logic [7:0]  loc_rd_idx_p1;
    logic [7:0]  loc_wr_idx_p1;

    always_comb begin
        live_clock = cycles_i + clk_off_q;

        // Compose dynamic x86 mode bits into csr[33] (matching sony.c.inc:1277-1293)
        csr33_composed = csr_q[33];
        begin
            logic pm_segs;
            pm_segs = local_q[8'h23][0] && !csr_q[0][17];
            csr33_composed[1] = pm_segs;
            csr33_composed[20] = local_q[8'h23][0] ? ext_q[17][14] : 1'b0; // CS.D
            csr33_composed[23] = local_q[8'h23][0] ? ext_q[18][14] : 1'b0; // SS.B
            if (!local_q[8'h23][0]) begin
                csr33_composed[31:30] = 2'b00;
            end
        end

        unique case (csr_rd_bank_i)
            2'd0: begin // csr[0..63]
                if (csr_rd_idx_i == 6'd33) begin
                    csr_rd_val_o = csr33_composed;
                end else if (csr_rd_idx_i == 6'd8) begin
                    csr_rd_val_o = csr_q[8] | {4'd0, cfg_q[8'h3B][25], 27'd0};
                end else begin
                    csr_rd_val_o = csr_q[csr_rd_idx_i];
                end
            end
            2'd1: begin // ext[0..63]
                if (csr_rd_idx_i == 6'd62) begin
                    csr_rd_val_o = live_clock[31:0];
                end else if (csr_rd_idx_i == 6'd63) begin
                    csr_rd_val_o = live_clock[63:32];
                end else begin
                    csr_rd_val_o = ext_q[csr_rd_idx_i];
                end
            end
            2'd2: begin // spec[0..63]
                csr_rd_val_o = spec_q[csr_rd_idx_i];
            end
            2'd3: begin // extra[0..63]
                csr_rd_val_o = extra_q[csr_rd_idx_i];
            end
        endcase

        disp_pc_o    = disp_pc_q;
        disp_valid_o = disp_valid_q;

        // Translation-tag lookup indexed by hash of csr[35][30:0]
        key35   = csr_q[35];
        tag_idx = key35[TAG_IDX_W-1:0] ^ key35[2*TAG_IDX_W-1:TAG_IDX_W];
        tag_hit_o      = tag_vld_q[tag_idx] && (tag_key_q[tag_idx] == key35[30:0]);
        tag_val_o      = tag_hit_o ? tag_val_q[tag_idx] : 32'd0;
        tag_pc_valid_o = tag_hit_o && tag_pc_vld_q[tag_idx];
        tag_pc_o       = tag_pc_valid_o ? tag_pc_q[tag_idx] : 32'd0;

        // Local / Cfg / Scratch read
        loc_rd_idx_p1 = loc_rd_idx_i + 8'd1;
        loc_wr_idx_p1 = loc_wr_idx_i + 8'd1;
        unique case (loc_rd_bank_i)
            2'd0: begin
                loc_rd_val_o    = local_q[loc_rd_idx_i];
                loc_rd_val_hi_o = local_q[loc_rd_idx_p1];
            end
            2'd1: begin
                loc_rd_val_o    = cfg_q[loc_rd_idx_i];
                loc_rd_val_hi_o = cfg_q[loc_rd_idx_p1];
            end
            default: begin
                loc_rd_val_o    = scratch_q[loc_rd_idx_i];
                loc_rd_val_hi_o = scratch_q[loc_rd_idx_p1];
            end
        endcase
    end

    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_csr;
    assign unused_csr = |{disp_wr_val_i[2:0]};
    /* verilator lint_on UNUSEDSIGNAL */

    // -------------------------------------------------------------------------
    // Sequential Update, Commit, and 1-Cycle Hardware Rollback
    // -------------------------------------------------------------------------
    always_ff @(posedge clk_i) begin
        if (!rst_ni || clear_i) begin
            for (int i = 0; i < 64; i++) begin
                csr_q[i]   <= (i == 8) ? 32'h0000_400A : 32'd0;
                ext_q[i]   <= (i == 49) ? 32'h0000_0003 : 32'd0;
                spec_q[i]  <= 32'd0;
                extra_q[i] <= (i == 55) ? 32'h0000_1FFD : 32'd0;
            end
            sh_eflags_q <= 32'd0;
            sh_csr33_q  <= 32'd0;
            for (int i = 0; i < 8; i++) begin
                sh_seg_sel_q[i]  <= 32'd0;
                sh_seg_lim_q[i]  <= 32'd0;
                sh_seg_attr_q[i] <= 32'd0;
            end
            sh_loc84_q   <= 32'd0;
            sh_loc85_q   <= 32'd0;
            sh_dirty_q   <= 1'b0;
            clk_off_q    <= 64'd0;
            disp_pc_q    <= 32'd0;
            disp_valid_q <= 1'b0;
            tag_vld_q    <= '0;
            tag_pc_vld_q <= '0;
            for (int i = 0; i < 256; i++) begin
                local_q[i]   <= 32'd0;
                cfg_q[i]     <= 32'd0;
                scratch_q[i] <= 32'd0;
            end
        end else if (rollback_i) begin
            // 1-cycle rollback of shadowed x86 architectural CSRs & local[0x84..0x85]
            if (sh_dirty_q) begin
                csr_q[0]  <= sh_eflags_q;
                csr_q[33] <= sh_csr33_q;
                for (int i = 0; i < 8; i++) begin
                    csr_q[16 + i] <= sh_seg_sel_q[i];
                    csr_q[24 + i] <= sh_seg_lim_q[i];
                    ext_q[16 + i] <= sh_seg_attr_q[i];
                end
                local_q[8'h84] <= sh_loc84_q;
                local_q[8'h85] <= sh_loc85_q;
                sh_dirty_q     <= 1'b0;
            end
        end else begin
            // Compute post-write values for shadowed slots so commit_i snapshots them atomically
            logic [31:0] nxt_eflags, nxt_csr33, nxt_loc84, nxt_loc85;
            logic        sh_wr_now;
            nxt_eflags = csr_q[0];
            nxt_csr33  = csr_q[33];
            nxt_loc84  = local_q[8'h84];
            nxt_loc85  = local_q[8'h85];
            sh_wr_now  = sahf_en_i || csr33_set_en_i || csr33_clr_en_i
                       || (csr_wr_en_i && (csr_wr_bank_i == 2'd0) &&
                           ((csr_wr_idx_i == 6'd0) || (csr_wr_idx_i == 6'd33) ||
                            ((csr_wr_idx_i >= 6'd16) && (csr_wr_idx_i <= 6'd31))))
                       || (csr_wr_en_i && (csr_wr_bank_i == 2'd1) &&
                           (csr_wr_idx_i >= 6'd16) && (csr_wr_idx_i <= 6'd23))
                       || (loc_wr_en_i && (loc_wr_bank_i == 2'd0) &&
                           ((loc_wr_idx_i == 8'h84) || (loc_wr_idx_i == 8'h85) ||
                            (loc_wr_hi_en_i && ((loc_wr_idx_p1 == 8'h84) || (loc_wr_idx_p1 == 8'h85)))));

            // Standard CSR bank write
            if (csr_wr_en_i) begin
                unique case (csr_wr_bank_i)
                    2'd0: begin
                        csr_q[csr_wr_idx_i] <= csr_wr_val_i;
                        if (csr_wr_idx_i == 6'd0)  nxt_eflags = csr_wr_val_i;
                        if (csr_wr_idx_i == 6'd33) nxt_csr33  = csr_wr_val_i;
                    end
                    2'd1: begin
                        ext_q[csr_wr_idx_i] <= csr_wr_val_i;
                        if (csr_wr_idx_i == 6'd62) begin
                            clk_off_q[31:0] <= csr_wr_val_i - cycles_i[31:0];
                        end else if (csr_wr_idx_i == 6'd63) begin
                            clk_off_q[63:32] <= csr_wr_val_i - cycles_i[63:32];
                        end
                    end
                    2'd2: spec_q[csr_wr_idx_i]  <= csr_wr_val_i;
                    2'd3: extra_q[csr_wr_idx_i] <= csr_wr_val_i;
                endcase
            end

            // Parallel SAHF update to csr[0]
            if (sahf_en_i) begin
                nxt_eflags = (nxt_eflags & ~32'h0000_00D5) | {24'd0, (sahf_val_i & 8'hD5)};
                csr_q[0]  <= nxt_eflags;
            end

            // Parallel csr[33] bit-set / bit-clear (0x57b x=33/34, 0x450)
            if (csr33_set_en_i) begin
                nxt_csr33  = nxt_csr33 | {24'd0, csr33_mask_i};
                csr_q[33] <= nxt_csr33;
            end else if (csr33_clr_en_i) begin
                nxt_csr33  = nxt_csr33 & ~{24'd0, csr33_mask_i};
                csr_q[33] <= nxt_csr33;
            end

            // BRU from-branch updates csr[59] (%from)
            if (from_wr_en_i) begin
                csr_q[59] <= from_wr_val_i;
            end

            // Dispatch target CSR
            if (disp_wr_en_i) begin
                disp_pc_q    <= {disp_wr_val_i[31:3], 3'b000};
                disp_valid_q <= 1'b1;
            end

            // Translation-Tag Cache writes & invalidations
            if (tag_inv_en_i) begin
                if (tag_inv_all_i) begin
                    tag_vld_q    <= '0;
                    tag_pc_vld_q <= '0;
                end else if (tag_vld_q[tag_idx] && (tag_key_q[tag_idx] == key35[30:0])) begin
                    tag_vld_q[tag_idx]    <= 1'b0;
                    tag_pc_vld_q[tag_idx] <= 1'b0;
                end
            end else if (tag_wr_en_i) begin
                if (!key35[31]) begin
                    // Tag value write (key bit 31 == 0)
                    if (tag_wr_val_i == 32'd0) begin
                        tag_vld_q[tag_idx]    <= 1'b0;
                        tag_pc_vld_q[tag_idx] <= 1'b0;
                    end else begin
                        tag_vld_q[tag_idx] <= 1'b1;
                        tag_key_q[tag_idx] <= key35[30:0];
                        tag_val_q[tag_idx] <= tag_wr_val_i;
                        if (!(tag_vld_q[tag_idx] && (tag_key_q[tag_idx] == key35[30:0]))) begin
                            tag_pc_vld_q[tag_idx] <= 1'b0;
                        end
                    end
                end else begin
                    // Paired translated-PC write (key bit 31 == 1)
                    tag_key_q[tag_idx]    <= key35[30:0];
                    tag_pc_q[tag_idx]     <= tag_wr_val_i;
                    tag_pc_vld_q[tag_idx] <= (tag_wr_val_i != 32'd0);
                end
            end

            // Local / Cfg / Scratch scratchpad write (with byte enables + optional 64-bit high word)
            if (loc_wr_en_i) begin
                logic [31:0] cur_w, merged_w;
                unique case (loc_wr_bank_i)
                    2'd0: cur_w = local_q[loc_wr_idx_i];
                    2'd1: cur_w = cfg_q[loc_wr_idx_i];
                    default: cur_w = scratch_q[loc_wr_idx_i];
                endcase
                for (int b = 0; b < 4; b++) begin
                    merged_w[b*8 +: 8] = loc_wr_be_i[b] ? loc_wr_val_i[b*8 +: 8] : cur_w[b*8 +: 8];
                end
                unique case (loc_wr_bank_i)
                    2'd0: begin
                        local_q[loc_wr_idx_i] <= merged_w;
                        if (loc_wr_idx_i == 8'h84) nxt_loc84 = merged_w;
                        if (loc_wr_idx_i == 8'h85) nxt_loc85 = merged_w;
                        if (loc_wr_hi_en_i) begin
                            local_q[loc_wr_idx_p1] <= loc_wr_hi_val_i;
                            if (loc_wr_idx_p1 == 8'h84) nxt_loc84 = loc_wr_hi_val_i;
                            if (loc_wr_idx_p1 == 8'h85) nxt_loc85 = loc_wr_hi_val_i;
                        end
                    end
                    2'd1: cfg_q[loc_wr_idx_i]     <= merged_w;
                    default: scratch_q[loc_wr_idx_i] <= merged_w;
                endcase
            end

            // Atomic commit snapshot (clock-enabled via sh_dirty_q | sh_wr_now)
            if (commit_i) begin
                if (sh_dirty_q || sh_wr_now) begin
                    sh_eflags_q <= nxt_eflags;
                    sh_csr33_q  <= nxt_csr33;
                    for (int i = 0; i < 8; i++) begin
                        sh_seg_sel_q[i] <= (csr_wr_en_i && (csr_wr_bank_i == 2'd0) &&
                                            (csr_wr_idx_i == (6'd16 + 6'(i))))
                                         ? csr_wr_val_i : csr_q[16 + i];
                        sh_seg_lim_q[i] <= (csr_wr_en_i && (csr_wr_bank_i == 2'd0) &&
                                            (csr_wr_idx_i == (6'd24 + 6'(i))))
                                         ? csr_wr_val_i : csr_q[24 + i];
                        sh_seg_attr_q[i] <= (csr_wr_en_i && (csr_wr_bank_i == 2'd1) &&
                                             (csr_wr_idx_i == (6'd16 + 6'(i))))
                                          ? csr_wr_val_i : ext_q[16 + i];
                    end
                    sh_loc84_q <= nxt_loc84;
                    sh_loc85_q <= nxt_loc85;
                    sh_dirty_q <= 1'b0;
                end
            end else if (sh_wr_now) begin
                sh_dirty_q <= 1'b1;
            end
        end
    end

endmodule
