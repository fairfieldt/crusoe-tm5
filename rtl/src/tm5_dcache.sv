// SPDX-License-Identifier: GPL-3.0-or-later
// Synthesizable 2-Way Set-Associative Write-Back / Write-Allocate BRAM L1 Data Cache.
//
// Caches all three TM5 data spaces in a unified tag space (`{space[1:0], tag}`):
//   - space 2'd0: CMS RAM
//   - space 2'd1: Guest DRAM
//   - space 2'd2: Flash / ROM (read-only; never dirtied)
//
// Default geometry: 256 sets x 2 ways x 32 B = 16 KiB (4 BRAM36 tiles on UltraScale+;
// set SETS=1024 for 64 KiB = 16 BRAM36).
//   - Read hit:   1-cycle synchronous BRAM lookup
//   - Write hit:  1-cycle in-place byte-lane update, ZERO AXI traffic (sets dirty bit)
//   - Read/Write miss:
//       1) If victim way is valid && dirty: 8-beat 32-bit AXI4 INCR writeback burst
//       2) 8-beat 32-bit AXI4 INCR line refill (merging write bytes on write-allocate)
//   - Clean/Writeback flush (`wb_flush_start_i`): sweeps all sets/ways on halt or
//     software request, writing back every dirty 32-byte line to DDR4 so host/PS
//     always sees 100% coherent memory.

module tm5_dcache #(
    parameter int SETS = 256   // 256 sets x 2 ways x 32B = 16 KiB (1024 = 64 KiB)
) (
    input  logic        clk_i,
    input  logic        rst_ni,
    input  logic        flush_i,          // invalidate all lines (1-cycle on start/reset)
    input  logic        wb_flush_start_i, // start dirty-line writeback sweep to DDR4
    output logic        wb_flush_done_o,  // 1-cycle pulse when sweep completes

    // Unified core data read port (single-pulse req_i -> waits for rvalid_o)
    input  logic        rd_req_i,
    input  logic [1:0]  rd_space_i,       // 0=CMS RAM, 1=Guest RAM, 2=ROM
    input  logic [31:0] rd_off_i,         // word-aligned offset
    output logic        rd_rvalid_o,
    output logic [1:0]  rd_rspace_o,
    output logic [31:0] rd_rdata_o,

    // Core committed write port (from non-blocking GSB drain)
    input  logic        wr_valid_i,
    input  logic [1:0]  wr_space_i,       // 0=CMS RAM, 1=Guest RAM
    input  logic [31:0] wr_off_i,         // word-aligned offset
    input  logic [31:0] wr_data_i,
    input  logic [3:0]  wr_strb_i,
    output logic        wr_ready_o,

    // External 8-beat 32-bit AXI4 burst read interface
    output logic        mem_rd_req_o,
    output logic [1:0]  mem_rd_space_o,
    output logic [31:0] mem_rd_addr_o,    // 32-byte aligned offset
    input  logic        mem_rd_gnt_i,
    input  logic        mem_rd_rvalid_i,
    input  logic [31:0] mem_rd_rdata_i,
    input  logic        mem_rd_rlast_i,

    // External 8-beat 32-bit AXI4 burst writeback interface
    output logic        mem_wr_req_o,
    output logic [1:0]  mem_wr_space_o,
    output logic [31:0] mem_wr_addr_o,    // 32-byte aligned offset
    input  logic        mem_wr_gnt_i,
    output logic        mem_wr_wvalid_o,
    output logic [31:0] mem_wr_wdata_o,
    output logic        mem_wr_wlast_o,
    input  logic        mem_wr_wready_i,
    input  logic        mem_wr_done_i,

    // Performance counters
    output logic [31:0] hits_o,
    output logic [31:0] misses_o
);

    localparam int IDX_W         = $clog2(SETS);
    localparam int TAG_HI_W      = 32 - 5 - IDX_W;
    localparam int TAG_W         = 2 + TAG_HI_W;  // {space[1:0], off[31 : 5+IDX_W]}
    localparam int WORDS_PER_WAY = SETS * 8;
    localparam int WIDX_W        = $clog2(WORDS_PER_WAY);

    typedef enum logic [2:0] {
        DC_IDLE,
        DC_CHECK,
        DC_WB_REQ,
        DC_WB_DATA,
        DC_WB_RESP,
        DC_FILL_REQ,
        DC_FILL_DATA,
        DC_FLUSH_SCAN
    } dc_state_e;

    dc_state_e state_q;

    // 2-way cache metadata (FFs + LUTRAM)
    logic [SETS-1:0]  valid0_q, valid1_q;
    logic [SETS-1:0]  dirty0_q, dirty1_q;
    logic [SETS-1:0]  plru_q;              // 0 => way 0 is LRU victim, 1 => way 1 is LRU victim
    logic [TAG_W-1:0] tag_mem0 [0:SETS-1];
    logic [TAG_W-1:0] tag_mem1 [0:SETS-1];

    // 2-way data BRAMs (2 BRAM36 per way for 16 KiB)
    logic [31:0]      data_mem0 [0:WORDS_PER_WAY-1];
    logic [31:0]      data_mem1 [0:WORDS_PER_WAY-1];

    // Pending read latch (captures single-pulse rd_req_i arriving during write-miss refill)
    logic             rd_pend_q;
    logic [1:0]       rd_pend_space_q;
    logic [31:0]      rd_pend_off_q;

    // Active lookup / miss state
    logic             req_is_wr_q;
    logic [1:0]       req_space_q;
    logic [31:0]      req_off_q;
    logic [31:0]      req_wdata_q;
    logic [3:0]       req_wstrb_q;
    logic [31:0]      rd_w0_q, rd_w1_q;
    logic [TAG_W-1:0] rd_tag0_q, rd_tag1_q;
    logic             rd_v0_q, rd_v1_q;

    // Refill / writeback tracking
    logic             fill_way_q;
    logic [2:0]       fill_beat_q;
    logic [31:0]      fill_ret_word_q;
    logic [1:0]       fill_ret_space_q;
    logic             fill_done_q;

    logic             wb_for_flush_q;
    logic             wb_way_q;
    logic [IDX_W-1:0] wb_set_q;
    logic [1:0]       wb_space_q;
    logic [31:0]      wb_addr_q;
    logic [2:0]       wb_beat_q;
    logic [31:0]      wb_rdata_q;

    logic [IDX_W-1:0] scan_set_q;
    logic             wb_flush_done_q;

    // Counters
    logic [31:0]      hits_q, misses_q;

    // Combinational decode
    logic              eff_rd_req;
    logic [1:0]        eff_rd_space;
    logic [31:0]       eff_rd_off;
    logic [IDX_W-1:0]  eff_rd_idx, req_idx, wr_idx;
    logic [WIDX_W-1:0] eff_rd_widx, wr_widx;
    logic [TAG_W-1:0]  req_tag, wr_tag;
    logic              rd_hit0, rd_hit1, rd_hit;
    logic              wr_hit0, wr_hit1, wr_hit;
    logic              can_accept_wr;

    always_comb begin
        eff_rd_req   = rd_pend_q || rd_req_i;
        eff_rd_space = rd_pend_q ? rd_pend_space_q : rd_space_i;
        eff_rd_off   = rd_pend_q ? rd_pend_off_q   : rd_off_i;

        eff_rd_idx   = eff_rd_off[5 + IDX_W - 1 : 5];
        eff_rd_widx  = eff_rd_off[2 + WIDX_W - 1 : 2];

        req_idx      = req_off_q[5 + IDX_W - 1 : 5];
        req_tag      = {req_space_q, req_off_q[31 : 5 + IDX_W]};

        wr_idx       = wr_off_i[5 + IDX_W - 1 : 5];
        wr_widx      = wr_off_i[2 + WIDX_W - 1 : 2];
        wr_tag       = {wr_space_i, wr_off_i[31 : 5 + IDX_W]};

        rd_hit0 = rd_v0_q && (rd_tag0_q == req_tag);
        rd_hit1 = rd_v1_q && (rd_tag1_q == req_tag);
        rd_hit  = rd_hit0 || rd_hit1;

        wr_hit0 = valid0_q[wr_idx] && (tag_mem0[wr_idx] == wr_tag);
        wr_hit1 = valid1_q[wr_idx] && (tag_mem1[wr_idx] == wr_tag);
        wr_hit  = wr_hit0 || wr_hit1;

        // Accept a committed store in DC_IDLE whenever no read or flush sweep is pending
        can_accept_wr = (state_q == DC_IDLE) && !eff_rd_req && !wb_flush_start_i;
        wr_ready_o    = can_accept_wr;

        // Core read response
        rd_rvalid_o = ((state_q == DC_CHECK) && rd_hit) || fill_done_q;
        rd_rspace_o = fill_done_q ? fill_ret_space_q : req_space_q;
        rd_rdata_o  = fill_done_q ? fill_ret_word_q  : (rd_hit0 ? rd_w0_q : rd_w1_q);

        // External AXI4 burst read port
        mem_rd_req_o   = (state_q == DC_FILL_REQ);
        mem_rd_space_o = req_space_q;
        mem_rd_addr_o  = {req_off_q[31:5], 5'b00000};

        // External AXI4 burst writeback port
        mem_wr_req_o    = (state_q == DC_WB_REQ);
        mem_wr_space_o  = wb_space_q;
        mem_wr_addr_o   = wb_addr_q;
        mem_wr_wvalid_o = (state_q == DC_WB_DATA);
        mem_wr_wdata_o  = wb_rdata_q;
        mem_wr_wlast_o  = (wb_beat_q == 3'd7);

        wb_flush_done_o = wb_flush_done_q;
        hits_o          = hits_q;
        misses_o        = misses_q;
    end

    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_dc;
    assign unused_dc = |{rd_off_i[1:0], wr_off_i[1:0], req_off_q[1:0], eff_rd_off[1:0]};
    /* verilator lint_on UNUSEDSIGNAL */

    always_ff @(posedge clk_i) begin
        if (!rst_ni || flush_i) begin
            state_q          <= DC_IDLE;
            valid0_q         <= '0;
            valid1_q         <= '0;
            dirty0_q         <= '0;
            dirty1_q         <= '0;
            plru_q           <= '0;
            rd_pend_q        <= 1'b0;
            rd_pend_space_q  <= 2'd0;
            rd_pend_off_q    <= 32'd0;
            req_is_wr_q      <= 1'b0;
            req_space_q      <= 2'd0;
            req_off_q        <= 32'd0;
            req_wdata_q      <= 32'd0;
            req_wstrb_q      <= 4'd0;
            rd_w0_q          <= 32'd0;
            rd_w1_q          <= 32'd0;
            rd_tag0_q        <= '0;
            rd_tag1_q        <= '0;
            rd_v0_q          <= 1'b0;
            rd_v1_q          <= 1'b0;
            fill_way_q       <= 1'b0;
            fill_beat_q      <= 3'd0;
            fill_ret_word_q  <= 32'd0;
            fill_ret_space_q <= 2'd0;
            fill_done_q      <= 1'b0;
            wb_for_flush_q   <= 1'b0;
            wb_way_q         <= 1'b0;
            wb_set_q         <= '0;
            wb_space_q       <= 2'd0;
            wb_addr_q        <= 32'd0;
            wb_beat_q        <= 3'd0;
            wb_rdata_q       <= 32'd0;
            scan_set_q       <= '0;
            wb_flush_done_q  <= 1'b0;
            if (!rst_ni || flush_i) begin
                hits_q   <= 32'd0;
                misses_q <= 32'd0;
            end
        end else begin
            fill_done_q     <= 1'b0;
            wb_flush_done_q <= 1'b0;

            // Capture any single-pulse rd_req_i that arrives while busy (e.g. during write miss)
            if (rd_req_i && !(state_q == DC_IDLE && !rd_pend_q) && !((state_q == DC_CHECK) && rd_hit)) begin
                rd_pend_q       <= 1'b1;
                rd_pend_space_q <= rd_space_i;
                rd_pend_off_q   <= rd_off_i;
            end

            unique case (state_q)
                DC_IDLE: begin
                    if (wb_flush_start_i) begin
                        scan_set_q <= '0;
                        state_q    <= DC_FLUSH_SCAN;
                    end else if (eff_rd_req) begin
                        if (rd_pend_q) begin
                            rd_pend_q <= 1'b0;
                        end
                        req_is_wr_q <= 1'b0;
                        req_space_q <= eff_rd_space;
                        req_off_q   <= eff_rd_off;
                        rd_w0_q     <= data_mem0[eff_rd_widx];
                        rd_w1_q     <= data_mem1[eff_rd_widx];
                        rd_tag0_q   <= tag_mem0[eff_rd_idx];
                        rd_tag1_q   <= tag_mem1[eff_rd_idx];
                        rd_v0_q     <= valid0_q[eff_rd_idx];
                        rd_v1_q     <= valid1_q[eff_rd_idx];
                        state_q     <= DC_CHECK;
                    end else if (wr_valid_i) begin
                        if (wr_hit) begin
                            // 1-cycle write-back hit: update BRAM bytes & mark dirty!
                            hits_q <= hits_q + 32'd1;
                            if (wr_hit0) begin
                                for (int b = 0; b < 4; b++) begin
                                    if (wr_strb_i[b]) begin
                                        data_mem0[wr_widx][b*8 +: 8] <= wr_data_i[b*8 +: 8];
                                    end
                                end
                                dirty0_q[wr_idx] <= 1'b1;
                                plru_q[wr_idx]   <= 1'b1;
                            end else begin
                                for (int b = 0; b < 4; b++) begin
                                    if (wr_strb_i[b]) begin
                                        data_mem1[wr_widx][b*8 +: 8] <= wr_data_i[b*8 +: 8];
                                    end
                                end
                                dirty1_q[wr_idx] <= 1'b1;
                                plru_q[wr_idx]   <= 1'b0;
                            end
                        end else begin
                            // Write-allocate miss: pick victim, writeback if dirty, then refill
                            logic vway, vvalid, vdirty;
                            logic [TAG_W-1:0] vtag;
                            vway   = !valid0_q[wr_idx] ? 1'b0 : (!valid1_q[wr_idx] ? 1'b1 : plru_q[wr_idx]);
                            vvalid = vway ? valid1_q[wr_idx] : valid0_q[wr_idx];
                            vdirty = vway ? dirty1_q[wr_idx] : dirty0_q[wr_idx];
                            vtag   = vway ? tag_mem1[wr_idx] : tag_mem0[wr_idx];

                            misses_q    <= misses_q + 32'd1;
                            req_is_wr_q <= 1'b1;
                            req_space_q <= wr_space_i;
                            req_off_q   <= wr_off_i;
                            req_wdata_q <= wr_data_i;
                            req_wstrb_q <= wr_strb_i;
                            fill_way_q  <= vway;
                            fill_beat_q <= 3'd0;

                            if (vvalid && vdirty) begin
                                wb_for_flush_q <= 1'b0;
                                wb_way_q       <= vway;
                                wb_set_q       <= wr_idx;
                                wb_space_q     <= vtag[TAG_W-1 : TAG_HI_W];
                                wb_addr_q      <= {vtag[TAG_HI_W-1 : 0], wr_idx, 5'b00000};
                                wb_beat_q      <= 3'd0;
                                wb_rdata_q     <= vway ? data_mem1[{wr_idx, 3'd0}] : data_mem0[{wr_idx, 3'd0}];
                                state_q        <= DC_WB_REQ;
                            end else begin
                                state_q <= DC_FILL_REQ;
                            end
                        end
                    end
                end

                DC_CHECK: begin
                    if (rd_hit) begin
                        hits_q <= hits_q + 32'd1;
                        plru_q[req_idx] <= rd_hit0 ? 1'b1 : 1'b0;
                        if (rd_req_i) begin
                            // Back-to-back split-load word 1 arrives on the exact hit cycle
                            req_is_wr_q <= 1'b0;
                            req_space_q <= rd_space_i;
                            req_off_q   <= rd_off_i;
                            rd_w0_q     <= data_mem0[rd_off_i[2 + WIDX_W - 1 : 2]];
                            rd_w1_q     <= data_mem1[rd_off_i[2 + WIDX_W - 1 : 2]];
                            rd_tag0_q   <= tag_mem0[rd_off_i[5 + IDX_W - 1 : 5]];
                            rd_tag1_q   <= tag_mem1[rd_off_i[5 + IDX_W - 1 : 5]];
                            rd_v0_q     <= valid0_q[rd_off_i[5 + IDX_W - 1 : 5]];
                            rd_v1_q     <= valid1_q[rd_off_i[5 + IDX_W - 1 : 5]];
                            state_q     <= DC_CHECK;
                        end else begin
                            state_q <= DC_IDLE;
                        end
                    end else begin
                        // Read miss: pick victim, writeback if dirty, then refill
                        logic vway, vvalid, vdirty;
                        logic [TAG_W-1:0] vtag;
                        vway   = !rd_v0_q ? 1'b0 : (!rd_v1_q ? 1'b1 : plru_q[req_idx]);
                        vvalid = vway ? rd_v1_q : rd_v0_q;
                        vdirty = vway ? dirty1_q[req_idx] : dirty0_q[req_idx];
                        vtag   = vway ? rd_tag1_q : rd_tag0_q;

                        misses_q    <= misses_q + 32'd1;
                        fill_way_q  <= vway;
                        fill_beat_q <= 3'd0;

                        if (vvalid && vdirty) begin
                            wb_for_flush_q <= 1'b0;
                            wb_way_q       <= vway;
                            wb_set_q       <= req_idx;
                            wb_space_q     <= vtag[TAG_W-1 : TAG_HI_W];
                            wb_addr_q      <= {vtag[TAG_HI_W-1 : 0], req_idx, 5'b00000};
                            wb_beat_q      <= 3'd0;
                            wb_rdata_q     <= vway ? data_mem1[{req_idx, 3'd0}] : data_mem0[{req_idx, 3'd0}];
                            state_q        <= DC_WB_REQ;
                        end else begin
                            state_q <= DC_FILL_REQ;
                        end
                    end
                end

                DC_WB_REQ: begin
                    if (mem_wr_gnt_i) begin
                        state_q <= DC_WB_DATA;
                    end
                end

                DC_WB_DATA: begin
                    if (mem_wr_wready_i) begin
                        if (wb_beat_q == 3'd7) begin
                            state_q <= DC_WB_RESP;
                        end else begin
                            logic [2:0] next_b;
                            next_b = wb_beat_q + 3'd1;
                            wb_beat_q  <= next_b;
                            wb_rdata_q <= wb_way_q ? data_mem1[{wb_set_q, next_b}]
                                                   : data_mem0[{wb_set_q, next_b}];
                        end
                    end
                end

                DC_WB_RESP: begin
                    if (mem_wr_done_i) begin
                        if (wb_for_flush_q) begin
                            state_q <= DC_FLUSH_SCAN;
                        end else begin
                            fill_beat_q <= 3'd0;
                            state_q     <= DC_FILL_REQ;
                        end
                    end
                end

                DC_FILL_REQ: begin
                    if (mem_rd_gnt_i) begin
                        fill_beat_q <= 3'd0;
                        state_q     <= DC_FILL_DATA;
                    end
                end

                DC_FILL_DATA: begin
                    if (mem_rd_rvalid_i) begin
                        logic [31:0] wword;
                        wword = mem_rd_rdata_i;
                        if (req_is_wr_q && (fill_beat_q == req_off_q[4:2])) begin
                            for (int b = 0; b < 4; b++) begin
                                if (req_wstrb_q[b]) begin
                                    wword[b*8 +: 8] = req_wdata_q[b*8 +: 8];
                                end
                            end
                        end
                        if (fill_way_q) begin
                            data_mem1[{req_idx, fill_beat_q}] <= wword;
                        end else begin
                            data_mem0[{req_idx, fill_beat_q}] <= wword;
                        end
                        if (!req_is_wr_q && (fill_beat_q == req_off_q[4:2])) begin
                            fill_ret_word_q  <= mem_rd_rdata_i;
                            fill_ret_space_q <= req_space_q;
                        end
                        if (mem_rd_rlast_i || fill_beat_q == 3'd7) begin
                            if (fill_way_q) begin
                                tag_mem1[req_idx] <= req_tag;
                                valid1_q[req_idx] <= 1'b1;
                                dirty1_q[req_idx] <= req_is_wr_q;
                            end else begin
                                tag_mem0[req_idx] <= req_tag;
                                valid0_q[req_idx] <= 1'b1;
                                dirty0_q[req_idx] <= req_is_wr_q;
                            end
                            plru_q[req_idx] <= ~fill_way_q;
                            fill_done_q     <= !req_is_wr_q;
                            state_q         <= DC_IDLE;
                        end else begin
                            fill_beat_q <= fill_beat_q + 3'd1;
                        end
                    end
                end

                DC_FLUSH_SCAN: begin
                    if (valid0_q[scan_set_q] && dirty0_q[scan_set_q]) begin
                        logic [TAG_W-1:0] ftag;
                        ftag = tag_mem0[scan_set_q];
                        dirty0_q[scan_set_q] <= 1'b0;
                        wb_for_flush_q       <= 1'b1;
                        wb_way_q             <= 1'b0;
                        wb_set_q             <= scan_set_q;
                        wb_space_q           <= ftag[TAG_W-1 : TAG_HI_W];
                        wb_addr_q            <= {ftag[TAG_HI_W-1 : 0], scan_set_q, 5'b00000};
                        wb_beat_q            <= 3'd0;
                        wb_rdata_q           <= data_mem0[{scan_set_q, 3'd0}];
                        state_q              <= DC_WB_REQ;
                    end else if (valid1_q[scan_set_q] && dirty1_q[scan_set_q]) begin
                        logic [TAG_W-1:0] ftag;
                        ftag = tag_mem1[scan_set_q];
                        dirty1_q[scan_set_q] <= 1'b0;
                        wb_for_flush_q       <= 1'b1;
                        wb_way_q             <= 1'b1;
                        wb_set_q             <= scan_set_q;
                        wb_space_q           <= ftag[TAG_W-1 : TAG_HI_W];
                        wb_addr_q            <= {ftag[TAG_HI_W-1 : 0], scan_set_q, 5'b00000};
                        wb_beat_q            <= 3'd0;
                        wb_rdata_q           <= data_mem1[{scan_set_q, 3'd0}];
                        state_q              <= DC_WB_REQ;
                    end else if (scan_set_q == IDX_W'(SETS - 1)) begin
                        wb_flush_done_q <= 1'b1;
                        state_q         <= DC_IDLE;
                    end else begin
                        scan_set_q <= scan_set_q + IDX_W'(1);
                    end
                end

                default: state_q <= DC_IDLE;
            endcase
        end
    end

endmodule
