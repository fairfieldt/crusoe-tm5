// SPDX-License-Identifier: GPL-3.0-or-later
// Synthesizable Multi-Cycle 80-bit IEEE-754 / Intel x87 FPU & 32x80 Shadowed FP Register File
// for Transmeta Crusoe TM5 (`qemu/target/tm5/sony.c.inc` lines 235-477).
//
// Features:
//   - 32 x 80-bit extended-precision FP/MMX registers (`f0..f31`: {sign, exp[14:0], sig[63:0]})
//     with a 1-cycle parallel shadow FP bank + shadowed `fp_control` & `fp_status` for atomic
//     commit/rollback alongside `tm5_regfile`.
//   - Full TM5800 x87 ALU1 opcode set (k == 0, d/x/y < 32):
//       0x340/0x344 FADD,  0x348/0x34C FSUB,  0x320/0x324 FMUL (4-cycle 32x32 DSP48E2),
//       0x328/0x32C FDIV (66-cycle radix-2 restoring), 0x3E8/0x3EC FSQRT (66-cycle radix-2),
//       0x350/0x354 FCOPYSIGN, 0x360/0x364 FNCOPYSIGN, 0x358/0x35C FCOM, 0x368/0x36C FUCOM,
//       0x3D8/0x3DC FXAM, 0x3A0/0x3A8/0x3B0 FILD16/32/64, 0x380/0x388/0x390 FISTT16/32/64,
//       0x3C0/0x3C8/0x3D0 FIST16/32/64, 0x398/0x39C FCVT_S, 0x3B8/0x3BC FCVT_D, 0xAD0 FMOV.
//   - All 4 IEEE-754 rounding modes (`fp_control[11:10]`: RNE, RD, RU, RTZ) and x87 precision
//     control (`fp_control[9:8]`: 24-bit single, 53-bit double, 64-bit extended when op[2]==1).
//   - Dedicated LSU write port with built-in IEEE binary32/binary64 -> floatx80 conversion
//     (for `FLD32`/`FLD64` opcodes 0x080/0x0A0) and raw 16/32/64/80-bit transfers.

module tm5_fpu (
    input  logic        clk_i,
    input  logic        rst_ni,
    input  logic        clear_i,          // reset FP state on start_i

    // Atomic commit / 1-cycle hardware rollback
    input  logic        commit_i,
    input  logic        rollback_i,

    // ALU1 FPU execution interface
    input  logic        alu1_en_i,
    input  logic        cfg_en_i,         // enabled when cfg_stage2_en == 1
    input  logic [31:0] alu1_word_i,
    output logic        alu1_is_fpu_o,    // 1 if alu1_word_i is a recognized FPU op
    output logic        alu1_needs_stall_o, // 1 if multi-cycle FPU op must run before retire
    input  logic        fpu_start_i,      // 1-cycle pulse to launch multi-cycle op
    output logic        fpu_busy_o,
    output logic        fpu_done_o,       // 1-cycle pulse when multi-cycle op completes
    input  logic        retire_i,         // bundle retires this cycle (commits 1-cycle/done write)

    // LSU FP register read/write & CW/SW port
    input  logic [4:0]  lsu_fp_ridx_i,
    output logic [79:0] lsu_fp_rdata_o,
    input  logic        lsu_fp_we_i,
    input  logic [4:0]  lsu_fp_widx_i,
    input  logic [2:0]  lsu_fp_wmode_i,   // 0=raw80, 1=low64_zero_hi, 2=low64_keep_hi,
                                          // 3=hi16_keep_lo, 4=cvt_f32, 5=cvt_f64, 6=low64_ffff_hi
    input  logic [79:0] lsu_fp_wdata_i,

    output logic [15:0] fp_ctrl_o,
    output logic [31:0] fp_stat_o,
    input  logic        lsu_ctrl_we_i,
    input  logic [15:0] lsu_ctrl_wdata_i,
    input  logic        lsu_stat_we_i,
    input  logic        lsu_stat_hi_only_i, // 1=update [31:16] only, 0=update full 32b
    input  logic [31:0] lsu_stat_wdata_i
);

    localparam logic [79:0] QNAN80    = {1'b1, 15'h7FFF, 64'hC000_0000_0000_0000};
    localparam logic [31:0] QNAN32    = 32'hFFC0_0000;
    localparam logic [63:0] QNAN64    = 64'hFFF8_0000_0000_0000;
    localparam logic [15:0] FP_CTRL_RST = 16'h037F;

    // -------------------------------------------------------------------------
    // Helper Functions (100% pure integer bit-vector synthesizable)
    // -------------------------------------------------------------------------
    function automatic logic [6:0] clz64(input logic [63:0] v);
        logic [6:0]  n;
        logic [63:0] x;
        n = 7'd0;
        x = v;
        if (x == 64'd0) return 7'd64;
        if (x[63:32] == 32'd0) begin n = n + 7'd32; x = x << 32; end
        if (x[63:48] == 16'd0) begin n = n + 7'd16; x = x << 16; end
        if (x[63:56] == 8'd0)  begin n = n + 7'd8;  x = x << 8;  end
        if (x[63:60] == 4'd0)  begin n = n + 7'd4;  x = x << 4;  end
        if (x[63:62] == 2'd0)  begin n = n + 7'd2;  x = x << 2;  end
        if (x[63]    == 1'b0)  begin n = n + 7'd1; end
        return n;
    endfunction

    function automatic logic is_nan80(input logic [78:0] a);
        return (a[78:64] == 15'h7FFF) && (a[63:0] != 64'h8000_0000_0000_0000);
    endfunction

    function automatic logic is_inf80(input logic [78:0] a);
        return (a[78:64] == 15'h7FFF) && (a[63:0] == 64'h8000_0000_0000_0000);
    endfunction

    function automatic logic is_zero80(input logic [78:0] a);
        return (a[78:64] == 15'd0) && (a[63:0] == 64'd0);
    endfunction

    // x87 2-NaN propagation: quieten and pick larger significand payload
    function automatic logic [79:0] prop_nan80(input logic [79:0] a, input logic [79:0] b);
        logic an, bn;
        logic [79:0] qa, qb;
        an = is_nan80(a[78:0]);
        bn = is_nan80(b[78:0]);
        qa = {a[79:64], 2'b11, a[61:0]};
        qb = {b[79:64], 2'b11, b[61:0]};
        if (an && bn) begin
            if (a[62:0] >= b[62:0]) return qa;
            else return qb;
        end else if (an) begin
            return qa;
        end else begin
            return qb;
        end
    endfunction

    // Round & pack normalized 80-bit result (respects x87 RC and PC)
    function automatic logic [79:0] round_pack_x80(
        input logic               sign,
        input logic signed [16:0] exp_in,
        input logic [63:0]        sig_in,
        input logic               g_in,
        input logic               r_in,
        input logic               s_in,
        input logic [1:0]         rc,
        input logic [1:0]         pc
    );
        logic signed [16:0] exp_w;
        logic [63:0]        sig_w;
        logic               gw, rw, sw;
        logic               lsb, inc;
        logic [64:0]        rounded;
        logic [63:0]        inc_amt;
        logic [63:0]        sig_mask;

        exp_w = exp_in;
        sig_w = sig_in;
        gw    = g_in;
        rw    = r_in;
        sw    = s_in;

        // Handle subnormal underflow by shifting right into guard/round/sticky
        if (exp_w <= 17'sd0) begin
            logic signed [16:0] sh_s;
            logic [6:0]         sh;
            logic [65:0]        ext_v, shifted_v, lost_mask;
            sh_s = 17'sd1 - exp_w;
            if (sh_s >= 17'sd66) begin
                sw    = (|sig_w) | gw | rw | sw;
                sig_w = 64'd0;
                gw    = 1'b0;
                rw    = 1'b0;
                exp_w = 17'sd0;
            end else begin
                sh        = sh_s[6:0];
                ext_v     = {sig_w, gw, rw};
                shifted_v = ext_v >> sh;
                lost_mask = (66'd1 << sh) - 66'd1;
                sw        = sw | (|(ext_v & lost_mask));
                sig_w     = shifted_v[65:2];
                gw        = shifted_v[1];
                rw        = shifted_v[0];
                exp_w     = 17'sd0;
            end
        end

        // Apply x87 precision control (24-bit single, 53-bit double, or 64-bit extended)
        if (pc == 2'b00) begin
            // 24-bit significand: bits [63:40]
            sw       = sw | rw | gw | (|sig_w[37:0]);
            rw       = sig_w[38];
            gw       = sig_w[39];
            lsb      = sig_w[40];
            sig_mask = 64'hFFFF_FF00_0000_0000;
            inc_amt  = 64'h0000_0100_0000_0000;
        end else if (pc == 2'b10) begin
            // 53-bit significand: bits [63:11]
            sw       = sw | rw | gw | (|sig_w[8:0]);
            rw       = sig_w[9];
            gw       = sig_w[10];
            lsb      = sig_w[11];
            sig_mask = 64'hFFFF_FFFF_FFFF_F800;
            inc_amt  = 64'h0000_0000_0000_0800;
        end else begin
            // 64-bit extended precision
            lsb      = sig_w[0];
            sig_mask = 64'hFFFF_FFFF_FFFF_FFFF;
            inc_amt  = 64'h0000_0000_0000_0001;
        end

        sig_w = sig_w & sig_mask;

        unique case (rc)
            2'b00: inc = gw && (rw || sw || lsb); // RNE
            2'b01: inc = sign && (gw || rw || sw); // RD (-inf)
            2'b10: inc = !sign && (gw || rw || sw); // RU (+inf)
            2'b11: inc = 1'b0; // RTZ
        endcase

        rounded = {1'b0, sig_w} + (inc ? {1'b0, inc_amt} : 65'd0);
        if (rounded[64]) begin
            sig_w = 64'h8000_0000_0000_0000;
            exp_w = exp_w + 17'sd1;
        end else begin
            sig_w = rounded[63:0];
            if ((exp_w == 17'sd0) && sig_w[63]) begin
                exp_w = 17'sd1;
            end
        end

        if (exp_w >= 17'sd32767) begin
            if ((rc == 2'b11) || ((rc == 2'b01) && !sign) || ((rc == 2'b10) && sign)) begin
                return {sign, 15'h7FFE, sig_mask};
            end else begin
                return {sign, 15'h7FFF, 64'h8000_0000_0000_0000};
            end
        end else if ((exp_w == 17'sd0) && (sig_w == 64'd0)) begin
            return {sign, 15'd0, 64'd0};
        end else begin
            return {sign, exp_w[14:0], sig_w};
        end
    endfunction

    // Convert IEEE binary32 -> floatx80
    function automatic logic [79:0] f32_to_x80(input logic [31:0] f);
        logic        s;
        logic [7:0]  e;
        logic [22:0] m;
        logic [6:0]  lz;
        s = f[31];
        e = f[30:23];
        m = f[22:0];
        if (e == 8'hFF) begin
            if (m == 23'd0) return {s, 15'h7FFF, 64'h8000_0000_0000_0000};
            else            return {s, 15'h7FFF, 2'b11, m[21:0], 40'd0};
        end else if (e == 8'd0) begin
            if (m == 23'd0) return {s, 15'd0, 64'd0};
            else begin
                lz = clz64({m, 41'd0});
                return {s, 15'(15'd16383 - 15'd127 - {8'd0, lz}), ({m, 41'd0} << lz)};
            end
        end else begin
            return {s, 15'({7'd0, e} + 15'd16256), 1'b1, m, 40'd0};
        end
    endfunction

    // Convert IEEE binary64 -> floatx80
    function automatic logic [79:0] f64_to_x80(input logic [63:0] f);
        logic        s;
        logic [10:0] e;
        logic [51:0] m;
        logic [6:0]  lz;
        s = f[63];
        e = f[62:52];
        m = f[51:0];
        if (e == 11'h7FF) begin
            if (m == 52'd0) return {s, 15'h7FFF, 64'h8000_0000_0000_0000};
            else            return {s, 15'h7FFF, 2'b11, m[50:0], 11'd0};
        end else if (e == 11'd0) begin
            if (m == 52'd0) return {s, 15'd0, 64'd0};
            else begin
                lz = clz64({m, 12'd0});
                return {s, 15'(15'd16383 - 15'd1023 - {8'd0, lz}), ({m, 12'd0} << lz)};
            end
        end else begin
            return {s, 15'({4'd0, e} + 15'd15360), 1'b1, m, 11'd0};
        end
    endfunction

    // Convert floatx80 -> IEEE binary32
    function automatic logic [31:0] x80_to_f32(input logic [79:0] a, input logic [1:0] rc);
        logic               s;
        logic signed [16:0] e_unb, e32;
        logic [63:0]        sig;
        logic [6:0]         lz;
        logic [23:0]        m24;
        logic               g, r, st, inc;
        logic [24:0]        rnd;
        s = a[79];
        if (is_nan80(a[78:0]))  return {s, 8'hFF, 1'b1, a[61:40]};
        if (is_inf80(a[78:0]))  return {s, 8'hFF, 23'd0};
        if (is_zero80(a[78:0])) return {s, 31'd0};
        if (a[78:64] == 15'd0) begin
            lz    = clz64(a[63:0]);
            sig   = a[63:0] << lz;
            e_unb = 17'sd1 - 17'sd16383 - $signed({10'd0, lz});
        end else if (!a[63]) begin
            lz    = clz64(a[63:0]);
            sig   = a[63:0] << lz;
            e_unb = $signed({2'b00, a[78:64]}) - 17'sd16383 - $signed({10'd0, lz});
        end else begin
            sig   = a[63:0];
            e_unb = $signed({2'b00, a[78:64]}) - 17'sd16383;
        end
        e32 = e_unb + 17'sd127;
        m24 = sig[63:40];
        g   = sig[39];
        r   = sig[38];
        st  = |sig[37:0];
        if (e32 <= 17'sd0) begin
            logic signed [16:0] sh_s;
            logic [4:0]         sh;
            logic [25:0]        ev, sv, lm;
            sh_s = 17'sd1 - e32;
            if (sh_s >= 17'sd26) begin
                st  = (|m24) | g | r | st;
                m24 = 24'd0; g = 1'b0; r = 1'b0;
                e32 = 17'sd0;
            end else begin
                sh  = sh_s[4:0];
                ev  = {m24, g, r};
                sv  = ev >> sh;
                lm  = (26'd1 << sh) - 26'd1;
                st  = st | (|(ev & lm));
                m24 = sv[25:2]; g = sv[1]; r = sv[0];
                e32 = 17'sd0;
            end
        end
        unique case (rc)
            2'b00: inc = g && (r || st || m24[0]);
            2'b01: inc = s && (g || r || st);
            2'b10: inc = !s && (g || r || st);
            2'b11: inc = 1'b0;
        endcase
        rnd = {1'b0, m24} + (inc ? 25'd1 : 25'd0);
        if (rnd[24]) begin
            m24 = 24'h80_0000;
            e32 = e32 + 17'sd1;
        end else begin
            m24 = rnd[23:0];
            if ((e32 == 17'sd0) && m24[23]) e32 = 17'sd1;
        end
        if (e32 >= 17'sd255) begin
            if ((rc == 2'b11) || ((rc == 2'b01) && !s) || ((rc == 2'b10) && s))
                return {s, 8'hFE, 23'h7F_FFFF};
            else
                return {s, 8'hFF, 23'd0};
        end else if ((e32 == 17'sd0) && (m24 == 24'd0)) begin
            return {s, 31'd0};
        end else begin
            return {s, e32[7:0], m24[22:0]};
        end
    endfunction

    // Convert floatx80 -> IEEE binary64
    function automatic logic [63:0] x80_to_f64(input logic [79:0] a, input logic [1:0] rc);
        logic               s;
        logic signed [16:0] e_unb, e64;
        logic [63:0]        sig;
        logic [6:0]         lz;
        logic [52:0]        m53;
        logic               g, r, st, inc;
        logic [53:0]        rnd;
        s = a[79];
        if (is_nan80(a[78:0]))  return {s, 11'h7FF, 1'b1, a[61:11]};
        if (is_inf80(a[78:0]))  return {s, 11'h7FF, 52'd0};
        if (is_zero80(a[78:0])) return {s, 63'd0};
        if (a[78:64] == 15'd0) begin
            lz    = clz64(a[63:0]);
            sig   = a[63:0] << lz;
            e_unb = 17'sd1 - 17'sd16383 - $signed({10'd0, lz});
        end else if (!a[63]) begin
            lz    = clz64(a[63:0]);
            sig   = a[63:0] << lz;
            e_unb = $signed({2'b00, a[78:64]}) - 17'sd16383 - $signed({10'd0, lz});
        end else begin
            sig   = a[63:0];
            e_unb = $signed({2'b00, a[78:64]}) - 17'sd16383;
        end
        e64 = e_unb + 17'sd1023;
        m53 = sig[63:11];
        g   = sig[10];
        r   = sig[9];
        st  = |sig[8:0];
        if (e64 <= 17'sd0) begin
            logic signed [16:0] sh_s;
            logic [5:0]         sh;
            logic [54:0]        ev, sv, lm;
            sh_s = 17'sd1 - e64;
            if (sh_s >= 17'sd55) begin
                st  = (|m53) | g | r | st;
                m53 = 53'd0; g = 1'b0; r = 1'b0;
                e64 = 17'sd0;
            end else begin
                sh  = sh_s[5:0];
                ev  = {m53, g, r};
                sv  = ev >> sh;
                lm  = (55'd1 << sh) - 55'd1;
                st  = st | (|(ev & lm));
                m53 = sv[54:2]; g = sv[1]; r = sv[0];
                e64 = 17'sd0;
            end
        end
        unique case (rc)
            2'b00: inc = g && (r || st || m53[0]);
            2'b01: inc = s && (g || r || st);
            2'b10: inc = !s && (g || r || st);
            2'b11: inc = 1'b0;
        endcase
        rnd = {1'b0, m53} + (inc ? 54'd1 : 54'd0);
        if (rnd[53]) begin
            m53 = 53'h10_0000_0000_0000;
            e64 = e64 + 17'sd1;
        end else begin
            m53 = rnd[52:0];
            if ((e64 == 17'sd0) && m53[52]) e64 = 17'sd1;
        end
        if (e64 >= 17'sd2047) begin
            if ((rc == 2'b11) || ((rc == 2'b01) && !s) || ((rc == 2'b10) && s))
                return {s, 11'h7FE, 52'hF_FFFF_FFFF_FFFF};
            else
                return {s, 11'h7FF, 52'd0};
        end else if ((e64 == 17'sd0) && (m53 == 53'd0)) begin
            return {s, 63'd0};
        end else begin
            return {s, e64[10:0], m53[51:0]};
        end
    endfunction

    // Convert floatx80 -> signed 16/32/64-bit integer (width: 0=i16, 1=i32, 2=i64)
    function automatic logic [63:0] x80_to_int(
        input logic [79:0] a,
        input logic [1:0]  rc,
        input logic [1:0]  width
    );
        logic               s;
        logic signed [16:0] e_unb;
        logic [63:0]        sig;
        logic [6:0]         lz;
        logic [63:0]        mag;
        logic               g, r, st, inc;
        logic [64:0]        mag_rnd;
        logic [63:0]        indef, signed_val;
        logic               ovf;

        indef = (width == 2'd0) ? 64'h0000_0000_0000_8000
              : (width == 2'd1) ? 64'h0000_0000_8000_0000
              : 64'h8000_0000_0000_0000;

        s = a[79];
        if (is_nan80(a[78:0]) || is_inf80(a[78:0])) return indef;
        if (is_zero80(a[78:0])) return 64'd0;

        if (a[78:64] == 15'd0) begin
            lz    = clz64(a[63:0]);
            sig   = a[63:0] << lz;
            e_unb = 17'sd1 - 17'sd16383 - $signed({10'd0, lz});
        end else if (!a[63]) begin
            lz    = clz64(a[63:0]);
            sig   = a[63:0] << lz;
            e_unb = $signed({2'b00, a[78:64]}) - 17'sd16383 - $signed({10'd0, lz});
        end else begin
            sig   = a[63:0];
            e_unb = $signed({2'b00, a[78:64]}) - 17'sd16383;
        end

        if (e_unb > 17'sd63) return indef;

        if (e_unb < 17'sd0) begin
            if (e_unb == -17'sd1) begin
                mag = 64'd0;
                g   = sig[63];
                r   = sig[62];
                st  = |sig[61:0];
            end else begin
                mag = 64'd0;
                g   = 1'b0;
                r   = 1'b0;
                st  = |sig;
            end
        end else begin
            logic [6:0]  sh;
            logic [65:0] ev, sv, lm;
            sh = 7'd63 - e_unb[6:0];
            ev = {sig, 2'b00};
            sv = ev >> sh;
            lm = (66'd1 << sh) - 66'd1;
            mag = sv[65:2];
            g   = sv[1];
            r   = sv[0];
            st  = |(ev & lm);
        end

        unique case (rc)
            2'b00: inc = g && (r || st || mag[0]);
            2'b01: inc = s && (g || r || st);
            2'b10: inc = !s && (g || r || st);
            2'b11: inc = 1'b0;
        endcase

        mag_rnd = {1'b0, mag} + (inc ? 65'd1 : 65'd0);

        // Bounds check per width
        if (width == 2'd0) begin
            ovf = s ? (mag_rnd > 65'd32768) : (mag_rnd > 65'd32767);
        end else if (width == 2'd1) begin
            ovf = s ? (mag_rnd > 65'h0_8000_0000) : (mag_rnd > 65'h0_7FFF_FFFF);
        end else begin
            ovf = s ? (mag_rnd > 65'h0_8000_0000_0000_0000) : (mag_rnd > 65'h0_7FFF_FFFF_FFFF_FFFF);
        end

        if (ovf) return indef;
        signed_val = s ? (~mag_rnd[63:0] + 64'd1) : mag_rnd[63:0];
        if (width == 2'd0)      return {48'd0, signed_val[15:0]};
        else if (width == 2'd1) return {32'd0, signed_val[31:0]};
        else                    return signed_val;
    endfunction

    // Convert signed 16/32/64-bit integer -> floatx80
    function automatic logic [79:0] int_to_x80(input logic [63:0] v, input logic [1:0] width);
        logic [63:0] sval, mag;
        logic        s;
        logic [6:0]  lz;
        if (width == 2'd0)      sval = {{48{v[15]}}, v[15:0]};
        else if (width == 2'd1) sval = {{32{v[31]}}, v[31:0]};
        else                    sval = v;
        if (sval == 64'd0) return 80'd0;
        s   = sval[63];
        mag = s ? (~sval + 64'd1) : sval;
        lz  = clz64(mag);
        return {s, 15'(15'd16383 + 15'd63 - {8'd0, lz}), (mag << lz)};
    endfunction

    // -------------------------------------------------------------------------
    // 32 x 80-bit FP Register File + 1-Cycle Parallel Shadow Bank
    // -------------------------------------------------------------------------
    logic [79:0] fp_reg_q    [0:31];
    logic [79:0] fp_shadow_q [0:31];
    logic [15:0] fp_ctrl_q, fp_ctrl_sh_q;
    logic [31:0] fp_stat_q, fp_stat_sh_q;
    logic        fp_dirty_q;

    // -------------------------------------------------------------------------
    // ALU1 FPU Decode
    // -------------------------------------------------------------------------
    logic [11:0] op, op_base;
    logic [5:0]  d6, x6, y6;
    logic [1:0]  k;
    logic [4:0]  d5, x5, y5;
    logic        is_fxam, is_fmov, is_fcom, is_fast_sign, is_arith_cvt;
    logic        is_multi_cycle;
    logic [79:0] lhs_val, rhs_val;
    logic [79:0] fast_res_val;
    logic        fast_writes_fp, fast_writes_stat;
    logic [31:0] fast_stat_val;
    logic [15:0] fxam_cc, fxam_sbit, fcom_cc;
    logic [78:0] fcom_amag, fcom_bmag;
    logic        fcom_asgn, fcom_bsgn;

    always_comb begin
        op      = alu1_word_i[31:20];
        op_base = op & 12'hFFB;  // clear bit 2 (precision-controlled variant)
        d6      = alu1_word_i[19:14];
        x6      = alu1_word_i[13:8];
        y6      = alu1_word_i[7:2];
        k       = alu1_word_i[1:0];
        d5      = d6[4:0];
        x5      = x6[4:0];
        y5      = y6[4:0];

        is_fxam      = (op == 12'h3D8 || op == 12'h3DC) && (d6 == 6'd0) && (x6 == 6'd0) && !y6[5] && (k == 2'd0);
        is_fmov      = (op == 12'hAD0) && (x6 == 6'd0) && !d6[5] && !y6[5] && (k == 2'd0);
        is_fcom      = !d6[5] && !x6[5] && !y6[5] && (k == 2'd0)
                    && (op_base == 12'h358 || op_base == 12'h368);
        is_fast_sign = !d6[5] && !x6[5] && !y6[5] && (k == 2'd0)
                    && (op_base == 12'h350 || op_base == 12'h360);
        is_arith_cvt = !d6[5] && !x6[5] && !y6[5] && (k == 2'd0)
                    && (op_base == 12'h320 || op_base == 12'h328 ||
                        op_base == 12'h340 || op_base == 12'h348 ||
                        op_base == 12'h3E8 ||
                        op_base == 12'h380 || op_base == 12'h388 || op_base == 12'h390 ||
                        op_base == 12'h3A0 || op_base == 12'h3A8 || op_base == 12'h3B0 ||
                        op_base == 12'h3C0 || op_base == 12'h3C8 || op_base == 12'h3D0 ||
                        op_base == 12'h398 || op_base == 12'h3B8);

        alu1_is_fpu_o      = alu1_en_i && cfg_en_i && (is_fxam || is_fmov || is_fcom || is_fast_sign || is_arith_cvt);
        is_multi_cycle     = alu1_en_i && cfg_en_i && is_arith_cvt;
        alu1_needs_stall_o = is_multi_cycle;

        lhs_val = fp_reg_q[x5];
        rhs_val = fp_reg_q[y5];

        // 1-cycle fast FPU ops (FMOV, FCOPYSIGN, FNCOPYSIGN, FCOM/FUCOM, FXAM)
        fast_res_val     = 80'd0;
        fast_writes_fp   = 1'b0;
        fast_writes_stat = 1'b0;
        fast_stat_val    = fp_stat_q;
        fxam_cc          = 16'd0;
        fxam_sbit        = rhs_val[79] ? 16'h0200 : 16'h0000;
        fcom_cc          = 16'd0;
        fcom_asgn        = lhs_val[79];
        fcom_bsgn        = rhs_val[79];
        fcom_amag        = lhs_val[78:0];
        fcom_bmag        = rhs_val[78:0];

        if (is_fmov) begin
            fast_writes_fp = 1'b1;
            fast_res_val   = rhs_val;
        end else if (is_fast_sign) begin
            fast_writes_fp = 1'b1;
            if (op_base == 12'h350) begin
                fast_res_val = {rhs_val[79], lhs_val[78:0]};
            end else begin
                fast_res_val = {~rhs_val[79], lhs_val[78:0]};
            end
        end else if (is_fxam) begin
            if (rhs_val[78:64] == 15'h7FFF) begin
                if (rhs_val[63:0] == 64'h8000_0000_0000_0000) fxam_cc = 16'h0500;
                else if (rhs_val[63])                         fxam_cc = 16'h0100;
                else                                          fxam_cc = 16'h0000;
            end else if (rhs_val[78:64] == 15'd0) begin
                fxam_cc = (rhs_val[63:0] == 64'd0) ? 16'h4000 : 16'h4400;
            end else begin
                fxam_cc = rhs_val[63] ? 16'h0400 : 16'h0000;
            end
            fast_writes_stat = 1'b1;
            fast_stat_val    = (fp_stat_q & ~32'h4700_0000) | {fxam_cc | fxam_sbit, 16'd0};
        end else if (is_fcom) begin
            if (is_nan80(lhs_val[78:0]) || is_nan80(rhs_val[78:0])) begin
                fcom_cc = 16'h4500; // Unordered (C3|C2|C0)
            end else if (is_zero80(lhs_val[78:0]) && is_zero80(rhs_val[78:0])) begin
                fcom_cc = 16'h4000; // Equal (+0 == -0)
            end else if (fcom_asgn != fcom_bsgn) begin
                fcom_cc = fcom_asgn ? 16'h0100 : 16'h0000;
            end else if (fcom_amag == fcom_bmag) begin
                fcom_cc = 16'h4000;
            end else if (fcom_amag < fcom_bmag) begin
                fcom_cc = fcom_asgn ? 16'h0000 : 16'h0100;
            end else begin
                fcom_cc = fcom_asgn ? 16'h0100 : 16'h0000;
            end
            fast_writes_stat = 1'b1;
            fast_stat_val    = (fp_stat_q & ~32'h4700_0000) | {fcom_cc, 16'd0};
        end

        lsu_fp_rdata_o = fp_reg_q[lsu_fp_ridx_i];
        fp_ctrl_o      = fp_ctrl_q;
        fp_stat_o      = fp_stat_q;
    end

    // -------------------------------------------------------------------------
    // Multi-Cycle Execution FSM (FADD, FSUB, FMUL, FDIV, FSQRT, FILD, FIST, FCVT)
    // -------------------------------------------------------------------------
    typedef enum logic [3:0] {
        FPU_IDLE,
        FPU_ADD_CALC,
        FPU_MUL_P0,
        FPU_MUL_P1,
        FPU_MUL_P2,
        FPU_MUL_P3,
        FPU_DIV_ITER,
        FPU_SQRT_ITER,
        FPU_DONE
    } fpu_state_e;

    fpu_state_e          state_q;
    logic [4:0]          dst_q;
    logic [1:0]          rc_q, pc_q;
    logic [79:0]         res_q;

    // Shared multi-cycle datapath registers
    logic                op_sub_q;
    logic                s_a_q, s_b_q;
    logic signed [16:0]  e_a_q, e_b_q;
    logic [63:0]         m_a_q, m_b_q;
    logic                add_g_q, add_r_q, add_t_q, add_s_q;

    logic [127:0]        mul_acc_q;

    logic [65:0]         div_rem_q;
    logic [65:0]         div_den_q;
    logic [64:0]         div_quot_q;
    logic [6:0]          iter_q;

    logic [65:0]         sq_rem_q;
    logic [65:0]         sq_rad_q;
    logic [65:0]         sq_root_q;

    assign fpu_busy_o = (state_q != FPU_IDLE) && (state_q != FPU_DONE);
    assign fpu_done_o = (state_q == FPU_DONE);

    // -------------------------------------------------------------------------
    // Sequential State Machine & Shadowed Register File Update
    // -------------------------------------------------------------------------
    always_ff @(posedge clk_i) begin
        if (!rst_ni || clear_i) begin
            state_q      <= FPU_IDLE;
            dst_q        <= 5'd0;
            rc_q         <= 2'd0;
            pc_q         <= 2'd3;
            res_q        <= 80'd0;
            op_sub_q     <= 1'b0;
            s_a_q        <= 1'b0;
            s_b_q        <= 1'b0;
            e_a_q        <= 17'sd0;
            e_b_q        <= 17'sd0;
            m_a_q        <= 64'd0;
            m_b_q        <= 64'd0;
            add_g_q      <= 1'b0;
            add_r_q      <= 1'b0;
            add_t_q      <= 1'b0;
            add_s_q      <= 1'b0;
            mul_acc_q    <= 128'd0;
            div_rem_q    <= 66'd0;
            div_den_q    <= 66'd0;
            div_quot_q   <= 65'd0;
            iter_q       <= 7'd0;
            sq_rem_q     <= 66'd0;
            sq_rad_q     <= 66'd0;
            sq_root_q    <= 66'd0;
            fp_ctrl_q    <= FP_CTRL_RST;
            fp_ctrl_sh_q <= FP_CTRL_RST;
            fp_stat_q    <= 32'd0;
            fp_stat_sh_q <= 32'd0;
            fp_dirty_q   <= 1'b0;
            for (int i = 0; i < 32; i++) begin
                fp_reg_q[i]    <= 80'd0;
                fp_shadow_q[i] <= 80'd0;
            end
        end else if (rollback_i) begin
            state_q <= FPU_IDLE;
            if (fp_dirty_q) begin
                fp_ctrl_q <= fp_ctrl_sh_q;
                fp_stat_q <= fp_stat_sh_q;
                for (int i = 0; i < 32; i++) begin
                    fp_reg_q[i] <= fp_shadow_q[i];
                end
                fp_dirty_q <= 1'b0;
            end
        end else begin
            // 1. Multi-cycle FPU FSM
            unique case (state_q)
                FPU_IDLE: begin
                    if (fpu_start_i && is_multi_cycle) begin
                        logic [1:0]  eff_rc, eff_pc;
                        logic        la_s, rb_s;
                        logic signed [16:0] la_e, rb_e;
                        logic [63:0] la_m, rb_m;
                        logic [6:0]  la_lz, rb_lz;

                        eff_rc = fp_ctrl_q[11:10];
                        eff_pc = op[2] ? fp_ctrl_q[9:8] : 2'b11;
                        dst_q  <= d5;
                        rc_q   <= eff_rc;
                        pc_q   <= eff_pc;

                        // Normalize lhs and rhs into signed exponent + leading-1 significand
                        la_s = lhs_val[79];
                        rb_s = rhs_val[79];
                        if (is_zero80(lhs_val[78:0])) begin
                            la_e = 17'sd0; la_m = 64'd0;
                        end else if (lhs_val[78:64] == 15'd0) begin
                            la_lz = clz64(lhs_val[63:0]);
                            la_e  = 17'sd1 - $signed({10'd0, la_lz});
                            la_m  = lhs_val[63:0] << la_lz;
                        end else if (!lhs_val[63]) begin
                            la_lz = clz64(lhs_val[63:0]);
                            la_e  = $signed({2'b00, lhs_val[78:64]}) - $signed({10'd0, la_lz});
                            la_m  = lhs_val[63:0] << la_lz;
                        end else begin
                            la_e = $signed({2'b00, lhs_val[78:64]});
                            la_m = lhs_val[63:0];
                        end

                        if (is_zero80(rhs_val[78:0])) begin
                            rb_e = 17'sd0; rb_m = 64'd0;
                        end else if (rhs_val[78:64] == 15'd0) begin
                            rb_lz = clz64(rhs_val[63:0]);
                            rb_e  = 17'sd1 - $signed({10'd0, rb_lz});
                            rb_m  = rhs_val[63:0] << rb_lz;
                        end else if (!rhs_val[63]) begin
                            rb_lz = clz64(rhs_val[63:0]);
                            rb_e  = $signed({2'b00, rhs_val[78:64]}) - $signed({10'd0, rb_lz});
                            rb_m  = rhs_val[63:0] << rb_lz;
                        end else begin
                            rb_e = $signed({2'b00, rhs_val[78:64]});
                            rb_m = rhs_val[63:0];
                        end

                        unique case (op_base)
                            // ---- FADD / FSUB ----
                            12'h340, 12'h348: begin
                                logic eff_rb_s;
                                eff_rb_s = (op_base == 12'h348) ? ~rb_s : rb_s;
                                if (is_nan80(lhs_val[78:0]) || is_nan80(rhs_val[78:0])) begin
                                    res_q   <= prop_nan80(lhs_val, rhs_val);
                                    state_q <= FPU_DONE;
                                end else if (is_inf80(lhs_val[78:0]) && is_inf80(rhs_val[78:0])) begin
                                    res_q   <= (la_s == eff_rb_s) ? {la_s, 15'h7FFF, 64'h8000_0000_0000_0000} : QNAN80;
                                    state_q <= FPU_DONE;
                                end else if (is_inf80(lhs_val[78:0])) begin
                                    res_q   <= {la_s, 15'h7FFF, 64'h8000_0000_0000_0000};
                                    state_q <= FPU_DONE;
                                end else if (is_inf80(rhs_val[78:0])) begin
                                    res_q   <= {eff_rb_s, 15'h7FFF, 64'h8000_0000_0000_0000};
                                    state_q <= FPU_DONE;
                                end else if (is_zero80(lhs_val[78:0]) && is_zero80(rhs_val[78:0])) begin
                                    logic zs;
                                    zs = (la_s == eff_rb_s) ? la_s : (eff_rc == 2'b01);
                                    res_q   <= {zs, 15'd0, 64'd0};
                                    state_q <= FPU_DONE;
                                end else if (is_zero80(lhs_val[78:0])) begin
                                    res_q   <= round_pack_x80(eff_rb_s, rb_e, rb_m, 1'b0, 1'b0, 1'b0, eff_rc, eff_pc);
                                    state_q <= FPU_DONE;
                                end else if (is_zero80(rhs_val[78:0])) begin
                                    res_q   <= round_pack_x80(la_s, la_e, la_m, 1'b0, 1'b0, 1'b0, eff_rc, eff_pc);
                                    state_q <= FPU_DONE;
                                end else begin
                                    // Order so (big >= small) in magnitude, align small with {g, r, t, s}
                                    logic               big_s, sm_s;
                                    logic signed [16:0] big_e, sm_e, ediff;
                                    logic [63:0]        big_m, sm_m, al_m;
                                    logic               al_g, al_r, al_t, al_s;
                                    if ((la_e > rb_e) || ((la_e == rb_e) && (la_m >= rb_m))) begin
                                        big_s = la_s;     big_e = la_e; big_m = la_m;
                                        sm_s  = eff_rb_s; sm_e  = rb_e; sm_m  = rb_m;
                                    end else begin
                                        big_s = eff_rb_s; big_e = rb_e; big_m = rb_m;
                                        sm_s  = la_s;     sm_e  = la_e; sm_m  = la_m;
                                    end
                                    ediff = big_e - sm_e;
                                    if (ediff == 17'sd0) begin
                                        al_m = sm_m; al_g = 1'b0; al_r = 1'b0; al_t = 1'b0; al_s = 1'b0;
                                    end else if (ediff >= 17'sd67) begin
                                        al_m = 64'd0; al_g = 1'b0; al_r = 1'b0; al_t = 1'b0; al_s = |sm_m;
                                    end else begin
                                        logic [6:0]  sh;
                                        logic [66:0] ev, sv, lm;
                                        sh   = ediff[6:0];
                                        ev   = {sm_m, 3'b000};
                                        sv   = ev >> sh;
                                        lm   = (67'd1 << sh) - 67'd1;
                                        al_m = sv[66:3];
                                        al_g = sv[2];
                                        al_r = sv[1];
                                        al_t = sv[0];
                                        al_s = |(ev & lm);
                                    end
                                    s_a_q    <= big_s;
                                    op_sub_q <= (big_s != sm_s);
                                    e_a_q    <= big_e;
                                    m_a_q    <= big_m;
                                    m_b_q    <= al_m;
                                    add_g_q  <= al_g;
                                    add_r_q  <= al_r;
                                    add_t_q  <= al_t;
                                    add_s_q  <= al_s;
                                    state_q  <= FPU_ADD_CALC;
                                end
                            end

                            // ---- FMUL (4-cycle 32x32 DSP48E2 multiply) ----
                            12'h320: begin
                                logic ps;
                                ps = la_s ^ rb_s;
                                if (is_nan80(lhs_val[78:0]) || is_nan80(rhs_val[78:0])) begin
                                    res_q   <= prop_nan80(lhs_val, rhs_val);
                                    state_q <= FPU_DONE;
                                end else if ((is_inf80(lhs_val[78:0]) && is_zero80(rhs_val[78:0])) ||
                                             (is_zero80(lhs_val[78:0]) && is_inf80(rhs_val[78:0]))) begin
                                    res_q   <= QNAN80;
                                    state_q <= FPU_DONE;
                                end else if (is_inf80(lhs_val[78:0]) || is_inf80(rhs_val[78:0])) begin
                                    res_q   <= {ps, 15'h7FFF, 64'h8000_0000_0000_0000};
                                    state_q <= FPU_DONE;
                                end else if (is_zero80(lhs_val[78:0]) || is_zero80(rhs_val[78:0])) begin
                                    res_q   <= {ps, 15'd0, 64'd0};
                                    state_q <= FPU_DONE;
                                end else begin
                                    s_a_q     <= ps;
                                    e_a_q     <= la_e + rb_e - 17'sd16383;
                                    m_a_q     <= la_m;
                                    m_b_q     <= rb_m;
                                    mul_acc_q <= 128'd0;
                                    state_q   <= FPU_MUL_P0;
                                end
                            end

                            // ---- FDIV (66-cycle radix-2 restoring divider) ----
                            12'h328: begin
                                logic qs;
                                qs = la_s ^ rb_s;
                                if (is_nan80(lhs_val[78:0]) || is_nan80(rhs_val[78:0])) begin
                                    res_q   <= prop_nan80(lhs_val, rhs_val);
                                    state_q <= FPU_DONE;
                                end else if ((is_inf80(lhs_val[78:0]) && is_inf80(rhs_val[78:0])) ||
                                             (is_zero80(lhs_val[78:0]) && is_zero80(rhs_val[78:0]))) begin
                                    res_q   <= QNAN80;
                                    state_q <= FPU_DONE;
                                end else if (is_inf80(lhs_val[78:0]) || is_zero80(rhs_val[78:0])) begin
                                    res_q   <= {qs, 15'h7FFF, 64'h8000_0000_0000_0000};
                                    state_q <= FPU_DONE;
                                end else if (is_zero80(lhs_val[78:0]) || is_inf80(rhs_val[78:0])) begin
                                    res_q   <= {qs, 15'd0, 64'd0};
                                    state_q <= FPU_DONE;
                                end else begin
                                    s_a_q      <= qs;
                                    div_den_q  <= {2'b00, rb_m};
                                    div_quot_q <= 65'd0;
                                    iter_q     <= 7'd66;
                                    if (la_m >= rb_m) begin
                                        div_rem_q <= {2'b00, la_m};
                                        e_a_q     <= la_e - rb_e + 17'sd16383;
                                    end else begin
                                        div_rem_q <= {1'b0, la_m, 1'b0};
                                        e_a_q     <= la_e - rb_e + 17'sd16382;
                                    end
                                    state_q <= FPU_DIV_ITER;
                                end
                            end

                            // ---- FSQRT (66-cycle radix-2 digit-by-digit sqrt) ----
                            12'h3E8: begin
                                if (is_nan80(rhs_val[78:0])) begin
                                    res_q   <= prop_nan80(rhs_val, rhs_val);
                                    state_q <= FPU_DONE;
                                end else if (is_zero80(rhs_val[78:0])) begin
                                    res_q   <= {rb_s, 15'd0, 64'd0};
                                    state_q <= FPU_DONE;
                                end else if (rb_s) begin
                                    res_q   <= QNAN80;
                                    state_q <= FPU_DONE;
                                end else if (is_inf80(rhs_val[78:0])) begin
                                    res_q   <= {1'b0, 15'h7FFF, 64'h8000_0000_0000_0000};
                                    state_q <= FPU_DONE;
                                end else begin
                                    logic signed [16:0] e_unb;
                                    e_unb = rb_e - 17'sd16383;
                                    s_a_q     <= 1'b0;
                                    sq_rem_q  <= 66'd0;
                                    sq_root_q <= 66'd0;
                                    iter_q    <= 7'd66;
                                    if (e_unb[0]) begin
                                        // Odd unbiased exponent -> radicand in [2,4): top 2 bits = {rb_m[63:62]}
                                        sq_rad_q <= {rb_m, 2'b00};
                                        e_a_q    <= ((e_unb - 17'sd1) >>> 1) + 17'sd16383;
                                    end else begin
                                        // Even unbiased exponent -> radicand in [1,2): top 2 bits = {0, rb_m[63]}
                                        sq_rad_q <= {1'b0, rb_m, 1'b0};
                                        e_a_q    <= (e_unb >>> 1) + 17'sd16383;
                                    end
                                    state_q <= FPU_SQRT_ITER;
                                end
                            end

                            // ---- Conversions (2-cycle: compute & latch -> FPU_DONE) ----
                            12'h3A0: begin res_q <= int_to_x80(rhs_val[63:0], 2'd0); state_q <= FPU_DONE; end
                            12'h3A8: begin res_q <= int_to_x80(rhs_val[63:0], 2'd1); state_q <= FPU_DONE; end
                            12'h3B0: begin res_q <= int_to_x80(rhs_val[63:0], 2'd2); state_q <= FPU_DONE; end

                            12'h380: begin res_q <= {16'd0, x80_to_int(rhs_val, 2'b11, 2'd0)}; state_q <= FPU_DONE; end
                            12'h388: begin res_q <= {16'd0, x80_to_int(rhs_val, 2'b11, 2'd1)}; state_q <= FPU_DONE; end
                            12'h390: begin res_q <= {16'd0, x80_to_int(rhs_val, 2'b11, 2'd2)}; state_q <= FPU_DONE; end

                            12'h3C0: begin res_q <= {16'd0, x80_to_int(rhs_val, eff_rc, 2'd0)}; state_q <= FPU_DONE; end
                            12'h3C8: begin res_q <= {16'd0, x80_to_int(rhs_val, eff_rc, 2'd1)}; state_q <= FPU_DONE; end
                            12'h3D0: begin res_q <= {16'd0, x80_to_int(rhs_val, eff_rc, 2'd2)}; state_q <= FPU_DONE; end

                            12'h398: begin res_q <= {48'd0, x80_to_f32(rhs_val, eff_rc)}; state_q <= FPU_DONE; end
                            12'h3B8: begin res_q <= {16'd0, x80_to_f64(rhs_val, eff_rc)}; state_q <= FPU_DONE; end

                            default: begin res_q <= QNAN80; state_q <= FPU_DONE; end
                        endcase
                    end
                end

                // ---- FADD / FSUB Normalize & Round ----
                FPU_ADD_CALC: begin
                    if (!op_sub_q) begin
                        logic [67:0] sum;
                        sum = {1'b0, m_a_q, 3'b000} + {1'b0, m_b_q, add_g_q, add_r_q, add_t_q};
                        if (sum[67]) begin
                            res_q <= round_pack_x80(s_a_q, e_a_q + 17'sd1, sum[67:4],
                                                    sum[3], sum[2], sum[1] | sum[0] | add_s_q, rc_q, pc_q);
                        end else begin
                            res_q <= round_pack_x80(s_a_q, e_a_q, sum[66:3],
                                                    sum[2], sum[1], sum[0] | add_s_q, rc_q, pc_q);
                        end
                    end else begin
                        logic [67:0] diff;
                        diff = {m_a_q, 4'b0000} - {m_b_q, add_g_q, add_r_q, add_t_q, add_s_q};
                        if (diff == 68'd0) begin
                            res_q <= {(rc_q == 2'b01), 15'd0, 64'd0};
                        end else if (diff[67:4] == 64'd0) begin
                            // Cancellation into bottom 4 bits (only possible when ediff <= 1, so t=s=0)
                            logic [63:0] nsig;
                            logic signed [16:0] nexp;
                            if (diff[3]) begin
                                nsig = {diff[3:0], 60'd0}; nexp = e_a_q - 17'sd64;
                            end else if (diff[2]) begin
                                nsig = {diff[2:0], 61'd0}; nexp = e_a_q - 17'sd65;
                            end else if (diff[1]) begin
                                nsig = {diff[1:0], 62'd0}; nexp = e_a_q - 17'sd66;
                            end else begin
                                nsig = {diff[0],   63'd0}; nexp = e_a_q - 17'sd67;
                            end
                            res_q <= round_pack_x80(s_a_q, nexp, nsig, 1'b0, 1'b0, 1'b0, rc_q, pc_q);
                        end else begin
                            logic [6:0]  lz;
                            logic [67:0] norm;
                            lz    = clz64(diff[67:4]);
                            norm  = diff << lz;
                            res_q <= round_pack_x80(s_a_q, e_a_q - $signed({10'd0, lz}),
                                                    norm[67:4], norm[3], norm[2], norm[1] | norm[0], rc_q, pc_q);
                        end
                    end
                    state_q <= FPU_DONE;
                end

                // ---- FMUL 4-cycle 32x32 DSP48E2 partial products ----
                FPU_MUL_P0: begin
                    mul_acc_q <= {64'd0, 64'(m_a_q[31:0]) * 64'(m_b_q[31:0])};
                    state_q   <= FPU_MUL_P1;
                end
                FPU_MUL_P1: begin
                    mul_acc_q <= mul_acc_q + {32'd0, 64'(m_a_q[31:0]) * 64'(m_b_q[63:32]), 32'd0};
                    state_q   <= FPU_MUL_P2;
                end
                FPU_MUL_P2: begin
                    mul_acc_q <= mul_acc_q + {32'd0, 64'(m_a_q[63:32]) * 64'(m_b_q[31:0]), 32'd0};
                    state_q   <= FPU_MUL_P3;
                end
                FPU_MUL_P3: begin
                    logic [127:0] prod;
                    prod = mul_acc_q + {64'(m_a_q[63:32]) * 64'(m_b_q[63:32]), 64'd0};
                    if (prod[127]) begin
                        res_q <= round_pack_x80(s_a_q, e_a_q + 17'sd1, prod[127:64],
                                                prod[63], prod[62], |prod[61:0], rc_q, pc_q);
                    end else begin
                        res_q <= round_pack_x80(s_a_q, e_a_q, prod[126:63],
                                                prod[62], prod[61], |prod[60:0], rc_q, pc_q);
                    end
                    state_q <= FPU_DONE;
                end

                // ---- FDIV 66-cycle radix-2 restoring iteration ----
                FPU_DIV_ITER: begin
                    logic [65:0] r_next;
                    logic        qbit;
                    if (div_rem_q >= div_den_q) begin
                        r_next = div_rem_q - div_den_q;
                        qbit   = 1'b1;
                    end else begin
                        r_next = div_rem_q;
                        qbit   = 1'b0;
                    end
                    if (iter_q == 7'd1) begin
                        logic [65:0] q_final;
                        q_final = {div_quot_q[64:0], qbit};
                        res_q   <= round_pack_x80(s_a_q, e_a_q, q_final[65:2],
                                                  q_final[1], q_final[0], (r_next != 66'd0),
                                                  rc_q, pc_q);
                        state_q <= FPU_DONE;
                    end else begin
                        div_rem_q  <= {r_next[64:0], 1'b0};
                        div_quot_q <= {div_quot_q[63:0], qbit};
                        iter_q     <= iter_q - 7'd1;
                    end
                end

                // ---- FSQRT 66-cycle radix-2 restoring digit-by-digit iteration ----
                FPU_SQRT_ITER: begin
                    logic [67:0] rem_sh, trial, rem_next;
                    logic        qbit;
                    rem_sh = {sq_rem_q, sq_rad_q[65:64]};
                    trial  = {sq_root_q, 2'b01};
                    if (rem_sh >= trial) begin
                        rem_next = rem_sh - trial;
                        qbit     = 1'b1;
                    end else begin
                        rem_next = rem_sh;
                        qbit     = 1'b0;
                    end
                    if (iter_q == 7'd1) begin
                        logic [65:0] root_final;
                        root_final = {sq_root_q[64:0], qbit};
                        res_q   <= round_pack_x80(1'b0, e_a_q, root_final[65:2],
                                                  root_final[1], root_final[0], (rem_next != 68'd0),
                                                  rc_q, pc_q);
                        state_q <= FPU_DONE;
                    end else begin
                        sq_rem_q  <= rem_next[65:0];
                        sq_rad_q  <= {sq_rad_q[63:0], 2'b00};
                        sq_root_q <= {sq_root_q[64:0], qbit};
                        iter_q    <= iter_q - 7'd1;
                    end
                end

                FPU_DONE: begin
                    if (retire_i) begin
                        state_q <= FPU_IDLE;
                    end
                end

                default: state_q <= FPU_IDLE;
            endcase

            // 2. Architectural FP Register File, Control Word, and Status Word updates on retire
            if (retire_i) begin
                logic        alu_we;
                logic [4:0]  alu_widx;
                logic [79:0] alu_wval;
                logic [79:0] lsu_wval;
                logic [15:0] nxt_ctrl;
                logic [31:0] nxt_stat;

                alu_we   = (state_q == FPU_DONE) || (alu1_is_fpu_o && fast_writes_fp);
                alu_widx = (state_q == FPU_DONE) ? dst_q : d5;
                alu_wval = (state_q == FPU_DONE) ? res_q : fast_res_val;

                // Format LSU FP write data according to mode
                unique case (lsu_fp_wmode_i)
                    3'd0: lsu_wval = lsu_fp_wdata_i;                                          // raw 80-bit
                    3'd1: lsu_wval = {16'h0000, lsu_fp_wdata_i[63:0]};                        // low64, hi=0
                    3'd2: lsu_wval = {fp_reg_q[lsu_fp_widx_i][79:64], lsu_fp_wdata_i[63:0]};  // low64, keep hi
                    3'd3: lsu_wval = {lsu_fp_wdata_i[15:0], fp_reg_q[lsu_fp_widx_i][63:0]};   // hi16, keep lo
                    3'd4: lsu_wval = f32_to_x80(lsu_fp_wdata_i[31:0]);                        // binary32 -> x80
                    3'd5: lsu_wval = f64_to_x80(lsu_fp_wdata_i[63:0]);                        // binary64 -> x80
                    3'd6: lsu_wval = {16'hFFFF, lsu_fp_wdata_i[63:0]};                        // MMX tag 0xFFFF
                    default: lsu_wval = lsu_fp_wdata_i;
                endcase

                nxt_ctrl = lsu_ctrl_we_i ? lsu_ctrl_wdata_i : fp_ctrl_q;
                if (lsu_stat_we_i) begin
                    nxt_stat = lsu_stat_hi_only_i
                             ? {lsu_stat_wdata_i[15:0], fp_stat_q[15:0]}
                             : lsu_stat_wdata_i;
                end else if (alu1_is_fpu_o && fast_writes_stat) begin
                    nxt_stat = fast_stat_val;
                end else begin
                    nxt_stat = fp_stat_q;
                end

                if (alu_we)      fp_reg_q[alu_widx]      <= alu_wval;
                if (lsu_fp_we_i) fp_reg_q[lsu_fp_widx_i] <= lsu_wval;
                if (lsu_ctrl_we_i) fp_ctrl_q <= nxt_ctrl;
                if (lsu_stat_we_i || (alu1_is_fpu_o && fast_writes_stat)) fp_stat_q <= nxt_stat;

                if (commit_i) begin
                    if (fp_dirty_q) begin
                        fp_ctrl_sh_q <= fp_ctrl_q;
                        fp_stat_sh_q <= fp_stat_q;
                        for (int i = 0; i < 32; i++) begin
                            fp_shadow_q[i] <= fp_reg_q[i];
                        end
                        fp_dirty_q <= 1'b0;
                    end
                    if (alu_we)      fp_shadow_q[alu_widx]      <= alu_wval;
                    if (lsu_fp_we_i) fp_shadow_q[lsu_fp_widx_i] <= lsu_wval;
                    if (lsu_ctrl_we_i) fp_ctrl_sh_q <= nxt_ctrl;
                    if (lsu_stat_we_i || (alu1_is_fpu_o && fast_writes_stat)) fp_stat_sh_q <= nxt_stat;
                end else if (alu_we || lsu_fp_we_i || lsu_ctrl_we_i ||
                             lsu_stat_we_i || (alu1_is_fpu_o && fast_writes_stat)) begin
                    fp_dirty_q <= 1'b1;
                end
            end else if (commit_i && fp_dirty_q) begin
                // Standalone commit safeguard
                fp_ctrl_sh_q <= fp_ctrl_q;
                fp_stat_sh_q <= fp_stat_q;
                for (int i = 0; i < 32; i++) begin
                    fp_shadow_q[i] <= fp_reg_q[i];
                end
                fp_dirty_q <= 1'b0;
            end
        end
    end

    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_fpu;
    assign unused_fpu = |{QNAN32, QNAN64, s_b_q, e_b_q};
    /* verilator lint_on UNUSEDSIGNAL */

endmodule
