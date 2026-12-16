// SPDX-License-Identifier: GPL-3.0-or-later
// Verilator testbench for tm5_core supporting:
//   1. Strict TM5T fixture ABI (exact JSON output matching qemu-system-tm5 -M tm5-test)
//   2. Dedicated 1-cycle hardware shadow RF & GSB rollback self-test (--test-rollback)
//   3. Stage-2 native TM5 VLIW RV32GC+Sv32+OpenSBI CMS execution (--stage2)

#include "Vtm5_core.h"
#include "verilated.h"
#if VM_TRACE
#include "verilated_vcd_c.h"
#endif

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr uint32_t TM5_HEADER_BYTES = 296;
constexpr uint32_t TM5_LIMIT        = 0x200000U;
constexpr uint32_t TM5_NOP          = 0x14B00000U;

const char *stop_name(uint8_t code) {
    switch (code) {
    case 1:  return "boundary";
    case 2:  return "budget";
    case 3:  return "unmapped";
    case 4:  return "pc-alignment";
    case 5:  return "uninitialized-register";
    case 6:  return "destination";
    case 7:  return "uninitialized-link";
    case 8:  return "link-collision";
    case 9:  return "flags-collision";
    case 10: return "uninitialized-flags";
    case 11: return "unknown-alu";
    case 12: return "unmodeled-csr";
    case 13: return "unconsumed-literal";
    case 14: return "unknown-lsu";
    case 15: return "alignment";
    case 16: return "memory-space";
    case 17: return "store-limit";
    case 18: return "unknown-branch";
    case 19: return "condition";
    case 20: return "pc-overflow";
    default: return "unknown";
    }
}

inline uint32_t rd32_le(const std::vector<uint8_t> &buf, size_t off) {
    if (off + 4 > buf.size()) {
        return 0;
    }
    uint32_t v;
    std::memcpy(&v, buf.data() + off, sizeof(v));
    return v;
}

inline uint64_t rd64_le(const std::vector<uint8_t> &buf, size_t off) {
    return static_cast<uint64_t>(rd32_le(buf, off))
         | (static_cast<uint64_t>(rd32_le(buf, off + 4)) << 32);
}

inline void wr32_le_strb(std::vector<uint8_t> &buf, size_t off, uint32_t v, uint8_t strb) {
    if (off + 4 > buf.size()) {
        return;
    }
    if (strb == 0x0FU) {
        std::memcpy(buf.data() + off, &v, sizeof(v));
        return;
    }
    for (int b = 0; b < 4; b++) {
        if (strb & (1U << b)) {
            buf[off + b] = static_cast<uint8_t>((v >> (b * 8)) & 0xFFU);
        }
    }
}

void wr32_le(std::vector<uint8_t> &buf, size_t off, uint32_t v) {
    wr32_le_strb(buf, off, v, 0x0F);
}

bool read_file_bytes(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return false;
    }
    std::streamsize sz = in.tellg();
    in.seekg(0, std::ios::beg);
    if (sz < 0) {
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    return sz == 0 || static_cast<bool>(in.read(reinterpret_cast<char *>(out.data()), sz));
}

struct SimHarness {
    Vtm5_core       dut;
#if VM_TRACE
    VerilatedVcdC  *vcd = nullptr;
    uint64_t        sim_time = 0;
#endif

    std::vector<uint8_t> code;
    std::vector<uint8_t> rom;
    std::vector<uint8_t> ram;
    std::vector<uint8_t> guest;

    // Synchronous 1-cycle BRAM response registers
    bool     imem_rv = false;
    uint32_t imem_d[4] = {0, 0, 0, 0};
    bool     rom_rv = false;
    uint32_t rom_d = 0;
    bool     dmem_rv = false;
    uint32_t dmem_d = 0;

    // Stage-2 ISA I/O state
    bool        io_exit_seen = false;
    uint8_t     io_exit_code = 0;
    std::string uart_out;
    bool        echo_uart = false;

    ~SimHarness() {
#if VM_TRACE
        if (vcd) {
            vcd->close();
            delete vcd;
        }
#endif
    }

    void enable_vcd(const std::string &path) {
#if VM_TRACE
        Verilated::traceEverOn(true);
        vcd = new VerilatedVcdC();
        dut.trace(vcd, 99);
        vcd->open(path.c_str());
#else
        (void)path;
        std::fprintf(stderr, "warning: VCD requested but built without TRACE=1\n");
#endif
    }

    void drive_bram_inputs() {
        dut.imem_req_ready_i = 1;
        dut.imem_rvalid_i    = imem_rv ? 1 : 0;
        for (int i = 0; i < 4; i++) {
            dut.imem_rdata_i[i] = imem_d[i];
        }
        dut.rom_rd_rvalid_i  = rom_rv ? 1 : 0;
        dut.rom_rd_rdata_i   = rom_d;
        dut.dmem_rd_rvalid_i = dmem_rv ? 1 : 0;
        dut.dmem_rd_rdata_i  = dmem_d;
        dut.dmem_wr_ready_i  = 1;
    }

    void tick() {
        drive_bram_inputs();
        dut.clk_i = 0;
        dut.eval();
#if VM_TRACE
        if (vcd) {
            vcd->dump(sim_time++);
        }
#endif

        // Sample pipelined core requests right before rising edge
        const bool     do_imem   = dut.imem_req_o != 0;
        const uint32_t imem_off  = dut.imem_off_o;
        const bool     do_rom    = dut.rom_rd_req_o != 0;
        const uint32_t rom_off   = dut.rom_rd_off_o;
        const bool     do_dmem   = dut.dmem_rd_req_o != 0;
        const bool     dmem_g    = dut.dmem_rd_is_guest_o != 0;
        const uint32_t dmem_off  = dut.dmem_rd_off_o;
        const bool     do_wr     = dut.dmem_wr_valid_o && dut.dmem_wr_ready_i;
        const bool     wr_g      = dut.dmem_wr_is_guest_o != 0;
        const uint32_t wr_off    = dut.dmem_wr_off_o;
        const uint32_t wr_data   = dut.dmem_wr_data_o;
        const uint8_t  wr_strb   = dut.dmem_wr_strb_o;
        const bool     do_io     = dut.io_wr_valid_o != 0;
        const uint16_t io_port   = dut.io_wr_port_o;
        const uint8_t  io_data   = dut.io_wr_data_o;

        dut.clk_i = 1;
        dut.eval();
#if VM_TRACE
        if (vcd) {
            vcd->dump(sim_time++);
        }
#endif

        // Write-first BRAM semantics: commit write before latching same-cycle read
        if (do_wr) {
            wr32_le_strb(wr_g ? guest : ram, wr_off, wr_data, wr_strb);
        }
        if (do_io) {
            if (io_port == 0x03F8U) {
                uart_out.push_back(static_cast<char>(io_data));
                if (echo_uart) {
                    std::fputc(io_data, stdout);
                    std::fflush(stdout);
                }
            } else if (io_port == 0x00F4U) {
                io_exit_seen = true;
                io_exit_code = io_data;
            }
        }

        // Latch 1-cycle synchronous read responses
        imem_rv = do_imem;
        if (do_imem) {
            for (int i = 0; i < 4; i++) {
                imem_d[i] = rd32_le(code, static_cast<size_t>(imem_off) + 4U * i);
            }
        }
        rom_rv = do_rom;
        if (do_rom) {
            rom_d = rd32_le(rom, rom_off);
        }
        dmem_rv = do_dmem;
        if (do_dmem) {
            dmem_d = rd32_le(dmem_g ? guest : ram, dmem_off);
        }
    }

    void reset() {
        dut.rst_ni          = 0;
        dut.start_i         = 0;
        dut.rollback_i      = 0;
        dut.rollback_halt_i = 0;
        dut.cfg_stage2_en_i = 0;
        dut.seed_we_i       = 0;
        dut.seed_idx_i      = 0;
        dut.seed_val_i      = 0;
        dut.seed_init_i     = 0;
        dut.dbg_reg_idx_i   = 0;
        imem_rv = rom_rv = dmem_rv = false;
        io_exit_seen = false;
        for (int i = 0; i < 4; i++) {
            tick();
        }
        dut.rst_ni = 1;
        tick();
    }

    void seed_reg(uint8_t idx, uint32_t val, bool init) {
        dut.seed_we_i   = 1;
        dut.seed_idx_i  = idx;
        dut.seed_val_i  = val;
        dut.seed_init_i = init ? 1 : 0;
        tick();
        dut.seed_we_i = 0;
    }

    uint32_t read_reg(uint8_t idx) {
        dut.dbg_reg_idx_i = idx;
        dut.eval();
        return dut.dbg_reg_val_o;
    }

    void pulse_start(bool stage2, uint32_t start, uint32_t code_len, uint32_t entry, uint32_t stop,
                     uint64_t budget, uint32_t rom_base, uint32_t rom_len,
                     uint32_t ram_base, uint32_t ram_len, uint32_t guest_len) {
        dut.cfg_stage2_en_i = stage2 ? 1 : 0;
        dut.entry_pc_i      = entry;
        dut.stop_pc_i       = stop;
        dut.budget_i        = budget;
        dut.code_start_i    = start;
        dut.code_end_i      = start + code_len;
        dut.rom_base_i      = rom_base;
        dut.rom_len_i       = rom_len;
        dut.ram_base_i      = ram_base;
        dut.ram_len_i       = ram_len;
        dut.guest_len_i     = guest_len;
        dut.start_i         = 1;
        tick();
        dut.start_i         = 0;
    }

    void pulse_rollback(bool halt_after) {
        imem_rv = rom_rv = dmem_rv = false;
        dut.rollback_i      = 1;
        dut.rollback_halt_i = halt_after ? 1 : 0;
        tick();
        dut.rollback_i      = 0;
        dut.rollback_halt_i = 0;
    }
};

// Dedicated RTL self-test for 1-cycle hardware shadow register file + GSB rollback.
int run_rollback_selftest(const std::string &vcd_path) {
    SimHarness sim;
    if (!vcd_path.empty()) {
        sim.enable_vcd(vcd_path);
    }

    auto emit_pair = [&](uint32_t a, uint32_t b) {
        size_t pos = sim.code.size();
        sim.code.resize(pos + 8);
        wr32_le(sim.code, pos + 0, a);
        wr32_le(sim.code, pos + 4, b);
    };
    auto imm_atom = [](uint32_t op, uint32_t d, uint32_t x, int8_t imm) -> uint32_t {
        return (op << 20) | (d << 14) | (x << 8) | static_cast<uint8_t>(imm);
    };
    auto rr_atom = [](uint32_t op, uint32_t d, uint32_t x, uint32_t y) -> uint32_t {
        return (op << 20) | (d << 14) | (x << 8) | (y << 2) | 3U;
    };

    // PC 0x00 (commit=1): r0 = 0x11112222
    emit_pair(0x11112222U, 0xC0000000U | imm_atom(0x183, 0, 63, 0));
    // PC 0x08 (commit=1): store RAM[0] = r0; ALU1 r1 = 0x10
    emit_pair(imm_atom(0x103, 1, 63, 0x10), 0xA0000000U | rr_atom(0x044, 28, 0, 63));
    // PC 0x10 (commit=1): bl 0x18 (link=0x18); ALU0 cmp r1, 0x10 (Z=1 -> flags=0x11)
    emit_pair(0x82000003U, 0xE0000000U | imm_atom(0x173, 62, 1, 0x10));
    // PC 0x18 (commit=0): r0 = 0xBAD00001
    emit_pair(0xBAD00001U, 0x40000000U | imm_atom(0x183, 0, 63, 0));
    // PC 0x20 (commit=0): speculative store RAM[0]=r0; ALU1 r3=4
    emit_pair(imm_atom(0x103, 3, 63, 4), 0x20000000U | rr_atom(0x044, 28, 0, 63));
    // PC 0x28 (commit=0): speculative store RAM[4]=r0; ALU1 r1=99
    emit_pair(imm_atom(0x103, 1, 63, 99), 0x20000000U | rr_atom(0x044, 28, 0, 3));
    // PC 0x30 (commit=0): speculative load r2 = RAM[0] (must forward 0xBAD00001 from GSB!)
    //                     ALU1 cmp r1, 0 (clears Z -> flags=0x10)
    emit_pair(imm_atom(0x173, 62, 1, 0), 0x20000000U | rr_atom(0x050, 2, 20, 63));
    // PC 0x38 (commit=0): deliberate fault (unknown-alu)
    emit_pair(TM5_NOP, 0x40000000U | 0x1FF00000U);

    sim.ram.assign(16, 0);
    sim.reset();
    sim.pulse_start(false, 0, static_cast<uint32_t>(sim.code.size()), 0,
                    static_cast<uint32_t>(sim.code.size()), 100, 0, 0, 0, 16, 0);

    uint64_t guard = 0;
    while (!sim.dut.halted_o && guard++ < 1000) {
        sim.tick();
    }

    bool ok = true;
    auto expect = [&](bool cond, const char *msg) {
        if (!cond) {
            std::fprintf(stderr, "FAIL rollback-selftest: %s\n", msg);
            ok = false;
        }
    };

    expect(sim.dut.halted_o == 1, "expected halt at speculative fault");
    expect(sim.dut.stop_code_o == 11, "expected unknown-alu stop code");
    expect(sim.dut.pc_o == 0x38U, "expected fault pc=0x38");
    expect(sim.dut.commits_o == 3, "expected 3 commits before speculative region");
    expect(sim.dut.pending_o == 2, "expected 2 pending speculative stores");
    expect(sim.read_reg(0) == 0xBAD00001U, "expected speculative r0=0xBAD00001");
    expect(sim.read_reg(1) == 99U, "expected speculative r1=99");
    expect(sim.read_reg(2) == 0xBAD00001U, "expected GSB forwarded load r2=0xBAD00001");
    expect(sim.dut.flags_o == 0x10U, "expected speculative flags=0x10 (Z=0)");
    expect(rd32_le(sim.ram, 0) == 0x11112222U, "backing RAM[0] must remain committed 0x11112222");
    expect(rd32_le(sim.ram, 4) == 0x00000000U, "backing RAM[4] must remain untouched 0");

    sim.pulse_rollback(true);
    sim.dut.eval();

    expect(sim.dut.pc_o == 0x18U, "post-rollback pc must restore to 0x18");
    expect(sim.dut.pending_o == 0, "post-rollback GSB pending must flush to 0");
    expect(sim.read_reg(0) == 0x11112222U, "post-rollback r0 must restore to 0x11112222");
    expect(sim.read_reg(1) == 0x10U, "post-rollback r1 must restore to 0x10");
    expect((sim.dut.init_mask_o & (1ULL << 2)) == 0, "post-rollback r2 must revert to uninitialized");
    expect((sim.dut.init_mask_o & (1ULL << 3)) == 0, "post-rollback r3 must revert to uninitialized");
    expect(sim.dut.flags_o == 0x11U, "post-rollback flags must restore to 0x11 (Z=1)");
    expect(sim.dut.link_valid_o == 1 && sim.dut.link_o == 0x18U, "post-rollback link must restore to 0x18");
    expect(rd32_le(sim.ram, 0) == 0x11112222U, "post-rollback RAM[0] must remain 0x11112222");
    expect(rd32_le(sim.ram, 4) == 0x00000000U, "post-rollback RAM[4] must remain 0");

    if (!ok) {
        return 1;
    }

    // Part 2: Verify 1-cycle rollback of shadowed Sony CSRs (csr[0], csr[16], local[0x84])
    // and 80-bit FP register f0 + fp_control!
    {
        SimHarness ext;
        auto ep = [&](uint32_t a, uint32_t b) {
            size_t pos = ext.code.size();
            ext.code.resize(pos + 8);
            wr32_le(ext.code, pos + 0, a);
            wr32_le(ext.code, pos + 4, b);
        };
        auto alu1_b = [&](uint32_t a1, bool commit) {
            ep(a1, (commit ? 0xC0000000U : 0x40000000U) | TM5_NOP);
        };
        auto lsu_b = [&](uint32_t lsu_w, bool commit) {
            ep(TM5_NOP, (commit ? 0xA0000000U : 0x20000000U) | lsu_w);
        };
        auto wrcsr = [](uint32_t idx, uint32_t y) { return (0x468U << 20) | (idx << 8) | (y << 2) | 3U; };
        auto rdcsr = [](uint32_t d, uint32_t idx) { return (0x460U << 20) | (d << 14) | (idx << 8) | 3U; };
        auto wrloc = [](uint32_t idx, uint32_t x) { return (0x047U << 20) | (13U << 14) | (x << 8) | (idx & 255U); };
        auto rdloc = [](uint32_t d, uint32_t idx) { return (0x043U << 20) | (d << 14) | (5U << 8) | (idx & 255U); };

        // PC 0x00..0x20 (committed): seed csr[0]=0x246, csr[16]=0x10, local[0x84]=0xCAFE, f0=100 (int32->x80)
        ep(0x00000246U, 0xC0000000U | imm_atom(0x183, 1, 63, 0));           // r1 = 0x246
        alu1_b(wrcsr(0, 1), true);                                          // csr[0] = 0x246 (commit)
        ep(0x00000010U, 0xC0000000U | imm_atom(0x183, 2, 63, 0));           // r2 = 0x10
        alu1_b(wrcsr(16, 2), true);                                         // csr[16] = 0x10 (commit)
        ep(0xCAFE0001U, 0xC0000000U | imm_atom(0x183, 3, 63, 0));           // r3 = 0xCAFE0001
        lsu_b(wrloc(0x84, 3), true);                                        // local[0x84] = r3 (commit)
        ep(0x00000064U, 0xC0000000U | imm_atom(0x183, 4, 63, 0));           // r4 = 100
        lsu_b(wrloc(0x10, 4), true);                                        // local[0x10] = 100
        lsu_b((0x08AU << 20) | (0U << 14) | (5U << 8) | 0x10U, true);       // f0.lo = local[0x10] (100)
        alu1_b((0x3A8U << 20) | (0U << 14) | (0U << 8) | (0U << 2), true);  // f0 = int32_to_x80(f0) = 100.0 (commit!)

        // Speculative region (commit=0): clobber csr[0], csr[16], local[0x84], f0 = 999.0, then fault!
        ep(0xDEAD0000U, 0x40000000U | imm_atom(0x183, 5, 63, 0));
        alu1_b(wrcsr(0, 5), false);                                         // spec csr[0] = 0xDEAD0000
        alu1_b(wrcsr(16, 5), false);                                        // spec csr[16] = 0xDEAD0000
        lsu_b(wrloc(0x84, 5), false);                                       // spec local[0x84] = 0xDEAD0000
        ep(0x000003E7U, 0x40000000U | imm_atom(0x183, 6, 63, 0));           // r6 = 999
        lsu_b(wrloc(0x10, 6), false);
        lsu_b((0x08AU << 20) | (0U << 14) | (5U << 8) | 0x10U, false);      // spec f0 = 999
        alu1_b((0x3A8U << 20) | (0U << 14) | (0U << 8) | (0U << 2), false); // spec f0 = 999.0
        ep(TM5_NOP, 0x40000000U | 0x1FF00000U);                             // deliberate fault!

        // Tail readback block (entered via direct jump after rollback check!)
        uint32_t readback_pc = static_cast<uint32_t>(ext.code.size());
        alu1_b(rdcsr(10, 0), true);                                         // r10 = csr[0]
        alu1_b(rdcsr(11, 16), true);                                        // r11 = csr[16]
        lsu_b(rdloc(12, 0x84), true);                                       // r12 = local[0x84]
        alu1_b((0x388U << 20) | (1U << 14) | (0U << 8) | (0U << 2), true);  // f1 = fistt32(f0)
        lsu_b((0x08EU << 20) | (13U << 14) | (1U << 8) | 0x12U, true);      // local[0x12] = f1.lo
        lsu_b(rdloc(13, 0x12), true);                                       // r13 = local[0x12] (expect 100!)

        // Run until speculative fault, then rollback, then overwrite speculative PC with jump to readback_pc!
        uint32_t spec_start_pc = 10U * 8U;
        ext.ram.assign(16, 0);
        ext.reset();
        ext.pulse_start(true, 0, static_cast<uint32_t>(ext.code.size()), 0,
                        static_cast<uint32_t>(ext.code.size()), 200, 0, 0, 0, 16, 0);
        uint64_t g2 = 0;
        while (!ext.dut.halted_o && g2++ < 2000) ext.tick();
        expect(ext.dut.halted_o == 1 && ext.dut.stop_code_o == 11, "ext rollback: expected fault");

        // Patch spec_start_pc to branch directly to readback_pc, then 1-cycle rollback & resume!
        wr32_le(ext.code, spec_start_pc + 0, 0x80000000U | (readback_pc >> 3));
        wr32_le(ext.code, spec_start_pc + 4, 0xE0000000U | TM5_NOP);
        ext.pulse_rollback(false);
        g2 = 0;
        while (!ext.dut.halted_o && g2++ < 2000) ext.tick();

        expect(ext.dut.stop_code_o == 1, "ext rollback: expected boundary stop after resume");
        expect(ext.read_reg(10) == 0x00000246U, "ext rollback: csr[0] must restore to 0x246");
        expect(ext.read_reg(11) == 0x00000010U, "ext rollback: csr[16] must restore to 0x10");
        expect(ext.read_reg(12) == 0xCAFE0001U, "ext rollback: local[0x84] must restore to 0xCAFE0001");
        expect(ext.read_reg(13) == 100U, "ext rollback: f0 must restore to 100.0");
    }

    if (ok) {
        std::printf("rollback-selftest PASS (1-cycle shadow RF + GSB + CSR + x87 FP verified, cycles=%llu)\n",
                    static_cast<unsigned long long>(sim.dut.cycles_o));
        return 0;
    }
    return 1;
}

int run_stage2(const std::string &cms_path, const std::string &rv32_path,
               const std::string &initrd_path, const std::string &fdt_path,
               uint32_t rv32_load, uint32_t rv32_entry, uint32_t initrd_load,
               uint32_t rv32_fdt_pa, uint64_t budget, const std::string &vcd_path,
               bool echo_uart, const std::string &stop_marker, uint64_t progress_step) {
    constexpr uint32_t STAGE2_CODE_BASE = 0x00400000U;
    constexpr uint32_t CMS_RAM_SIZE     = 0x00600000U; // 6 MiB CMS RAM (code, stack, state, TLBs)
    constexpr uint32_t GUEST_RAM_SIZE   = 0x04000000U; // 64 MiB guest DRAM (VGA + 32 MiB RV32 RAM)
    constexpr uint32_t RV_RAM_OFF       = 0x7F000000U; // rv_phys 0x80000000 -> guest_phys 0x01000000

    SimHarness sim;
    sim.echo_uart = echo_uart;
    if (!vcd_path.empty()) {
        sim.enable_vcd(vcd_path);
    }

    if (!read_file_bytes(cms_path, sim.code) || sim.code.empty()) {
        std::fprintf(stderr, "stage2: cannot read CMS binary: %s\n", cms_path.c_str());
        return 1;
    }

    std::vector<uint8_t> rv_img;
    if (!read_file_bytes(rv32_path, rv_img) || rv_img.empty()) {
        std::fprintf(stderr, "stage2: cannot read RV32 binary: %s\n", rv32_path.c_str());
        return 1;
    }

    sim.ram.assign(CMS_RAM_SIZE, 0);
    sim.guest.assign(GUEST_RAM_SIZE, 0);

    uint32_t guest_load = rv32_load - RV_RAM_OFF;
    if (static_cast<uint64_t>(guest_load) + rv_img.size() > sim.guest.size()) {
        std::fprintf(stderr, "stage2: RV32 image exceeds guest RAM\n");
        return 1;
    }
    std::memcpy(sim.guest.data() + guest_load, rv_img.data(), rv_img.size());

    if (!initrd_path.empty()) {
        std::vector<uint8_t> initrd_img;
        if (!read_file_bytes(initrd_path, initrd_img)) {
            std::fprintf(stderr, "stage2: cannot read initrd: %s\n", initrd_path.c_str());
            return 1;
        }
        uint32_t initrd_off = initrd_load - RV_RAM_OFF;
        if (static_cast<uint64_t>(initrd_off) + initrd_img.size() > sim.guest.size()) {
            std::fprintf(stderr, "stage2: initrd exceeds guest RAM\n");
            return 1;
        }
        std::memcpy(sim.guest.data() + initrd_off, initrd_img.data(), initrd_img.size());
    }

    if (!fdt_path.empty()) {
        std::vector<uint8_t> fdt_img;
        if (!read_file_bytes(fdt_path, fdt_img)) {
            std::fprintf(stderr, "stage2: cannot read FDT: %s\n", fdt_path.c_str());
            return 1;
        }
        uint32_t fdt_off = rv32_fdt_pa - RV_RAM_OFF;
        if (static_cast<uint64_t>(fdt_off) + fdt_img.size() > sim.guest.size()) {
            std::fprintf(stderr, "stage2: FDT exceeds guest RAM\n");
            return 1;
        }
        std::memcpy(sim.guest.data() + fdt_off, fdt_img.data(), fdt_img.size());
    }

    sim.reset();
    sim.seed_reg(40, rv32_entry, true);
    sim.seed_reg(41, rv32_fdt_pa, true);

    sim.pulse_start(true, STAGE2_CODE_BASE, static_cast<uint32_t>(sim.code.size()),
                    STAGE2_CODE_BASE, 0xFFFFF000U, budget,
                    0, 0, 0, CMS_RAM_SIZE, GUEST_RAM_SIZE);

    auto t0 = std::chrono::steady_clock::now();
    bool marker_hit = false;
    size_t last_uart_sz = 0;
    uint64_t next_prog = progress_step;
    while (!sim.dut.halted_o && !sim.io_exit_seen && !marker_hit) {
        sim.tick();
        if (progress_step && sim.dut.cycles_o >= next_prog) {
            next_prog += progress_step;
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double mcps = el > 0.0 ? (static_cast<double>(sim.dut.cycles_o) / 1e6) / el : 0.0;
            std::fprintf(stderr,
                         "[prog] cyc=%lluM bnd=%lluM rv_pc=0x%08x sepc=0x%08x scause=0x%08x "
                         "uart=%zuB %.2f Mcyc/s (%.1fs)\n",
                         static_cast<unsigned long long>(sim.dut.cycles_o / 1000000ULL),
                         static_cast<unsigned long long>(sim.dut.bundles_o / 1000000ULL),
                         sim.read_reg(16),
                         rd32_le(sim.ram, 0x00440094U),
                         rd32_le(sim.ram, 0x00440098U),
                         sim.uart_out.size(), mcps, el);
            std::fflush(stderr);
        }
        if (!stop_marker.empty() && sim.uart_out.size() != last_uart_sz) {
            last_uart_sz = sim.uart_out.size();
            if (sim.uart_out.find(stop_marker) != std::string::npos) {
                marker_hit = true;
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();

    // Extract first 80 chars of VGA text row 0 (0x000B8000) for verification
    std::string vga_row0;
    for (int c = 0; c < 80; c++) {
        uint8_t ch = sim.guest[0x000B8000U + 2U * c];
        if (ch >= 0x20 && ch < 0x7F) {
            vga_row0.push_back(static_cast<char>(ch));
        }
    }
    while (!vga_row0.empty() && vga_row0.back() == ' ') {
        vga_row0.pop_back();
    }

    const uint64_t bundles = sim.dut.bundles_o;
    const uint64_t commits = sim.dut.commits_o;
    const uint64_t cycles  = sim.dut.cycles_o;
    const double   cpb     = bundles ? static_cast<double>(cycles) / static_cast<double>(bundles) : 0.0;
    const double   kcps    = secs > 0.0 ? (static_cast<double>(cycles) / 1e3) / secs : 0.0;

    std::fprintf(stderr,
                 "stage2-rtl: exit=%s code=%u pc=0x%08x rv_pc=0x%08x scause=0x%08x stval=0x%08x "
                 "sepc=0x%08x bundles=%llu commits=%llu cycles=%llu "
                 "cpb=%.3f wall=%.3fs (%.1f kcyc/s)\n",
                 marker_hit ? "marker" : (sim.io_exit_seen ? "io-0xf4" : stop_name(sim.dut.stop_code_o)),
                 marker_hit ? 0 : (sim.io_exit_seen ? sim.io_exit_code : sim.dut.stop_code_o),
                 sim.dut.pc_o,
                 sim.read_reg(16),
                 rd32_le(sim.ram, 0x00440098U),
                 rd32_le(sim.ram, 0x0044009CU),
                 rd32_le(sim.ram, 0x00440094U),
                 static_cast<unsigned long long>(bundles),
                 static_cast<unsigned long long>(commits),
                 static_cast<unsigned long long>(cycles),
                 cpb, secs, kcps);
    if (!vga_row0.empty()) {
        std::fprintf(stderr, "stage2-vga0: \"%s\"\n", vga_row0.c_str());
    }
    if (!echo_uart) {
        std::fwrite(sim.uart_out.data(), 1, sim.uart_out.size(), stdout);
        std::fflush(stdout);
    }

    return (marker_hit || (sim.io_exit_seen && sim.io_exit_code == 0)) ? 0 : 2;
}

} // namespace

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);

    bool        show_stats = false;
    bool        test_rollback = false;
    bool        stage2_mode = false;
    bool        sony_fixture = false;
    bool        echo_uart = false;
    std::string fixture_path;
    std::string stage2_cms_path;
    std::string rv32_path;
    std::string initrd_path;
    std::string fdt_path;
    std::string vcd_path;
    std::string stop_marker;
    uint32_t    rv32_load   = 0x80400000U;
    uint32_t    rv32_entry  = 0x80400000U;
    uint32_t    initrd_load = 0x806A3000U;
    uint32_t    rv32_fdt_pa   = 0x81F00000U;
    uint64_t    budget        = 500000000ULL;
    uint64_t    progress_step = 0;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--stats") {
            show_stats = true;
        } else if (arg == "--test-rollback") {
            test_rollback = true;
        } else if (arg == "--sony") {
            sony_fixture = true;
        } else if (arg == "--echo-uart") {
            echo_uart = true;
        } else if (arg == "--stage2" && i + 1 < argc) {
            stage2_mode = true;
            stage2_cms_path = argv[++i];
        } else if (arg == "--rv32" && i + 1 < argc) {
            rv32_path = argv[++i];
        } else if (arg == "--initrd" && i + 1 < argc) {
            initrd_path = argv[++i];
        } else if (arg == "--initrd-load" && i + 1 < argc) {
            initrd_load = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (arg == "--fdt" && i + 1 < argc) {
            fdt_path = argv[++i];
        } else if (arg == "--rv32-load" && i + 1 < argc) {
            rv32_load = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (arg == "--rv32-entry" && i + 1 < argc) {
            rv32_entry = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (arg == "--rv32-fdt" && i + 1 < argc) {
            rv32_fdt_pa = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (arg == "--stop-marker" && i + 1 < argc) {
            stop_marker = argv[++i];
        } else if (arg == "--budget" && i + 1 < argc) {
            budget = std::stoull(argv[++i], nullptr, 0);
        } else if (arg == "--progress" && i + 1 < argc) {
            progress_step = std::stoull(argv[++i], nullptr, 0);
        } else if (arg == "--vcd" && i + 1 < argc) {
            vcd_path = argv[++i];
        } else if (arg[0] != '-') {
            fixture_path = arg;
        } else {
            std::fprintf(stderr, "unknown option: %s\n", arg.c_str());
            return 1;
        }
    }

    if (test_rollback) {
        return run_rollback_selftest(vcd_path);
    }
    if (stage2_mode) {
        return run_stage2(stage2_cms_path, rv32_path, initrd_path, fdt_path,
                          rv32_load, rv32_entry, initrd_load, rv32_fdt_pa,
                          budget, vcd_path, echo_uart, stop_marker, progress_step);
    }
    if (fixture_path.empty()) {
        std::fprintf(stderr, "tm5-rtl-sim requires a TM5T fixture path, --stage2, or --test-rollback\n");
        return 1;
    }

    std::vector<uint8_t> image;
    if (!read_file_bytes(fixture_path, image) || image.size() < TM5_HEADER_BYTES) {
        std::fprintf(stderr, "cannot read TM5T fixture: %s\n", fixture_path.c_str());
        return 1;
    }
    if (std::memcmp(image.data(), "TM5T", 4) != 0) {
        std::fprintf(stderr, "invalid TM5T magic\n");
        return 1;
    }

    uint32_t start     = rd32_le(image, 4);
    uint32_t code_len  = rd32_le(image, 8);
    uint32_t entry     = rd32_le(image, 12);
    uint32_t stop      = rd32_le(image, 16);
    uint32_t fix_bud   = rd32_le(image, 20);
    uint32_t rom_base  = rd32_le(image, 24);
    uint32_t rom_len   = rd32_le(image, 28);
    uint32_t ram_base  = rd32_le(image, 32);
    uint32_t ram_len   = rd32_le(image, 36);
    uint64_t init_mask = rd64_le(image, 40);

    if (start >= TM5_LIMIT || !code_len || code_len > TM5_LIMIT - start ||
        rom_len > TM5_LIMIT || ram_len > TM5_LIMIT ||
        static_cast<uint64_t>(rom_base) + rom_len > (1ULL << 32) ||
        static_cast<uint64_t>(ram_base) + ram_len > (1ULL << 32) ||
        entry < start || entry >= start + code_len ||
        ((start | code_len | entry | stop) & 7U) ||
        ((rom_base | rom_len | ram_base | ram_len) & 3U) ||
        !fix_bud || fix_bud > 1000000U || (init_mask >> 62) ||
        image.size() != static_cast<size_t>(TM5_HEADER_BYTES) + code_len + rom_len + ram_len) {
        std::fprintf(stderr, "invalid TM5T bounds or size\n");
        return 1;
    }

    SimHarness sim;
    if (!vcd_path.empty()) {
        sim.enable_vcd(vcd_path);
    }

    sim.code.assign(image.begin() + TM5_HEADER_BYTES,
                    image.begin() + TM5_HEADER_BYTES + code_len);
    sim.rom.assign(image.begin() + TM5_HEADER_BYTES + code_len,
                   image.begin() + TM5_HEADER_BYTES + code_len + rom_len);
    sim.ram.assign(image.begin() + TM5_HEADER_BYTES + code_len + rom_len,
                   image.end());

    sim.reset();

    for (uint8_t i = 0; i < 62; i++) {
        if (init_mask & (1ULL << i)) {
            sim.seed_reg(i, rd32_le(image, 48 + 4U * i), true);
        }
    }

    sim.pulse_start(sony_fixture, start, code_len, entry, stop, fix_bud,
                    rom_base, rom_len, ram_base, ram_len, 0);

    const uint64_t max_cycles = static_cast<uint64_t>(fix_bud) * 128ULL + 4096ULL;
    uint64_t cyc = 0;
    while (!sim.dut.halted_o && cyc < max_cycles) {
        sim.tick();
        cyc++;
    }
    if (!sim.dut.halted_o) {
        std::fprintf(stderr, "RTL simulation deadlock (exceeded %llu cycles)\n",
                     static_cast<unsigned long long>(max_cycles));
        return 2;
    }

    const uint8_t stop_code = sim.dut.stop_code_o;
    const uint64_t final_mask = sim.dut.init_mask_o;

    std::printf("{\"stop\":\"%s\",\"pc\":%u,\"bundles\":%llu,\"commits\":%llu,"
                "\"pending\":%u,\"flags\":%u,\"regs\":{",
                stop_name(stop_code),
                sim.dut.pc_o,
                static_cast<unsigned long long>(sim.dut.bundles_o),
                static_cast<unsigned long long>(sim.dut.commits_o),
                sim.dut.pending_o,
                sim.dut.flags_o);

    bool first = true;
    for (uint8_t i = 0; i < 62; i++) {
        if (final_mask & (1ULL << i)) {
            std::printf("%s\"%u\":%u", first ? "" : ",", i, sim.read_reg(i));
            first = false;
        }
    }
    std::printf("},\"link\":");
    if (sim.dut.link_valid_o) {
        std::printf("%u", sim.dut.link_o);
    } else {
        std::printf("null");
    }
    std::printf(",\"ram\":\"");
    for (uint8_t b : sim.ram) {
        std::printf("%02x", b);
    }
    std::printf("\"}\n");
    std::fflush(stdout);

    if (show_stats) {
        double cpb = sim.dut.bundles_o
                   ? static_cast<double>(sim.dut.cycles_o) / static_cast<double>(sim.dut.bundles_o)
                   : 0.0;
        std::fprintf(stderr, "rtl-stats: bundles=%llu commits=%llu cycles=%llu cpb=%.3f\n",
                     static_cast<unsigned long long>(sim.dut.bundles_o),
                     static_cast<unsigned long long>(sim.dut.commits_o),
                     static_cast<unsigned long long>(sim.dut.cycles_o),
                     cpb);
    }

    return (stop_code == 1) ? 0 : 2;
}
