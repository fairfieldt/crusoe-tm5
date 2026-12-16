// SPDX-License-Identifier: GPL-3.0-or-later
// Verilator testbench for tm5_core implementing the TM5T fixture ABI
// (identical JSON output and exit codes to qemu-system-tm5 -M tm5-test),
// plus a dedicated hardware 1-cycle shadow-register & GSB rollback test.

#include "Vtm5_core.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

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

uint32_t rd32_le(const std::vector<uint8_t> &buf, size_t off) {
    if (off + 4 > buf.size()) {
        return 0;
    }
    return static_cast<uint32_t>(buf[off])
         | (static_cast<uint32_t>(buf[off + 1]) << 8)
         | (static_cast<uint32_t>(buf[off + 2]) << 16)
         | (static_cast<uint32_t>(buf[off + 3]) << 24);
}

uint64_t rd64_le(const std::vector<uint8_t> &buf, size_t off) {
    return static_cast<uint64_t>(rd32_le(buf, off))
         | (static_cast<uint64_t>(rd32_le(buf, off + 4)) << 32);
}

void wr32_le(std::vector<uint8_t> &buf, size_t off, uint32_t v) {
    if (off + 4 > buf.size()) {
        return;
    }
    buf[off + 0] = static_cast<uint8_t>(v & 0xFFU);
    buf[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
    buf[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFU);
    buf[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFU);
}

struct SimHarness {
    Vtm5_core       dut;
    VerilatedVcdC  *vcd = nullptr;
    uint64_t        sim_time = 0;

    std::vector<uint8_t> code;
    std::vector<uint8_t> rom;
    std::vector<uint8_t> ram;

    // Synchronous 1-cycle BRAM response registers
    bool     imem_rv = false;
    uint32_t imem_d[4] = {0, 0, 0, 0};
    bool     rom_rv = false;
    uint32_t rom_d = 0;
    bool     dmem_rv = false;
    uint32_t dmem_d = 0;

    ~SimHarness() {
        if (vcd) {
            vcd->close();
            delete vcd;
        }
    }

    void enable_vcd(const std::string &path) {
        Verilated::traceEverOn(true);
        vcd = new VerilatedVcdC();
        dut.trace(vcd, 99);
        vcd->open(path.c_str());
    }

    void drive_bram_inputs() {
        dut.imem_rvalid_i = imem_rv ? 1 : 0;
        for (int i = 0; i < 4; i++) {
            dut.imem_rdata_i[i] = imem_d[i];
        }
        dut.rom_rd_rvalid_i = rom_rv ? 1 : 0;
        dut.rom_rd_rdata_i  = rom_d;
        dut.dmem_rd_rvalid_i = dmem_rv ? 1 : 0;
        dut.dmem_rd_rdata_i  = dmem_d;
        dut.dmem_wr_ready_i  = 1;
    }

    void tick() {
        drive_bram_inputs();
        dut.clk_i = 0;
        dut.eval();
        if (vcd) {
            vcd->dump(sim_time++);
        }

        // Sample core requests right before rising edge
        const bool     do_imem = dut.imem_req_o && !imem_rv;
        const uint32_t imem_off = dut.imem_off_o;
        const bool     do_rom  = dut.rom_rd_req_o && !rom_rv;
        const uint32_t rom_off = dut.rom_rd_off_o;
        const bool     do_dmem = dut.dmem_rd_req_o && !dmem_rv;
        const uint32_t dmem_off = dut.dmem_rd_off_o;
        const bool     do_wr   = dut.dmem_wr_valid_o && dut.dmem_wr_ready_i;
        const uint32_t wr_off  = dut.dmem_wr_off_o;
        const uint32_t wr_data = dut.dmem_wr_data_o;

        dut.clk_i = 1;
        dut.eval();
        if (vcd) {
            vcd->dump(sim_time++);
        }

        // Commit synchronous memory write and latch 1-cycle read responses
        if (do_wr) {
            wr32_le(ram, wr_off, wr_data);
        }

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
            dmem_d = rd32_le(ram, dmem_off);
        }
    }

    void reset() {
        dut.rst_ni          = 0;
        dut.start_i         = 0;
        dut.rollback_i      = 0;
        dut.rollback_halt_i = 0;
        dut.seed_we_i       = 0;
        dut.seed_idx_i      = 0;
        dut.seed_val_i      = 0;
        dut.seed_init_i     = 0;
        dut.dbg_reg_idx_i   = 0;
        imem_rv = rom_rv = dmem_rv = false;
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

    void pulse_start(uint32_t start, uint32_t code_len, uint32_t entry, uint32_t stop,
                     uint64_t budget, uint32_t rom_base, uint32_t rom_len,
                     uint32_t ram_base, uint32_t ram_len) {
        dut.entry_pc_i   = entry;
        dut.stop_pc_i    = stop;
        dut.budget_i     = budget;
        dut.code_start_i = start;
        dut.code_end_i   = start + code_len;
        dut.rom_base_i   = rom_base;
        dut.rom_len_i    = rom_len;
        dut.ram_base_i   = ram_base;
        dut.ram_len_i    = ram_len;
        dut.start_i      = 1;
        tick();
        dut.start_i      = 0;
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

    // Bundle 0 (PC 0x00, commit=1): r0 = 0x11112222 (long literal, form 2)
    emit_pair(0x11112222U, 0xC0000000U | imm_atom(0x183, 0, 63, 0));
    // Bundle 1 (PC 0x08, commit=1): store r0 to RAM[0], ALU1 sets r1 = 0x10 (form 1)
    emit_pair(imm_atom(0x103, 1, 63, 0x10), 0xA0000000U | rr_atom(0x044, 28, 0, 63));
    // Bundle 2 (PC 0x10, commit=1): bl 0x18 (sets link=0x18), ALU0 cmp r1 - 0x10 (sets Z=1)
    emit_pair(0x82000003U, 0xE0000000U | imm_atom(0x173, 62, 1, 0x10));

    // --- Speculative region (commit=0) starting at PC 0x18 ---
    // Bundle 3 (PC 0x18, commit=0): clobber r0 = 0xBAD00001
    emit_pair(0xBAD00001U, 0x40000000U | imm_atom(0x183, 0, 63, 0));
    // Bundle 4 (PC 0x20, commit=0): speculative store RAM[0] = r0; ALU1 clobbers r1 = 99
    emit_pair(imm_atom(0x103, 1, 63, 99), 0x20000000U | rr_atom(0x044, 28, 0, 63));
    // Bundle 5 (PC 0x28, commit=0): speculative store RAM[4] = r1; ALU1 r3 = 4
    emit_pair(imm_atom(0x103, 3, 63, 4), 0x20000000U | rr_atom(0x044, 28, 1, 3));
    // Wait: bundle 5 reads old r3! Seed r3=4 before start or compute r3 in bundle 4.
    // Let's keep it crystal clear: bundle 3 sets r0, bundle 4 stores RAM[0]=r0 & sets r3=4,
    // bundle 5 stores RAM[4]=r0 & sets r1=99, bundle 6 loads RAM[0] into r2 (tests GSB forward!),
    // bundle 7 faults with unknown-alu!
    sim.code.clear();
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
    sim.pulse_start(0, static_cast<uint32_t>(sim.code.size()), 0,
                    static_cast<uint32_t>(sim.code.size()), 100, 0, 0, 0, 16);

    uint64_t guard = 0;
    while (!sim.dut.halted_o && guard++ < 1000) {
        sim.tick();
    }

    // Check pre-rollback speculative state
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

    // Pulse 1-cycle hardware rollback and hold halted to inspect checkpoint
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

    if (ok) {
        std::printf("rollback-selftest PASS (1-cycle shadow RF + GSB flush verified, cycles=%llu)\n",
                    static_cast<unsigned long long>(sim.dut.cycles_o));
        return 0;
    }
    return 1;
}

} // namespace

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);

    bool        show_stats = false;
    bool        test_rollback = false;
    std::string fixture_path;
    std::string vcd_path;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--stats") {
            show_stats = true;
        } else if (arg == "--test-rollback") {
            test_rollback = true;
        } else if (arg == "--vcd" && i + 1 < argc) {
            vcd_path = argv[++i];
        } else if (arg[0] != '-') {
            fixture_path = arg;
        } else {
            std::fprintf(stderr, "usage: %s <fixture.bin> [--stats] [--vcd trace.vcd] | --test-rollback\n",
                         argv[0]);
            return 1;
        }
    }

    if (test_rollback) {
        return run_rollback_selftest(vcd_path);
    }
    if (fixture_path.empty()) {
        std::fprintf(stderr, "tm5-rtl-sim requires a TM5T fixture path\n");
        return 1;
    }

    std::ifstream in(fixture_path, std::ios::binary | std::ios::ate);
    if (!in) {
        std::fprintf(stderr, "cannot open fixture: %s\n", fixture_path.c_str());
        return 1;
    }
    std::streamsize fsize = in.tellg();
    in.seekg(0, std::ios::beg);
    if (fsize < static_cast<std::streamsize>(TM5_HEADER_BYTES)) {
        std::fprintf(stderr, "fixture shorter than TM5T header\n");
        return 1;
    }
    std::vector<uint8_t> image(static_cast<size_t>(fsize));
    if (!in.read(reinterpret_cast<char *>(image.data()), fsize)) {
        std::fprintf(stderr, "failed reading fixture\n");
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
    uint32_t budget    = rd32_le(image, 20);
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
        !budget || budget > 1000000U || (init_mask >> 62) ||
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

    sim.pulse_start(start, code_len, entry, stop, budget, rom_base, rom_len, ram_base, ram_len);

    // Cycle budget guard (generous headroom for multi-cycle loads and drains)
    const uint64_t max_cycles = static_cast<uint64_t>(budget) * 16ULL + 1024ULL;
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
