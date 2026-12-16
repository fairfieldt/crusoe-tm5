// SPDX-License-Identifier: GPL-3.0-or-later
// Verilator testbench for tm5_core supporting:
//   1. Strict TM5T fixture ABI (exact JSON output matching qemu-system-tm5 -M tm5-test)
//   2. Dedicated 1-cycle hardware shadow RF & GSB rollback self-test (--test-rollback)
//   3. Stage-2 native TM5 VLIW RV32GC+Sv32+OpenSBI CMS execution (--stage2)

#include "Vtm5_core.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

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

void wr32_le_strb(std::vector<uint8_t> &buf, size_t off, uint32_t v, uint8_t strb) {
    if (off + 4 > buf.size()) {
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
    VerilatedVcdC  *vcd = nullptr;
    uint64_t        sim_time = 0;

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
        if (vcd) {
            vcd->dump(sim_time++);
        }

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
        if (vcd) {
            vcd->dump(sim_time++);
        }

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

    if (ok) {
        std::printf("rollback-selftest PASS (1-cycle shadow RF + GSB flush verified, cycles=%llu)\n",
                    static_cast<unsigned long long>(sim.dut.cycles_o));
        return 0;
    }
    return 1;
}

int run_stage2(const std::string &cms_path, const std::string &rv32_path,
               const std::string &fdt_path, uint32_t rv32_load, uint32_t rv32_entry,
               uint32_t rv32_fdt_pa, uint64_t budget, const std::string &vcd_path,
               bool echo_uart) {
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
    while (!sim.dut.halted_o && !sim.io_exit_seen) {
        sim.tick();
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
                 sim.io_exit_seen ? "io-0xf4" : stop_name(sim.dut.stop_code_o),
                 sim.io_exit_seen ? sim.io_exit_code : sim.dut.stop_code_o,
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

    return (sim.io_exit_seen && sim.io_exit_code == 0) ? 0 : 2;
}

} // namespace

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);

    bool        show_stats = false;
    bool        test_rollback = false;
    bool        stage2_mode = false;
    bool        echo_uart = false;
    std::string fixture_path;
    std::string stage2_cms_path;
    std::string rv32_path;
    std::string fdt_path;
    std::string vcd_path;
    uint32_t    rv32_load   = 0x80400000U;
    uint32_t    rv32_entry  = 0x80400000U;
    uint32_t    rv32_fdt_pa = 0x81F00000U;
    uint64_t    budget      = 50000000ULL;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--stats") {
            show_stats = true;
        } else if (arg == "--test-rollback") {
            test_rollback = true;
        } else if (arg == "--echo-uart") {
            echo_uart = true;
        } else if (arg == "--stage2" && i + 1 < argc) {
            stage2_mode = true;
            stage2_cms_path = argv[++i];
        } else if (arg == "--rv32" && i + 1 < argc) {
            rv32_path = argv[++i];
        } else if (arg == "--fdt" && i + 1 < argc) {
            fdt_path = argv[++i];
        } else if (arg == "--rv32-load" && i + 1 < argc) {
            rv32_load = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (arg == "--rv32-entry" && i + 1 < argc) {
            rv32_entry = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (arg == "--rv32-fdt" && i + 1 < argc) {
            rv32_fdt_pa = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (arg == "--budget" && i + 1 < argc) {
            budget = std::stoull(argv[++i], nullptr, 0);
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
        return run_stage2(stage2_cms_path, rv32_path, fdt_path,
                          rv32_load, rv32_entry, rv32_fdt_pa, budget, vcd_path, echo_uart);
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

    sim.pulse_start(false, start, code_len, entry, stop, fix_bud,
                    rom_base, rom_len, ram_base, ram_len, 0);

    const uint64_t max_cycles = static_cast<uint64_t>(fix_bud) * 16ULL + 1024ULL;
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
