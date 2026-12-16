// SPDX-License-Identifier: GPL-3.0-or-later
// Full AXI4-Lite + AXI4 DDR4 SoC Verilator testbench for `tm5_axi_top`.
//
// Models a realistic AMD Kria KV260 / AWS F2 host environment:
//   - Host configures apertures, seeds registers, starts execution, polls status,
//     and drains the hardware UART TX FIFO strictly through AXI4-Lite transactions.
//   - Shared DDR4 backing memory serves AXI4 INCR bursts (4-beat L1I, 8-beat L1D,
//     1-beat ROM, 1-beat write-through) with configurable DDR4 latency (default 10 cyc).

#include "Vtm5_axi_top.h"
#include "verilated.h"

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

// DDR4 physical map inside our simulated 128 MiB DRAM
constexpr uint32_t DDR_SIZE       = 128U << 20;
constexpr uint32_t AXI_CODE_BASE  = 0x00000000U; // 4 MiB code aperture
constexpr uint32_t AXI_ROM_BASE   = 0x00400000U; // 4 MiB ROM aperture
constexpr uint32_t AXI_RAM_BASE   = 0x00800000U; // 8 MiB CMS RAM aperture
constexpr uint32_t AXI_GUEST_BASE = 0x01000000U; // 64 MiB Guest DRAM aperture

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

struct AxiSocHarness {
    Vtm5_axi_top         dut;
    std::vector<uint8_t> ddr;
    uint32_t             rd_latency = 10;
    uint32_t             wr_latency = 4;

    // AXI4 Read Slave state
    bool     ar_busy = false;
    uint32_t ar_addr = 0;
    uint32_t ar_beats_rem = 0;
    uint32_t ar_wait = 0;

    // AXI4 Write Slave state (supports arbitrary-length INCR bursts)
    bool     aw_busy = false;
    uint32_t aw_addr = 0;
    uint32_t aw_beats_rem = 0;
    bool     b_pend = false;
    uint32_t b_wait = 0;

    uint64_t axi_rd_bursts = 0;
    uint64_t axi_wr_bursts = 0;
    uint64_t axi_wr_beats  = 0;

    AxiSocHarness() : ddr(DDR_SIZE, 0) {}

    void drive_axi_slave() {
        dut.m_axi_arready_i = (!ar_busy) ? 1 : 0;
        if (ar_busy && ar_wait == 0) {
            dut.m_axi_rvalid_i = 1;
            dut.m_axi_rdata_i  = rd32_le(ddr, ar_addr);
            dut.m_axi_rlast_i  = (ar_beats_rem == 1) ? 1 : 0;
            dut.m_axi_rresp_i  = 0;
        } else {
            dut.m_axi_rvalid_i = 0;
            dut.m_axi_rdata_i  = 0;
            dut.m_axi_rlast_i  = 0;
            dut.m_axi_rresp_i  = 0;
        }

        dut.m_axi_awready_i = (!aw_busy && !b_pend) ? 1 : 0;
        dut.m_axi_wready_i  = (aw_busy && !b_pend) ? 1 : 0;
        dut.m_axi_bvalid_i  = (b_pend && b_wait == 0) ? 1 : 0;
        dut.m_axi_bresp_i   = 0;
    }

    void tick() {
        drive_axi_slave();
        dut.clk_i = 0;
        dut.eval();

        // Sample AXI4 master handshakes before rising edge
        const bool ar_hs = dut.m_axi_arvalid_o && dut.m_axi_arready_i;
        const uint32_t ar_a = dut.m_axi_araddr_o;
        const uint32_t ar_l = dut.m_axi_arlen_o;
        const bool r_hs  = dut.m_axi_rvalid_i && dut.m_axi_rready_o;

        const bool aw_hs = dut.m_axi_awvalid_o && dut.m_axi_awready_i;
        const uint32_t aw_a = dut.m_axi_awaddr_o;
        const uint32_t aw_l = dut.m_axi_awlen_o;
        const bool w_hs  = dut.m_axi_wvalid_o && dut.m_axi_wready_i;
        const uint32_t w_d  = dut.m_axi_wdata_o;
        const uint8_t  w_s  = dut.m_axi_wstrb_o;
        const bool w_lst = dut.m_axi_wlast_o;
        const bool b_hs  = dut.m_axi_bvalid_i && dut.m_axi_bready_o;

        dut.clk_i = 1;
        dut.eval();

        // Advance AXI4 Read Slave
        if (ar_hs) {
            ar_busy      = true;
            ar_addr      = ar_a;
            ar_beats_rem = ar_l + 1U;
            ar_wait      = rd_latency;
            axi_rd_bursts++;
        } else if (ar_busy) {
            if (ar_wait > 0) {
                ar_wait--;
            } else if (r_hs) {
                ar_addr += 4U;
                ar_beats_rem--;
                if (ar_beats_rem == 0) {
                    ar_busy = false;
                }
            }
        }

        // Advance AXI4 Write Slave (multi-beat INCR burst)
        if (aw_hs) {
            aw_busy      = true;
            aw_addr      = aw_a;
            aw_beats_rem = aw_l + 1U;
            axi_wr_bursts++;
        } else if (aw_busy && w_hs) {
            wr32_le_strb(ddr, aw_addr, w_d, w_s);
            aw_addr += 4U;
            aw_beats_rem--;
            axi_wr_beats++;
            if (w_lst || aw_beats_rem == 0) {
                aw_busy = false;
                b_pend  = true;
                b_wait  = wr_latency;
            }
        } else if (b_pend) {
            if (b_wait > 0) {
                b_wait--;
            } else if (b_hs) {
                b_pend = false;
            }
        }
    }

    void reset() {
        dut.rst_ni           = 0;
        dut.s_axil_awvalid_i = 0;
        dut.s_axil_wvalid_i  = 0;
        dut.s_axil_bready_i  = 0;
        dut.s_axil_arvalid_i = 0;
        dut.s_axil_rready_i  = 0;
        dut.s_axil_wstrb_i   = 0xF;
        ar_busy = aw_busy = b_pend = false;
        for (int i = 0; i < 4; i++) {
            tick();
        }
        dut.rst_ni = 1;
        tick();
    }

    void axil_write(uint16_t addr, uint32_t data) {
        dut.s_axil_awvalid_i = 1;
        dut.s_axil_awaddr_i  = addr;
        dut.s_axil_wvalid_i  = 1;
        dut.s_axil_wdata_i   = data;
        dut.s_axil_wstrb_i   = 0xF;
        dut.s_axil_bready_i  = 1;
        bool aw_done = false, w_done = false;
        while (!(aw_done && w_done)) {
            dut.eval();
            if (dut.s_axil_awvalid_i && dut.s_axil_awready_o) aw_done = true;
            if (dut.s_axil_wvalid_i  && dut.s_axil_wready_o)  w_done  = true;
            tick();
            if (aw_done) dut.s_axil_awvalid_i = 0;
            if (w_done)  dut.s_axil_wvalid_i  = 0;
        }
        while (!dut.s_axil_bvalid_o) {
            tick();
        }
        tick();
        dut.s_axil_bready_i = 0;
    }

    uint32_t axil_read(uint16_t addr) {
        dut.s_axil_arvalid_i = 1;
        dut.s_axil_araddr_i  = addr;
        dut.s_axil_rready_i  = 1;
        while (true) {
            dut.eval();
            bool ar_ok = dut.s_axil_arready_o != 0;
            tick();
            if (ar_ok) {
                dut.s_axil_arvalid_i = 0;
                break;
            }
        }
        while (!dut.s_axil_rvalid_o) {
            tick();
        }
        uint32_t val = dut.s_axil_rdata_o;
        tick();
        dut.s_axil_rready_i = 0;
        return val;
    }
};

int run_axi_stage2(const std::string &cms_path, const std::string &rv32_path,
                   const std::string &initrd_path, const std::string &fdt_path,
                   uint32_t rv32_load, uint32_t rv32_entry, uint32_t initrd_load,
                   uint32_t rv32_fdt_pa, uint32_t rd_lat, uint32_t wr_lat,
                   uint64_t budget, bool echo_uart, const std::string &stop_marker) {
    constexpr uint32_t STAGE2_CODE_BASE = 0x00400000U;
    constexpr uint32_t CMS_RAM_SIZE     = 0x00600000U;
    constexpr uint32_t GUEST_RAM_SIZE   = 0x04000000U;
    constexpr uint32_t RV_RAM_OFF       = 0x7F000000U;

    std::vector<uint8_t> cms_code, rv_img;
    if (!read_file_bytes(cms_path, cms_code) || !read_file_bytes(rv32_path, rv_img)) {
        std::fprintf(stderr, "axi-stage2: failed reading inputs\n");
        return 1;
    }

    AxiSocHarness soc;
    soc.rd_latency = rd_lat;
    soc.wr_latency = wr_lat;
    std::memcpy(soc.ddr.data() + AXI_CODE_BASE, cms_code.data(), cms_code.size());
    std::memcpy(soc.ddr.data() + AXI_GUEST_BASE + (rv32_load - RV_RAM_OFF), rv_img.data(), rv_img.size());
    if (!initrd_path.empty()) {
        std::vector<uint8_t> initrd_img;
        if (!read_file_bytes(initrd_path, initrd_img)) {
            std::fprintf(stderr, "axi-stage2: failed reading initrd\n");
            return 1;
        }
        std::memcpy(soc.ddr.data() + AXI_GUEST_BASE + (initrd_load - RV_RAM_OFF),
                    initrd_img.data(), initrd_img.size());
    }
    if (!fdt_path.empty()) {
        std::vector<uint8_t> fdt_img;
        if (!read_file_bytes(fdt_path, fdt_img)) {
            std::fprintf(stderr, "axi-stage2: failed reading fdt\n");
            return 1;
        }
        std::memcpy(soc.ddr.data() + AXI_GUEST_BASE + (rv32_fdt_pa - RV_RAM_OFF),
                    fdt_img.data(), fdt_img.size());
    }

    soc.reset();

    // Configure SoC purely over AXI4-Lite (exact KV260 PS / AWS F2 host sequence!)
    soc.axil_write(0x008, STAGE2_CODE_BASE);
    soc.axil_write(0x00C, 0xFFFFF000U);
    soc.axil_write(0x010, static_cast<uint32_t>(budget & 0xFFFFFFFFU));
    soc.axil_write(0x014, static_cast<uint32_t>(budget >> 32));
    soc.axil_write(0x018, STAGE2_CODE_BASE);
    soc.axil_write(0x01C, STAGE2_CODE_BASE + static_cast<uint32_t>(cms_code.size()));
    soc.axil_write(0x020, 0);
    soc.axil_write(0x024, 0);
    soc.axil_write(0x028, 0);
    soc.axil_write(0x02C, CMS_RAM_SIZE);
    soc.axil_write(0x030, GUEST_RAM_SIZE);
    soc.axil_write(0x034, AXI_CODE_BASE);
    soc.axil_write(0x038, AXI_ROM_BASE);
    soc.axil_write(0x03C, AXI_RAM_BASE);
    soc.axil_write(0x040, AXI_GUEST_BASE);
    // Seed r40 = rv32_entry, r41 = FDT pa
    soc.axil_write(0x100 + 40 * 4, rv32_entry);
    soc.axil_write(0x100 + 41 * 4, rv32_fdt_pa);
    // CTRL: start=1 (bit 0) | cfg_stage2_en=1 (bit 3) | cache_flush=1 (bit 4)
    soc.axil_write(0x000, 0x19U);

    auto t0 = std::chrono::steady_clock::now();
    std::string uart;
    bool marker_hit = false;
    while (!soc.dut.halted_o && !marker_hit) {
        for (int k = 0; k < 256 && !soc.dut.halted_o; k++) {
            soc.tick();
        }
        // Drain hardware UART TX FIFO via AXI4-Lite
        while (true) {
            uint32_t u = soc.axil_read(0x078);
            if (!(u & 0x80000000U)) break;
            char ch = static_cast<char>(u & 0xFFU);
            uart.push_back(ch);
            if (echo_uart) {
                std::fputc(ch, stdout);
                std::fflush(stdout);
            }
        }
        if (!stop_marker.empty() && uart.find(stop_marker) != std::string::npos) {
            marker_hit = true;
        }
    }
    // Final drain of UART FIFO (halted_o already waited for dirty L1D writeback flush!)
    while (true) {
        uint32_t u = soc.axil_read(0x078);
        if (!(u & 0x80000000U)) break;
        char ch = static_cast<char>(u & 0xFFU);
        uart.push_back(ch);
        if (echo_uart) {
            std::fputc(ch, stdout);
            std::fflush(stdout);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();

    uint32_t status = soc.axil_read(0x004);
    uint64_t bundles = static_cast<uint64_t>(soc.axil_read(0x050))
                     | (static_cast<uint64_t>(soc.axil_read(0x054)) << 32);
    uint64_t commits = static_cast<uint64_t>(soc.axil_read(0x058))
                     | (static_cast<uint64_t>(soc.axil_read(0x05C)) << 32);
    uint64_t cycles  = static_cast<uint64_t>(soc.axil_read(0x060))
                     | (static_cast<uint64_t>(soc.axil_read(0x064)) << 32);
    uint32_t ic_hits   = soc.axil_read(0x068);
    uint32_t ic_misses = soc.axil_read(0x06C);
    uint32_t dc_hits   = soc.axil_read(0x070);
    uint32_t dc_misses = soc.axil_read(0x074);

    double ic_rate = (ic_hits + ic_misses) ? (100.0 * ic_hits) / (ic_hits + ic_misses) : 0.0;
    double dc_rate = (dc_hits + dc_misses) ? (100.0 * dc_hits) / (dc_hits + dc_misses) : 0.0;
    double cpb     = bundles ? static_cast<double>(cycles) / static_cast<double>(bundles) : 0.0;

    // Verify VGA text mirror at physical 0xB8000 straight out of DDR4 (proves writeback coherency!)
    std::string vga_row0;
    for (int col = 0; col < 80; col++) {
        uint8_t ch = soc.ddr[AXI_GUEST_BASE + 0xB8000U + col * 2];
        vga_row0.push_back((ch >= 0x20 && ch < 0x7F) ? static_cast<char>(ch) : ' ');
    }
    while (!vga_row0.empty() && vga_row0.back() == ' ') vga_row0.pop_back();

    std::fprintf(stderr,
                 "axi-stage2 (ddr_rd=%u wr=%u): exit=%s bundles=%llu commits=%llu cycles=%llu "
                 "cpb=%.3f (%.3f BPC) wall=%.3fs | L1I=%.2f%% (%u/%u) L1D=%.2f%% (%u/%u) "
                 "axi_rd=%llu axi_wr_bursts=%llu\n",
                 rd_lat, wr_lat,
                 marker_hit ? "marker" : ((status & 0x100U) ? "io-0xf4" : stop_name((status >> 1) & 0x1FU)),
                 static_cast<unsigned long long>(bundles),
                 static_cast<unsigned long long>(commits),
                 static_cast<unsigned long long>(cycles),
                 cpb, cpb > 0.0 ? 1.0 / cpb : 0.0, secs,
                 ic_rate, ic_hits, ic_misses,
                 dc_rate, dc_hits, dc_misses,
                 static_cast<unsigned long long>(soc.axi_rd_bursts),
                 static_cast<unsigned long long>(soc.axi_wr_bursts));
    if (!vga_row0.empty()) {
        std::fprintf(stderr, "stage2-vga0: \"%s\"\n", vga_row0.c_str());
    }

    if (!echo_uart) {
        std::fwrite(uart.data(), 1, uart.size(), stdout);
        std::fflush(stdout);
    }
    return (marker_hit || ((status & 0x100U) && (((status >> 16) & 0xFFU) == 0))) ? 0 : 2;
}

int run_axi_tm5t(const std::string &fixture_path, uint32_t rd_lat, uint32_t wr_lat, bool sony_mode) {
    std::vector<uint8_t> image;
    if (!read_file_bytes(fixture_path, image) || image.size() < TM5_HEADER_BYTES ||
        std::memcmp(image.data(), "TM5T", 4) != 0) {
        std::fprintf(stderr, "axi-tm5t: invalid TM5T fixture\n");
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

    AxiSocHarness soc;
    soc.rd_latency = rd_lat;
    soc.wr_latency = wr_lat;
    std::memcpy(soc.ddr.data() + AXI_CODE_BASE, image.data() + TM5_HEADER_BYTES, code_len);
    if (rom_len) {
        std::memcpy(soc.ddr.data() + AXI_ROM_BASE, image.data() + TM5_HEADER_BYTES + code_len, rom_len);
    }
    if (ram_len) {
        std::memcpy(soc.ddr.data() + AXI_RAM_BASE,
                    image.data() + TM5_HEADER_BYTES + code_len + rom_len, ram_len);
    }

    soc.reset();
    soc.axil_write(0x008, entry);
    soc.axil_write(0x00C, stop);
    soc.axil_write(0x010, fix_bud);
    soc.axil_write(0x014, 0);
    soc.axil_write(0x018, start);
    soc.axil_write(0x01C, start + code_len);
    soc.axil_write(0x020, rom_base);
    soc.axil_write(0x024, rom_len);
    soc.axil_write(0x028, ram_base);
    soc.axil_write(0x02C, ram_len);
    soc.axil_write(0x030, 0);
    soc.axil_write(0x034, AXI_CODE_BASE);
    soc.axil_write(0x038, AXI_ROM_BASE);
    soc.axil_write(0x03C, AXI_RAM_BASE);
    soc.axil_write(0x040, AXI_GUEST_BASE);
    for (uint8_t i = 0; i < 62; i++) {
        if (init_mask & (1ULL << i)) {
            soc.axil_write(static_cast<uint16_t>(0x100 + 4 * i), rd32_le(image, 48 + 4U * i));
        }
    }
    // Start strict TM5T mode (cfg_stage2_en=0) or extended Sony/FPU mode (cfg_stage2_en=1)
    soc.axil_write(0x000, sony_mode ? 0x19U : 0x11U);

    uint64_t guard = static_cast<uint64_t>(fix_bud) * 128ULL + 8192ULL;
    while (!soc.dut.halted_o && guard-- > 0) {
        soc.tick();
    }
    if (!soc.dut.halted_o) {
        std::fprintf(stderr, "axi-tm5t: simulation timeout\n");
        return 2;
    }

    uint32_t status = soc.axil_read(0x004);
    uint8_t  sc     = (status >> 1) & 0x1FU;
    uint32_t pc     = soc.axil_read(0x044);
    uint32_t link   = soc.axil_read(0x048);
    uint32_t pend   = soc.axil_read(0x04C);
    uint64_t bundles = static_cast<uint64_t>(soc.axil_read(0x050))
                     | (static_cast<uint64_t>(soc.axil_read(0x054)) << 32);
    uint64_t commits = static_cast<uint64_t>(soc.axil_read(0x058))
                     | (static_cast<uint64_t>(soc.axil_read(0x05C)) << 32);
    uint64_t cycles  = static_cast<uint64_t>(soc.axil_read(0x060))
                     | (static_cast<uint64_t>(soc.axil_read(0x064)) << 32);
    uint32_t ic_hits = soc.axil_read(0x068), ic_misses = soc.axil_read(0x06C);
    uint32_t dc_hits = soc.axil_read(0x070), dc_misses = soc.axil_read(0x074);
    uint64_t fmask   = static_cast<uint64_t>(soc.axil_read(0x080))
                     | (static_cast<uint64_t>(soc.axil_read(0x084)) << 32);

    std::printf("{\"stop\":\"%s\",\"pc\":%u,\"bundles\":%llu,\"commits\":%llu,"
                "\"pending\":%u,\"flags\":%u,\"regs\":{",
                stop_name(sc), pc,
                static_cast<unsigned long long>(bundles),
                static_cast<unsigned long long>(commits),
                pend, (status >> 27) & 0x1FU);
    bool first = true;
    for (uint8_t i = 0; i < 62; i++) {
        if (fmask & (1ULL << i)) {
            uint32_t rv = soc.axil_read(static_cast<uint16_t>(0x100 + 4 * i));
            std::printf("%s\"%u\":%u", first ? "" : ",", i, rv);
            first = false;
        }
    }
    std::printf("},\"link\":");
    if (status & (1U << 24)) {
        std::printf("%u", link);
    } else {
        std::printf("null");
    }
    std::printf(",\"ram\":\"");
    for (uint32_t i = 0; i < ram_len; i++) {
        std::printf("%02x", soc.ddr[AXI_RAM_BASE + i]);
    }
    std::printf("\"}\n");
    std::fflush(stdout);

    double cpb = bundles ? static_cast<double>(cycles) / static_cast<double>(bundles) : 0.0;
    std::fprintf(stderr, "axi-stats: bundles=%llu cycles=%llu cpb=%.3f L1I=%u/%u L1D=%u/%u\n",
                 static_cast<unsigned long long>(bundles),
                 static_cast<unsigned long long>(cycles),
                 cpb, ic_hits, ic_misses, dc_hits, dc_misses);
    return (sc == 1) ? 0 : 2;
}

} // namespace

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);

    bool        stage2 = false;
    bool        sony_mode = false;
    bool        echo_uart = false;
    std::string fixture_path, cms_path, rv32_path, initrd_path, fdt_path, stop_marker;
    uint32_t    rv32_load   = 0x80400000U;
    uint32_t    rv32_entry  = 0x80400000U;
    uint32_t    initrd_load = 0x806A3000U;
    uint32_t    rv32_fdt_pa = 0x81F00000U;
    uint32_t    rd_lat      = 10;
    uint32_t    wr_lat      = 4;
    uint64_t    budget      = 500000000ULL;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--stage2" && i + 1 < argc) {
            stage2 = true;
            cms_path = argv[++i];
        } else if (a == "--sony") {
            sony_mode = true;
        } else if (a == "--echo-uart") {
            echo_uart = true;
        } else if (a == "--rv32" && i + 1 < argc) {
            rv32_path = argv[++i];
        } else if (a == "--initrd" && i + 1 < argc) {
            initrd_path = argv[++i];
        } else if (a == "--initrd-load" && i + 1 < argc) {
            initrd_load = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (a == "--fdt" && i + 1 < argc) {
            fdt_path = argv[++i];
        } else if (a == "--rv32-fdt" && i + 1 < argc) {
            rv32_fdt_pa = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (a == "--rv32-load" && i + 1 < argc) {
            rv32_load = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (a == "--rv32-entry" && i + 1 < argc) {
            rv32_entry = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (a == "--stop-marker" && i + 1 < argc) {
            stop_marker = argv[++i];
        } else if (a == "--rd-lat" && i + 1 < argc) {
            rd_lat = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (a == "--wr-lat" && i + 1 < argc) {
            wr_lat = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (a == "--budget" && i + 1 < argc) {
            budget = std::stoull(argv[++i], nullptr, 0);
        } else if (a == "--stats") {
            // stats always emitted on stderr
        } else if (a[0] != '-') {
            fixture_path = a;
        } else {
            std::fprintf(stderr, "unknown option: %s\n", a.c_str());
            return 1;
        }
    }

    if (stage2) {
        return run_axi_stage2(cms_path, rv32_path, initrd_path, fdt_path,
                              rv32_load, rv32_entry, initrd_load, rv32_fdt_pa,
                              rd_lat, wr_lat, budget, echo_uart, stop_marker);
    }
    if (fixture_path.empty()) {
        std::fprintf(stderr, "usage: %s <fixture.bin> | --stage2 <cms.bin> --rv32 <guest.bin>\n",
                     argv[0]);
        return 1;
    }
    return run_axi_tm5t(fixture_path, rd_lat, wr_lat, sony_mode);
}
