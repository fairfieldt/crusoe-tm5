"""Subsystem catalog, automated symbol recovery, and CMS 4.3.0#7 map generator.

Produces clean-room structural documentation (docs/CMS-430-MAP.md and
docs/cms-430-map.json) without emitting any proprietary code bytes or lifted C.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re

from .cfg import FunctionCFG, ProgramCFG
from .loader import (
    BOOT_LOAD_BASE,
    CMS_BSS_END,
    CMS_BSS_START,
    CMS_CODE_END,
    CMS_LOAD_BASE,
    IRAM_OVERLAYS,
)


@dataclass(frozen=True)
class SubsystemSpec:
    id: str
    index: int
    start: int
    end: int
    title: str
    expected_abi: str
    description: str


# The 17 CMS 4.3.0#7 subsystems (0x08e000..0x1aa821) + BSS
CMS_SUBSYSTEMS: tuple[SubsystemSpec, ...] = (
    SubsystemSpec(
        "01_x86_runtime", 1, 0x08E000, 0x0A0000,
        "x86 System / Exception / IRET Runtime Helpers",
        "guest-preserving-no-CMIT",
        "Low-level x86 segment, exception, IRET, string-op, port I/O, and DIV/MUL runtime helpers.",
    ),
    SubsystemSpec(
        "02_hal_cpuid_msr", 2, 0x0A0000, 0x0AA000,
        "Northbridge PCI / CPUID / MSR / HAL",
        "guest-preserving-no-CMIT",
        "Host-bridge PCI configuration transactions, CPUID (0xa6820), RDMSR/WRMSR handlers, shadow/SMRAM HAL.",
    ),
    SubsystemSpec(
        "03_updater_crypto", 3, 0x0AA000, 0x0B2000,
        "Flash Updater + SHA-1 + DSA-1024 + Bignum",
        "full-reg+CMIT",
        "Signed capsule parser (0xac860), flash write helpers, SHA-1 (0xae420..0xae700), DSA-1024 (0xae840), arbitrary-precision bignum library.",
    ),
    SubsystemSpec(
        "04_cms_init", 4, 0x0B2000, 0x0B8000,
        "CMS Init / x86simb_initialize / Assert / Tag Control",
        "guest-preserving+CMIT",
        "CMS startup initialization, x86simb_initialize, assert/restart handler, translation tag & SMI control.",
    ),
    SubsystemSpec(
        "05_x86_frontend", 5, 0x0B8000, 0x0CC000,
        "x86 Translation Frontend / Descriptor Decoder",
        "full-reg+CMIT",
        "Descriptor-driven x86 instruction decoder (256-case & 109-case switches) emitting CMS IR.",
    ),
    SubsystemSpec(
        "06_ir_optimizer", 6, 0x0CC000, 0x0E8000,
        "IR Optimizer / Trace & Profiling",
        "full-reg+CMIT",
        "SSA/alias/loop IR optimizer, trace builder, and /tmp/cms_trace profiler.",
    ),
    SubsystemSpec(
        "07_tcache_gc", 7, 0x0E8000, 0x0F5000,
        "Translation Cache & Epoch GC / GC_VERIFY",
        "guest-preserving+CMIT",
        "Translation cache allocator, epoch garbage collector, tblock/logue/attack-block management, GC_VERIFY.",
    ),
    SubsystemSpec(
        "08_x86_interp", 8, 0x0F5000, 0x10C000,
        "x86 Interpreter (Hand-Tuned VLIW Assembly)",
        "guest-preserving-no-CMIT",
        "2,048-entry tagged-dispatch x86 interpreter keeping EAX..EDI live in r0..r7.",
    ),
    SubsystemSpec(
        "09_x87_mmx_emu", 9, 0x10C000, 0x116000,
        "x87 / MMX / Complex x86 Emulation Helpers",
        "guest-preserving-no-CMIT",
        "x87 FPU control/status, MMX instruction emulation, and complex x86 system instruction helpers.",
    ),
    SubsystemSpec(
        "10_nucleus_longrun", 10, 0x116000, 0x128000,
        "Nucleus / IRAM Loader / LongRun / DRAM / DI / APC",
        "guest-preserving+CMIT",
        "Nucleus bootstrap (nuc_initialize), 5-overlay IRAM loader (0x11b700), LongRun APC, DRAM interface (DI).",
    ),
    SubsystemSpec(
        "11_scheduler_regalloc", 11, 0x128000, 0x14C000,
        "VLIW Instruction Scheduler & RegAlloc (sch_*, PDCM)",
        "full-reg+CMIT",
        "List scheduler, value numbering, height reduction, PDCM, register allocator, and P95 VLIW bundler/disassembler.",
    ),
    SubsystemSpec(
        "12_ir_emit_ice", 12, 0x14C000, 0x155000,
        "IR Atom Emitters + ICE / Debug Channel (dchan_*)",
        "guest-preserving+CMIT",
        "IR atom emitters (0x14d870, 0x14d900) and Transmeta ICE debug channel protocol (ice_*, dchan_*).",
    ),
    SubsystemSpec(
        "13_mode_switch", 13, 0x155000, 0x164000,
        "x86/System Mode Switch & Callback Dispatch",
        "guest-preserving+CMIT",
        "Mode transitions and exception/callback dispatchers (56/55/45/44-case switches).",
    ),
    SubsystemSpec(
        "14_x87_math_lib", 14, 0x164000, 0x174000,
        "x87 Transcendental Math Library (FPU Assembly)",
        "guest-preserving-no-CMIT",
        "Hand-written 80-bit extended-precision FPU transcendental math routines (sin/cos/tan/atan/log/exp/sqrt).",
    ),
    SubsystemSpec(
        "15_libgcc_runtime", 15, 0x174000, 0x1757E0,
        "Compiler Runtime Support (libgcc div/mod/64-bit)",
        "guest-preserving-no-CMIT",
        "GCC P95 runtime support: restoring SHLD|CATNE20 32-bit/64-bit divide, modulo, and shift helpers.",
    ),
    SubsystemSpec(
        "16_iram_overlays", 16, 0x1757E0, 0x179AB0,
        "5 IRAM Overlays + Exception/Dispatch Vectors",
        "guest-preserving-no-CMIT",
        "Five swappable IRAM overlays (resident vectors, %link delay slides IRAM+0x3e0..0x430, DRAM copy, LongRun) + string-copy vectors.",
    ),
    SubsystemSpec(
        "17_rodata_data", 17, 0x179AB0, 0x1AA821,
        ".rodata + .data (Descriptors, ISA Tables, Jump Tables, Strings, DSA Key)",
        "data",
        "2,816x40B x86 descriptors, 8 KiB interpreter dispatch table, 249-mnemonic ISA tables, 18+ switch tables, strings, DSA-1024 public key.",
    ),
)

# Forensically verified landmark function symbols in CMS 4.3.0#7
KNOWN_CMS_SYMBOLS: dict[int, tuple[str, str]] = {
    # HAL / Northbridge / CPUID / MSR
    0x0A0F70: ("nb_pci_write", "string: NB Write"),
    0x0A1450: ("nb_pci_read_port", "string: NB Read port"),
    0x0A4558: ("nb_pci_read_cs_eip", "string: NB Read cs:eip"),
    0x0A46C8: ("nb_pci_read_val", "string: NB Read read val"),
    0x0A6820: ("cpuid_handler", "x86 opcode 0F A2 shared target"),
    0x0A74E0: ("rdmsr_realtime_handler", "string: RDMSR RealTime1..5"),
    # Updater + SHA-1 + DSA-1024 + Bignum
    0x0AA6F8: ("flash_unprotect_clear_47c", "OEM+0x424 bit2 -> 0x47c clear 0x4000"),
    0x0AA790: ("flash_unprotect_set_47c", "OEM+0x424 bit2 -> 0x47c set 0x4000"),
    0x0AAEB0: ("bignum_assert", "DSA/bignum assertion check (calls abort on 0)"),
    0x0AAED8: ("bignum_alloc", "DSA/bignum bump-arena allocator (0x1bc978)"),
    0x0AAF80: ("bignum_free", "DSA/bignum LIFO arena release (0x1bc978)"),
    0x0AB010: ("updater_hash_capsule", "calls sha1_init/compress/final"),
    0x0AC860: ("updater_parse_capsule", "capsule magic/header parser"),
    0x0AE420: ("sha1_compress", "SHA-1 80-round block compression"),
    0x0AE690: ("sha1_init", "SHA-1 IV initializer (0x67452301..)"),
    0x0AE700: ("sha1_final", "SHA-1 padding & final compression"),
    0x0AE840: ("dsa_verify", "DSA-1024 signature verifier"),
    0x0AEC80: ("bignum_cmp_abs", "unsigned bignum magnitude compare"),
    0x0AED68: ("bignum_one", "initialize bignum to constant 1"),
    0x0AEDB0: ("bignum_copy", "copy bignum dst <- src"),
    0x0AEE90: ("bignum_trim", "strip leading zero limbs / normalize length"),
    0x0AEF40: ("bignum_shift_left", "in-place left shift bignum by k bits"),
    0x0AF068: ("bignum_shift_right", "in-place right shift bignum by k bits"),
    0x0AF160: ("bignum_times_step", "limb multiply-accumulate step (MMX IMULUS)"),
    0x0AF4E0: ("bignum_plus_absolute", "unsigned bignum addition"),
    0x0AF770: ("bignum_minus_absolute", "unsigned bignum subtraction"),
    0x0AF9B0: ("bignum_plus", "signed bignum addition dst = a + b"),
    0x0AFB90: ("bignum_minus", "signed bignum subtraction dst = a - b"),
    0x0AFD30: ("bignum_times", "schoolbook bignum multiplication dst = a * b"),
    0x0AFE90: ("bignum_less_shifted", "compare a < (b << shift_limbs)"),
    0x0AFF60: ("bignum_minus_scaled", "subtract shifted bignum in-place"),
    0x0B0140: ("bignum_divide", "Knuth D-style bignum division (q, r) = divmod(a, b)"),
    0x0B0B30: ("bignum_exp_rem", "modular exponentiation dst = base^exp mod m"),
    0x0B0F60: ("bignum_gcd", "extended Euclidean bignum GCD"),
    0x0B1398: ("bignum_inverse_rem", "modular multiplicative inverse dst = a^-1 mod m"),
    # CMS Init / Assert
    0x0B33E0: ("cms_assert_restart", "string: Assert fired ... restarting CMS"),
    0x0B3580: ("x86simb_initialize", "string: Test of printf() in x86simb_initialize"),
    # IR Optimizer / Trace
    0x0E4320: ("cms_trace_open", "string: /tmp/cms_trace"),
    # TCache / GC
    0x0EC540: ("gc_verify_attack_block", "string: GC_VERIFY ERROR: Attack block"),
    0x0ED728: ("gc_take_epoch", "string: Took an epoch"),
    0x0EED80: ("gc_verify_unassigned_block", "string: GC_VERIFY ERROR: Unassigned block"),
    0x0F09C8: ("gc_verify_logue_block", "string: GC_VERIFY ERROR: Logue block"),
    0x0F16A0: ("gc_verify_tblock", "string: GC_VERIFY ERROR: Tblock block"),
    0x0F2E80: ("gc_verify_tcache_block", "string: GC_VERIFY ERROR: Tcache block"),
    # Nucleus / IRAM Loader / LongRun / DI / APC
    0x116210: ("nuc_initialize", "string: Test of demon_printf_0() in nuc_initialize"),
    0x11ADD0: ("nucleus_main_entry", "Nucleus primary entry"),
    0x11B700: ("iram_load_overlay", "loads 5 IRAM overlays via CSR 0x4e0:51"),
    0x120640: ("di_configure_dram", "string: DI warning: HOLD time / overclocking"),
    0x1236F0: ("apc_configure_longrun", "string: APC warning: CD configuration"),
    # Scheduler & RegAlloc (sch_*, PDCM)
    0x1289B8: ("sch_new_label", "string: sch_new_label: WARNING"),
    0x128A10: ("sch_no_atoms", "string: sch_no_atoms: WARNING"),
    0x12A3E0: ("sch_vn_init", "string: sch_vn_init: WARNING"),
    0x12B938: ("sch_no_heap", "string: sch_no_heap: WARNING"),
    0x135400: ("sch_no_register", "string: sch_no_register: WARNING"),
    0x139B68: ("sch_reduce_height_init", "string: sch_reduce_height_init: WARNING"),
    0x13DEE0: ("sch_pdcm_transform", "string: PDCM transform done"),
    0x13F4E0: ("sch_unaligned_fp_aliasing", "string: sch_unaligned_fp_aliasing: WARNING"),
    0x141F80: ("sch_out_of_protection_registers", "string: sch_out_of_protection_registers: WARNING"),
    0x146158: ("sch_no_aliases", "string: sch_no_aliases: WARNING"),
    # IR Atom Emitters & ICE / Debug Channel
    0x14D870: ("ir_emit_atom_alt", "IR atom emitter helper"),
    0x14D900: ("ir_emit_atom", "Primary IR atom emitter"),
    0x1502D0: ("ice_initialize_nb", "string: ice_initialize_nb"),
    0x150E90: ("ice_entry_packetpoll_nb", "string: ice_entry_packetpoll_nb"),
    0x152D78: ("dchan_read", "string: dchan_read called"),
    0x153040: ("dchan_write", "string: dchan_write called"),
    0x153288: ("dchan_reset_connection", "string: dchan_reset_connection"),
    0x153438: ("dchan_read_packet", "string: read pkt size/data/cksm"),
    0x1539A0: ("dchan_write_packet", "string: write reset / write timeout"),
    # Compiler Runtime Support (libgcc-style div/mod/64-bit + string/mem)
    0x1738C0: ("__udivdi3", "64-bit unsigned division (tail-calls __udivmoddi4 at 0x1738d0)"),
    0x174928: ("__divsi3", "32-bit signed division (fast 7-bit + SHLD|CATNE20 restoring)"),
    0x174B20: ("__umodsi3", "32-bit unsigned modulo (fast 7-bit + SHLD|CATNE20 restoring)"),
    0x174CD0: ("__udivsi3", "32-bit unsigned division (fast 7-bit + SHLD|CATNE20 restoring)"),
    0x174E80: ("__muldi3", "64-bit integer multiplication (shift-and-add loop)"),
    0x174F60: ("__divdi3", "64-bit signed division"),
    0x175200: ("__moddi3", "64-bit signed modulo"),
    0x175480: ("__get_cms_version_ptr", "returns pointer from global 0x1a89c8"),
    0x1754B0: ("cms_memcpy", "32-bit word-aligned fast memcpy with byte fallback"),
    0x175560: ("cms_memset", "32-bit word-broadcast fast memset with byte fallback"),
    0x175620: ("cms_memmove", "overlap-safe memmove (backward copy when overlapping)"),
    0x175740: ("cms_strlen", "2x-unrolled hand-tuned VLIW strlen"),
}


def subsystem_for_pc(pc: int) -> SubsystemSpec | None:
    for s in CMS_SUBSYSTEMS:
        if s.start <= pc < s.end:
            return s
    return None


def recover_symbols(prog: ProgramCFG) -> dict[int, tuple[str, str]]:
    """Recover named symbols from verified landmarks + diagnostic string patterns."""
    is_cms = prog.image.base == CMS_LOAD_BASE
    syms: dict[int, tuple[str, str]] = {}
    used_names: set[str] = set()

    if is_cms:
        for pc, (name, reason) in KNOWN_CMS_SYMBOLS.items():
            if pc in prog.functions:
                syms[pc] = (name, reason)
                used_names.add(name)

    # Automatic string-based recovery for any remaining functions with explicit identifiers
    fn_pat = re.compile(r"\b((?:sch|gc|ice|dchan|bignum|dsa|sha1|nuc|x86simb)_[a-zA-Z0-9_]+)\b")
    for pc, f in sorted(prog.functions.items()):
        if pc in syms:
            continue
        for _, s in f.string_refs:
            m = fn_pat.search(s)
            if m:
                cand = m.group(1)
                if cand in used_names:
                    cand = f"{cand}_{pc:06x}"
                syms[pc] = (cand, f"auto-string: {s[:48]!r}")
                used_names.add(cand)
                break

    return syms


def build_map_data(cms_prog: ProgramCFG, boot_prog: ProgramCFG | None = None) -> dict:
    """Build complete machine-readable structural map dictionary for CMS 4.3.0#7."""
    syms = recover_symbols(cms_prog)
    subsys_rows = []

    for spec in CMS_SUBSYSTEMS:
        fns = [f for pc, f in sorted(cms_prog.functions.items()) if spec.start <= pc < spec.end]
        abi_counts = Counter(f.abi_mode for f in fns)
        src_counts = Counter(f.source for f in fns)
        total_bundles = sum(f.bundle_count for f in fns)
        named = [
            {
                "va": f"0x{f.entry_pc:06x}",
                "end": f"0x{f.end_pc:06x}",
                "name": syms[f.entry_pc][0],
                "reason": syms[f.entry_pc][1],
                "abi_mode": f.abi_mode,
                "frame_size": f.frame_size,
                "is_leaf": f.is_leaf,
                "bundles": f.bundle_count,
                "callers": cms_prog.direct_call_counts.get(f.entry_pc, 0),
            }
            for f in fns
            if f.entry_pc in syms
        ]
        subsys_rows.append(
            {
                "index": spec.index,
                "id": spec.id,
                "title": spec.title,
                "start": f"0x{spec.start:06x}",
                "end": f"0x{spec.end:06x}",
                "size_bytes": spec.end - spec.start,
                "expected_abi": spec.expected_abi,
                "description": spec.description,
                "function_count": len(fns),
                "bundle_count": total_bundles,
                "abi_breakdown": dict(abi_counts),
                "source_breakdown": dict(src_counts),
                "named_symbols": named,
            }
        )

    all_abi = Counter(f.abi_mode for f in cms_prog.functions.values())
    all_src = Counter(f.source for f in cms_prog.functions.values())
    frame_funcs = [f for f in cms_prog.functions.values() if f.frame_size > 0]
    aligned_frames = sum(1 for f in frame_funcs if (f.frame_size & 15) == 0)

    switches_list = []
    for tbl_va, sw in sorted(cms_prog.switches_by_table.items()):
        sub = subsystem_for_pc(sw.dispatch_pc)
        switches_list.append(
            {
                "table_va": f"0x{tbl_va:06x}",
                "dispatch_pc": f"0x{sw.dispatch_pc:06x}",
                "subsystem": sub.id if sub else "unknown",
                "cases": sw.count,
                "unique_targets": len(set(sw.targets)),
                "index_reg": f"r{sw.index_reg}" if sw.index_reg is not None else None,
                "target_min": f"0x{min(sw.targets):06x}",
                "target_max": f"0x{max(sw.targets):06x}",
                "default_pc": f"0x{sw.default_pc:06x}" if sw.default_pc is not None else None,
            }
        )

    data = {
        "image": {
            "name": cms_prog.image.name,
            "version": cms_prog.image.version,
            "load_base": f"0x{cms_prog.image.base:06x}",
            "code_end": f"0x{cms_prog.image.code_end:06x}",
            "image_end": f"0x{cms_prog.image.end:06x}",
            "size_bytes": len(cms_prog.image.data),
            "sha256": cms_prog.image.sha256,
            "bss_start": f"0x{CMS_BSS_START:06x}",
            "bss_end": f"0x{CMS_BSS_END:06x}",
            "bss_bytes": CMS_BSS_END - CMS_BSS_START,
        },
        "summary": {
            "total_bundles": len(cms_prog.bundles),
            "total_functions": len(cms_prog.functions),
            "direct_call_targets": len(cms_prog.direct_call_counts),
            "interpreter_handlers": len(cms_prog.interp_targets),
            "named_symbols": len(syms),
            "resolved_switch_tables": len(cms_prog.switches_by_table),
            "abi_breakdown": dict(all_abi),
            "source_breakdown": dict(all_src),
            "frame_functions": len(frame_funcs),
            "frame_16b_aligned": aligned_frames,
        },
        "iram_overlays": [
            {
                "index": i,
                "name": name,
                "start": f"0x{lo:06x}",
                "end": f"0x{hi:06x}",
                "size_bytes": hi - lo,
            }
            for i, (lo, hi, name) in enumerate(IRAM_OVERLAYS)
        ],
        "iram_trampolines": {
            "no_cmit_slide": {"iram_range": "IRAM+0x3e0..0x400", "cms_va": "0x175bc0..0x175be0", "cycles": "5..1"},
            "cmit_slide": {"iram_range": "IRAM+0x410..0x430", "cms_va": "0x175bf0..0x175c10", "cycles": "5..1"},
        },
        "subsystems": subsys_rows,
        "switch_tables": switches_list,
        "named_symbols": [
            {
                "va": f"0x{pc:06x}",
                "name": name,
                "reason": reason,
                "subsystem": (subsystem_for_pc(pc).id if subsystem_for_pc(pc) else "unknown"),
                "abi_mode": cms_prog.functions[pc].abi_mode,
                "frame_size": cms_prog.functions[pc].frame_size,
                "is_leaf": cms_prog.functions[pc].is_leaf,
                "bundles": cms_prog.functions[pc].bundle_count,
                "callers": cms_prog.direct_call_counts.get(pc, 0),
            }
            for pc, (name, reason) in sorted(syms.items())
        ],
        "data_structures": [
            {
                "name": "bignum_t",
                "size_bytes": 16,
                "example_vas": ["0x179ed0", "0x179ee0", "0x179ef0", "0x179f00"],
                "fields": [
                    {"offset": "0x00", "type": "uint32_t", "name": "capacity"},
                    {"offset": "0x04", "type": "uint32_t", "name": "length"},
                    {"offset": "0x08", "type": "int32_t", "name": "sign"},
                    {"offset": "0x0c", "type": "uint32_t *", "name": "limbs"},
                ],
            },
            {
                "name": "sha1_ctx_t",
                "size_bytes": 20,
                "example_vas": ["0x0ae690"],
                "fields": [
                    {"offset": "0x00", "type": "uint32_t[5]", "name": "h", "notes": "IV 0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0"},
                ],
            },
            {
                "name": "x86_opcode_desc_t",
                "size_bytes": 40,
                "example_vas": ["0x18415c"],
                "fields": [
                    {"offset": "0x00", "type": "uint32_t", "name": "kind", "notes": "0=leaf/aux, 1=0F-escape, 2=0x67-addr, 3=ModRM-group, 5=0x66-opsize"},
                    {"offset": "0x04", "type": "uint32_t", "name": "target_or_subtable"},
                    {"offset": "0x08..0x27", "type": "uint32_t[8]", "name": "decode_attrs"},
                ],
            },
            {
                "name": "updater_selector_state_t",
                "size_bytes": 16,
                "example_vas": ["0x1bc924", "0x1bc934", "0x1bc944", "0x1bc954", "0x1bc964"],
                "fields": [
                    {"offset": "0x00..0x0f", "type": "uint32_t[4]", "name": "selector_words", "notes": "Normal, Recovery, OEM, Boot, Write-Cycle mailbox slots"},
                ],
            },
            {
                "name": "gc_attack_block_t / gc_tblock_t / gc_tcache_t",
                "size_bytes": None,
                "example_vas": ["0x0ec540", "0x0f09c8", "0x0f16a0", "0x0f2e80"],
                "fields": [
                    {"offset": "inferred", "type": "gc_common", "name": "gc.common.tblock / phys_page_map[] / tcp[] / logue / num_active_bytes / num_free_bytes"},
                ],
            },
        ],
    }

    if boot_prog is not None:
        data["boot_rom"] = {
            "name": boot_prog.image.name,
            "load_base": f"0x{boot_prog.image.base:06x}",
            "size_bytes": len(boot_prog.image.data),
            "sha256": boot_prog.image.sha256,
            "total_bundles": len(boot_prog.bundles),
            "total_functions": len(boot_prog.functions),
            "direct_call_targets": len(boot_prog.direct_call_counts),
        }

    return data


def render_map_markdown(data: dict) -> str:
    """Render docs/CMS-430-MAP.md from the machine-readable map dictionary."""
    img = data["image"]
    sm = data["summary"]
    lines: list[str] = [
        "# Transmeta Crusoe TM5800 CMS 4.3.0#7 — Subsystem, ABI & Symbol Map",
        "",
        f"Generated automatically by `tools/cms_lift` from verified local Sony VAIO PCG-C1MSX evidence (`{img['version']}`).",
        "Contains strictly clean-room structural metadata, addresses, ABI measurements, and recovered symbols (zero proprietary binary bytes or decompiled source).",
        "",
        "## 1. Binary Profile & Whole-Image Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Normal / Recovery CMS payload | `{img['load_base']}..{img['image_end']}` ({img['size_bytes']:,} bytes) |",
        f"| Payload SHA-256 | `{img['sha256']}` |",
        f"| Text + IRAM Overlays | `{img['load_base']}..{img['code_end']}` ({sm['total_bundles']:,} VLIW bundles) |",
        f"| `.rodata` + `.data` | `{img['code_end']}..{img['image_end']}` ({0x1AA821 - 0x179AB0:,} bytes) |",
        f"| `.bss` (runtime hidden RAM) | `{img['bss_start']}..{img['bss_end']}` ({img['bss_bytes']:,} bytes, ~1.25 MiB) |",
        f"| Discovered functions | **{sm['total_functions']:,}** (`{sm['source_breakdown'].get('direct_call', 0)}` direct-call, `{sm['source_breakdown'].get('interp_dispatch', 0)}` interpreter handlers, `{sm['source_breakdown'].get('func_ptr', 0)}` pointer/callback, `{sm['source_breakdown'].get('prologue', 0)}` prologue) |",
        f"| Resolved `switch` jump tables | **{sm['resolved_switch_tables']}** dispatch sites across `.rodata` |",
        f"| Recovered named symbols | **{sm['named_symbols']}** |",
        f"| Stack-frame 16-byte alignment | **{sm['frame_16b_aligned']}/{sm['frame_functions']}** ({100.0 * sm['frame_16b_aligned'] / max(1, sm['frame_functions']):.1f}%) |",
    ]
    if "boot_rom" in data:
        br = data["boot_rom"]
        lines.append(
            f"| Boot ROM (`F 0x7916c+48`) | `{br['load_base']}..0x04d320` ({br['size_bytes']:,} B, {br['total_bundles']:,} bundles, {br['total_functions']} functions, SHA-256 `{br['sha256'][:16]}…`) |"
        )

    lines.extend([
        "",
        "## 2. P95 C ABI & Three Compile-Time Partitions",
        "",
        "CMS 4.3.0#7 is ~80% C (compiled with a late-1990s GCC 2.7–2.95 / EGCS P95 VLIW backend, `-fomit-frame-pointer`, zero C++) and ~20% hand-written P95 VLIW assembly:",
        "",
        "- **Arguments**: `r40..r45` (up to 6 integer arguments); **Return value**: `r40`",
        "- **Stack pointer**: `r47` (strictly 16-byte aligned across stack-frame functions)",
        "- **Fixed architectural registers**: `r62 = %sink` (discard destination), `r63 = %zero`, CSR `(0x460, 58) = %link`, CSR `(0x460, 0) = x86 EFLAGS`",
        "- **Shared 5-cycle `%link` delay trampolines** (IRAM overlay 0 at `0x1757e0`):",
        "  - Non-committing slide: `IRAM+0x3e0..0x400` (`0x175bc0..0x175be0`) — 4..0 `NOP | NOP` bundles + `JMP %link`",
        "  - Committing slide: `IRAM+0x410..0x430` (`0x175bf0..0x175c10`) — 4..0 `NOP | NOP | CMIT` bundles + `JMP %link | CMIT`",
        "",
        "| ABI Partition | Functions | Register Convention | Primary Subsystems |",
        "|---|---:|---|---|",
        f"| **1. Full-reg + `CMIT`** | {sm['abi_breakdown'].get('full-reg+CMIT', 0)} | Caller-saved `r0..r10, r34..r45`; callee-saved `r11..r33`; `CMIT` ~98–100% | Updater/SHA-1/DSA, x86 Frontend, IR Optimizer, VLIW Scheduler/RegAlloc |",
        f"| **2. Guest-preserving (`-ffixed-r0..r24`) + `CMIT`** | {sm['abi_breakdown'].get('guest-preserving+CMIT', 0)} | Preserves x86 guest state in `r0..r24`; callee-saved `r25..r33`; temps `r34..r45, r58..r60` | CMS Init, TCache/GC, Nucleus/LongRun, ICE/`dchan_*`, Mode Switch |",
        f"| **3. Guest-preserving no-`CMIT`** | {sm['abi_breakdown'].get('guest-preserving-no-CMIT', 0)} | Hand-written / non-committing VLIW (`CMIT` < 25%); `EAX..EDI` live in `r0..r7` | x86 Runtime Helpers, HAL/CPUID/MSR, x86 Interpreter, x87/MMX, x87 Math, `libgcc`, IRAM Overlays |",
        "",
        "## 3. All 17 Subsystems (`0x08e000..0x1aa821`)",
        "",
        "| # | Range | Size | Subsystem | Functions | Bundles | Dominant ABI |",
        "|---:|---|---:|---|---:|---:|---|",
    ])

    for s in data["subsystems"]:
        size_kb = f"{s['size_bytes'] / 1024:.1f} KiB"
        dom_abi = max(s["abi_breakdown"].items(), key=lambda kv: kv[1])[0] if s["abi_breakdown"] else s["expected_abi"]
        lines.append(
            f"| {s['index']} | `{s['start']}..{s['end']}` | {size_kb} | **{s['title']}** (`{s['id']}`) | {s['function_count']} | {s['bundle_count']:,} | `{dom_abi}` |"
        )

    lines.extend([
        "",
        "## 4. IRAM Overlays (`0x1757e0..0x178850`)",
        "",
        "| Overlay | Name | CMS VA Range | Size |",
        "|---:|---|---|---:|",
    ])
    for ov in data["iram_overlays"]:
        lines.append(f"| {ov['index']} | `{ov['name']}` | `{ov['start']}..{ov['end']}` | {ov['size_bytes']:,} B |")

    lines.extend([
        "",
        "## 5. Resolved `switch` Jump Tables",
        "",
        "| Table VA | Dispatch PC | Subsystem | Cases | Unique | Index Reg | Target Range |",
        "|---|---|---|---:|---:|---|---|",
    ])
    for sw in data["switch_tables"]:
        idx_r = f"`{sw['index_reg']}`" if sw["index_reg"] else "—"
        lines.append(
            f"| `{sw['table_va']}` | `{sw['dispatch_pc']}` | `{sw['subsystem']}` | {sw['cases']} | {sw['unique_targets']} | {idx_r} | `{sw['target_min']}..{sw['target_max']}` |"
        )

    lines.extend([
        "",
        "## 6. Key Recovered Data Structures",
        "",
    ])
    for ds in data["data_structures"]:
        sz = f"{ds['size_bytes']} bytes" if ds["size_bytes"] else "variable / inferred"
        lines.append(f"### `{ds['name']}` ({sz})")
        lines.append(f"- Reference VAs: {', '.join(f'`{v}`' for v in ds['example_vas'])}")
        for fld in ds["fields"]:
            note = f" — {fld['notes']}" if "notes" in fld else ""
            lines.append(f"- `+{fld['offset']}`: `{fld['type']} {fld['name']}`{note}")
        lines.append("")

    lines.extend([
        "## 7. Recovered Named Symbols",
        "",
        "| VA | Symbol | Subsystem | ABI Mode | Frame | Leaf | Callers | Provenance |",
        "|---|---|---|---|---:|---|---:|---|",
    ])
    for sym in data["named_symbols"]:
        leaf = "yes" if sym["is_leaf"] else "no"
        lines.append(
            f"| `{sym['va']}` | `{sym['name']}` | `{sym['subsystem']}` | `{sym['abi_mode']}` | {sym['frame_size']}B | {leaf} | {sym['callers']} | {sym['reason']} |"
        )

    lines.append("")
    return "\n".join(lines)


def write_map_outputs(
    cms_prog: ProgramCFG,
    boot_prog: ProgramCFG | None,
    md_path: Path,
    json_path: Path,
) -> dict:
    """Write docs/CMS-430-MAP.md and docs/cms-430-map.json."""
    data = build_map_data(cms_prog, boot_prog)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_map_markdown(data), encoding="utf-8")
    json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data
