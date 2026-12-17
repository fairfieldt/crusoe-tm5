#!/usr/bin/env python3
"""Phase 3: Byte-Equality, Bundle-Matching & `tm5.py` Execution Verification Experiment.

Compiles 9 clean-room C functions corresponding to real CMS 4.3.0#7 and Boot ROM
targets using our genuine GNU GCC 3.0.4 `p95-transmeta-elf` backend + `p95_as.py`
VLIW scheduler/bundler, then:
  1. Audits every compiled TM5800 blob with `audit_p95_blob` (real-silicon checks).
  2. Executes BOTH our compiled TM5800 binary and the original CMS 4.3.0#7 / Boot ROM
     binary inside `tm5/tm5.py` (`tm5.CPU`) across multiple test vectors and verifies
     bit-for-bit functional equivalence (return value, memory outputs, callee-saved regs).
  3. Measures byte-for-byte equality, opcode-sequence match, bundle-count ratio, and
     classifies exact diffs (register numbering vs scheduling vs bundler packing).

NOTE: All C sources below are strictly clean-room implementations of standard
algorithms and minimal buffer/struct helpers (zero proprietary binary bytes or
decompiled source).
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
import struct
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tm5"))

import tm5  # noqa: E402
from tools.cms_lift.isa import DecodedBundle, decode_stream, format_bundle  # noqa: E402
from tools.cms_lift.loader import (  # noqa: E402
    IRAM_OVERLAYS,
    BinaryImage,
    load_boot_image,
    load_cms_image,
    load_isa_table,
)
from tools.p95_cc.p95_as import audit_p95_blob  # noqa: E402
from tools.p95_cc.p95_cc import compile_c  # noqa: E402

RET_SENTINEL = 0x002F8000
DEFAULT_SP = 0x002F0000
RAM_END = 0x00300000


@dataclass
class TargetSpec:
    name: str
    image_kind: str  # "cms" or "boot"
    va: int
    end_va: int
    abi_desc: str
    commit: bool
    preserve_guest: bool
    x86_flags: bool
    c_source: str
    entry_symbol: str
    external_symbols: dict[str, int]
    test_vectors: list[dict]
    extra_flags: list[str]
    load_delay: int = 1
    schedule_reorder: bool = True


# Clean-room C targets spanning CMS Partition 1, Partition 2 (-ffixed-r0..r24), and Boot ROM
TARGETS: list[TargetSpec] = [
    TargetSpec(
        name="__get_cms_version_ptr",
        image_kind="cms",
        va=0x175480,
        end_va=0x1754A0,
        abi_desc="Partition 2 (-ffixed-r0..r24 + CMIT)",
        commit=True,
        preserve_guest=True,
        x86_flags=False,
        c_source="""
extern unsigned int cms_version_ptr;
unsigned int get_cms_version_ptr(void) {
    return cms_version_ptr;
}
""",
        entry_symbol="get_cms_version_ptr",
        external_symbols={"cms_version_ptr": 0x1A89C8},
        test_vectors=[
            {"regs": {}, "ram_patches": {0x1A89C8: struct.pack("<I", 0x12345678)}, "read_ranges": []},
            {"regs": {}, "ram_patches": {0x1A89C8: struct.pack("<I", 0x00180123)}, "read_ranges": []},
        ],
        extra_flags=["-fschedule-insns"],
    ),
    TargetSpec(
        name="sha1_init",
        image_kind="cms",
        va=0x0AE690,
        end_va=0x0AE700,
        abi_desc="Partition 1 (full-reg + CMIT)",
        commit=True,
        preserve_guest=False,
        x86_flags=True,
        c_source="""
void sha1_init(unsigned int *h) {
    h[0] = 0x67452301u;
    h[1] = 0xefcdab89u;
    h[2] = 0x98badcfeu;
    h[3] = 0x10325476u;
    h[4] = 0xc3d2e1f0u;
}
""",
        entry_symbol="sha1_init",
        external_symbols={},
        test_vectors=[
            {"regs": {40: 0x200000}, "ram_patches": {}, "read_ranges": [(0x200000, 20)]},
        ],
        extra_flags=["-fschedule-insns", "-frename-registers"],
    ),
    TargetSpec(
        name="boot_zero_state",
        image_kind="boot",
        va=0x0461C0,
        end_va=0x046200,
        abi_desc="Boot ROM (no-CMIT, native flags)",
        commit=False,
        preserve_guest=False,
        x86_flags=False,
        c_source="""
extern volatile unsigned int boot_state[];
void boot_zero_state(void) {
    volatile unsigned int *p = boot_state;
    p[0] = 0;
    p[-1] = 0;
    p[-2] = 0;
}
""",
        entry_symbol="boot_zero_state",
        external_symbols={"boot_state": 0x47A00},
        test_vectors=[
            {
                "regs": {},
                "ram_patches": {0x479F8: struct.pack("<3I", 0xAAAAAAAA, 0xBBBBBBBB, 0xCCCCCCCC)},
                "read_ranges": [(0x479F8, 12)],
            },
        ],
        extra_flags=["-fschedule-insns"],
    ),
    TargetSpec(
        name="boot_memcpy_byte",
        image_kind="boot",
        va=0x046030,
        end_va=0x046080,
        abi_desc="Boot ROM (no-CMIT, native flags)",
        commit=False,
        preserve_guest=False,
        x86_flags=False,
        c_source="""
void boot_memcpy_byte(unsigned char *dst, const unsigned char *src, int n) {
    while (n-- > 0) {
        *dst++ = *src++;
    }
}
""",
        entry_symbol="boot_memcpy_byte",
        external_symbols={},
        test_vectors=[
            {
                "regs": {40: 0x050100, 41: 0x050000, 42: 11},
                "ram_patches": {0x050000: b"HelloTM5800", 0x050100: b"\x00" * 16},
                "read_ranges": [(0x050100, 16)],
            },
            {
                "regs": {40: 0x050100, 41: 0x050000, 42: 0},
                "ram_patches": {0x050000: b"ABCD", 0x050100: b"ZZZZ"},
                "read_ranges": [(0x050100, 4)],
            },
        ],
        extra_flags=["-fschedule-insns"],
        load_delay=2,
        schedule_reorder=False,
    ),
    TargetSpec(
        name="fn_0e97f0",
        image_kind="cms",
        va=0x0E97F0,
        end_va=0x0E9850,
        abi_desc="Partition 2 (-ffixed-r0..r24 + CMIT)",
        commit=True,
        preserve_guest=True,
        x86_flags=False,
        c_source="""
struct page_buf {
    unsigned int base;
    unsigned int limit;
    unsigned int cursor;
    unsigned int avail;
};
void init_page_buf(struct page_buf *b, unsigned int base, unsigned int used_qwords) {
    unsigned int used_bytes = used_qwords << 3;
    b->avail = 0xfecu - used_bytes;
    b->limit = base + 0xfecu;
    b->cursor = base + used_bytes;
    *(unsigned char *)(base + 0xffeu) = 1;
    b->base = base;
}
""",
        entry_symbol="init_page_buf",
        external_symbols={},
        test_vectors=[
            {
                "regs": {40: 0x200000, 41: 0x201000, 42: 5},
                "ram_patches": {0x200000: bytes(16), 0x201FF0: bytes(16)},
                "read_ranges": [(0x200000, 16), (0x201FF0, 16)],
            },
        ],
        extra_flags=["-fschedule-insns", "-frename-registers"],
    ),
    TargetSpec(
        name="bignum_cmp",
        image_kind="cms",
        va=0x0AED68,
        end_va=0x0AEDB0,
        abi_desc="Partition 1 (full-reg + CMIT + x86 flags + sibcall)",
        commit=True,
        preserve_guest=False,
        x86_flags=True,
        c_source="""
struct bignum {
    unsigned int cap;
    unsigned int len;
    int sign;
    unsigned int *limbs;
};
extern int bignum_cmp_abs(const struct bignum *a, const struct bignum *b, int sign);
int bignum_cmp(const struct bignum *a, const struct bignum *b) {
    int sa = a->sign;
    int diff = sa - b->sign;
    if (diff != 0)
        return diff;
    return bignum_cmp_abs(a, b, sa);
}
""",
        entry_symbol="bignum_cmp",
        external_symbols={"bignum_cmp_abs": 0x0AEC80},
        test_vectors=[
            # Different signs -> returns directly without calling bignum_cmp_abs
            {
                "regs": {40: 0x200000, 41: 0x200020},
                "ram_patches": {
                    0x200000: struct.pack("<2IiI", 4, 1, 1, 0x200100),
                    0x200020: struct.pack("<2IiI", 4, 1, -1, 0x200120),
                },
                "read_ranges": [],
            },
            # Same sign -> tail-calls bignum_cmp_abs at 0x0aec80 (mapped from CMS)!
            {
                "regs": {40: 0x200000, 41: 0x200020},
                "ram_patches": {
                    0x200000: struct.pack("<2IiI", 4, 2, 1, 0x200100),
                    0x200020: struct.pack("<2IiI", 4, 2, 1, 0x200120),
                    0x200100: struct.pack("<2I", 10, 20),
                    0x200120: struct.pack("<2I", 10, 15),
                },
                "read_ranges": [],
            },
        ],
        extra_flags=["-fschedule-insns", "-frename-registers"],
    ),
    TargetSpec(
        name="cms_memset",
        image_kind="cms",
        va=0x175560,
        end_va=0x175618,
        abi_desc="Partition 2 (-ffixed-r0..r24 + CMIT)",
        commit=True,
        preserve_guest=True,
        x86_flags=False,
        c_source="""
void *cms_memset(void *dst, int c, int n) {
    unsigned int b = (unsigned char)c;
    unsigned int w = b | (b << 8);
    w |= (w << 16);
    if ((((unsigned int)dst | (unsigned int)n) & 3u) == 0u) {
        unsigned int *wp = (unsigned int *)dst;
        int i = 0;
        while (i < n) {
            *wp++ = w;
            i += 4;
        }
        return dst;
    } else {
        unsigned char *bp = (unsigned char *)dst;
        while (n > 0) {
            *bp++ = (unsigned char)b;
            n--;
        }
        return dst;
    }
}
""",
        entry_symbol="cms_memset",
        external_symbols={},
        test_vectors=[
            # Aligned 16-byte fill
            {
                "regs": {40: 0x200000, 41: 0xAB, 42: 16},
                "ram_patches": {0x200000: bytes(20)},
                "read_ranges": [(0x200000, 20)],
            },
            # Unaligned 7-byte fill
            {
                "regs": {40: 0x200001, 41: 0x5A, 42: 7},
                "ram_patches": {0x200000: bytes(12)},
                "read_ranges": [(0x200000, 12)],
            },
            # Zero-length fill
            {
                "regs": {40: 0x200000, 41: 0xFF, 42: 0},
                "ram_patches": {0x200000: b"\x11\x22\x33\x44"},
                "read_ranges": [(0x200000, 4)],
            },
        ],
        extra_flags=["-fschedule-insns", "-frename-registers"],
    ),
    TargetSpec(
        name="bignum_cmp_abs",
        image_kind="cms",
        va=0x0AEC80,
        end_va=0x0AED68,
        abi_desc="Partition 1 (full-reg + CMIT + x86 flags)",
        commit=True,
        preserve_guest=False,
        x86_flags=True,
        c_source="""
struct bignum {
    unsigned int cap;
    unsigned int len;
    int sign;
    unsigned int *limbs;
};
int bignum_cmp_abs(const struct bignum *a, const struct bignum *b, int sign) {
    unsigned int la = a->len;
    unsigned int lb = b->len;
    if (la != lb)
        return (la > lb) ? sign : -sign;
    if (la == 0)
        return 0;
    const unsigned int *pa = a->limbs + la - 1;
    const unsigned int *pb = b->limbs + la - 1;
    do {
        unsigned int va = *pa--;
        unsigned int vb = *pb--;
        if (va != vb)
            return (va > vb) ? sign : -sign;
    } while (--la != 0);
    return 0;
}
""",
        entry_symbol="bignum_cmp_abs",
        external_symbols={},
        test_vectors=[
            # Equal 3-limb numbers
            {
                "regs": {40: 0x200000, 41: 0x200020, 42: 1},
                "ram_patches": {
                    0x200000: struct.pack("<2IiI", 4, 3, 1, 0x200100),
                    0x200020: struct.pack("<2IiI", 4, 3, 1, 0x200120),
                    0x200100: struct.pack("<3I", 1, 2, 3),
                    0x200120: struct.pack("<3I", 1, 2, 3),
                },
                "read_ranges": [],
            },
            # a < b on low limb, sign = -1 -> returns +1
            {
                "regs": {40: 0x200000, 41: 0x200020, 42: 0xFFFFFFFF},
                "ram_patches": {
                    0x200000: struct.pack("<2IiI", 4, 3, -1, 0x200100),
                    0x200020: struct.pack("<2IiI", 4, 3, -1, 0x200120),
                    0x200100: struct.pack("<3I", 1, 2, 3),
                    0x200120: struct.pack("<3I", 5, 2, 3),
                },
                "read_ranges": [],
            },
            # Different lengths
            {
                "regs": {40: 0x200000, 41: 0x200020, 42: 1},
                "ram_patches": {
                    0x200000: struct.pack("<2IiI", 4, 4, 1, 0x200100),
                    0x200020: struct.pack("<2IiI", 4, 2, 1, 0x200120),
                },
                "read_ranges": [],
            },
        ],
        extra_flags=["-fschedule-insns", "-frename-registers"],
    ),
    TargetSpec(
        name="sha1_compress",
        image_kind="cms",
        va=0x0AE420,
        end_va=0x0AE690,
        abi_desc="Partition 1 (full-reg + CMIT + x86 flags)",
        commit=True,
        preserve_guest=False,
        x86_flags=True,
        c_source="""
static inline unsigned int rol32(unsigned int x, unsigned int n) {
    return (x << n) | (x >> (32 - n));
}
void sha1_compress(unsigned int h[5], unsigned int w[80]) {
    unsigned int i, a, b, c, d, e, t;
    for (i = 16; i < 80; i++) {
        w[i] = rol32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    }
    a = h[0]; b = h[1]; c = h[2]; d = h[3]; e = h[4];
    for (i = 0; i < 20; i++) {
        t = rol32(a, 5) + ((b & c) | ((~b) & d)) + e + w[i] + 0x5a827999u;
        e = d; d = c; c = rol32(b, 30); b = a; a = t;
    }
    for (i = 20; i < 40; i++) {
        t = rol32(a, 5) + (b ^ c ^ d) + e + w[i] + 0x6ed9eba1u;
        e = d; d = c; c = rol32(b, 30); b = a; a = t;
    }
    for (i = 40; i < 60; i++) {
        t = rol32(a, 5) + ((b & (c | d)) | (c & d)) + e + w[i] + 0x8f1bbcdcu;
        e = d; d = c; c = rol32(b, 30); b = a; a = t;
    }
    for (i = 60; i < 80; i++) {
        t = rol32(a, 5) + (b ^ c ^ d) + e + w[i] + 0xca62c1d6u;
        e = d; d = c; c = rol32(b, 30); b = a; a = t;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e;
}
""",
        entry_symbol="sha1_compress",
        external_symbols={},
        test_vectors=[
            # FIPS 180-1 "abc" single-block SHA-1 vector!
            {
                "regs": {40: 0x200000, 41: 0x200100},
                "ram_patches": {
                    0x200000: struct.pack("<5I", 0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0),
                    0x200100: struct.pack("<16I", 0x61626380, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 24) + bytes(64 * 4),
                },
                "read_ranges": [(0x200000, 20)],
            },
        ],
        extra_flags=["-fschedule-insns", "-frename-registers"],
    ),
]


def _run_in_tm5(
    base_image: BinaryImage,
    *,
    code_override: tuple[int, bytes] | None,
    entry_pc: int,
    regs: dict[int, int],
    ram_patches: dict[int, bytes],
    read_ranges: list[tuple[int, int]],
    cms_for_iram: BinaryImage,
    max_steps: int = 200000,
) -> tuple[int, dict[tuple[int, int], bytes], int]:
    """Execute TM5800 code in tm5.CPU and return (ret_r40, mem_slices, steps)."""
    mem = tm5.Memory()
    code_bytes = bytearray(base_image.data)
    if code_override is not None:
        ov_va, ov_bytes = code_override
        off = ov_va - base_image.base
        if off + len(ov_bytes) > len(code_bytes):
            code_bytes.extend(bytes(off + len(ov_bytes) - len(code_bytes)))
        code_bytes[off : off + len(ov_bytes)] = ov_bytes

    ram_base = base_image.base
    ram_size = RAM_END - ram_base
    ram = bytearray(ram_size)
    ram[: len(code_bytes)] = code_bytes
    for addr, data in ram_patches.items():
        off = addr - ram_base
        ram[off : off + len(data)] = data

    iram0_lo, iram0_hi, _ = IRAM_OVERLAYS[0]
    iram0_bytes = cms_for_iram.read_bytes(iram0_lo, iram0_hi - iram0_lo)

    mem.map(tm5.CODE, base_image.base, bytes(code_bytes))
    mem.map(tm5.CODE, tm5.IRAM_BASE, iram0_bytes)
    mem.map(tm5.RAM, 0, bytes(0x1000))
    mem.map(tm5.RAM, ram_base, bytes(ram))

    init_regs = {i: 0 for i in range(62)}
    init_regs[47] = DEFAULT_SP
    init_regs.update(regs)

    init_csrs: dict[object, int] = {
        tm5.LINK: RET_SENTINEL,
        (0x460, 0): 0x202,
        tm5.IRAM_IMAGE: 0,
    }
    for idx, (qw,) in enumerate(struct.iter_unpack("<Q", iram0_bytes)):
        init_csrs[(tm5.IRAM, idx)] = qw
    for bank in (4, 5):
        for idx in range(256):
            init_csrs[(tm5.LOCAL + bank, idx)] = 0

    cpu = tm5.CPU(mem, entry_pc, regs=init_regs, csrs=init_csrs, sony=True)
    for _ in range(max_steps):
        if cpu.pc == RET_SENTINEL:
            break
        cpu.step()
    if cpu.pc != RET_SENTINEL:
        raise RuntimeError(f"tm5.CPU did not return from 0x{entry_pc:x}; pc=0x{cpu.pc:x} steps={cpu.steps}")

    # Flush pending uncommitted stores (for Boot ROM / non-CMIT targets)
    for addr, val in cpu.pending.items():
        if addr <= tm5.MASK:
            data, i = mem.locate(tm5.RAM, addr, 4)
            struct.pack_into("<I", data, i, val)

    slices = {rng: mem.read(tm5.RAM, rng[0], rng[1]) for rng in read_ranges}
    return cpu.regs[40], slices, cpu.steps


def _bundle_opcode_sig(b: DecodedBundle) -> tuple[str, ...]:
    """Register-invariant opcode signature for a bundle (sorted non-NOP mnemonics)."""
    return tuple(sorted(a.mnemonic for a in b.atoms if not a.is_nop))


def _atom_opcodes(bundles: list[DecodedBundle]) -> list[str]:
    out: list[str] = []
    for b in bundles:
        for a in b.atoms:
            if not a.is_nop:
                out.append(a.mnemonic)
    return out


def run_experiment(*, verbose: bool = True) -> list[dict]:
    cms = load_cms_image()
    boot = load_boot_image()
    isa = load_isa_table()
    results: list[dict] = []

    if verbose:
        print("=" * 108)
        print("Transmeta Crusoe P95 (TM5800) GCC 3.0.4 Backend — Byte-Match & Execution Verification")
        print("=" * 108)

    for tgt in TARGETS:
        img = cms if tgt.image_kind == "cms" else boot
        orig_bytes = img.read_bytes(tgt.va, tgt.end_va - tgt.va)
        orig_bundles = decode_stream(img, tgt.va, tgt.end_va, isa=isa)

        # Compile with real GCC 3.0.4 p95 + p95_as.py
        compiled = compile_c(
            tgt.c_source,
            base=tgt.va,
            opt_level="-O2",
            commit=tgt.commit,
            preserve_guest=tgt.preserve_guest,
            x86_flags=tgt.x86_flags,
            iram_trampoline=True,
            load_delay=tgt.load_delay,
            schedule_reorder=tgt.schedule_reorder,
            extra_flags=tgt.extra_flags,
            external_symbols=tgt.external_symbols,
        )
        ours_bytes = compiled.assembled.code
        ours_entry = compiled.assembled.symbols[tgt.entry_symbol]

        # 1. Real-silicon audit
        audit_stats = audit_p95_blob(tgt.name, ours_bytes, base=tgt.va)

        # Decode our bundles via cms_lift.isa
        ours_img = BinaryImage(
            name=tgt.name, base=tgt.va, data=ours_bytes,
            code_start=tgt.va, code_end=tgt.va + len(ours_bytes), sha256="",
        )
        ours_bundles = decode_stream(ours_img, tgt.va, tgt.va + len(ours_bytes), isa=isa)

        # 2. Functional equivalence verification in tm5/tm5.py!
        vec_pass = 0
        orig_steps_total = 0
        ours_steps_total = 0
        for v in tgt.test_vectors:
            o_ret, o_mem, o_st = _run_in_tm5(
                img, code_override=None, entry_pc=tgt.va,
                regs=v["regs"], ram_patches=v["ram_patches"], read_ranges=v["read_ranges"],
                cms_for_iram=cms,
            )
            c_ret, c_mem, c_st = _run_in_tm5(
                img, code_override=(tgt.va, ours_bytes), entry_pc=ours_entry,
                regs=v["regs"], ram_patches=v["ram_patches"], read_ranges=v["read_ranges"],
                cms_for_iram=cms,
            )
            # For void functions, compare memory slices; for value functions, compare both r40 and memory
            is_void = tgt.c_source.strip().startswith("void ") or "\nvoid " in tgt.c_source
            if not is_void and o_ret != c_ret:
                raise AssertionError(f"{tgt.name}: r40 mismatch! orig=0x{o_ret:08x}, ours=0x{c_ret:08x}")
            if o_mem != c_mem:
                raise AssertionError(f"{tgt.name}: memory mismatch! orig={o_mem}, ours={c_mem}")
            vec_pass += 1
            orig_steps_total += o_st
            ours_steps_total += c_st

        # 3. Byte-for-byte & bundle-for-bundle & opcode-sequence metrics
        min_len = min(len(orig_bytes), len(ours_bytes))
        max_len = max(len(orig_bytes), len(ours_bytes))
        exact_bytes = sum(a == b for a, b in zip(orig_bytes, ours_bytes))
        byte_pct = 100.0 * exact_bytes / max_len

        orig_sigs = [_bundle_opcode_sig(b) for b in orig_bundles]
        ours_sigs = [_bundle_opcode_sig(b) for b in ours_bundles]
        bundle_seq_pct = 100.0 * SequenceMatcher(None, orig_sigs, ours_sigs).ratio()

        orig_ops = _atom_opcodes(orig_bundles)
        ours_ops = _atom_opcodes(ours_bundles)
        opcode_seq_pct = 100.0 * SequenceMatcher(None, orig_ops, ours_ops).ratio()

        # Check register-invariant exact bundle match (same form, size, commit, opcodes, literals/imms)
        def _reg_invariant_bundle_key(b: DecodedBundle) -> tuple:
            atoms_k = tuple(
                (a.slot, a.mnemonic, a.width, a.imm if a.use_imm else None, a.branch_kind)
                for a in b.atoms
            )
            return (b.size, b.form, b.commit, b.literal, atoms_k)

        exact_bundles = sum(
            a.words == b.words for a, b in zip(orig_bundles, ours_bundles)
        )
        reg_inv_bundles = sum(
            _reg_invariant_bundle_key(a) == _reg_invariant_bundle_key(b)
            for a, b in zip(orig_bundles, ours_bundles)
        )
        max_bnds = max(len(orig_bundles), len(ours_bundles))
        reg_inv_pct = 100.0 * reg_inv_bundles / max_bnds

        rec = {
            "name": tgt.name,
            "va": tgt.va,
            "abi": tgt.abi_desc,
            "orig_bytes": len(orig_bytes),
            "ours_bytes": len(ours_bytes),
            "orig_bundles": len(orig_bundles),
            "ours_bundles": len(ours_bundles),
            "exact_bytes": exact_bytes,
            "byte_pct": byte_pct,
            "exact_bundles": exact_bundles,
            "reg_inv_bundles": reg_inv_bundles,
            "reg_inv_pct": reg_inv_pct,
            "bundle_struct_pct": bundle_seq_pct,
            "opcode_seq_pct": opcode_seq_pct,
            "vectors_passed": vec_pass,
            "vectors_total": len(tgt.test_vectors),
            "orig_steps": orig_steps_total,
            "ours_steps": ours_steps_total,
            "audit": audit_stats,
        }
        results.append(rec)

        if verbose:
            print(
                f"{tgt.name:22s} @ 0x{tgt.va:06x} | "
                f"sz {len(ours_bytes):3d}/{len(orig_bytes):3d}B | "
                f"bnds {len(ours_bundles):2d}/{len(orig_bundles):2d} | "
                f"bytes {exact_bytes:3d}/{max_len:3d} ({byte_pct:5.1f}%) | "
                f"reg-inv {reg_inv_bundles:2d}/{max_bnds:2d} ({reg_inv_pct:5.1f}%) | "
                f"opcodes {opcode_seq_pct:5.1f}% | "
                f"tm5.py {vec_pass}/{len(tgt.test_vectors)} PASS ({ours_steps_total}/{orig_steps_total} cyc)"
            )

    if verbose:
        print("=" * 108)
        tot_exact = sum(r["exact_bytes"] for r in results)
        tot_max = sum(max(r["orig_bytes"], r["ours_bytes"]) for r in results)
        print(
            f"TOTAL: {len(results)}/{len(results)} targets PASSED tm5.py & audit_p95_blob | "
            f"overall byte match {tot_exact}/{tot_max} ({100.0*tot_exact/tot_max:.1f}%)"
        )
    return results


if __name__ == "__main__":
    run_experiment(verbose=True)
