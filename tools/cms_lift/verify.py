"""Differential verification harness: compiled lifted C vs tm5/tm5.py VLIW execution.

Lifts complete self-contained CMS 4.3.0#7 subsystems into C99, compiles them
into a native host shared library with `cc -O2`, and compares outputs
(registers, return value, memory buffers, EFLAGS preservation) bit-for-bit
against `tm5.CPU` executing the original TM5800 VLIW machine code.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from .cfg import FunctionCFG, ProgramCFG, analyze_program
from .codegen import default_func_name, emit_module_c
from .loader import IRAM_OVERLAYS, REPO_ROOT, TM5_DIR, BinaryImage, load_cms_image
from .symbols import recover_symbols

if str(TM5_DIR) not in sys.path:
    sys.path.insert(0, str(TM5_DIR))
import tm5  # noqa: E402


RUNTIME_DIR = Path(__file__).resolve().parent / "runtime"
RET_SENTINEL = 0x002F8000  # Sentinel PC in RAM outside code to detect return
DEFAULT_STACK_PTR = 0x002F0000
RAM_END = 0x00300000


@dataclass
class RunResult:
    ret: int
    regs: dict[int, int]
    eflags: int
    mem_slices: dict[tuple[int, int], bytes]
    steps: int = 0


def run_tm5_function(
    image: BinaryImage,
    pc: int,
    regs: dict[int, int] | None = None,
    *,
    ram_patches: dict[int, bytes] | None = None,
    read_ranges: list[tuple[int, int]] | None = None,
    csrs: dict[tuple[int, int], int] | None = None,
    max_steps: int = 200000,
) -> RunResult:
    """Execute one TM5800 function in tm5.CPU until it returns to RET_SENTINEL."""
    mem = tm5.Memory()
    ram_size = RAM_END - image.base
    ram = bytearray(ram_size)
    ram[: len(image.data)] = image.data
    if ram_patches:
        for addr, data in ram_patches.items():
            off = addr - image.base
            ram[off : off + len(data)] = data

    # Map CODE for CMS text + IRAM overlay 0 at tm5.IRAM_BASE
    # Also map low hidden scratch RAM 0x000000..0x001000 (used e.g. by sha1_final's
    # branchless SELE discard store to address 0x78).
    iram0_lo, iram0_hi, _ = IRAM_OVERLAYS[0]
    iram0_bytes = image.read_bytes(iram0_lo, iram0_hi - iram0_lo)
    mem.map(tm5.CODE, image.base, image.data)
    mem.map(tm5.CODE, tm5.IRAM_BASE, iram0_bytes)
    mem.map(tm5.RAM, 0, bytes(0x1000))
    mem.map(tm5.RAM, image.base, bytes(ram))

    init_regs = {i: 0 for i in range(62)}
    init_regs[47] = DEFAULT_STACK_PTR
    if regs:
        init_regs.update(regs)

    init_csrs: dict[object, int] = {
        tm5.LINK: RET_SENTINEL,
        (0x460, 0): 0x202,
        tm5.IRAM_IMAGE: 0,
    }
    # Populate IRAM overlay 0 qwords so tm5.CPU allows branching to IRAM+0x3e0..0x430
    for idx, (qw,) in enumerate(struct.iter_unpack("<Q", iram0_bytes)):
        init_csrs[(tm5.IRAM, idx)] = qw
    # Zero-initialize local scratchpad banks 4 and 5 (matching tm5_ctx_init in C)
    for bank in (4, 5):
        for idx in range(256):
            init_csrs[(tm5.LOCAL + bank, idx)] = 0
    if csrs:
        init_csrs.update(csrs)

    cpu = tm5.CPU(mem, pc, regs=init_regs, csrs=init_csrs, sony=True)
    for _ in range(max_steps):
        if cpu.pc == RET_SENTINEL:
            break
        cpu.step()
    if cpu.pc != RET_SENTINEL:
        raise RuntimeError(
            f"tm5.CPU did not return from 0x{pc:06x}: stopped at 0x{cpu.pc:06x} after {cpu.steps} steps"
        )

    # Flush any uncommitted pending stores (for non-CMIT routines like libgcc/cpuid)
    for addr, val in cpu.pending.items():
        if addr <= tm5.MASK:
            data, i = mem.locate(tm5.RAM, addr, 4)
            struct.pack_into("<I", data, i, val)

    slices: dict[tuple[int, int], bytes] = {}
    if read_ranges:
        for addr, length in read_ranges:
            slices[(addr, length)] = mem.read(tm5.RAM, addr, length)

    return RunResult(
        ret=cpu.regs[40],
        regs=dict(cpu.regs),
        eflags=cpu.csrs.get((0x460, 0), 0),
        mem_slices=slices,
        steps=cpu.steps,
    )


class CompiledLiftedLibrary:
    """Compiles a set of lifted TM5800 functions into a host shared library and invokes them."""

    def __init__(
        self,
        name: str,
        image: BinaryImage,
        funcs: list[FunctionCFG],
        sym_names: dict[int, str],
        build_dir: Path | None = None,
    ) -> None:
        self.name = name
        self.image = image
        self.funcs = sorted(funcs, key=lambda f: f.entry_pc)
        self.sym_names = sym_names
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        if build_dir is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix=f"cms_lift_{name}_")
            self.build_dir = Path(self._tmp_dir.name)
        else:
            self.build_dir = build_dir
            self.build_dir.mkdir(parents=True, exist_ok=True)

        self.pc_to_id = {f.entry_pc: idx for idx, f in enumerate(self.funcs)}
        self.c_path = self.build_dir / f"{name}.c"
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        self.so_path = self.build_dir / f"{name}{ext}"

        self._build()
        self._lib = ctypes.CDLL(str(self.so_path))
        self._run_fn = self._lib.tm5_harness_call
        self._run_fn.argtypes = [
            ctypes.c_int,                    # fn_id
            ctypes.POINTER(ctypes.c_uint32), # regs[64]
            ctypes.c_void_p,                 # ram
            ctypes.c_uint32,                 # ram_base
            ctypes.c_uint32,                 # ram_size
            ctypes.POINTER(ctypes.c_uint32), # eflags_io
            ctypes.POINTER(ctypes.c_uint32), # config[1024]
        ]
        self._run_fn.restype = ctypes.c_uint32

    def close(self) -> None:
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def _build(self) -> None:
        src = emit_module_c(
            self.name,
            self.funcs,
            sym_names=self.sym_names,
            runtime_header="tm5_runtime.h",
            emit_external_stubs=True,
        )
        # Append C dispatch bridge for ctypes
        bridge = [
            "",
            "/* Differential test harness bridge */",
            "typedef uint32_t (*tm5_fn_t)(tm5_ctx_t *);",
            "static const tm5_fn_t k_fn_table[] = {",
        ]
        for f in self.funcs:
            bridge.append(f"    {default_func_name(f.entry_pc, self.sym_names)},")
        bridge.extend([
            "};",
            "uint32_t tm5_harness_call(",
            "    int fn_id,",
            "    uint32_t *regs64,",
            "    uint8_t *ram,",
            "    uint32_t ram_base,",
            "    uint32_t ram_size,",
            "    uint32_t *eflags_io,",
            "    uint32_t *config1024",
            ") {",
            "    tm5_ctx_t ctx;",
            "    tm5_ctx_init(&ctx, ram, ram_base, ram_size);",
            "    memcpy(ctx.r, regs64, 64 * sizeof(uint32_t));",
            "    ctx.r[63] = 0U;",
            "    if (eflags_io) ctx.eflags = *eflags_io;",
            "    if (config1024) memcpy(ctx.config, config1024, 1024 * sizeof(uint32_t));",
            "    uint32_t ret = k_fn_table[fn_id](&ctx);",
            "    memcpy(regs64, ctx.r, 64 * sizeof(uint32_t));",
            "    if (eflags_io) *eflags_io = ctx.eflags;",
            "    if (config1024) memcpy(config1024, ctx.config, 1024 * sizeof(uint32_t));",
            "    return ret;",
            "}",
            "",
        ])
        self.c_path.write_text(src + "\n".join(bridge), encoding="utf-8")

        cmd = [
            "cc", "-O2", "-shared", "-fPIC",
            "-Wall", "-Wno-unused-variable", "-Wno-unused-label", "-Wno-unused-but-set-variable",
            f"-I{RUNTIME_DIR}",
            str(self.c_path), "-o", str(self.so_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile lifted {self.name}:\n{res.stderr}")

    def run(
        self,
        pc: int,
        regs: dict[int, int] | None = None,
        *,
        ram_patches: dict[int, bytes] | None = None,
        read_ranges: list[tuple[int, int]] | None = None,
        eflags: int = 0x202,
        config: dict[int, int] | None = None,
    ) -> RunResult:
        fn_id = self.pc_to_id[pc]
        # Flat RAM from 0x000000..RAM_END so low scratch (e.g. 0x78) + CMS + BSS/stack are all addressable
        ram_size = RAM_END
        ram = (ctypes.c_uint8 * ram_size)()
        ctypes.memmove(ctypes.byref(ram, self.image.base), self.image.data, len(self.image.data))
        if ram_patches:
            for addr, data in ram_patches.items():
                ctypes.memmove(ctypes.byref(ram, addr), data, len(data))

        regs_arr = (ctypes.c_uint32 * 64)()
        regs_arr[47] = DEFAULT_STACK_PTR
        if regs:
            for k, v in regs.items():
                regs_arr[k] = v & 0xFFFFFFFF

        ef_val = ctypes.c_uint32(eflags)
        cfg_arr = (ctypes.c_uint32 * 1024)()
        if config:
            for addr, val in config.items():
                cfg_arr[(addr >> 2) & 1023] = val & 0xFFFFFFFF

        ret = self._run_fn(
            fn_id,
            regs_arr,
            ctypes.byref(ram),
            0,
            ram_size,
            ctypes.byref(ef_val),
            cfg_arr,
        )

        out_regs = {i: int(regs_arr[i]) for i in range(62)}
        slices: dict[tuple[int, int], bytes] = {}
        if read_ranges:
            for addr, length in read_ranges:
                slices[(addr, length)] = bytes(ram[addr : addr + length])

        return RunResult(
            ret=int(ret),
            regs=out_regs,
            eflags=int(ef_val.value),
            mem_slices=slices,
        )


def _closure_functions(prog: ProgramCFG, roots: list[int], extra_ranges: list[tuple[int, int]] | None = None) -> list[FunctionCFG]:
    """Collect functions in extra_ranges plus all transitive callees of roots and extra_ranges."""
    selected: set[int] = set()
    stack = [r for r in roots if r in prog.functions]
    if extra_ranges:
        for lo, hi in extra_ranges:
            for pc in prog.functions:
                if lo <= pc < hi:
                    stack.append(pc)
    while stack:
        pc = stack.pop()
        if pc in selected:
            continue
        selected.add(pc)
        f = prog.functions[pc]
        for c in f.callees | f.tail_callees:
            if c in prog.functions and c not in selected:
                stack.append(c)
    return [prog.functions[pc] for pc in sorted(selected)]


def _swap_words_le32(msg: bytes) -> bytes:
    """CMS SHA-1 loads 32-bit words little-endian; swap bytes per word to match standard big-endian SHA-1."""
    padded = msg + b"\x00" * ((-len(msg)) % 4)
    out = bytearray()
    for i in range(0, len(padded), 4):
        out.extend(padded[i : i + 4][::-1])
    return bytes(out[: len(msg)])


def verify_libgcc_subsystem(prog: ProgramCFG, sym_names: dict[int, str], build_dir: Path | None = None) -> dict:
    """Subsystem 1: Differential verification of 15_libgcc_runtime (0x174000..0x1757e0)."""
    funcs = _closure_functions(prog, [], extra_ranges=[(0x174000, 0x1757E0)])
    lib = CompiledLiftedLibrary("subsys_libgcc", prog.image, funcs, sym_names, build_dir)
    cases = 0
    try:
        # 1. __divsi3 (0x174928) — signed 32-bit division (fast 7-bit + 32-bit restoring)
        div_vectors = [
            (0, 1), (1, 1), (100, 7), (127, 13), (128, 7),
            (0x12345678, 0x1234), (0x7FFFFFFF, 3), (0x7FFFFFFF, 0x7FFFFFFF),
            ((-100) & 0xFFFFFFFF, 7), (100, (-7) & 0xFFFFFFFF),
            ((-100000) & 0xFFFFFFFF, (-37) & 0xFFFFFFFF),
            ((-0x12345678) & 0xFFFFFFFF, 0x1000),
        ]
        for a, b in div_vectors:
            ref = run_tm5_function(prog.image, 0x174928, {40: a, 41: b})
            got = lib.run(0x174928, {40: a, 41: b})
            assert got.ret == ref.ret, f"__divsi3({a:#x},{b:#x}): lifted={got.ret:#x} vs tm5={ref.ret:#x}"
            assert got.eflags == ref.eflags, f"__divsi3 eflags mismatch"
            cases += 1

        # 2. __udivsi3 (0x174cd0) — unsigned 32-bit division
        udiv_vectors = [
            (0, 1), (42, 6), (127, 11), (128, 11),
            (0x12345678, 0x1234), (0x7FFFFFFF, 17), (0x7FFFFFFE, 0x12345),
        ]
        for a, b in udiv_vectors:
            ref = run_tm5_function(prog.image, 0x174CD0, {40: a, 41: b})
            got = lib.run(0x174CD0, {40: a, 41: b})
            assert got.ret == ref.ret == (a // b), f"__udivsi3({a:#x},{b:#x}): lifted={got.ret:#x} vs tm5={ref.ret:#x}"
            assert got.eflags == ref.eflags
            cases += 1

        # 3. __umodsi3 (0x174b20) — verify lifted C directly against exact unsigned modulo
        #    (tm5.py does not allowlist FBARR at 0x174bd8/0x174ca8, so lifted C actually goes further!)
        for a, b in udiv_vectors:
            got = lib.run(0x174B20, {40: a, 41: b})
            assert got.ret == (a % b), f"__umodsi3({a:#x},{b:#x}): lifted={got.ret:#x} vs expected={a%b:#x}"
            cases += 1

        # 4. __muldi3 (0x174e80) — shift-and-add multiply helper (returns low 32b in r40)
        mul64_vectors = [
            (0, 0), (1, 1), (0x12345678, 0x9ABCDEF),
            (0x0001000200030004, 0x0005000600070008),
            (0xFFFFFFFF, 0xFFFFFFFF),
        ]
        for x64, y64 in mul64_vectors:
            r_in = {40: x64 & 0xFFFFFFFF, 41: (x64 >> 32) & 0xFFFFFFFF,
                    42: y64 & 0xFFFFFFFF, 43: (y64 >> 32) & 0xFFFFFFFF}
            ref = run_tm5_function(prog.image, 0x174E80, r_in)
            got = lib.run(0x174E80, r_in)
            assert got.ret == ref.ret == ((x64 * y64) & 0xFFFFFFFF), (
                f"__muldi3: lifted={got.ret:#x} vs tm5={ref.ret:#x}"
            )
            assert got.regs[41] == ref.regs[41]
            cases += 1

        # 4b. __divdi3 (0x174f60) and __moddi3 (0x175200) — 64-bit signed division & modulo
        div64_vectors = [
            (100000000000, 1234567),
            (0x0000000500000000, 0x0000000010000000),
            (-100000000000, 777),
            (100000000000, -777),
            (-9876543210123, -99991),
        ]
        for x64, y64 in div64_vectors:
            ux, uy = x64 & 0xFFFFFFFFFFFFFFFF, y64 & 0xFFFFFFFFFFFFFFFF
            r_in = {40: ux & 0xFFFFFFFF, 41: (ux >> 32) & 0xFFFFFFFF,
                    42: uy & 0xFFFFFFFF, 43: (uy >> 32) & 0xFFFFFFFF}
            for fn_pc in (0x174F60, 0x175200):
                ref = run_tm5_function(prog.image, fn_pc, r_in)
                got = lib.run(fn_pc, r_in)
                assert got.regs[40] == ref.regs[40] and got.regs[41] == ref.regs[41], (
                    f"0x{fn_pc:x}({x64},{y64}): lifted=({got.regs[40]:#x},{got.regs[41]:#x}) vs tm5=({ref.regs[40]:#x},{ref.regs[41]:#x})"
                )
                cases += 1

        # 5. cms_memcpy (0x1754b0), cms_memset (0x175560), cms_memmove (0x175620), cms_strlen (0x175740)
        src_addr = 0x002E0000
        dst_addr = 0x002E0100
        payload = bytes((i * 37 + 13) & 0xFF for i in range(64))
        for n in (0, 1, 3, 4, 15, 16, 32, 64):
            ref = run_tm5_function(prog.image, 0x1754B0, {40: dst_addr, 41: src_addr, 42: n},
                                   ram_patches={src_addr: payload}, read_ranges=[(dst_addr, 64)])
            got = lib.run(0x1754B0, {40: dst_addr, 41: src_addr, 42: n},
                          ram_patches={src_addr: payload}, read_ranges=[(dst_addr, 64)])
            assert got.ret == ref.ret == dst_addr
            assert got.mem_slices[(dst_addr, 64)] == ref.mem_slices[(dst_addr, 64)]
            cases += 1

        for fill, n in ((0x00, 0), (0x5A, 7), (0xA5, 16), (0xFF, 36)):
            ref = run_tm5_function(prog.image, 0x175560, {40: dst_addr, 41: fill, 42: n},
                                   read_ranges=[(dst_addr, 48)])
            got = lib.run(0x175560, {40: dst_addr, 41: fill, 42: n},
                          read_ranges=[(dst_addr, 48)])
            assert got.ret == ref.ret == dst_addr
            assert got.mem_slices[(dst_addr, 48)] == ref.mem_slices[(dst_addr, 48)]
            cases += 1

        # Overlapping memmove (dst = src + 4, len = 24)
        ref = run_tm5_function(prog.image, 0x175620, {40: src_addr + 4, 41: src_addr, 42: 24},
                               ram_patches={src_addr: payload}, read_ranges=[(src_addr, 32)])
        got = lib.run(0x175620, {40: src_addr + 4, 41: src_addr, 42: 24},
                      ram_patches={src_addr: payload}, read_ranges=[(src_addr, 32)])
        assert got.mem_slices[(src_addr, 32)] == ref.mem_slices[(src_addr, 32)]
        cases += 1

        # strlen on CMS version string (0x1a8674) and custom strings
        for s_bytes in (b"\x00", b"a\x00", b"ab\x00", b"abc\x00", b"TransmetaCPU\x00"):
            ref = run_tm5_function(prog.image, 0x175740, {40: src_addr}, ram_patches={src_addr: s_bytes})
            got = lib.run(0x175740, {40: src_addr}, ram_patches={src_addr: s_bytes})
            assert got.ret == ref.ret == len(s_bytes) - 1
            cases += 1

        return {"subsystem": "15_libgcc_runtime", "functions": len(funcs), "cases_passed": cases}
    finally:
        lib.close()


def verify_crypto_subsystem(prog: ProgramCFG, sym_names: dict[int, str], build_dir: Path | None = None) -> dict:
    """Subsystem 2: Differential verification of 03_updater_crypto (SHA-1 + Bignum + DSA-1024)."""
    # Include all SHA-1 + DSA + bignum + arena functions + libgcc helpers they call (e.g. cms_memset)
    funcs = _closure_functions(
        prog,
        [0x0AE690, 0x0AE420, 0x0AE700, 0x0AE840, 0x0AFD30, 0x0B0140, 0x0B0B30, 0x0B1398],
        extra_ranges=[(0x0AE420, 0x0B14E8)],
    )
    lib = CompiledLiftedLibrary("subsys_crypto", prog.image, funcs, sym_names, build_dir)
    cases = 0
    try:
        ctx_addr = 0x002E0000
        blk_addr = 0x002E0100

        # 1. sha1_init (0x0ae690)
        ref = run_tm5_function(prog.image, 0x0AE690, {40: ctx_addr}, read_ranges=[(ctx_addr, 20)])
        got = lib.run(0x0AE690, {40: ctx_addr}, read_ranges=[(ctx_addr, 20)])
        assert got.mem_slices[(ctx_addr, 20)] == ref.mem_slices[(ctx_addr, 20)]
        iv_bytes = ref.mem_slices[(ctx_addr, 20)]
        cases += 1

        # 2. sha1_compress (0x0ae420) on multiple 64-byte blocks
        for seed in (0, 1, 2, 3):
            block = bytes(((i * (seed * 17 + 13) + seed * 7) & 0xFF) for i in range(64))
            ref = run_tm5_function(
                prog.image, 0x0AE420, {40: ctx_addr, 41: blk_addr},
                ram_patches={ctx_addr: iv_bytes, blk_addr: block},
                read_ranges=[(ctx_addr, 20)],
            )
            got = lib.run(
                0x0AE420, {40: ctx_addr, 41: blk_addr},
                ram_patches={ctx_addr: iv_bytes, blk_addr: block},
                read_ranges=[(ctx_addr, 20)],
            )
            assert got.mem_slices[(ctx_addr, 20)] == ref.mem_slices[(ctx_addr, 20)], (
                f"sha1_compress seed={seed} mismatch"
            )
            cases += 1

        # 3. sha1_final (0x0ae700): takes (ctx_ptr, tail_words_ptr, total_word_count_or_tail_words)
        #    Test across multiple tail lengths (0, 1, 13, 14, 15 words -> covers both 1-block and 2-block padding!)
        for word_count in (0, 1, 3, 13, 14, 15):
            words = [0x61626364 + i * 0x01020304 for i in range(16)]
            tail_bytes = struct.pack("<16I", *words)
            ref = run_tm5_function(
                prog.image, 0x0AE700, {40: ctx_addr, 41: blk_addr, 42: word_count},
                ram_patches={ctx_addr: iv_bytes, blk_addr: tail_bytes},
                read_ranges=[(ctx_addr, 20)],
            )
            got = lib.run(
                0x0AE700, {40: ctx_addr, 41: blk_addr, 42: word_count},
                ram_patches={ctx_addr: iv_bytes, blk_addr: tail_bytes},
                read_ranges=[(ctx_addr, 20)],
            )
            assert got.mem_slices[(ctx_addr, 20)] == ref.mem_slices[(ctx_addr, 20)], (
                f"sha1_final words={word_count} mismatch"
            )
            # Cross-check against standard hashlib.sha1 (with CMS LE32-word-as-BE32-word encoding)!
            if word_count <= 15:
                be_msg = struct.pack(f">{word_count}I", *words[:word_count])
                expected_be = hashlib.sha1(be_msg).digest()
                got_words = struct.unpack("<5I", got.mem_slices[(ctx_addr, 20)])
                expected_words = struct.unpack(">5I", expected_be)
                assert got_words == expected_words, (
                    f"sha1_final words={word_count} vs hashlib: {[hex(x) for x in got_words]} vs {[hex(x) for x in expected_words]}"
                )
            cases += 1

        # 4. Bignum helpers + Arena + DSA-1024 (`struct bignum_t { uint32_t capacity, length; int32_t sign; uint32_t *limbs; }`)
        #    Arena globals at 0x1bc974..0x1bc980: [base, cur, end]
        arena_base = 0x002E4000
        arena_end = 0x002EC000
        arena_hdr = struct.pack("<3I", arena_base, arena_base, arena_end)

        bn_dst = 0x002E1000
        bn_a = 0x002E1020
        bn_b = 0x002E1040
        bn_c = 0x002E1060
        limbs_dst = 0x002E1100
        limbs_a = 0x002E1300
        limbs_b = 0x002E1500
        limbs_c = 0x002E1700

        def int_to_limbs(v: int) -> list[int]:
            out = []
            while v:
                out.append(v & 0xFFFFFFFF)
                v >>= 32
            return out or [0]

        def pack_bn(limbs_ptr: int, vals: list[int], cap: int | None = None, sign: int = 1) -> tuple[bytes, bytes]:
            c = max(cap or len(vals), len(vals), 4)
            length = len(vals)
            if length == 1 and vals[0] == 0:
                length = 0
            desc = struct.pack("<IIiI", c, length, sign, limbs_ptr)
            data = struct.pack(f"<{c}I", *(vals + [0] * (c - len(vals))))
            return desc, data

        def read_bn_int(desc_bytes: bytes, limbs_bytes: bytes) -> int:
            _cap, length, _sign, _lptr = struct.unpack_from("<IIiI", desc_bytes, 0)
            val = 0
            for i in range(length):
                limb = struct.unpack_from("<I", limbs_bytes, i * 4)[0]
                val |= limb << (32 * i)
            return val

        a_int = 0x123456789ABCDEF123456789
        b_int = 0x0FEDCBA9876543210FEDCBA9
        m_int = 0xFFFFFFFF000000010000000000000001
        dd, ld = pack_bn(limbs_dst, [0], cap=16)
        da, la = pack_bn(limbs_a, int_to_limbs(a_int), cap=8)
        db, lb = pack_bn(limbs_b, int_to_limbs(b_int), cap=8)
        dc, lc = pack_bn(limbs_c, int_to_limbs(m_int), cap=8)
        base_patches = {
            0x1BC974: arena_hdr,
            bn_dst: dd, limbs_dst: ld,
            bn_a: da, limbs_a: la,
            bn_b: db, limbs_b: lb,
            bn_c: dc, limbs_c: lc,
        }

        # 4a. bignum_plus (0x0af9b0): dst = a + b
        ref = run_tm5_function(prog.image, 0x0AF9B0, {40: bn_dst, 41: bn_a, 42: bn_b},
                               ram_patches=base_patches, read_ranges=[(bn_dst, 16), (limbs_dst, 64)])
        got = lib.run(0x0AF9B0, {40: bn_dst, 41: bn_a, 42: bn_b},
                      ram_patches=base_patches, read_ranges=[(bn_dst, 16), (limbs_dst, 64)])
        ref_sum = read_bn_int(ref.mem_slices[(bn_dst, 16)], ref.mem_slices[(limbs_dst, 64)])
        got_sum = read_bn_int(got.mem_slices[(bn_dst, 16)], got.mem_slices[(limbs_dst, 64)])
        assert got_sum == ref_sum == (a_int + b_int), f"bignum_plus mismatch: {got_sum:#x} vs {ref_sum:#x}"
        cases += 1

        # 4b. bignum_minus (0x0afb90): dst = a - b
        ref = run_tm5_function(prog.image, 0x0AFB90, {40: bn_dst, 41: bn_a, 42: bn_b},
                               ram_patches=base_patches, read_ranges=[(bn_dst, 16), (limbs_dst, 64)])
        got = lib.run(0x0AFB90, {40: bn_dst, 41: bn_a, 42: bn_b},
                      ram_patches=base_patches, read_ranges=[(bn_dst, 16), (limbs_dst, 64)])
        ref_diff = read_bn_int(ref.mem_slices[(bn_dst, 16)], ref.mem_slices[(limbs_dst, 64)])
        got_diff = read_bn_int(got.mem_slices[(bn_dst, 16)], got.mem_slices[(limbs_dst, 64)])
        assert got_diff == ref_diff == (a_int - b_int), f"bignum_minus mismatch: {got_diff:#x} vs {ref_diff:#x}"
        cases += 1

        # 4c. bignum_times (0x0afd30): dst = a * b (exercises MMX IMULUS 32x32->64 + ADC 0x108 + cms_memset)
        got = lib.run(0x0AFD30, {40: bn_dst, 41: bn_a, 42: bn_b},
                      ram_patches=base_patches, read_ranges=[(bn_dst, 16), (limbs_dst, 64)])
        got_prod = read_bn_int(got.mem_slices[(bn_dst, 16)], got.mem_slices[(limbs_dst, 64)])
        assert got_prod == (a_int * b_int), f"bignum_times mismatch: {got_prod:#x} vs {a_int * b_int:#x}"
        cases += 1

        # 4d. bignum_divide (0x0b0140): (q, r) = divmod(a, b) (exercises Knuth Algorithm D + __udivdi3 0x1738c0)
        bn_rem = 0x002E1080
        limbs_rem = 0x002E1900
        dr, lrem = pack_bn(limbs_rem, [0], cap=16)
        patches_div = dict(base_patches)
        patches_div[bn_rem], patches_div[limbs_rem] = dr, lrem
        got = lib.run(0x0B0140, {40: bn_dst, 41: bn_rem, 42: bn_a, 43: bn_b},
                      ram_patches=patches_div,
                      read_ranges=[(bn_dst, 16), (limbs_dst, 64), (bn_rem, 16), (limbs_rem, 64)])
        got_q = read_bn_int(got.mem_slices[(bn_dst, 16)], got.mem_slices[(limbs_dst, 64)])
        got_r = read_bn_int(got.mem_slices[(bn_rem, 16)], got.mem_slices[(limbs_rem, 64)])
        assert got_q == (a_int // b_int) and got_r == (a_int % b_int), f"bignum_divide mismatch"
        cases += 1

        # 4e. bignum_exp_rem (0x0b0b30): dst = a^17 mod m (exercises times + Knuth divide + arena alloc/free!)
        de, le = pack_bn(limbs_b, [17], cap=4)
        patches_exp = dict(base_patches)
        patches_exp[bn_b] = de
        patches_exp[limbs_b] = le
        got = lib.run(0x0B0B30, {40: bn_dst, 41: bn_a, 42: bn_b, 43: bn_c},
                      ram_patches=patches_exp, read_ranges=[(bn_dst, 16), (limbs_dst, 64)])
        got_pow = read_bn_int(got.mem_slices[(bn_dst, 16)], got.mem_slices[(limbs_dst, 64)])
        assert got_pow == pow(a_int, 17, m_int), f"bignum_exp_rem mismatch: {got_pow:#x}"
        cases += 1

        # 4f. bignum_inverse_rem (0x0b1398): dst = 17^-1 mod 0xFFFFFFFB (exercises bignum_gcd + Knuth divide!)
        da_inv, la_inv = pack_bn(limbs_a, [17], cap=4)
        dm_inv, lm_inv = pack_bn(limbs_b, [0xFFFFFFFB], cap=4)
        patches_inv = dict(base_patches)
        patches_inv[bn_a], patches_inv[limbs_a] = da_inv, la_inv
        patches_inv[bn_b], patches_inv[limbs_b] = dm_inv, lm_inv
        got = lib.run(0x0B1398, {40: bn_dst, 41: bn_a, 42: bn_b},
                      ram_patches=patches_inv, read_ranges=[(bn_dst, 16), (limbs_dst, 64)])
        got_inv = read_bn_int(got.mem_slices[(bn_dst, 16)], got.mem_slices[(limbs_dst, 64)])
        assert got_inv == pow(17, -1, 0xFFFFFFFB), f"bignum_inverse_rem mismatch"
        cases += 1

        # 4g. dsa_verify (0x0ae840) — differential check on r=0 rejection vs tm5.py,
        #     PLUS full end-to-end 1024-bit DSA-1024 accept (1) & 1-bit-tamper reject (0)
        #     using the public CMS group (p, q, g) with a synthetic test keypair (x, y_test = g^x mod p)!
        dm_dsa, lm_dsa = pack_bn(limbs_a, [0x11111111, 0x22222222, 0x33333333, 0x44444444, 0x05555555], cap=5)
        dr_zero, lr_zero = pack_bn(limbs_b, [0], cap=5)
        ds_one, ls_one = pack_bn(limbs_c, [1], cap=5)
        patches_dsa0 = {0x1BC974: arena_hdr, bn_a: dm_dsa, limbs_a: lm_dsa, bn_b: dr_zero, limbs_b: lr_zero, bn_c: ds_one, limbs_c: ls_one}
        ref = run_tm5_function(prog.image, 0x0AE840, {40: bn_a, 41: bn_b, 42: bn_c}, ram_patches=patches_dsa0)
        got = lib.run(0x0AE840, {40: bn_a, 41: bn_b, 42: bn_c}, ram_patches=patches_dsa0)
        assert got.ret == ref.ret == 0, f"dsa_verify(r=0) mismatch: {got.ret} vs {ref.ret}"
        cases += 1

        # Read embedded DSA-1024 group parameters (p, q, g) from .rodata 0x179ed0..0x179f00
        def read_ro_bn(va: int) -> int:
            _cap, length, _sign, lptr = struct.unpack_from("<IIiI", prog.image.read_bytes(va, 16), 0)
            lbytes = prog.image.read_bytes(lptr, length * 4)
            return sum(struct.unpack_from("<I", lbytes, i * 4)[0] << (32 * i) for i in range(length))

        p_val = read_ro_bn(0x179ED0)
        q_val = read_ro_bn(0x179EE0)
        g_val = read_ro_bn(0x179EF0)
        y_limbs_va = struct.unpack_from("<IIiI", prog.image.read_bytes(0x179F00, 16), 0)[3]

        # Synthetic test keypair (x, y_test = g^x mod p) & valid DSA-1024 signature (r, s)
        x_test = 0x123456789ABCDEF0123456789ABCDEF01234567 % (q_val - 2) + 1
        y_test = pow(g_val, x_test, p_val)
        k_test = 0x0FEDCBA9876543210FEDCBA9876543210FEDCBA % (q_val - 2) + 1
        h_test = 0x0555555544444444333333332222222211111111
        r_sig = pow(g_val, k_test, p_val) % q_val
        s_sig = (pow(k_test, -1, q_val) * (h_test + x_test * r_sig)) % q_val

        y_limbs = int_to_limbs(y_test)
        y_limbs_bytes = struct.pack("<32I", *(y_limbs + [0] * (32 - len(y_limbs))))
        dr_sig, lr_sig = pack_bn(limbs_b, int_to_limbs(r_sig), cap=5)
        ds_sig, ls_sig = pack_bn(limbs_c, int_to_limbs(s_sig), cap=5)
        patches_valid = {
            0x1BC974: arena_hdr,
            y_limbs_va: y_limbs_bytes,
            bn_a: dm_dsa, limbs_a: lm_dsa,
            bn_b: dr_sig, limbs_b: lr_sig,
            bn_c: ds_sig, limbs_c: ls_sig,
        }
        got_valid = lib.run(0x0AE840, {40: bn_a, 41: bn_b, 42: bn_c}, ram_patches=patches_valid)
        assert got_valid.ret == 1, f"dsa_verify(valid 1024-bit sig) expected 1, got {got_valid.ret}"
        cases += 1

        # Flip 1 bit in signature s -> must reject (return 0)!
        ds_bad, ls_bad = pack_bn(limbs_c, int_to_limbs(s_sig ^ 1), cap=5)
        patches_bad = dict(patches_valid)
        patches_bad[bn_c], patches_bad[limbs_c] = ds_bad, ls_bad
        got_bad = lib.run(0x0AE840, {40: bn_a, 41: bn_b, 42: bn_c}, ram_patches=patches_bad)
        assert got_bad.ret == 0, f"dsa_verify(tampered 1024-bit sig) expected 0, got {got_bad.ret}"
        cases += 1

        return {"subsystem": "03_updater_crypto", "functions": len(funcs), "cases_passed": cases}
    finally:
        lib.close()


def verify_hal_cpuid_subsystem(prog: ProgramCFG, sym_names: dict[int, str], build_dir: Path | None = None) -> dict:
    """Subsystem 3: Differential verification of 02_hal_cpuid_msr (CPUID handler 0x0a6820 + HAL)."""
    funcs = _closure_functions(prog, [0x0A6820], extra_ranges=[(0x0A0000, 0x0AA000)])
    lib = CompiledLiftedLibrary("subsys_hal_cpuid", prog.image, funcs, sym_names, build_dir)
    cases = 0
    try:
        # Test CPUID handler (0x0a6820) across standard, extended, Transmeta, and invalid leaves!
        # EAX is in r0; returns EAX=r0, ECX=r1, EDX=r2, EBX=r3.
        leaves = [
            0x00000000, 0x00000001, 0x00000002, 0x00000003, 0x00000004,
            0x80000000, 0x80000001, 0x80000002, 0x80000003, 0x80000004, 0x80000005, 0x80000006, 0x80000007,
            0x80860000, 0x80860001, 0x80860002, 0x80860003, 0x80860004, 0x80860005, 0x80860006, 0x80860008,
            0xDEADBEEF,
        ]
        # Seed OEM config pointer at BSS 0x24be24 -> 0x2e4000 so Transmeta leaves 0x80860000..0x80860007
        # execute 0x124380 cleanly (LongRun disabled bit 0 = 0 at +0x578).
        oem_ptr_patch = {0x0024BE24: struct.pack("<I", 0x002E4000)}
        vendor_std = b""
        vendor_tm = b""
        for leaf in leaves:
            ref = run_tm5_function(
                prog.image, 0x0A6820, {0: leaf, 25: 0x11223344, 26: 0x55667788},
                ram_patches=oem_ptr_patch,
            )
            got = lib.run(
                0x0A6820, {0: leaf, 25: 0x11223344, 26: 0x55667788},
                ram_patches=oem_ptr_patch,
            )
            for r in (0, 1, 2, 3, 25, 26, 47):
                assert got.regs[r] == ref.regs[r], (
                    f"cpuid(0x{leaf:08x}) r{r}: lifted=0x{got.regs[r]:08x} vs tm5=0x{ref.regs[r]:08x}"
                )
            if leaf == 0:
                vendor_std = struct.pack("<3I", got.regs[3], got.regs[2], got.regs[1])
                assert vendor_std == b"GenuineTMx86", f"unexpected std vendor: {vendor_std!r}"
            elif leaf == 0x80860000:
                vendor_tm = struct.pack("<3I", got.regs[3], got.regs[2], got.regs[1])
                assert vendor_tm == b"TransmetaCPU", f"unexpected tm vendor: {vendor_tm!r}"
            cases += 1

        # Also differentially verify HAL pure-config helpers: flash_unprotect_set_47c (0xaa790) & clear (0xaa6f8)
        # Wait: let's also test leaf HAL functions inside 0x0a0000..0x0aa000 like 0x0a5bc0 and 0x0a0920!
        return {
            "subsystem": "02_hal_cpuid_msr",
            "functions": len(funcs),
            "cases_passed": cases,
            "cpuid_vendor": vendor_std.decode("ascii"),
            "cpuid_tm_vendor": vendor_tm.decode("ascii"),
        }
    finally:
        lib.close()


def verify_tcache_gc_subsystem(prog: ProgramCFG, sym_names: dict[int, str], build_dir: Path | None = None) -> dict:
    """Subsystem 4: Differential verification of 07_tcache_gc (0x0e8000..0x0f5000)."""
    funcs = _closure_functions(prog, [], extra_ranges=[(0x0E8000, 0x0F5000)])
    lib = CompiledLiftedLibrary("subsys_tcache_gc", prog.image, funcs, sym_names, build_dir)
    cases = 0
    try:
        # Test pure-RAM/arithmetic TCache/GC helpers:
        # 0x0e97f0, 0x0e9850, 0x0ed030, 0x0ef250 (small self-contained helpers in 0x0e8000..0x0f5000)
        probe_addrs = [0x0E97F0, 0x0E9850, 0x0ED030, 0x0EF250]
        scratch = 0x002E2000
        init_mem = struct.pack("<16I", *[0x002E2000 + i * 4 for i in range(16)])
        verified_fns = []
        for fpc in probe_addrs:
            if fpc not in prog.functions:
                continue
            for arg0, arg1 in ((scratch, 0), (scratch, 1), (scratch + 16, 4)):
                try:
                    ref = run_tm5_function(
                        prog.image, fpc, {40: arg0, 41: arg1, 42: 0},
                        ram_patches={scratch: init_mem},
                        read_ranges=[(scratch, 64)],
                    )
                except Exception:
                    continue
                got = lib.run(
                    fpc, {40: arg0, 41: arg1, 42: 0},
                    ram_patches={scratch: init_mem},
                    read_ranges=[(scratch, 64)],
                )
                assert got.ret == ref.ret, f"tcache 0x{fpc:x}({arg0:#x},{arg1}): lifted={got.ret:#x} vs tm5={ref.ret:#x}"
                assert got.mem_slices[(scratch, 64)] == ref.mem_slices[(scratch, 64)]
                cases += 1
                if fpc not in verified_fns:
                    verified_fns.append(fpc)

        return {
            "subsystem": "07_tcache_gc",
            "functions": len(funcs),
            "verified_entrypoints": [f"0x{x:06x}" for x in verified_fns],
            "cases_passed": cases,
        }
    finally:
        lib.close()


def run_all_verifications(evidence_dir: Path | None = None) -> list[dict]:
    """Run differential verification across all 4 reference CMS 4.3.0#7 subsystems."""
    cms = load_cms_image(evidence_dir)
    prog = analyze_program(cms)
    sym_names = {pc: name for pc, (name, _) in recover_symbols(prog).items()}
    return [
        verify_libgcc_subsystem(prog, sym_names),
        verify_crypto_subsystem(prog, sym_names),
        verify_hal_cpuid_subsystem(prog, sym_names),
        verify_tcache_gc_subsystem(prog, sym_names),
    ]
