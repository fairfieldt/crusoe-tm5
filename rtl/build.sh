#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build/tm5-rtl}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)}"

CORE_SRCS=(
    "$ROOT/rtl/src/tm5_pkg.sv"
    "$ROOT/rtl/src/tm5_decode.sv"
    "$ROOT/rtl/src/tm5_btb.sv"
    "$ROOT/rtl/src/tm5_regfile.sv"
    "$ROOT/rtl/src/tm5_csr.sv"
    "$ROOT/rtl/src/tm5_fpu.sv"
    "$ROOT/rtl/src/tm5_alu.sv"
    "$ROOT/rtl/src/tm5_bru.sv"
    "$ROOT/rtl/src/tm5_gsb.sv"
    "$ROOT/rtl/src/tm5_lsu.sv"
    "$ROOT/rtl/src/tm5_core.sv"
)

AXI_SRCS=(
    "${CORE_SRCS[@]}"
    "$ROOT/rtl/src/tm5_icache.sv"
    "$ROOT/rtl/src/tm5_dcache.sv"
    "$ROOT/rtl/src/tm5_axi_top.sv"
)

mkdir -p "$BUILD_DIR"

echo "==> Verilator strict lint: tm5_core (-Wall -Werror)"
verilator --lint-only -Wall -Werror-LATCH -Werror-WIDTH -Werror-UNOPTFLAT \
    --top-module tm5_core "${CORE_SRCS[@]}"

echo "==> Verilator strict lint: tm5_axi_top (-Wall -Werror)"
verilator --lint-only -Wall -Werror-LATCH -Werror-WIDTH -Werror-UNOPTFLAT \
    --top-module tm5_axi_top "${AXI_SRCS[@]}"

echo "==> Verilator strict lint: cl_tm5_top (AWS F2 512-bit AXI4 wrapper, -Wall -Werror)"
verilator --lint-only -Wall -Werror-LATCH -Werror-WIDTH -Werror-UNOPTFLAT \
    --top-module cl_tm5_top "${AXI_SRCS[@]}" \
    "$ROOT/rtl/src/tm5_axi_w512.sv" \
    "$ROOT/rtl/aws_f2/design/cl_tm5_top.sv"

TRACE_FLAG=()
if [ "${TRACE:-0}" = "1" ]; then
    TRACE_FLAG=(--trace)
fi

echo "==> Building tm5-rtl-sim (pipelined tm5_core) in $BUILD_DIR (jobs=$JOBS)"
verilator --cc --exe --build "${TRACE_FLAG[@]}" -j "$JOBS" \
    -O3 -Wall -Wno-DECLFILENAME --x-assign fast --x-initial fast --noassert \
    --Mdir "$BUILD_DIR/obj_core" \
    --top-module tm5_core \
    --CFLAGS "-O3 -std=c++17" \
    --MAKEFLAGS "OPT_FAST=-O3" \
    -o "$BUILD_DIR/tm5-rtl-sim" \
    "${CORE_SRCS[@]}" \
    "$ROOT/rtl/sim/tm5_sim.cpp"

echo "==> Building tm5-axi-sim (L1I + L1D + AXI4-Lite/AXI4 SoC) in $BUILD_DIR (jobs=$JOBS)"
verilator --cc --exe --build -j "$JOBS" \
    -O3 -Wall -Wno-DECLFILENAME --x-assign fast --x-initial fast --noassert \
    --Mdir "$BUILD_DIR/obj_axi" \
    --top-module tm5_axi_top \
    --CFLAGS "-O3 -std=c++17" \
    --MAKEFLAGS "OPT_FAST=-O3" \
    -o "$BUILD_DIR/tm5-axi-sim" \
    "${AXI_SRCS[@]}" \
    "$ROOT/rtl/sim/tm5_axi_sim.cpp"

echo "==> Running hardware rollback self-test"
"$BUILD_DIR/tm5-rtl-sim" --test-rollback

echo "==> Built:"
echo "    $BUILD_DIR/tm5-rtl-sim"
echo "    $BUILD_DIR/tm5-axi-sim"
