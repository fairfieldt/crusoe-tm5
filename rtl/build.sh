#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build/tm5-rtl}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)}"

RTL_SRCS=(
    "$ROOT/rtl/src/tm5_pkg.sv"
    "$ROOT/rtl/src/tm5_decode.sv"
    "$ROOT/rtl/src/tm5_regfile.sv"
    "$ROOT/rtl/src/tm5_alu.sv"
    "$ROOT/rtl/src/tm5_bru.sv"
    "$ROOT/rtl/src/tm5_gsb.sv"
    "$ROOT/rtl/src/tm5_lsu.sv"
    "$ROOT/rtl/src/tm5_core.sv"
)

mkdir -p "$BUILD_DIR"

echo "==> Verilator strict lint (-Wall -Werror)"
verilator --lint-only -Wall -Werror-LATCH -Werror-WIDTH -Werror-UNOPTFLAT \
    --top-module tm5_core "${RTL_SRCS[@]}"

echo "==> Building Verilator simulator in $BUILD_DIR (jobs=$JOBS)"
verilator --cc --exe --build --trace -j "$JOBS" \
    -Wall -Wno-DECLFILENAME \
    --Mdir "$BUILD_DIR/obj_dir" \
    --top-module tm5_core \
    --CFLAGS "-O3 -std=c++17" \
    -o "$BUILD_DIR/tm5-rtl-sim" \
    "${RTL_SRCS[@]}" \
    "$ROOT/rtl/sim/tm5_sim.cpp"

echo "==> Running hardware rollback self-test"
"$BUILD_DIR/tm5-rtl-sim" --test-rollback

echo "==> Built: $BUILD_DIR/tm5-rtl-sim"
