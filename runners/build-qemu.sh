#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QEMU_DIR="$ROOT/qemu"
BUILD_DIR="${QEMU_BUILD_DIR:-$QEMU_DIR/build}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)}"

if [[ ! -f "$QEMU_DIR/configure" ]]; then
    echo "QEMU submodule not initialized. Run: git submodule update --init --depth 1 qemu" >&2
    exit 1
fi

mkdir -p "$BUILD_DIR"
if [[ ! -f "$BUILD_DIR/build.ninja" ]]; then
    (
        cd "$BUILD_DIR"
        "$QEMU_DIR/configure" \
            --target-list=tm5-softmmu,i386-softmmu \
            --disable-docs \
            --disable-user \
            --disable-bsd-user \
            --disable-linux-user
    )
fi

ninja -C "$BUILD_DIR" -j "$JOBS" qemu-system-tm5 qemu-system-i386
echo "Built: $BUILD_DIR/qemu-system-tm5"
echo "Built: $BUILD_DIR/qemu-system-i386"
