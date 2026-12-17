#!/usr/bin/env bash
# Build genuine GNU GCC 3.0.4 cross-compiler (`cc1`) targeting Transmeta Crusoe P95 (TM5800)
# inside gitignored `build/gcc-p95/`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD_ROOT="${REPO_ROOT}/build"
GCC_VER="3.0.4"
TARBALL="${BUILD_ROOT}/gcc-core-${GCC_VER}.tar.gz"
SRC_DIR="${BUILD_ROOT}/gcc-${GCC_VER}"
OBJ_DIR="${BUILD_ROOT}/gcc-p95"

mkdir -p "${BUILD_ROOT}"

if [ ! -f "${TARBALL}" ]; then
  echo "[p95-gcc] Downloading gcc-core-${GCC_VER}.tar.gz..."
  curl -sL "https://ftp.gnu.org/gnu/gcc/gcc-${GCC_VER}/gcc-core-${GCC_VER}.tar.gz" -o "${TARBALL}"
fi

if [ ! -d "${SRC_DIR}" ]; then
  echo "[p95-gcc] Extracting gcc-core-${GCC_VER}.tar.gz..."
  tar -xzf "${TARBALL}" -C "${BUILD_ROOT}"
fi

# 1. Install our clean-room config/p95/ target backend
mkdir -p "${SRC_DIR}/gcc/config/p95"
cp -f "${REPO_ROOT}/tools/p95_cc/gcc_p95/config/p95/"* "${SRC_DIR}/gcc/config/p95/"

# 2. Apply minimal idempotent patches for modern macOS/Linux hosts + p95 target registration
python3 - "${SRC_DIR}" <<'PY'
from pathlib import Path
import sys

src = Path(sys.argv[1])

# a) obstack.h: fix deprecated cast-as-lvalue post-increment
obs = src / "include" / "obstack.h"
t = obs.read_text()
t = t.replace(
    '   *((void **)__o->next_free)++ = ((void *)datum);\t\t\t\\',
    '   *(void **)__o->next_free = ((void *)datum);\t\t\t\t\\\n   __o->next_free += sizeof (void *);\t\t\t\t\t\\',
)
t = t.replace(
    '   *((int *)__o->next_free)++ = ((int)datum);\t\t\t\t\\',
    '   *(int *)__o->next_free = ((int)datum);\t\t\t\t\\\n   __o->next_free += sizeof (int);\t\t\t\t\t\\',
)
t = t.replace(
    '# define obstack_ptr_grow_fast(h,aptr) (*((void **) (h)->next_free)++ = (void *)aptr)',
    '# define obstack_ptr_grow_fast(h,aptr) ((*(void **)((h)->next_free) = (void *)(aptr)), ((h)->next_free += sizeof (void *)))',
)
t = t.replace(
    '# define obstack_int_grow_fast(h,aint) (*((int *) (h)->next_free)++ = (int) aint)',
    '# define obstack_int_grow_fast(h,aint) ((*(int *)((h)->next_free) = (int)(aint)), ((h)->next_free += sizeof (int)))',
)
obs.write_text(t)

# b) recog.h: unprototyped insn_gen_fn for Apple ARM64 AAPCS64 (variadic vs non-variadic ABI)
recog = src / "gcc" / "recog.h"
t = recog.read_text()
t = t.replace(
    "typedef rtx (*insn_gen_fn) PARAMS ((rtx, ...));",
    "typedef rtx (*insn_gen_fn) ();",
)
recog.write_text(t)

# c) config.sub: recognize p95 and p95-*
csub = src / "config.sub"
t = csub.read_text()
if "| p95 " not in t:
    t = t.replace("| d30v ", "| d30v | p95 ", 1)
if "| p95-* " not in t:
    t = t.replace("| d30v-* ", "| d30v-* | p95-* ", 1)
csub.write_text(t)

# d) gcc/config.gcc: register p95-* target
cgcc = src / "gcc" / "config.gcc"
t = cgcc.read_text()
if "p95-*)" not in t:
    t = t.replace(
        "d30v-*)\n\tfloat_format=i64\n\t;;",
        "d30v-*)\n\tfloat_format=i64\n\t;;\np95-*)\n\tfloat_format=i32\n\t;;",
        1,
    )
cgcc.write_text(t)
PY

# 3. Configure and build libiberty + gcc/cc1
rm -rf "${OBJ_DIR}"
mkdir -p "${OBJ_DIR}"
cd "${OBJ_DIR}"

HOST_CC="${CC:-clang} -std=gnu89 -O2 -Wno-everything"
HOST_TRIPLET="alpha-unknown-linux-gnu"

echo "[p95-gcc] Configuring GCC ${GCC_VER} for target p95-transmeta-elf..."
CC="${HOST_CC}" "${SRC_DIR}/configure" \
  --build="${HOST_TRIPLET}" \
  --host="${HOST_TRIPLET}" \
  --target=p95-transmeta-elf \
  --enable-languages=c \
  --disable-nls \
  --disable-multilib \
  --with-gc=simple >/dev/null

echo "[p95-gcc] Building libiberty..."
make -j8 all-libiberty >/dev/null

echo "[p95-gcc] Building p95 cc1..."
make -j8 -C gcc cc1

echo "[p95-gcc] Built: ${OBJ_DIR}/gcc/cc1"
"${OBJ_DIR}/gcc/cc1" --version | head -n 2
