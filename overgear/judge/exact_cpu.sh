#!/usr/bin/env bash
# exact_cpu.sh LLAMA_CHECKOUT BUILD_DIR OUT_DIR   the processors' library of the judge: the pinned one, with GELU computed and not read from ggml's 16-bit table (GGML_GELU_FP16 in vec.h).
# The table alone puts an error of 1e-9 to 1e-7 under every architecture with that activation, 1e4 to 1e6 times the rounding of 32 bits: small mistakes would hide in it. The card's shaders compute GELU and have no table.
set -euo pipefail
L=$1 B=$2 out=$3
S=$L/ggml/src/ggml-cpu O=$B/ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu
mkdir -p "$out/src"
cp "$S/ops.cpp" "$S/vec.h" "$out/src/"
grep -q '^#define GGML_GELU_FP16$' "$out/src/vec.h" || { echo "vec.h has no GELU table any more: this step is not needed" >&2; exit 3; }
sed -i '/^#define GGML_GELU_FP16$/d' "$out/src/vec.h"
g++ -DGGML_BACKEND_BUILD -DGGML_BACKEND_SHARED -DGGML_SCHED_MAX_COPIES=4 -DGGML_SHARED -DGGML_USE_CPU_REPACK -DGGML_USE_LLAMAFILE -DGGML_USE_OPENMP -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -Dggml_cpu_EXPORTS \
    -O3 -DNDEBUG -std=gnu++17 -fPIC -w -march=native -fopenmp -I"$S" -I"$L/ggml/src" -I"$L/ggml/include" -c "$out/src/ops.cpp" -o "$out/ops.cpp.o"
mapfile -t pinned < <(find "$O" -name '*.o' ! -name ops.cpp.o)
g++ -fPIC -O3 -shared -Wl,-soname,libggml-cpu.so.1 -o "$out/libggml-cpu.so.1" "$out/ops.cpp.o" "${pinned[@]}" "$B/bin/libggml-base.so.1" -lgomp -lpthread -Wl,-rpath,"$B/bin"
