#!/bin/bash
# build_ink_hip_test.sh TREE OUT: compile engine/src/inkling2/hip/ink_hip_test.hip.cpp of a Strata tree (it has no CMake target) as the
# backend is compiled: clang++ -x hip, gfx1100, the HIP runtime linked. Run OUT under the GPU lock; it prints one PASS or FAIL line per test.
#   bash engines/strata/bench/build_ink_hip_test.sh ~/.cache/firemine/strata-0223-kern /tmp/ink_hip_test
set -e
W=${1:?usage: build_ink_hip_test.sh TREE OUT}; OUT=${2:?usage: build_ink_hip_test.sh TREE OUT}
ROCM=${ROCM_PATH:-/opt/rocm}
H=$W/engine/src/inkling2/hip
"$ROCM/lib/llvm/bin/clang++" -x hip -O3 -std=c++20 --offload-arch=gfx1100 --rocm-path="$ROCM" \
  -I"$H/../../.." -I"$H/../../../include" -I"$H/.." -I"$H" -I"$H/../../../third_party/stb" -I"$H/../../../third_party/zstd-dec" \
  -DINKLING_ENABLE_HIP=1 -Wall -Wextra -Wno-unused-function -Wno-unused-result -Wno-unused-variable -Wno-sign-compare \
  "$H/ink_hip_test.hip.cpp" -o "$OUT" -L"$ROCM/lib" -lamdhip64 -Wl,-rpath,"$ROCM/lib"
