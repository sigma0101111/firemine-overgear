#!/usr/bin/env bash
# llama_program.sh: a C++ program of one file, compiled apart from a llama.cpp variant's build and run on the variant's libraries.
#
#   overgear/native/llama_program.sh SOURCE TREE BIN OUT [arguments of the program]
#
# TREE and BIN are the variant's source and the directory of its llama-server. A variant is built with test-backend-ops alone (`--tests`), and no other program may be built into it: the
# identity of a llama.cpp variant is every file beside its llama-server (overgear.variants.identity), so one more there makes it "changed since it was built". So SOURCE is compiled into
# OUT, with the definitions, the include directories and the libraries of the build's own targets. The programs that the exams and the checks run this way:
#
#   TREE/tests/test-llama-archs.cpp   llama.cpp's own: a model of a few layers with random weights for an architecture, computed on the CPU and on a device (the logits are compared,
#                                     NMSE), decoded with drafts that are rejected, saved and loaded
#   overgear/native/logits_of.cpp     the logits of a small model to the last bit (same_logits.sh)
#   overgear/native/batched_add.cpp   a product of several matrices and the ADD behind it, on a device and on the CPU
#   overgear/native/conv_replay.cpp   the convolution of a layer that keeps its last inputs, the same way
#   overgear/native/products.cpp      how far matrix products of given shapes are from the exact ones (overgear.shaderbench runs it, a check of code jobs)
#   overgear/native/attention.cpp     how long the attention of a decode step takes at a length of text, and how exact it is (overgear.attentionbench)
#
# Exit code: that of the program; 2 when it does not compile (the end of the compiler's output is printed).
set -euo pipefail
[[ $# -ge 4 ]] || { echo "usage: llama_program.sh SOURCE TREE BIN OUT [arguments of the program]" >&2; exit 2; }
source="$1" tree="$2" bin="$3" out="$4"
shift 4
program="$out/$(basename "$source" .cpp)"

if ! c++ -O1 -DNDEBUG -DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_CPU -DGGML_USE_VULKAN -DLLAMA_SHARED -DLLAMA_SUBPROCESS \
    -I"$tree/common" -I"$tree/vendor" -I"$tree/include" -I"$tree/ggml/include" \
    -o "$program" "$source" \
    "$bin/libllama-common.so" "$bin/../common/libllama-common-base.a" "$bin/libllama.so" \
    "$bin/libggml.so" "$bin/libggml-cpu.so" "$bin/libggml-vulkan.so" "$bin/libggml-base.so" \
    -Wl,-rpath,"$bin" >"$program.compile.log" 2>&1; then
    tail -n 40 "$program.compile.log"
    echo "$(basename "$source") did not compile: nothing was measured"
    exit 2
fi
# The loader looks at LD_LIBRARY_PATH before the program's own run path: one left in the environment by the caller would lay another variant's libraries under both arms of a
# comparison, and the two would read the same.
export LD_LIBRARY_PATH="$bin"
exec "$program" "$@"
