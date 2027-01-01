#!/usr/bin/env bash
# same_logits.sh: whether a llama.cpp variant computes what its base computes, to the last bit, on the CPU, for a small model with random weights.
#
#   overgear/native/same_logits.sh BASE_TREE BASE_BIN TREE BIN OUT ARCH
#
# A test that compares the CPU with the card on the libraries of one build cannot see a wrong graph: the graph is the same on both sides. Here one side is the base, which the change
# cannot touch. The base's test-llama-archs saves its model of ARCH, and logits_of.cpp, compiled once for each side, decodes the same tokens with it, plainly and with drafts that are
# rejected. The comparison is exact on purpose: with random weights a layer can compute nonsense and move the logits by less than a tolerance allows.
#
# Exit code: 0 the same bits, 1 not (the first lines that differ are printed), 2 nothing was measured.
set -euo pipefail
[[ $# -eq 6 ]] || { echo "usage: same_logits.sh BASE_TREE BASE_BIN TREE BIN OUT ARCH" >&2; exit 2; }
base_tree="$1" base_bin="$2" tree="$3" bin="$4" out="$5" arch="$6"
here="$(cd "$(dirname "$0")" && pwd)"
export GGML_VK_VISIBLE_DEVICES=   # an empty list: the Vulkan backend finds no device

nothing() { tail -n 20 "$2" >&2; echo "$1: nothing was measured" >&2; exit 2; }

mkdir -p "$out/base" "$out/variant"
bash "$here/llama_program.sh" "$base_tree/tests/test-llama-archs.cpp" "$base_tree" "$base_bin" "$out/base" -a "$arch" -s 1 -o "$out" >"$out/model.log" 2>&1 ||
    nothing "the model of $arch was not saved" "$out/model.log"
model="$(ls "$out/$arch"-*.gguf | tail -n 1)"   # -moe when the architecture has experts, else -dense

logits() { bash "$here/llama_program.sh" "$here/logits_of.cpp" "$2" "$3" "$out/$1" "$model" >"$out/$1.tsv" 2>"$out/$1.log" || nothing "the $1's build gave no logits" "$out/$1.log"; }
logits base "$base_tree" "$base_bin"
logits variant "$tree" "$bin"

rows="$(wc -l <"$out/base.tsv")"
[[ "$rows" -eq 320 ]] || nothing "$rows tokens of the base where 320 were asked" "$out/base.log"
if cmp -s "$out/base.tsv" "$out/variant.tsv"; then
    echo "same: the logits of $rows tokens are the base's, bit for bit"
    exit 0
fi
diff "$out/base.tsv" "$out/variant.tsv" >"$out/difference" || true
echo "different: $(grep -c '^<' "$out/difference") of $rows tokens. The way of decoding, the position, the likeliest token, its logit and a digest of all of them, the base's and then the variant's, for the first:"
grep -m1 '^<' "$out/difference" || true
grep -m1 '^>' "$out/difference" || true
exit 1
