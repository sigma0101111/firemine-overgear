#!/usr/bin/env bash
# Build overgear's ref_tool (overgear/ref_tool/ref_tool.cpp, documented in overgear/docs/REFERENCE.md) against the llama.cpp
# that one of the build scripts built: one binary per family and flavour, build-ref-tool/<family>/<flavour>/ref_tool.
#
#   scripts/build-ref-tool.sh llama              the launcher's own llama.cpp (scripts/build-llama.sh), both flavours
#   scripts/build-ref-tool.sh llama vulkan       one of: vulkan, hip, all
#   scripts/build-ref-tool.sh llama-next         the second llama.cpp (scripts/build-llama-next.sh), both flavours
#   scripts/build-ref-tool.sh llama-next hip
#   scripts/build-ref-tool.sh llama-fm           the llama.cpp of the engines that overgear writes (scripts/build-llama-fm.sh), both flavours
#   scripts/build-ref-tool.sh llama-fm vulkan
#   scripts/build-ref-tool.sh --tree DIR --libs DIR --out FILE
#                                                one tool, for a variant of overgear whose tree changes a header
#
# The headers are those of the family's checkout (~/.cache/firemine/llama.cpp-upstream for llama, llama.cpp-next there for llama-next, llama.cpp-fm for
# llama-fm); the libraries are the ones in build-<family>/<flavour>/bin (build-llama, build-llama-next, build-llama-fm), found at run time through the
# binary's rpath, which is linked as a DT_RUNPATH (--enable-new-dtags), not a DT_RPATH: the loader looks at a DT_RPATH before
# LD_LIBRARY_PATH and at a DT_RUNPATH after it, and overgear's numerics lays a variant's libraries in LD_LIBRARY_PATH
# (overgear.numerics.check_tool refuses a tool that has a DT_RPATH). Each family has a tool of its own because a tool is compiled
# against one llama.cpp's headers (the structures of llama.h differ between the pins) and loads that one's libraries. A flavour whose
# tool is newer than its source and than that directory's libllama.so is left alone, so the script is cheap to run before every use.
# The source uses the pins' own API: rebuild after a pin bump (the script does, since the library is then newer). The headers and the libraries must be one
# source: when a tool is compiled, the commit that a flavour's build stamp says its libraries were built from (build-stamp.json beside bin/, written by the family's
# build script) must be the commit of the checkout whose headers it is compiled against, else the script stops and names the build script to run.
#
# --tree, --libs and --out come together and with no family (overgear.numerics.variant_tool): the headers are those of the tree --tree, the libraries those of the
# folder --libs, the bin directory of what was built from that tree, and the tool is the file --out. It is compiled whatever is there and asks for no stamp, because
# the caller knows that the tree and the libraries are one variant.
set -euo pipefail

usage() {
    echo "usage: scripts/build-ref-tool.sh <llama|llama-next|llama-fm> [vulkan|hip|all]
       scripts/build-ref-tool.sh --tree <tree> --libs <folder> --out <file>" >&2
    exit 2
}

REPO="$(realpath -s "$(dirname "$0")/..")"
SRC="$REPO/overgear/ref_tool/ref_tool.cpp"

# compile <the tree of the headers> <the folder of the libraries> <the tool>: beside its place and then in it, so that a compile that fails leaves the tool of before.
compile() {
    command -v g++ >/dev/null || { echo "error: g++ is missing (sudo pacman -S gcc)" >&2; exit 1; }
    mkdir -p "$(dirname "$3")"
    # the pins deprecate llama_decode and llama_batch_*; the tool keeps them, they are the decode path it scores
    g++ -O2 -std=c++17 -Wno-deprecated-declarations "$SRC" -I"$1/include" -I"$1/ggml/include" -L"$2" \
        -lllama -lggml -lggml-base -lggml-cpu -Wl,--enable-new-dtags -Wl,-rpath,"$2" -o "$3.tmp"
    mv "$3.tmp" "$3"
}

if [[ "${1:-}" == --* ]]; then
    [[ $# -eq 6 ]] || usage
    TREE="" LIBS="" OUT=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
        --tree) TREE="$2" ;;
        --libs) LIBS="$2" ;;
        --out) OUT="$2" ;;
        *) usage ;;
        esac
        shift 2
    done
    [[ -n "$TREE" && -n "$LIBS" && -n "$OUT" ]] || usage
    compile "$(realpath -ms "$TREE")" "$(realpath -ms "$LIBS")" "$(realpath -ms "$OUT")"   # absolute: the tool holds the path of its libraries
    echo "Built: $OUT"
    exit 0
fi

[[ $# -ge 1 && $# -le 2 ]] || usage
FAMILY="$1"
case "$FAMILY" in
llama) CHECKOUT=llama.cpp-upstream ;;
llama-next) CHECKOUT=llama.cpp-next ;;
llama-fm) CHECKOUT=llama.cpp-fm ;;
*) usage ;;
esac
case "${2:-all}" in
all) FLAVOURS=(vulkan hip) ;;
vulkan | hip) FLAVOURS=("$2") ;;
*) usage ;;
esac

LLAMA="${XDG_CACHE_HOME:-$HOME/.cache}/firemine/$CHECKOUT"
BUILD="build-$FAMILY"      # the build directory of the family's script: build-llama, build-llama-next, build-llama-fm
SCRIPT="scripts/build-$FAMILY.sh"

for flavour in "${FLAVOURS[@]}"; do   # before any compile, so a missing build stops nothing halfway
    [[ -e "$REPO/$BUILD/$flavour/bin/libllama.so" ]] ||
        { echo "error: $BUILD/$flavour is missing: run $SCRIPT --backend $flavour" >&2; exit 1; }
done

for flavour in "${FLAVOURS[@]}"; do
    bin="$REPO/$BUILD/$flavour/bin"
    out="$REPO/build-ref-tool/$FAMILY/$flavour/ref_tool"
    if [[ -x "$out" && "$out" -nt "$SRC" && "$out" -nt "$bin/libllama.so" ]]; then
        echo "build-ref-tool/$FAMILY/$flavour/ref_tool is up to date"
        continue
    fi
    [[ -f "$LLAMA/include/llama.h" && -f "$LLAMA/ggml/include/ggml-backend.h" ]] ||
        { echo "error: the llama.cpp headers are missing from $LLAMA: run $SCRIPT" >&2; exit 1; }
    built="$(sed -n 's/^ *"pin": "\([0-9a-f]\{40\}\)".*$/\1/p' "$REPO/$BUILD/$flavour/build-stamp.json" 2>/dev/null | head -n 1)" || built=""   # no file: no stamp
    [[ -n "$built" ]] ||
        { echo "error: $BUILD/$flavour has no build stamp, so the commit its libraries were built from is not known: run $SCRIPT --backend $flavour" >&2; exit 1; }
    [[ "$(git -C "$LLAMA" rev-parse HEAD 2>/dev/null)" == "$built" ]] ||
        { echo "error: the headers in $LLAMA are of another commit than the libraries of $BUILD/$flavour, which were built at ${built:0:12}: run $SCRIPT --backend $flavour" >&2; exit 1; }
    compile "$LLAMA" "$bin" "$out"
    echo "Built: build-ref-tool/$FAMILY/$flavour/ref_tool"
done
