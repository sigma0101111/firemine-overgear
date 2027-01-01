#!/usr/bin/env bash
# Build upstream Strata for the launcher's `strata` engine (Qwen3.8-Flash-Next) and its `strata-inkling` engine
# (Inkling-2-Mini; docs/multi-engine.md, "Preparing Strata" and "strata-inkling") into build-strata/, and make their Python environment.
#
#   scripts/build-strata.sh                   ROCm/HIP build for the GPU the launcher drives, when it is not built yet
#   scripts/build-strata.sh --arch gfx1100    another HIP target
#   scripts/build-strata.sh --again           build, whatever is there
#   scripts/build-strata.sh --back            go back to the build of before: no compile, no network
#   scripts/build-strata.sh --python          make the Python environment again, and nothing else: no compile
#   scripts/build-strata.sh --tree DIR --out DIR [--tests] [--jobs N]
#                                             build the Strata tree DIR into the directory OUT, with the flags of this build
#
# Like llama.cpp, stable-diffusion.cpp and ComfyUI, Strata is never stored in this repository: it is upstream
# (github.com/Niko1221/Strata), fetched at the commit below. firemine's patches (scripts/strata-patches/NNNN-*.patch, in
# name order) are applied to a clean checkout of that commit, and the two engines are built from it: `build-strata/strata`
# and `build-strata/src/inkling2/strata-inkling`. The Python server of both (terminal/serve/server.py) runs from the same
# checkout, in the venv ~/.local/share/firemine/venv-strata, which is made from the checkout's terminal/requirements.txt (pinned by
# upstream). The checkout carries its own ggml, so no llama.cpp is fetched.
#
# The checkout, ~/.cache/firemine/strata, the build, build-strata, and the venv are names that lead to one of two folders beside them,
# <name>.a and <name>.b (scripts/build-place.sh). The script works in the folders that are not in use and the names lead there when
# everything is done, so a run that fails leaves the engine in use as it is. A build that is there already, by its stamp, is not made again,
# and neither is a venv of the same list that lacks nothing. --back leads the names back to the folders of before when those are of this pin
# and these patches (after a bump: put the old PIN= line and patches back first), the venv too when it is of another list, and else ends
# with an error and changes nothing. --python makes the venv again for the checkout in use, whatever is there: after an update of the
# system's Python the old one has no packages. --again, --back, --python and --tree do not go together.
#
# After a build that was made again at the same pin, --back leads to the one of before too, and a second --back to the newer one again: the
# script says when the one in use was made.
# A name whose other folder cannot be used stays when the one in use is of this pin and these patches.
#
# --tree and --out come together (overgear's variants: the pinned source plus a change, built apart from the launcher's engine). The
# script then fetches nothing, resets nothing and applies no patch: the tree is built as it is (cmake -S DIR/engine -B OUT) with the
# flags of this build plus ccache as the compilers' launcher when ccache is installed (its base directory is the directory that holds both DIR and OUT,
# so that a tree built beside another with the same layout hits the cache; OUT/ccache.log has what each compile found there), the two engines only: no picture reader, which
# the variants do not use. --tests also builds the parity programs (STRATA_TEST_TARGETS, default gdn_parity qsa_parity gr_parity
# native_expert_parity; engines/README.md runs them with ctest --test-dir OUT); --jobs N sets the number of parallel jobs (default:
# nproc). OUT cannot be moved afterwards: the binaries' RUNPATH names it. Neither --tests nor --jobs goes without --tree.
set -euo pipefail

# v0.2.23 (tag of 2026-11-27): Inkling-2-Mini's DFlash 2 drafter (lossless; code about 1.44 times the v0.2.21 build), with
# firemine's four Inkling patches ported. Flash-Next on it: the same answers byte for byte as on v0.2.21 in the reproducible mode,
# decode +0.6 %, prefill at 16K and 32K equal within 0.1 % on the runs without a driver pause (docs/amd-rdna3.md, 2026-11-28).
# Before it: v0.2.21 (d46f5f268f8ed797e83a5c63a69bffbd7a581cf6).
PIN=4560d03793482ef367294cfbd86a4df8d5679e72
UPSTREAM=https://github.com/Niko1221/Strata.git
ROCM="${ROCM_PATH:-/opt/rocm}"
ARCH=""
TESTS=0
AGAIN=0
BACK=0
ONLY_PYTHON=0
# TREE, OUT and JOBS are set by --tree, --out and --jobs only (`[[ -v TREE ]]` is "build a given tree"), never by the caller's environment.
unset TREE OUT JOBS
while [[ $# -gt 0 ]]; do
    case "$1" in
    --arch) ARCH="$2"; shift 2 ;;
    --again) AGAIN=1; shift ;;
    --back) BACK=1; shift ;;
    --python) ONLY_PYTHON=1; shift ;;
    --tree) TREE="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --tests) TESTS=1; shift ;;
    --jobs) JOBS="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

((AGAIN + BACK + ONLY_PYTHON < 2)) || { echo "error: --again, --back and --python do not go together" >&2; exit 2; }
# The paths are the caller's, so they are made absolute before the script changes into the repository.
if [[ -v TREE || -v OUT ]]; then
    ((AGAIN + BACK + ONLY_PYTHON == 0)) || { echo "error: --again, --back and --python are for the pinned build: they do not go with --tree and --out" >&2; exit 2; }
    [[ -n "${TREE:-}" && -n "${OUT:-}" ]] || { echo "error: --tree and --out go together, each with a directory" >&2; exit 2; }
    [[ -d "$TREE/engine" ]] || { echo "error: --tree $TREE has no engine directory: it is not a checkout of Strata" >&2; exit 2; }
    TREE="$(realpath "$TREE")"
    OUT="$(realpath -m "$OUT")"
elif [[ "$TESTS" == 1 || -v JOBS ]]; then
    echo "error: --tests and --jobs go with --tree and --out" >&2; exit 2
fi
[[ ! -v JOBS || "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "error: --jobs is a positive number, not '$JOBS'" >&2; exit 2; }
JOBS="${JOBS:-$(nproc)}"

# The deepest directory that holds both of two absolute paths: `/` when that is all they share.
common_dir() {
    local dir="$1"
    while [[ "$2/" != "$dir/"* && "$dir" != / ]]; do dir="$(dirname "$dir")"; done
    echo "$dir"
}

cd "$(dirname "$0")/.."
REPO="$PWD"
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/firemine"
if [[ -v TREE ]]; then
    SRC="$TREE"
    BUILD="$OUT"
else   # the names of the checkout, of the build and of the venv: what they lead to and how that changes is in scripts/build-place.sh
    source scripts/build-place.sh
    SOURCE="$CACHE/strata"
    ENGINE="$REPO/build-strata"
    VENV="${XDG_DATA_HOME:-$HOME/.local/share}/firemine/venv-strata"
    PATCHES="$REPO/scripts/strata-patches"
    PARTS=(strata src/inkling2/strata-inkling vision/bin/strata-vision)
    place_begin "$SOURCE" "$ENGINE"
    if [[ "$BACK" == 1 ]]; then   # it needs no compiler and no ROCm: a system update may be what broke them
        place_back "$REPO/scripts/$(basename "$0")" "$PATCHES" "$SOURCE" "$ENGINE"
        exit 0
    fi
    if [[ "$ONLY_PYTHON" == 1 ]]; then   # nor does this
        place_renew "$SOURCE"
        exit 0
    fi
fi

for tool in git cmake; do
    command -v "$tool" >/dev/null || { echo "error: $tool is missing (sudo pacman -S $tool)" >&2; exit 1; }
done
command -v c++ >/dev/null || command -v g++ >/dev/null ||
    { echo "error: no host C++ compiler (sudo pacman -S gcc)" >&2; exit 1; }
for package in hipblas hipblaslt; do
    ls -d "$ROCM"/lib/cmake/"$package" >/dev/null 2>&1 ||
        { echo "error: $package is missing from $ROCM (sudo pacman -S $package)" >&2; exit 1; }
done
hipcxx=""
for candidate in "$ROCM/lib/llvm/bin/clang++" "$ROCM/llvm/bin/clang++"; do
    [[ -x "$candidate" ]] && { hipcxx="$candidate"; break; }
done
[[ -n "$hipcxx" ]] || { echo "error: ROCm clang++ not found under $ROCM (sudo pacman -S rocm-hip-sdk)" >&2; exit 1; }

# The gfx target of the GPU the launcher's configuration names (`gpu` in its config file or FIREMINE_GPU), read with the
# launcher's own code; a --gpu or --config given to `firemine serve` is not seen here.
if [[ -z "$ARCH" ]]; then
    ARCH="$("${PYTHON:-python3}" -c 'import sys; sys.path.insert(0, sys.argv[1])
from firemine import config, hardware
c = config.load()
print((hardware.select_gpu(hardware.probe(rocm_path=c["rocm_path"]), c["gpu"]) or {}).get("gfx") or "")' "$REPO")" ||
        { echo "error: the launcher's configuration could not be read: name the HIP target with --arch" >&2; exit 1; }
    [[ -n "$ARCH" ]] || { echo "error: no AMD GPU found: name the HIP target with --arch, for example gfx1100" >&2; exit 1; }
fi
echo "HIP target: $ARCH"

# What is built, from where, into which directory: the checkout of the pin with the patches or the given tree, as it is. A tree build
# configures with the flags below as the pinned build does and differs only in the two directories, in ccache (the pinned build never
# used it) and in the test targets when they are asked for (STRATA_TEST_TARGETS, a list separated by spaces, replaces the default).
LAUNCHERS=()   # the C, C++ and HIP compilers' launchers of a tree build
TEST_TARGETS=()
if [[ -v TREE ]]; then
    if command -v ccache >/dev/null; then
        LAUNCHERS=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache)
        # What ccache hashes of a compile is the preprocessed source with every path under its base directory made relative to the build
        # directory, so that two trees hit each other's objects when the layout is the same, a tree beside a `variant/build` directory, whatever
        # the directory that holds both (overgear.variants.tree_dir and variant_dir; the lab root is not named here, because the common
        # directory of this tree and this build is enough). Debug information would put the build directory in the hash: it is left out of it.
        # The log lists each compile and what it found (hit or miss); overgear.variants.build reads it into the variant's record.
        unset CCACHE_BASEDIR
        base="$(common_dir "$TREE" "$OUT")"
        [[ "$base" == / ]] || export CCACHE_BASEDIR="$base"
        export CCACHE_NOHASHDIR=1 CCACHE_STATSLOG="$OUT/ccache.log"
        mkdir -p "$OUT"
        : > "$OUT/ccache.log"
    fi
    if [[ "$TESTS" == 1 ]]; then
        read -ra TEST_TARGETS <<<"${STRATA_TEST_TARGETS:-gdn_parity qsa_parity gr_parity native_expert_parity}"
    fi
fi

# The last step of a pinned build: the venv of the server, from this checkout's list, then the names.
finish() {
    place_environment "$SRC/terminal/requirements.txt"
    place_finish "$SOURCE" "$SRC" "$ENGINE" "$BUILD" "$VENV" "$PLACE_FOLDER"
}

# What the build is made from: the commit of this script's PIN= line, the digest of the patch directory, the digest of this script's code, the versions of the compilers
# and tools that the build uses, and the time from which that content is in use (firemine/build_stamp.py). overgear's cookbook reads it beside the executable
# (build-stamp.json) to know which engine a campaign measured, because the repository as it is now may name another pin or hold other patches than the binary was made
# from. It is made here, before the checkout is prepared and anything is compiled, and reads the stamp of the build in use, whose time it keeps when the content is the
# same. A stamp that cannot be made stops the script; a tool that is missing is recorded as missing. A tree build is a variant, not an engine: it has no stamp.
if [[ ! -v TREE ]]; then
    STAMP="$("${PYTHON:-python3}" -m firemine.build_stamp "$REPO/scripts/$(basename "$0")" "$PATCHES" "$ENGINE" --tool cmake --tool cc --tool c++ --tool "hipcxx=$hipcxx")" ||
        { echo "error: the build stamp of $ENGINE could not be made (above)" >&2; exit 1; }
    READY=1
    place_ready "$ENGINE" "$STAMP" "CMAKE_HIP_ARCHITECTURES=$ARCH" || READY=0
    BUILD="$PLACE_FOLDER"
    SRC="$(place_source "$SOURCE" "$PIN" "$UPSTREAM" "$(stamp_field patches "$STAMP")" "$PATCHES"/[0-9]*.patch)"
    if [[ "$READY" == 1 ]]; then   # the names lead there, if they do not yet
        finish
        exit 0
    fi
    rm -rf "$BUILD"   # an empty directory: the CMake cache of another pin would keep an option whose default changed upstream
fi

# HIP only, one architecture; the engine's target `strata` and the Inkling engine's `strata-inkling`, nothing else (no
# test or benchmark programs, unless a tree build asks for them).
export HIP_PLATFORM=amd ROCM_PATH="$ROCM" HIP_PATH="$ROCM"
cmake -S "$SRC/engine" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES="$ARCH" -DSTRATA_HIP_ARCHS="$ARCH" \
    -DCMAKE_HIP_COMPILER="$hipcxx" "${LAUNCHERS[@]}"
cmake --build "$BUILD" --target strata strata-inkling "${TEST_TARGETS[@]}" -j"$JOBS"

if [[ -v TREE ]]; then   # no picture reader: the variants do not use it
    echo
    echo "Built (Strata tree $TREE, $ARCH): $BUILD/strata, $BUILD/src/inkling2/strata-inkling"
else
    # The picture reader of Flash-Next (`strata-vision`, terminal/tools/vision: upstream's own vision tower with the checkout's ggml):
    # the CPU build, which takes nothing from the card. The server starts it with the first picture and stops it when idle
    # (the run config's "vision" section, firemine/engines/strata.py). Built for this CPU (STRATA_PORTABLE=OFF), like the engine.
    cmake -S "$SRC/terminal/tools/vision" -B "$BUILD/vision" -DCMAKE_BUILD_TYPE=Release -DGGML_CCACHE=OFF \
        -DSTRATA_VISION_CUDA=OFF -DSTRATA_PORTABLE=OFF
    cmake --build "$BUILD/vision" --target strata-vision -j"$JOBS"
    place_stamp "$BUILD" "$STAMP"
    finish

    echo
    echo "Built (Strata $PIN, $ARCH): build-strata/strata, build-strata/src/inkling2/strata-inkling, build-strata/vision/bin/strata-vision, $VENV"
fi
