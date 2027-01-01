#!/usr/bin/env bash
# Build upstream Strata for the launcher's `strata-q4` engine (Qwen4-35B-A3B; docs/multi-engine.md, "strata-q4") into
# build-strata-q4/, and make its Python environment.
#
#   scripts/build-strata-q4.sh                   ROCm/HIP build for the GPU the launcher drives, when it is not built yet
#   scripts/build-strata-q4.sh --arch gfx1100    another HIP target
#   scripts/build-strata-q4.sh --again           build, whatever is there
#   scripts/build-strata-q4.sh --back            go back to the build of before: no compile, no network
#   scripts/build-strata-q4.sh --python          make the Python environment again, and nothing else: no compile
#   scripts/build-strata-q4.sh --tree DIR --out DIR [--tests] [--jobs N]
#                                                build the Strata tree DIR into the directory OUT, with the flags of this build
#
# Like build-strata.sh this fetches upstream Strata (github.com/Niko1221/Strata) at the commit below, but into a checkout of its own,
# ~/.cache/firemine/strata-q4: `strata` and `strata-inkling` run v0.2.23 with firemine's patches (none of which applies to v0.2.31).
# The patches of scripts/strata-q4-patches/ (NNNN-*.patch, in name order: the PLE table in anonymous RAM,
# scripts/strata-q4-patches/README.md) are applied to a clean checkout of that commit, and the one target `strata` is built with the
# geometry the engine reads Qwen4-35B-A3B in (-DSTRATA_GEOMETRY=q4_lite: 40 layers, 2048 wide, 256 experts top-8).
# The Python server (terminal/serve/server.py) and the tools that prepare a model's files (terminal/tools, run by
# scripts/strata-q4-prep.sh) run from the same checkout, in the venv ~/.local/share/firemine/venv-strata-q4, which is made from the
# checkout's terminal/requirements.txt (pinned by upstream). The server of strata-nemochonk runs in it too.
#
# The checkout, ~/.cache/firemine/strata-q4, the build, build-strata-q4, and the venv are names that lead to one of two folders beside them,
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
# flags of this build, the q4_lite geometry included, plus ccache as the compilers' launcher when ccache is installed (its base directory is the directory
# that holds both DIR and OUT, so that a tree built beside another with the same layout hits the cache; OUT/ccache.log has what each compile found there). The binary's
# geometry is still asked; the venv is not made (the variant's server runs in the launcher's). --tests also builds the parity programs
# (STRATA_TEST_TARGETS, default gdn_parity qsa_parity gr_parity native_expert_parity; engines/README.md runs them with ctest
# --test-dir OUT); --jobs N sets the number of parallel jobs (default: nproc). OUT cannot be moved afterwards: the binary's RUNPATH
# names it. Neither --tests nor --jobs goes without --tree.
set -euo pipefail

# v0.2.31 (2026-12-14, engine 0.1.80): the DFlash2 drafter for Qwen4's geometry and its prefill taps are upstream's now (firemine's
# four patches for them were dropped); what was left is the PLE table in anonymous RAM, which the resident mode of the Q8 needs
# (Italian +22 to +28 %). Against v0.2.26 with its five patches, on the Q8 at 1,048,576 tokens: the same teacher-forced distributions
# (KL20 0, top-1 100 %) and no speed difference with either drafter (docs/amd-rdna3.md). It also brings `gr_parity` passing on gfx1100
# and the tools that make the MTP layer from Qwen's own weights (terminal/tools/mtp_fetch.py, mtp_pack.py, mtp_rt.py).
# Before it: v0.2.26 (119f81f2eff98c9a4516fe563c90cb51ff9fd9f3), the first upstream that read Qwen4-35B-A3B's GGUFs on this card.
PIN=53f58154dc32c889d34be7ccd2a0985fc4fa97c7
UPSTREAM=https://github.com/Niko1221/Strata.git
GEOMETRY=q4_lite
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
    SOURCE="$CACHE/strata-q4"
    ENGINE="$REPO/build-strata-q4"
    VENV="${XDG_DATA_HOME:-$HOME/.local/share}/firemine/venv-strata-q4"
    PATCHES="$REPO/scripts/strata-q4-patches"
    PARTS=(strata)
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
command -v "${PYTHON:-python3}" >/dev/null || { echo "error: python3 is missing (sudo pacman -S python)" >&2; exit 1; }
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

# The last step of a pinned build: the venv of the server and the tools, from this checkout's list, then the names.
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

# HIP only, one architecture, one geometry; the engine's target `strata`, nothing else (no test or benchmark programs, unless a tree
# build asks for them).
export HIP_PLATFORM=amd ROCM_PATH="$ROCM" HIP_PATH="$ROCM"
cmake -S "$SRC/engine" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES="$ARCH" -DSTRATA_HIP_ARCHS="$ARCH" \
    -DCMAKE_HIP_COMPILER="$hipcxx" -DSTRATA_GEOMETRY="$GEOMETRY" "${LAUNCHERS[@]}"
cmake --build "$BUILD" --target strata "${TEST_TARGETS[@]}" -j"$JOBS"
# What the binary was compiled for (answered before any HIP call: no GPU is touched).
[[ "$("$BUILD/strata" --geometry)" == "$GEOMETRY" ]] ||
    { echo "error: $BUILD/strata was not built for the $GEOMETRY geometry" >&2; exit 1; }

if [[ -v TREE ]]; then   # the venv is the launcher's: a variant's server runs in it
    echo
    echo "Built (Strata tree $TREE, $ARCH, $GEOMETRY): $BUILD/strata"
else
    place_stamp "$BUILD" "$STAMP"
    finish

    echo
    echo "Built (Strata $PIN, $ARCH, $GEOMETRY): build-strata-q4/strata, $VENV"
    echo "Next, for each Qwen4-35B-A3B model: scripts/strata-q4-prep.sh <shard 1>"
fi
