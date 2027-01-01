#!/usr/bin/env bash
# Build Strata's NemoChonk engine for the launcher's `strata-nemochonk` engine (Mistral 5 Nano, GGUF architecture `nemochonk`;
# docs/multi-engine.md, "strata-nemochonk") into build-strata-nemochonk/.
#
#   scripts/build-strata-nemochonk.sh                   ROCm/HIP build for the GPU the launcher drives, when it is not built yet
#   scripts/build-strata-nemochonk.sh --arch gfx1100    another HIP target
#   scripts/build-strata-nemochonk.sh --again           build, whatever is there
#   scripts/build-strata-nemochonk.sh --tests           the same with nc_unit_test, which runs under the GPU lock
#   scripts/build-strata-nemochonk.sh --back            go back to the build of before: no compile, no network
#   scripts/build-strata-nemochonk.sh --tree DIR --out DIR [--tests] [--jobs N]
#                                                       build the Strata tree DIR into the directory OUT, with the flags of this build
#
# The engine is not in upstream Strata (github.com/Niko1221/Strata): it is the open pull request #10138, the branch
# `feat/nemochonk-nano-95b` of the fork RubenTorney/Strata, so this script fetches the fork, at the commit below, into a checkout of its
# own, ~/.cache/firemine/strata-nemochonk (`strata` and `strata-inkling` run v0.2.23, `strata-q4` v0.2.31: none of them has the engine).
# The fork's branch moves fast and a force-push can orphan the commit, so the pin is a full commit hash and it is built only after a
# static review of that commit has been recorded: the build refuses a PIN= that is not a row of the table of reviewed pins in
# scripts/strata-nemochonk-patches/README.md (with its date). A new pin is therefore two steps: read the difference between the reviewed
# commit and the new one, write its row there, and only then move the PIN= line.
#
# The script applies the patches of scripts/strata-nemochonk-patches/ (NNNN-*.patch, in name order,
# firemine's own; the directory also holds the README with the review record) to a clean checkout of
# the pin. It then configures the engine's own standalone CMake project, `engine/src/nemochonk` (`-DNEMOCHONK_HIP=ON`: it reads no other
# CMake file of the checkout, no `add_subdirectory`, no download: the review in the README follows that line by line), and builds the one
# target `strata-nemochonk`. The engine has a server of its own (`--port`, `/v1/chat/completions`); upstream's Python server of the same
# checkout is not built or installed here.
#
# The checkout, ~/.cache/firemine/strata-nemochonk, and the build, build-strata-nemochonk, are names that lead to one of two folders beside
# them, <name>.a and <name>.b (scripts/build-place.sh). The script works in the folders that are not in use and the names lead there when
# everything is done, so a run that fails leaves the engine in use as it is. A build that is there already, by its stamp, is not made again.
# --back leads the names back to the folders of before when those are of this pin and these patches (after a bump: put the old PIN= line and
# patches back first), and else ends with an error and changes nothing. --again, --back and --tree do not go together.
#
# After a build that was made again at the same pin, --back leads to the one of before too, and a second --back to the newer one again: the
# script says when the one in use was made.
# A name whose other folder cannot be used stays when the one in use is of this pin and these patches.
#
# --tests builds the second target, `nc_unit_test` (about 40 parity tests of the kernels against CPU code; it loads no model and opens
# no file). With the pinned build the script also runs it, once, under the GPU lock of every GPU job (~/.cache/firemine/gpu-gate/gpu.lock,
# docs/agent-guide.md section 6). It takes that lock before it builds, says so when it has to wait for it, and holds it until it ends: do not
# start the script from inside that lock, and check that the card is free first. A test that fails stops the script, and the build then has
# no stamp. With --tree it is only built: the caller runs it (`ctest --test-dir OUT`, or the program itself).
#
# --tree and --out come together (overgear's variants: the pinned source plus a change, built apart from the launcher's engine). The
# script then fetches nothing, resets nothing, applies no patch and does not look at the reviews: the tree is built as it is
# (cmake -S DIR/engine/src/nemochonk -B OUT) with the flags of this build plus ccache as the compilers' launcher when ccache is
# installed (its base directory is the directory that holds both DIR and OUT, so that a tree built beside another with the same layout hits the cache;
# OUT/ccache.log has what each compile found there). --jobs N sets the number of parallel jobs (default: nproc). OUT cannot be moved afterwards: the binary's RUNPATH names it.
# --jobs does not go without --tree.
set -euo pipefail

# 2026-12-18: the head of the pull request, reviewed on that day (the table in scripts/strata-nemochonk-patches/README.md). Measured here
# the same day on Mistral 5 Nano's MXFP4_MOE file at 1,048,576 tokens with the engine's own benchmark: prompt reading 675 to 814 tok/s and
# decode 83 to 92 tok/s with MTP, against 28 tok/s decode on llama.cpp as the launcher planned it.
PIN=8014537d4ceeda9f06fedb428be67d1ced922117
UPSTREAM=https://github.com/RubenTorney/Strata.git
ROCM="${ROCM_PATH:-/opt/rocm}"
ARCH=""
TESTS=0
AGAIN=0
BACK=0
# TREE, OUT and JOBS are set by --tree, --out and --jobs only (`[[ -v TREE ]]` is "build a given tree"), never by the caller's environment.
unset TREE OUT JOBS
while [[ $# -gt 0 ]]; do
    case "$1" in
    --arch) ARCH="$2"; shift 2 ;;
    --again) AGAIN=1; shift ;;
    --back) BACK=1; shift ;;
    --tree) TREE="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --tests) TESTS=1; shift ;;
    --jobs) JOBS="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

[[ "$AGAIN$BACK" != 11 ]] || { echo "error: --again and --back do not go together" >&2; exit 2; }
# The paths are the caller's, so they are made absolute before the script changes into the repository.
if [[ -v TREE || -v OUT ]]; then
    [[ "$AGAIN$BACK" == 00 ]] || { echo "error: --again and --back are for the pinned build: they do not go with --tree and --out" >&2; exit 2; }
    [[ -n "${TREE:-}" && -n "${OUT:-}" ]] || { echo "error: --tree and --out go together, each with a directory" >&2; exit 2; }
    [[ -f "$TREE/engine/src/nemochonk/CMakeLists.txt" ]] ||
        { echo "error: --tree $TREE has no engine/src/nemochonk/CMakeLists.txt: it is not a checkout of Strata with the NemoChonk engine" >&2; exit 2; }
    TREE="$(realpath "$TREE")"
    OUT="$(realpath -m "$OUT")"
elif [[ -v JOBS ]]; then
    echo "error: --jobs goes with --tree and --out" >&2; exit 2
elif [[ "$TESTS" == 1 ]]; then   # a build that is there already may have no unit test to run: it is made again
    [[ "$BACK" == 0 ]] || { echo "error: --back builds nothing: it does not go with --tests" >&2; exit 2; }
    AGAIN=1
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
GPU_LOCK="$CACHE/gpu-gate/gpu.lock"
REVIEWS="$REPO/scripts/strata-nemochonk-patches/README.md"
if [[ -v TREE ]]; then
    SRC="$TREE"
    BUILD="$OUT"
else
    # Before anything is fetched or compiled: the pin is a commit of an open pull request, and only a commit that was read is built.
    grep -Eq "^\| $PIN \| [0-9]{4}-[0-9]{2}-[0-9]{2} \|" "$REVIEWS" 2>/dev/null ||
        { echo "error: the pin $PIN is not a reviewed one: scripts/strata-nemochonk-patches/README.md has no row for it in its table of reviewed pins (read the commit's difference first, then write the row)" >&2; exit 1; }
    # The names of the checkout and of the build: what they lead to and how that changes is in scripts/build-place.sh.
    source scripts/build-place.sh
    SOURCE="$CACHE/strata-nemochonk"
    ENGINE="$REPO/build-strata-nemochonk"
    PATCHES="$REPO/scripts/strata-nemochonk-patches"
    PARTS=(strata-nemochonk)
    if [[ "$BACK" == 1 ]]; then   # it needs no compiler and no ROCm: a system update may be what broke them
        place_begin "$SOURCE" "$ENGINE"
        place_back "$REPO/scripts/$(basename "$0")" "$PATCHES" "$SOURCE" "$ENGINE"
        exit 0
    fi
fi

for tool in git cmake ninja; do
    command -v "$tool" >/dev/null || { echo "error: $tool is missing (sudo pacman -S $tool)" >&2; exit 1; }
done
command -v c++ >/dev/null || command -v g++ >/dev/null ||
    { echo "error: no host C++ compiler (sudo pacman -S gcc)" >&2; exit 1; }
command -v "${PYTHON:-python3}" >/dev/null || { echo "error: python3 is missing (sudo pacman -S python)" >&2; exit 1; }
for package in hip hipblas; do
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

if [[ ! -v TREE ]]; then
    # The card for the unit test, before the lock that every pinned build takes: a GPU job can hold the card for hours, and until it ends the
    # other engines can be built. What the build lacks is said above, before the wait. Both locks are held until the script ends.
    if [[ "$TESTS" == 1 ]]; then
        mkdir -p "$(dirname "$GPU_LOCK")"
        exec {CARD}>>"$GPU_LOCK"
        flock -n "$CARD" || { echo "waiting for the card: a GPU job holds $GPU_LOCK" >&2; flock "$CARD"; }
    fi
    place_begin "$SOURCE" "$ENGINE"
fi

# What is built, from where, into which directory: the checkout of the pin with the patches or the given tree, as it is. A tree build
# configures with the flags below as the pinned build does and differs only in the two directories, in ccache (the pinned build never
# used it) and in the test target when it is asked for.
LAUNCHERS=()   # the C++ and HIP compilers' launchers of a tree build (the project enables no C)
TEST_TARGETS=()
if [[ "$TESTS" == 1 ]]; then
    TEST_TARGETS=(nc_unit_test)
fi
if [[ -v TREE ]]; then
    if command -v ccache >/dev/null; then
        LAUNCHERS=(-DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache)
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
fi

# What the build is made from: the commit of this script's PIN= line, the digest of the patch directory, the digest of this script's code, the versions of the compilers
# and tools that the build uses, and the time from which that content is in use (firemine/build_stamp.py). overgear's cookbook reads it beside the executable
# (build-stamp.json) to know which engine a campaign measured, because the repository as it is now may name another pin or hold other patches than the binary was made
# from. It is made here, before the checkout is prepared and anything is compiled, and reads the stamp of the build in use, whose time it keeps when the content is the
# same. A stamp that cannot be made stops the script; a tool that is missing is recorded as missing. A tree build is a variant, not an engine: it has no stamp.
if [[ ! -v TREE ]]; then
    STAMP="$("${PYTHON:-python3}" -m firemine.build_stamp "$REPO/scripts/$(basename "$0")" "$PATCHES" "$ENGINE" --tool cmake --tool ninja --tool cc --tool c++ --tool "hipcxx=$hipcxx")" ||
        { echo "error: the build stamp of $ENGINE could not be made (above)" >&2; exit 1; }
    READY=1
    place_ready "$ENGINE" "$STAMP" "CMAKE_HIP_ARCHITECTURES=$ARCH" || READY=0
    BUILD="$PLACE_FOLDER"
    SRC="$(place_source "$SOURCE" "$PIN" "$UPSTREAM" "$(stamp_field patches "$STAMP")" "$PATCHES"/[0-9]*.patch)"
    if [[ "$READY" == 1 ]]; then   # the names lead there, if they do not yet
        place_finish "$SOURCE" "$SRC" "$ENGINE" "$BUILD"
        exit 0
    fi
    rm -rf "$BUILD"   # an empty directory: the CMake cache of another pin would keep an option whose default changed upstream
fi

# HIP only, one architecture; the engine's target `strata-nemochonk` and, when asked, its unit test.
export HIP_PLATFORM=amd ROCM_PATH="$ROCM" HIP_PATH="$ROCM"
cmake -S "$SRC/engine/src/nemochonk" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DNEMOCHONK_HIP=ON \
    -DCMAKE_HIP_ARCHITECTURES="$ARCH" -DCMAKE_PREFIX_PATH="$ROCM" -DCMAKE_HIP_COMPILER="$hipcxx" "${LAUNCHERS[@]}"
cmake --build "$BUILD" --target strata-nemochonk "${TEST_TARGETS[@]}" -j"$JOBS"
# The binary answers its version before any HIP call: no GPU is touched.
[[ "$("$BUILD/strata-nemochonk" --version)" == "strata-nemochonk "* ]] ||
    { echo "error: $BUILD/strata-nemochonk does not answer --version as the NemoChonk engine" >&2; exit 1; }

# The unit test of the pinned build, alone on the card: the one GPU job of the script, under the lock of every GPU job, which it holds since
# its beginning.
if [[ "$TESTS" == 1 && ! -v TREE ]]; then
    HIP_VISIBLE_DEVICES=0 "$BUILD/nc_unit_test" ||
        { echo "error: nc_unit_test failed (above): the engine in use stays the one of before" >&2; exit 1; }
fi

if [[ -v TREE ]]; then
    echo
    echo "Built (Strata tree $TREE, $ARCH): $BUILD/strata-nemochonk"
else
    place_stamp "$BUILD" "$STAMP"
    place_finish "$SOURCE" "$SRC" "$ENGINE" "$BUILD"
    echo
    echo "Built (Strata NemoChonk $PIN, $ARCH): build-strata-nemochonk/strata-nemochonk"
fi
