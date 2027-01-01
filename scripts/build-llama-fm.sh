#!/usr/bin/env bash
# Build the third llama.cpp, the one of the engines that overgear writes, for the launcher's llama-fm-vulkan and llama-fm-hip engines
# (docs/multi-engine.md) into build-llama-fm/<backend>/.
#
# Why it exists (2026-12-22): a model whose architecture no engine reads is often a new combination of parts that llama.cpp has. The patches of
# scripts/llama-fm-patches give llama.cpp one general architecture, steered by keys of the model's file, and one of its own for each model with
# a part that no key describes; all their names begin with `fm-` (scripts/llama-fm-patches/README.md). The architectures.txt of this build
# lists those names alone (firemine/llama_arch.py), so the launcher offers it for a written model and for nothing else.
#
# The pin is frozen at tag b13448 and overgear moves it never: upstream changed the interface of the model files one day after that tag, and
# each written architecture would have to be moved by hand. It is the commit that build-llama-next.sh had on 2026-12-22, in a checkout of its
# own, so the pin of that build moves without this one.
#
# This file is a copy of scripts/build-llama.sh, as build-llama-next.sh is, kept whole on purpose: the same options, configure lines and
# targets, with the pin, the checkout, the build directories and the patch directory of this build, and llama-quantize among the programs of
# the Vulkan build (overgear makes the smaller file of a written model with it). A change to how llama.cpp is built (a flag, a header rule, a
# target) is therefore made in all three scripts, and test_the_three_scripts_share_their_build_structure (tests/launcher/test_llama_arch.py)
# fails when any other line of code differs.
#
#   scripts/build-llama-fm.sh                   both backends, those that are not built yet (Vulkan alone where there is no ROCm)
#   scripts/build-llama-fm.sh --backend vulkan  one of: vulkan, hip
#   scripts/build-llama-fm.sh --again           build, whatever is there
#   scripts/build-llama-fm.sh --back            go back to the build of before: no compile, no network
#   scripts/build-llama-fm.sh --arch gfx1100    HIP target (default: the GPU the launcher drives)
#   scripts/build-llama-fm.sh --backend vulkan --tree DIR --out DIR [--tests] [--jobs N]
#                                               build the tree DIR into the directory OUT, with the flags of the pinned build
#
# llama.cpp is fetched once at the commit below, and the patches of scripts/llama-fm-patches (in name order) are applied to a clean checkout
# of that commit. The Vulkan backend needs the Vulkan and SPIR-V headers: when the system has none they are fetched into
# ~/.cache/firemine, so nothing is installed system-wide. The programs and the library that a build needs are looked for first: what is missing
# is named with its packages before anything is fetched.
#
# The checkout, ~/.cache/firemine/llama.cpp-fm, and each build, build-llama-fm/<backend>, are names that lead to one of two folders
# beside them, <name>.a and <name>.b (scripts/build-place.sh). The script works in the folders that are not in use and the names lead there
# when every backend is done, so a run that fails changes no engine. A backend that is built already, by its stamp, is not built again.
# --back leads the names back to the folders of before when those are of this pin and these patches (after a new patch: take it out of the
# directory first), and else ends with an error and changes nothing. --again, --back and --tree do not go together.
#
# After a build that was made again at the same pin, --back leads to the one of before too, and a second --back to the newer one again: the
# script says when the one in use was made.
# A name whose other folder cannot be used stays when the one in use is of this pin and these patches.
#
# --tree and --out come together (overgear's variants: the pinned source plus a change, built apart from the launcher's engine). The
# script then fetches nothing, resets nothing and applies no patch: the tree is built as it is, with the configure line of the pinned
# build plus ccache as the compiler launcher when ccache is installed (its base directory is the directory that holds both TREE and OUT, so
# that a tree built beside another with the same layout hits the cache; OUT/ccache.log has what each compile found there), into OUT (cmake -B
# OUT: the binaries are OUT/bin/..., and OUT cannot be moved afterwards, their RUNPATH names it). Exactly one --backend is then needed. --tests also builds test-backend-ops
# (LLAMA_BUILD_TESTS=ON); --jobs N sets the number of parallel jobs (default: nproc). Neither goes without --tree.
#
# Every build ends by writing architectures.txt beside its bin/ directory: the architectures its source reads, one a line
# (python3 -m firemine.llama_arch, from the checkout or the tree that was built).
# A pinned build also writes build-stamp.json there: the PIN= of this script, the digest of its patch directory and of its code, the versions of its compilers and the time from which that content is in use (python3 -m firemine.build_stamp).
set -euo pipefail

PIN=3ea58b123c87a5a9f414fd9cd7476092655e6b8f   # tag b13448, 2026-12-18
UPSTREAM=https://github.com/ggml-org/llama.cpp.git
ROCM="${ROCM_PATH:-/opt/rocm}"
ARCH=""
BACKENDS=(vulkan hip)
BACKEND_OPTIONS=0
TESTS=0
AGAIN=0
BACK=0
# TREE, OUT and JOBS are set by --tree, --out and --jobs only (`[[ -v TREE ]]` is "build a given tree"), never by the caller's environment.
unset TREE OUT JOBS
while [[ $# -gt 0 ]]; do
    case "$1" in
    --backend) BACKENDS=("$2"); BACKEND_OPTIONS=$((BACKEND_OPTIONS + 1)); shift 2 ;;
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

for backend in "${BACKENDS[@]}"; do
    [[ "$backend" == vulkan || "$backend" == hip ]] || { echo "error: unknown backend: $backend (vulkan or hip)" >&2; exit 2; }
done
[[ "$AGAIN$BACK" != 11 ]] || { echo "error: --again and --back do not go together" >&2; exit 2; }
# The paths are the caller's, so they are made absolute before the script changes into the repository.
if [[ -v TREE || -v OUT ]]; then
    [[ "$AGAIN$BACK" == 00 ]] || { echo "error: --again and --back are for the pinned build: they do not go with --tree and --out" >&2; exit 2; }
    [[ -n "${TREE:-}" && -n "${OUT:-}" ]] || { echo "error: --tree and --out go together, each with a directory" >&2; exit 2; }
    [[ -d "$TREE" ]] || { echo "error: --tree $TREE is not a directory" >&2; exit 2; }
    [[ "$BACKEND_OPTIONS" == 1 ]] || { echo "error: --tree builds one backend: give exactly one --backend (vulkan or hip)" >&2; exit 2; }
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

# The names of a pinned build, the checkout's and each backend's: what they lead to and how that changes is in scripts/build-place.sh.
if [[ ! -v TREE ]]; then
    source scripts/build-place.sh
    LLAMA="$CACHE/llama.cpp-fm"
    PATCHES="$REPO/scripts/llama-fm-patches"
    PARTS=(bin/llama-server architectures.txt)
    build_name() { echo "$REPO/build-llama-fm/$1"; }
    place_begin "$LLAMA" "$(build_name vulkan)" "$(build_name hip)"
    if [[ "$BACK" == 1 ]]; then   # it needs no compiler and no ROCm: a system update may be what broke them
        NAMES=()
        for backend in "${BACKENDS[@]}"; do   # with no backend named, one that was never built (HIP on a PC with no ROCm) is left out
            [[ "$BACKEND_OPTIONS" == 0 && -z "$(place_in_use "$(build_name "$backend")")" ]] || NAMES+=("$(build_name "$backend")")
        done
        place_back "$REPO/scripts/$(basename "$0")" "$PATCHES" "$LLAMA" "${NAMES[@]}"
        exit 0
    fi
fi

# The HIP compiler under ROCm, as the HIP build finds it: nothing when there is none.
hip_compiler() {
    local candidate
    for candidate in "$ROCM/lib/llvm/bin/clang++" "$ROCM/llvm/bin/clang++"; do
        [[ ! -x "$candidate" ]] || { echo "$candidate"; return; }
    done
}

# The first thing that the HIP build needs under ROCm and that is not there: the compiler, or a package that ggml's HIP backend asks cmake for.
# The compiler alone is no sign of the others: on Arch ROCm's OpenCL brings it too. Nothing when all are there.
rocm_lacks() {
    local package
    [[ -n "$(hip_compiler)" ]] || { echo clang++; return; }
    for package in hip hipblas rocblas; do
        [[ -d "$ROCM/lib/cmake/$package" ]] || { echo "$package"; return; }
    done
}

# What a build needs of the system is looked for here, before anything is fetched or compiled. All that is missing is named in one run: a line
# for each thing with its package on Arch (overgear/mend.py reads these lines), then one command for Debian and Ubuntu and one for Fedora.
# lacks WHAT ARCH DEBIAN FEDORA: notes one thing that is missing and its three packages.
DEBIAN=()
FEDORA=()
lacks() {
    echo "error: $1 (sudo pacman -S $2)" >&2
    DEBIAN+=("$3")
    FEDORA+=("$4")
}
command -v git >/dev/null || lacks "git is missing" git git git
command -v cmake >/dev/null || lacks "cmake is missing" cmake cmake cmake
command -v ninja >/dev/null || lacks "ninja is missing" ninja ninja-build ninja-build
command -v "${PYTHON:-python3}" >/dev/null || lacks "python3 is missing" python python3 python3
CXX_FOUND="$(command -v c++ || command -v g++ || command -v clang++ || true)"
[[ -n "$CXX_FOUND" ]] || lacks "no C++ compiler" gcc g++ gcc-c++
if [[ " ${BACKENDS[*]} " == *" vulkan "* ]]; then
    command -v glslc >/dev/null || lacks "glslc is missing" shaderc glslc glslc
    # cmake finds the library by itself, in a folder that is another one on each system. Whether there is one is asked of the compiler, which
    # answers with a path or with the bare name; it does not know the folder of a Vulkan SDK (VULKAN_SDK), where cmake looks too. With no
    # compiler the library is named all the same, so that one command installs everything.
    if [[ -z "${VULKAN_SDK:-}" ]]; then
        why=""
        if [[ -z "$CXX_FOUND" ]]; then
            why="cannot be looked for with no C++ compiler"
        elif [[ "$("$CXX_FOUND" -print-file-name=libvulkan.so)" != /* ]]; then
            why="is missing"
        fi
        [[ -z "$why" ]] || lacks "the Vulkan library (libvulkan.so) $why" vulkan-icd-loader libvulkan-dev vulkan-loader-devel
    fi
fi
if [[ ${#DEBIAN[@]} -gt 0 ]]; then
    echo "  Debian/Ubuntu: sudo apt install ${DEBIAN[*]}; Fedora: sudo dnf install ${FEDORA[*]} (only Arch-based systems were tried)" >&2
    exit 1
fi

# HIP needs ROCm, and Vulkan does not: with no ROCm a run that names no backend builds Vulkan alone, and one that names HIP ends here.
LOST="$(rocm_lacks)"
if [[ " ${BACKENDS[*]} " == *" hip "* && -n "$LOST" ]]; then
    others="Debian/Ubuntu: AMD's amdrocm-core-dev, see https://rocm.docs.amd.com; Fedora: its rocm-devel goes to folders that this script does not know"
    others+="; only Arch-based systems were tried"
    if [[ "$BACKEND_OPTIONS" == 0 ]]; then
        echo "only Vulkan is built: no ROCm $LOST under $ROCM. For HIP too, sudo pacman -S rocm-hip-sdk and run this again ($others)"
        BACKENDS=(vulkan)
    else
        echo "error: ROCm $LOST not found under $ROCM (sudo pacman -S rocm-hip-sdk)" >&2
        echo "  $others" >&2
        exit 1
    fi
fi

# The gfx target of the GPU the launcher's configuration names (`gpu` in its config file or FIREMINE_GPU), read
# with the launcher's own code; a --gpu or --config given to `firemine serve` is not seen here.
gpu_arch() {
    local arch
    arch="$("${PYTHON:-python3}" -c 'import sys; sys.path.insert(0, sys.argv[1])
from firemine import config, hardware
c = config.load()
print((hardware.select_gpu(hardware.probe(rocm_path=c["rocm_path"]), c["gpu"]) or {}).get("gfx") or "")' "$PWD")" ||
        { echo "error: the launcher's configuration could not be read (above): name the HIP target with --arch" >&2; exit 1; }
    [[ -n "$arch" ]] || { echo "error: no AMD GPU found: name the HIP target with --arch, for example gfx1100" >&2; exit 1; }
    echo "$arch"
}

if [[ " ${BACKENDS[*]} " == *" hip "* ]]; then   # before any build, so a missing GPU stops nothing halfway
    [[ -n "$ARCH" ]] || ARCH="$(gpu_arch)"
    echo "HIP target: $ARCH"
fi

# What is built, from where, into which directory. Both kinds of build configure with the flags below: a tree build only differs in
# the two directories, in ccache (the pinned build never used it) and in the tests when they are asked for.
LAUNCHERS=()       # compilers' launchers of a tree build
HIP_LAUNCHERS=()   # the same and the HIP compiler's
TEST_TARGETS=()
TESTS_OPTION=OFF
if [[ -v TREE ]]; then
    SRC="$TREE"
    build_dir() { echo "$OUT"; }
    if command -v ccache >/dev/null; then
        LAUNCHERS=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
        HIP_LAUNCHERS=("${LAUNCHERS[@]}" -DCMAKE_HIP_COMPILER_LAUNCHER=ccache)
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
        TESTS_OPTION=ON
        TEST_TARGETS=(test-backend-ops)
    fi
fi

COMMON=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS="$TESTS_OPTION" -DLLAMA_BUILD_EXAMPLES=OFF)

build_vulkan() {
    local args=()
    if [[ ! -f /usr/include/vulkan/vulkan.h || ! -f /usr/include/spirv/unified1/spirv.hpp ]]; then
        local sdk="$CACHE/vk-sdk"
        for headers in Vulkan-Headers SPIRV-Headers; do
            [[ -d "$CACHE/$headers" ]] ||
                git clone -q --depth 1 "https://github.com/KhronosGroup/$headers.git" "$CACHE/$headers"
            cmake -S "$CACHE/$headers" -B "$CACHE/$headers/build" -G Ninja -DCMAKE_INSTALL_PREFIX="$sdk" \
                -DVULKAN_HEADERS_ENABLE_MODULE=OFF >/dev/null
            cmake --install "$CACHE/$headers/build" >/dev/null
        done
        args=(-DCMAKE_PREFIX_PATH="$sdk" -DVulkan_INCLUDE_DIR="$sdk/include")
    fi
    cmake -S "$SRC" -B "$(build_dir vulkan)" "${COMMON[@]}" -DGGML_VULKAN=ON "${args[@]}" "${LAUNCHERS[@]}"
    # llama-tokenize reads only the vocabulary: it shows how a prompt is cut into tokens, with no GPU. llama-quantize makes the smaller file
    cmake --build "$(build_dir vulkan)" --target llama-server llama-tokenize llama-quantize "${TEST_TARGETS[@]}" -j"$JOBS"
}

build_hip() {
    HIP_PLATFORM=amd ROCM_PATH="$ROCM" HIP_PATH="$ROCM" \
        cmake -S "$SRC" -B "$(build_dir hip)" "${COMMON[@]}" -DGGML_HIP=ON -DGPU_TARGETS="$ARCH" \
        -DCMAKE_HIP_COMPILER="$(hip_compiler)" -DCMAKE_PREFIX_PATH="$ROCM" \
        -DCMAKE_HIP_FLAGS="-I$ROCM/include --rocm-path=$ROCM" "${HIP_LAUNCHERS[@]}"
    cmake --build "$(build_dir hip)" --target llama-server "${TEST_TARGETS[@]}" -j"$JOBS"
}

# The architectures that the built source reads, written beside bin/ (`<build dir>/architectures.txt`): the launcher's llama adapter
# reads this file to know what the build can run (firemine/llama_arch.py). The table is read from the checkout or the tree as it was
# built, and the file is replaced whole, so a launcher that reads it never sees half a list. A table that cannot be read stops the script.
# Beside it goes `draft-vocabulary.txt`, the architectures whose MTP drafts read a draft vocabulary (LLAMA_MTP_DRAFT_VOCAB_FILE). A file with
# no line says that none does.
write_architectures() {
    local dir="$1" names drafts
    names="$("${PYTHON:-python3}" -m firemine.llama_arch "$SRC")" ||
        { echo "error: the architectures of $SRC could not be listed (above)" >&2; exit 1; }
    drafts="$("${PYTHON:-python3}" -m firemine.llama_arch --draft-vocabulary "$SRC")" ||
        { echo "error: the architectures of $SRC that read the draft vocabulary could not be listed (above)" >&2; exit 1; }
    mkdir -p "$dir"
    printf '%s\n' "$drafts" > "$dir/draft-vocabulary.txt.new"
    mv "$dir/draft-vocabulary.txt.new" "$dir/draft-vocabulary.txt"
    printf '%s\n' "$names" > "$dir/architectures.txt.new"
    mv "$dir/architectures.txt.new" "$dir/architectures.txt"
}

# A pinned build: what is built already, and the folders where the rest is made. The stamp says what a build is made from: the commit of this
# script's PIN= line, the digest of the patch directory, the digest of this script's code, the versions of the compilers and tools that the
# backend uses, and the time from which that content is in use (firemine/build_stamp.py). overgear's cookbook reads it in the build directory
# to know which engine a campaign measured, because the repository as it is now may name another pin or hold other patches than the binary was
# made from. It is made here, before the checkout is prepared and anything is compiled, and reads the stamp of the build in use, whose time it
# keeps when the content is the same. A stamp that cannot be made stops the script; a tool that is missing is recorded as missing. A tree build
# is a variant, not an engine: it has no stamp.
declare -A STAMPS=() FOLDERS=()
TO_BUILD=("${BACKENDS[@]}")
if [[ ! -v TREE ]]; then
    TO_BUILD=()
    for backend in "${BACKENDS[@]}"; do
        name="$(build_name "$backend")"
        tools=(--tool cmake --tool ninja --tool cc --tool c++)
        target=()
        case "$backend" in
        vulkan) tools+=(--tool glslc) ;;
        hip) tools+=(--tool "hipcxx=$(hip_compiler)"); target=("GPU_TARGETS=$ARCH") ;;
        esac
        STAMPS[$backend]="$("${PYTHON:-python3}" -m firemine.build_stamp "$REPO/scripts/$(basename "$0")" "$PATCHES" "$name" "${tools[@]}")" ||
            { echo "error: the build stamp of $name could not be made (above)" >&2; exit 1; }
        place_ready "$name" "${STAMPS[$backend]}" "${target[@]}" || TO_BUILD+=("$backend")
        FOLDERS[$backend]="$PLACE_FOLDER"
    done
    build_dir() { echo "${FOLDERS[$1]}"; }
    SRC="$(place_source "$LLAMA" "$PIN" "$UPSTREAM" "$(stamp_field patches "${STAMPS[${BACKENDS[0]}]}")" "$PATCHES"/*.patch)"
fi

for backend in "${TO_BUILD[@]}"; do
    # An empty directory: the CMake cache of another pin would keep an option whose default changed upstream.
    [[ -v TREE ]] || rm -rf "$(build_dir "$backend")"
    case "$backend" in
    vulkan) build_vulkan ;;
    hip) build_hip ;;
    esac
    write_architectures "$(build_dir "$backend")"
    if [[ -v TREE ]]; then echo "Built: $OUT/bin/llama-server"; else place_stamp "$(build_dir "$backend")" "${STAMPS[$backend]}"; fi
done

if [[ ! -v TREE ]]; then   # every backend is done: the names lead to the new folders, the checkout's first
    CHANGES=("$LLAMA" "$SRC")
    for backend in "${BACKENDS[@]}"; do CHANGES+=("$(build_name "$backend")" "$(build_dir "$backend")"); done
    place_finish "${CHANGES[@]}"
    for backend in "${TO_BUILD[@]}"; do echo "Built: build-llama-fm/$backend/bin/llama-server"; done
fi
