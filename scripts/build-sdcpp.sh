#!/usr/bin/env bash
# Build stable-diffusion.cpp's sd-server (and sd-cli, for checks by hand) for the launcher's `sdcpp` engine (image and
# video GGUFs made for stable-diffusion.cpp, such as MiniMax-H3; docs/multi-engine.md, "Image and video") into
# build-sdcpp/hip/.
#
#   scripts/build-sdcpp.sh                   ROCm/HIP build for the GPU the launcher drives
#   scripts/build-sdcpp.sh --arch gfx1100    another HIP target
#
# Like llama.cpp, stable-diffusion.cpp is never stored in this repository: it is fetched at the commit below into
# ~/.cache/firemine/stable-diffusion.cpp with the submodules the build needs (its patched ggml, libwebp and libwebm for
# the WebM output), each at the commit the pinned tree records. NVIDIA's cutlass and the web frontend are not fetched:
# the launcher drives sd-server's API and nobody needs its page. Every run puts each checkout back to its commit and
# applies firemine's patches (scripts/sdcpp-patches/<checkout>-NNNN-*.patch, in name order; <checkout> is ggml or
# stable-diffusion.cpp), so a changed or removed patch takes effect.
set -euo pipefail

# master-1086-465adf3, the newest release build on 2026-11-10: MiniMax-H3 video with audio, its Sol-H3 VAE, and the
# native async job API of sd-server (/sdcpp/v1/vid_gen, /sdcpp/v1/jobs/<id>).
PIN=465adf389f252e401257f44efb0ea49da8e4e80b
SUBMODULES=(ggml thirdparty/libwebp thirdparty/libwebm)
ROCM="${ROCM_PATH:-/opt/rocm}"
ARCH=""
while [[ $# -gt 0 ]]; do
    case "$1" in
    --arch) ARCH="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

cd "$(dirname "$0")/.."
REPO="$PWD"
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/firemine"
SRC="$CACHE/stable-diffusion.cpp"

for tool in git cmake ninja; do
    command -v "$tool" >/dev/null || { echo "error: $tool is missing (sudo pacman -S $tool)" >&2; exit 1; }
done

# The gfx target of the GPU the launcher's configuration names, read with the launcher's own code (as build-llama.sh).
if [[ -z "$ARCH" ]]; then
    ARCH="$("${PYTHON:-python3}" -c 'import sys; sys.path.insert(0, sys.argv[1])
from firemine import config, hardware
c = config.load()
print((hardware.select_gpu(hardware.probe(rocm_path=c["rocm_path"]), c["gpu"]) or {}).get("gfx") or "")' "$REPO")" ||
        { echo "error: the launcher's configuration could not be read: name the HIP target with --arch" >&2; exit 1; }
    [[ -n "$ARCH" ]] || { echo "error: no AMD GPU found: name the HIP target with --arch, for example gfx1100" >&2; exit 1; }
fi
echo "HIP target: $ARCH"

if [[ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null)" != "$PIN" ]]; then
    echo "fetching stable-diffusion.cpp $PIN into $SRC"
    rm -rf "$SRC"
    mkdir -p "$SRC"
    git -C "$SRC" init -q
    git -C "$SRC" fetch -q --depth 1 https://github.com/leejet/stable-diffusion.cpp.git "$PIN"
    git -C "$SRC" checkout -q FETCH_HEAD
fi
[[ "$(git -C "$SRC" rev-parse HEAD)" == "$PIN" ]] || { echo "error: stable-diffusion.cpp is not at $PIN" >&2; exit 1; }
git -C "$SRC" checkout -q -f "$PIN"
git -C "$SRC" clean -q -f -d
# each submodule at the commit the pinned tree records (shallow: only that commit)
git -C "$SRC" submodule update -q --init --depth 1 -- "${SUBMODULES[@]}"
git -C "$SRC" submodule status -- "${SUBMODULES[@]}"

# patch_checkout <checkout directory> <name>: the checkout at its commit, then firemine's patches for <name>.
patch_checkout() {
    git -C "$1" checkout -q -f HEAD
    git -C "$1" clean -q -f -d
    local patch
    for patch in "$REPO"/scripts/sdcpp-patches/"$2"-[0-9]*.patch; do
        [[ -e "$patch" ]] || continue
        git -C "$1" apply --whitespace=nowarn "$patch" || { echo "error: $patch does not apply to $1" >&2; exit 1; }
        echo "applied $(basename "$patch")"
    done
}
patch_checkout "$SRC/ggml" ggml
patch_checkout "$SRC" stable-diffusion.cpp

hipcxx=""
for candidate in "$ROCM/lib/llvm/bin/clang++" "$ROCM/llvm/bin/clang++"; do
    [[ -x "$candidate" ]] && { hipcxx="$candidate"; break; }
done
[[ -n "$hipcxx" ]] || { echo "error: ROCm clang++ not found under $ROCM (sudo pacman -S rocm-hip-sdk)" >&2; exit 1; }
# GGML_HIP_GRAPHS=OFF: capturing the H3 video VAE encoder's graph (any first frame or reference image) overflows the
# stack inside libamdhip64 (SIGSEGV, about 21 700 recursive frames, ROCm 7.2.4); graphs saved nothing measurable in
# the steps or the decode (docs/amd-rdna3.md, 2026-11-11)
HIP_PLATFORM=amd ROCM_PATH="$ROCM" HIP_PATH="$ROCM" \
    cmake -S "$SRC" -B "$REPO/build-sdcpp/hip" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSD_HIPBLAS=ON -DGGML_HIP_GRAPHS=OFF -DGPU_TARGETS="$ARCH" -DAMDGPU_TARGETS="$ARCH" \
    -DCMAKE_C_COMPILER="$(dirname "$hipcxx")/clang" -DCMAKE_CXX_COMPILER="$hipcxx" -DCMAKE_HIP_COMPILER="$hipcxx" \
    -DCMAKE_PREFIX_PATH="$ROCM" -DCMAKE_HIP_FLAGS="-I$ROCM/include --rocm-path=$ROCM" \
    -DSD_SERVER_BUILD_FRONTEND=OFF -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_POSITION_INDEPENDENT_CODE=ON
cmake --build "$REPO/build-sdcpp/hip" --target sd-server sd-cli -j"$(nproc)"
echo "Built: build-sdcpp/hip/bin/sd-server (stable-diffusion.cpp $PIN, $ARCH)"
