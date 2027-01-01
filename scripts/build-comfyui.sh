#!/usr/bin/env bash
# Install ComfyUI for the launcher's `comfyui` engine (image and video models, docs/multi-engine.md).
#
#   scripts/build-comfyui.sh            fetch the pinned sources and make the Python environment
#   scripts/build-comfyui.sh --check    only say what is installed
#
# Like llama.cpp, ComfyUI is never stored in this repository: it is fetched at the commit below into
# ~/.cache/firemine/comfyui, with the custom nodes the engine needs inside its custom_nodes/ folder, each at its
# own pinned commit. Every run puts each checkout back to its pin and applies firemine's patches to it
# (scripts/comfyui-patches/<checkout>-NNNN-*.patch, in name order; <checkout> is ComfyUI or the custom node's
# folder name), so a changed or removed patch takes effect, and writes the names of the patches it applied to
# firemine-patches.txt in ComfyUI's checkout when the whole run has succeeded (the launcher's memory gate reads it:
# docs/multi-engine.md, "Gates"; a run that fails leaves none). Its Python environment is
# ~/.local/share/firemine/venv-comfyui (next to Strata's): Python 3.12 and the PyTorch build for ROCm 7.2 that runs
# on the RX 7900 XTX. When its Python is gone the whole environment is made again. Nothing is installed system-wide.
# The launcher starts ComfyUI itself (firemine/engines/comfyui.py); nobody needs ComfyUI's own page.
set -euo pipefail

# ComfyUI v0.44.2, the newest tag on 2026-11-10: it reads Qwen-Image-2.1, Wan 2.2, MiniMax H3 and LTX-2.5 natively
# (comfy/supported_models.py).
COMFYUI_PIN=e6515b16ed360b01bd6548bffaca193f88f181fb
# city96/ComfyUI-GGUF: the loaders for GGUF diffusion models and text encoders (firemine's only model format); its
# newest commit on 2026-11-10. scripts/comfyui-patches/ComfyUI-GGUF-0001 adds Qwen-Image-2.1, which it does not know;
# -0002 reads the Gemma4 text encoder that scripts/gguf-text-encoder.py makes for LTX-2.5.
GGUF_NODE_PIN=6ea2651e7df66d7585f6ffee804b20e92fb38b8a
# PyTorch for ROCm 7.2, the versions that already run on this card (HIP_VISIBLE_DEVICES=0).
TORCH_INDEX=https://download.pytorch.org/whl/rocm7.2
TORCH_PACKAGES=(torch==2.14.1 torchvision==0.29.1 torchaudio==2.11.0)
PYTHON_VERSION=3.12

CHECK=0
while [[ $# -gt 0 ]]; do
    case "$1" in
    --check) CHECK=1; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

cd "$(dirname "$0")/.."
REPO="$PWD"
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/firemine"
COMFYUI="$CACHE/comfyui"
VENV="${XDG_DATA_HOME:-$HOME/.local/share}/firemine/venv-comfyui"
RECORD="$COMFYUI/firemine-patches.txt"
APPLIED=()

at_pin() { [[ "$(git -C "$1" rev-parse HEAD 2>/dev/null)" == "$2" ]]; }

if [[ $CHECK == 1 ]]; then
    at_pin "$COMFYUI" "$COMFYUI_PIN" && echo "ComfyUI: $COMFYUI at $COMFYUI_PIN" || echo "ComfyUI: missing or at another commit"
    at_pin "$COMFYUI/custom_nodes/ComfyUI-GGUF" "$GGUF_NODE_PIN" && echo "ComfyUI-GGUF: at $GGUF_NODE_PIN" || echo "ComfyUI-GGUF: missing or at another commit"
    [[ -x "$VENV/bin/python" ]] && "$VENV/bin/python" -c 'import torch; print("venv: torch", torch.__version__)' || echo "venv: missing"
    [[ -f "$RECORD" ]] && echo "patches: $(paste -sd ' ' "$RECORD")" || echo "patches: no record (not built by this script to the end)"
    exit 0
fi

for tool in git uv; do
    command -v "$tool" >/dev/null || { echo "error: $tool is missing (sudo pacman -S $tool)" >&2; exit 1; }
done

# fetch <directory> <repository> <commit>: a shallow checkout of exactly that commit
fetch() {
    if ! at_pin "$1" "$3"; then
        echo "fetching $2 $3 into $1"
        rm -rf "$1"
        mkdir -p "$1"
        git -C "$1" init -q
        git -C "$1" fetch -q --depth 1 "$2" "$3"
        git -C "$1" checkout -q FETCH_HEAD
    fi
    at_pin "$1" "$3" || { echo "error: $1 is not at $3" >&2; exit 1; }
}

# patch_checkout <checkout directory> <name>: the pinned sources, then firemine's patches for <name>. What an earlier
# run applied is dropped first (ComfyUI's checkout keeps its custom_nodes/ folders: they are other checkouts).
patch_checkout() {
    git -C "$1" checkout -q -f HEAD
    git -C "$1" clean -q -f -d -e custom_nodes/
    local patch
    for patch in "$REPO"/scripts/comfyui-patches/"$2"-[0-9]*.patch; do
        [[ -e "$patch" ]] || continue
        git -C "$1" apply --whitespace=nowarn "$patch" || { echo "error: $patch does not apply to $1" >&2; exit 1; }
        echo "applied $(basename "$patch")"
        APPLIED+=("$(basename "$patch")")
    done
}

rm -f "$RECORD"
# A changed ComfyUI pin removes the checkout, custom nodes included; they are fetched again below.
fetch "$COMFYUI" https://github.com/comfyanonymous/ComfyUI.git "$COMFYUI_PIN"
fetch "$COMFYUI/custom_nodes/ComfyUI-GGUF" https://github.com/city96/ComfyUI-GGUF.git "$GGUF_NODE_PIN"
patch_checkout "$COMFYUI" ComfyUI
patch_checkout "$COMFYUI/custom_nodes/ComfyUI-GGUF" ComfyUI-GGUF

# No Python that runs: there is no environment yet, or what is left of one (uv's own Python was removed, or somebody began to delete the
# folder). uv makes none in a folder that is there: --clear replaces an environment, --force also a folder that lost its pyvenv.cfg.
if [[ ! -x "$VENV/bin/python" ]]; then
    uv venv --clear --force --python "$PYTHON_VERSION" "$VENV"
fi
uv pip install --python "$VENV/bin/python" --index-url "$TORCH_INDEX" "${TORCH_PACKAGES[@]}"
# ComfyUI's own list names torch without a version: the ROCm build above already satisfies it and is kept.
uv pip install --python "$VENV/bin/python" -r "$COMFYUI/requirements.txt" -r "$COMFYUI/custom_nodes/ComfyUI-GGUF/requirements.txt"
"$VENV/bin/python" -c 'import torch; assert "rocm" in torch.__version__, torch.__version__; print("torch", torch.__version__)'
printf '%s\n' "${APPLIED[@]}" > "$RECORD.new"
mv "$RECORD.new" "$RECORD"
echo "ComfyUI $COMFYUI_PIN is ready: $COMFYUI, environment $VENV"
