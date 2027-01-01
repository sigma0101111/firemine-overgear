"""Image and video models: which diffusion GGUFs firemine's media engines run, the files each one needs, and how a
prompt and a few settings become a picture or a clip (docs/multi-engine.md, "Image and video").

Two engines: `comfyui` (ComfyUI, driven by the workflows in firemine/workflows) and `sdcpp` (stable-diffusion.cpp's
sd-server, driven by its native job API). A family names its engine. A model is several files: the registered one is
the denoiser, a GGUF; its companions sit beside it in two folders:

    <model folder>/<denoiser>.gguf
    <model folder>/text_encoders/<text encoder>.gguf
    <model folder>/vae/<vae>.safetensors [and <audio vae>.safetensors]   (no engine reads a GGUF VAE)
    [<model folder>/latent_upscale_models/<upscaler>.safetensors]          (LTX-2.5's second stage)
    [<model folder>/loras/<lora>.safetensors]                              (LTX-2.5's subject LoRA, optional)

Every judgement here comes from the files' headers, never from their names: the family from the denoiser's tensors,
each companion from a header check (GGUF architecture and metadata, or tensor names and sizes). A folder must hold
exactly one file that fits each role; two that fit are refused rather than picked by listing order. An optional
companion may be missing: the model runs without it, minus what it enables.

A family is one entry of FAMILIES: its engine, how to recognise it, its companions, the settings the Control Center
offers with their bounds, what the engine needs to run it (the ComfyUI workflow and which node input each setting
goes to; sd-server's flags for the files and the fixed fields of its request), and optionally `quant`, the weight type
of the denoiser's blocks that measurements here recommend: the Video page proposes such a file first.
"""
from __future__ import annotations

import base64
import binascii
import copy
import hashlib
import json
import math
import os
import re
import struct

from . import gguf

WORKFLOW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workflows")
DIFFUSION_PREFIX = "model.diffusion_model."  # stable-diffusion.cpp GGUFs keep ComfyUI's prefix on every tensor
MAX_SAFETENSORS_HEADER = 64 << 20
MAX_PROMPT_CHARS = 4000
SEED_MAX = (1 << 53) - 1  # a seed the browser's numbers carry exactly
# Reference images (`reference_images`): a family's `references` lists its slots in order, each a role: "subject" (a
# picture whose subject the result keeps), "first" and "last" (the clip's first and last frame) or "keyframe:F" (a
# frame at fraction F of the clip). Subject slots come first. A request sends a list in slot order, each entry a data
# URL or None for an empty slot; the page numbers the subject images "immagine 1", "immagine 2", ... and names the
# frames by their role. A family's `reference_files` names, per role, the optional companion its slots need: without
# that file the slots are not offered (reference_slots).
REFERENCE_MAX_BYTES = 12 << 20
IMAGE_MAGIC = {"image/png": b"\x89PNG\r\n\x1a\n", "image/jpeg": b"\xff\xd8\xff", "image/webp": b"RIFF"}
IMAGE_NAME = re.compile(r"\bimmagine\s+(\d+)\b", re.IGNORECASE)


def _role(role, folder, extension, label, optional=False, **check):
    """A companion file: its role, the folder beside the denoiser, its extension, a label for messages, whether the
    model runs without it, and the header check (arch: GGUF general.architecture; meta: metadata values; tensors: names
    present; dims: (name, axis, size))."""
    return {"role": role, "folder": folder, "extension": extension, "label": label, "optional": optional,
            "check": check}


# MiniMax-H3's companions, which Ref2VA and HyperFlow H3 Flash share: Qwen3-VL-32B cut to 50 language layers with its
# vision tower and DeepStack mergers (sd.cpp needs both), the video VAE and the audio VAE. The video VAE is the
# original, whose decoder has 36 transformer blocks (`decoder.transformer_blocks.N`); Comfy-Org's distilled Sol-H3
# VAE (24 `decoder.blocks.N`, the same encoder) decodes 2.9 times faster but gives blotchy, softer frames at 1344x768
# (docs/amd-rdna3.md 2026-11-11), so it does not fit the role and cannot make the choice ambiguous
H3_COMPANIONS = [
    _role("text_encoder", "text_encoders", ".gguf", "MiniMax-H3 Qwen3-VL-32B GGUF (50 layers and vision tower)",
          tensors=["model.layers.49.self_attn.q_proj.weight", "visual.deepstack_merger_list.0.linear_fc1.weight"],
          dims=[("model.embed_tokens.weight", 0, 5120)]),
    _role("vae", "vae", ".safetensors", "MiniMax-H3 video VAE (minimax_h3_video_vae_fp16, not the distilled Sol)",
          tensors=["decoder.register_tokens", "decoder.transformer_blocks.0.scale1"],
          dims=[("encoder.conv_out.weight", 0, 48)]),
    _role("audio_vae", "vae", ".safetensors", "MiniMax-H3 audio VAE", tensors=["dec_in_proj.weight"]),
]
H3_FLAGS = {"denoiser": "--diffusion-model", "text_encoder": "--llm", "vae": "--vae", "audio_vae": "--audio-vae"}

# HyperFlow's sampling schedules: stable-diffusion.cpp's presets hyperflow-h3-flash-4/6/8 (examples/common/common.cpp
# at 465adf38), the model card's raw grids with the video flow shift 12 applied. sd-server's job API takes the values,
# not the preset names.
HYPERFLOW_SIGMAS = {
    4: [1.0, 0.962575853, 0.755781889, 0.312497854, 0.0],
    6: [1.0, 0.982655942, 0.914642572, 0.674755692, 0.385223746, 0.159055337, 0.0],
    8: [1.0, 0.993909776, 0.9842875, 0.966063678, 0.923076928, 0.834942341, 0.696852028, 0.468753338, 0.0],
}

# Lengths: Wan's VAE groups 4 frames after the first (4k+1), LTX-2.5's 8 (8k+1); MiniMax-H3 runs on 17k+5 frames.
# `lengths` are the frame counts the page offers, all inside the bounds of `params.frames`. MiniMax-H3 and HyperFlow
# go up to 362 frames, 15.1 s: both model cards state 15 s at most (MiniMax-H3 "up to 15 seconds at 24 FPS",
# HyperFlow "124-362" frames); sd-server itself accepts up to 4096 (examples/server/model_catalog.cpp) and sd.cpp's
# H3 code sets no limit of its own.
# `absent` tensors rule a family out.
FAMILIES = {
    "qwen_image21": {
        "kind": "image",
        "engine": "comfyui",
        "label": "Qwen-Image-2.1",
        # ComfyUI's model_detection.py "qwen_image21" keys; img_in reads 64 latent channels
        "tensors": ("txt_in.text_norm.weight", "modulation.1.weight", "transformer_blocks.0.attn.norm_q.weight",
                    "img_in.weight", "proj_out.weight"),
        "channels": ("img_in.weight", 0, 64),
        "companions": [
            _role("text_encoder", "text_encoders", ".gguf", "Qwen3-VL-8B GGUF (architecture qwen3vl)",
                  arch="qwen3vl", meta={"qwen3vl.embedding_length": 4096}),
            # the vision tower of Qwen3-VL (llama.cpp keeps it in a separate mmproj), which reads the reference
            # images; ComfyUI-GGUF pairs it with the text encoder by name (ComfyUI-GGUF-0003)
            _role("vision", "text_encoders", ".gguf", "Qwen3-VL-8B vision mmproj GGUF (projector qwen3vl_merger)",
                  arch="clip", meta={"clip.projector_type": "qwen3vl_merger"}),
            _role("vae", "vae", ".safetensors", "Qwen-Image-2.1 VAE (64 latent channels)",
                  dims=[("conv2.weight", 0, 64)]),
        ],
        "workflow": "qwen_image21_t2i.json",
        # setting -> (node id, input) in the workflow; files -> the loaders' inputs
        "bindings": {"prompt": ("5", "prompt"), "negative": ("5", "negative_prompt"), "width": ("6", "width"),
                     "height": ("6", "height"), "steps": ("7", "steps"), "seed": ("7", "seed")},
        "files": {"denoiser": ("1", "unet_name"), "text_encoder": ("3", "clip_name"), "vae": ("4", "vae_name")},
        # the nodes the page names while they run
        "stages": {"3": "encode", "5": "encode", "1": "load", "7": "sample", "8": "decode", "9": "save"},
        # subject images (_qwen_references): read by Qwen3-VL's vision tower and spliced into the sequence as VAE
        # latents; the prompt names them <image1>, <image2>, ... (comfy/text_encoders/qwen_image21.py)
        "references": ["subject"] * 4,
        "image_name": "<image{n}>",
        # the official template: 1 megapixel, 25 steps of euler at cfg 1 (Qwen's pipeline uses 40 to 50)
        "params": {"width": {"default": 1024, "min": 512, "max": 2048, "step": 32},
                   "height": {"default": 1024, "min": 512, "max": 2048, "step": 32},
                   "steps": {"default": 25, "min": 4, "max": 60, "step": 1}},
        "sizes": [[1024, 1024], [1344, 768], [768, 1344], [1152, 864], [864, 1152], [1536, 1536]],
    },
    # Black Forest Labs' FLUX.2 [klein] 4B, whose pictures may be published and sold (Apache 2.0, like its encoder and its
    # VAE). Two relatives stay out: klein 9B, whose licence is non-commercial, reads a wider encoder (txt_in 12288); and
    # klein-base-4B, which needs 50 steps and guidance, has the same tensors with other values, so the distilled checkpoint
    # is told by a norm scale (F32 in every quantization of unsloth/FLUX.2-klein-4B-GGUF)
    "flux2_klein_4b": {
        "kind": "image",
        "engine": "comfyui",
        "label": "FLUX.2 klein 4B",
        # ComfyUI's model_detection.py knows FLUX.2 by the modulation its blocks share; txt_in reads three layers of
        # Qwen3-4B side by side, 3 x 2560
        "arch": "flux",
        "tensors": ("double_stream_modulation_img.lin.weight", "img_in.weight", "txt_in.weight",
                    "double_blocks.0.img_attn.norm.key_norm.scale"),
        "channels": ("txt_in.weight", 0, 7680),
        "fingerprint": ("double_blocks.0.img_attn.norm.key_norm.scale",
                        "8ea9a6040ab1f3a8ce59664dc706d2e79c4ff6aceb04369cd9ea0d65428603d2"),
        "companions": [
            _role("text_encoder", "text_encoders", ".gguf", "Qwen3-4B GGUF (architecture qwen3)",
                  arch="qwen3", meta={"qwen3.embedding_length": 2560}),
            _role("vae", "vae", ".safetensors", "FLUX.2 VAE (32 latent channels, batch-normalised)",
                  dims=[("bn.running_mean", 0, 128), ("decoder.conv_in.weight", 1, 32)]),
        ],
        # ComfyUI's template image_flux2_klein_text_to_image (distilled): euler on FLUX.2's schedule, which the picture's
        # size shifts. The template's CFGGuider at cfg 1 never evaluates its negative: BasicGuider is the same without one
        "workflow": "flux2_klein_t2i.json",
        "bindings": {"prompt": ("4", "text"), "width": [("5", "width"), ("8", "width")],
                     "height": [("5", "height"), ("8", "height")], "seed": ("6", "noise_seed")},
        "files": {"denoiser": ("1", "unet_name"), "text_encoder": ("2", "clip_name"), "vae": ("3", "vae_name")},
        "stages": {"1": "load", "2": "encode", "4": "encode", "10": "sample", "11": "decode", "12": "save"},
        # distilled for 4 steps without guidance: Black Forest Labs' own command line refuses any other count
        "steps_fixed": "4",
        # subject images (_klein_references): up to 4, the limit Black Forest Labs gives for klein (docs.bfl.ai, FLUX.2
        # overview); ComfyUI's node sets none. The prompt names them as their guide does: "the woman from image 1"
        "references": ["subject"] * 4,
        "image_name": "image {n}",
        # their documentation: sides in multiples of 16, "recommended up to 2MP" (4 at most)
        "params": {"width": {"default": 1024, "min": 512, "max": 2048, "step": 16},
                   "height": {"default": 1024, "min": 512, "max": 2048, "step": 16}},
        "max_pixels": 2 << 20,
        # 1280x704 and 1920x1088 are formats of LTX-2.5 too: a picture made in one can begin a clip as it is
        "sizes": [[1024, 1024], [1344, 768], [768, 1344], [1152, 864], [864, 1152], [1280, 704], [1920, 1088], [1088, 1920]],
    },
    "wan22_ti2v_5b": {
        "kind": "video",
        "engine": "comfyui",
        "label": "Wan2.2 TI2V-5B",
        # ComfyUI's model_detection.py "wan2.2" 5B: patch_embedding reads the 48 channels of the Wan2.2 VAE
        "arch": "wan",
        "tensors": ("patch_embedding.weight", "text_embedding.0.weight", "blocks.0.self_attn.norm_q.weight",
                    "head.modulation"),
        "channels": ("patch_embedding.weight", 3, 48),
        "companions": [
            _role("text_encoder", "text_encoders", ".gguf", "UMT5-XXL GGUF (architecture t5encoder)",
                  arch="t5encoder", meta={"t5encoder.embedding_length": 4096}),
            _role("vae", "vae", ".safetensors", "Wan2.2 VAE (48 latent channels)", dims=[("conv2.weight", 0, 48)]),
        ],
        "workflow": "wan22_ti2v_5b_t2v.json",
        "bindings": {"prompt": ("6", "text"), "negative": ("7", "text"), "width": ("8", "width"),
                     "height": ("8", "height"), "frames": ("8", "length"), "steps": ("10", "steps"),
                     "seed": ("10", "seed"), "fps": ("12", "fps")},
        "files": {"denoiser": ("1", "unet_name"), "text_encoder": ("2", "clip_name"), "vae": ("3", "vae_name")},
        "stages": {"2": "encode", "6": "encode", "7": "encode", "1": "load", "8": "encode", "10": "sample",
                   "11": "decode", "12": "save", "13": "save"},
        # the official template: 1280x704, 121 frames at 24 fps, 20 steps of uni_pc at cfg 5, shift 8
        "params": {"width": {"default": 1280, "min": 320, "max": 1280, "step": 32},
                   "height": {"default": 704, "min": 320, "max": 1280, "step": 32},
                   "steps": {"default": 20, "min": 4, "max": 50, "step": 1},
                   "frames": {"default": 49, "min": 9, "max": 121, "step": 4}},
        "lengths": [25, 49, 73, 97, 121],
        "sizes": [[1280, 704], [704, 1280], [960, 544], [544, 960], [832, 480]],
        "fps": 24,
        # Wan's own negative prompt (the template's, in Chinese: over-saturated, static, blurred, subtitles, ...)
        "negative": "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
                    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
                    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
    },
    "ltx25": {
        "kind": "video",
        "engine": "comfyui",
        "label": "LTX-2.5",
        # the user's choice after the A/B of 2026-11-11 (docs/amd-rdna3.md): the Video page proposes it first
        "preferred": True,
        "audio": True,  # video and stereo audio from one model; the sound setting can leave the track out
        # Lightricks' 22B audio-video DiT (ComfyUI's model_detection.py "ltxav": audio_adaln_single), the 2.5 release
        # by its keyframe position embedding, which LTX-2.3 lacks; patchify_proj reads 128 latent channels
        "arch": "ltxv",
        "tensors": ("keyframes_abs_pos_embedding", "audio_adaln_single.linear.weight",
                    "adaln_single.emb.timestep_embedder.linear_1.bias",
                    "video_embeddings_connector.learnable_registers"),
        "channels": ("patchify_proj.weight", 0, 128),
        "companions": [
            _role("text_encoder", "text_encoders", ".gguf",
                  "LTX-2.5 Gemma4-12B GGUF with its text projections (scripts/gguf-text-encoder.py)", arch="gemma4",
                  tensors=["tokenizer_json", "text_embedding_projection.audio_aggregate_embed.weight"],
                  dims=[("text_embedding_projection.video_aggregate_embed.weight", 1, 4096)]),
            _role("vae", "vae", ".safetensors", "LTX-2.5 video VAE (128 latent channels)",
                  tensors=["encoder.conv_out.conv.weight"],
                  dims=[("encoder.conv_in.conv.weight", 1, 48), ("per_channel_statistics.mean-of-means", 0, 128)]),
            _role("audio_vae", "vae", ".safetensors", "LTX-2.5 audio VAE with its vocoder",
                  tensors=["audio_vae.decoder.conv_in.conv.weight", "vocoder.vocoder.conv_pre.weight"]),
            _role("upscaler", "latent_upscale_models", ".safetensors", "LTX-2.5 x2 spatial latent upscaler",
                  dims=[("initial_conv.weight", 1, 128), ("upsampler.0.weight", 0, 4096)]),
            # LiconStudio's Multiple Subject Reference LoRA V2 (MSR): rank-128 LoRA pairs plus the learned slot
            # embedding (a Fourier MLP, 33 -> 256 -> 128) that marks each reference; without it the model has no
            # subject slots. Lightricks' IC-LoRA Ingredients lacks the slot embedding, so it does not fit
            _role("subject_lora", "loras", ".safetensors", "LTX-2.5 Multiple Subject Reference LoRA (Licon MSR V2)",
                  optional=True,
                  tensors=["diffusion_model.reference_slot_embedding.frequencies",
                           "diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight"],
                  dims=[("diffusion_model.reference_slot_embedding.net.0.weight", 1, 33),
                        ("diffusion_model.reference_slot_embedding.net.2.weight", 0, 128),
                        ("diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight", 1, 4096)]),
        ],
        "workflow": "ltx25_t2v.json",
        # Lightricks' two-stage distilled pipeline (ComfyUI's template video_ltx2_5_t2v): 8 steps at half size, the
        # latent upscaled x2, 3 more at full size; so the size is on a 64-pixel grid. A (node, input, divisor) target
        # takes the setting divided
        "bindings": {"prompt": ("6", "text"), "negative": ("7", "text"),
                     "width": ("9", "width", 2), "height": ("9", "height", 2),
                     "frames": [("9", "length"), ("10", "frames_number")], "seed": ("12", "noise_seed")},
        "files": {"denoiser": ("1", "unet_name"), "text_encoder": ("2", "clip_name"), "vae": ("3", "vae_name"),
                  "audio_vae": ("4", "vae_name"), "upscaler": ("5", "model_name")},
        # inputs that exist only while a 0/1 setting is on: without sound the clip has no audio track
        "optional_inputs": {"sound": [("26", "audio")]},
        # ComfyUI's flags for this family (engines/comfyui.py). Left to itself ComfyUI loads all of the 22 GB Q8_0 DiT
        # into its 23 GB estimate and the first step runs out of memory (the per-layer dequantization buffers are
        # not in its estimate); keeping 4 GB free makes it stream part of the DiT from RAM. One async offload stream
        # instead of ComfyUI's two kept the first clip's time in a one-block test where two met SDMA page faults, but
        # it does not prevent GPU memory faults: the engine log holds 16 aborts with it on (docs/amd-rdna3.md, "SDMA
        # page faults on a warm engine")
        "comfyui_args": ["--reserve-vram", "4", "--async-offload", "1"],
        "stages": {"1": "load", "3": "load", "4": "load", "5": "load", "2": "encode", "6": "encode", "7": "encode",
                   "16": "sample", "18": "sample", "22": "sample", "24": "decode", "25": "audio", "26": "save",
                   "27": "save"},
        # the distilled schedule is the one it was trained for: no step count to choose
        "steps_fixed": "8 + 3",
        # up to five subject images (_ltx_subjects, the MSR LoRA's limit: its slot embedding was trained for slots 1
        # to 5), named "Image 1" ... in the prompt as the LoRA was trained, and guide frames (_ltx_guides): the
        # first frame, one at mid-clip and the last; every slot optional. Not subjects and frames in one clip
        # (`reference_exclusive`): with a start frame the clip opened on it and cut to another shot for the subjects
        # (docs/amd-rdna3.md). Subject slots exist only with the subject LoRA (`reference_files`)
        "references": ["subject"] * 5 + ["first", "keyframe:0.5", "last"],
        "reference_files": {"subject": "subject_lora"},
        "reference_exclusive": True,
        "slot_latents": "subject_lora",  # each subject's slot embedding comes from this LoRA (reference_latents)
        "image_name": "Image {n}",
        # frames on the VAE's 8k+1 grid at 24 fps: 481 is 20 s, the top of the duration head's range (ComfyUI's
        # LTXVDurationPredictor); Lightricks' own pipelines make longer clips in windows, not in one pass
        "params": {"width": {"default": 1280, "min": 512, "max": 1920, "step": 64},
                   "height": {"default": 704, "min": 512, "max": 1920, "step": 64},
                   "frames": {"default": 121, "min": 25, "max": 481, "step": 8},
                   "sound": {"default": 1, "min": 0, "max": 1, "step": 1}},
        "lengths": [49, 121, 241, 361, 481],
        "sizes": [[1280, 704], [704, 1280], [1344, 768], [768, 1344], [960, 576], [1920, 1088], [1088, 1920]],
        "fps": 24,
        "negative": "pc game, console game, video game, cartoon, childish, ugly",
    },
    "minimax_h3": {
        "kind": "video",
        "engine": "sdcpp",
        "label": "MiniMax-H3",
        "audio": True,  # video and stereo audio from one model
        # the stable-diffusion.cpp GGUF (no metadata): blocks 5376 wide and an audio patch projection; not HyperFlow's
        # two-time model (below)
        "tensors": ("audio_patch_proj.weight", "blocks.0.attn.qkv_proj.weight", "blocks.0.adaln_proj.linear.weight"),
        "absent": ("hyperflow_gate",),
        "channels": ("blocks.0.attn.qkv_proj.weight", 0, 5376),
        "companions": H3_COMPANIONS,
        # sd-server's flag for each file (engines/sdcpp.py) and the fixed fields of its vid_gen request: H3 is
        # cfg-free (cfg 1.0); its flow shifts (video 12, audio 3) are sd.cpp's defaults for H3
        "flags": H3_FLAGS,
        "request": {"sample_params": {"guidance": {"txt_cfg": 1.0}}},
        # unsloth's example ran 8 steps at cfg 1.0 (sd.cpp's Euler; ComfyUI's template's 20 steps of res_multistep give
        # posterized frames in sd.cpp, docs/amd-rdna3.md 2026-11-11). 8 stay the default: at 1344x768 12 steps take
        # 37-40 % longer for cleaner, not sharper frames; the most sharpness per minute is 8 steps' (docs/amd-rdna3.md,
        # "MiniMax-H3 at 1344x768"); sd.cpp's documentation uses 864x480 and 56
        # frames; 362 frames is 15.1 s. hires_width/hires_height (0: off) add sd.cpp's latent second pass to that size
        # (HIRES below)
        "params": {"width": {"default": 864, "min": 320, "max": 1344, "step": 32},
                   "height": {"default": 480, "min": 320, "max": 1344, "step": 32},
                   "steps": {"default": 8, "min": 4, "max": 40, "step": 1},
                   "frames": {"default": 56, "min": 22, "max": 362, "step": 17},
                   "hires_width": {"default": 0, "min": 0, "max": 1920, "step": 32},
                   "hires_height": {"default": 0, "min": 0, "max": 1920, "step": 32}},
        "lengths": [22, 39, 56, 90, 124, 243, 362],
        # the fl2va checkpoint takes a first frame, a last frame or both (sd-server's init_image and end_image); no
        # keyframe in between (sd.cpp: control_frames "not implemented") and no Ref2VA references (another checkpoint)
        "references": ["first", "last"],
        "sizes": [[864, 480], [480, 864], [640, 384], [960, 544], [1344, 768], [768, 1344]],
        "fps": 24,
    },
    # MiniMax-H3's Ref2VA checkpoint: the fl2va file's tensors exactly, other weights, so it is told apart by the
    # SHA-256 of its adaLN curve table (F32, the same in every quantization of unsloth/MiniMax-H3-GGUF); up to 9
    # images of subjects (the model card's limit), which the prompt names <Picture 1> ... in order; no first or last
    # frame (sd.cpp refuses keyframes together with references)
    "minimax_h3_ref2va": {
        "kind": "video",
        "engine": "sdcpp",
        "label": "MiniMax-H3 (riferimenti)",
        "audio": True,
        "tensors": ("audio_patch_proj.weight", "blocks.0.attn.qkv_proj.weight", "blocks.0.adaln_proj.linear.weight"),
        "absent": ("hyperflow_gate",),
        "channels": ("blocks.0.attn.qkv_proj.weight", 0, 5376),
        "fingerprint": ("adaln_t_table", "c02a6c11888297688c1e6278185ea1f947023acfc69f9003bbcdcec9a229a8e7"),
        "companions": H3_COMPANIONS,
        "flags": H3_FLAGS,
        "request": {"sample_params": {"guidance": {"txt_cfg": 1.0}}},
        "params": {"width": {"default": 864, "min": 320, "max": 1344, "step": 32},
                   "height": {"default": 480, "min": 320, "max": 1344, "step": 32},
                   "steps": {"default": 8, "min": 4, "max": 40, "step": 1},
                   "frames": {"default": 56, "min": 22, "max": 362, "step": 17},
                   "hires_width": {"default": 0, "min": 0, "max": 1920, "step": 32},
                   "hires_height": {"default": 0, "min": 0, "max": 1920, "step": 32}},
        "lengths": [22, 39, 56, 90, 124, 243, 362],
        "references": ["subject"] * 9,
        "image_name": "<Picture {n}>",  # how the prompt names reference n (check_params rewrites "immagine n")
        "sizes": [[864, 480], [480, 864], [640, 384], [960, 544], [1344, 768], [768, 1344]],
        "fps": 24,
    },
    "hyperflow_h3_flash": {
        "kind": "video",
        "engine": "sdcpp",
        "label": "HyperFlow H3 Flash",
        "audio": True,
        # VideoRebirthAI's MiniMax-H3 pruned to 47 blocks (14B) with two-time (t, r) conditioning: its endpoint time
        # embedder and gate, which sd.cpp detects; 4, 6 or 8 steps without CFG
        "tensors": ("hyperflow_gate", "endpoint_time_embedder.proj_in.weight", "audio_patch_proj.weight",
                    "blocks.0.attn.qkv_proj.weight"),
        "channels": ("blocks.0.attn.qkv_proj.weight", 0, 5376),
        "companions": H3_COMPANIONS,
        "flags": H3_FLAGS,
        # the model card's command: euler at cfg 1 with the step count's schedule (HYPERFLOW_SIGMAS)
        "request": {"sample_params": {"sample_method": "euler", "guidance": {"txt_cfg": 1.0}}},
        "sigmas": HYPERFLOW_SIGMAS,
        # Q8_0: the quantization measured best here, faithful subjects at the fastest step (docs/amd-rdna3.md,
        # 2026-11-11)
        "quant": "Q8_0",
        "params": {"width": {"default": 864, "min": 320, "max": 1344, "step": 32},
                   "height": {"default": 480, "min": 320, "max": 1344, "step": 32},
                   "steps": {"default": 6, "min": 4, "max": 8, "step": 2},
                   "frames": {"default": 124, "min": 22, "max": 362, "step": 17}},
        "lengths": [39, 56, 124, 243, 362],
        "references": ["first", "last"],  # fl2va, as MiniMax-H3's
        "sizes": [[864, 480], [480, 864], [640, 384], [960, 544], [1344, 768], [768, 1344]],
        "fps": 24,
    },
}


# sd.cpp's documented H3 second pass (docs/minimax_h3.md, "Latent hires second pass"): the packed audio-video latent
# resampled to the target size and refined by 4 more steps from strength 0.4; the frame count, and so the sound, stay
HIRES = {"enabled": True, "upscaler": "Latent (bicubic)", "steps": 4, "denoising_strength": 0.4}
# sd-server's vid_gen field for each frame role a family names in `references`
SDCPP_KEYFRAME_FIELDS = {"first": "init_image", "last": "end_image"}  # "subject": ref_images, a list


class ParamsError(ValueError):
    pass


# ---------------------------------------------------------------- recognising the files

def _strip(name: str) -> str:
    return name[len(DIFFUSION_PREFIX):] if name.startswith(DIFFUSION_PREFIX) else name


def tensor_sha256(model: gguf.GgufModel, name: str):
    """The SHA-256 of one tensor's bytes (an unquantized, small tensor), or None when it is absent or unreadable."""
    for full, tensor in model.tensors.items():
        if _strip(full) != name:
            continue
        shard = model.shards[tensor.shard]
        try:
            with open(shard.path, "rb") as stream:
                stream.seek(shard.data_start + tensor.offset)
                data = stream.read(tensor.payload_bytes or 0)
        except OSError:
            return None
        return hashlib.sha256(data).hexdigest() if data else None
    return None


def detect(model: gguf.GgufModel):
    """The family id of a diffusion GGUF, or None for any other GGUF. Two checkpoints of one architecture can share
    every tensor name and shape (MiniMax-H3's fl2va and ref2va): a family that names a `fingerprint` (a small
    unquantized tensor's SHA-256, the same in every quantization of that checkpoint) takes the files that match it,
    and its tensor-twins without a fingerprint take the others."""
    tensors = {_strip(n): t for n, t in model.tensors.items()}
    arch = model.metadata.get("general.architecture")
    matches = []
    for family, spec in FAMILIES.items():
        if spec.get("arch") and arch != spec["arch"]:
            continue
        if not spec.get("arch") and isinstance(arch, str):
            continue  # stable-diffusion.cpp files carry no architecture: a named one is another model
        if not all(name in tensors for name in spec["tensors"]):
            continue
        if any(name in tensors for name in spec.get("absent") or ()):
            continue
        name, axis, channels = spec["channels"]
        dims = tensors[name].dims
        if len(dims) > axis and dims[axis] == channels:
            matches.append(family)
    for family in matches:
        fingerprint = FAMILIES[family].get("fingerprint")
        if fingerprint and tensor_sha256(model, fingerprint[0]) == fingerprint[1]:
            return family
    plain = [family for family in matches if not FAMILIES[family].get("fingerprint")]
    return plain[0] if plain else None


def safetensors_header(path: str) -> dict:
    """The JSON header of a .safetensors file: {tensor name: {dtype, shape, data_offsets}}; ValueError if unreadable."""
    try:
        with open(path, "rb") as stream:
            raw = stream.read(8)
            if len(raw) != 8:
                raise ValueError("%s is shorter than a safetensors header" % path)
            size = struct.unpack("<Q", raw)[0]
            if size > MAX_SAFETENSORS_HEADER:
                raise ValueError("%s: implausible safetensors header of %d bytes" % (path, size))
            header = json.loads(stream.read(size).decode("utf-8"))
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError("%s cannot be read: %s" % (path, error)) from error
    if not isinstance(header, dict):
        raise ValueError("%s: the safetensors header is not an object" % path)
    header.pop("__metadata__", None)
    return header


def _shapes(path: str, extension: str):
    """(GGUF metadata or {}, {tensor name: dims}) of a companion candidate, or None when it cannot be read. GGUF dims
    are in ggml order (the fastest first), safetensors shapes in PyTorch order, as the checks name them."""
    try:
        if extension == ".gguf":
            model = gguf.open_model(path)
            return model.metadata, {name: tuple(t.dims) for name, t in model.tensors.items()}
        return {}, {name: tuple(entry.get("shape") or ()) for name, entry in safetensors_header(path).items()
                    if isinstance(entry, dict)}
    except (gguf.GgufError, ValueError):
        return None


def fits(path: str, role: dict) -> bool:
    """Whether a file passes a companion role's header check."""
    found = _shapes(path, role["extension"])
    if found is None:
        return False
    metadata, tensors = found
    check = role["check"]
    if "arch" in check and metadata.get("general.architecture") != check["arch"]:
        return False
    if any(metadata.get(key) != value for key, value in (check.get("meta") or {}).items()):
        return False
    if any(name not in tensors for name in check.get("tensors") or ()):
        return False
    return all(len(tensors.get(name, ())) > axis and tensors[name][axis] == size
               for name, axis, size in check.get("dims") or ())


def _companion(directory: str, role: dict) -> tuple:
    """(path or None, problem or None): the one file in `directory` that fits the role."""
    extension = role["extension"]
    try:
        names = sorted(n for n in os.listdir(directory) if n.endswith(extension) and not n.startswith("."))
    except OSError:
        names = []
    found = [os.path.join(directory, n) for n in names if fits(os.path.join(directory, n), role)]
    words = role["role"].replace("_", " ")
    if len(found) == 1:
        return found[0], None
    if not found:
        return None, {"code": "%s_missing" % role["role"], "message": "no %s for this model in %s (a %s%s file)"
                      % (words, directory, role["label"], extension), "folder": directory}
    return None, {"code": "%s_ambiguous" % role["role"], "message": "%s holds several %ss that fit: keep one of %s"
                  % (directory, words, ", ".join(os.path.basename(p) for p in found)), "folder": directory}


def weight_type(model: gguf.GgufModel):
    """The type that holds most of the bytes of the denoiser's block matrices ("Q8_0", "Q4_K", ...), or None."""
    sizes = {}
    for name, tensor in model.tensors.items():
        if _strip(name).startswith("blocks.") and len(tensor.dims) == 2:
            sizes[tensor.type_name] = sizes.get(tensor.type_name, 0) + (tensor.payload_bytes or 0)
    return max(sorted(sizes), key=sizes.get) if sizes else None


def describe(model: gguf.GgufModel, family: str) -> dict:
    """The descriptor's `media` part: the family, its engine, the companion files found next to the denoiser, the
    weight type of its blocks and, for a family that names a `quant`, whether the file has it."""
    spec = FAMILIES[family]
    folder = os.path.dirname(model.path)
    files, problems, watch = {}, [], []
    for role in spec["companions"]:
        directory = os.path.join(folder, role["folder"])
        path, problem = _companion(directory, role)
        files[role["role"]] = _file_entry(path)
        if problem and not (role["optional"] and problem["code"].endswith("_missing")):
            problems.append(problem)
        if directory not in watch:
            watch.append(directory)
        if path:
            watch.append(path)
    weights = weight_type(model)
    out = {"kind": spec["kind"], "family": family, "label": spec["label"], "engine": spec["engine"],
           "audio": bool(spec.get("audio")), "files": files, "problems": problems, "watch": watch, "weights": weights}
    if spec.get("quant"):
        out["recommended"] = weights == spec["quant"]
    return out


def _file_entry(path):
    if path is None:
        return None
    try:
        size = os.path.getsize(path)
    except OSError:
        size = None
    return {"path": path, "bytes": size}


def model_files(entry: dict) -> dict:
    """role -> path of a registered image or video model's files: the denoiser and every companion found."""
    info = entry["descriptor"]["media"]
    return {"denoiser": entry["path"], **{role: found["path"] for role, found in info["files"].items() if found}}


# ---------------------------------------------------------------- settings and workflows

def reference_slots(family: str, files=None) -> list:
    """The reference slots (roles, in order) a model of this family offers: a role whose `reference_files` companion
    is missing from `files` (role -> path or file entry, as model_files or the descriptor give) has none. Without
    `files`, every slot of the family."""
    spec = FAMILIES[family]
    needs = spec.get("reference_files") or {}
    return [role for role in spec.get("references") or ()
            if files is None or role not in needs or files.get(needs[role])]


STAGE_ORDER = ("load", "encode", "sample", "decode", "audio", "save")


def stage_plan(family: str) -> list:
    """The stages a job of this family goes through, in order, for the page's list of steps: a ComfyUI family's are
    the ones its workflow's nodes map to (`stages`), an sd-server family's are sd-server's own, without the sound for a
    family that has none. Every job ends by saving its file."""
    spec = FAMILIES[family]
    present = set(spec["stages"].values()) if spec.get("stages") else set(STAGE_ORDER) - (
        set() if spec.get("audio") else {"audio"})
    return [stage for stage in STAGE_ORDER if stage in present | {"save"}]


def takes_negative(family: str) -> bool:
    """Whether a request may carry a negative prompt: a ComfyUI workflow with no input for one takes none."""
    spec = FAMILIES[family]
    return spec["engine"] != "comfyui" or "negative" in spec["bindings"]


def params_spec(family: str, files=None) -> dict:
    """What the Control Center offers for this family: the settings with bounds, the sizes, the lengths, the frame
    rate, whether the clips have sound, whether it takes a negative prompt and the one it uses when a request has none,
    and the reference slots this model's files allow (reference_slots)."""
    spec = FAMILIES[family]
    out = {"kind": spec["kind"], "params": copy.deepcopy(spec["params"]), "sizes": spec["sizes"],
           "audio": bool(spec.get("audio")), "negative": takes_negative(family), "stage_plan": stage_plan(family)}
    for key in ("fps", "lengths", "steps_fixed", "max_pixels"):
        if spec.get(key):
            out[key] = spec[key]
    if spec.get("negative"):
        out["negative_default"] = spec["negative"]
    slots = reference_slots(family, files)
    if slots:
        out["references"] = slots
        if spec.get("reference_exclusive"):
            out["reference_exclusive"] = True  # subject images or frames, not both in one request
    return out


def check_params(family: str, raw: dict, files=None) -> dict:
    """The settings of one request, checked against the family's bounds and filled with its defaults; `files` (the
    model's, model_files) decides which reference slots exist. Raises ParamsError naming the bad setting."""
    spec = FAMILIES[family]
    raw = raw or {}
    allowed = {"prompt", "negative", "seed", "reference_images"} | set(spec["params"])
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ParamsError("unknown setting %s" % ", ".join(unknown))
    prompt = raw.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ParamsError("the prompt is empty")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ParamsError("the prompt is longer than %d characters" % MAX_PROMPT_CHARS)
    negative = raw.get("negative")
    if negative is not None and (not isinstance(negative, str) or len(negative) > MAX_PROMPT_CHARS):
        raise ParamsError("negative must be text of at most %d characters" % MAX_PROMPT_CHARS)
    if negative and negative.strip() and not takes_negative(family):
        raise ParamsError("this model takes no negative prompt: say in the prompt what the picture must show")
    out = {"prompt": prompt.strip(), "negative": negative.strip() if negative else spec.get("negative", "")}
    for name, bounds in spec["params"].items():
        value = raw.get(name, bounds["default"])
        if isinstance(value, bool) or not isinstance(value, int):
            raise ParamsError("%s must be a whole number" % name)
        if not bounds["min"] <= value <= bounds["max"] or (value - bounds["min"]) % bounds["step"]:
            raise ParamsError("%s must be between %d and %d in steps of %d"
                              % (name, bounds["min"], bounds["max"], bounds["step"]))
        out[name] = value
    limit = spec.get("max_pixels")
    if limit and out["width"] * out["height"] > limit:
        raise ParamsError("%dx%d is %.2f megapixels: this model makes pictures of at most %.2f (width x height up to %d)"
                          % (out["width"], out["height"], out["width"] * out["height"] / 1e6, limit / 1e6, limit))
    if ("hires_width" in out) and bool(out["hires_width"]) != bool(out["hires_height"]):
        raise ParamsError("hires_width and hires_height go together (both 0: no second pass)")
    if out.get("hires_width") and (out["hires_width"] < out["width"] or out["hires_height"] < out["height"]):
        raise ParamsError("the second pass enlarges: hires_width and hires_height must be at least width and height")
    images = _check_references(reference_slots(family, files), raw.get("reference_images"),
                               bool(spec.get("reference_exclusive")))
    if images:
        if out.get("hires_width"):
            raise ParamsError("reference images do not go with the second pass (hires_width)")
        out["reference_images"] = images
        if spec.get("image_name"):
            out["prompt"] = name_images(spec, out["prompt"])
    seed = raw.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= SEED_MAX):
        raise ParamsError("seed must be a whole number from 0 to %d" % SEED_MAX)
    out["seed"] = seed
    if spec.get("fps"):
        out["fps"] = float(spec["fps"])  # ComfyUI's CreateVideo takes a FLOAT
    if spec.get("steps_fixed"):
        out["steps_fixed"] = spec["steps_fixed"]  # shown with the result, like a chosen step count
    return out


def decode_image(value: str) -> tuple:
    """(mime, bytes) of a reference image's data URL; ValueError when it is not a PNG, JPEG or WebP data URL of at most
    REFERENCE_MAX_BYTES whose bytes match its type."""
    head, _, data = value.partition(",") if isinstance(value, str) else ("", "", "")
    mime = head[len("data:"):-len(";base64")] if head.startswith("data:") and head.endswith(";base64") else None
    if mime not in IMAGE_MAGIC:
        raise ValueError("not a PNG, JPEG or WebP data URL")
    if len(data) > REFERENCE_MAX_BYTES * 4 // 3 + 4:
        raise ValueError("larger than %d MB" % (REFERENCE_MAX_BYTES >> 20))
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("bad base64") from error
    if not raw.startswith(IMAGE_MAGIC[mime]) or (mime == "image/webp" and raw[8:12] != b"WEBP"):
        raise ValueError("the bytes are not a %s image" % mime)
    return mime, raw


def _check_references(slots: list, images, exclusive: bool = False) -> list:
    """The checked `reference_images` of a request: a list no longer than the model's slots, each a valid data URL or
    None, subject images without gaps; [] when none is given."""
    if images is None:
        return []
    if not isinstance(images, list):
        raise ParamsError("reference_images must be a list")
    if len(images) > len(slots):
        roles = "" if set(slots) == {"subject"} else " (%s)" % ", ".join(slots)
        raise ParamsError("this model takes no reference image" if not slots else
                          "this model takes at most %d reference images%s" % (len(slots), roles))
    for index, value in enumerate(images):
        if value is None:
            if slots[index] == "subject" and any(v is not None and slots[later] == "subject"
                                                 for later, v in enumerate(images) if later > index):
                raise ParamsError("subject images go in order: image %d is missing" % (index + 1))
            continue
        try:
            decode_image(value)
        except ValueError as error:
            raise ParamsError("reference image %d: %s" % (index + 1, error)) from error
    if exclusive and len({slots[index] == "subject" for index, value in enumerate(images) if value is not None}) > 1:
        raise ParamsError("subject images and frames do not go together in one clip: for a start frame with the "
                          "subjects, make the picture first (an image model with the subject images) and use it as "
                          "the first frame")
    return images if any(value is not None for value in images) else []


def name_images(spec: dict, prompt: str) -> str:
    """The prompt with "immagine N" (the page's name for the Nth image) in the family's own syntax."""
    return IMAGE_NAME.sub(lambda m: spec["image_name"].format(n=int(m.group(1))), prompt)


def _qwen_references(graph: dict, params: dict, images: dict, files: dict, latents: dict) -> None:
    """Qwen-Image-2.1's subject images: each loaded into TextEncodeQwenImage21's image_N input, with the VAE that
    turns them into the latents spliced into the sequence."""
    graph["5"]["inputs"]["vae"] = ["4", 0]
    for index, name in sorted(images.items()):
        graph["ref%d" % index] = {"class_type": "LoadImage", "inputs": {"image": name}}
        graph["5"]["inputs"]["images.image_%d" % (index + 1)] = ["ref%d" % index, 0]


def _klein_references(graph: dict, params: dict, images: dict, files: dict, latents: dict) -> None:
    """FLUX.2 klein's subject images, as in ComfyUI's template image_flux2_klein_image_edit_4b_distilled: each one brought
    to 1 megapixel, encoded by the VAE and added to the prompt's conditioning (ReferenceLatent) in slot order, which makes
    it image 1, image 2, ... for the model. Scaled with Lanczos, as Black Forest Labs' own code does (flux2/sampling.py),
    where the template takes the nearest pixel."""
    conditioning = ["4", 0]
    for index, name in sorted(images.items()):
        node = "ref%d" % index
        graph[node + "load"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        graph[node + "size"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {
            "image": [node + "load", 0], "upscale_method": "lanczos", "megapixels": 1.0, "resolution_steps": 1}}
        graph[node + "encode"] = {"class_type": "VAEEncode", "inputs": {"pixels": [node + "size", 0], "vae": ["3", 0]}}
        graph[node] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": conditioning,
                                                                   "latent": [node + "encode", 0]}}
        conditioning = [node, 0]
    graph["9"]["inputs"]["conditioning"] = conditioning


def public_params(params: dict) -> dict:
    """A request's settings as the job view and the history keep them: each reference image as its type and size."""
    out = dict(params)
    if out.get("reference_images"):
        out["reference_images"] = [None if value is None else dict(zip(("mime", "bytes"), (
            decode_image(value)[0], len(decode_image(value)[1])))) for value in out["reference_images"]]
    return out


def _ltx_stages(graph: dict, params: dict, model: list, guide) -> None:
    """Both stages of the LTX-2.5 graph with guides: per stage, guide(stage, width, height, positive, negative, latent)
    appends its guides at the stage's size and returns the new (positive, negative, latent); the stage's guider
    samples `model`, and the guides are cropped off the latent after the stage (LTXVCropGuides), as in ComfyUI's
    LTX-2.5 templates."""
    stages = (("a", params["width"] // 2, params["height"] // 2, ["9", 0], "16", "17", "11"),
              ("b", params["width"], params["height"], ["18", 0], "22", "23", "19"))
    positive, negative = ["8", 0], ["8", 1]
    for stage, width, height, latent, sampler, separate, concat in stages:
        positive, negative, latent = guide(stage, width, height, positive, negative, latent)
        graph[concat]["inputs"]["video_latent"] = latent
        graph["guider" + stage] = {"class_type": "LTXVDualCFGGuider", "inputs": {
            "model": model, "positive": positive, "negative": negative, "video_cfg": 1.0, "audio_cfg": 1.0}}
        graph[sampler]["inputs"]["guider"] = ["guider" + stage, 0]
        graph["crop" + stage] = {"class_type": "LTXVCropGuides", "inputs": {
            "positive": positive, "negative": negative, "latent": [separate, 0]}}
        positive, negative = ["crop" + stage, 0], ["crop" + stage, 1]
    graph["18"]["inputs"]["samples"] = ["cropa", 2]
    graph["24"]["inputs"]["samples"] = ["cropb", 2]


def _frame_guides(graph: dict, params: dict, images: dict, slots: list):
    """guide() for _ltx_stages that adds LTX-2.5's reference frames: each image a guide frame (LTXVAddGuide) at frame
    0 (first), the last frame (last) or the latent frame nearest to fraction F (keyframe:F), resized to the stage's
    size, as in ComfyUI's LTX-2.5 first-and-last-frame template. `images` maps a slot index to the file name ComfyUI
    holds."""
    frames = params["frames"]
    strengths = {"a": 0.7, "b": 1.0}

    def guide(stage, width, height, positive, negative, latent):
        for index, name in sorted(images.items()):
            role = slots[index]
            frame = 0 if role == "first" else -1 if role == "last" else \
                round(float(role.split(":")[1]) * (frames - 1) / 8) * 8
            node = "ref%s%d" % (stage, index)
            graph[node + "load"] = {"class_type": "LoadImage", "inputs": {"image": name}}
            graph[node + "size"] = {"class_type": "ImageScale", "inputs": {
                "image": [node + "load", 0], "upscale_method": "lanczos", "width": width, "height": height,
                "crop": "center"}}
            graph[node + "prep"] = {"class_type": "LTXVPreprocess", "inputs": {"image": [node + "size", 0],
                                                                                 "img_compression": 18}}
            graph[node] = {"class_type": "LTXVAddGuide", "inputs": {
                "positive": positive, "negative": negative, "vae": ["3", 0], "latent": latent,
                "image": [node + "prep", 0], "frame_idx": frame, "strength": strengths[stage]}}
            positive, negative, latent = [node, 0], [node, 1], [node, 2]
        return positive, negative, latent

    return guide


# each subject a still clip of 25 frames (4 latent frames), the shorter of the two the MSR guide node offers (25 or 33,
# 33 its default): the same look by eye, stage b 18 % faster per step with two subjects (docs/amd-rdna3.md)
MSR_REFERENCE_FRAMES = 25
MSR_SLOT_PREFIX = "diffusion_model.reference_slot_embedding."


def _subject_guides(graph: dict, images: dict, files: dict, latents: dict):
    """guide() for _ltx_stages that adds LTX-2.5's subject images through LiconStudio's Multiple Subject Reference
    LoRA V2, with ComfyUI's own nodes in place of the LoRA's guide node (ComfyUI-LTX2.5-MSR, read, not installed;
    docs/multi-engine.md); the LoRA goes on the model ("lora"). Per subject k, on both stages: the image fitted on white
    to the stage's size, repeated as a still clip (MSR_REFERENCE_FRAMES), VAE-encoded, plus the LoRA's slot embedding
    for slot k (a [1, 128, 1, 1, 1] latent from msr_slot_latent, which LatentAdd spreads over the clip), appended as a
    clean guide with strength 1 (LTXVAddLatentGuide) at latent frame 0 moved by -(N - k) pixel frames for slot k of N
    (`frame_offset`, firemine's ComfyUI-0004 patch): the time positions the LoRA was trained with, as its node sets
    them. `latents` maps a slot index to the .latent file name ComfyUI holds."""
    graph["lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
        "model": ["1", 0], "lora_name": os.path.basename(files["subject_lora"]), "strength_model": 1.0}}
    for index, name in sorted(images.items()):
        graph["subject%d" % index] = {"class_type": "LoadImage", "inputs": {"image": name}}
        graph["slot%d" % index] = {"class_type": "LoadLatent", "inputs": {"latent": latents[index]}}

    def guide(stage, width, height, positive, negative, latent):
        for index in sorted(images):
            node = "subject%s%d" % (stage, index)
            graph[node + "fit"] = {"class_type": "ResizeAndPadImage", "inputs": {
                "image": ["subject%d" % index, 0], "target_width": width, "target_height": height,
                "padding_color": "white", "interpolation": "bilinear"}}
            graph[node + "clip"] = {"class_type": "RepeatImageBatch", "inputs": {
                "image": [node + "fit", 0], "amount": MSR_REFERENCE_FRAMES}}
            graph[node + "encode"] = {"class_type": "VAEEncode", "inputs": {"pixels": [node + "clip", 0],
                                                                            "vae": ["3", 0]}}
            graph[node + "slot"] = {"class_type": "LatentAdd", "inputs": {"samples1": [node + "encode", 0],
                                                                          "samples2": ["slot%d" % index, 0]}}
            graph[node] = {"class_type": "LTXVAddLatentGuide", "inputs": {
                "positive": positive, "negative": negative, "vae": ["3", 0], "latent": latent,
                "guiding_latent": [node + "slot", 0], "latent_idx": 0, "strength": 1.0,
                "frame_offset": -(len(images) - sorted(images).index(index))}}
            positive, negative, latent = [node, 0], [node, 1], [node, 2]
        return positive, negative, latent

    return guide


def _ltx_references(graph: dict, params: dict, images: dict, files: dict, latents: dict) -> None:
    """LTX-2.5's reference images on both stages: subjects (_subject_guides, on the model with the subject LoRA) or
    frames (_frame_guides), never both (check_params: a start frame with subjects cut away from the frame after it)."""
    slots = reference_slots("ltx25", files)
    if any(slots[index] == "subject" for index in images):
        _ltx_stages(graph, params, ["lora", 0], _subject_guides(graph, images, files, latents))
    else:
        _ltx_stages(graph, params, ["1", 0], _frame_guides(graph, params, images, slots))


def _floats(raw: bytes, dtype: str) -> list:
    """A safetensors tensor's bytes as Python floats (little-endian F32, F16 or BF16)."""
    if dtype == "F32":
        return list(struct.unpack("<%df" % (len(raw) // 4), raw))
    if dtype == "F16":
        return list(struct.unpack("<%de" % (len(raw) // 2), raw))
    if dtype == "BF16":  # the upper half of a float32
        halves = struct.unpack("<%dH" % (len(raw) // 2), raw)
        return list(struct.unpack("<%df" % len(halves), struct.pack("<%dI" % len(halves), *(h << 16 for h in halves))))
    raise ValueError("unsupported tensor type %s" % dtype)


def _silu(x: float) -> float:
    return x / (1.0 + math.exp(-x)) if x >= 0 else x * math.exp(x) / (1.0 + math.exp(x))


def msr_slot_latent(lora_path: str, slot: int) -> bytes:
    """The MSR LoRA's slot embedding for slot `slot` (1 to 5) as a ComfyUI .latent file: the arithmetic of the LoRA's
    guide node (features [s, sin(s f), cos(s f)] with s = slot / 16 and the 16 learned frequencies f, then Linear(33,
    256), SiLU, Linear(256, 128)), in double precision, stored as float32 [1, 128, 1, 1, 1] beside the marker that
    tells LoadLatent to keep the values as they are."""
    names = ("frequencies", "net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias")
    with open(lora_path, "rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        if size > MAX_SAFETENSORS_HEADER:
            raise ValueError("%s: implausible safetensors header of %d bytes" % (lora_path, size))
        header = json.loads(stream.read(size).decode("utf-8"))
        state = {}
        for name in names:
            entry = header[MSR_SLOT_PREFIX + name]
            start, end = entry["data_offsets"]
            stream.seek(8 + size + start)
            state[name] = _floats(stream.read(end - start), entry["dtype"])
    s = slot / 16.0
    features = [s] + [math.sin(s * f) for f in state["frequencies"]] + [math.cos(s * f) for f in state["frequencies"]]
    w0, w2 = state["net.0.weight"], state["net.2.weight"]
    hidden = [_silu(bias + math.fsum(w * f for w, f in zip(w0[i * len(features):], features)))
              for i, bias in enumerate(state["net.0.bias"])]
    out = [bias + math.fsum(w * h for w, h in zip(w2[o * len(hidden):], hidden))
           for o, bias in enumerate(state["net.2.bias"])]
    data = struct.pack("<%df" % len(out), *out)
    head = json.dumps({"latent_tensor": {"dtype": "F32", "shape": [1, len(out), 1, 1, 1],
                                         "data_offsets": [0, len(data)]},
                       "latent_format_version_0": {"dtype": "F32", "shape": [0],
                                                   "data_offsets": [len(data), len(data)]}}).encode()
    head += b" " * (-len(head) % 8)
    return struct.pack("<Q", len(head)) + head + data


def reference_latents(family: str, files: dict, params: dict) -> dict:
    """{slot index: .latent file bytes} a request's workflow loads beside its images: with the family's `slot_latents`
    companion (LTX-2.5's subject LoRA), subject k carries that LoRA's slot embedding k (msr_slot_latent); {}
    otherwise."""
    role = FAMILIES[family].get("slot_latents")
    if not role or not files.get(role):
        return {}
    slots = reference_slots(family, files)
    return {index: msr_slot_latent(files[role], index + 1)
            for index, value in enumerate(params.get("reference_images") or [])
            if value is not None and slots[index] == "subject"}


def job_loras(family: str, files: dict, params: dict) -> list:
    """The LoRA files a request's workflow loads, as sorted paths: the companions its filled reference slots need
    (`reference_files`). The ComfyUI engine is restarted when this set differs from the one it last ran
    (mediajobs)."""
    needs = FAMILIES[family].get("reference_files") or {}
    slots = reference_slots(family, files)
    used = {needs[slots[index]] for index, value in enumerate(params.get("reference_images") or [])
            if value is not None and slots[index] in needs}
    return sorted(files[role] for role in used)


def load_workflow(family: str) -> dict:
    with open(os.path.join(WORKFLOW_DIR, FAMILIES[family]["workflow"]), encoding="utf-8") as stream:
        return json.load(stream)


def build_workflow(family: str, files: dict, params: dict, prefix: str, images=None, latents=None) -> dict:
    """ComfyUI: the API-format graph for one request, the family's workflow with the file names, the settings (a seed
    must be chosen by now), the output name prefix, the reference images ComfyUI holds ({slot index: file name}) and,
    for LTX-2.5's subjects, their slot embeddings ({slot index: .latent file name})."""
    spec = FAMILIES[family]
    graph = load_workflow(family)
    for role, (node, field) in spec["files"].items():
        graph[node]["inputs"][field] = os.path.basename(files[role])
    for name, targets in spec["bindings"].items():
        for node, field, *divisor in targets if isinstance(targets, list) else [targets]:
            graph[node]["inputs"][field] = params[name] // divisor[0] if divisor else params[name]
    for name, targets in (spec.get("optional_inputs") or {}).items():
        if not params[name]:
            for node, field in targets:
                del graph[node]["inputs"][field]
    for node in graph.values():
        if "filename_prefix" in node["inputs"]:
            node["inputs"]["filename_prefix"] = prefix
    if images:
        REFERENCE_BUILDERS[family](graph, params, images, files, latents or {})
    return graph


# the ComfyUI families with reference slots: how each one's workflow takes the images
REFERENCE_BUILDERS = {"flux2_klein_4b": _klein_references, "ltx25": _ltx_references, "qwen_image21": _qwen_references}


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        out[key] = _merge(out.get(key) or {}, value) if isinstance(value, dict) else value
    return out


def build_sdcpp_request(family: str, params: dict) -> dict:
    """sd-server: the body of POST /sdcpp/v1/vid_gen for one request (a seed must be chosen by now). WebM is the
    container sd-server writes with the audio track. `reference_images` holds a data URL or None per slot of the
    family's `references`: role "first" goes as init_image, "last" as end_image (sd-server scales such a still to
    the clip's size), "subject" into ref_images in slot order (Ref2VA); sd-server drops the data URL's prefix."""
    spec = FAMILIES[family]
    body = {"prompt": params["prompt"], "negative_prompt": params.get("negative") or "", "width": params["width"],
            "height": params["height"], "seed": params["seed"], "video_frames": params["frames"],
            "fps": int(spec["fps"]), "sample_params": {"sample_steps": params["steps"]},
            "output_format": "webm", "preview": "none"}
    if params.get("hires_width"):
        body["hires"] = {**HIRES, "target_width": params["hires_width"], "target_height": params["hires_height"]}
    if spec.get("sigmas"):
        body["sample_params"]["custom_sigmas"] = spec["sigmas"][params["steps"]]
    for role, image in zip(spec.get("references") or (), params.get("reference_images") or []):
        if not image:
            continue
        if role == "subject":
            body.setdefault("ref_images", []).append(image)
        else:
            body[SDCPP_KEYFRAME_FIELDS[role]] = image
    return _merge(body, spec.get("request") or {})
