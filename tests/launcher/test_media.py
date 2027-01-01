"""Image and video models: classification from the files, the matrix's comfyui and sdcpp rows, the adapters, the
workflows and requests, the jobs against a fake ComfyUI (HTTP and WebSocket) and a fake sd-server (job API), and the
launcher's API for them. No GPU, no torch."""
import base64
import contextlib
import copy
import errno
import hashlib
import http.client
import importlib.util
import io
import itertools
import json
import math
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from firemine import benchdb, classify, config, gguf, httpd, matrix, media, mediajobs, registry, supervisor
from firemine.engines.comfyui import ComfyuiAdapter, process_start, tuning_flag_text
from firemine.engines.sdcpp import SdcppAdapter

from . import fake_comfyui, fake_sdcpp, fixtures, helpers, ports

DIFF = media.DIFFUSION_PREFIX
LLAMA = (*fixtures.PINNED_LLAMA, *fixtures.NEXT_LLAMA, *fixtures.WRITTEN_LLAMA)  # the llama.cpp engines


def write_safetensors(path: str, shapes: dict) -> str:
    """A safetensors file whose header names these tensors with these shapes (two bytes of data each)."""
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, shape in shapes.items():
        header[name] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [offset, offset + 2]}
        offset += 2
    raw = json.dumps(header).encode()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as stream:
        stream.write(struct.pack("<Q", len(raw)) + raw + b"\0" * offset)
    return path


def bf16(value: float) -> bytes:
    """A float as BF16 (exact for the values the tests use)."""
    return struct.pack("<I", struct.unpack("<I", struct.pack("<f", value))[0])[2:]


def add_subject_lora(directory: str, name: str = "LTX-2.5-Licon-MSR-V2.safetensors", slots: bool = True) -> str:
    """An MSR-shaped LoRA in <directory>/loras: one LoRA pair (a stub) and, with `slots`, a slot embedding whose
    output is known: frequencies 0, so the features are [s, 0 x 16, 1 x 16]; hidden unit i < 128 is silu(s + 0.5)
    and the others silu(0.5); output o is hidden unit o plus o / 128. All BF16."""
    header, data = {"__metadata__": {"reference_token_order": "prepend"}}, b""

    def put(tensor, shape, values):
        nonlocal data
        raw = b"".join(bf16(v) for v in values)
        header[tensor] = {"dtype": "BF16", "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw

    put("diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight", [128, 4096], [0.0])  # header only
    if slots:
        prefix = "diffusion_model.reference_slot_embedding."
        put(prefix + "frequencies", [16], [0.0] * 16)
        put(prefix + "net.0.weight", [256, 33], [1.0 if i < 128 and j == 0 else 0.0 for i in range(256) for j in range(33)])
        put(prefix + "net.0.bias", [256], [0.5] * 256)
        put(prefix + "net.2.weight", [128, 256], [1.0 if j == o else 0.0 for o in range(128) for j in range(256)])
        put(prefix + "net.2.bias", [128], [o / 128 for o in range(128)])
    raw = json.dumps(header).encode()
    path = os.path.join(directory, "loras", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as stream:
        stream.write(struct.pack("<Q", len(raw)) + raw + data)
    return path


def silu(x: float) -> float:
    return x / (1.0 + math.exp(-x))


def write_vae(path: str, channels: int) -> str:
    """A ComfyUI-style VAE: conv2.weight with `channels` outputs (the latent width)."""
    return write_safetensors(path, {"conv2.weight": (channels, channels, 1, 1, 1)})


def text_encoder(path: str, arch: str, width: int = 4096) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return fixtures.write_gguf(path, {"general.architecture": arch, "%s.embedding_length" % arch: width},
                               [("token_embd.weight", (width, 1000), "Q8_0")])


def qwen_image_set(directory: str, vae: bool = True) -> str:
    """Qwen-Image-2.1 as stable-diffusion.cpp writes it (no metadata, prefixed tensors) with its companions."""
    os.makedirs(directory, exist_ok=True)
    path = fixtures.write_gguf(os.path.join(directory, "qwen-image-2.1-Q8_0.gguf"), {}, [
        (DIFF + "txt_in.text_norm.weight", (4096,), "F32"), (DIFF + "modulation.1.weight", (4096, 16384), "Q8_0"),
        (DIFF + "transformer_blocks.0.attn.norm_q.weight", (128,), "F32"),
        (DIFF + "img_in.weight", (64, 4096), "BF16"), (DIFF + "proj_out.weight", (4096, 64), "Q8_0")])
    text_encoder(os.path.join(directory, "text_encoders", "Qwen3-VL-8B-Q8_0.gguf"), "qwen3vl")
    fixtures.write_gguf(os.path.join(directory, "text_encoders", "mmproj-Qwen3-VL-8B-BF16.gguf"),
                        {"general.architecture": "clip", "clip.projector_type": "qwen3vl_merger"},
                        [("v.blk.0.attn_qkv.weight", (1152, 3456), "BF16")])
    if vae:
        write_vae(os.path.join(directory, "vae", "qwen_image_2.1_vae.safetensors"), 64)
    return path


def wan_set(directory: str) -> str:
    """Wan2.2 TI2V-5B as QuantStack writes it: architecture "wan", a 5-dimensional patch embedding."""
    os.makedirs(directory, exist_ok=True)
    path = fixtures.write_gguf(os.path.join(directory, "Wan2.2-TI2V-5B-Q8_0.gguf"), {"general.architecture": "wan"}, [
        ("patch_embedding.weight", (2, 2, 1, 48, 3072), "F32"), ("text_embedding.0.weight", (4096, 3072), "F16"),
        ("blocks.0.self_attn.norm_q.weight", (3072,), "F16"), ("head.modulation", (3072, 2, 1), "F32")])
    text_encoder(os.path.join(directory, "text_encoders", "umt5-xxl-encoder-Q8_0.gguf"), "t5encoder")
    write_vae(os.path.join(directory, "vae", "Wan2.2_VAE.safetensors"), 48)
    return path


# MiniMax-H3's video VAEs: the original (36 `decoder.transformer_blocks`), the one firemine uses, and the distilled
# Sol-H3 (24 `decoder.blocks`); both have the register tokens and the 48-channel encoder
SOL_VAE = {"decoder.register_tokens": (1, 4, 2048), "decoder.blocks.0.scale1": (2048,),
           "encoder.conv_out.weight": (48, 1024, 3, 3, 3)}
ORIGINAL_H3_VAE = {"decoder.register_tokens": (1, 4, 2048), "decoder.transformer_blocks.0.scale1": (2048,),
                   "encoder.conv_out.weight": (48, 1024, 3, 3, 3)}


def h3_set(directory: str, audio: bool = True) -> str:
    """MiniMax-H3 as unsloth's stable-diffusion.cpp GGUFs are: no metadata, an audio patch projection, blocks 5376
    wide; a 50-layer Qwen3-VL-32B text encoder with its vision tower; the original video VAE and an audio VAE."""
    os.makedirs(directory, exist_ok=True)
    path = fixtures.write_gguf(os.path.join(directory, "minimax_h3_fl2va_pruned-Q4_K.gguf"), {}, [
        ("audio_patch_proj.weight", (32, 5376), "F32"), ("blocks.0.attn.qkv_proj.weight", (5376, 21504), "Q4_K"),
        ("blocks.0.adaln_proj.linear.weight", (8, 96768), "F16")])
    os.makedirs(os.path.join(directory, "text_encoders"))
    fixtures.write_gguf(os.path.join(directory, "text_encoders", "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"), {}, [
        ("model.embed_tokens.weight", (5120, 1000), "Q4_K"), ("model.layers.49.self_attn.q_proj.weight", (5120, 8192), "Q4_K"),
        ("visual.deepstack_merger_list.0.linear_fc1.weight", (4608, 4608), "F16")])
    write_safetensors(os.path.join(directory, "vae", "minimax_h3_video_vae_fp16.safetensors"), ORIGINAL_H3_VAE)
    if audio:
        write_safetensors(os.path.join(directory, "vae", "minimax_h3_audio_vae_fp32.safetensors"),
                          {"dec_in_proj.weight": (2048, 32, 1)})
    return path


def add_hyperflow(directory: str, quant: str = "Q8_0") -> str:
    """HyperFlow H3 Flash's denoiser beside MiniMax-H3's (they share the text encoder and the VAEs): 47 blocks 5376
    wide, the endpoint time embedder and the gate of its two-time conditioning. A mixed file keeps its MLPs' fc2 in
    Q6_K beside Q4_K matrices that hold more bytes."""
    blocks = ([("blocks.0.attn.qkv_proj.weight", (5376, 21504), "Q4_K"), ("blocks.0.mlp.fc2.weight", (14336, 5376), "Q6_K")]
              if quant == "mixed" else [("blocks.0.attn.qkv_proj.weight", (5376, 21504), quant),
                                        ("blocks.0.mlp.fc2.weight", (14336, 5376), quant)])
    return fixtures.write_gguf(os.path.join(directory, "minimax_h3_fl2va_hyperflow_flash_14b-%s.gguf" % quant), {}, [
        ("audio_patch_proj.weight", (32, 5376), "F32"), *blocks,
        ("blocks.0.adaln_proj.linear.weight", (16, 96768), "F16"), ("endpoint_time_embedder.proj_in.weight", (256, 5376), "F16"),
        ("hyperflow_gate", (1,), "F32"), ("hyperflow_sigmas", (7,), "F32")])


def ltx_set(directory: str, keyframes: bool = True) -> str:
    """LTX-2.5 as unsloth's GGUF is (architecture "ltxv", the keyframe position embedding LTX-2.3 lacks) with the
    Gemma4 text encoder scripts/gguf-text-encoder.py makes, the video and audio VAEs and the x2 latent upscaler."""
    os.makedirs(directory, exist_ok=True)
    tensors = [("audio_adaln_single.linear.weight", (2048, 18432), "BF16"),
               ("adaln_single.emb.timestep_embedder.linear_1.bias", (4096,), "F32"),
               ("video_embeddings_connector.learnable_registers", (4096, 128), "F32"),
               ("patchify_proj.weight", (128, 4096), "BF16")]
    if keyframes:
        tensors.append(("keyframes_abs_pos_embedding", (4096, 1), "F32"))
    path = fixtures.write_gguf(os.path.join(directory, "ltx-2.5-22b-distilled-Q8_0.gguf"),
                               {"general.architecture": "ltxv"}, tensors)
    os.makedirs(os.path.join(directory, "text_encoders"))
    fixtures.write_gguf(os.path.join(directory, "text_encoders", "gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf"),
                        {"general.architecture": "gemma4"}, [
        ("tokenizer_json", (64,), "I8"),
        ("text_embedding_projection.video_aggregate_embed.weight", (188160, 4096), "Q8_0"),
        ("text_embedding_projection.audio_aggregate_embed.weight", (188160, 2048), "Q8_0")])
    write_safetensors(os.path.join(directory, "vae", "ltx-2.5-video-vae-bf16.safetensors"), {
        "encoder.conv_in.conv.weight": (128, 48, 3, 3, 3), "encoder.conv_out.conv.weight": (129, 1024, 3, 3, 3),
        "per_channel_statistics.mean-of-means": (128,)})
    write_safetensors(os.path.join(directory, "vae", "ltx-2.5-audio-vae-bf16.safetensors"), {
        "audio_vae.decoder.conv_in.conv.weight": (512, 8, 3, 3), "vocoder.vocoder.conv_pre.weight": (1536, 128, 7)})
    upscaler = os.path.join(directory, "latent_upscale_models", "ltx-2.5-latent-spatial-upscaler-x2.safetensors")
    write_safetensors(upscaler, {"initial_conv.weight": (1024, 128, 3, 3, 3), "upsampler.0.weight": (4096, 1024, 3, 3)})
    return path


# FLUX.2's VAE: 32 latent channels, folded 2x2 into 128 that a batch norm scales (`bn`); FLUX.1's has 16 and no batch norm
FLUX2_VAE = {"bn.running_mean": (128,), "encoder.conv_out.weight": (64, 512, 3, 3), "decoder.conv_in.weight": (512, 32, 3, 3)}
FLUX1_VAE = {"encoder.conv_out.weight": (32, 512, 3, 3), "decoder.conv_in.weight": (512, 16, 3, 3)}


def klein_set(directory: str, text: int = 7680) -> str:
    """FLUX.2 klein 4B as unsloth's GGUF is: architecture "flux", FLUX.2's modulation shared by the blocks, `txt_in` that
    reads three layers of its encoder side by side (3 x 2560, Qwen3-4B; the 9B 3 x 4096), the norm scales in F32; with
    the encoder and the VAE. The fixture's scales are zeros: a test that wants the family patches its fingerprint
    (klein_fingerprint)."""
    os.makedirs(directory, exist_ok=True)
    path = fixtures.write_gguf(os.path.join(directory, "flux-2-klein-4b-Q8_0.gguf"), {"general.architecture": "flux"}, [
        ("double_stream_modulation_img.lin.weight", (3072, 18432), "BF16"), ("img_in.weight", (128, 3072), "BF16"),
        ("txt_in.weight", (text, 3072), "BF16"), ("double_blocks.0.img_attn.norm.key_norm.scale", (128,), "F32"),
        ("double_blocks.0.img_attn.qkv.weight", (3072, 9216), "Q8_0")])
    text_encoder(os.path.join(directory, "text_encoders", "Qwen3-4B-Q8_0.gguf"), "qwen3", 2560)
    write_safetensors(os.path.join(directory, "vae", "flux2-vae.safetensors"), FLUX2_VAE)
    return path


def klein_fingerprint():
    """A patch of FAMILIES under which the zeros of klein_set are the distilled model's fingerprint tensor."""
    name = media.FAMILIES["flux2_klein_4b"]["fingerprint"][0]
    return mock.patch.dict(media.FAMILIES["flux2_klein_4b"],
                           {"fingerprint": (name, hashlib.sha256(bytes(128 * 4)).hexdigest())})


def fake_sdcpp_server(directory: str) -> str:
    """An sd-server for the adapter: an executable that runs the fake with the arguments it is given."""
    path = os.path.join(directory, "sd-server")
    with open(path, "w") as stream:
        stream.write("#!%s\nimport runpy, sys\nsys.argv[0] = %r\nrunpy.run_path(%r, run_name='__main__')\n"
                     % (sys.executable, fake_sdcpp.__file__, fake_sdcpp.__file__))
    os.chmod(path, 0o755)
    return path


def fake_comfyui_root(directory: str) -> str:
    """A ComfyUI checkout for the adapter: main.py runs the fake, custom_nodes/ComfyUI-GGUF exists."""
    root = os.path.join(directory, "comfyui")
    os.makedirs(os.path.join(root, "custom_nodes", "ComfyUI-GGUF"))
    with open(os.path.join(root, "main.py"), "w") as stream:
        stream.write("import runpy, sys\nsys.argv[0] = %r\nrunpy.run_path(%r, run_name='__main__')\n"
                     % (fake_comfyui.__file__, fake_comfyui.__file__))
    return root


def fake_torch_venv(directory: str, version: str = "2.14.1+rocm7.2", hip: str = "7.2.53211") -> str:
    """ComfyUI's Python environment as the adapter reads it: <venv>/bin/python and torch/version.py, as the ROCm wheel
    writes it. Returns the interpreter's path."""
    venv = os.path.join(directory, "venv")
    torch_dir = os.path.join(venv, "lib", "python3.12", "site-packages", "torch")
    os.makedirs(torch_dir, exist_ok=True)
    os.makedirs(os.path.join(venv, "bin"), exist_ok=True)
    with open(os.path.join(torch_dir, "version.py"), "w") as stream:
        stream.write("from typing import Optional\n\n__version__ = '%s'\ndebug = False\ncuda: Optional[str] = None\n"
                     "git_version = '5c4886908584029761b579af026dcfb627c84070'\nhip: Optional[str] = '%s'\n" % (version, hip))
    python = os.path.join(venv, "bin", "python")
    open(python, "w").close()
    return python


def write_tunableop_table(path: str, pt: str = "2.14.1", hip: str = "702", gfx: str = "gfx1100", rows: int = 2) -> str:
    """A TunableOp table as PyTorch 2.14.1 writes it: its validator lines, then one line per tuned shape."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as stream:
        stream.write("Validator,PT_VERSION,%s\nValidator,HIP_VERSION,%s\nValidator,HIPBLASLT_VERSION,100202-dabb6df2b9\n"
                     "Validator,GCN_ARCH_NAME,%s\nValidator,ROCBLAS_VERSION,5.2.0.dabb6df2b9\n" % (pt, hip, gfx))
        for n in range(rows):
            stream.write("GemmTunableOp_BFloat16_TN,tn_4096_%d_4096_ld_4096_4096_4096,Gemm_Rocblas_-1140856033,0.119\n" % (35 + n))
    return path


class ClassifyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_qwen_image_is_found_by_its_tensors(self):
        d = classify.classify(qwen_image_set(self.dir))
        self.assertEqual(d["arch"], "qwen_image21")
        self.assertEqual((d["media"]["kind"], d["media"]["family"], d["media"]["problems"]), ("image", "qwen_image21", []))
        self.assertTrue(d["media"]["files"]["text_encoder"]["path"].endswith("text_encoders/Qwen3-VL-8B-Q8_0.gguf"))
        self.assertTrue(d["media"]["files"]["vae"]["path"].endswith("vae/qwen_image_2.1_vae.safetensors"))
        self.assertEqual((d["media"]["engine"], d["media"]["audio"]), ("comfyui", False))

    def test_minimax_h3_and_its_four_files(self):
        d = classify.classify(h3_set(self.dir))
        info = d["media"]
        self.assertEqual((d["arch"], info["family"], info["engine"], info["kind"], info["audio"]),
                         ("minimax_h3", "minimax_h3", "sdcpp", "video", True))
        self.assertEqual({role: os.path.basename(f["path"]) for role, f in info["files"].items()},
                         {"text_encoder": "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
                          "vae": "minimax_h3_video_vae_fp16.safetensors", "audio_vae": "minimax_h3_audio_vae_fp32.safetensors"})
        self.assertEqual(info["problems"], [])

    def test_hyperflow_beside_minimax_h3_shares_its_companions(self):
        base = h3_set(self.dir)
        flash = add_hyperflow(self.dir)
        h3, hyper = classify.classify(base)["media"], classify.classify(flash)["media"]
        self.assertEqual((h3["family"], hyper["family"], hyper["engine"], hyper["audio"]),
                         ("minimax_h3", "hyperflow_h3_flash", "sdcpp", True))
        self.assertEqual(hyper["problems"], [])
        self.assertEqual(hyper["files"], h3["files"])  # the same three companions, each found once

    def test_the_recommended_quantization_is_read_from_the_blocks(self):
        base = h3_set(self.dir)
        mixed, q8 = classify.classify(add_hyperflow(self.dir, "mixed"))["media"], classify.classify(add_hyperflow(self.dir))["media"]
        self.assertEqual((mixed["weights"], mixed["recommended"]), ("Q4_K", False))  # Q4_K holds most bytes
        self.assertEqual((q8["weights"], q8["recommended"]), ("Q8_0", True))
        self.assertEqual(q8["problems"], [])  # two HyperFlow denoisers side by side share the companions
        h3 = classify.classify(base)["media"]
        self.assertEqual(h3["weights"], "Q4_K")
        self.assertNotIn("recommended", h3)  # MiniMax-H3 names no quantization

    def test_the_distilled_sol_vae_beside_the_original_is_not_a_second_video_vae(self):
        base = h3_set(self.dir)
        write_safetensors(os.path.join(self.dir, "vae", "minimax_h3_sol_vae_fp16.safetensors"), SOL_VAE)
        info = classify.classify(base)["media"]
        self.assertEqual(info["problems"], [])
        self.assertTrue(info["files"]["vae"]["path"].endswith("minimax_h3_video_vae_fp16.safetensors"))
        os.remove(os.path.join(self.dir, "vae", "minimax_h3_video_vae_fp16.safetensors"))  # Sol alone
        problems = classify.classify(base)["media"]["problems"]
        self.assertEqual([p["code"] for p in problems], ["vae_missing"])

    def test_the_audio_vae_is_told_from_the_video_vae_by_its_tensors(self):
        info = classify.classify(h3_set(self.dir, audio=False))["media"]
        self.assertEqual([p["code"] for p in info["problems"]], ["audio_vae_missing"])
        self.assertIsNone(info["files"]["audio_vae"])
        self.assertTrue(info["files"]["vae"]["path"].endswith("minimax_h3_video_vae_fp16.safetensors"))

    def test_ltx25_and_its_five_files(self):
        d = classify.classify(ltx_set(self.dir))
        info = d["media"]
        self.assertEqual((d["arch"], info["family"], info["engine"], info["kind"], info["audio"]),
                         ("ltxv", "ltx25", "comfyui", "video", True))
        self.assertEqual({role: f and os.path.basename(f["path"]) for role, f in info["files"].items()},
                         {"text_encoder": "gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf",
                          "vae": "ltx-2.5-video-vae-bf16.safetensors",
                          "audio_vae": "ltx-2.5-audio-vae-bf16.safetensors",
                          "upscaler": "ltx-2.5-latent-spatial-upscaler-x2.safetensors",
                          "subject_lora": None})
        self.assertEqual(info["problems"], [])  # the subject LoRA is optional

    def test_ltx25_subject_lora_by_its_header(self):
        path = ltx_set(self.dir)
        add_subject_lora(self.dir, "ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors", slots=False)  # no slot embedding
        self.assertIsNone(classify.classify(path)["media"]["files"]["subject_lora"])
        add_subject_lora(self.dir)
        info = classify.classify(path)["media"]
        self.assertEqual(os.path.basename(info["files"]["subject_lora"]["path"]), "LTX-2.5-Licon-MSR-V2.safetensors")
        self.assertEqual(info["problems"], [])
        add_subject_lora(self.dir, "copy.safetensors")  # two that fit: refused, not picked by name
        self.assertEqual([p["code"] for p in classify.classify(path)["media"]["problems"]], ["subject_lora_ambiguous"])

    def test_ltx23_without_the_keyframe_embedding_is_not_ltx25(self):
        self.assertIsNone(media.detect(gguf.open_model(ltx_set(self.dir, keyframes=False))))

    def test_flux2_klein_and_its_files(self):
        with klein_fingerprint():
            d = classify.classify(klein_set(self.dir))
        info = d["media"]
        self.assertEqual((d["arch"], info["family"], info["engine"], info["kind"], info["audio"]),
                         ("flux", "flux2_klein_4b", "comfyui", "image", False))
        self.assertEqual({role: os.path.basename(f["path"]) for role, f in info["files"].items()},
                         {"text_encoder": "Qwen3-4B-Q8_0.gguf", "vae": "flux2-vae.safetensors"})
        self.assertEqual(info["problems"], [])

    def test_only_the_distilled_4b_is_flux2_klein(self):
        path = klein_set(os.path.join(self.dir, "4b"))
        self.assertIsNone(media.detect(gguf.open_model(path)))  # klein-base-4B: the same tensors, other values
        with klein_fingerprint():
            self.assertEqual(media.detect(gguf.open_model(path)), "flux2_klein_4b")
            wide = klein_set(os.path.join(self.dir, "9b"), text=12288)  # klein 9B, whose licence is non-commercial
            self.assertIsNone(media.detect(gguf.open_model(wide)))

    def test_flux2_klein_companions_must_be_its_own(self):
        path = klein_set(self.dir)
        text_encoder(os.path.join(self.dir, "text_encoders", "Qwen3-8B-Q8_0.gguf"), "qwen3", 4096)  # the 9B's encoder
        write_safetensors(os.path.join(self.dir, "vae", "ae.safetensors"), FLUX1_VAE)
        with klein_fingerprint():
            self.assertEqual(classify.classify(path)["media"]["problems"], [])
            for name in ("text_encoders/Qwen3-4B-Q8_0.gguf", "vae/flux2-vae.safetensors"):
                os.remove(os.path.join(self.dir, name))
            self.assertEqual([p["code"] for p in classify.classify(path)["media"]["problems"]],
                             ["text_encoder_missing", "vae_missing"])

    def test_wan_with_a_five_dimensional_tensor(self):
        d = classify.classify(wan_set(self.dir))
        self.assertEqual((d["arch"], d["media"]["kind"], d["media"]["family"]), ("wan", "video", "wan22_ti2v_5b"))
        self.assertEqual(d["media"]["problems"], [])

    def test_companions_must_fit_and_be_unique(self):
        path = qwen_image_set(self.dir, vae=False)
        write_vae(os.path.join(self.dir, "vae", "wan.safetensors"), 48)  # another family's VAE does not fit
        text_encoder(os.path.join(self.dir, "text_encoders", "other.gguf"), "qwen3vl")  # a second one that fits
        text_encoder(os.path.join(self.dir, "text_encoders", "llama.gguf"), "llama")  # one that does not
        problems = classify.classify(path)["media"]["problems"]
        self.assertEqual([p["code"] for p in problems], ["text_encoder_ambiguous", "vae_missing"])
        self.assertIn("Qwen3-VL-8B-Q8_0.gguf, other.gguf", problems[0]["message"])

    def test_a_gguf_without_architecture_that_no_family_knows_is_still_rejected(self):
        path = fixtures.write_gguf(os.path.join(self.dir, "x.gguf"), {}, [("img_in.weight", (16, 64), "F32")])
        with self.assertRaises(classify.Rejection) as caught:
            classify.classify(path)
        self.assertEqual(caught.exception.code, "missing_architecture")

    def test_a_text_encoder_alone_is_a_language_model(self):
        qwen_image_set(self.dir)
        d = classify.classify(os.path.join(self.dir, "text_encoders", "Qwen3-VL-8B-Q8_0.gguf"))
        self.assertIsNone(d["media"])

    def test_the_registry_sees_a_vae_added_later(self):
        path = qwen_image_set(self.dir, vae=False)
        reg = registry.Registry(os.path.join(self.dir, "data"))
        reg.add(classify.classify(path))
        self.assertEqual([p["code"] for p in reg.list()[0]["descriptor"]["media"]["problems"]], ["vae_missing"])
        write_vae(os.path.join(self.dir, "vae", "qwen_image_2.1_vae.safetensors"), 64)
        self.assertEqual(reg.list()[0]["descriptor"]["media"]["problems"], [])

    def test_a_model_registered_before_its_family_was_known_is_read_again(self):
        """The launcher before FLUX.2 klein wrote descriptors of version 19 and found no family in this file: read again only when the file changed, the
        model would stay a language model, whose picture requests are refused (not_a_media_model)."""
        reg = registry.Registry(os.path.join(self.dir, "data"))
        reg.add(classify.classify(klein_set(self.dir)))  # without klein_fingerprint the fixture is no family's, as the model was for that launcher
        self.assertIsNone(reg.list()[0]["descriptor"]["media"])
        with reg._store.update() as data:
            data["models"][0]["descriptor_version"] = 19
        with klein_fingerprint():
            self.assertEqual((reg.list()[0]["descriptor"]["media"] or {}).get("family"), "flux2_klein_4b")


class StagesTest(unittest.TestCase):
    def test_stage_plan_follows_each_engine(self):
        self.assertEqual(media.stage_plan("qwen_image21"), ["load", "encode", "sample", "decode", "save"])
        self.assertIn("audio", media.stage_plan("hyperflow_h3_flash"))  # sd-server makes the sound too
        self.assertIn("audio", media.stage_plan("ltx25"))
        self.assertNotIn("audio", media.stage_plan("wan22_ti2v_5b"))
        self.assertEqual(media.stage_plan("flux2_klein_4b"), ["load", "encode", "sample", "decode", "save"])
        self.assertEqual(media.params_spec("qwen_image21")["stage_plan"], media.stage_plan("qwen_image21"))

    def test_timeline_has_one_entry_per_stage_and_per_sampling_pass(self):
        job = {"created_at": 100.0, "timeline": [{"stage": "start", "t": 0.0}]}
        for now, change in ((101, {"stage": "load"}), (105, {"stage": "encode"}), (106, {"stage": "sample"}),
                            (110, {"stage": "sample", "step": 1, "steps": 8}),
                            (130, {"stage": "sample", "step": 8, "steps": 8}),
                            (131, {"stage": None}),  # a node with no stage between the two passes
                            (132, {"stage": "sample", "step": 1, "steps": 3}),
                            (140, {"stage": "sample", "step": 3, "steps": 3}), (141, {"stage": "decode"})):
            mediajobs.record_stage(job, change, now)
        self.assertEqual(job["timeline"], [
            {"stage": "start", "t": 0.0}, {"stage": "load", "t": 1.0}, {"stage": "encode", "t": 5.0},
            {"stage": "sample", "t": 6.0, "pass": 1, "step": 8, "steps": 8},
            {"stage": "sample", "t": 32.0, "pass": 2, "step": 3, "steps": 3}, {"stage": "decode", "t": 41.0}])

    def test_node_times_follow_comfyuis_messages(self):
        graph = {"1": {"class_type": "UnetLoaderGGUF"}, "2": {"class_type": "CLIPLoaderGGUF"},
                 "7": {"class_type": "KSampler"}, "9": {"class_type": "SaveImage"}}
        times = mediajobs.NodeTimes(graph)
        for now, kind, data in ((0.0, "execution_start", {}), (0.0, "execution_cached", {"nodes": ["2"]}),
                                (0.1, "executing", {"node": "1"}), (2.34, "progress", {"node": "1", "value": 1}),
                                (2.5, "executing", {"node": "7"}), (9.0, "executing", {"node": "9"})):
            times.see(kind, data, now)
        self.assertEqual(times.nodes, [{"node": "2", "class": "CLIPLoaderGGUF", "s": 0.0, "cached": True},
                                       {"node": "1", "class": "UnetLoaderGGUF", "s": 2.4},
                                       {"node": "7", "class": "KSampler", "s": 6.5},
                                       {"node": "9", "class": "SaveImage", "s": None}])  # it runs
        self.assertFalse(times.see("progress", {"node": "9"}, 9.5))
        self.assertTrue(times.see("execution_success", {}, 9.75))
        self.assertEqual(times.nodes[-1]["s"], 0.8)
        times.see("executing", {"node": "x.0.1"}, 10.0)  # a node of an expanded subgraph: not in the workflow
        times.see("execution_error", {}, 10.0)
        self.assertEqual(times.nodes[-1], {"node": "x.0.1", "class": None, "s": 0.0})


class MatrixTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.builds = {"strata": True, **{name: True for name in LLAMA}, "comfyui": True, "sdcpp": True}

    def tearDown(self):
        self.tmp.cleanup()

    def decide(self, descriptor, hardware=None):
        return matrix.evaluate(descriptor, hardware or fixtures.fake_hardware(vram_mib=24560), self.builds)

    def test_the_refusal_of_a_language_engine_names_the_engine_that_runs_the_model(self):
        """It said ComfyUI for every image and video model, under the card of MiniMax-H3 too, which runs on stable-diffusion.cpp."""
        for made, engine in ((qwen_image_set, "comfyui"), (h3_set, "sdcpp")):
            with self.subTest(engine), tempfile.TemporaryDirectory() as directory:
                rows = self.decide(classify.classify(made(directory)))["engines"]
                for name in LLAMA:
                    self.assertRegex(rows[name]["gates"][0]["message"], r": the %s engine runs it$" % engine)

    def test_comfyui_is_the_only_engine_of_an_image_model(self):
        decision = self.decide(classify.classify(qwen_image_set(self.dir)))
        self.assertEqual((decision["choice"], decision["basis"]), ("comfyui", "only-eligible"))
        self.assertFalse(decision["calibration"]["needed"])
        for name in LLAMA:  # an image model has no architecture for any of them
            self.assertEqual([(g["code"], g["ok"]) for g in decision["engines"][name]["gates"]], [("language_model", False)])
        self.assertEqual(decision["engines"]["strata"]["gates"][0]["code"], "architecture")
        self.assertTrue(decision["engines"]["comfyui"]["runnable"])

    def test_flux2_klein_runs_whole_on_comfyui(self):
        with klein_fingerprint():
            decision = self.decide(classify.classify(klein_set(self.dir)))
        self.assertEqual((decision["choice"], decision["basis"]), ("comfyui", "only-eligible"))
        row = decision["engines"]["comfyui"]
        self.assertTrue(all(g["ok"] for g in row["gates"]), row["gates"])
        self.assertEqual(row["warnings"], [])  # no weights read from RAM at every step
        for name in ("llama-vulkan", "llama-hip"):  # "flux" is an architecture's name, not a language model's
            self.assertFalse(decision["engines"][name]["eligible"], name)

    def test_missing_companion_blocks_the_model(self):
        decision = self.decide(classify.classify(qwen_image_set(self.dir, vae=False)))
        self.assertIsNone(decision["choice"])
        failed = [g["code"] for g in decision["engines"]["comfyui"]["gates"] if not g["ok"]]
        self.assertEqual(failed, ["media_files"])

    def test_memory_and_offload(self):
        for made, engine in ((wan_set, "comfyui"), (h3_set, "sdcpp")):
            with self.subTest(engine), tempfile.TemporaryDirectory() as directory:
                d = classify.classify(made(directory))
                d["bytes"]["files"] = 30 << 30  # a denoiser larger than the card
                row = self.decide(d, fixtures.fake_hardware(vram_mib=24560, ram_available_mib=60 * 1024))["engines"][engine]
                self.assertTrue(row["eligible"])
                said = next(w["message"] for w in row["warnings"] if w["code"] == "media_offload")
                self.assertIn("the largest file and the working memory of the %s engine (36.0 GiB) exceed" % engine, said)
                row = self.decide(d, fixtures.fake_hardware(vram_mib=24560, ram_available_mib=10 * 1024))["engines"][engine]
                self.assertEqual([g["code"] for g in row["gates"] if not g["ok"]], ["memory"])

    def test_a_tunableop_table_that_does_not_serve_and_a_tuning_are_warnings(self):
        d = classify.classify(qwen_image_set(self.dir))
        for code in ("tunableop_table", "tunableop_tuning"):  # ComfyuiAdapter.tunableop_problem's two warnings
            problem = {"code": code, "message": "no table /s/qwen_image21-gfx1100-torch-2.15.0+rocm7.3-0.csv for this PyTorch and GPU"}
            row = matrix.evaluate(d, fixtures.fake_hardware(vram_mib=24560), self.builds,
                                  options={"comfyui_tunableop_problem": problem})["engines"]["comfyui"]
            (warned,) = [w for w in row["warnings"] if w["code"] == code]
            self.assertEqual(warned["message"], problem["message"])
            self.assertTrue(row["runnable"])  # slower, not blocked
        row = self.decide(d)["engines"]["comfyui"]
        self.assertFalse([w for w in row["warnings"] if w["code"].startswith("tunableop")])

    # ------------------------------------------------------------ the memory gate of a ComfyUI built with ComfyUI-GGUF 0004 and 0005

    STAGED = frozenset({"ComfyUI-GGUF-0001-qwen-image-2.1.patch", "ComfyUI-GGUF-0004-mmap-home.patch",
                        "ComfyUI-GGUF-0005-staged-host-to-device.patch", "ComfyUI-0002-gfx11-sdpa-wide-heads.patch"})

    def ltx_sized(self):
        """LTX-2.5 with the subject LoRA, each file of the size it has on this machine: 39.85 GiB, 35.15 of them GGUF."""
        path = ltx_set(self.dir)
        add_subject_lora(self.dir)
        d = classify.classify(path)
        sizes = {"text_encoder": 14961325312, "vae": 1472223346, "audio_vae": 364866540, "upscaler": 995778752,
                 "subject_lora": 2215094328}
        self.assertEqual(sorted(role for role, info in d["media"]["files"].items() if info), sorted(sizes))
        d["bytes"]["files"] = 22779666816
        for role, size in sizes.items():
            d["media"]["files"][role]["bytes"] = size
        return d

    def media_row(self, d, hardware, patches, engine="comfyui"):
        return matrix.evaluate(d, hardware, self.builds, options={"comfyui_patches": patches})["engines"][engine]

    def memory_gate(self, row):
        return next(g for g in row["gates"] if g["code"] == "memory")

    LORA_GIB = 2215094328 / (1 << 30)  # LTX-2.5's subject LoRA, in neither measured run: counted in RAM whole

    def staged_constants(self):
        return tuple(matrix.COST_CONSTANTS[name][0] for name in ("comfyui_staged_ram_gib", "comfyui_staged_cache_gib", "comfyui_ram_left_gib"))

    def test_a_staged_build_runs_ltx_whose_files_exceed_the_ram_with_a_warning(self):
        # the user's launcher at 03:55 on 2026-12-22: 5.0 GiB of usable VRAM and 19.7 GiB of RAM beside the 8 the system keeps
        d, hardware = self.ltx_sized(), fixtures.fake_hardware(vram_mib=5 * 1024 + 512, ram_available_mib=int(27.7 * 1024))
        today = self.memory_gate(self.media_row(d, hardware, frozenset()))
        self.assertFalse(today["ok"])
        self.assertEqual(today["message"], "39.9 GiB of model files for 5.0 GiB of VRAM and 19.7 GiB of RAM")
        own, cache, _ = self.staged_constants()  # the measured values may change: the test holds while they fit those 19.7 GiB
        self.assertLessEqual(own + self.LORA_GIB + cache, 19.7)
        row = self.media_row(d, hardware, self.STAGED)
        gate = self.memory_gate(row)
        self.assertTrue(row["eligible"])
        self.assertTrue(gate["ok"])
        self.assertEqual(gate["message"], "the engine's own %.1f GiB (its VAEs and upscaler included) + 2.1 LoRA and %.1f GiB of page cache "
                                          "for its 35.1 GiB of GGUF files (ComfyUI-GGUF 0004 and 0005) for 5.0 GiB of VRAM and 19.7 GiB of "
                                          "RAM" % (own, cache))
        self.assertEqual([gate["params"][k] for k in ("files_gib", "gguf_gib", "engine_ram_gib", "lora_gib", "cache_gib")],
                         [39.85, 35.15, own, 2.06, cache])
        pages = next(w for w in row["warnings"] if w["code"] == "media_file_pages")
        self.assertAlmostEqual(pages["params"]["beyond_gib"], 35.15 + own + self.LORA_GIB - 5.0 - 19.7, delta=0.02)
        self.assertIn("155 s", pages["message"])
        self.assertIn("183-246 s", pages["message"])
        self.assertIn("media_offload", [w["code"] for w in row["warnings"]])  # the DiT does not fit 5 GiB of VRAM either: unchanged

    def test_a_staged_build_with_its_files_in_ram_has_no_page_warning(self):
        row = self.media_row(self.ltx_sized(), fixtures.fake_hardware(vram_mib=24560, ram_available_mib=60 * 1024), self.STAGED)
        self.assertTrue(self.memory_gate(row)["ok"])
        self.assertNotIn("media_file_pages", [w["code"] for w in row["warnings"]])

    def test_a_staged_build_needs_its_own_memory_its_lora_its_page_cache_and_the_margin_in_ram(self):
        # RAM available below comfyui_staged_ram_gib + the LoRA + comfyui_staged_cache_gib + comfyui_ram_left_gib (8 + 2.06 + 4 + 8):
        # refused, though the VRAM could hold the LoRA
        own, cache, left = self.staged_constants()
        self.assertGreaterEqual(own, 8)  # LTX-2.5's highest RssAnon: 6.94 GiB over 12 clips, 7.15 under the squeeze
        self.assertGreaterEqual(cache, 4)  # the squeeze's cap
        need = own + self.LORA_GIB + cache + left
        self.assertGreaterEqual(need, 22)
        d = self.ltx_sized()
        enough = self.media_row(d, fixtures.fake_hardware(vram_mib=24560, ram_available_mib=need * 1024 + 1), self.STAGED)
        self.assertTrue(self.memory_gate(enough)["ok"])
        short = self.media_row(d, fixtures.fake_hardware(vram_mib=24560, ram_available_mib=need * 1024 - 1), self.STAGED)
        self.assertFalse(self.memory_gate(short)["ok"])
        self.assertFalse(short["eligible"])
        self.assertNotIn("media_file_pages", [w["code"] for w in short["warnings"]])

    def test_a_staged_refusal_says_how_much_ram_to_free(self):
        own, cache, left = self.staged_constants()
        d, hardware = self.ltx_sized(), fixtures.fake_hardware(vram_mib=24560, ram_available_mib=int(14.2 * 1024))
        gate = self.memory_gate(self.media_row(d, hardware, self.STAGED))
        self.assertFalse(gate["ok"])
        need = own + self.LORA_GIB + cache + left
        self.assertEqual(gate["message"], "needs %.1f GiB of free RAM (%g own + 2.1 LoRA + %g file cache + %g left), 14.2 GiB free: close "
                                          "programs holding about %.1f GiB (the engine the launcher runs now is already counted as stopped)"
                                          % (need, own, cache, left, need - 14540 / 1024))
        if (own, cache, left) == (8, 4, 8):  # the values of 2026-12-22, as the chief worded the message
            self.assertTrue(gate["message"].startswith("needs 22.1 GiB of free RAM (8 own + 2.1 LoRA + 4 file cache + 8 left), 14.2 GiB "
                                                       "free: close programs holding about 7.9 GiB"), gate["message"])
        self.assertEqual(gate["params"]["free_gib"], 14.2)
        self.assertAlmostEqual(gate["params"]["need_free_gib"], need, delta=0.01)
        decision = matrix.evaluate(d, hardware, self.builds, options={"comfyui_patches": self.STAGED})
        self.assertIn(gate["message"], decision["reason"]["message"])  # what POST /api/media and an engine start answer

    def test_a_staged_build_counts_neither_the_vaes_nor_the_upscaler_again(self):
        # without its LoRA LTX-2.5 needs own + cache + left whatever the VRAM: the measured peak already holds the VAEs' and the
        # upscaler's copies, so a card too small for them takes nothing more from the RAM
        own, cache, left = self.staged_constants()
        path = ltx_set(self.dir)
        d = classify.classify(path)
        self.assertIsNone(d["media"]["files"].get("subject_lora"))
        need = own + cache + left
        small = fixtures.fake_hardware(vram_mib=1024 + 512, ram_available_mib=need * 1024)
        gate = self.memory_gate(self.media_row(d, small, self.STAGED))
        self.assertTrue(gate["ok"], gate["message"])
        self.assertNotIn("LoRA", gate["message"])
        short = self.memory_gate(self.media_row(d, fixtures.fake_hardware(vram_mib=1024 + 512, ram_available_mib=need * 1024 - 1), self.STAGED))
        self.assertTrue(short["message"].startswith("needs %.1f GiB of free RAM (%g own + %g file cache + %g left)" % (need, own, cache, left)),
                        short["message"])

    def test_a_staged_build_checks_the_ram_when_the_vram_is_not_read(self):
        own, cache, left = self.staged_constants()
        need = own + self.LORA_GIB + cache + left
        d = self.ltx_sized()
        short = self.media_row(d, fixtures.fake_hardware(vram_mib=0, ram_available_mib=10 * 1024), self.STAGED)
        self.assertFalse(self.memory_gate(short)["ok"])
        self.assertTrue(self.memory_gate(short)["message"].startswith("needs %.1f GiB of free RAM" % need))
        enough = self.media_row(d, fixtures.fake_hardware(vram_mib=0, ram_available_mib=need * 1024 + 1), self.STAGED)
        self.assertTrue(self.memory_gate(enough)["ok"])
        self.assertIn("hardware_unknown", [w["code"] for w in enough["warnings"]])
        self.assertNotIn("media_file_pages", [w["code"] for w in enough["warnings"]])  # nothing to say of the page cache without the VRAM

    def test_the_families_not_measured_keep_the_rule_of_every_file_on_a_staged_build(self):
        # Qwen-Image-2.1 and Wan2.2 still copy their encoders' token_embd: with 60 GiB of denoiser and 30 GiB of RAM the staged gate
        # (20 GiB of MemAvailable) would pass them, the rule of every file refuses them
        self.assertEqual(matrix.COMFYUI_STAGED_FAMILIES, frozenset({"ltx25"}))
        hardware = fixtures.fake_hardware(vram_mib=24560, ram_available_mib=30 * 1024)
        for name, make in (("qwen", qwen_image_set), ("wan", wan_set)):
            d = classify.classify(make(os.path.join(self.dir, name)))
            self.assertNotEqual(d["media"]["family"], "ltx25")
            d["bytes"]["files"] = 60 << 30
            row = self.media_row(d, hardware, self.STAGED)
            gate = self.memory_gate(row)
            self.assertFalse(gate["ok"], name)
            self.assertIn("of model files for", gate["message"])
            self.assertNotIn("engine_ram_gib", gate["params"])
            self.assertNotIn("media_file_pages", [w["code"] for w in row["warnings"]])

    def test_a_build_without_both_patches_keeps_the_rule_of_every_file(self):
        d, hardware = self.ltx_sized(), fixtures.fake_hardware(vram_mib=5 * 1024 + 512, ram_available_mib=int(27.7 * 1024))
        for patches in (frozenset(), self.STAGED - {"ComfyUI-GGUF-0004-mmap-home.patch"},
                        self.STAGED - {"ComfyUI-GGUF-0005-staged-host-to-device.patch"}):
            row = self.media_row(d, hardware, patches)
            self.assertFalse(self.memory_gate(row)["ok"], patches)
            self.assertIn("of model files for", self.memory_gate(row)["message"])
            self.assertNotIn("media_file_pages", [w["code"] for w in row["warnings"]])
        fits = self.media_row(d, fixtures.fake_hardware(vram_mib=24560, ram_available_mib=30 * 1024), frozenset())
        self.assertTrue(self.memory_gate(fits)["ok"])  # 39.85 GiB of files for 23.5 of VRAM and 22 of RAM

    def test_stable_diffusion_cpp_keeps_the_rule_of_every_file(self):
        d = classify.classify(h3_set(self.dir))
        d["bytes"]["files"] = 30 << 30
        hardware = fixtures.fake_hardware(vram_mib=24560, ram_available_mib=10 * 1024)
        for patches in (frozenset(), self.STAGED):
            row = self.media_row(d, hardware, patches, "sdcpp")
            self.assertFalse(self.memory_gate(row)["ok"])
            self.assertIn("of model files for", self.memory_gate(row)["message"])

    def test_sdcpp_is_the_only_engine_of_minimax_h3(self):
        decision = self.decide(classify.classify(h3_set(self.dir)))
        self.assertEqual((decision["choice"], decision["basis"]), ("sdcpp", "only-eligible"))
        comfy = decision["engines"]["comfyui"]["gates"]
        self.assertEqual([(g["code"], g["ok"]) for g in comfy], [("media_model", False)])
        self.assertIn("runs on sdcpp", comfy[0]["message"])

    def test_a_language_model_is_not_comfyuis(self):
        decision = self.decide(classify.classify(fixtures.small_gguf(self.dir)))
        for engine in ("comfyui", "sdcpp"):
            self.assertEqual(decision["engines"][engine]["gates"][0]["code"], "media_model")
            self.assertFalse(decision["engines"][engine]["eligible"])
        self.assertEqual(decision["choice"], "llama-vulkan")


class ParamsAndWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.addCleanup(self.tmp.cleanup)

    def test_defaults_and_bounds(self):
        params = media.check_params("wan22_ti2v_5b", {"prompt": "  a fox  "})
        self.assertEqual((params["prompt"], params["width"], params["height"], params["frames"], params["fps"]),
                         ("a fox", 1280, 704, 49, 24.0))
        self.assertIsNone(params["seed"])
        self.assertTrue(params["negative"])  # Wan's own negative prompt
        self.assertEqual(media.params_spec("wan22_ti2v_5b")["negative_default"], params["negative"])  # the page tells it from a typed one
        for bad in ({"prompt": ""}, {"prompt": "x", "width": 1000}, {"prompt": "x", "frames": 50},
                    {"prompt": "x", "steps": True}, {"prompt": "x", "cfg": 3}, {"prompt": "x", "seed": -1}):
            with self.assertRaises(media.ParamsError):
                media.check_params("wan22_ti2v_5b", bad)
        self.assertEqual(media.check_params("wan22_ti2v_5b", {"prompt": "x", "frames": 121})["frames"], 121)
        for family in ("minimax_h3", "hyperflow_h3_flash"):  # 15.1 s, the model cards' limit, and no further
            self.assertEqual(media.check_params(family, {"prompt": "x", "frames": 362})["frames"], 362)
            with self.assertRaises(media.ParamsError):
                media.check_params(family, {"prompt": "x", "frames": 379})
        with self.assertRaises(media.ParamsError):
            media.check_params("qwen_image21", {"prompt": "x", "frames": 49})  # a picture has no length

    def test_h3_request(self):
        params = media.check_params("minimax_h3", {"prompt": "a fox", "frames": 39, "seed": 5})
        self.assertEqual((params["width"], params["height"], params["steps"], params["fps"]), (864, 480, 8, 24.0))
        with self.assertRaises(media.ParamsError):
            media.check_params("minimax_h3", {"prompt": "a fox", "frames": 49})  # not on the 17k+5 grid
        body = media.build_sdcpp_request("minimax_h3", params)
        self.assertEqual((body["prompt"], body["video_frames"], body["fps"], body["seed"], body["output_format"]),
                         ("a fox", 39, 24, 5, "webm"))
        self.assertEqual(body["sample_params"], {"sample_steps": 8, "guidance": {"txt_cfg": 1.0}})
        self.assertNotIn("hires", body)
        hires = media.check_params("minimax_h3", {"prompt": "a fox", "width": 1344, "height": 768, "frames": 243,
                                                  "hires_width": 1920, "hires_height": 1088})
        self.assertEqual(media.build_sdcpp_request("minimax_h3", {**hires, "seed": 1})["hires"],
                         {"enabled": True, "upscaler": "Latent (bicubic)", "steps": 4, "denoising_strength": 0.4,
                          "target_width": 1920, "target_height": 1088})
        for bad in ({"hires_width": 1920}, {"hires_width": 640, "hires_height": 384}):
            with self.assertRaises(media.ParamsError):
                media.check_params("minimax_h3", {"prompt": "a fox", **bad})
        spec = media.params_spec("minimax_h3")
        self.assertTrue(spec["audio"])

    def test_hyperflow_request(self):
        params = media.check_params("hyperflow_h3_flash", {"prompt": "a fox", "seed": 3})
        self.assertEqual((params["steps"], params["frames"]), (6, 124))
        body = media.build_sdcpp_request("hyperflow_h3_flash", params)
        self.assertEqual(body["sample_params"], {"sample_steps": 6, "sample_method": "euler", "guidance": {"txt_cfg": 1.0},
                                                 "custom_sigmas": media.HYPERFLOW_SIGMAS[6]})
        for steps in (4, 8):
            body = media.build_sdcpp_request("hyperflow_h3_flash", {**params, "steps": steps})
            self.assertEqual(len(body["sample_params"]["custom_sigmas"]), steps + 1)  # a sigma per step and the end
        for bad in (5, 10, 2):
            with self.assertRaises(media.ParamsError):
                media.check_params("hyperflow_h3_flash", {"prompt": "a fox", "steps": bad})

        for family in ("minimax_h3", "wan22_ti2v_5b", "ltx25"):
            frames = media.FAMILIES[family]["params"]["frames"]
            for count in media.FAMILIES[family]["lengths"]:  # every length the page offers passes the check
                self.assertEqual((count - frames["min"]) % frames["step"], 0, (family, count))
                self.assertLessEqual(count, frames["max"])

    def test_reference_images_by_role(self):
        first, last = "data:image/png;base64,iVBORw0KGgo=", "data:image/jpeg;base64,/9j/4AAQ"
        for family in ("minimax_h3", "hyperflow_h3_flash"):
            self.assertEqual(media.FAMILIES[family]["references"], ["first", "last"])  # fl2va: no other slot
            params = {**media.check_params(family, {"prompt": "a fox"}), "seed": 1}
            body = media.build_sdcpp_request(family, {**params, "reference_images": [first, last]})
            self.assertEqual((body["init_image"], body["end_image"]), (first, last))
            body = media.build_sdcpp_request(family, {**params, "reference_images": [None, last]})
            self.assertEqual(("init_image" in body, body["end_image"]), (False, last))  # the last frame alone
            body = media.build_sdcpp_request(family, {**params, "reference_images": [first]})
            self.assertEqual((body["init_image"], "end_image" in body), (first, False))
            self.assertNotIn("init_image", media.build_sdcpp_request(family, params))
        spec = media.FAMILIES["minimax_h3_ref2va"]
        self.assertEqual((len(spec["references"]), set(spec["references"]), spec["image_name"]),
                         (9, {"subject"}, "<Picture {n}>"))
        params = {**media.check_params("minimax_h3_ref2va", {"prompt": "<Picture 1> jumps"}), "seed": 1}
        body = media.build_sdcpp_request("minimax_h3_ref2va", {**params, "reference_images": [first, None, last]})
        self.assertEqual(body["ref_images"], [first, last])  # in slot order, empty slots skipped
        self.assertNotIn("init_image", body)

    def test_ref2va_is_told_from_fl2va_by_its_fingerprint(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        h3_set(tmp.name)
        tensors = [("audio_patch_proj.weight", (32, 5376), "F32"), ("blocks.0.attn.qkv_proj.weight", (5376, 21504), "Q8_0"),
                   ("blocks.0.adaln_proj.linear.weight", (8, 96768), "F16"), ("adaln_t_table", (8, 1025), "F32")]
        path = fixtures.write_gguf(os.path.join(tmp.name, "minimax_h3_ref2va_pruned-Q8_0.gguf"), {}, tensors)
        zeros = hashlib.sha256(bytes(8 * 1025 * 4)).hexdigest()  # the fixture's table: zeros
        self.assertEqual(classify.classify(path)["media"]["family"], "minimax_h3")  # another table: fl2va
        with mock.patch.dict(media.FAMILIES["minimax_h3_ref2va"], {"fingerprint": ("adaln_t_table", zeros)}):
            info = classify.classify(path)["media"]
            self.assertEqual((info["family"], info["problems"]), ("minimax_h3_ref2va", []))

    def test_every_binding_names_a_node_input_of_the_workflow(self):
        known = {"UnetLoaderGGUF", "CLIPLoaderGGUF", "VAELoader", "QwenImage21Cache", "TextEncodeQwenImage21",
                 "EmptyLatentImage", "KSampler", "VAEDecode", "SaveImage", "ModelSamplingSD3", "CLIPTextEncode",
                 "Wan22ImageToVideoLatent", "CreateVideo", "SaveVideo", "LatentUpscaleModelLoader",
                 "LTXVConditioning", "EmptyLTXVLatentVideo", "LTXVEmptyLatentAudio", "LTXVConcatAVLatent", "RandomNoise",
                 "KSamplerSelect", "ManualSigmas", "LTXVDualCFGGuider", "SamplerCustomAdvanced", "LTXVSeparateAVLatent",
                 "LTXVLatentUpsampler", "VAEDecodeTiled", "LTXVAudioVAEDecode", "EmptyFlux2LatentImage", "Flux2Scheduler",
                 "BasicGuider"}
        for family, spec in media.FAMILIES.items():
            if spec["engine"] != "comfyui":
                continue
            graph = media.load_workflow(family)
            self.assertLessEqual({node["class_type"] for node in graph.values()}, known, family)
            targets = [target for value in spec["bindings"].values()
                       for target in (value if isinstance(value, list) else [value])]
            targets += list(spec["files"].values())
            targets += [target for value in (spec.get("optional_inputs") or {}).values() for target in value]
            for node, field, *_ in targets:
                self.assertIn(field, graph[node]["inputs"], (family, node, field))
            for node in graph.values():  # links point at nodes that exist
                for value in node["inputs"].values():
                    if isinstance(value, list):
                        self.assertIn(value[0], graph, family)
            self.assertLessEqual(set(spec["stages"]), set(graph), family)

    def test_the_documents_that_list_the_models_name_every_family(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        for name in ("AGENTS.md", "README.md", os.path.join("docs", "multi-engine.md")):
            with open(os.path.join(root, name), encoding="utf-8") as stream:
                text = " ".join(stream.read().split())  # a name may go over the end of a line
            labels = [spec["label"].split(" (")[0] for spec in media.FAMILIES.values()]  # without the page's "(riferimenti)"
            self.assertEqual([label for label in labels if label not in text], [], name)

    def test_ltx25_two_stages_and_sound(self):
        params = media.check_params("ltx25", {"prompt": "a fox", "seed": 9})
        self.assertEqual((params["width"], params["height"], params["frames"], params["sound"], params["fps"]),
                         (1280, 704, 121, 1, 24.0))
        self.assertEqual((params["steps_fixed"], params["negative"]),
                         ("8 + 3", "pc game, console game, video game, cartoon, childish, ugly"))
        self.assertEqual(media.params_spec("ltx25")["steps_fixed"], "8 + 3")
        self.assertEqual(media.check_params("ltx25", {"prompt": "x", "frames": 481})["frames"], 481)  # 20 s
        for bad in ({"frames": 489}, {"frames": 120}, {"width": 1280 + 32}, {"steps": 8}, {"sound": 2}):
            with self.assertRaises(media.ParamsError):
                media.check_params("ltx25", {"prompt": "x", **bad})
        files = {"denoiser": "/m/ltx.gguf", "text_encoder": "/m/t/te.gguf", "vae": "/m/v/video.safetensors",
                 "audio_vae": "/m/v/audio.safetensors", "upscaler": "/m/u/x2.safetensors"}
        big = media.check_params("ltx25", {"prompt": "a fox", "width": 1920, "height": 1088, "frames": 241, "seed": 9})
        graph = media.build_workflow("ltx25", files, big, "firemine/abc")
        # the first stage runs at half the size, the second at the full size after the x2 latent upscaler
        self.assertEqual((graph["9"]["inputs"]["width"], graph["9"]["inputs"]["height"]), (960, 544))
        self.assertEqual((graph["9"]["inputs"]["length"], graph["10"]["inputs"]["frames_number"]), (241, 241))
        self.assertEqual((graph["12"]["inputs"]["noise_seed"], graph["6"]["inputs"]["text"]), (9, "a fox"))
        self.assertEqual([graph[n]["inputs"][f] for n, f in (("1", "unet_name"), ("2", "clip_name"), ("3", "vae_name"),
                                                             ("4", "vae_name"), ("5", "model_name"))],
                         ["ltx.gguf", "te.gguf", "video.safetensors", "audio.safetensors", "x2.safetensors"])
        self.assertEqual(graph["26"]["inputs"]["audio"], ["25", 0])
        mute = media.build_workflow("ltx25", files, {**big, "sound": 0}, "firemine/abc")
        self.assertNotIn("audio", mute["26"]["inputs"])
        self.assertEqual(graph["27"]["inputs"]["filename_prefix"], "firemine/abc")

    def test_reference_images(self):
        png = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 32).decode()
        jpeg = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff" + b"\0" * 32).decode()
        self.assertEqual(media.params_spec("qwen_image21")["references"], ["subject"] * 4)
        self.assertEqual(media.params_spec("ltx25")["references"], ["subject"] * 5 + ["first", "keyframe:0.5", "last"])
        no_lora = {"subject_lora": None}  # a model whose folder lacks the subject LoRA: frames only
        self.assertEqual(media.params_spec("ltx25", no_lora)["references"], ["first", "keyframe:0.5", "last"])
        self.assertNotIn("references", media.params_spec("wan22_ti2v_5b"))
        params = media.check_params("qwen_image21", {"prompt": "immagine 1 accanto a Immagine 2", "reference_images":
                                                     [png, jpeg]})
        self.assertEqual(params["prompt"], "<image1> accanto a <image2>")  # the model's own names
        self.assertEqual(media.public_params(params)["reference_images"],
                         [{"mime": "image/png", "bytes": 40}, {"mime": "image/jpeg", "bytes": 35}])
        self.assertEqual(media.check_params("ltx25", {"prompt": "x", "reference_images": [None, None, png]}, no_lora)
                         ["reference_images"], [None, None, png])  # the last frame alone
        self.assertNotIn("reference_images", media.check_params("ltx25", {"prompt": "x", "reference_images": [None]}))
        with self.assertRaisesRegex(media.ParamsError, "at most 3"):
            media.check_params("ltx25", {"prompt": "x", "reference_images": [png] * 4}, no_lora)
        for family, images, words in (("wan22_ti2v_5b", [png], "no reference image"),
                                      ("qwen_image21", [None, png], "in order"),
                                      ("qwen_image21", ["data:image/png;base64," + base64.b64encode(b"GIF89a").decode()], "not a image/png"),
                                      ("qwen_image21", ["data:image/gif;base64,R0lG"], "not a PNG"),
                                      ("qwen_image21", png, "must be a list")):
            with self.assertRaisesRegex(media.ParamsError, words):
                media.check_params(family, {"prompt": "x", "reference_images": images})

    def test_reference_workflows(self):
        files = {"denoiser": "/m/ltx.gguf", "text_encoder": "/m/t/te.gguf", "vae": "/m/v/video.safetensors",
                 "audio_vae": "/m/v/audio.safetensors", "upscaler": "/m/u/x2.safetensors"}
        params = media.check_params("ltx25", {"prompt": "x", "frames": 121, "seed": 1})
        graph = media.build_workflow("ltx25", files, params, "p", {0: "a.png", 1: "b.png", 2: "c.png"})
        # first frame, the latent frame nearest mid-clip (8k), last frame; on both stages, at each stage's size
        self.assertEqual([graph["refa%d" % i]["inputs"]["frame_idx"] for i in range(3)], [0, 64, -1])
        self.assertEqual((graph["refa0size"]["inputs"]["width"], graph["refb0size"]["inputs"]["width"]), (640, 1280))
        self.assertEqual(graph["refa0"]["inputs"]["latent"], ["9", 0])
        self.assertEqual(graph["refb0"]["inputs"]["latent"], ["18", 0])
        self.assertEqual(graph["11"]["inputs"]["video_latent"], ["refa2", 2])
        self.assertEqual((graph["16"]["inputs"]["guider"], graph["22"]["inputs"]["guider"]), (["guidera", 0], ["guiderb", 0]))
        self.assertEqual((graph["18"]["inputs"]["samples"], graph["24"]["inputs"]["samples"]), (["cropa", 2], ["cropb", 2]))
        for node in graph.values():  # every link points at a node that exists
            for value in node["inputs"].values():
                if isinstance(value, list):
                    self.assertIn(value[0], graph)
        qwen = media.build_workflow("qwen_image21", {"denoiser": "/q.gguf", "text_encoder": "/t.gguf",
                                                     "vae": "/v.safetensors"},
                                    media.check_params("qwen_image21", {"prompt": "x", "seed": 1}), "p", {0: "a.png"})
        self.assertEqual((qwen["5"]["inputs"]["vae"], qwen["5"]["inputs"]["images.image_1"]), (["4", 0], ["ref0", 0]))
        self.assertEqual(qwen["ref0"]["inputs"]["image"], "a.png")

    def test_ltx25_subject_images(self):
        png = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 32).decode()
        files = {"denoiser": "/m/ltx.gguf", "text_encoder": "/m/t/te.gguf", "vae": "/m/v/video.safetensors",
                 "audio_vae": "/m/v/audio.safetensors", "upscaler": "/m/u/x2.safetensors",
                 "subject_lora": "/m/loras/msr.safetensors"}
        params = media.check_params("ltx25", {"prompt": "immagine 1 walks with immagine 2", "width": 1344,
                                              "height": 768, "seed": 1, "reference_images": [png, png]}, files)
        self.assertEqual(params["prompt"], "Image 1 walks with Image 2")  # the LoRA's own labels
        self.assertEqual(media.job_loras("ltx25", files, params), ["/m/loras/msr.safetensors"])
        frames = media.check_params("ltx25", {"prompt": "x", "reference_images": [None] * 5 + [png]}, files)
        self.assertEqual(media.job_loras("ltx25", files, frames), [])  # a first frame alone: no LoRA
        self.assertEqual(media.job_loras("ltx25", files, media.check_params("ltx25", {"prompt": "x"}, files)), [])
        for images, words in (([png, None, png], "in order"),
                              ([png] * 9, "at most 8")):
            with self.assertRaisesRegex(media.ParamsError, words):
                media.check_params("ltx25", {"prompt": "x", "reference_images": images}, files)
        with self.assertRaisesRegex(media.ParamsError, "do not go together.*first frame"):  # a start frame + subjects
            media.check_params("ltx25", {"prompt": "x", "reference_images": [png, png, None, None, None, png]}, files)
        self.assertTrue(media.params_spec("ltx25", files)["reference_exclusive"])
        self.assertNotIn("reference_exclusive", media.params_spec("qwen_image21"))

        graph = media.build_workflow("ltx25", files, params, "p", {0: "a.png", 1: "b.png"},
                                     {0: "a.latent", 1: "b.latent"})
        self.assertEqual(graph["lora"]["inputs"], {"model": ["1", 0], "lora_name": "msr.safetensors",
                                                  "strength_model": 1.0})
        self.assertEqual((graph["slot0"]["inputs"]["latent"], graph["slot1"]["inputs"]["latent"]),
                         ("a.latent", "b.latent"))
        for stage, width, height, start in (("a", 672, 384, ["9", 0]), ("b", 1344, 768, ["18", 0])):
            fit = graph["subject%s0fit" % stage]["inputs"]
            self.assertEqual((fit["target_width"], fit["target_height"], fit["padding_color"]), (width, height, "white"))
            self.assertEqual(graph["subject%s0clip" % stage]["inputs"]["amount"], 25)
            self.assertEqual(graph["subject%s1slot" % stage]["inputs"]["samples2"], ["slot1", 0])
            first, second = graph["subject%s0" % stage]["inputs"], graph["subject%s1" % stage]["inputs"]
            self.assertEqual((graph["subject%s0" % stage]["class_type"], first["latent_idx"], first["strength"],
                              first["latent"]), ("LTXVAddLatentGuide", 0, 1.0, start))
            self.assertEqual((first["frame_offset"], second["frame_offset"]), (-2, -1))  # slot k of N at -(N - k)
            self.assertEqual(second["latent"], ["subject%s0" % stage, 2])  # the subjects in slot order
            self.assertEqual(graph["guider" + stage]["inputs"]["model"], ["lora", 0])
        self.assertEqual(graph["subjectb0"]["inputs"]["positive"], ["cropa", 0])  # stage a's guides cropped first
        self.assertFalse([n for n in graph.values() if n["class_type"] == "LTXVAddGuide"])
        for node in graph.values():
            for value in node["inputs"].values():
                if isinstance(value, list):
                    self.assertIn(value[0], graph)
        plain = media.build_workflow("ltx25", files, frames, "p", {5: "f.png"})  # with the LoRA there: a frame
        self.assertEqual((plain["refa5"]["inputs"]["frame_idx"], plain["guidera"]["inputs"]["model"]), (0, ["1", 0]))
        self.assertNotIn("lora", plain)

    def test_flux2_klein_settings(self):
        params = media.check_params("flux2_klein_4b", {"prompt": "a lighthouse", "width": 1920, "height": 1088})
        self.assertEqual((params["width"], params["height"], params["steps_fixed"], params["seed"]), (1920, 1088, "4", None))
        spec = media.params_spec("flux2_klein_4b")
        self.assertEqual((spec["steps_fixed"], spec["references"], spec["negative"]), ("4", ["subject"] * 4, False))
        self.assertNotIn("steps", spec["params"])  # distilled for 4 steps: no count to choose
        self.assertTrue(media.params_spec("qwen_image21")["negative"])
        for width, height in media.FAMILIES["flux2_klein_4b"]["sizes"]:  # every size the page offers passes the check
            media.check_params("flux2_klein_4b", {"prompt": "x", "width": width, "height": height})
        media.check_params("flux2_klein_4b", {"prompt": "x", "width": 2048, "height": 1024})  # the limit itself
        for bad, words in (({"width": 1000}, "steps of 16"), ({"steps": 8}, "unknown setting steps"),
                           ({"width": 1920, "height": 1104}, "2.12 megapixels.*at most 2.10"),
                           ({"negative": "blurry"}, "no negative prompt")):
            with self.assertRaisesRegex(media.ParamsError, words):
                media.check_params("flux2_klein_4b", {"prompt": "x", **bad})
        self.assertEqual(media.check_params("flux2_klein_4b", {"prompt": "x", "negative": " "})["negative"], "")

    def test_flux2_klein_workflow(self):
        files = {"denoiser": "/m/klein.gguf", "text_encoder": "/m/t/te.gguf", "vae": "/m/v/vae.safetensors"}
        png = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 32).decode()
        params = media.check_params("flux2_klein_4b", {
            "prompt": "the woman from immagine 1 beside the dog from image 2", "width": 1344, "height": 768, "seed": 7,
            "reference_images": [png] * 4})
        self.assertEqual(params["prompt"], "the woman from image 1 beside the dog from image 2")
        with self.assertRaisesRegex(media.ParamsError, "at most 4 reference images$"):
            media.check_params("flux2_klein_4b", {"prompt": "x", "reference_images": [png] * 5})

        def only(graph, kind):
            (node, found), = [(name, n["inputs"]) for name, n in graph.items() if n["class_type"] == kind]
            return node, found

        plain = media.build_workflow("flux2_klein_4b", files, params, "firemine/abc")
        self.assertEqual((only(plain, "UnetLoaderGGUF")[1]["unet_name"], only(plain, "CLIPLoaderGGUF")[1]["clip_name"],
                          only(plain, "VAELoader")[1]["vae_name"]), ("klein.gguf", "te.gguf", "vae.safetensors"))
        self.assertEqual((only(plain, "CLIPLoaderGGUF")[1]["type"], only(plain, "KSamplerSelect")[1]["sampler_name"]), ("flux2", "euler"))
        prompt, encode = only(plain, "CLIPTextEncode")
        self.assertEqual((encode["text"], only(plain, "RandomNoise")[1]["noise_seed"]), (params["prompt"], 7))
        for kind in ("EmptyFlux2LatentImage", "Flux2Scheduler"):  # the schedule is shifted by the picture's size too
            found = only(plain, kind)[1]
            self.assertEqual((found["width"], found["height"]), (1344, 768), kind)
        self.assertEqual(only(plain, "Flux2Scheduler")[1]["steps"], 4)
        self.assertEqual(only(plain, "BasicGuider")[1]["conditioning"], [prompt, 0])
        self.assertEqual(only(plain, "SaveImage")[1]["filename_prefix"], "firemine/abc")

        graph = media.build_workflow("flux2_klein_4b", files, params, "p", {0: "a.png", 1: "b.png", 2: "c.png", 3: "d.png"})
        source, order = only(graph, "BasicGuider")[1]["conditioning"][0], []
        while graph[source]["class_type"] == "ReferenceLatent":  # from the guider back to the prompt: the last image first
            encoded = graph[graph[source]["inputs"]["latent"][0]]
            scaled = graph[encoded["inputs"]["pixels"][0]]
            self.assertEqual((encoded["class_type"], scaled["class_type"], scaled["inputs"]["megapixels"], scaled["inputs"]["upscale_method"]),
                             ("VAEEncode", "ImageScaleToTotalPixels", 1.0, "lanczos"))
            order.append(graph[scaled["inputs"]["image"][0]]["inputs"]["image"])
            source = graph[source]["inputs"]["conditioning"][0]
        self.assertEqual((source, order), (prompt, ["d.png", "c.png", "b.png", "a.png"]))  # image 1 is the first added
        for node in graph.values():
            for value in node["inputs"].values():
                if isinstance(value, list):
                    self.assertIn(value[0], graph)

    def test_msr_slot_latent(self):
        lora = add_subject_lora(self.dir)
        for slot in (1, 5):
            raw = media.msr_slot_latent(lora, slot)
            size = struct.unpack("<Q", raw[:8])[0]
            self.assertEqual(size % 8, 0)
            header = json.loads(raw[8:8 + size])
            self.assertEqual(header["latent_tensor"], {"dtype": "F32", "shape": [1, 128, 1, 1, 1], "data_offsets": [0, 512]})
            self.assertEqual(header["latent_format_version_0"]["shape"], [0])  # LoadLatent keeps the values
            values = struct.unpack("<128f", raw[8 + size:])
            expected = [silu(slot / 16 + 0.5) + o / 128 for o in range(128)]
            self.assertTrue(all(abs(a - b) < 1e-6 for a, b in zip(values, expected)), (values[:3], expected[:3]))
        files = {"subject_lora": lora}
        png = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 32).decode()
        latents = media.reference_latents("ltx25", files, {"reference_images": [png, png]})
        self.assertEqual(sorted(latents), [0, 1])
        self.assertEqual(latents[1], media.msr_slot_latent(lora, 2))  # subject k carries slot k
        self.assertEqual(media.reference_latents("ltx25", {"subject_lora": None}, {"reference_images": [png]}), {})
        self.assertEqual(media.reference_latents("qwen_image21", {}, {"reference_images": [png]}), {})

    def test_build_workflow(self):
        params = media.check_params("qwen_image21", {"prompt": "a red bike", "width": 1344, "height": 768, "seed": 7})
        graph = media.build_workflow("qwen_image21", {"denoiser": "/m/q.gguf", "text_encoder": "/m/t/te.gguf",
                                                      "vae": "/m/v/vae.safetensors"}, params, "firemine/abc")
        self.assertEqual(graph["1"]["inputs"]["unet_name"], "q.gguf")
        self.assertEqual((graph["3"]["inputs"]["clip_name"], graph["4"]["inputs"]["vae_name"]),
                         ("te.gguf", "vae.safetensors"))
        self.assertEqual(graph["5"]["inputs"]["prompt"], "a red bike")
        self.assertEqual((graph["6"]["inputs"]["width"], graph["6"]["inputs"]["height"]), (1344, 768))
        self.assertEqual((graph["7"]["inputs"]["seed"], graph["7"]["inputs"]["steps"]), (7, 25))
        self.assertEqual(graph["9"]["inputs"]["filename_prefix"], "firemine/abc")


class StoppedTest(unittest.TestCase):
    def test_how_the_engine_ended_is_the_jobs_error(self):
        """The supervisor's exit record, once it has one, says how; a stop the launcher was asked for says so; before the
        end is seen, the first line of its error or its state."""
        oom, abort, stop = (supervisor.exit_record(code, kills, 5.0) for code, kills in ((-9, 1), (-6, 0), (-15, None)))
        for status, error, end in (
                ({"state": "failed", "error": "comfyui was killed by SIGKILL while serving\n...", "exit": oom},
                 "the engine was killed by SIGKILL while generating: out of memory, the kernel's OOM killer killed 1 process "
                 "of its scope (oom_kill in memory.events)", oom),
                ({"state": "failed", "error": "comfyui was killed by SIGABRT while serving", "exit": abort},
                 "the engine was killed by SIGABRT while generating", abort),
                ({"state": "failed", "error": "x", "exit": supervisor.exit_record(134, 2, 5.0)},
                 "the engine exited with code 134 while generating: out of memory, the kernel's OOM killer killed 2 "
                 "processes of its scope (oom_kill in memory.events)", {"code": 134, "signal": None, "oom_kill": 2, "at": 5.0}),
                ({"state": "stopped", "error": None, "exit": stop},
                 "the engine was stopped while generating (it was killed by SIGTERM)", stop),
                ({"state": "stopping", "error": None, "exit": None}, "the engine was stopped while generating", None),
                ({"state": "failed", "error": "cannot start x: gone\ntail", "exit": None},
                 "the engine stopped while generating: cannot start x: gone", None)):
            with self.subTest(status=status):
                caught = mediajobs._stopped(status)
                self.assertEqual((caught.code, str(caught), caught.engine_exit), ("engine_stopped", error, end))


def tune_comfyui_script():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts", "tune-comfyui.py")
    spec = importlib.util.spec_from_file_location("tune_comfyui", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


class TuneComfyuiTest(unittest.TestCase):
    """scripts/tune-comfyui.py against a launcher whose answers each test gives; its clock goes on `STEP_S` at each look."""
    STEP_S = 1000.0

    def setUp(self):
        self.script = tune_comfyui_script()
        self.asked, self.now = [], 1.0
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)

        def sleep(seconds):
            self.now += self.STEP_S
        patcher = mock.patch.object(self.script, "time", mock.Mock(time=lambda: self.now, sleep=sleep))  # no wait, and time.sleep stays the other threads'
        patcher.start()
        self.addCleanup(patcher.stop)

    def follow(self, *views, cancels=()):
        """(what `wait_job` returned, or its CliError; what it printed) when the job is seen as `views`, one at each look, and each cancel ends as `cancels` says, the ones
        after them well. An exception among them is what `call` raises."""
        views, cancels, said = iter(views), iter(cancels), io.StringIO()

        def call(config, method, path, body=None, timeout=30):
            self.asked.append((method, path, body))
            answer = next(views) if method == "GET" else next(cancels, None)
            if isinstance(answer, BaseException):
                raise answer
            return 200, {"job": {"id": "0123456789abcdef", **answer} if method == "GET" else None}

        with mock.patch.object(self.script, "call", call), contextlib.redirect_stdout(said):
            try:
                return self.script.wait_job({"state_dir": self.dir}, "0123456789abcdef", timeout=1.5 * self.STEP_S), said.getvalue()
            except self.script.CliError as error:
                return error, said.getvalue()

    LOOK = ("GET", "/api/media/jobs/0123456789abcdef", None)
    CANCEL = ("POST", "/api/media/jobs/cancel", {"id": "0123456789abcdef"})
    AWAY = "the launcher is not answering on port 8080 ([Errno 111] Connection refused): start it with `scripts/firemine serve` in another terminal"

    def test_it_follows_its_own_job_by_id_through_the_queue(self):
        """It waits for the job its POST made, not for the queue's current one: its job waits behind another (`waiting`), and GET /api/media/jobs would show the
        other. However long that takes, the job's own time counts from its start."""
        job, said = self.follow(*({"state": state} for state in ("waiting", "waiting", "waiting", "loading", "running", "done")))
        self.assertEqual((job["state"], said, self.asked), ("done", "", [self.LOOK] * 6))

    def test_it_says_once_what_keeps_the_job_from_starting(self):
        held = {"state": "waiting", "paused": {"code": "gpu_reserved", "message": "the GPU is reserved by overgear: a night"}}
        job, said = self.follow(held, held, {"state": "waiting", "paused": None}, {"state": "done"})
        self.assertEqual((job["state"], said), ("done", "  the job waits: the GPU is reserved by overgear: a night\n"))

    def test_a_job_that_takes_too_long_is_stopped_and_not_left_in_the_queue(self):
        error, _ = self.follow(*({"state": state} for state in ("waiting", "loading", "running", "running")))
        self.assertIn("did not finish", str(error))
        self.assertEqual(self.asked, [self.LOOK] * 4 + [self.CANCEL])

    def test_a_job_that_waits_for_the_owner_ends_the_command_with_the_reason_and_leaves_the_queue(self):
        """ComfyUI does not start: after its tries the queue keeps the job until somebody presses "Riprendi", and the command waited for ever."""
        paused = {"code": "engine_unavailable", "message": "the engine could not start, tried again every 60 s: no torch"}
        error, said = self.follow({"state": "waiting", "paused": paused},
                                  {"state": "waiting", "paused": {**paused, "message": "the engine did not start 3 times: no torch", "owner": True}})
        self.assertEqual((type(error), str(error)), (self.script.CliError, "the engine did not start 3 times: no torch"))
        self.assertEqual((said, self.asked), ("  the job waits: %s\n" % paused["message"], [self.LOOK] * 2 + [self.CANCEL]))

    def test_a_queue_that_waited_for_its_owner_before_the_job_came_is_not_told_as_a_new_failure(self):
        """The user repairs PyTorch and does not press "Riprendi" first: the reason of the old hold alone read as if the repair had not worked. For the first 30 s the
        queue shows the command's own stop of the engine in its place."""
        stopped = {"state": "waiting", "paused": {"code": "engine_told_to_stop", "message": "another program stopped the engine"}}
        old = {"state": "waiting", "paused": {"code": "engine_unavailable", "message": "the engine did not start 3 times: no torch", "owner": True}}
        for views in ((old,), (stopped, stopped, old)):
            with self.subTest(looks=len(views)):
                self.asked.clear()
                error, _ = self.follow(*views)
                for part in ("was not tried", "already waits for its user", old["paused"]["message"], '"Riprendi"', "POST /api/media/jobs/resume", "run this command again"):
                    self.assertIn(part, str(error))
                self.assertEqual(self.asked, [self.LOOK] * len(views) + [self.CANCEL])
        error, _ = self.follow(stopped, {"state": "loading"}, old)  # the last of the tries was this job's own
        self.assertEqual(str(error), old["paused"]["message"])

    def test_the_cancel_is_repeated_until_a_launcher_that_restarts_has_taken_it(self):
        """The launcher brings its queue back: before, the only cancel found nobody, and the job was made without the flag."""
        self.STEP_S = 1.0
        away = self.script.CliError(self.AWAY)
        error, _ = self.follow({"state": "waiting"}, away, cancels=[away] * 5)
        self.assertEqual((str(error), self.asked), (self.AWAY, [self.LOOK] * 2 + [self.CANCEL] * 6))

    def test_a_job_that_could_not_be_taken_out_is_named_in_the_last_message(self):
        """After 15 s without an answer, or at a second Ctrl-C."""
        self.STEP_S = 1.0
        away = self.script.CliError(self.AWAY)
        for first, cancels, why, tries in ((away, [away] * 100, self.AWAY, 15), (KeyboardInterrupt(), [away, away, KeyboardInterrupt()], "interrupted", 3),
                                           (SystemExit("terminated"), [away] * 100, "terminated", 15)):
            with self.subTest(why=why):
                self.asked.clear()
                began = self.now
                try:
                    error, _ = self.follow({"state": "waiting"}, first, cancels=cancels)
                except (KeyboardInterrupt, SystemExit) as raised:  # else it would end the test run
                    error = raised
                self.assertTrue(str(error).startswith(why + "; the job is still in the launcher's queue (0123456789abcdef)"), error)
                self.assertEqual(self.asked, [self.LOOK] * 2 + [self.CANCEL] * tries)
                self.assertLessEqual(self.now - began, 1 + 15)

    def test_a_launcher_that_takes_the_connection_and_says_nothing_does_not_hold_the_command(self):
        """The cancel had the 30 s of every call: against a launcher that hangs the command went on for a minute, with the flag on for half of it."""
        self.assertLessEqual(self.script.ANSWER_S, 5)
        self.STEP_S = 5.0
        with socket.create_server(("127.0.0.1", 0)) as silent, mock.patch.object(self.script, "ANSWER_S", 0.05):
            began = time.monotonic()
            self.assertFalse(self.script.take_out({"host": "127.0.0.1", "port": silent.getsockname()[1], "state_dir": self.dir}, "0123456789abcdef"))
        self.assertLess(time.monotonic() - began, 10)

    def test_a_job_that_left_the_queue_by_itself_is_not_said_to_be_there(self):
        """The launcher answers, and does not know the job."""
        gone = self.script.CliError("no job 0123456789abcdef: it may have finished too long ago, or before the launcher started (not_found)")
        error, _ = self.follow(self.script.CliError(self.AWAY), cancels=[gone])
        self.assertEqual((str(error), self.asked), (self.AWAY, [self.LOOK, self.CANCEL]))

    def test_ctrl_c_takes_the_job_out_of_the_queue(self):
        with mock.patch.object(self.script.time, "sleep", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.follow({"state": "running"})
        self.assertEqual(self.asked, [self.LOOK, self.CANCEL])

    def test_its_stop_of_the_engine_does_not_hold_the_queue_that_its_jobs_wait_in(self):
        def call(config, method, path, body=None):
            self.asked.append((method, path, body))
            return 200, {"engine": {"state": "stopped"}}
        with mock.patch.object(self.script, "call", call):
            self.script.stop_engine({})
        self.assertEqual(self.asked, [("POST", "/api/engine/stop", {}), ("GET", "/api/status", None)])

    def test_a_card_that_does_not_answer_ends_both_its_waits_with_the_launchers_sentence(self):
        """A `stuck` engine does not stop, and the queue keeps the job for as long as it is there: the waits went on to their limits, two minutes and half an hour."""
        paused = {"code": "engine_unavailable", "message": "the engine of the next job could not start", "reason": supervisor.CARD_STUCK}
        answers = {"/api/status": [{"engine": {"state": "stopping", "error": None}}, {"engine": {"state": "stuck", "error": supervisor.CARD_STUCK}}],
                   "/api/media/jobs/1": [{"job": {"state": "loading", "paused": None}}, {"job": {"state": "waiting", "paused": paused}}]}

        def call(config, method, path, body=None, timeout=None):
            return 200, answers[path].pop(0) if path in answers else {}

        with mock.patch.object(self.script, "call", call), mock.patch.object(self.script, "time", mock.Mock(time=time.time)):
            for wait, args in ((self.script.stop_engine, ()), (self.script.wait_job, ("1",))):
                with self.subTest(wait=wait.__name__):
                    with self.assertRaises(self.script.CliError) as raised:
                        wait({}, *args)
                    self.assertEqual(str(raised.exception), supervisor.CARD_STUCK)

    def test_tuning_jobs_of_a_picture_family_and_of_a_clip_family(self):
        script = self.script
        pictures = script.tuning_jobs("qwen_image21")
        self.assertEqual([[p["width"], p["height"]] for p in pictures], media.FAMILIES["qwen_image21"]["sizes"])
        self.assertTrue(all("frames" not in p for p in pictures))
        # a clip family: one clip at its default size and length, whose GEMM shapes are the ones the user's clips meet
        (clip,) = script.tuning_jobs("ltx25")
        self.assertEqual((clip["width"], clip["height"], clip["frames"]), (1280, 704, 121))
        self.assertEqual([(p["width"], p["height"], p["frames"]) for p in script.tuning_jobs("ltx25", "1280x704,704x1280", "121,241")],
                         [(1280, 704, 121), (1280, 704, 241), (704, 1280, 121), (704, 1280, 241)])
        with self.assertRaises(script.CliError):
            script.tuning_jobs("qwen_image21", frames="121")  # pictures have no length
        with self.assertRaises(script.CliError):
            script.tuning_jobs("ltx25", frames="120")  # off the VAE's 8k+1 grid: refused before any engine stops


class TuneComfyuiMainTest(unittest.TestCase):
    """scripts/tune-comfyui.py's main() against a fake launcher API: which families it tunes, the flag it writes for each,
    the engine stops around them, the flag removed in every case, and a rejected table moved aside first."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.state = os.path.join(self.dir, "state")
        self.python = fake_torch_venv(self.dir)
        self.script = tune_comfyui_script()
        self.calls, self.flags = [], []
        self.models = [{"id": "qwen-1", "media": {"family": "qwen_image21", "engine": "comfyui", "problems": []}},
                       {"id": "qwen-2", "media": {"family": "qwen_image21", "engine": "comfyui", "problems": []}},
                       {"id": "ltx-1", "media": {"family": "ltx25", "engine": "comfyui", "problems": []}},
                       {"id": "h3-1", "media": {"family": "minimax_h3", "engine": "sdcpp", "problems": []}}]
        self.fail_post = False

    def tearDown(self):
        self.tmp.cleanup()

    def call(self, config_, method, path, body=None, timeout=30):
        self.calls.append((method, path, (body or {}).get("model_id")))
        if path == "/api/models":
            return 200, {"models": self.models}
        if path == "/api/engine/stop":
            return 200, {}
        if path == "/api/status":
            return 200, {"engine": {"state": "stopped"}}
        if path == "/api/hardware":  # the launcher's reading names the table's GPU architecture
            return 200, {"gpus": [{"index": 0, "gfx": "gfx1100"}], "gpu": 0}
        if method == "POST" and path == "/api/media/jobs":
            if self.fail_post:
                raise self.script.CliError("the launcher refused the job")
            with open(os.path.join(self.state, "comfyui", "tunableop", "tuning")) as stream:
                self.flags.append(stream.read())
            return 200, {"job": {"id": "0123456789abcdef", "state": "waiting"}}
        return 200, {"job": {"id": "0123456789abcdef", "state": "done"}}

    def run_main(self, *argv, switch=None):
        conf = os.path.join(self.dir, "config.json")
        with open(conf, "w") as stream:
            json.dump({"state_dir": self.state, "data_dir": os.path.join(self.dir, "data"),
                       "comfyui": {"python": self.python, **({"tunableop": switch} if switch is not None else {})}}, stream)
        loaded = config.load({}, env={}, file_path=conf)
        clock = mock.Mock(time=time.time, strftime=time.strftime, gmtime=time.gmtime)  # sleep is a no-op
        out = io.StringIO()
        with mock.patch.object(self.script, "call", self.call), mock.patch.object(self.script, "time", clock), \
                mock.patch.object(self.script.signal, "signal") as handlers, \
                mock.patch.object(self.script.config_module, "load", return_value=loaded), \
                mock.patch.object(sys, "argv", ["tune-comfyui.py", "--config", conf, *argv]), \
                mock.patch("sys.stdout", out), mock.patch("sys.stderr", io.StringIO()):
            code = self.script.main()
        self.handled = {call_args[0][0] for call_args in handlers.call_args_list}
        return code, out.getvalue()

    def flag_families(self):
        """The families of the flags the jobs saw; each flag names this process (the script ran in it) and its start."""
        start = process_start(os.getpid())
        for text in self.flags:
            family, pid, started = text.split()
            self.assertEqual((int(pid), int(started)), (os.getpid(), start))
        return [text.split()[0] for text in self.flags]

    def table(self, family):
        return os.path.join(self.state, "comfyui", "tunableop", "%s-gfx1100-torch-2.14.1+rocm7.2-0.csv" % family)

    def test_without_a_model_it_tunes_only_the_families_whose_switch_is_on(self):
        code, out = self.run_main()  # the default switch: Qwen-Image-2.1 on, LTX-2.5 off
        self.assertEqual(code, 0)
        posts = [c for c in self.calls if c[:2] == ("POST", "/api/media/jobs")]
        self.assertEqual([c[2] for c in posts], ["qwen-1"] * len(media.FAMILIES["qwen_image21"]["sizes"]))  # the first of the family
        self.assertEqual(set(self.flag_families()), {"qwen_image21"})  # the flag names the family being tuned
        self.assertEqual(self.handled, {signal.SIGTERM, signal.SIGHUP})  # the flag goes on both (the terminal closed too)
        stops = [i for i, c in enumerate(self.calls) if c[1] == "/api/engine/stop"]
        self.assertEqual(len(stops), 2)
        self.assertLess(stops[0], self.calls.index(posts[0]))  # stopped before, so the next start tunes
        self.assertGreater(stops[1], self.calls.index(posts[-1]))  # and after, which ends the tuning start
        self.assertFalse(os.path.exists(os.path.join(self.state, "comfyui", "tunableop", "tuning")))
        self.assertIn("%s: 0 tuned shapes" % self.table("qwen_image21"), out)
        self.calls, self.flags = [], []
        code, out = self.run_main(switch={"qwen_image21": True, "ltx25": True})  # both on: one family after the other
        self.assertEqual([c[2] for c in self.calls if c[:2] == ("POST", "/api/media/jobs")],
                         ["qwen-1"] * len(media.FAMILIES["qwen_image21"]["sizes"]) + ["ltx-1"])
        self.assertEqual(self.flag_families()[-1], "ltx25")
        self.assertEqual(len([c for c in self.calls if c[1] == "/api/engine/stop"]), 4)
        self.calls = []
        code, _ = self.run_main(switch={"qwen_image21": False})
        self.assertEqual((code, [c for c in self.calls if c[0] == "POST"]), (1, []))  # nothing on: no engine stops

    def test_a_named_model_is_tuned_even_with_its_switch_off(self):
        code, out = self.run_main("--model", "ltx-1", "--frames", "121,241")
        self.assertEqual(code, 0)
        self.assertEqual([c[2] for c in self.calls if c[:2] == ("POST", "/api/media/jobs")], ["ltx-1", "ltx-1"])
        self.assertEqual(self.flag_families(), ["ltx25", "ltx25"])
        self.assertIn("ltx25: its switch is off (config comfyui.tunableop)", out)
        self.calls = []
        self.assertEqual(self.run_main("--model", "h3-1")[0], 1)  # not a ComfyUI model
        self.assertEqual([c for c in self.calls if c[0] == "POST"], [])

    def test_sizes_need_a_model(self):
        with self.assertRaises(SystemExit) as caught:
            self.run_main("--sizes", "1024x1024")
        self.assertEqual(caught.exception.code, 2)
        self.assertEqual(self.calls, [])

    def test_the_flag_goes_when_a_job_fails(self):
        self.fail_post = True
        with self.assertRaises(self.script.CliError):
            self.run_main()
        self.assertFalse(os.path.exists(os.path.join(self.state, "comfyui", "tunableop", "tuning")))

    def test_a_rejected_table_is_moved_aside_before_tuning(self):
        rejected = write_tunableop_table(self.table("qwen_image21"), pt="2.13.0")
        code, out = self.run_main()
        self.assertEqual(code, 0)
        aside = "%s.rejected-%s" % (rejected, time.strftime("%Y-%m-%d", time.gmtime()))
        self.assertTrue(os.path.exists(aside))
        self.assertFalse(os.path.exists(rejected))  # the tuning starts a table with this PyTorch's validators
        self.assertIn("moved to %s" % aside, out)
        good = write_tunableop_table(self.table("qwen_image21"))  # one that serves keeps its rows and gets more
        self.run_main()
        self.assertTrue(os.path.exists(good))


class WebSocketTest(unittest.TestCase):
    def test_the_handshake_answer_of_rfc_6455(self):
        # the example of RFC 6455 section 1.3: client and fake share the GUID, so only this catches a wrong one
        accept = base64.b64encode(hashlib.sha1(b"dGhlIHNhbXBsZSBub25jZQ==" + mediajobs.WS_GUID.encode()).digest())
        self.assertEqual(accept, b"s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.root = fake_comfyui_root(self.dir)
        path = wan_set(os.path.join(self.dir, "wan"))
        self.model = {"id": "wan-1", "path": path, "descriptor": classify.classify(path)}
        self.state = os.path.join(self.dir, "state")

    def tearDown(self):
        self.tmp.cleanup()

    def test_launch(self):
        adapter = ComfyuiAdapter(sys.executable, self.root, self.state, gpu=1, env={"PYTORCH_TUNABLEOP_ENABLED": "1"})
        self.assertTrue(adapter.is_built())
        spec = adapter.build_launch(self.model, {}, 18130)
        argv = spec.argv
        self.assertEqual(argv[:2], [sys.executable, os.path.join(self.root, "main.py")])
        for flag in ("--offline", "--disable-auto-launch", "--disable-all-custom-nodes"):
            self.assertIn(flag, argv)
        self.assertEqual(argv[argv.index("--whitelist-custom-nodes") + 1], "ComfyUI-GGUF")
        self.assertEqual(argv[argv.index("--listen") + 1], "127.0.0.1")
        self.assertEqual(spec.env_set, {"HIP_VISIBLE_DEVICES": "1", "PYTORCH_TUNABLEOP_ENABLED": "1"})
        (paths_file, text), = spec.files.items()
        self.assertEqual(paths_file, argv[argv.index("--extra-model-paths-config") + 1])
        folder = os.path.join(self.dir, "wan")
        for line in ('  unet: "%s"' % folder, '  clip: "%s"' % os.path.join(folder, "text_encoders"),
                     '  vae: "%s"' % os.path.join(folder, "vae")):
            self.assertIn(line, text.splitlines())
        self.assertTrue(os.path.isdir(os.path.join(self.state, "comfyui", "output")))

    def test_family_flags_come_before_the_config_flags(self):
        path = ltx_set(os.path.join(self.dir, "ltx"))
        model = {"id": "ltx-1", "path": path, "descriptor": classify.classify(path)}
        argv = ComfyuiAdapter(sys.executable, self.root, self.state, extra_args=["--reserve-vram", "6"]).build_launch(
            model, {}, 18130).argv
        flags = media.FAMILIES["ltx25"]["comfyui_args"]
        self.assertEqual(argv[-len(flags) - 2:], flags + ["--reserve-vram", "6"])
        self.assertNotIn("--reserve-vram", ComfyuiAdapter(sys.executable, self.root, self.state).build_launch(
            self.model, {}, 18130).argv)  # Wan2.2 has no flags of its own

    def test_paths_file_of_ltx25_names_each_folder_once(self):
        path = ltx_set(os.path.join(self.dir, "ltx"))
        model = {"id": "ltx-1", "path": path, "descriptor": classify.classify(path)}
        text = ComfyuiAdapter(sys.executable, self.root, self.state).paths_file(model)
        folder = os.path.join(self.dir, "ltx")
        self.assertEqual(text.splitlines(), [
            "firemine:", '  diffusion_models: "%s"' % folder, '  unet: "%s"' % folder,
            '  text_encoders: "%s"' % os.path.join(folder, "text_encoders"),
            '  clip: "%s"' % os.path.join(folder, "text_encoders"), '  vae: "%s"' % os.path.join(folder, "vae"),
            '  latent_upscale_models: "%s"' % os.path.join(folder, "latent_upscale_models")])

    def tunable(self, tunableop=None, gfx="gfx1100", **kwargs):
        """An adapter whose venv has PyTorch 2.14.1+rocm7.2 (fake_torch_venv) on a GPU of architecture `gfx`."""
        python = fake_torch_venv(self.dir, **kwargs)
        return ComfyuiAdapter(python, self.root, self.state, tunableop=tunableop, gfx_of=lambda gpu: gfx)

    def table(self, family, gfx="gfx1100", torch="2.14.1+rocm7.2"):
        return os.path.join(self.state, "comfyui", "tunableop", "%s-%s-torch-%s-%%d.csv" % (family, gfx, torch))

    def test_tunableop_follows_the_config_switch_and_only_with_a_table_that_serves(self):
        path = qwen_image_set(os.path.join(self.dir, "qwen"))
        qwen = {"id": "qwen-1", "path": path, "descriptor": classify.classify(path)}
        path = ltx_set(os.path.join(self.dir, "ltx"))
        ltx = {"id": "ltx-1", "path": path, "descriptor": classify.classify(path)}
        adapter = self.tunable(config.defaults()["comfyui"]["tunableop"])
        self.assertEqual(adapter.table("qwen_image21"), self.table("qwen_image21"))  # named by what validates it
        # switch on, no table yet: TunableOp off (no "enabled, empty table" start), and the log and the matrix say why
        spec = adapter.build_launch(qwen, {}, 18130)
        self.assertNotIn("PYTORCH_TUNABLEOP_ENABLED", spec.env)
        (note,) = spec.notes
        self.assertTrue(note.startswith("PyTorch TunableOp off for qwen_image21: no table %s" % (self.table("qwen_image21") % 0)), note)
        warned = adapter.tunableop_problem("qwen_image21")
        self.assertEqual(warned["code"], "tunableop_table")
        self.assertIn("scripts/tune-comfyui.py", warned["message"])
        write_tunableop_table(self.table("qwen_image21") % 0)
        spec = adapter.build_launch(qwen, {}, 18130)
        self.assertEqual((spec.env["PYTORCH_TUNABLEOP_ENABLED"], spec.env["PYTORCH_TUNABLEOP_TUNING"]), ("1", "0"))  # frozen
        self.assertEqual(spec.env["PYTORCH_TUNABLEOP_FILENAME"], self.table("qwen_image21"))
        self.assertNotIn("PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS", spec.env)
        self.assertEqual((spec.notes, adapter.tunableop_problem("qwen_image21")), ([], None))
        # LTX-2.5's switch is off by default: not even its table turns it on, and the matrix has nothing to say
        write_tunableop_table(self.table("ltx25") % 0)
        spec = adapter.build_launch(ltx, {}, 18130)
        self.assertNotIn("PYTORCH_TUNABLEOP_ENABLED", spec.env)
        self.assertEqual((spec.notes, adapter.tunableop_problem("ltx25")), ([], None))
        self.assertNotIn("PYTORCH_TUNABLEOP_ENABLED", adapter.build_launch(self.model, {}, 18130).env)  # Wan2.2: not named
        on = self.tunable({"ltx25": True}).build_launch(ltx, {}, 18130).env  # the user's yes, in the config
        self.assertEqual((on["PYTORCH_TUNABLEOP_ENABLED"], on["PYTORCH_TUNABLEOP_FILENAME"]), ("1", self.table("ltx25")))
        off = ComfyuiAdapter(adapter.python, self.root, self.state, env={"PYTORCH_TUNABLEOP_ENABLED": "0"},
                             tunableop={"qwen_image21": True}, gfx_of=lambda gpu: "gfx1100")
        self.assertEqual(off.build_launch(qwen, {}, 18130).env["PYTORCH_TUNABLEOP_ENABLED"], "0")  # the config's env wins

    def test_a_table_for_another_pytorch_or_gpu_is_not_used_and_is_reported(self):
        path = qwen_image_set(os.path.join(self.dir, "qwen"))
        qwen = {"id": "qwen-1", "path": path, "descriptor": classify.classify(path)}
        old = write_tunableop_table(self.table("qwen_image21") % 0)
        # PyTorch upgraded: the new wheel's name has no table, the old one stays as it was and is named in the warning
        upgraded = self.tunable({"qwen_image21": True}, version="2.15.0+rocm7.3", hip="7.3.10000")
        spec = upgraded.build_launch(qwen, {}, 18130)
        self.assertNotIn("PYTORCH_TUNABLEOP_ENABLED", spec.env)
        problem = upgraded.tunableop_problem("qwen_image21")["message"]
        reason = "no table %s for this PyTorch and GPU (the family's tables %s are named for another PyTorch or GPU)" % (
            self.table("qwen_image21", torch="2.15.0+rocm7.3") % 0, os.path.basename(old))
        self.assertIn(reason, problem)
        self.assertIn(reason, spec.notes[0])  # the log says the same
        # another card: a table of its own (the arch is a validator too)
        self.assertEqual(self.tunable({"qwen_image21": True}, gfx="gfx1201").table("qwen_image21"),
                         self.table("qwen_image21", gfx="gfx1201"))
        # a table under this PyTorch's name whose validators say otherwise (a copy, a rename): PyTorch would reject it
        write_tunableop_table(self.table("qwen_image21") % 0, pt="2.13.0", hip="701")
        adapter = self.tunable({"qwen_image21": True})
        spec = adapter.build_launch(qwen, {}, 18130)
        self.assertNotIn("PYTORCH_TUNABLEOP_ENABLED", spec.env)
        problem = adapter.tunableop_problem("qwen_image21")["message"]
        self.assertIn("PT_VERSION 2.13.0, not 2.14.1; HIP_VERSION 701, not 702", problem)
        self.assertIn("PyTorch rejects all of it", problem)
        # a GPU or a PyTorch that cannot be read: no table can be named, TunableOp off, said in the log and in the matrix
        for unknown in (ComfyuiAdapter(adapter.python, self.root, self.state, tunableop={"qwen_image21": True}),
                        ComfyuiAdapter(sys.executable, self.root, self.state, tunableop={"qwen_image21": True},
                                       gfx_of=lambda gpu: "gfx1100")):  # no GPU reading; no torch/version.py
            spec = unknown.build_launch(qwen, {}, 18130)
            self.assertNotIn("PYTORCH_TUNABLEOP_ENABLED", spec.env)
            self.assertIn("no table can be named", spec.notes[0])
            warned = unknown.tunableop_problem("qwen_image21")
            self.assertEqual(warned["code"], "tunableop_table")
            self.assertIn("is unknown, so no table can be named", warned["message"])
        self.assertIsNone(ComfyuiAdapter(sys.executable, self.root, self.state).tunableop_problem("qwen_image21"))  # switch off

    def test_a_table_with_the_old_name_is_named_in_the_warning(self):
        """Before 2026-12-22 the table was <family>-0.csv: the warning says to rename it when it serves this PyTorch and GPU."""
        legacy = write_tunableop_table(os.path.join(self.state, "comfyui", "tunableop", "qwen_image21-0.csv"))
        adapter = self.tunable({"qwen_image21": True})
        problem = adapter.tunableop_problem("qwen_image21")["message"]
        self.assertIn("qwen_image21-0.csv has the launcher's old name and its validator lines match this PyTorch and GPU: "
                      "rename it to %s" % os.path.basename(self.table("qwen_image21") % 0), problem)
        self.assertNotIn("another PyTorch", problem)
        write_tunableop_table(legacy, pt="2.13.0")
        self.assertIn("qwen_image21-0.csv has the launcher's old name and is for another PyTorch or GPU",
                      adapter.tunableop_problem("qwen_image21")["message"])
        os.rename(legacy, self.table("qwen_image21") % 0)
        write_tunableop_table(self.table("qwen_image21") % 0)  # renamed, and it serves: no warning
        self.assertIsNone(adapter.tunableop_problem("qwen_image21"))

    def test_the_tuning_flag_tunes_only_the_family_it_names(self):
        path = qwen_image_set(os.path.join(self.dir, "qwen"))
        qwen = {"id": "qwen-1", "path": path, "descriptor": classify.classify(path)}
        path = ltx_set(os.path.join(self.dir, "ltx"))
        ltx = {"id": "ltx-1", "path": path, "descriptor": classify.classify(path)}
        adapter = self.tunable({"qwen_image21": True, "ltx25": False})
        write_tunableop_table(self.table("qwen_image21") % 0)
        flag = os.path.join(self.state, "comfyui", "tunableop", "tuning")  # scripts/tune-comfyui.py's
        with open(flag, "w") as stream:  # a live tuner: this process
            stream.write(tuning_flag_text("ltx25", os.getpid()))
        tuning = adapter.build_launch(ltx, {}, 18130)  # its switch is off: the tuning is asked for by name
        self.assertEqual((tuning.env["PYTORCH_TUNABLEOP_ENABLED"], tuning.env["PYTORCH_TUNABLEOP_TUNING"]), ("1", "1"))
        self.assertEqual(tuning.env["PYTORCH_TUNABLEOP_FILENAME"], self.table("ltx25"))  # a new table: no file needed
        self.assertEqual((tuning.env["PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS"],
                          tuning.env["PYTORCH_TUNABLEOP_MAX_TUNING_ITERATIONS"]), ("5", "10"))  # the cap of a tuning start
        self.assertEqual(tuning.notes, [])
        frozen = adapter.build_launch(qwen, {}, 18130).env  # a Qwen-Image picture meanwhile does not tune
        self.assertEqual(frozen["PYTORCH_TUNABLEOP_TUNING"], "0")
        self.assertNotIn("PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS", frozen)
        warned = adapter.tunableop_problem("ltx25")  # the matrix says so while the tuner lives, whatever the switch
        self.assertEqual(warned["code"], "tunableop_tuning")
        self.assertIn("(process %d) is tuning ltx25" % os.getpid(), warned["message"])
        self.assertIsNone(adapter.tunableop_problem("qwen_image21"))
        with open(flag, "w") as stream:
            stream.write(tuning_flag_text("qwen_image21", os.getpid()))
        self.assertEqual(adapter.build_launch(qwen, {}, 18130).env["PYTORCH_TUNABLEOP_TUNING"], "1")
        self.assertEqual(adapter.tunableop_problem("qwen_image21")["code"], "tunableop_tuning")
        self.assertNotIn("PYTORCH_TUNABLEOP_ENABLED", adapter.build_launch(ltx, {}, 18130).env)
        write_tunableop_table(self.table("qwen_image21") % 0, pt="2.13.0")  # never tune under another PyTorch's validators
        spec = adapter.build_launch(qwen, {}, 18130)
        self.assertNotIn("PYTORCH_TUNABLEOP_ENABLED", spec.env)
        self.assertIn("PyTorch rejects all of it", spec.notes[0])
        open(flag, "w").close()  # an empty flag names no family, and goes
        spec = adapter.build_launch(ltx, {}, 18130)
        self.assertNotIn("PYTORCH_TUNABLEOP_TUNING", spec.env)
        self.assertEqual(spec.notes, ["PyTorch TunableOp: the tuning flag %s could not be read: removed, no start tunes" % flag])
        self.assertFalse(os.path.exists(flag))

    def test_a_tuning_flag_whose_process_is_gone_is_ignored_and_removed(self):
        """scripts/tune-comfyui.py killed (SIGKILL, a power loss) leaves its flag: once its process is gone the family's
        starts do not tune (LTX-2.5 would tune with its switch off), the matrix has no tuning to report, and the next
        start removes the flag with a note."""
        path = ltx_set(os.path.join(self.dir, "ltx"))
        ltx = {"id": "ltx-1", "path": path, "descriptor": classify.classify(path)}
        adapter = self.tunable({"qwen_image21": True, "ltx25": False})
        flag = os.path.join(self.state, "comfyui", "tunableop", "tuning")
        os.makedirs(os.path.dirname(flag), exist_ok=True)
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        started = None
        while started is None and child.poll() is None:
            started = process_start(child.pid)
        child.wait()
        own = int(tuning_flag_text("ltx25", os.getpid()).split()[2])
        for text in ("ltx25 %d %d\n" % (child.pid, started or 1),  # a process that ended
                     "ltx25 %d %d\n" % (os.getpid(), own + 1)):  # a live pid with another start time: a later process
            with self.subTest(flag=text):
                with open(flag, "w") as stream:
                    stream.write(text)
                self.assertEqual(adapter.tuning_family(), None)
                self.assertIsNone(adapter.tunableop_problem("ltx25"))
                self.assertTrue(os.path.exists(flag))  # the matrix only reads it
                spec = adapter.build_launch(ltx, {}, 18130)
                self.assertNotIn("PYTORCH_TUNABLEOP_ENABLED", spec.env)
                self.assertEqual(spec.notes, ["PyTorch TunableOp: the tuning flag of ltx25 was left by process %d, which is gone "
                                              "(scripts/tune-comfyui.py did not end cleanly): removed, no start tunes"
                                              % int(text.split()[1])])
                self.assertFalse(os.path.exists(flag))

    def test_the_switch_names_comfyui_families_with_true_or_false(self):
        for switch in ({"wan22": True}, {"minimax_h3": True}, {"ltx25": "yes"}):  # unknown, stable-diffusion.cpp's, not a bool
            with self.subTest(switch=switch), self.assertRaises(ValueError):
                ComfyuiAdapter(sys.executable, self.root, self.state, tunableop=switch)
        self.assertEqual(config.defaults()["comfyui"]["tunableop"], {"qwen_image21": True, "ltx25": False})

    def test_env_null_removes_and_missing_node_is_not_built(self):
        adapter = ComfyuiAdapter(sys.executable, self.root, self.state, env={"HIP_VISIBLE_DEVICES": None})
        self.assertNotIn("HIP_VISIBLE_DEVICES", adapter.build_launch(self.model, {}, 18130).env)
        shutil.rmtree(os.path.join(self.root, "custom_nodes", "ComfyUI-GGUF"))
        self.assertFalse(adapter.is_built())

    def test_ready_only_when_comfyui_answers(self):
        adapter = ComfyuiAdapter(sys.executable, self.root, self.state)
        port = helpers_free_port()
        self.assertFalse(adapter.is_ready(port, timeout=0.2))
        server = fake_comfyui.serve(port, fake_comfyui.FakeComfy(self.dir))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            self.assertTrue(adapter.is_ready(port))
        finally:
            server.shutdown()
            server.server_close()


class PatchRecordTest(unittest.TestCase):
    """scripts/build-comfyui.sh writes the names of the patches it applied to firemine-patches.txt in ComfyUI's checkout, which the
    adapter reads for the matrix's memory gate. The script runs here with a git that finds every checkout at its pin, a uv and a
    venv python that do nothing, and the repository's own patches."""

    REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    SCRIPT = os.path.join(REPO, "scripts", "build-comfyui.sh")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        with open(self.SCRIPT, encoding="utf-8") as handle:
            text = handle.read()
        pins = {name: re.search(r"(?m)^%s=([0-9a-f]{40})$" % name, text).group(1) for name in ("COMFYUI_PIN", "GGUF_NODE_PIN")}
        tools = os.path.join(self.dir, "tools")
        os.makedirs(tools)
        self.tool("git", tools, "#!/bin/bash\n[[ $1 == -C ]] && { dir=$2; shift 2; }\ncase $1 in\n"
                  "rev-parse) [[ $dir == */ComfyUI-GGUF ]] && echo %s || echo %s ;;\n"
                  "apply) [[ -n ${FAIL_PATCH:-} && $* == *$FAIL_PATCH* ]] && exit 1; exit 0 ;;\nesac\nexit 0\n"
                  % (pins["GGUF_NODE_PIN"], pins["COMFYUI_PIN"]))
        self.tool("uv", tools, "#!/bin/sh\nexit 0\n")
        self.tool("python", os.path.join(self.dir, "data", "firemine", "venv-comfyui", "bin"), "#!/bin/sh\necho torch 2.14.1+rocm7.2\n")
        self.root = os.path.join(self.dir, "cache", "firemine", "comfyui")
        os.makedirs(os.path.join(self.root, "custom_nodes", "ComfyUI-GGUF"))
        self.record = os.path.join(self.root, "firemine-patches.txt")
        self.env = {**os.environ, "PATH": tools + os.pathsep + os.environ["PATH"], "LC_ALL": "C",
                    "XDG_CACHE_HOME": os.path.join(self.dir, "cache"), "XDG_DATA_HOME": os.path.join(self.dir, "data")}

    def tearDown(self):
        self.tmp.cleanup()

    def tool(self, name, directory, text):
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, name), "w") as handle:
            handle.write(text)
        os.chmod(os.path.join(directory, name), 0o755)

    def run_script(self, *args, **env):
        return subprocess.run(["bash", self.SCRIPT, *args], env={**self.env, **env}, capture_output=True, text=True, timeout=60)

    def test_a_complete_run_records_every_patch_it_applied(self):
        patches = sorted(os.listdir(os.path.join(self.REPO, "scripts", "comfyui-patches")))
        expected = [n for n in patches if re.match(r"ComfyUI-[0-9].*\.patch$", n)] + \
            [n for n in patches if re.match(r"ComfyUI-GGUF-[0-9].*\.patch$", n)]
        self.assertTrue(any(n.startswith("ComfyUI-GGUF-") for n in expected))
        done = self.run_script()
        self.assertEqual(done.returncode, 0, done.stderr)
        with open(self.record, encoding="utf-8") as handle:
            self.assertEqual(handle.read().splitlines(), expected)
        adapter = ComfyuiAdapter(sys.executable, self.root, os.path.join(self.dir, "state"))
        self.assertEqual(adapter.patches(), frozenset(expected))
        check = self.run_script("--check")
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertIn("patches: " + " ".join(expected), check.stdout.splitlines())

    def test_a_run_that_fails_leaves_no_record(self):
        with open(self.record, "w") as handle:
            handle.write("ComfyUI-GGUF-0004-mmap-home.patch\nComfyUI-GGUF-0005-staged-host-to-device.patch\n")
        adapter = ComfyuiAdapter(sys.executable, self.root, os.path.join(self.dir, "state"))
        self.assertTrue(matrix.COMFYUI_STAGED_PATCHES <= adapter.patches())
        done = self.run_script(FAIL_PATCH="ComfyUI-GGUF-0002")
        self.assertNotEqual(done.returncode, 0)
        self.assertFalse(os.path.exists(self.record))
        self.assertEqual(adapter.patches(), frozenset())  # a build that says nothing: the rule of every file
        self.assertIn("patches: no record", self.run_script("--check").stdout)

    def test_an_environment_whose_python_is_gone_is_made_again(self):
        """uv makes no environment in a folder that is there: it replaces one with --clear, and what is no environment any more only with --force too (uv 0.12.24)."""
        self.tool("uv", os.path.join(self.dir, "tools"), r"""#!/bin/bash
[[ $1 == venv ]] || exit 0
folder=${*: -1}
if [[ -d $folder ]]; then
    [[ $* == *--clear* ]] || { echo "cause: A virtual environment already exists at: $folder" >&2; exit 2; }
    [[ -f $folder/pyvenv.cfg || $* == *--force* ]] || { echo "cause: uv will not clear a directory that is not a virtual environment" >&2; exit 2; }
    rm -r "$folder"
fi
mkdir -p "$folder/bin"
touch "$folder/pyvenv.cfg"
cp "$NEW_PYTHON" "$folder/bin/python"
""")
        venv, new_python = os.path.join(self.dir, "data", "firemine", "venv-comfyui"), os.path.join(self.dir, "python3.12")
        python, config, package = (os.path.join(venv, *names) for names in (("bin", "python"), ("pyvenv.cfg",), ("lib", "package")))
        shutil.move(python, new_python)
        for state, happens, kept in (("its Python runs", lambda: shutil.copy(new_python, python), True),
                                     ("the Python that it links to was removed", lambda: os.symlink(os.path.join(self.dir, "uv", "python3.12"), python), False),
                                     ("somebody began to delete the folder", lambda: os.unlink(config), False),
                                     ("there is no folder", lambda: shutil.rmtree(venv), False)):
            with self.subTest(state):
                shutil.rmtree(venv)
                for path in (os.path.dirname(python), os.path.dirname(package)):
                    os.makedirs(path)
                for path in (config, package):
                    open(path, "w").close()
                happens()
                done = self.run_script(NEW_PYTHON=new_python)
                self.assertEqual((done.returncode, os.access(python, os.X_OK), os.path.exists(package)), (0, True, kept), done.stderr)


class SdcppAdapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        path = h3_set(os.path.join(self.dir, "h3"))
        self.model = {"id": "h3-1", "path": path, "descriptor": classify.classify(path)}
        self.server = fake_sdcpp_server(self.dir)

    def tearDown(self):
        self.tmp.cleanup()

    def test_launch(self):
        adapter = SdcppAdapter(self.server, gpu=0, extra_args=["--vae-tiling"])
        self.assertTrue(adapter.is_built())
        argv = adapter.build_launch(self.model, {}, 18140).argv
        self.assertEqual(argv[:5], [self.server, "--listen-ip", "127.0.0.1", "--listen-port", "18140"])
        folder = os.path.join(self.dir, "h3")
        for flag, path in (("--diffusion-model", "minimax_h3_fl2va_pruned-Q4_K.gguf"),
                           ("--llm", "text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf"),
                           ("--vae", "vae/minimax_h3_video_vae_fp16.safetensors"),
                           ("--audio-vae", "vae/minimax_h3_audio_vae_fp32.safetensors")):
            self.assertEqual(argv[argv.index(flag) + 1], os.path.join(folder, path))
        self.assertEqual(argv[-4:], ["--offload-to-cpu", "--flash-attn", "on", "--vae-tiling"])
        self.assertFalse(SdcppAdapter(os.path.join(self.dir, "missing")).is_built())

    def test_ready_once_it_answers_capabilities(self):
        adapter = SdcppAdapter(self.server)
        port = helpers_free_port()
        self.assertFalse(adapter.is_ready(port, timeout=0.2))
        server = fake_sdcpp.serve(port, fake_sdcpp.FakeSdcpp())
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            self.assertTrue(adapter.is_ready(port))
        finally:
            server.shutdown()
            server.server_close()


def helpers_free_port() -> int:
    return supervisor.free_port(ports.port_base("comfyui"))


class FakeSupervisor:
    stop_grace_s = 1
    stop_wait_s = 91

    def __init__(self, port, engine="comfyui"):
        self.port = port
        self.engine = engine
        self.state = "ready"
        self.model_id = "m"
        self.started_at = 1.0
        self.stops = 0
        self.error = None
        self.exit = None  # how the engine ended (supervisor.exit_record), once it has
        self.told = False  # Supervisor.told_to_stop

    def status(self):
        return {"engine": self.engine, "state": self.state, "port": self.port, "model_id": self.model_id,
                "started_at": self.started_at, "error": self.error, "exit": self.exit}

    def told_to_stop(self):
        return self.told

    def stop(self, wait=False, timeout=None):  # the next switch_model starts a new engine
        self.stops += 1
        self.started_at += 1


def lacks_memory(files: float = 39.9, vram: float = 21.6, ram: float = 8.5) -> httpd.ApiError:
    """What App.start_plan raises for a model that the memory gate alone refuses (matrix.evaluate_media, kind `resource`)."""
    message = "%.1f GiB of model files for %.1f GiB of VRAM and %.1f GiB of RAM" % (files, vram, ram)
    return httpd.ApiError(400, "no_eligible_engine", "No engine can run this model: ...",
                          resource=[matrix.gate("memory", False, message, "resource", files_gib=files, vram_gib=vram, ram_gib=ram)])


class FakeApp:
    """What MediaJobs uses of httpd.App: registry, supervisor, adapters, switch_model, the GPU's holder, when the engine was
    last used and the hardware reading. While `reserved` names a holder the GPU is reserved: switch_model waits and asks `gone`, as App's does. A
    load (`switched`) waits while `release` is clear (a job held in `loading`, with others behind it), and the models in
    `fail` do not load. `before_switch` runs as switch_model begins. `ports` has the port of each media engine, for a test with both."""

    def __init__(self, directory, port):
        self.registry = registry.Registry(os.path.join(directory, "data"))
        self.supervisor = FakeSupervisor(port)
        self.adapters = {"comfyui": ComfyuiAdapter(sys.executable, directory, os.path.join(directory, "state"))}
        self.switched = []
        self.vram = 1000
        self.release = threading.Event()
        self.release.set()
        self.fail, self.fail_with = set(), None  # the models that do not load, and the ApiError they give (launch_failed)
        self._reserved, self.ended = None, None
        self.before_switch = lambda: None
        self.logged = []  # the launcher's log lines
        self.ports = {}
        self._used, self.used_at = False, None

    def log(self, text):
        self.logged.append(text)

    @property
    def used(self):
        """A /v1 request is served."""
        return self._used

    @used.setter
    def used(self, used):  # when the last one ended is remembered, as Handler._proxy does
        if self._used and not used:
            self.used_at = time.monotonic()
        self._used = used

    def engine_last_used(self):
        return time.monotonic() if self.used or self.supervisor.state in ("starting", "stopping") else self.used_at

    def switch_model(self, model_id, gone=None):
        self.before_switch()
        while True:
            if gone is not None and gone():
                raise httpd.ClientGone()
            if self.reserved is None:
                break
            time.sleep(0.05)
        self.switched.append(model_id)
        self.release.wait(helpers.patient(10))
        if model_id in self.fail:
            raise self.fail_with or httpd.ApiError(502, "launch_failed", "%s did not load" % model_id)
        engine = self.registry.get(model_id)["descriptor"]["media"]["engine"]
        self.supervisor.model_id, self.supervisor.engine, self.supervisor.port = model_id, engine, self.ports.get(engine, self.supervisor.port)

    @property
    def reserved(self):
        return self._reserved

    @reserved.setter
    def reserved(self, by):  # a reservation that ends is remembered, as App._end_reservation does
        if by is None and self._reserved is not None:
            self.ended = (self._reserved, time.monotonic())
        self._reserved = by

    def reservation_ended(self):
        return self.ended

    def _gpu_busy(self):
        return None if self.reserved is None else ("gpu_reserved", "the GPU is reserved by %s: a series" % self.reserved)

    def gpu_reservation(self):
        return None if self.reserved is None else {"by": self.reserved, "reason": "a series"}

    def hardware_fn(self):
        self.vram += 100
        return {"gpus": [{"index": 0, "vram_used_mib": self.vram}]}


class JobsTest(unittest.TestCase):
    mode = "ok"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.port = helpers_free_port()
        self.app = FakeApp(self.dir, self.port)
        self.output = self.app.adapters["comfyui"].work_dir("output")
        self.comfy = fake_comfyui.FakeComfy(self.output, self.mode, steps=4)
        self.server = fake_comfyui.serve(self.port, self.comfy)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        for name, path in (("image", qwen_image_set(os.path.join(self.dir, "q"))),
                           ("video", wan_set(os.path.join(self.dir, "w")))):
            setattr(self, name, self.app.registry.add(classify.classify(path))["id"])
        self.jobs = mediajobs.MediaJobs(self.app, os.path.join(self.dir, "data"))

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def finished(self, job, timeout=10.0):
        """Job `job` (its view) once it has finished."""
        self.assertTrue(helpers.wait_until(lambda: self.jobs.job(job["id"])["state"] in mediajobs.FINISHED, timeout))
        return self.jobs.job(job["id"])

    def test_a_picture(self):
        job = self.jobs.submit(self.image, {"prompt": "a red bike", "width": 1344, "height": 768})
        self.assertEqual((job["state"], job["position"], job["kind"], job["created_at"]), ("waiting", 1, "image", None))
        job = self.finished(job)
        self.assertEqual(job["state"], "done", job["error"])
        self.assertLessEqual(job["submitted_at"], job["created_at"])
        self.assertEqual(self.app.switched, [self.image])
        item = job["item"]
        self.assertEqual(self.jobs.history(), [item])
        self.assertEqual((item["mime"], item["params"]["width"], item["params"]["steps"]), ("image/png", 1344, 25))
        self.assertIsInstance(item["params"]["seed"], int)
        self.assertGreater(item["peak_vram_mib"], item["idle_vram_mib"])
        with open(self.jobs.file_path(item["file"]), "rb") as stream:
            self.assertTrue(stream.read().startswith(b"\x89PNG"))
        graph = self.comfy.prompts[0]["prompt"]
        self.assertEqual((graph["5"]["inputs"]["prompt"], graph["7"]["inputs"]["seed"]), ("a red bike", item["params"]["seed"]))
        self.assertEqual(os.listdir(os.path.join(self.output, "firemine")), [])  # ComfyUI's copy is gone

    def test_a_picture_with_subject_images(self):
        if self.mode != "ok":  # the subclasses check failures; the upload path is checked once, here
            return
        png = b"\x89PNG\r\n\x1a\n" + b"\1" * 64
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        job = self.jobs.submit(self.image, {"prompt": "immagine 1 su una spiaggia", "reference_images": [url]})
        self.assertEqual(job["params"]["reference_images"], [{"mime": "image/png", "bytes": 72}])  # no image data
        job = self.finished(job)
        self.assertEqual(job["state"], "done", job["error"])
        (name, body), = self.comfy.uploads
        self.assertTrue(name.endswith("-1.png") and png in body)
        self.assertEqual(os.listdir(self.comfy.input_dir), [])  # the uploaded image is removed after the job
        graph = self.comfy.prompts[0]["prompt"]
        self.assertEqual((graph["5"]["inputs"]["prompt"], graph["ref0"]["inputs"]["image"]), ("<image1> su una spiaggia", name))
        self.assertEqual(job["item"]["params"]["reference_images"], [{"mime": "image/png", "bytes": 72}])
        self.assertNotIn(url[30:60], json.dumps(self.jobs.history()))

    def test_a_clip_and_the_history(self):
        first = self.finished(self.jobs.submit(self.video, {"prompt": "a fox", "frames": 25, "seed": 3}))
        self.assertEqual(first["state"], "done", first["error"])
        self.assertEqual(first["item"]["mime"], "video/mp4")
        self.assertEqual(self.finished(self.jobs.submit(self.image, {"prompt": "a cat"}))["state"], "done")
        history = self.jobs.history()
        self.assertEqual([i["kind"] for i in history], ["image", "video"])  # newest first
        self.assertTrue(self.jobs.remove(first["item"]["id"]))
        self.assertIsNone(self.jobs.file_path(first["item"]["file"]))
        self.assertEqual(len(self.jobs.history()), 1)
        for name in ("../history.json", ".hidden.png", "a" * 16 + ".exe"):
            self.assertIsNone(self.jobs.file_path(name))

    def test_requests_that_are_refused(self):
        for model, params, code in (("nope", {"prompt": "x"}, "unknown_model"),
                                    (self.image, {"prompt": ""}, "bad_params"),
                                    (self.image, {"prompt": "x", "frames": 49}, "bad_params")):
            with self.assertRaises(mediajobs.MediaError) as caught:
                self.jobs.submit(model, params)
            self.assertEqual(caught.exception.code, code)
        llm = self.app.registry.add(classify.classify(fixtures.small_gguf(self.dir)))["id"]
        with self.assertRaises(mediajobs.MediaError) as caught:
            self.jobs.submit(llm, {"prompt": "x"})
        self.assertEqual(caught.exception.code, "not_a_media_model")


class QueueTest(JobsTest):
    """The queue: jobs in the order they came, their positions, stops by id and of everything, a full queue, a failed
    job that does not stop the next, finished jobs remembered up to a limit, and each node's time."""

    test_a_picture = test_a_picture_with_subject_images = None
    test_a_clip_and_the_history = test_requests_that_are_refused = None

    def held(self):
        """A first job held in `loading` (its engine does not come up until `release` is set). Its load has begun: until then
        the job is `loading` too, but gives the GPU up to a reservation that is asked for."""
        loads = len(self.app.switched)
        self.app.release.clear()
        job = self.jobs.submit(self.image, {"prompt": "first"})
        self.assertTrue(helpers.wait_until(lambda: len(self.app.switched) > loads, 5))
        self.assertEqual(self.jobs.job(job["id"])["state"], "loading")
        return job

    def test_jobs_run_in_the_order_they_came(self):
        first = self.held()
        second = self.jobs.submit(self.video, {"prompt": "second", "frames": 25})
        third = self.jobs.submit(self.image, {"prompt": "third"})
        self.assertEqual([(job["state"], job["position"]) for job in (second, third)], [("waiting", 1), ("waiting", 2)])
        view = self.jobs.overview()
        self.assertEqual((view["job"]["id"], view["job"]["position"], view["job"]["created_at"] is not None),
                         (first["id"], None, True))
        self.assertEqual([(job["id"], job["position"], job["elapsed_s"]) for job in view["queue"]],
                         [(second["id"], 1, None), (third["id"], 2, None)])
        self.assertEqual(self.jobs.job(third["id"])["position"], 2)
        self.assertEqual(self.jobs.busy_model(), self.image)
        self.app.release.set()
        done = [self.finished(job) for job in (first, second, third)]
        self.assertEqual([job["state"] for job in done], ["done"] * 3)
        self.assertEqual(self.app.switched, [self.image, self.video, self.image])
        graphs = [sent["prompt"] for sent in self.comfy.prompts]  # Qwen-Image's prompt is in node 5, Wan's in node 6
        self.assertEqual([graph["5"]["inputs"]["prompt"] if "5" in graph else graph["6"]["inputs"]["text"] for graph in graphs],
                         ["first", "second", "third"])
        for before, after in zip(done, done[1:]):  # one at a time
            self.assertLessEqual(before["finished_at"], after["created_at"])
        self.assertEqual([item["id"] for item in self.jobs.history()], [third["id"], second["id"], first["id"]])
        self.assertEqual(self.jobs.overview(), {"job": self.jobs.job(third["id"]), "queue": [], "paused": None, "failed": []})
        self.assertIsNone(self.jobs.busy_model())

    def test_the_engine_is_kept_for_the_next_waiting_job(self):
        seen, run = [], self.jobs._run

        def watched(job, entry):  # the moment after a job, before the worker takes the next one
            run(job, entry)
            seen.append((self.jobs.job(job["id"])["state"], self.jobs.busy_model()))

        with mock.patch.object(self.jobs, "_run", side_effect=watched):
            self.held()
            second = self.jobs.submit(self.video, {"prompt": "second", "frames": 25})
            self.app.release.set()
            self.finished(second)
            self.assertTrue(helpers.wait_until(lambda: len(seen) == 2, 5))
        self.assertEqual(seen, [("done", self.video), ("done", None)])  # App.switch_model refuses other models meanwhile

    def test_stops_by_id_and_of_everything(self):
        first = self.held()
        second, third, fourth = (self.jobs.submit(self.image, {"prompt": name}) for name in ("b", "c", "d"))
        gone = self.jobs.cancel(second["id"])
        self.assertEqual((gone["id"], gone["state"], gone["message"], gone["position"]),
                         (second["id"], "cancelled", "cancelled", None))
        self.assertEqual([job["position"] for job in self.jobs.overview()["queue"]], [1, 2])
        self.assertEqual(self.jobs.job(first["id"])["state"], "loading")  # the running job goes on
        self.assertEqual(self.jobs.cancel(everything=True)["id"], first["id"])
        self.assertEqual([self.jobs.job(job["id"])["state"] for job in (third, fourth)], ["cancelled", "cancelled"])
        self.assertEqual(self.jobs.overview()["queue"], [])
        self.app.release.set()
        job = self.finished(first)  # stopped once its engine was up
        self.assertEqual((job["state"], job["message"]), ("cancelled", "cancelled"))
        self.assertEqual((self.app.switched, self.comfy.prompts), ([self.image], []))  # the waiting ones never ran
        with self.assertRaises(mediajobs.MediaError) as caught:
            self.jobs.cancel("0" * 16)
        self.assertEqual(caught.exception.code, "not_found")
        self.assertIsNone(self.jobs.job("0" * 16))
        self.assertEqual(self.jobs.cancel(second["id"])["state"], "cancelled")  # a finished job stays as it was

    def test_a_stop_by_id_of_the_running_job_leaves_the_queue(self):
        first = self.held()
        second = self.jobs.submit(self.image, {"prompt": "second"})
        self.assertEqual(self.jobs.cancel(first["id"])["id"], first["id"])
        self.app.release.set()
        self.assertEqual(self.finished(first)["state"], "cancelled")
        self.assertEqual(self.finished(second)["state"], "done")

    def test_a_full_queue_refuses_a_job(self):
        first = self.held()
        with mock.patch.object(mediajobs, "QUEUE_MAX", 2):
            waiting = [self.jobs.submit(self.image, {"prompt": name}) for name in ("b", "c")]
            with self.assertRaises(mediajobs.MediaError) as caught:
                self.jobs.submit(self.image, {"prompt": "d"})
        self.assertEqual(caught.exception.code, "queue_full")
        self.assertEqual(len(self.jobs.overview()["queue"]), 2)
        self.app.release.set()
        self.assertEqual([self.finished(job)["state"] for job in (first, *waiting)], ["done"] * 3)

    def test_a_failed_job_does_not_stop_the_queue(self):
        """A job that cannot run (its model's files are gone) fails, and the next runs."""
        self.app.fail.add(self.image)
        self.app.fail_with = httpd.ApiError(404, "unknown_model", "no usable registered model")
        first = self.held()
        second = self.jobs.submit(self.video, {"prompt": "second", "frames": 25})
        self.app.release.set()
        job = self.finished(first)
        self.assertEqual((job["state"], job["message"]), ("failed", "unknown_model"))
        self.assertEqual(self.finished(second)["state"], "done")
        self.assertEqual(self.app.switched, [self.image, self.video])  # it was tried once

    def test_a_failed_job_stays_in_the_overview_until_it_is_dismissed_and_has_a_line_in_the_log(self):
        self.app.fail.add(self.image)
        self.app.fail_with = httpd.ApiError(404, "unknown_model", "no usable registered model")
        first = self.held()
        second = self.jobs.submit(self.video, {"prompt": "second", "frames": 25})
        self.app.release.set()
        self.assertEqual(self.finished(second)["state"], "done")
        view = self.jobs.overview()  # the job that ran last is the second: the first is not lost behind it
        self.assertEqual([(job["id"], job["message"]) for job in view["failed"]], [(first["id"], "unknown_model")])
        self.assertEqual(view["job"]["id"], second["id"])
        line, = [line for line in self.app.logged if first["id"] in line]
        for part in (self.image, "'first'", "unknown_model"):
            self.assertIn(part, line)
        self.jobs.dismiss(first["id"])
        self.assertEqual(self.jobs.overview()["failed"], [])
        with self.assertRaises(mediajobs.MediaError) as caught:
            self.jobs.dismiss(first["id"])
        self.assertEqual(caught.exception.code, "not_found")

    def hold_load(self, number):
        """The load that is the `number`th from now waits, its job `loading`, until `release` is set again."""
        loads = itertools.count(1)
        self.app.before_switch = lambda: self.app.release.clear() if next(loads) == number else None

    def in_queue(self):
        """The waiting jobs as the page sees them: (id, position, the code of what keeps each)."""
        return [(job["id"], job["position"], (job["paused"] or {}).get("code")) for job in self.jobs.overview()["queue"]]

    def test_an_engine_that_cannot_start_for_want_of_memory_fails_no_job(self):
        """The memory gate refuses every waiting clip within a moment: before, a whole queue failed and lost its images. The jobs wait, in their order,
        for as long as the memory is short (more looks than START_TRIES), the chat's model may be loaded meanwhile, and they run when it is back."""
        png = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\7" * 64).decode()
        self.app.fail |= {self.image, self.video}
        self.app.fail_with = lacks_memory()
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.2):
            first = self.jobs.submit(self.image, {"prompt": "first", "reference_images": [png]})
            second = self.jobs.submit(self.video, {"prompt": "second", "frames": 25})
            self.assertTrue(helpers.wait_until(lambda: min(map(self.app.switched.count, (self.image, self.video))) > mediajobs.START_TRIES, 20))
            self.assertEqual(self.jobs.overview()["failed"], [])
            self.assertEqual(os.listdir(self.jobs.queue_dir), [first["id"] + "-1.png"])
            mediajobs.ENGINE_RETRY_S = 3600.0  # the wait as the page sees it: each is tried once more at most
            self.assertTrue(helpers.wait_until(lambda: self.in_queue() == [(first["id"], 1, "engine_unavailable"), (second["id"], 2, "engine_unavailable")], 5))
            self.assertTrue(helpers.wait_until(lambda: self.jobs.overview()["paused"], 5))
            paused = self.jobs.overview()["paused"]
            self.assertEqual((paused["code"], paused.get("owner"), [gate["params"]["files_gib"] for gate in paused["gates"]]), ("engine_unavailable", None, [39.9]))
            self.assertIn("39.9 GiB", paused["message"])
            self.assertIsNone(self.jobs.busy_model())  # a /v1 request may load the chat's model
            self.app.fail.clear()
            self.jobs.resume_queue()  # "Riprendi" does not wait for the next look
            self.assertEqual([self.finished(job)["state"] for job in (first, second)], ["done", "done"])

    @mock.patch.object(mediajobs, "ENGINE_RETRY_S", 3600.0)
    def test_the_jobs_of_another_model_go_ahead_of_one_that_lacks_memory(self):
        """A clip at the head of a night's queue and the memory short until the morning: before, 0 pictures of 3 in 40 s and 29 tries of the clip. The pictures are
        made, the clips' model is tried once, and the queue says that it waits only when nothing in it can run."""
        self.app.fail.add(self.video)
        self.app.fail_with = lacks_memory()
        first = self.held()
        clip, second, other_clip, third = (self.jobs.submit(model, {"prompt": prompt, **more}) for model, prompt, more in (
            (self.video, "clip", {"frames": 25}), (self.image, "2", {}), (self.video, "other clip", {"frames": 25}), (self.image, "3", {})))
        self.hold_load(2)  # the clip's is the first: the second picture is seen while it loads
        self.app.release.set()
        self.assertTrue(helpers.wait_until(lambda: len(self.app.switched) == 3, 10))
        self.assertEqual(self.jobs.job(second["id"])["state"], "loading")
        self.assertIsNone(self.jobs.overview()["paused"])  # the queue goes on, and each job says whether it is kept
        self.assertEqual(self.in_queue(), [(clip["id"], 1, "engine_unavailable"), (other_clip["id"], 2, "engine_unavailable"), (third["id"], 3, None)])
        self.assertIn("39.9 GiB", self.jobs.job(clip["id"])["paused"]["message"])
        self.app.release.set()
        self.assertEqual([self.finished(job)["state"] for job in (first, second, third)], ["done"] * 3)
        self.assertEqual(self.app.switched, [self.image, self.video, self.image, self.image])
        self.assertTrue(helpers.wait_until(lambda: self.jobs.overview()["paused"], 5))
        paused = self.jobs.overview()["paused"]
        self.assertEqual((paused["code"], paused.get("owner"), self.jobs.busy_model(), self.jobs.overview()["failed"]), ("engine_unavailable", None, None, []))
        late = self.jobs.submit(self.image, {"prompt": "sent while the clips wait"})
        self.assertEqual(self.finished(late)["state"], "done")
        self.app.fail.clear()
        self.jobs.resume_queue()
        self.assertEqual([self.finished(job)["state"] for job in (clip, other_clip)], ["done", "done"])

    def test_an_overtaken_job_is_the_first_again_when_its_time_comes(self):
        """Overtaken, never forgotten: its time passes while a picture is made, and it is tried before the next one."""
        self.app.fail.add(self.video)
        self.app.fail_with = lacks_memory()
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 3600.0):
            first = self.held()
            clip, second, third = (self.jobs.submit(model, {"prompt": "x"}) for model in (self.video, self.image, self.image))
            self.hold_load(2)
            self.app.release.set()
            self.assertTrue(helpers.wait_until(lambda: len(self.app.switched) == 3, 10))
            self.assertEqual(self.jobs.job(second["id"])["state"], "loading")
        with self.jobs._lock:
            for wait in self.jobs._waits.values():
                wait["until"] = time.monotonic()  # the hour is over
        self.assertEqual(self.in_queue(), [(clip["id"], 1, "engine_unavailable"), (third["id"], 2, None)])  # said until it is tried again
        self.app.fail.clear()  # and the memory is back
        self.app.release.set()
        self.assertEqual([self.finished(job)["state"] for job in (first, second, clip, third)], ["done"] * 4)
        self.assertEqual(self.app.switched, [self.image, self.video, self.image, self.video, self.image])

    @mock.patch.object(mediajobs, "ENGINE_RETRY_S", 3600.0)
    def test_a_job_that_went_ahead_and_yields_takes_its_own_place_again(self):
        """Not the head of the queue, which is the place of the job that lacks memory."""
        self.app.fail.add(self.video)
        self.app.fail_with = lacks_memory()
        first = self.held()
        clip, second, third = (self.jobs.submit(model, {"prompt": "x"}) for model in (self.video, self.image, self.image))
        loads = itertools.count(1)
        self.app.before_switch = lambda: setattr(self.app, "reserved", "overgear") if next(loads) == 2 else None
        with mock.patch.object(mediajobs, "RESERVE_GRACE_S", 0.0):
            self.app.release.set()
            self.assertTrue(helpers.wait_until(lambda: (self.jobs.overview()["paused"] or {}).get("code") == "gpu_reserved" and len(self.jobs.overview()["queue"]) == 3, 10))
            self.assertEqual([job_id for job_id, _, _ in self.in_queue()], [clip["id"], second["id"], third["id"]])
            self.app.reserved = None
            self.assertEqual([self.finished(job)["state"] for job in (first, second, third)], ["done"] * 3)
            self.assertEqual(self.in_queue(), [(clip["id"], 1, "engine_unavailable")])

    def test_an_engine_that_does_not_come_up_is_tried_a_few_times_and_then_the_queue_waits_for_the_owner(self):
        """Three tries of the engine, whatever the models of the jobs, each of another model than the one before. Before, each model had its own and all but the last
        failed: 5 of 6 jobs lost with their images, after 18 starts."""
        png = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\7" * 64).decode()
        self.app.fail |= {self.image, self.video}
        self.app.reserved = "a moment"  # they are all in the queue before the first is tried
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.1):
            jobs = [self.jobs.submit(model, {"prompt": "x", **more}) for model, more in ((self.image, {"reference_images": [png]}), (self.video, {}), (self.image, {}), (self.video, {}))]
            self.app.reserved = self.app.ended = None
            self.assertTrue(helpers.wait_until(lambda: (self.jobs.overview()["paused"] or {}).get("owner"), 15))
            time.sleep(1.5)
            self.assertEqual(self.app.switched, [self.image, self.video, self.image])  # and no more: each try stops the chat's model
            view = self.jobs.overview()
            self.assertEqual(([job["id"] for job in view["queue"]], view["failed"]), ([job["id"] for job in jobs], []))
            self.assertEqual({job["paused"]["code"] for job in view["queue"]}, {"engine_unavailable"})
            self.assertEqual((view["paused"]["code"], view["paused"]["gates"], self.jobs.busy_model()), ("engine_unavailable", [], None))
            self.assertIn("did not load", view["paused"]["reason"])
            self.assertEqual(os.listdir(self.jobs.queue_dir), [jobs[0]["id"] + "-1.png"])
            self.app.fail.clear()
            self.jobs.resume_queue()
            self.assertEqual([self.finished(job)["state"] for job in jobs], ["done"] * 4)

    def test_a_model_whose_start_failed_for_a_moment_is_tried_again_by_itself(self):
        """ComfyUI does not come up once, under a picture; the next try is the clip's, and works. The picture's model is not at fault, and its jobs wait for nobody."""
        self.app.fail.add(self.image)
        self.app.before_switch = lambda: self.app.fail.clear() if self.app.switched else None
        self.app.reserved = "a moment"  # both are in the queue before the first is tried
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.5):
            jobs = [self.jobs.submit(self.image, {"prompt": "x"}), self.jobs.submit(self.video, {"prompt": "y", "frames": 25})]
            self.app.reserved = self.app.ended = None
            self.assertEqual([self.finished(job)["state"] for job in jobs], ["done", "done"])
        self.assertEqual((self.app.switched, self.jobs._waits), ([self.image, self.video, self.image], {}))

    def test_the_tries_of_an_engine_count_only_in_a_row(self):
        """An engine that comes up at the last try has nothing left of its failures: the next failure is the first again."""
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.1):
            for _ in range(2):
                self.app.fail.add(self.image)
                loads = itertools.count(1)
                self.app.before_switch = lambda: self.app.fail.clear() if next(loads) == mediajobs.START_TRIES else None
                self.assertEqual(self.finished(self.jobs.submit(self.image, {"prompt": "x"}))["state"], "done")
                self.assertEqual(self.jobs._waits, {})
        self.assertEqual(self.app.switched, [self.image] * 2 * mediajobs.START_TRIES)

    def test_an_engine_that_came_up_and_did_not_stay_fails_no_job(self):
        """It answered, and was gone when the job turned to it: the engine's end is not the job's."""
        self.app.supervisor.state, self.app.supervisor.error = "failed", "comfyui was killed by SIGSEGV\nand more"
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.1):
            job = self.jobs.submit(self.image, {"prompt": "x"})
            self.assertTrue(helpers.wait_until(lambda: (self.jobs.overview()["paused"] or {}).get("owner"), 15))
            self.assertEqual(self.jobs.overview()["paused"]["reason"], "the comfyui engine came up and did not stay: comfyui was killed by SIGSEGV")
            self.app.supervisor.state = "ready"
            self.jobs.resume_queue()
            self.assertEqual(self.finished(job)["state"], "done")

    def test_finished_jobs_are_remembered_up_to_a_limit(self):
        first = self.held()
        with mock.patch.object(mediajobs, "KEEP_FINISHED", 2):
            waiting = [self.jobs.submit(self.image, {"prompt": name}) for name in ("b", "c", "d")]
            for job in waiting:
                self.jobs.cancel(job["id"])
            self.assertEqual([self.jobs.job(job["id"]) is not None for job in waiting], [False, True, True])
            self.app.release.set()
            self.assertEqual(self.finished(first)["state"], "done")  # the last that ran is kept beside the two
            self.assertEqual([self.jobs.job(job["id"]) is not None for job in waiting], [False, True, True])
            self.assertEqual(self.jobs.job()["id"], first["id"])

    def test_a_picture_waits_when_the_card_does_not_answer(self):
        """Nothing was started, so no look counts as a start that failed: the picture is not lost, and is made once the PC was restarted."""
        self.app.fail.add(self.image)
        self.app.fail_with = httpd.ApiError(503, "card_stuck", supervisor.CARD_STUCK)
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.1):
            job = self.jobs.submit(self.image, {"prompt": "a red bike"})
            self.assertTrue(helpers.wait_until(lambda: len(self.app.switched) > mediajobs.START_TRIES + 1, 15))
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 3600.0):
            self.assertTrue(helpers.wait_until(lambda: self.jobs.overview()["paused"], 5))
            view = self.jobs.overview()
            self.assertEqual(([waiting["id"] for waiting in view["queue"]], view["failed"]), ([job["id"]], []))
            self.assertEqual((view["paused"]["code"], view["paused"]["reason"], view["paused"].get("owner")), ("engine_unavailable", supervisor.CARD_STUCK, None))
            self.app.fail.clear()
            self.jobs.resume_queue()
            self.assertEqual(self.finished(job)["state"], "done")

    def test_the_queue_yields_to_a_reservation(self):
        """A reservation asked for while the first of three jobs runs: refused, the first finishes, the other two wait
        while it is asked for, while it stands and a moment after, then run. None ran while it stood."""
        first = self.held()
        later = [self.jobs.submit(self.image, {"prompt": name}) for name in ("b", "c")]
        self.assertEqual(self.jobs.running_model(), self.image)  # App.reserve_gpu refuses (409 media_running) and says so
        # the refusal holds the queue until the grant, however long the first job takes on a loaded machine
        with mock.patch.object(mediajobs, "RESERVE_GRACE_S", 0.5), mock.patch.object(mediajobs, "RESERVE_ASKED_S", 3600.0):
            self.jobs.reservation_refused("overgear")
            self.app.release.set()
            self.assertEqual(self.finished(first)["state"], "done")
            self.assertTrue(helpers.wait_until(lambda: (self.jobs.overview()["paused"] or {}).get("code") == "gpu_asked", 5))
            view = self.jobs.overview()
            self.assertEqual((view["paused"]["by"], [job["state"] for job in view["queue"]]), ("overgear", ["waiting"] * 2))
            self.assertEqual(view["queue"][0]["paused"], view["paused"])
            self.assertIsNone(self.jobs.running_model())  # its next ask is granted
            self.app.reserved, granted = "overgear", time.time()
            self.jobs.reservation_granted()  # as App.reserve_gpu says
            self.assertTrue(helpers.wait_until(
                lambda: (self.jobs.overview()["paused"] or {}).get("code") == "gpu_reserved", 5))
            time.sleep(1.5)
            self.assertEqual([self.jobs.job(job["id"])["state"] for job in later], ["waiting", "waiting"])
            self.assertEqual(self.jobs.busy_model(), self.image)  # against a /v1 request the queue still counts
            self.app.reserved, released = None, time.time()
            done = [self.finished(job) for job in later]
        self.assertEqual([job["state"] for job in done], ["done", "done"])
        self.assertLessEqual(self.jobs.job(first["id"])["finished_at"], granted)
        self.assertTrue(all(job["created_at"] >= released for job in done), done)
        self.assertEqual(self.app.switched, [self.image] * 3)
        self.assertIsNone(self.jobs.overview()["paused"])

    def test_an_engine_that_an_update_of_the_system_broke_fails_no_job(self):
        """Nothing was started, so no try counts against the engine: the jobs wait, with their images, until it is whole again, and the user reads
        which part is missing."""
        png = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\7" * 64).decode()
        text = "Il motore delle immagini non parte dopo l'aggiornamento: manca la libreria libamdhip64.so.7."
        self.app.fail |= {self.image, self.video}
        self.app.fail_with = httpd.ApiError(400, "engine_not_runnable", "Engine 'comfyui' cannot run this model: " + text, engine="comfyui", resource=None,
                                            problem={"part": "libraries", "names": ["libamdhip64.so.7"], "changed": ["hip-runtime da 7.2.4 a 8.0.0"], "text": text})
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.2):
            first = self.jobs.submit(self.image, {"prompt": "first", "reference_images": [png]})
            second = self.jobs.submit(self.image, {"prompt": "second"})
            self.assertTrue(helpers.wait_until(lambda: len(self.app.switched) > mediajobs.START_TRIES + 1, 15))
            self.assertEqual(self.jobs.overview()["failed"], [])
            self.assertEqual(os.listdir(self.jobs.queue_dir), [first["id"] + "-1.png"])
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 3600.0):  # the hold as the page sees it
            self.assertTrue(helpers.wait_until(lambda: [job["id"] for job in self.jobs.overview()["queue"]] == [first["id"], second["id"]], 5))
            paused = self.jobs.overview()["paused"]
            self.assertEqual((paused["code"], paused.get("owner"), paused["reason"]), ("engine_unavailable", None, text))
            self.assertIsNone(self.jobs.busy_model())
            self.app.fail.clear()
            self.jobs.resume_queue()
            self.assertEqual([self.finished(job)["state"] for job in (first, second)], ["done", "done"])

    def test_a_job_that_finds_the_gpu_reserved_yields(self):
        """A reservation granted between the queue's look and the job's load: the job goes back to the head of the
        queue, loads nothing, and runs once the reservation has ended."""
        before = self.finished(self.jobs.submit(self.image, {"prompt": "before"}))

        def reserve():
            self.app.before_switch = lambda: None
            self.app.reserved = "overgear"

        self.app.before_switch = reserve
        with mock.patch.object(mediajobs, "RESERVE_GRACE_S", 0.2):
            first = self.jobs.submit(self.image, {"prompt": "first"})
            second = self.jobs.submit(self.image, {"prompt": "second"})
            self.assertTrue(helpers.wait_until(lambda: (self.jobs.overview()["paused"] or {}).get("by") == "overgear", 5))
            view = self.jobs.overview()
            self.assertEqual([(job["id"], job["position"], job["created_at"]) for job in view["queue"]],
                             [(first["id"], 1, None), (second["id"], 2, None)])
            self.assertEqual(view["job"]["id"], before["id"])  # the last that ran is the job shown again
            self.assertEqual(self.app.switched, [self.image])  # only the job before loaded
            self.app.reserved = None
            self.assertEqual([self.finished(job)["state"] for job in (first, second)], ["done", "done"])

    def yield_raced_by(self, stop):
        """A job that yields to a reservation at its load, with `stop` served in the window between its last look at the
        stop and its return to the queue, as the HTTP thread may; (stop's answer, the job once finished)."""
        def reserve():
            self.app.before_switch = lambda: None
            self.app.reserved = "overgear"

        self.app.before_switch = reserve
        requeue, answers = self.jobs._requeue, []

        def raced(job, **how):
            answers.append(stop(job["id"]))
            requeue(job, **how)

        with mock.patch.object(self.jobs, "_requeue", side_effect=raced):
            job = self.jobs.submit(self.image, {"prompt": "x"})
            self.assertTrue(helpers.wait_until(lambda: answers, 5))
            return answers[0], self.finished(job)

    @mock.patch.object(mediajobs, "RESERVE_GRACE_S", 0.0)
    def test_a_stop_in_the_window_of_a_yield_is_not_lost(self):
        for name, stop in (("by id", lambda job_id: self.jobs.cancel(job_id)),
                           ("everything", lambda job_id: self.jobs.cancel(everything=True))):
            with self.subTest(stop=name):
                answer, job = self.yield_raced_by(stop)
                self.assertEqual(answer["state"], "loading")  # the client was told it is being stopped
                self.assertEqual((job["state"], job["message"], job["error"]), ("cancelled", "cancelled", "stopped before it started"))
                self.assertEqual((self.jobs.overview()["queue"], self.app.switched), ([], []))
                self.app.reserved = None

    def test_a_job_that_waits_for_the_gpu_is_stopped_at_once(self):
        self.app.reserved = "overgear"
        job = self.jobs.submit(self.image, {"prompt": "x"})
        self.assertTrue(helpers.wait_until(lambda: self.jobs.job(job["id"])["paused"] is not None, 5))
        self.assertEqual(self.jobs.job(job["id"])["paused"],
                         {"code": "gpu_reserved", "by": "overgear", "message": "the GPU is reserved by overgear: a series"})
        self.assertEqual(self.jobs.cancel(job["id"])["state"], "cancelled")  # it waits in the queue, not in a load
        self.assertEqual((self.app.switched, self.jobs.busy_model()), ([], None))

    def test_an_engine_that_dies_stops_its_job(self):
        """ComfyUI aborts in the middle (a GPU memory fault): its WebSocket closes, the supervisor finds the exit a moment
        later, and the job fails as engine_stopped with how the engine ended. Its reference image is removed."""
        def die():
            self.comfy.close_sockets()

            def exited():
                self.app.supervisor.error = "comfyui was killed by SIGABRT while serving\nMemory access fault by GPU node-1"
                self.app.supervisor.exit = supervisor.exit_record(-6, None, time.time())
                self.app.supervisor.state = "failed"

            threading.Timer(0.3, exited).start()

        self.comfy.mode, self.comfy.on_die = "die", die
        url = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\1" * 64).decode()
        job = self.finished(self.jobs.submit(self.image, {"prompt": "immagine 1", "reference_images": [url]}))
        self.assertEqual((job["state"], job["message"]), ("failed", "engine_stopped"), job["error"])
        self.assertEqual(job["error"], "the engine was killed by SIGABRT while generating")
        self.assertEqual(job["engine_exit"], self.app.supervisor.exit)
        self.assertEqual(len(self.comfy.uploads), 1)
        self.assertEqual(os.listdir(self.comfy.input_dir), [])  # removed although the job failed

    def test_timings_of_each_node(self):
        self.comfy.load_s = 0.3
        job = self.finished(self.jobs.submit(self.image, {"prompt": "x"}))
        nodes = job["item"]["timings"]["nodes"]
        self.assertEqual([(n["node"], n["class"]) for n in nodes], [("1", "UnetLoaderGGUF"), ("7", "KSampler"),
                                                                   ("9", "SaveImage")])
        self.assertGreaterEqual(nodes[0]["s"], 0.1)  # the loader's 0.3 s, measured from the messages
        self.assertTrue(all(isinstance(n["s"], float) and n["s"] == round(n["s"], 1) for n in nodes))
        self.assertEqual(job["nodes"], nodes)  # the job's view keeps them too
        self.assertEqual(self.jobs.history()[0]["timings"]["nodes"], nodes)
        self.comfy.cached, self.comfy.load_s = ["1", "3"], 0.0  # ComfyUI kept the loaders' outputs
        nodes = self.finished(self.jobs.submit(self.image, {"prompt": "y"}))["item"]["timings"]["nodes"]
        self.assertEqual(nodes[:2], [{"node": "1", "class": "UnetLoaderGGUF", "s": 0.0, "cached": True},
                                     {"node": "3", "class": "CLIPLoaderGGUF", "s": 0.0, "cached": True}])
        self.assertEqual([n["node"] for n in nodes[2:]], ["7", "9"])


class QueueOnDisk(JobsTest):
    """What the restart tests share: a new launcher's MediaJobs on the same directories (`restart`), and queue.json and
    the queued images as the disk holds them."""

    test_a_picture = test_a_picture_with_subject_images = None
    test_a_clip_and_the_history = test_requests_that_are_refused = None

    def restart(self, held=False, killed=False):
        """A new launcher's MediaJobs, its app and the fake ComfyUI's, on the same directories, after `resume`; `held`:
        with the GPU reserved, so that the queue can be seen before it runs (`go`). The launcher before it closes its queue as it
        stops, unless it was `killed` or the computer went off."""
        if not killed:
            self.jobs.close()
        ports, self.app = self.app.ports, FakeApp(self.dir, self.port)
        self.app.ports, self.app.reserved = ports, "overgear" if held else None
        self.jobs = mediajobs.MediaJobs(self.app, os.path.join(self.dir, "data"))
        self.jobs.resume()
        return self.jobs

    def go(self):
        """The reservation of a held restart ends; the queue goes on at once, not 10 s later (RESERVE_GRACE_S)."""
        patcher = mock.patch.object(mediajobs, "RESERVE_GRACE_S", 0.0)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.app.reserved = None

    def queue_file(self):
        with open(os.path.join(self.dir, "data", "media", "queue.json")) as stream:
            return json.load(stream)

    def queued_images(self):
        folder = os.path.join(self.dir, "data", "media", "queue")
        return sorted(os.listdir(folder)) if os.path.isdir(folder) else []

    def assertNothingQueued(self):
        """The queue on disk lists no job and holds no image: soon, not at once, since a job is told done before queue.json is written without it (`MediaJobs._finish`)."""
        helpers.wait_until(lambda: (self.queue_file()["jobs"], self.queued_images()) == ([], []), 5)
        self.assertEqual((self.queue_file()["jobs"], self.queued_images()), ([], []))


class RestartTest(QueueOnDisk):
    """The queue across a restart of the launcher: queue.json and the images beside it, taken up by a new MediaJobs on
    the same data directory (`resume`), as `firemine serve` does. The old one is closed, or, `killed`, left unable to go on:
    its GPU stays reserved, or its load never returns."""

    def test_the_waiting_jobs_come_back_in_order_with_their_ids_and_images(self):
        self.app.reserved = "overgear"  # a night of overgear: the jobs wait
        png = b"\x89PNG\r\n\x1a\n" + b"\2" * 200
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        sent = [self.jobs.submit(self.image, {"prompt": "uno", "reference_images": [url]}),
                self.jobs.submit(self.video, {"prompt": "due", "frames": 25}),
                self.jobs.submit(self.image, {"prompt": "tre"})]
        # on disk: the jobs in order, the image as a file beside them and not in the JSON
        self.assertEqual([record["job"]["id"] for record in self.queue_file()["jobs"]], [job["id"] for job in sent])
        self.assertEqual(self.queued_images(), [sent[0]["id"] + "-1.png"])
        self.assertNotIn(base64.b64encode(png).decode()[:40], json.dumps(self.queue_file()))
        jobs = self.restart(held=True)
        view = jobs.overview()
        self.assertEqual([(job["id"], job["submitted_at"], job["position"], job["restarted"]) for job in view["queue"]],
                         [(job["id"], job["submitted_at"], n + 1, 0) for n, job in enumerate(sent)])
        self.go()
        done = [self.finished(job) for job in sent]
        self.assertEqual([job["state"] for job in done], ["done"] * 3, [job["error"] for job in done])
        self.assertEqual(self.app.switched, [self.image, self.video, self.image])
        self.assertTrue(done[0]["finished_at"] <= done[1]["created_at"] and done[1]["finished_at"] <= done[2]["created_at"])
        (name, body), = self.comfy.uploads
        self.assertTrue(name.startswith(sent[0]["id"] + "-1") and png in body)  # the same image
        self.assertNothingQueued()

    def test_the_job_that_ran_goes_back_to_the_head_of_the_queue(self):
        """The launcher dies while a job loads its engine: the new one has it at the head of the queue, `restarted` 1, without
        the files of the first run, and starts nothing until the user resumes the queue."""
        never, loads = threading.Event(), threading.Event()
        self.app.before_switch = lambda: (loads.set(), never.wait())  # the old launcher's load never returns
        first = self.jobs.submit(self.image, {"prompt": "first"})
        # inside its load: `loading` comes before the write of queue.json that follows it, which would then reach the new launcher's
        self.assertTrue(loads.wait(helpers.patient(5)))
        second = self.jobs.submit(self.video, {"prompt": "second", "frames": 25})
        self.assertEqual([record["job"]["state"] for record in self.queue_file()["jobs"]], ["loading", "waiting"])
        leftovers = [os.path.join(self.comfy.input_dir, first["id"] + "-1.png"),
                     os.path.join(self.output, "firemine", first["id"] + "_00001_.png"),
                     os.path.join(self.dir, "data", "media", "files", "." + first["id"] + ".png.part")]
        for path in leftovers:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "wb").close()
        jobs = self.restart(held=True, killed=True)
        self.assertEqual([(job["id"], job["state"], job["restarted"], job["created_at"]) for job in jobs.overview()["queue"]],
                         [(first["id"], "waiting", 1, None), (second["id"], "waiting", 0, None)])
        self.assertEqual([path for path in leftovers if os.path.exists(path)], [])
        self.go()
        time.sleep(1.5)
        view = jobs.overview()
        self.assertEqual((view["paused"]["code"], view["paused"]["owner"], len(view["queue"]), self.app.switched), ("interrupted", True, 2, []))
        self.assertIsNone(jobs.busy_model())  # the chat may run meanwhile
        self.assertTrue(any("1 of them were running" in line for line in self.app.logged), self.app.logged)
        self.assertEqual(self.restart().overview()["paused"]["code"], "interrupted")  # and after another restart, with no job running at its end
        self.jobs.resume_queue()
        done = [self.finished(job) for job in (first, second)]
        self.assertEqual([job["state"] for job in done], ["done", "done"], [job["error"] for job in done])
        self.assertEqual(self.app.switched, [self.image, self.video])

    def test_a_queue_that_a_power_off_left_waits_for_the_owner_also_when_no_job_was_running(self):
        """The jobs waited behind overgear's reservation and the PC went off under overgear's work: the first clip must not take the card from idle to full at the
        boot, by itself. An orderly stop leaves the mark (`close`), and the queue goes on."""
        self.app.reserved = "overgear"
        job = self.jobs.submit(self.image, {"prompt": "x"})
        jobs = self.restart(killed=True)
        time.sleep(1.5)
        view = jobs.overview()
        self.assertEqual((view["paused"]["code"], view["paused"]["owner"], [(queued["id"], queued["restarted"]) for queued in view["queue"]], self.app.switched),
                         ("interrupted", True, [(job["id"], 0)], []))
        self.assertNotIn("was running", view["paused"]["message"])
        self.assertEqual(self.restart().overview()["paused"]["code"], "interrupted")  # an orderly restart does not end it
        self.jobs.resume_queue()
        self.assertEqual(self.finished(job)["state"], "done")
        self.app.reserved = "overgear"
        job = self.jobs.submit(self.image, {"prompt": "y"})
        self.restart()
        self.assertEqual(self.finished(job)["state"], "done")

    def test_an_engine_that_did_not_start_still_waits_for_the_owner_after_a_restart(self):
        """Its tries do not begin again at each start of the launcher."""
        self.app.fail.add(self.image)
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.1):
            job = self.jobs.submit(self.image, {"prompt": "x"})
            self.assertTrue(helpers.wait_until(lambda: (self.jobs.overview()["paused"] or {}).get("owner"), 15))
        paused = self.jobs.overview()["paused"]
        jobs = self.restart()
        time.sleep(1.5)
        self.assertEqual((jobs.overview()["paused"], jobs.job(job["id"])["paused"], self.app.switched), (paused, paused, []))
        jobs.resume_queue()
        self.assertEqual(self.finished(job)["state"], "done")

    def test_a_stopped_job_whose_engine_does_not_obey_does_not_come_back(self):
        never = threading.Event()
        self.app.before_switch = never.wait
        job = self.jobs.submit(self.image, {"prompt": "first"})
        self.assertTrue(helpers.wait_until(lambda: self.jobs.job(job["id"])["state"] == "loading", 5))
        self.assertFalse(self.jobs.job(job["id"])["stopping"])
        self.assertTrue(self.jobs.cancel(job["id"])["stopping"])  # the page says so until the engine obeys
        self.assertEqual(self.queue_file()["jobs"], [])
        self.assertEqual(self.restart().overview()["queue"], [])

    def test_the_failed_jobs_come_back_until_they_are_dismissed(self):
        self.app.reserved = "overgear"
        gone = self.jobs.submit(self.video, {"prompt": "x", "frames": 25})
        self.assertTrue(self.app.registry.remove(self.video))
        for _ in range(2):  # the restart that fails it, and the one after
            jobs = self.restart(held=True)
            self.assertEqual([(job["id"], job["message"]) for job in jobs.overview()["failed"]], [(gone["id"], "unknown_model")])
        jobs.dismiss()
        self.assertEqual((jobs.overview()["failed"], self.restart(held=True).overview()["failed"]), ([], []))

    def test_a_job_whose_model_is_gone_fails_and_the_next_runs(self):
        self.app.reserved = "overgear"
        gone = self.jobs.submit(self.video, {"prompt": "x", "frames": 25})
        kept = self.jobs.submit(self.image, {"prompt": "y"})
        self.assertTrue(self.app.registry.remove(self.video))
        jobs = self.restart()
        job = jobs.job(gone["id"])
        self.assertEqual((job["state"], job["message"]), ("failed", "unknown_model"))
        self.assertIn("after a restart", job["error"])
        self.assertEqual(self.finished(kept)["state"], "done")

    def test_a_job_the_history_holds_is_done(self):
        """The launcher stopped between the history's write and the queue's: the job is not made again."""
        self.app.reserved = "overgear"
        job = self.jobs.submit(self.image, {"prompt": "x"})
        with self.jobs._queue_store.update() as data:
            data["jobs"][0]["job"]["state"] = "saving"
        with self.jobs._store.update() as data:
            data["items"].insert(0, {"id": job["id"], "file": job["id"] + ".png", "created_at": 5.0})
        jobs = self.restart()
        self.assertEqual((jobs.job(job["id"])["state"], jobs.job(job["id"])["item"]["file"], jobs.overview()["queue"]),
                         ("done", job["id"] + ".png", []))
        self.assertEqual(self.app.switched, [])

    def test_a_record_of_a_job_that_had_ended_is_left_out(self):
        """A record written with a final state (a save between a job's end and its leaving the queue, which `_finish`
        now does under one hold of the lock) is not put back in the queue."""
        self.app.reserved = "overgear"
        jobs = [self.jobs.submit(self.image, {"prompt": name}) for name in ("a", "b", "c")]
        with self.jobs._queue_store.update() as data:
            for record, state in zip(data["jobs"], ("failed", "cancelled", "waiting")):
                record["job"]["state"] = state
        restarted = self.restart(held=True)
        self.assertEqual([view["id"] for view in restarted.overview()["queue"]], [jobs[2]["id"]])
        self.assertEqual([restarted.job(job["id"]) for job in jobs[:2]], [None, None])

    def test_a_job_whose_images_are_gone_or_not_its_own_fails_when_the_queue_is_taken_up(self):
        """A reference image is read only from the file the launcher wrote for the job, `<id>-<slot><ext>` in the queue's
        folder: a name in queue.json that points elsewhere (here: outside the data directory) or a file that is gone fails
        the job at once (images_lost), and the engine is not kept for it."""
        outside = os.path.join(self.dir, "outside-data-dir.png")
        with open(outside, "wb") as stream:
            stream.write(b"\x89PNG\r\n\x1a\nOUTSIDE-THE-DATA-DIRECTORY")
        self.app.reserved = "overgear"
        url = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\1" * 64).decode()
        moved, gone, kept = (self.jobs.submit(self.image, {"prompt": name, "reference_images": [url]}) for name in "abc")
        with self.jobs._queue_store.update() as data:
            data["jobs"][0]["params"]["reference_images"][0]["file"] = os.path.relpath(outside, self.jobs.queue_dir)
        os.unlink(os.path.join(self.jobs.queue_dir, gone["id"] + "-1.png"))
        jobs = self.restart(held=True)
        for job in (moved, gone):
            view = jobs.job(job["id"])
            self.assertEqual((view["state"], view["message"]), ("failed", "images_lost"))
            self.assertIn("when the launcher took up the queue after a restart", view["error"])
        self.assertEqual([view["id"] for view in jobs.overview()["queue"]], [kept["id"]])
        self.assertEqual(len([line for line in self.app.logged if "reference image" in line]), 2, self.app.logged)
        self.go()
        self.assertEqual(self.finished(kept)["state"], "done")
        self.assertFalse(any(b"OUTSIDE-THE-DATA-DIRECTORY" in body for _, body in self.comfy.uploads))
        self.assertTrue(os.path.exists(outside))  # read by nobody, removed by nobody

    def test_a_queue_file_that_cannot_be_read_starts_an_empty_queue_and_keeps_the_images(self):
        """What the user had sent is nowhere else: the file is kept as queue.json.bad, the reference images move to queue.bad, and the log names both. The last content is
        the file of a launcher that did not write `failed`, `held` and `clean` yet."""
        media_dir = os.path.join(self.dir, "data", "media")
        aside = os.path.join(media_dir, "queue.bad")
        names = []
        for content, why in (("{not json", "queue.json"), ('{"schema_version": 1, "jobs": {}}', "it has no 'failed'"),
                             ('{"schema_version": 1, "jobs": {}, "failed": [], "held": null, "clean": true}', "its jobs are not a list"),
                             ('{"schema_version": 1, "jobs": [{"job": 3}]}', "it has no 'failed'")):
            with self.subTest(content=content):
                os.makedirs(os.path.join(media_dir, "queue"), exist_ok=True)
                with open(os.path.join(media_dir, "queue.json"), "w") as stream:
                    stream.write(content)
                names.append("%016x-1.png" % (len(names) + 1))
                with open(os.path.join(media_dir, "queue", names[-1]), "wb") as stream:
                    stream.write(b"what the user sent")
                jobs = self.restart()
                self.assertEqual((jobs.overview()["queue"], self.queued_images(), sorted(os.listdir(aside))), ([], [], names))
                with open(os.path.join(media_dir, "queue.json.bad")) as stream:
                    self.assertEqual(stream.read(), content)
                line, = [line for line in self.app.logged if "could not be read" in line]
                for part in (os.path.join(media_dir, "queue.json.bad"), aside, "reference images of its jobs (1)", why):
                    self.assertIn(part, line)
                self.assertEqual(self.queue_file()["jobs"], [])
                self.assertEqual(self.finished(jobs.submit(self.image, {"prompt": "x"}))["state"], "done")
        self.restart()
        self.assertEqual(sorted(os.listdir(aside)), names)  # nothing removes them

    def test_the_images_of_an_unreadable_queue_that_could_not_be_moved_are_moved_by_a_later_start(self):
        """The disk is full when the queue is set aside: the images stay in queue/, and before, the next start removed them as those of no job."""
        self.app.reserved = "overgear"
        url = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\1" * 64).decode()
        names = ["%s-1.png" % self.jobs.submit(self.image, {"prompt": "x", "reference_images": [url]})["id"] for _ in range(3)]
        media_dir = os.path.join(self.dir, "data", "media")
        with open(os.path.join(media_dir, "queue.json"), "w") as stream:
            stream.write("{not json")
        replace, full = os.replace, OSError(errno.ENOSPC, "No space left on device")

        def replace_on_a_full_disk(source, target):
            if os.path.dirname(target) == os.path.join(media_dir, "queue.bad") and not target.endswith(sorted(names)[1]):
                raise full
            replace(source, target)

        with mock.patch.object(mediajobs.os, "replace", replace_on_a_full_disk):
            self.restart(killed=True)
            self.assertEqual(self.queued_images(), sorted(names)[::2])
            line, = [line for line in self.app.logged if "could not be read" in line]
            self.assertIn("reference images of its jobs (1)", line)
            self.assertIn("2 more stay in", line)
        self.restart()
        self.assertEqual((self.queued_images(), sorted(os.listdir(os.path.join(media_dir, "queue.bad")))), ([], sorted(names)))

    def test_the_images_of_an_unreadable_record_leave_with_it_as_the_file_itself_was_read(self):
        """Only a file that is set aside keeps the images of jobs that are not in the queue: here one record of a file that was read is damaged."""
        self.app.reserved = "overgear"
        url = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\1" * 64).decode()
        damaged, kept = (self.jobs.submit(self.image, {"prompt": name, "reference_images": [url]}) for name in "ab")
        with self.jobs._queue_store.update() as data:
            del data["jobs"][0]["job"]["model_id"]
        jobs = self.restart(held=True)
        self.assertEqual(([job["id"] for job in jobs.overview()["queue"]], self.queued_images()), ([kept["id"]], [kept["id"] + "-1.png"]))
        self.assertIsNone(jobs.job(damaged["id"]))

    def test_the_images_leave_with_their_job(self):
        self.app.reserved = "overgear"
        url = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\1" * 64).decode()
        first = self.jobs.submit(self.image, {"prompt": "x", "reference_images": [url]})
        second = self.jobs.submit(self.image, {"prompt": "y", "reference_images": [url]})
        self.jobs.cancel(first["id"])
        self.assertEqual(self.queued_images(), [second["id"] + "-1.png"])
        self.app.reserved = None
        with mock.patch.object(mediajobs, "RESERVE_GRACE_S", 0.2):
            self.assertEqual(self.finished(second)["state"], "done")
        self.assertTrue(helpers.wait_until(lambda: not self.queued_images(), 5))  # `_finish` tells the job done, then `_save` removes them


class ShutdownTest(QueueOnDisk):
    """A launcher that stops: `firemine serve` closes the queue first (`close`), then its engine stops under the running
    job, by the supervisor's own stop (`stopping`) or by systemd, which stops the scope after the launcher's SIGTERM
    (`failed`, killed by SIGTERM). The job stays in queue.json as running with its image, the job behind it does not
    start, and the next launcher runs the stopped job again first, `restarted` 1."""
    mode = "slow"

    def stop_under_a_running_job(self, end):
        png = b"\x89PNG\r\n\x1a\n" + b"\3" * 64
        self.comfy.steps = 60
        job = self.jobs.submit(self.image, {"prompt": "x", "reference_images": ["data:image/png;base64," + base64.b64encode(png).decode()]})
        self.assertTrue(helpers.wait_until(lambda: self.jobs.job(job["id"])["step"], 5))
        behind = self.jobs.submit(self.video, {"prompt": "y", "frames": 25})
        old = self.jobs
        old.close()
        end(self.app.supervisor)
        self.comfy.clients.clear()  # its engine sends nothing more
        # engine_stopped after the supervisor's own stop; back in the old queue, not failed, when told to stop from outside
        self.assertTrue(helpers.wait_until(lambda: old.job(job["id"])["state"] in ("failed", "waiting"), 10))
        time.sleep(1.5)  # long enough for the old worker to have taken the next job
        self.assertEqual((old.job(behind["id"])["state"], self.app.switched), ("waiting", [self.image]))
        records = [(record["job"]["id"], record["job"]["state"]) for record in self.queue_file()["jobs"]]
        self.assertEqual([job_id for job_id, _ in records], [job["id"], behind["id"]])
        self.assertIn(records[0][1], mediajobs.ACTIVE)
        self.assertTrue(self.queue_file()["clean"])  # a launcher that closed the queue: the next one goes on by itself
        self.assertEqual(self.queued_images(), [job["id"] + "-1.png"])
        jobs = self.restart(held=True)
        self.assertEqual([(view["id"], view["state"], view["restarted"]) for view in jobs.overview()["queue"]],
                         [(job["id"], "waiting", 1), (behind["id"], "waiting", 0)])
        self.comfy.steps = 2
        self.go()
        done = [self.finished(view, 30) for view in (job, behind)]
        self.assertEqual([view["state"] for view in done], ["done", "done"], [view["error"] for view in done])
        self.assertTrue(any(png in body for _, body in self.comfy.uploads[1:]))  # the same image, uploaded again
        self.assertNothingQueued()

    def test_the_supervisors_stop_after_close_keeps_the_running_job(self):
        def stopping(supervisor_):  # firemine serve's finally: close, then supervisor.shutdown()
            supervisor_.state = "stopping"
        self.stop_under_a_running_job(stopping)

    def test_systemds_stop_of_the_scope_after_close_keeps_the_running_job(self):
        def killed(supervisor_):  # systemd stops the scope (a launcher started before Before=): told to stop from outside
            supervisor_.error = "comfyui was killed by SIGTERM while serving"
            supervisor_.exit = supervisor.exit_record(-15, 0, time.time())
            supervisor_.told = True
            supervisor_.state = "failed"
        self.stop_under_a_running_job(killed)


class ToldToStopTest(QueueOnDisk):
    """An engine told to stop from outside the launcher while a job runs (Supervisor.told_to_stop: a kill, systemd ending
    its scope) has not failed the job: it goes back to the head of the queue, `restarted` 1, with its image, the queue
    waits TOLD_TO_STOP_WAIT_S without starting the job behind it, and a launcher that is still running then runs it
    again."""
    mode = "slow"

    def test_the_job_goes_back_to_the_head_and_the_queue_waits(self):
        png = b"\x89PNG\r\n\x1a\n" + b"\5" * 64
        self.comfy.steps = 60
        with mock.patch.object(mediajobs, "TOLD_TO_STOP_WAIT_S", 3.0):
            job = self.jobs.submit(self.image, {"prompt": "x", "reference_images": ["data:image/png;base64," + base64.b64encode(png).decode()]})
            self.assertTrue(helpers.wait_until(lambda: self.jobs.job(job["id"])["step"], 5))
            behind = self.jobs.submit(self.video, {"prompt": "y", "frames": 25})
            engine = self.app.supervisor
            engine.error, engine.exit = "comfyui was killed by SIGTERM while serving", supervisor.exit_record(-15, 0, time.time())
            engine.told, engine.state = True, "failed"
            self.comfy.clients.clear()
            self.assertTrue(helpers.wait_until(lambda: self.jobs.job(job["id"])["state"] == "waiting", 10))
            view = self.jobs.overview()
            self.assertEqual([(queued["id"], queued["restarted"]) for queued in view["queue"]], [(job["id"], 1), (behind["id"], 0)])
            self.assertEqual((view["paused"]["code"], self.jobs.job(job["id"])["message"]), ("engine_told_to_stop", None))
            self.assertEqual([(record["job"]["id"], record["job"]["state"], record["job"]["restarted"]) for record in self.queue_file()["jobs"]],
                             [(job["id"], "waiting", 1), (behind["id"], "waiting", 0)])
            self.assertEqual(self.queued_images(), [job["id"] + "-1.png"])
            time.sleep(1.0)
            self.assertEqual(self.app.switched, [self.image])  # nothing started while the queue waits
            engine.told, engine.state, engine.error = False, "ready", None  # the next load starts the engine again
            self.comfy.steps = 2
            done = [self.finished(view, 30) for view in (job, behind)]
        self.assertEqual([view["state"] for view in done], ["done", "done"], [view["error"] for view in done])
        self.assertEqual(done[0]["restarted"], 1)
        self.assertEqual(self.app.switched, [self.image, self.image, self.video])


class EngineStopTest(QueueOnDisk):
    """The engine stopped at the launcher (POST /api/engine/stop: `engine_stop_asked`, then the supervisor's stop) while a job runs or waits. The job is not failed. From
    the page or by `firemine stop` the user wants the card (`hold`): the queue waits until it is resumed, also after a restart, and the chat's model may be loaded
    meanwhile. Any other stop is a program's (`firemine bench`, overgear's count, scripts/tune-comfyui.py): the queue goes on by itself once nobody uses the engine."""
    mode = "slow"

    def stopped_under_a_job(self, hold):
        """(the job whose engine was stopped, the one behind it) once the first is back in the queue."""
        self.comfy.steps = 60
        job = self.jobs.submit(self.image, {"prompt": "x"})
        self.assertTrue(helpers.wait_until(lambda: self.jobs.job(job["id"])["step"], 5))
        behind = self.jobs.submit(self.video, {"prompt": "y", "frames": 25})
        self.assertEqual(self.jobs.engine_stop_asked(hold), hold)
        self.assertIsNone(self.jobs.busy_model())  # who stopped the engine may start another at once, before the job has seen it
        self.app.supervisor.state = "stopping"
        self.comfy.clients.clear()
        self.assertTrue(helpers.wait_until(lambda: self.jobs.job(job["id"])["state"] == "waiting", 10))
        self.app.supervisor.state = "ready"  # the engine that was started since
        self.comfy.steps = 2
        return job, behind

    def test_a_program_s_stop_lets_the_queue_go_on_once_nobody_uses_the_engine(self):
        """Before, every stop counted as the user's: a count of overgear's at night left the clips waiting until the morning for a press of "Riprendi"."""
        self.app.used = True  # the program's own requests to the engine that it starts
        with mock.patch.object(mediajobs, "TOLD_TO_STOP_WAIT_S", 1.0):
            job, behind = self.stopped_under_a_job(hold=False)
            time.sleep(2.5)  # longer than the wait, which begins again at each look that finds the engine used
            view = self.jobs.overview()
            self.assertEqual([(queued["id"], queued["restarted"]) for queued in view["queue"]], [(job["id"], 0), (behind["id"], 0)])
            self.assertEqual((view["paused"]["code"], view["paused"].get("owner"), view["failed"], self.jobs.busy_model(), self.app.switched),
                             ("engine_told_to_stop", None, [], None, [self.image]))
            self.assertIsNone(self.queue_file()["held"])  # nobody's press is waited for, after a restart either
            self.app.used, free = False, time.time()
            done = [self.finished(view, 30) for view in (job, behind)]
        self.assertEqual([view["state"] for view in done], ["done", "done"], [view["error"] for view in done])
        self.assertGreater(done[0]["created_at"], free + 0.5)
        self.assertEqual(self.app.switched, [self.image, self.image, self.video])

    def test_resume_ends_the_wait_that_follows_a_program_s_stop_too(self):
        """"Riprendi" is a person's word, and wins over the wait for a program: before, nothing started while the chat was in use, also when the user had stopped the
        engine himself in between."""
        self.app.used = True  # somebody uses the chat all the time
        for owner_s_stop in (False, True):
            with self.subTest(owner_s_stop=owner_s_stop):
                jobs = self.stopped_under_a_job(hold=False)
                self.assertEqual(self.jobs.overview()["paused"]["code"], "engine_told_to_stop")
                if owner_s_stop:
                    self.assertTrue(self.jobs.engine_stop_asked(True))
                self.assertIsNone(self.jobs.resume_queue()["paused"])
                self.assertEqual([self.finished(job, 30)["state"] for job in jobs], ["done", "done"])

    def test_a_program_s_stop_does_not_keep_the_jobs_sent_after_the_queue_was_emptied(self):
        """Somebody uses the chat all the time and the page looks at the queue: the picture sent later does not wait for the chat to be left alone."""
        self.app.used = True
        with mock.patch.object(mediajobs, "TOLD_TO_STOP_WAIT_S", 1.0):
            self.stopped_under_a_job(hold=False)
            self.jobs.cancel(everything=True)
            for _ in range(4):
                self.jobs.overview()
                time.sleep(0.5)
            job = self.jobs.submit(self.image, {"prompt": "later"})
            self.assertIsNone(job["paused"])
            self.assertEqual(self.finished(job, 10)["state"], "done")

    def test_a_stop_holds_the_jobs_that_only_wait(self):
        """Behind a benchmark, or between two tries for memory: before, the answer said that nothing was held, and the next job started the engine again."""
        self.app.reserved = "overgear"
        job = self.jobs.submit(self.image, {"prompt": "x"})
        self.assertTrue(self.jobs.engine_stop_asked(True))
        self.comfy.steps = 2
        with mock.patch.object(mediajobs, "RESERVE_GRACE_S", 0.0):
            self.app.reserved = None
            time.sleep(1.5)
            view = self.jobs.overview()
            self.assertEqual((view["paused"]["code"], view["paused"]["owner"], self.jobs.busy_model(), self.app.switched), ("engine_stop_asked", True, None, []))
            self.assertEqual(self.queue_file()["held"]["code"], "engine_stop_asked")
            self.jobs.resume_queue()
            self.assertEqual(self.finished(job, 30)["state"], "done")

    def test_a_stop_with_no_job_holds_nothing(self):
        self.comfy.steps = 2
        for hold in (True, False):
            self.assertFalse(self.jobs.engine_stop_asked(hold))
            self.assertEqual(self.finished(self.jobs.submit(self.image, {"prompt": "x"}), 30)["state"], "done")

    def test_the_job_goes_back_and_the_queue_waits_for_the_owner(self):
        job, behind = self.stopped_under_a_job(hold=True)
        time.sleep(1.5)
        view = self.jobs.overview()
        self.assertEqual([queued["id"] for queued in view["queue"]], [job["id"], behind["id"]])
        self.assertEqual((view["paused"]["code"], view["paused"]["owner"], view["failed"], self.jobs.busy_model()),
                         ("engine_stop_asked", True, [], None))
        self.assertEqual(self.app.switched, [self.image])
        jobs = self.restart()
        self.assertEqual((jobs.overview()["paused"]["code"], self.app.switched), ("engine_stop_asked", []))
        jobs.resume_queue()
        self.assertEqual([self.finished(view, 30)["state"] for view in (job, behind)], ["done", "done"])

    def test_a_stop_while_the_engine_loads(self):
        self.app.release.clear()
        job = self.jobs.submit(self.image, {"prompt": "x"})
        self.assertTrue(helpers.wait_until(lambda: self.app.switched, 5))
        self.assertTrue(self.jobs.engine_stop_asked(True))
        self.app.release.set()  # the load ends all the same: the engine that came up is stopped
        self.assertTrue(helpers.wait_until(lambda: self.jobs.job(job["id"])["state"] == "waiting", 10))
        self.assertEqual((self.app.supervisor.stops, self.jobs.overview()["paused"]["code"]), (1, "engine_stop_asked"))

    def test_the_engine_that_a_program_started_since_is_not_stopped_for_the_job(self):
        """The program's own engine came up while the job still looked at the one it had loaded: the job goes back and leaves it alone."""
        self.app.release.clear()
        job = self.jobs.submit(self.image, {"prompt": "x"})
        self.assertTrue(helpers.wait_until(lambda: self.app.switched, 5))
        status = self.app.supervisor.status
        self.app.supervisor.status = lambda: {**status(), "model_id": "the-program-s-model", "engine": "llama-vulkan"}
        self.assertFalse(self.jobs.engine_stop_asked(False))
        self.app.release.set()
        self.assertTrue(helpers.wait_until(lambda: self.jobs.job(job["id"])["state"] == "waiting", 10))
        self.assertEqual((self.app.supervisor.stops, self.jobs.overview()["paused"]["code"]), (0, "engine_told_to_stop"))

    def test_a_queue_that_is_emptied_waits_for_nobody(self):
        self.app.release.clear()
        self.jobs.submit(self.image, {"prompt": "x"})
        self.assertTrue(helpers.wait_until(lambda: self.app.switched, 5))
        self.assertTrue(self.jobs.engine_stop_asked(True))
        self.app.release.set()
        self.assertTrue(helpers.wait_until(lambda: self.jobs.overview()["queue"], 10))
        self.jobs.cancel(everything=True)
        self.comfy.steps = 2
        self.assertEqual(self.finished(self.jobs.submit(self.image, {"prompt": "new"}), 30)["state"], "done")


@mock.patch.object(mediajobs, "ENGINE_RETRY_S", 1.0)
class TriedHeadRaceTest(QueueOnDisk):
    """What an HTTP thread asks while the worker tries the job at the head, whose engine does not start: while the load is under way (`load`), and in the window between
    its refusal and the job's return to the queue (`refusal`, right before `_requeue` takes the lock). Both jobs are ComfyUI's. No job is lost, made twice or left
    waiting for nobody."""
    REFUSALS = (("the engine did not come up", None), ("the memory is short", lacks_memory()))

    def each_race(self, act, check, load=1):
        """In both windows, for each refusal, on a queue of its own each time: load number `load` is refused as the ones before it, and every later one succeeds.
        `act(the id of the job that is tried)` meets that load; then `check(the first job, the second, act's answer)`."""
        for when, (refusal, error) in itertools.product(("load", "refusal"), self.REFUSALS):
            with self.subTest(when=when, refusal=refusal):
                self.jobs.close()
                self.app = FakeApp(self.dir, self.port)
                self.jobs = mediajobs.MediaJobs(self.app, tempfile.mkdtemp(dir=self.dir))
                self.app.fail, self.app.fail_with = {self.image, self.video}, error
                loads, refusals, requeue, answers = itertools.count(1), itertools.count(1), self.jobs._requeue, []

                def before_switch():
                    number = next(loads)
                    if number == load and when == "load":
                        self.app.release.clear()
                    elif number > load:
                        self.app.fail.clear()

                def refused(job, **how):
                    if next(refusals) == load and when == "refusal":
                        answers.append(act(job["id"]))
                    requeue(job, **how)

                self.app.before_switch, self.jobs._requeue = before_switch, refused
                self.app.reserved = "a moment"  # both jobs are in the queue before the first is tried
                first, second = self.jobs.submit(self.image, {"prompt": "first"}), self.jobs.submit(self.video, {"prompt": "second", "frames": 25})
                self.app.reserved = self.app.ended = None
                if when == "load":
                    self.assertTrue(helpers.wait_until(lambda: len(self.app.switched) == load, 10))
                    answers.append(act(first["id"]))
                    self.app.release.set()
                self.assertTrue(helpers.wait_until(lambda: answers, 10))
                check(first, second, answers[0])

    def states(self, *jobs):
        return [self.finished(job)["state"] for job in jobs]

    def nothing_is_left(self):
        """The queue is empty in memory and, once the last write is done, on disk, and no wait outlives its jobs."""
        self.assertEqual((self.jobs.overview()["queue"], self.jobs._waits, self.jobs.busy_model()), ([], {}, None))
        self.assertTrue(helpers.wait_until(lambda: self.records() == [], 5))

    def records(self):
        with open(self.jobs._queue_store.path) as stream:
            return [record["job"]["id"] for record in json.load(stream)["jobs"]]

    def test_a_cancel_of_the_job_that_is_tried(self):
        def check(first, second, answer):
            self.assertEqual((answer["id"], answer["state"]), (first["id"], "loading"))
            self.assertEqual(self.states(first, second), ["cancelled", "done"])
            self.nothing_is_left()
        self.each_race(lambda job_id: self.jobs.cancel(job_id), check)

    def test_a_cancel_of_everything(self):
        def check(first, second, answer):
            self.assertEqual(self.states(first, second), ["cancelled", "cancelled"])
            self.nothing_is_left()
            self.assertEqual(len(self.app.switched), 1)
        self.each_race(lambda job_id: self.jobs.cancel(everything=True), check)

    def test_the_owner_s_stop(self):
        def check(first, second, answer):
            self.assertTrue(answer)
            self.assertTrue(helpers.wait_until(lambda: len(self.jobs.overview()["queue"]) == 2, 10))
            time.sleep(2.2)  # past the time of a new try
            view = self.jobs.overview()
            self.assertEqual(([job["id"] for job in view["queue"]], view["paused"]["code"], view["paused"]["owner"], len(self.app.switched)),
                             ([first["id"], second["id"]], "engine_stop_asked", True, 1))
            self.assertEqual(self.records(), [first["id"], second["id"]])
            self.jobs.resume_queue()
            self.assertEqual(self.states(first, second), ["done", "done"])
            self.nothing_is_left()
        self.each_race(lambda job_id: self.jobs.engine_stop_asked(True), check)

    @mock.patch.object(mediajobs, "TOLD_TO_STOP_WAIT_S", 0.5)
    def test_a_program_s_stop(self):
        def check(first, second, answer):
            self.assertFalse(answer)
            self.assertEqual(self.states(first, second), ["done", "done"])  # by themselves
            self.nothing_is_left()
        self.each_race(lambda job_id: self.jobs.engine_stop_asked(False), check)

    @mock.patch.object(mediajobs, "START_TRIES", 2)
    def test_a_resume_during_the_last_try(self):
        """The user presses "Riprendi" while the last of the tries is under way. That one fails too, and the count begins again with it: the jobs go on by themselves
        instead of waiting for a second press."""
        def check(first, second, answer):
            self.assertEqual(len(answer["queue"]), 1)  # the other: the second try is the second job's own, of another model
            self.assertEqual(self.states(first, second), ["done", "done"])
            self.nothing_is_left()
        self.each_race(lambda job_id: self.jobs.resume_queue(), check, load=2)

    def test_a_restart(self):
        """The launcher is stopped in an orderly way while the head is tried: the job is taken up as one that ran, in its place, and the queue goes on by itself."""
        def check(first, second, answer):
            old, path = self.jobs, self.jobs._queue_store.path
            self.assertTrue(helpers.wait_until(lambda: old.job(first["id"])["state"] == "waiting", 10))  # the refusal reached the old launcher, which no longer writes
            with open(path) as stream:
                kept = json.load(stream)
            self.assertEqual(([(record["job"]["id"], record["job"]["state"]) for record in kept["jobs"]], kept["clean"]),
                             ([(first["id"], "loading"), (second["id"], "waiting")], True))
            self.app = FakeApp(self.dir, self.port)
            self.jobs = mediajobs.MediaJobs(self.app, os.path.dirname(os.path.dirname(path)))
            self.jobs.resume()
            self.assertEqual([(job["state"], job["restarted"]) for job in (self.finished(first), self.finished(second))], [("done", 1), ("done", 0)])
            self.nothing_is_left()
        self.each_race(lambda job_id: self.jobs.close(), check)


class TwoEnginesTest(QueueOnDisk):
    """A queue for both media engines: pictures on ComfyUI, MiniMax-H3 clips on sd-server."""

    def setUp(self):
        super().setUp()
        port = helpers_free_port()
        self.sdcpp = fake_sdcpp.FakeSdcpp("ok", 2)
        server = fake_sdcpp.serve(port, self.sdcpp)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.app.ports = {"comfyui": self.port, "sdcpp": port}
        self.clip = self.app.registry.add(classify.classify(h3_set(os.path.join(self.dir, "h3"))))["id"]

    def test_a_media_engine_that_does_not_start_lets_the_jobs_of_the_other_go_and_then_waits_for_its_owner(self):
        png = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\7" * 64).decode()
        self.app.fail |= {self.image, self.video}
        self.app.reserved = "a moment"  # they are all in the queue before the first is tried
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.5):
            sent = [self.jobs.submit(model, {"prompt": "x", **more}) for model, more in (
                (self.image, {"reference_images": [png]}), (self.clip, {}), (self.video, {}), (self.clip, {}))]
            pictures, clips = sent[::2], sent[1::2]
            self.app.reserved = self.app.ended = None
            self.assertEqual([self.finished(job, 30)["state"] for job in clips], ["done", "done"])
            self.assertTrue(helpers.wait_until(lambda: (self.jobs.overview()["paused"] or {}).get("owner"), 20))
        view = self.jobs.overview()
        self.assertEqual((view["paused"]["code"], view["failed"], [job["id"] for job in view["queue"]]), ("engine_unavailable", [], [job["id"] for job in pictures]))
        self.assertEqual([self.app.switched.count(model) for model in (self.image, self.video, self.clip)], [2, 1, 2])  # three tries of ComfyUI
        self.assertEqual(self.queued_images(), [pictures[0]["id"] + "-1.png"])
        late = self.jobs.submit(self.clip, {"prompt": "sent while ComfyUI does not start"})
        self.assertEqual(self.finished(late, 30)["state"], "done")
        self.app.fail.clear()
        jobs = self.restart()  # the hold is of ComfyUI's jobs, as before
        late = jobs.submit(self.clip, {"prompt": "sent after a restart"})
        self.assertEqual(self.finished(late, 30)["state"], "done")
        self.assertEqual((jobs.overview()["paused"]["owner"], self.app.switched), (True, [self.clip]))
        jobs.resume_queue()
        self.assertEqual([self.finished(job)["state"] for job in pictures], ["done", "done"])

    def test_a_model_whose_file_the_engine_refuses_keeps_only_its_own_jobs(self):
        """sd-server reads the headers of its model's file before it is up: one damaged file, and the good clips of its other models waited the whole night, as every try
        and every "Riprendi" went to the first job again. No job is lost, and what waits for the user still does after a restart."""
        flash = self.app.registry.add(classify.classify(add_hyperflow(os.path.join(self.dir, "h3"))))["id"]
        png = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\7" * 64).decode()
        self.app.fail.add(self.clip)
        self.app.reserved = "a moment"  # they are all in the queue before the first is tried
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.5):
            refused, good, also_refused, last = (self.jobs.submit(model, {"prompt": "x", **more}) for model, more in (
                (self.clip, {"reference_images": [png]}), (flash, {}), (self.clip, {}), (flash, {})))
            self.app.reserved = self.app.ended = None
            self.assertEqual([self.finished(job, 30)["state"] for job in (good, last)], ["done", "done"])
            self.assertEqual(self.app.switched[:2], [self.clip, flash])
            self.assertTrue(helpers.wait_until(lambda: (self.jobs.overview()["paused"] or {}).get("owner"), 20))
        view = self.jobs.overview()
        self.assertEqual((view["paused"]["code"], view["paused"]["model_id"], view["paused"]["gates"], view["failed"], [job["id"] for job in view["queue"]]),
                         ("engine_unavailable", self.clip, [], [], [refused["id"], also_refused["id"]]))
        self.assertEqual((self.app.switched.count(self.clip), self.queued_images()), (mediajobs.START_TRIES, [refused["id"] + "-1.png"]))
        jobs = self.restart()
        late = jobs.submit(flash, {"prompt": "sent after a restart"})
        self.assertEqual(self.finished(late, 30)["state"], "done")
        self.assertEqual(([job["paused"] for job in jobs.overview()["queue"]], self.app.switched), ([view["paused"]] * 2, [flash]))
        jobs.resume_queue()  # the file was put right
        self.assertEqual([self.finished(job, 30)["state"] for job in (refused, also_refused)], ["done", "done"])

    def models_of_sdcpp(self):
        """Two more models of sd-server, beside `clip`."""
        return [self.app.registry.add(classify.classify(path))["id"] for path in (add_hyperflow(os.path.join(self.dir, "h3")), h3_set(os.path.join(self.dir, "other")))]

    def held_for_the_owner(self, starts=mediajobs.START_TRIES):
        """What the queue waits for its user for, once it does after `starts` starts of this launcher's engines."""
        self.assertTrue(helpers.wait_until(lambda: len(self.app.switched) >= starts and (self.jobs.overview()["paused"] or {}).get("owner"), 10), self.jobs.overview()["paused"])
        return self.jobs.overview()["paused"]

    @mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.2)
    def test_a_good_clip_that_comes_after_the_refused_model_used_up_its_tries_is_made(self):
        """The refused model was alone in the queue: its three failed starts say nothing of sd-server. Before, they kept every clip of the engine for the user, and the good
        one was never tried."""
        good_model, _ = self.models_of_sdcpp()
        self.app.fail.add(self.clip)
        refused = self.jobs.submit(self.clip, {"prompt": "x"})
        paused = self.held_for_the_owner()
        self.assertIsNone(self.jobs.busy_model())  # the chat may run meanwhile
        good = self.jobs.submit(good_model, {"prompt": "y"})
        self.assertEqual(self.finished(good)["state"], "done")
        self.assertEqual((paused["code"], paused["model_id"], paused["gates"]), ("engine_unavailable", self.clip, []))
        self.assertEqual((self.jobs.job(refused["id"])["paused"], self.jobs.overview()["paused"]), (paused, paused))
        self.assertEqual(self.app.switched, [self.clip] * mediajobs.START_TRIES + [good_model])  # the refused one is not tried again by itself

    @mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.2)
    def test_a_good_clip_that_lacked_memory_during_the_tries_is_made_when_the_memory_is_back(self):
        """Nothing was started for it, so the failed starts were the refused model's alone. Before, it waited for the user with the memory back."""
        good_model, _ = self.models_of_sdcpp()
        switch_model = self.app.switch_model

        def by_model(model_id, gone=None):
            self.app.fail_with = lacks_memory() if model_id == good_model else None
            switch_model(model_id, gone)

        self.app.switch_model = by_model
        self.app.fail |= {self.clip, good_model}
        self.app.reserved = "a moment"  # both are in the queue before the first is tried
        refused, good = self.jobs.submit(self.clip, {"prompt": "x"}), self.jobs.submit(good_model, {"prompt": "y"})
        self.app.reserved = self.app.ended = None
        self.assertTrue(helpers.wait_until(lambda: (self.jobs.job(refused["id"])["paused"] or {}).get("owner"), 10))
        self.app.fail.discard(good_model)  # the memory is back
        self.assertEqual(self.finished(good)["state"], "done")
        self.assertEqual((self.jobs.overview()["paused"]["model_id"], self.app.switched.count(self.clip)), (self.clip, mediajobs.START_TRIES))

    @mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.2)
    def test_resume_with_the_file_still_damaged_holds_its_model_alone_again(self):
        """The press that the page offers: before, the three tries that followed it with nothing else in the queue made the model's hold the engine's."""
        good_model, _ = self.models_of_sdcpp()
        self.app.fail.add(self.clip)
        self.app.reserved = "a moment"  # both are in the queue before the first is tried
        refused, good = self.jobs.submit(self.clip, {"prompt": "x"}), self.jobs.submit(good_model, {"prompt": "y"})
        self.app.reserved = self.app.ended = None
        self.assertEqual(self.finished(good)["state"], "done")
        paused = self.held_for_the_owner(starts=mediajobs.START_TRIES + 1)
        self.jobs.resume_queue()
        again = self.held_for_the_owner(starts=2 * mediajobs.START_TRIES + 1)
        late = self.jobs.submit(good_model, {"prompt": "z"})
        self.assertEqual(self.finished(late)["state"], "done")
        self.assertEqual((paused["model_id"], again, self.app.switched.count(self.clip)), (self.clip, paused, 2 * mediajobs.START_TRIES))
        self.app.fail.clear()  # the file was put right
        self.jobs.resume_queue()
        self.assertEqual(self.finished(refused)["state"], "done")

    @mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.2)
    def test_a_second_model_that_does_not_start_either_holds_the_whole_engine(self):
        """The engine itself does not start: after the three tries of the first model the second costs one start more, and a third none, also after a restart. "Riprendi"
        reaches each of them, whatever becomes of the first."""
        second_model, third_model = self.models_of_sdcpp()
        self.app.fail |= {self.clip, second_model, third_model}
        first = self.jobs.submit(self.clip, {"prompt": "x"})
        self.assertEqual(self.held_for_the_owner()["model_id"], self.clip)
        second = self.jobs.submit(second_model, {"prompt": "y"})
        paused = self.held_for_the_owner(starts=mediajobs.START_TRIES + 1)
        self.assertEqual((paused["model_id"], paused["message"]), (None, "the engine did not start 4 times: %s did not load" % second_model))
        third = self.jobs.submit(third_model, {"prompt": "z"})
        time.sleep(1.5)
        self.assertEqual([job["paused"] for job in self.jobs.overview()["queue"]], [paused] * 3)
        self.assertEqual(self.app.switched, [self.clip] * mediajobs.START_TRIES + [second_model])
        jobs = self.restart()
        self.app.fail.add(self.clip)
        time.sleep(1.5)
        self.assertEqual(([job["paused"] for job in jobs.overview()["queue"]], self.app.switched), ([paused] * 3, []))
        jobs.resume_queue()
        self.assertEqual([self.finished(job)["state"] for job in (second, third)], ["done", "done"])
        self.assertEqual((self.held_for_the_owner()["model_id"], jobs.job(first["id"])["state"]), (self.clip, "waiting"))

    @mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.2)
    def test_the_engine_counts_only_the_starts_that_failed_since_it_last_came_up(self):
        """A model that waits for its user does not make a second one of the next model that is refused: the engine came up in between, and it comes up with the third."""
        second_model, third_model = self.models_of_sdcpp()
        self.app.fail.add(self.clip)
        first = self.jobs.submit(self.clip, {"prompt": "x"})
        self.held_for_the_owner()
        self.assertEqual(self.finished(self.jobs.submit(second_model, {"prompt": "y"}))["state"], "done")
        self.app.fail.add(second_model)  # its file is damaged now
        second = self.jobs.submit(second_model, {"prompt": "y again"})
        self.assertTrue(helpers.wait_until(lambda: (self.jobs.job(second["id"])["paused"] or {}).get("owner"), 10))
        self.assertEqual([self.jobs.job(job["id"])["paused"]["model_id"] for job in (first, second)], [self.clip, second_model])
        self.assertEqual(self.finished(self.jobs.submit(third_model, {"prompt": "z"}))["state"], "done")
        self.assertEqual(self.app.switched, [self.clip] * mediajobs.START_TRIES + [second_model] * (1 + mediajobs.START_TRIES) + [third_model])

    def test_a_queue_file_that_the_launcher_of_22_december_wrote_is_taken_up_as_it_is(self):
        """The records are those of e41e8f49, in service since 12:00 on 2026-12-22, key by key. For it three failed starts of one model kept the whole engine, as here the
        picture's: that hold stays what it was until the user resumes the queue, and nothing in the file is lost, whatever the queue as a whole waited for."""
        good_model, _ = self.models_of_sdcpp()
        png = b"\x89PNG\r\n\x1a\n" + b"\7" * 64

        def kept(message, model_id, reason):
            return {"by": None, "code": "engine_unavailable", "gates": [], "message": message, "model_id": model_id, "owner": True, "reason": reason}

        def record(job_id, model_id, kind, family, params, wait, state="waiting", restarted=0):
            seen = {**params, **({"reference_images": [{"bytes": len(png), "mime": "image/png"}]} if "reference_images" in params else {})}
            return {"job": {"created_at": None, "engine_exit": None, "error": None, "family": family, "finished_at": None, "id": job_id, "item": None, "kind": kind, "message": None,
                            "model_id": model_id, "model_name": "a model", "nodes": [], "params": seen, "restarted": restarted, "stage": None, "state": state, "step": None,
                            "steps": None, "submitted_at": 1797937772.06, "timeline": []}, "params": params, "wait": wait}

        size = {"fps": 24.0, "frames": 56, "height": 480, "negative": "", "steps": 8, "width": 864}
        engine_s = kept("the engine did not start 3 times: %s did not load" % self.image, None, "%s did not load" % self.image)
        model_s = kept("the engine did not start 3 times with this model: %s did not load" % self.clip, self.clip, "%s did not load" % self.clip)
        records = [record("0" * 16, self.image, "image", "qwen_image21", {"height": 1024, "negative": "", "prompt": "un gatto", "seed": 1, "steps": 25, "width": 1024,
                                                                          "reference_images": [{"file": "0" * 16 + "-1.png", "mime": "image/png"}]}, engine_s),
                   record("1" * 16, self.clip, "video", "minimax_h3", {**size, "hires_height": 0, "hires_width": 0, "prompt": "la pioggia", "seed": 2}, model_s),
                   record("2" * 16, good_model, "video", "hyperflow_h3_flash", {**size, "prompt": "la neve", "seed": 3, "steps": 6}, None, restarted=1)]
        failed = {**record("3" * 16, self.video, "video", "wan22_ti2v_5b", {**size, "prompt": "una volpe", "seed": 4}, None)["job"], "created_at": 1797937772.01,
                  "error": "no usable registered model", "finished_at": 1797937772.02, "message": "unknown_model", "state": "failed", "timeline": [{"stage": "start", "t": 0.0}]}
        stopped = {"by": None, "code": "engine_stop_asked", "message": "the engine was stopped for its user", "owner": True}
        media_dir = os.path.join(self.dir, "data", "media")
        for held in (None, stopped):
            with self.subTest(held=held):
                self.jobs.close()
                shutil.rmtree(media_dir, ignore_errors=True)
                os.makedirs(os.path.join(media_dir, "queue"))
                with open(os.path.join(media_dir, "queue", "0" * 16 + "-1.png"), "wb") as stream:
                    stream.write(png)
                with open(os.path.join(media_dir, "queue.json"), "w") as stream:
                    json.dump({"clean": True, "failed": [failed], "held": held, "jobs": records, "schema_version": 1}, stream)
                jobs = self.restart(held=True)
                self.assertEqual([(job["id"], job["params"], job["submitted_at"], job["restarted"], job["state"]) for job in jobs.overview()["queue"]],
                                 [(one["job"]["id"], one["job"]["params"], 1797937772.06, one["job"]["restarted"], "waiting") for one in records])
                self.assertEqual([job["id"] for job in jobs.overview()["failed"]], [failed["id"]])
                self.assertEqual((os.path.exists(os.path.join(media_dir, "queue.json.bad")), self.queued_images()), (False, ["0" * 16 + "-1.png"]))
                self.assertEqual([(one["params"], one["wait"]) for one in self.queue_file()["jobs"]], [(one["params"], one["wait"]) for one in records])  # as the new launcher writes them
                self.go()
                if held is None:  # what waited for nobody goes on by itself, and the rest is not even tried
                    self.assertEqual(self.finished({"id": "2" * 16})["state"], "done")
                time.sleep(1.5)
                waiting = [(job["id"], job["paused"]) for job in jobs.overview()["queue"]]
                self.assertEqual(waiting, [("0" * 16, engine_s), ("1" * 16, model_s)] if held is None else [(one["job"]["id"], stopped) for one in records])
                self.assertEqual(self.app.switched, [good_model] if held is None else [])
                jobs.resume_queue()
                self.assertEqual([self.finished(one["job"])["state"] for one in records], ["done"] * 3)
                self.assertTrue(any(png in body for _, body in self.comfy.uploads))
                self.comfy.uploads.clear()

    @mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.1)
    def test_each_engine_that_used_up_its_tries_waits_for_its_owner_after_a_restart_with_its_own_reason(self):
        self.app.fail |= {self.image, self.clip}
        picture, clip = self.jobs.submit(self.image, {"prompt": "x"}), self.jobs.submit(self.clip, {"prompt": "y"})
        self.assertTrue(helpers.wait_until(lambda: (self.jobs.overview()["paused"] or {}).get("owner"), 20))
        jobs = self.restart()
        time.sleep(1.5)
        self.assertEqual([(job["id"], job["paused"]["owner"], job["paused"]["reason"]) for job in jobs.overview()["queue"]],
                         [(picture["id"], True, "%s did not load" % self.image), (clip["id"], True, "%s did not load" % self.clip)])
        self.assertEqual((jobs.overview()["paused"]["owner"], self.app.switched), (True, []))
        jobs.resume_queue()
        self.assertEqual([self.finished(job, 30)["state"] for job in (picture, clip)], ["done", "done"])

    @mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.1)
    def test_an_engine_that_used_up_its_tries_is_not_started_by_a_restart_while_the_other_goes(self):
        """The queue as a whole did not wait for its user, and the next launcher started ComfyUI three times more, each time under the chat's model."""
        self.app.fail.add(self.image)
        picture = self.jobs.submit(self.image, {"prompt": "x"})
        self.assertTrue(helpers.wait_until(lambda: (self.jobs.overview()["paused"] or {}).get("owner"), 20))
        self.app.reserved = "overgear"
        clip = self.jobs.submit(self.clip, {"prompt": "y"})
        jobs = self.restart()
        self.assertEqual(self.finished(clip, 30)["state"], "done")
        time.sleep(1.5)
        self.assertEqual(((jobs.overview()["paused"] or {}).get("owner"), self.app.switched), (True, [self.clip]))
        jobs.resume_queue()
        self.assertEqual(self.finished(picture, 30)["state"], "done")


class FailedWriteTest(QueueOnDisk):
    """queue.json cannot be written (a full disk) when a job is stopped: the failure is logged once, the stopped job's
    image stays until a write without the job succeeds, the worker writes again by itself, and after a restart the job
    does not come back."""
    mode = "slow"

    def test_a_failed_write_is_tried_again_until_it_succeeds(self):
        png = b"\x89PNG\r\n\x1a\n" + b"\4" * 64
        self.comfy.steps = 60
        job = self.jobs.submit(self.image, {"prompt": "x", "reference_images": ["data:image/png;base64," + base64.b64encode(png).decode()]})
        self.assertTrue(helpers.wait_until(lambda: self.jobs.job(job["id"])["step"], 5))
        store = self.jobs._queue_store
        with mock.patch.object(store, "_write", side_effect=OSError(errno.ENOSPC, "No space left on device")):
            self.jobs.cancel(job["id"])
            self.assertTrue(helpers.wait_until(lambda: self.jobs.job(job["id"])["state"] == "cancelled", 15))
            time.sleep(2.5)  # the worker tries again once a second meanwhile
            self.assertEqual([record["job"]["id"] for record in self.queue_file()["jobs"]], [job["id"]])  # as it was
            self.assertEqual(self.queued_images(), [job["id"] + "-1.png"])  # the file still names it
        self.assertEqual(len([line for line in self.app.logged if "was not written" in line]), 1, self.app.logged)
        self.assertTrue(helpers.wait_until(lambda: not self.jobs._dirty, 5))  # written again by itself
        self.assertEqual((self.queue_file()["jobs"], self.queued_images()), ([], []))
        self.assertTrue(any("written to" in line and "again" in line for line in self.app.logged), self.app.logged)
        self.assertEqual(self.restart(held=True).overview()["queue"], [])

    def test_a_failed_write_at_the_restart_is_tried_again_too(self):
        """The queue taken up writes the file as it now is (a job whose model is gone has left it); a write that fails
        then is tried again by the worker, also with no job waiting."""
        self.app.reserved = "overgear"
        job = self.jobs.submit(self.video, {"prompt": "x", "frames": 25})
        self.assertTrue(self.app.registry.remove(self.video))
        self.app = FakeApp(self.dir, self.port)
        self.jobs = mediajobs.MediaJobs(self.app, os.path.join(self.dir, "data"))
        with mock.patch.object(self.jobs._queue_store, "_write", side_effect=OSError(errno.ENOSPC, "No space left on device")):
            self.jobs.resume()
            self.assertEqual(self.jobs.job(job["id"])["message"], "unknown_model")
            self.assertTrue(self.jobs._dirty)
            self.assertEqual([record["job"]["id"] for record in self.queue_file()["jobs"]], [job["id"]])
        self.assertTrue(helpers.wait_until(lambda: not self.jobs._dirty, 5))
        self.assertEqual(self.queue_file()["jobs"], [])

    def test_a_job_whose_images_cannot_be_written_is_refused(self):
        self.app.reserved = "overgear"
        os.makedirs(os.path.dirname(self.jobs.queue_dir), exist_ok=True)
        open(self.jobs.queue_dir, "w").close()  # a file where the folder goes: no image can be written
        url = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\1" * 64).decode()
        with self.assertRaises(mediajobs.MediaError) as caught:
            self.jobs.submit(self.image, {"prompt": "x", "reference_images": [url]})
        self.assertEqual(caught.exception.code, "storage_failed")
        self.assertEqual(self.jobs.overview()["queue"], [])
        self.assertEqual(httpd.Handler.MEDIA_STATUS["storage_failed"], 507)


class LtxSubjectJobsTest(unittest.TestCase):
    """LTX-2.5 clips with subject images: the slot embeddings written beside the images and removed after the job, and
    the engine restarted when a job's LoRA set differs from the one the running engine has loaded."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.port = helpers_free_port()
        self.app = FakeApp(self.dir, self.port)
        self.output = self.app.adapters["comfyui"].work_dir("output")
        self.comfy = fake_comfyui.FakeComfy(self.output, "ok", steps=2)
        self.server = fake_comfyui.serve(self.port, self.comfy)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        folder = os.path.join(self.dir, "ltx")
        path = ltx_set(folder)
        self.lora = add_subject_lora(folder)
        self.model = self.app.registry.add(classify.classify(path))["id"]
        self.app.supervisor.model_id = self.model
        self.jobs = mediajobs.MediaJobs(self.app, os.path.join(self.dir, "data"))

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def run_job(self, images):
        job_id = self.jobs.submit(self.model, {"prompt": "immagine 1 runs", "frames": 25, "reference_images": images})["id"]
        self.assertTrue(helpers.wait_until(lambda: self.jobs.job(job_id)["state"] in mediajobs.FINISHED, 10))
        job = self.jobs.job(job_id)
        self.assertEqual(job["state"], "done", job["error"])
        return self.comfy.prompts[-1]["prompt"]

    def test_subjects_and_the_lora_restart(self):
        png = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\1" * 64).decode()
        graph = self.run_job([png, png])  # subjects 1 and 2
        self.assertEqual(graph["lora"]["inputs"]["lora_name"], "LTX-2.5-Licon-MSR-V2.safetensors")
        self.assertEqual(graph["6"]["inputs"]["text"], "Image 1 runs")
        latent = graph["slot1"]["inputs"]["latent"]
        self.assertTrue(latent.endswith("-2.latent"))
        self.assertFalse(os.path.exists(self.app.adapters["comfyui"].work_dir("input", latent)))  # removed after
        self.assertEqual(self.app.supervisor.stops, 0)  # the first job on this engine
        self.run_job([png, png])  # the same LoRA set: the engine stays
        self.assertEqual(self.app.supervisor.stops, 0)
        plain = self.run_job([None, None, None, None, None, png])  # a start frame alone: no LoRA, a new engine
        self.assertNotIn("lora", plain)
        self.assertEqual(self.app.supervisor.stops, 1)
        self.run_job(None)
        self.assertEqual(self.app.supervisor.stops, 1)
        self.run_job([png])  # back to the LoRA
        self.assertEqual(self.app.supervisor.stops, 2)


class KleinJobTest(unittest.TestCase):
    """A FLUX.2 klein picture with two reference images through the queue: the steps come from the workflow's scheduler."""

    def test_a_picture_with_two_references(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patch = klein_fingerprint()
        patch.start()
        self.addCleanup(patch.stop)
        port = helpers_free_port()
        app = FakeApp(tmp.name, port)
        comfy = fake_comfyui.FakeComfy(app.adapters["comfyui"].work_dir("output"), "ok")
        server = fake_comfyui.serve(port, comfy)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        model = app.registry.add(classify.classify(klein_set(os.path.join(tmp.name, "klein"))))["id"]
        jobs = mediajobs.MediaJobs(app, os.path.join(tmp.name, "data"))
        png = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\1" * 64).decode()
        job_id = jobs.submit(model, {"prompt": "immagine 1 e immagine 2 su un molo", "reference_images": [png, png]})["id"]
        self.assertTrue(helpers.wait_until(lambda: jobs.job(job_id)["state"] in mediajobs.FINISHED, 10))
        job = jobs.job(job_id)
        self.assertEqual(job["state"], "done", job["error"])
        sampled, = [entry for entry in job["timeline"] if entry["stage"] == "sample"]
        self.assertEqual((sampled["step"], sampled["steps"], job["item"]["params"]["steps_fixed"]), (4, 4, "4"))
        self.assertEqual((job["item"]["mime"], job["item"]["prompt"]), ("image/png", "image 1 e image 2 su un molo"))
        self.assertEqual(len(comfy.uploads), 2)
        self.assertEqual(os.listdir(comfy.input_dir), [])


class FailingJobsTest(JobsTest):
    mode = "error"

    def test_a_picture(self):
        job = self.finished(self.jobs.submit(self.image, {"prompt": "x"}))
        self.assertEqual((job["state"], job["message"]), ("failed", "generation_failed"))
        self.assertIn("HIP out of memory", job["error"])
        self.assertEqual(self.jobs.history(), [])

    test_a_clip_and_the_history = None
    test_requests_that_are_refused = None


class RefusedJobsTest(JobsTest):
    mode = "refuse"

    def test_a_picture(self):
        job = self.finished(self.jobs.submit(self.image, {"prompt": "x"}))
        self.assertEqual((job["state"], job["message"]), ("failed", "workflow_refused"))
        self.assertIn("unet_name: 'x' not in []", job["error"])

    test_a_clip_and_the_history = None
    test_requests_that_are_refused = None


class SlowJobsTest(JobsTest):
    mode = "slow"

    def test_a_picture(self):
        """A second job waits behind the running one; a stop ends the running job only, and the second runs."""
        self.comfy.steps = 30
        first = self.jobs.submit(self.image, {"prompt": "x"})
        self.assertTrue(helpers.wait_until(lambda: self.jobs.job(first["id"])["step"], 5))
        second = self.jobs.submit(self.video, {"prompt": "y", "frames": 25})
        self.assertEqual((second["state"], second["position"]), ("waiting", 1))
        view = self.jobs.overview()
        self.assertEqual((view["job"]["id"], [job["id"] for job in view["queue"]]), (first["id"], [second["id"]]))
        job = view["job"]
        self.assertEqual((job["state"], job["stage"], job["steps"], job["position"]), ("running", "sample", 30, None))
        # the nodes so far: the loader with its time, the sampler that runs (no time yet)
        self.assertEqual([(n["node"], n["class"]) for n in job["nodes"]], [("1", "UnetLoaderGGUF"), ("7", "KSampler")])
        self.assertEqual((type(job["nodes"][0]["s"]), job["nodes"][1]["s"]), (float, None))
        self.comfy.steps = 2  # the second job's
        self.assertEqual(self.jobs.cancel()["id"], first["id"])
        self.assertEqual(self.finished(first)["state"], "cancelled")
        self.assertEqual(self.finished(second)["state"], "done")
        self.assertEqual(self.app.switched, [self.image, self.video])

    def test_the_engine_stops_under_a_job(self):
        self.comfy.steps = 30
        job = self.jobs.submit(self.image, {"prompt": "x"})
        self.assertTrue(helpers.wait_until(lambda: self.jobs.job(job["id"])["step"], 5))
        self.app.supervisor.state = "stopping"
        self.comfy.clients.clear()  # no more messages: the job notices that the engine is gone
        job = self.finished(job)
        self.assertEqual((job["state"], job["message"], job["error"], job["engine_exit"]),
                         ("failed", "engine_stopped", "the engine was stopped while generating", None))

    test_a_clip_and_the_history = None
    test_requests_that_are_refused = None


class SdcppJobsTest(unittest.TestCase):
    """MiniMax-H3 through the fake sd-server's job API."""

    def start(self, mode="ok", steps=4):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        port = helpers_free_port()
        self.app = FakeApp(self.tmp.name, port)
        self.app.supervisor.engine = "sdcpp"
        self.fake = fake_sdcpp.FakeSdcpp(mode, steps)
        server = fake_sdcpp.serve(port, self.fake)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.h3 = self.app.registry.add(classify.classify(h3_set(os.path.join(self.tmp.name, "h3"))))["id"]
        self.jobs = mediajobs.MediaJobs(self.app, os.path.join(self.tmp.name, "data"))

    def finished(self, job, timeout=15.0):
        self.assertTrue(helpers.wait_until(lambda: self.jobs.job(job["id"])["state"] in mediajobs.FINISHED, timeout))
        return self.jobs.job(job["id"])

    def test_a_clip_with_sound(self):
        self.start()
        job = self.finished(self.jobs.submit(self.h3, {"prompt": "a red fox in the snow", "frames": 39, "seed": 7}))
        self.assertEqual(job["state"], "done", job["error"])
        item = job["item"]
        self.assertEqual((item["engine"], item["audio"], item["params"]["frames"], item["params"]["seed"]),
                         ("sdcpp", True, 39, 7))
        self.assertNotIn("nodes", item["timings"])  # sd-server's job API names no nodes
        self.assertIn(item["mime"], ("video/webm", "video/mp4"))  # MP4 when ffmpeg could re-encode it
        body = self.fake.requests[0]
        self.assertEqual((body["prompt"], body["video_frames"], body["sample_params"]["guidance"]["txt_cfg"]),
                         ("a red fox in the snow", 39, 1.0))
        with open(self.jobs.file_path(item["file"]), "rb") as stream:
            self.assertTrue(stream.read())

    def test_hyperflow_sends_its_schedule(self):
        self.start()
        flash = self.app.registry.add(classify.classify(add_hyperflow(os.path.join(self.tmp.name, "h3"))))["id"]
        job = self.finished(self.jobs.submit(flash, {"prompt": "a red fox in the snow", "steps": 4, "frames": 39}))
        self.assertEqual(job["state"], "done", job["error"])
        self.assertEqual((job["item"]["family"], job["item"]["label"], job["item"]["audio"]),
                         ("hyperflow_h3_flash", "HyperFlow H3 Flash", True))
        sample = self.fake.requests[0]["sample_params"]
        self.assertEqual((sample["sample_steps"], sample["custom_sigmas"]), (4, media.HYPERFLOW_SIGMAS[4]))

    def test_failure_refusal_and_cancel(self):
        self.start("error")
        job = self.finished(self.jobs.submit(self.h3, {"prompt": "x"}))
        self.assertEqual((job["state"], job["message"]), ("failed", "generation_failed"))
        self.assertIn("returned no results", job["error"])
        self.fake.mode = "refuse"
        job = self.finished(self.jobs.submit(self.h3, {"prompt": "x"}))
        self.assertEqual((job["state"], job["message"]), ("failed", "workflow_refused"))
        self.assertIn("multiple of 32", job["error"])
        self.fake.mode, self.fake.steps = "slow", 40
        job = self.jobs.submit(self.h3, {"prompt": "x"})
        self.assertTrue(helpers.wait_until(lambda: self.jobs.job(job["id"])["stage"] == "sample", 10))
        self.jobs.cancel(job["id"])
        self.assertEqual(self.finished(job)["state"], "cancelled")

    def test_a_stop_the_engine_does_not_obey_ends_the_engine(self):
        self.start("slow", steps=200)
        self.fake.deaf = True
        job = self.jobs.submit(self.h3, {"prompt": "x"})
        self.assertTrue(helpers.wait_until(lambda: self.jobs.job(job["id"])["stage"] == "sample", 10))
        stops = self.app.supervisor.stops
        with mock.patch.object(mediajobs, "CANCEL_GRACE_S", 1.0):
            self.jobs.cancel()
            job = self.finished(job)
        self.assertEqual((job["state"], job["message"]), ("cancelled", "cancelled"))
        self.assertEqual(self.app.supervisor.stops, stops + 1)


class ApiTest(unittest.TestCase):
    """The launcher with a comfyui engine that the supervisor starts (the fake ComfyUI, as a process)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        cfg = config.load({"data_dir": os.path.join(self.dir, "data"), "state_dir": os.path.join(self.dir, "state"),
                           "port": 0}, env={}, file_path=os.path.join(self.dir, "none.json"))
        self.supervisor = supervisor.Supervisor(cfg["state_dir"], helpers.patient(20), 2, 0.1)
        comfy = ComfyuiAdapter(sys.executable, fake_comfyui_root(self.dir), cfg["state_dir"], port_base=ports.port_base("comfyui"))
        sdcpp = SdcppAdapter(fake_sdcpp_server(self.dir), port_base=ports.port_base("sdcpp"))
        adapters = {"llama-vulkan": helpers.llama_adapter(self.dir), "comfyui": comfy, "sdcpp": sdcpp}
        self.app = httpd.App(cfg, registry.Registry(cfg["data_dir"]), benchdb.BenchDB(cfg["data_dir"]),
                             self.supervisor, adapters, lambda: fixtures.fake_hardware(vram_mib=24560))
        self.app.log_stream = io.StringIO()  # the launcher's log lines of the loads are not the test's output
        self.server = httpd.make_server(self.app, "127.0.0.1", 0)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        # FAKE_COMFYUI_HOLD: a clip stays after its first step while this file exists, so that a test acts while it runs
        self.hold = os.path.join(self.dir, "hold")
        open(self.hold, "w").close()

    def tearDown(self):
        self.supervisor.stop(wait=True)
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def let_go(self):
        """The held clips go on (FAKE_COMFYUI_HOLD)."""
        os.remove(self.hold)

    def test_the_memory_gate_reads_the_patches_comfyui_was_built_with(self):
        d = classify.classify(ltx_set(os.path.join(self.dir, "ltx")))
        d["bytes"]["files"] = 60 << 30  # a denoiser beyond the VRAM and the RAM of the reading
        hardware = fixtures.fake_hardware(vram_mib=24560, ram_available_mib=30 * 1024)

        def memory():
            return next(g for g in self.app.decide(d, hardware)["engines"]["comfyui"]["gates"] if g["code"] == "memory")
        self.assertFalse(memory()["ok"])  # no record: a build that says nothing of its patches
        with open(os.path.join(self.dir, "comfyui", "firemine-patches.txt"), "w") as handle:  # fake_comfyui_root's checkout
            handle.write("\n".join(sorted(matrix.COMFYUI_STAGED_PATCHES)) + "\n")
        self.assertTrue(memory()["ok"])  # read again at the next decision, with no restart
        self.assertEqual(memory()["params"]["engine_ram_gib"], matrix.COST_CONSTANTS["comfyui_staged_ram_gib"][0])

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=helpers.patient(20))
        data = None if body is None else json.dumps(body).encode()
        conn.request(method, path, body=data, headers={"Host": "127.0.0.1:%d" % self.port, **(headers or {}),
                                                       **({"Content-Type": "application/json"} if data else {})})
        response = conn.getresponse()
        raw = response.read()
        conn.close()
        kind = response.getheader("Content-Type") or ""
        return response.status, (json.loads(raw) if raw and kind.startswith("application/json") else raw), response

    def finished(self, job_id, timeout=30.0):
        """GET /api/media/jobs/<id> once the job has finished."""
        self.assertTrue(helpers.wait_until(lambda: self.request("GET", "/api/media/jobs/" + job_id)[1]["job"]["state"]
                                           in mediajobs.FINISHED, timeout))
        return self.request("GET", "/api/media/jobs/" + job_id)[1]["job"]

    def test_every_port_is_of_this_process_s_block(self):
        """Two suites that looked from the same numbers were given one port: the job of one found the other's ComfyUI there and failed ("port 19430 answers, but
        process ... holds it, not the engine this start began"), whatever the time it was given."""
        block = range(ports.PORT_BASE, ports.PORT_BASE + ports.BLOCK_SIZE)
        looked_from = {name: adapter.port_base for name, adapter in self.app.adapters.items()}
        self.assertEqual({name: base for name, base in {**looked_from, "the fakes of the other tests": helpers_free_port()}.items() if base not in block}, {})

    def test_a_clip_through_the_api(self):
        status, body, _ = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})
        self.assertEqual(status, 201, body)
        model = body["model"]
        self.assertEqual((model["media"]["kind"], model["decision"]["choice"]), ("video", "comfyui"))
        self.assertEqual(model["media"]["settings"]["params"]["frames"]["default"], 49)
        status, body, _ = self.request("POST", "/api/media/jobs", {"model_id": model["id"], "params": {"prompt": "a fox", "steps": 4}})
        self.assertEqual(status, 202, body)
        self.assertEqual((body["job"]["state"], body["job"]["position"]), ("waiting", 1))
        job = self.finished(body["job"]["id"])
        self.assertEqual(job["state"], "done", job)
        self.assertEqual(self.request("GET", "/api/media/jobs")[1], {"job": job, "queue": [], "paused": None, "failed": []})
        self.assertEqual([node["class"] for node in job["item"]["timings"]["nodes"]], ["UnetLoaderGGUF", "KSampler", "SaveVideo"])
        self.assertEqual(self.app.supervisor.status()["engine"], "comfyui")
        self.assertTrue(job["item"]["engine_loaded"])
        items = self.request("GET", "/api/media/history")[1]["items"]
        self.assertEqual([i["id"] for i in items], [job["item"]["id"]])
        status, raw, response = self.request("GET", "/api/media/files/" + items[0]["file"])
        self.assertEqual((status, response.getheader("Content-Type")), (200, "video/mp4"))
        self.assertTrue(raw.startswith(b"\0\0\0\x18ftyp"))
        self.assertEqual(response.getheader("Accept-Ranges"), "bytes")
        for header, part, content_range in (("bytes=0-3", raw[:4], "bytes 0-3/%d" % len(raw)),
                                            ("bytes=4-", raw[4:], "bytes 4-%d/%d" % (len(raw) - 1, len(raw))),
                                            ("bytes=-2", raw[-2:], "bytes %d-%d/%d" % (len(raw) - 2, len(raw) - 1, len(raw)))):
            status, got, response = self.request("GET", "/api/media/files/" + items[0]["file"], headers={"Range": header})
            self.assertEqual((status, got, response.getheader("Content-Range")), (206, part, content_range))
        status, _, response = self.request("GET", "/api/media/files/" + items[0]["file"], headers={"Range": "bytes=999999-"})
        self.assertEqual((status, response.getheader("Content-Range")), (416, "bytes */%d" % len(raw)))
        _, _, response = self.request("GET", "/api/media/files/%s?download=1" % items[0]["file"])
        self.assertIn("attachment", response.getheader("Content-Disposition"))
        self.assertIn("blob:", response.getheader("Content-Security-Policy"))
        # ComfyUI serves no /v1: a chat request names nothing, or names the video model
        status, body, _ = self.request("POST", "/v1/chat/completions", {"messages": []})
        self.assertEqual((status, body["error"]["code"]), (503, "no_engine"))
        status, body, _ = self.request("POST", "/v1/chat/completions", {"model": model["id"], "messages": []})
        self.assertEqual((status, body["error"]["code"]), (400, "not_a_language_model"))
        status, body, _ = self.request("POST", "/api/bench", {"suite": "quick"})
        self.assertEqual((status, body["error"]["code"]), (409, "no_engine"))
        status, body, _ = self.request("POST", "/api/calibrate", {"model_id": model["id"]})
        self.assertEqual((status, body["error"]["code"]), (400, "not_a_language_model"))
        self.assertEqual(self.request("DELETE", "/api/media/history/" + items[0]["id"])[0], 204)
        self.assertEqual(self.request("GET", "/api/media/files/" + items[0]["file"])[0], 404)

    def test_a_clip_waits_for_an_engine_that_an_update_of_the_system_broke(self):
        """The refusal is the launcher's own: it looks at the engine before each start, and the first look that finds it whole makes the clip."""
        comfyui, views = self.app.adapters["comfyui"], []
        open(os.path.join(comfyui.root, "requirements.txt"), "w").close()  # the checkout is there, without its Python
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        python, comfyui.python = comfyui.python, os.path.join(self.dir, "gone", "python")
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.2):
            clip = self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": "a fox", "steps": 4}})[1]["job"]
            self.assertTrue(helpers.wait_until(lambda: views.append(self.request("GET", "/api/media/jobs")[1]) or views[-1]["paused"], 10), views[-1])
            self.assertEqual((views[-1]["paused"]["code"], views[-1]["paused"]["reason"], views[-1]["failed"]),
                             ("engine_unavailable", "Il motore delle immagini e dei filmati non parte: manca il suo ambiente Python.", []))
            comfyui.python = python
            self.assertEqual(self.finished(clip["id"])["state"], "done")

    def test_a_request_may_be_as_large_as_its_reference_images(self):
        """Four photos of 600 kB are over the 1 MiB of the other requests; each image has its own limit (REFERENCE_MAX_BYTES)."""
        url = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + bytes(600_000)).decode()
        with klein_fingerprint():
            model = self.request("POST", "/api/models", {"path": klein_set(os.path.join(self.dir, "klein"))})[1]["model"]
            status, body, _ = self.request("POST", "/api/media/jobs", {"model_id": model["id"], "params": {
                "prompt": "x", "reference_images": [url] * 4}})
            self.assertEqual(status, 202, body)
            self.assertEqual(self.finished(body["job"]["id"])["state"], "done")
        most = max(len(spec.get("references", ())) for spec in media.FAMILIES.values())  # MiniMax-H3 Ref2VA's nine
        self.assertGreater(httpd.MAX_MEDIA_BODY, most * media.REFERENCE_MAX_BYTES * 4 // 3)

    def test_switching_from_comfyui_to_sdcpp(self):
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        h3 = self.request("POST", "/api/models", {"path": h3_set(os.path.join(self.dir, "h3"))})[1]["model"]
        self.assertEqual((h3["decision"]["choice"], h3["media"]["engine"], h3["media"]["audio"]), ("sdcpp", "sdcpp", True))
        self.assertEqual((h3["media"]["weights"], h3["media"]["recommended"], h3["media"]["preferred"]), ("Q4_K", None, False))
        ltx = self.request("POST", "/api/models", {"path": ltx_set(os.path.join(self.dir, "ltx"))})[1]["model"]
        self.assertTrue(ltx["media"]["preferred"])  # the user's choice, proposed first on the Video page
        flash = self.request("POST", "/api/models", {"path": add_hyperflow(os.path.join(self.dir, "h3"))})[1]["model"]
        self.assertEqual((flash["media"]["family"], flash["media"]["weights"], flash["media"]["recommended"]),
                         ("hyperflow_h3_flash", "Q8_0", True))
        self.assertEqual(h3["media"]["settings"]["lengths"], media.FAMILIES["minimax_h3"]["lengths"])
        llm = self.request("POST", "/api/models", {"path": fixtures.small_gguf(self.dir)})[1]["model"]
        ids = []
        for model in (wan, h3):  # both sent at once: the clip on sd-server waits for the one on ComfyUI
            status, body, _ = self.request("POST", "/api/media/jobs", {"model_id": model["id"],
                                                                       "params": {"prompt": "a fox", "steps": 4}})
            self.assertEqual(status, 202, body)
            ids.append(body["job"]["id"])
        self.assertEqual(body["job"]["state"], "waiting")
        # a /v1 request for a language model does not take the GPU from the queue
        status, body, _ = self.request("POST", "/v1/chat/completions", {"model": llm["id"], "messages": []})
        self.assertEqual((status, body["error"]["code"]), (409, "media_running"))
        jobs = [self.finished(job_id) for job_id in ids]
        self.assertEqual([job["state"] for job in jobs], ["done", "done"], jobs)
        self.assertLessEqual(jobs[0]["finished_at"], jobs[1]["created_at"])
        self.assertEqual(self.app.supervisor.status()["engine"], "sdcpp")
        status, body, _ = self.request("POST", "/v1/chat/completions", {"messages": []})
        self.assertEqual((status, body["error"]["code"]), (503, "no_engine"))  # sd-server serves no /v1 either

    def test_the_queue_yields_to_a_reservation(self):
        """Three clips in the queue and a reservation asked for during the first, as overgear asks (again every half
        second here, every 5 s there): refused while the clip runs, granted once it is done, with the engine stopped and
        the other two waiting; once released, the queue makes both. No job ran while the reservation stood."""
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        llm = self.request("POST", "/api/models", {"path": fixtures.small_gguf(self.dir)})[1]["model"]
        with mock.patch.dict(os.environ, {"FAKE_COMFYUI_MODE": "slow", "FAKE_COMFYUI_STEPS": "8", "FAKE_COMFYUI_HOLD": self.hold}), \
                mock.patch.object(mediajobs, "RESERVE_GRACE_S", 1.0):
            ids = [self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": prompt}})[1]["job"]["id"]
                   for prompt in ("first", "second", "third")]
            self.assertTrue(helpers.wait_until(
                lambda: self.request("GET", "/api/media/jobs/" + ids[0])[1]["job"]["state"] == "running", 30))
            reserve = {"by": "overgear", "reason": "a series"}
            status, body, _ = self.request("POST", "/api/gpu/reserve", reserve)
            self.assertEqual((status, body["error"]["code"]), (409, "media_running"))
            self.let_go()
            deadline = time.time() + helpers.patient(30)
            while status != 200 and time.time() < deadline:
                time.sleep(0.5)
                status, body, _ = self.request("POST", "/api/gpu/reserve", reserve)
            self.assertEqual(status, 200, body)
            granted, reservation = time.time(), body["id"]
            self.assertTrue(helpers.wait_until(  # the queue looks at the GPU once a second
                lambda: (self.request("GET", "/api/media/jobs")[1]["paused"] or {}).get("code") == "gpu_reserved", 5))
            view = self.request("GET", "/api/media/jobs")[1]
            self.assertEqual((view["job"]["id"], view["job"]["state"]), (ids[0], "done"))
            self.assertEqual([job["id"] for job in view["queue"]], ids[1:])
            self.assertEqual((view["paused"]["code"], view["paused"]["by"]), ("gpu_reserved", "overgear"))
            self.assertEqual(self.supervisor.status()["state"], "stopped")  # the reservation stopped ComfyUI
            status, body, _ = self.request("POST", "/v1/chat/completions", {"model": llm["id"], "messages": []})
            self.assertEqual((status, body["error"]["code"]), (409, "media_running"))  # the queue still holds its turn
            time.sleep(2)
            self.assertEqual([self.request("GET", "/api/media/jobs/" + job_id)[1]["job"]["state"] for job_id in ids[1:]],
                             ["waiting", "waiting"])
            self.assertEqual(self.request("POST", "/api/gpu/release", {"id": reservation})[0], 204)
            released = time.time()
            jobs = [self.finished(job_id, 60) for job_id in ids]
        self.assertEqual([job["state"] for job in jobs], ["done"] * 3, jobs)
        self.assertLessEqual(jobs[0]["finished_at"], granted)
        self.assertTrue(all(job["created_at"] >= released for job in jobs[1:]), jobs)

    def test_a_job_sent_just_after_a_reservation_ends_waits_a_moment(self):
        """A series of overgear's reserves again within a second of each release: a job sent in that gap waits
        RESERVE_GRACE_S from the release, although no job waited while the reservation stood (the App says when it ended)."""
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        with mock.patch.object(mediajobs, "RESERVE_GRACE_S", 3600.0):  # the job is seen waiting however slow the machine is
            status, held, _ = self.request("POST", "/api/gpu/reserve", {"by": "overgear", "reason": "a series"})
            self.assertEqual(status, 200, held)
            self.assertEqual(self.request("POST", "/api/gpu/release", {"id": held["id"]})[0], 204)
            released = time.time()
            job = self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": "x"}})[1]["job"]
            self.assertTrue(helpers.wait_until(
                lambda: self.request("GET", "/api/media/jobs/" + job["id"])[1]["job"]["paused"] is not None, 2))
            paused = self.request("GET", "/api/media/jobs")[1]["paused"]
            self.assertEqual((paused["code"], paused["by"]), ("gpu_released", "overgear"))
            mediajobs.RESERVE_GRACE_S = 2.0  # then 2 s from the release, which the queue's next look counts
            job = self.finished(job["id"])
        self.assertEqual(job["state"], "done", job["error"])
        self.assertGreater(job["created_at"] - released, 1.8)

    def test_a_refused_reservation_holds_the_queue_only_until_one_is_granted(self):
        """Refused while a clip runs (the queue then starts no other job), granted once it is done and released at once:
        a job sent then waits the moment after the release, not the 30 s kept for a refusal (RESERVE_ASKED_S)."""
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        # a refusal kept an hour: a queue that still counted it would hold the second job far past any wait of this test
        with mock.patch.dict(os.environ, {"FAKE_COMFYUI_MODE": "slow", "FAKE_COMFYUI_STEPS": "6", "FAKE_COMFYUI_HOLD": self.hold}), \
                mock.patch.object(mediajobs, "RESERVE_GRACE_S", 0.5), mock.patch.object(mediajobs, "RESERVE_ASKED_S", 3600.0):
            first = self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": "1"}})[1]["job"]
            self.assertTrue(helpers.wait_until(
                lambda: self.request("GET", "/api/media/jobs/" + first["id"])[1]["job"]["state"] == "running", 30))
            reserve = {"by": "overgear", "reason": "a series"}
            self.assertEqual(self.request("POST", "/api/gpu/reserve", reserve)[1]["error"]["code"], "media_running")
            self.let_go()
            self.assertEqual(self.finished(first["id"])["state"], "done")
            status, held, _ = self.request("POST", "/api/gpu/reserve", reserve)
            self.assertEqual(status, 200, held)
            self.assertEqual(self.request("POST", "/api/gpu/release", {"id": held["id"]})[0], 204)
            released = time.time()
            second = self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": "2"}})[1]["job"]
            self.assertTrue(helpers.wait_until(
                lambda: self.request("GET", "/api/media/jobs/" + second["id"])[1]["job"]["state"] != "waiting", 5))
        self.assertLess(self.request("GET", "/api/media/jobs/" + second["id"])[1]["job"]["created_at"] - released, helpers.patient(3.0))
        self.assertEqual(self.finished(second["id"])["state"], "done")

    def test_a_job_that_waits_for_another_load_obeys_a_stop_before_it_loads(self):
        """A language model's load holds App._switch (App._load_model) for minutes; a job that starts meanwhile waits for
        the lock. A stop sent then ends it once it has the lock, before it stops anything or starts ComfyUI."""
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        with self.app._switch:
            job = self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": "x"}})[1]["job"]
            self.assertTrue(helpers.wait_until(
                lambda: self.request("GET", "/api/media/jobs/" + job["id"])[1]["job"]["state"] == "loading", 5))
            self.assertEqual(self.request("POST", "/api/media/jobs/cancel", {"id": job["id"]})[0], 200)
        job = self.finished(job["id"])
        self.assertEqual((job["state"], job["error"]), ("cancelled", "stopped before it started"))
        self.assertIsNone(self.supervisor.status()["engine"])  # nothing was started for it

    def test_a_job_that_waits_for_another_load_yields_to_a_reservation_refused_meanwhile(self):
        """overgear's reserve took App._switch before the waiting job and was refused (409 media_running, the job was
        `loading`): the job yields once it has the lock, loads nothing and waits for the reservation."""
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        with self.app._switch:
            job = self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": "x"}})[1]["job"]
            self.assertTrue(helpers.wait_until(
                lambda: self.request("GET", "/api/media/jobs/" + job["id"])[1]["job"]["state"] == "loading", 5))
            self.app.media.reservation_refused("overgear")  # what App.reserve_gpu does when it finds the job loading
        self.assertTrue(helpers.wait_until(
            lambda: self.request("GET", "/api/media/jobs/" + job["id"])[1]["job"]["state"] == "waiting", 5))
        paused = self.request("GET", "/api/media/jobs")[1]["paused"]
        self.assertEqual((paused["code"], paused["by"]), ("gpu_asked", "overgear"))
        self.assertIsNone(self.supervisor.status()["engine"])
        self.assertEqual(self.request("POST", "/api/media/jobs/cancel", {"all": True})[0], 200)

    def test_no_engine_start_of_another_model_while_a_job_waits(self):
        """The queue waits (here: a reservation was refused while a job ran, and none granted since): a start of the
        language model from the Control Center is refused as a /v1 request naming it is, and the clip then runs."""
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        llm = self.request("POST", "/api/models", {"path": fixtures.small_gguf(self.dir)})[1]["model"]
        with mock.patch.object(mediajobs, "RESERVE_ASKED_S", 3600.0):  # the refusal holds the queue however slow the machine is
            self.app.media.reservation_refused("overgear")
            job = self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": "x"}})[1]["job"]
            self.assertTrue(helpers.wait_until(
                lambda: self.request("GET", "/api/media/jobs/" + job["id"])[1]["job"]["paused"] is not None, 5))
            for path, body in (("/api/engine/start", {"model_id": llm["id"]}), ("/v1/chat/completions", {"model": llm["id"], "messages": []})):
                status, answer, _ = self.request("POST", path, body)
                self.assertEqual((status, answer["error"]["code"]), (409, "media_running"), path)
            self.assertIsNone(self.supervisor.status()["engine"])
            self.app.media.reservation_granted()
            self.assertEqual(self.finished(job["id"])["state"], "done")

    def test_paused_says_at_once_what_holds_the_queue(self):
        """`paused` is what holds the queue when the view is made, not at the worker's last look: a reservation refused
        while a clip runs shows on the very next GET for the job behind it, and so do the grant and the release."""
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        with mock.patch.dict(os.environ, {"FAKE_COMFYUI_MODE": "slow", "FAKE_COMFYUI_STEPS": "8", "FAKE_COMFYUI_HOLD": self.hold}), \
                mock.patch.object(mediajobs, "RESERVE_GRACE_S", 3600.0):  # the release is seen however slow the machine is
            first, second = (self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": prompt}})[1]["job"]
                             for prompt in ("1", "2"))
            self.assertTrue(helpers.wait_until(
                lambda: self.request("GET", "/api/media/jobs/" + first["id"])[1]["job"]["state"] == "running", 30))
            self.assertIsNone(self.request("GET", "/api/media/jobs")[1]["paused"])  # the second waits for the first only
            reserve = {"by": "overgear", "reason": "a series"}
            self.assertEqual(self.request("POST", "/api/gpu/reserve", reserve)[1]["error"]["code"], "media_running")
            view = self.request("GET", "/api/media/jobs")[1]
            self.assertEqual((view["paused"]["code"], view["queue"][0]["paused"]["code"], view["job"]["state"]),
                             ("gpu_asked", "gpu_asked", "running"))
            self.assertEqual(self.request("GET", "/api/media/jobs/" + second["id"])[1]["job"]["paused"]["by"], "overgear")
            self.let_go()
            self.assertEqual(self.finished(first["id"])["state"], "done")
            status, held, _ = self.request("POST", "/api/gpu/reserve", reserve)
            self.assertEqual(status, 200, held)
            self.assertEqual(self.request("GET", "/api/media/jobs")[1]["paused"]["code"], "gpu_reserved")
            self.assertEqual(self.request("POST", "/api/gpu/release", {"id": held["id"]})[0], 204)
            self.assertEqual(self.request("GET", "/api/media/jobs")[1]["paused"]["code"], "gpu_released")
            mediajobs.RESERVE_GRACE_S = 0.0  # the queue's next look starts the second job
            self.assertEqual(self.finished(second["id"])["state"], "done")

    def test_a_job_sent_while_the_gpu_is_reserved_waits_and_stops_at_once(self):
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        status, held, _ = self.request("POST", "/api/gpu/reserve", {"by": "overgear", "reason": "a series"})
        self.assertEqual(status, 200, held)
        job = self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": "x"}})[1]["job"]
        self.assertTrue(helpers.wait_until(
            lambda: self.request("GET", "/api/media/jobs/" + job["id"])[1]["job"]["paused"] is not None, 10))
        paused = self.request("GET", "/api/media/jobs")[1]["paused"]
        self.assertEqual((paused["code"], paused["by"]), ("gpu_reserved", "overgear"))
        status, body, _ = self.request("POST", "/api/media/jobs/cancel", {"id": job["id"]})
        self.assertEqual((status, body["job"]["state"]), (200, "cancelled"))
        self.assertEqual(self.supervisor.status()["engine"], None)  # no engine was started for it
        self.assertEqual(self.request("POST", "/api/gpu/release", {"id": held["id"]})[0], 204)

    def test_a_person_s_stop_holds_the_queue_and_resume_lets_it_go_on(self):
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        with mock.patch.dict(os.environ, {"FAKE_COMFYUI_MODE": "slow", "FAKE_COMFYUI_STEPS": "8"}):
            job = self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": "x"}})[1]["job"]
            self.assertTrue(helpers.wait_until(lambda: self.request("GET", "/api/media/jobs/" + job["id"])[1]["job"]["step"], 30))
            status, answer, _ = self.request("POST", "/api/engine/stop", {"hold_queue": True})
            self.assertEqual((status, answer["queue_held"]), (202, True))
            self.assertTrue(helpers.wait_until(lambda: self.request("GET", "/api/media/jobs/" + job["id"])[1]["job"]["state"] == "waiting", 20))
            view = self.request("GET", "/api/media/jobs")[1]
            self.assertEqual((view["queue"][0]["id"], view["paused"]["code"], view["failed"]), (job["id"], "engine_stop_asked", []))
            self.assertTrue(helpers.wait_until(lambda: self.supervisor.status()["state"] == "stopped", 20))
            time.sleep(1.5)
            self.assertEqual(self.supervisor.status()["state"], "stopped")  # nothing starts it again
            self.assertEqual(self.request("POST", "/api/media/jobs/resume", {})[0], 200)
            job = self.finished(job["id"], 60)
        self.assertEqual(job["state"], "done", job["error"])
        self.assertFalse(self.request("POST", "/api/engine/stop", {"hold_queue": True})[1]["queue_held"])  # nothing waits

    def test_a_program_s_stop_takes_the_card_and_the_queue_goes_on_by_itself(self):
        """What `firemine bench` and a count of overgear's do: stop the engine under a clip, start a model of their own at once and work with it. The clip goes back
        and is made when nobody uses the engine any more: nobody is there to press "Riprendi"."""
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        llm = self.request("POST", "/api/models", {"path": fixtures.small_gguf(self.dir)})[1]["model"]
        with mock.patch.dict(os.environ, {"FAKE_COMFYUI_MODE": "slow", "FAKE_COMFYUI_STEPS": "8", "FAKE_COMFYUI_HOLD": self.hold}), \
                mock.patch.object(mediajobs, "TOLD_TO_STOP_WAIT_S", 3600.0):  # the program's own engine is seen however slow the machine is
            job = self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": "x"}})[1]["job"]
            self.assertTrue(helpers.wait_until(lambda: self.request("GET", "/api/media/jobs/" + job["id"])[1]["job"]["step"], 30))
            status, answer, _ = self.request("POST", "/api/engine/stop", {})
            self.assertEqual((status, answer["queue_held"]), (202, False))
            self.assertTrue(helpers.wait_until(lambda: self.supervisor.status()["state"] == "stopped", 20))
            status, answer, _ = self.request("POST", "/api/engine/start", {"model_id": llm["id"]})
            self.assertEqual(status, 202, answer)  # not 409 media_running: the clip has given the card up
            self.assertTrue(helpers.wait_until(lambda: self.supervisor.status()["state"] == "ready", 20))
            view = self.request("GET", "/api/media/jobs")[1]
            self.assertEqual(([(queued["id"], queued["restarted"]) for queued in view["queue"]], view["paused"]["code"], view["paused"].get("owner"), view["failed"]),
                             ([(job["id"], 0)], "engine_told_to_stop", None, []))
            self.assertIsNone(self.app.engine_last_used())  # it is up, and nobody has asked it anything
            with self.app.serving(None):  # a /v1 request of the program's
                self.assertIsNotNone(self.app.engine_last_used())
            self.let_go()
            mediajobs.TOLD_TO_STOP_WAIT_S = 1.0
            job = self.finished(job["id"], 60)
        self.assertEqual((job["state"], job["restarted"]), ("done", 0), job["error"])

    def test_a_short_answer_between_two_looks_of_the_queue_keeps_the_card_after_a_program_s_stop(self):
        """The queue looks at the engine once a second: before, it missed the answers of a chat that end sooner, and took the card from a chat in use."""
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        llm = self.request("POST", "/api/models", {"path": fixtures.small_gguf(self.dir)})[1]["model"]

        def ask(method, path, **body):
            """The answer's status, once the launcher's thread has ended too."""
            status = self.request(method, path, body or None)[0]
            self.assertTrue(helpers.wait_until(lambda: not self.app._inflight, 5))
            return status

        chat = {"model": llm["id"], "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
        with mock.patch.object(mediajobs, "TOLD_TO_STOP_WAIT_S", 3600.0), mock.patch.object(mediajobs, "RESERVE_GRACE_S", 0.0):
            held = self.request("POST", "/api/gpu/reserve", {"by": "overgear", "reason": "a series"})[1]  # the clip only waits when the program stops the engine
            job = self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": "x"}})[1]["job"]
            self.assertFalse(self.request("POST", "/api/engine/stop", {})[1]["queue_held"])
            self.assertEqual(self.request("POST", "/api/gpu/release", {"id": held["id"]})[0], 204)
            self.assertEqual((ask("POST", "/v1/chat/completions", messages=[]), self.app.engine_last_used()), (503, None))  # refused: it used no engine
            self.assertEqual(ask("POST", "/v1/chat/completions", **chat), 200)
            used = self.app.engine_last_used()
            self.assertEqual((ask("GET", "/v1/models"), self.app.engine_last_used()), (200, used))  # nor does a client that asks for the list over and over
            time.sleep(3)
            self.assertEqual(ask("POST", "/v1/chat/completions", **chat), 200)
            last = time.time() - (time.monotonic() - self.app.engine_last_used())  # its end, however late this thread goes on
            mediajobs.TOLD_TO_STOP_WAIT_S = 4.0
            job = self.finished(job["id"], 60)
        self.assertEqual(job["state"], "done", job["error"])
        self.assertGreater(job["created_at"] - last, 3.5)  # counted from the end of the short answer, not from the engine's start 3 s before it

    def test_a_clip_that_finds_no_memory_waits_for_it(self):
        """The memory gate of App.start_plan (kind `resource`), as it answered at 04:44 on 2026-12-22: 16.9 GiB of RAM available for a clip that needs more. The
        job waits and says what is missing, a language model may be asked for, and the clip runs when the memory is back."""
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        hardware = self.app.hardware_fn
        self.app.hardware_fn = lambda: fixtures.fake_hardware(vram_mib=1, ram_available_mib=0)
        job = self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": "x"}})[1]["job"]
        self.assertTrue(helpers.wait_until(lambda: (self.request("GET", "/api/media/jobs")[1]["paused"] or {}).get("code") == "engine_unavailable", 10),
                        self.request("GET", "/api/media/jobs/" + job["id"])[1])
        view = self.request("GET", "/api/media/jobs")[1]
        self.assertEqual(([queued["id"] for queued in view["queue"]], view["failed"]), ([job["id"]], []))
        self.assertIn("GiB of model files", view["paused"]["message"])
        self.assertNotIn("is an image or video model", view["paused"]["message"])  # what is missing, not why the other engines read no clip
        self.app.hardware_fn = hardware
        self.request("POST", "/api/media/jobs/resume", {})
        self.assertEqual(self.finished(job["id"])["state"], "done")

    def test_the_clip_that_the_matrix_refuses_for_memory_lets_the_next_go_ahead(self):
        """LTX-2.5's denoiser is longer (a sparse file) than the VRAM and the RAM of the reading: the matrix refuses this clip alone, and the Wan clip sent after it is
        made. The job says what is missing in figures (the gate's `params`), and it runs when the memory is back."""
        path = ltx_set(os.path.join(self.dir, "ltx"))
        os.truncate(path, 40 << 30)
        ltx, wan = (self.request("POST", "/api/models", {"path": name})[1]["model"] for name in (path, wan_set(os.path.join(self.dir, "wan"))))
        self.app.hardware_fn = lambda: fixtures.fake_hardware(vram_mib=24560, ram_available_mib=8 * 1024)
        # the steps: LTX-2.5's workflow has a list of sigmas in place of a count, which the fake would read
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 3600.0), mock.patch.dict(os.environ, {"FAKE_COMFYUI_STEPS": "2"}):
            first, second = (self.request("POST", "/api/media/jobs", {"model_id": model["id"], "params": {"prompt": "x", "frames": 25}})[1]["job"] for model in (ltx, wan))
            self.assertEqual(self.finished(second["id"])["state"], "done")
            view = self.request("GET", "/api/media/jobs")[1]
            queued, = view["queue"]
            self.assertEqual((queued["id"], queued["paused"], view["paused"]["code"], view["failed"]), (first["id"], view["paused"], "engine_unavailable", []))
            memory, = view["paused"]["gates"]
            self.assertEqual((memory["code"], memory["kind"], memory["params"]["files_gib"] > memory["params"]["vram_gib"] + memory["params"]["ram_gib"]),
                             ("memory", "resource", True))
            self.app.hardware_fn = lambda: fixtures.fake_hardware(vram_mib=24560, ram_available_mib=56 * 1024)
            self.assertEqual(self.request("POST", "/api/media/jobs/resume", {})[0], 200)
            job = self.finished(first["id"])
        self.assertEqual(job["state"], "done", job["error"])

    def test_a_comfyui_that_is_not_built_fails_no_clip(self):
        """Its build script is at work, or did not finish."""
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        main = os.path.join(self.dir, "comfyui", "main.py")
        os.rename(main, main + ".away")
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.2):
            job = self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": "x"}})[1]["job"]
            self.assertTrue(helpers.wait_until(lambda: (self.request("GET", "/api/media/jobs")[1]["paused"] or {}).get("owner"), 20),
                            self.request("GET", "/api/media/jobs/" + job["id"])[1])
            view = self.request("GET", "/api/media/jobs")[1]
            self.assertEqual((view["paused"]["code"], view["paused"]["reason"], view["failed"]), ("engine_unavailable", "the comfyui engine is not built", []))
        os.rename(main + ".away", main)
        self.assertEqual(self.request("POST", "/api/media/jobs/resume", {})[0], 200)
        self.assertEqual(self.finished(job["id"])["state"], "done")

    def tune_comfyui(self, model_id):
        """scripts/tune-comfyui.py as a process, for one picture of this model."""
        settings = os.path.join(self.dir, "firemine.json")
        with open(settings, "w") as stream:  # a venv whose PyTorch can be read: the script names the table before its jobs
            json.dump({"port": self.port, "data_dir": self.app.config["data_dir"], "state_dir": self.app.config["state_dir"],
                       "comfyui": {"python": fake_torch_venv(os.path.join(self.dir, "tune"))}}, stream)
        script = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts", "tune-comfyui.py")
        command = subprocess.Popen([sys.executable, script, "--config", settings, "--model", model_id, "--sizes", "1024x1024"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(command.communicate)
        self.addCleanup(command.kill)
        return command

    def tuning_flag(self):
        folder = os.path.join(self.app.config["state_dir"], "comfyui", "tunableop")
        return os.listdir(folder) if os.path.isdir(folder) else []

    def test_tune_comfyui_ends_when_comfyui_does_not_start(self):
        """The whole command, as a process: before, its picture waited for a user whom nobody had told, and it never ended."""
        model = self.request("POST", "/api/models", {"path": qwen_image_set(os.path.join(self.dir, "q"))})[1]["model"]
        os.remove(os.path.join(self.dir, "comfyui", "main.py"))  # ComfyUI is not built
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.2):
            command = self.tune_comfyui(model["id"])
            _, said = command.communicate(timeout=helpers.patient(20))
        self.assertEqual((command.returncode, said), (1, "the engine did not start 3 times with this model: the comfyui engine is not built\n"))
        view = self.request("GET", "/api/media/jobs")[1]
        self.assertEqual((view["queue"], view["failed"], self.tuning_flag()), ([], [], []))

    def test_tune_comfyui_says_that_the_queue_waited_for_its_owner_before_it(self):
        """His own picture used up the tries, and he did not press "Riprendi" once ComfyUI was there again: nothing is started, and his picture stays."""
        model = self.request("POST", "/api/models", {"path": qwen_image_set(os.path.join(self.dir, "q"))})[1]["model"]
        main = os.path.join(self.dir, "comfyui", "main.py")
        os.rename(main, main + ".away")
        with mock.patch.object(mediajobs, "ENGINE_RETRY_S", 0.2), mock.patch.object(mediajobs, "TOLD_TO_STOP_WAIT_S", 1.0):
            mine = self.request("POST", "/api/media/jobs", {"model_id": model["id"], "params": {"prompt": "x"}})[1]["job"]
            self.assertTrue(helpers.wait_until(lambda: (self.request("GET", "/api/media/jobs")[1]["paused"] or {}).get("owner"), 20))
            os.rename(main + ".away", main)
            command = self.tune_comfyui(model["id"])
            _, said = command.communicate(timeout=helpers.patient(20))
        self.assertEqual(command.returncode, 1)
        self.assertIn("was not tried", said)
        self.assertIn("the comfyui engine is not built", said)  # the old reason
        self.assertEqual(([job["id"] for job in self.request("GET", "/api/media/jobs")[1]["queue"]], self.app.supervisor.status()["state"], self.tuning_flag()),
                         ([mine["id"]], "stopped", []))

    def test_tune_comfyui_takes_its_picture_out_of_a_launcher_that_was_away(self):
        """A restart of the launcher while the picture waits. The flag goes before the launcher is back: the engine that it starts for the next picture must not tune."""
        model = self.request("POST", "/api/models", {"path": qwen_image_set(os.path.join(self.dir, "q"))})[1]["model"]
        self.request("POST", "/api/gpu/reserve", {"by": "overgear", "reason": "a series"})  # the picture only waits
        command = self.tune_comfyui(model["id"])
        self.assertTrue(helpers.wait_until(lambda: self.request("GET", "/api/media/jobs")[1]["queue"], 20))
        self.assertEqual(self.tuning_flag(), ["tuning"])
        self.server.shutdown()
        self.server.socket.settimeout(helpers.patient(20))
        for _ in range(2):  # its look at the picture and its first cancel: no answer
            self.server.socket.accept()[0].close()
        self.server.socket.settimeout(None)
        self.assertTrue(helpers.wait_until(lambda: not self.tuning_flag(), 2))
        self.assertIsNone(command.poll())
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        _, said = command.communicate(timeout=helpers.patient(20))
        self.assertEqual((command.returncode, self.request("GET", "/api/media/jobs")[1]["queue"]), (1, []))
        self.assertRegex(said, "^the launcher is not answering on port %d .*: start it with `scripts/firemine serve` in another terminal\n$" % self.port)

    def test_a_clip_whose_model_lacks_a_file_fails_and_does_not_wait_for_ever(self):
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        plan = self.app.start_plan
        def without_vae(entry, *args, **kwargs):  # the companion file went away after the job was sent
            entry = copy.deepcopy(entry)
            entry["descriptor"]["media"]["problems"] = [{"code": "missing", "message": "no VAE beside it"}]
            return plan(entry, *args, **kwargs)
        with mock.patch.object(self.app, "start_plan", without_vae):
            job = self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": "x"}})[1]["job"]
            job = self.finished(job["id"])
        self.assertEqual((job["state"], job["message"]), ("failed", "no_eligible_engine"), job["error"])

    def test_a_dismissal_names_a_failed_job(self):
        for body, status, code in (({}, 400, "bad_request"), ({"id": "x"}, 400, "bad_request"), ({"id": "0" * 16}, 404, "not_found")):
            answer = self.request("POST", "/api/media/jobs/dismiss", body)
            self.assertEqual((answer[0], answer[1]["error"]["code"]), (status, code), body)
        self.assertEqual(self.request("POST", "/api/media/jobs/dismiss", {"all": True})[1]["failed"], [])

    def test_a_comfyui_that_exits_fails_its_job_as_engine_stopped(self):
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        with mock.patch.dict(os.environ, {"FAKE_COMFYUI_MODE": "die"}):  # the process exits with 134 at the second step
            job = self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": "x"}})[1]["job"]
            job = self.finished(job["id"])
        self.assertEqual((job["state"], job["message"]), ("failed", "engine_stopped"), job["error"])
        self.assertEqual(job["error"], "the engine exited with code 134 while generating")
        self.assertEqual({key: value for key, value in job["engine_exit"].items() if key != "at"},
                         {"code": 134, "signal": None, "oom_kill": None})  # no scope: the OOM kills are unknown

    def test_a_comfyui_told_to_stop_from_outside_runs_its_job_again(self):
        """SIGTERM to ComfyUI from outside the launcher while it samples (a kill, systemd ending its scope): the supervisor
        says it was told to stop, the job goes back to the head of the queue, `restarted` 1, and once the queue's wait is
        over the launcher, still running, starts ComfyUI again and makes it."""
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        with mock.patch.dict(os.environ, {"FAKE_COMFYUI_MODE": "slow", "FAKE_COMFYUI_STEPS": "8", "FAKE_COMFYUI_HOLD": self.hold}), \
                mock.patch.object(mediajobs, "TOLD_TO_STOP_WAIT_S", 2.0):
            job = self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": "x"}})[1]["job"]
            self.assertTrue(helpers.wait_until(lambda: self.request("GET", "/api/media/jobs/" + job["id"])[1]["job"]["step"], 30))
            os.kill(self.supervisor.status()["pid"], signal.SIGTERM)
            self.let_go()  # the run again goes to its end
            self.assertTrue(helpers.wait_until(
                lambda: self.request("GET", "/api/media/jobs/" + job["id"])[1]["job"]["state"] == "waiting", 10))
            self.assertTrue(self.supervisor.told_to_stop())
            view = self.request("GET", "/api/media/jobs")[1]
            self.assertEqual((view["paused"]["code"], view["queue"][0]["restarted"]), ("engine_told_to_stop", 1))
            job = self.finished(job["id"], 60)
        self.assertEqual((job["state"], job["restarted"]), ("done", 1), job["error"])

    def test_a_comfyui_that_the_oom_killer_kills_fails_its_job_as_out_of_memory(self):
        """The kernel's OOM killer sends SIGKILL to ComfyUI in its scope while it samples: the slice of the engines' scopes
        counts the kill (a memory.events of the test's, as test_supervisor's), and the job says it, with the record."""
        wan = self.request("POST", "/api/models", {"path": wan_set(os.path.join(self.dir, "wan"))})[1]["model"]
        events = os.path.join(self.dir, "memory.events")

        def write_events(kills):
            with open(events, "w") as stream:
                stream.write("low 0\nhigh 0\nmax 0\noom %d\noom_kill %d\noom_group_kill 0\n" % (kills, kills))

        write_events(4)  # kills of engines before this one
        self.supervisor.engine_slice = "firemine-test.slice"
        with mock.patch.dict(os.environ, {"FAKE_COMFYUI_MODE": "slow", "FAKE_COMFYUI_STEPS": "100", "FAKE_COMFYUI_HOLD": self.hold}), \
                mock.patch.object(supervisor, "own_scope", return_value=["env", "--"]), \
                mock.patch.object(supervisor, "engine_slice_events", return_value=events):
            job = self.request("POST", "/api/media/jobs", {"model_id": wan["id"], "params": {"prompt": "x"}})[1]["job"]
            self.assertTrue(helpers.wait_until(lambda: self.request("GET", "/api/media/jobs/" + job["id"])[1]["job"]["step"], 20))
        write_events(5)
        os.kill(self.supervisor.status()["pid"], signal.SIGKILL)
        job = self.finished(job["id"])
        self.assertEqual((job["state"], job["message"]), ("failed", "engine_stopped"), job["error"])
        self.assertEqual(job["error"], "the engine was killed by SIGKILL while generating: out of memory, the kernel's OOM killer "
                                       "killed 1 process of its scope (oom_kill in memory.events)")
        self.assertEqual({key: value for key, value in job["engine_exit"].items() if key != "at"},
                         {"code": None, "signal": "SIGKILL", "oom_kill": 1})
        self.assertEqual(job["engine_exit"], self.request("GET", "/api/status")[1]["engine"]["exit"])

    def test_bad_requests(self):
        self.assertEqual(self.request("POST", "/api/media/jobs", {"model_id": 3})[0], 400)
        status, body, _ = self.request("POST", "/api/media/jobs", {"model_id": "nope", "params": {"prompt": "x"}})
        self.assertEqual((status, body["error"]["code"]), (404, "unknown_model"))
        self.assertEqual(self.request("GET", "/api/media/files/..%2Fhistory.json")[0], 404)
        self.assertEqual(self.request("GET", "/api/media/jobs")[1], {"job": None, "queue": [], "paused": None, "failed": []})
        status, body, _ = self.request("GET", "/api/media/jobs/" + "0" * 16)
        self.assertEqual((status, body["error"]["code"]), (404, "not_found"))
        self.assertEqual(self.request("POST", "/api/media/jobs/cancel", {})[1], {"job": None})
        status, body, _ = self.request("POST", "/api/media/jobs/cancel", {"id": "0" * 16})
        self.assertEqual((status, body["error"]["code"]), (404, "not_found"))
        for bad in ({"id": "nope"}, {"id": 7}, {"all": 1}, {"all": True, "id": "0" * 16}):
            self.assertEqual(self.request("POST", "/api/media/jobs/cancel", bad)[0], 400, bad)
        for bad in (1, "true", None):  # whose wish a stop is must be said clearly: a queue held by mistake waits until somebody looks
            status, body, _ = self.request("POST", "/api/engine/stop", {"hold_queue": bad})
            self.assertEqual((status, body["error"]["code"]), (400, "bad_request"), bad)
        self.assertEqual(self.request("DELETE", "/api/media/history/" + "0" * 16)[0], 404)


if __name__ == "__main__":
    unittest.main()
