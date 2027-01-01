#!/usr/bin/env python3
"""Download the files of an image or video model for the launcher's `comfyui` engine (docs/multi-engine.md,
"Image and video").

    scripts/fetch-media-models.py                       list the sets, their sizes and what is on disk
    scripts/fetch-media-models.py qwen-image-2.1        download one set into models/<directory>/
    scripts/fetch-media-models.py --dest DIR <set>      another models folder

A set is one directory: the diffusion model's GGUF at its top (the file `firemine add` registers), its text
encoder under text_encoders/ and its VAE under vae/, which is where the classifier looks for them. Every file is
named here by repository, revision, path, size and SHA-256: nothing is chosen by a listing. A download resumes
(`<file>.part`), is checked against the size and the hash, and only then takes its final name. A file that no
repository offers as a GGUF of the current weights is made here: its bf16 source is downloaded and checked the same
way (`<file>.source`), scripts/gguf-text-encoder.py converts it under ComfyUI's Python (scripts/build-comfyui.sh),
the result is checked against its own size and hash, and the source is deleted. Standard library only; no Hugging
Face account is needed for these repositories.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GIB = 1 << 30
COMFYUI_PYTHON = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"),
                              "firemine/venv-comfyui/bin/python")

# set -> directory under models/, licence (read it before use), and the files:
# (repository, revision, path in the repository, path in the directory, bytes, sha256), or for a converted file
# (..., bytes, sha256, (source bytes, source sha256, gguf-text-encoder.py arguments)) where the repository path names
# the source
SETS = {
    "qwen-image-2.1": {
        "directory": "Qwen-Image-2.1-GGUF",
        "about": "Qwen-Image-2.1 (7B, text to image, up to 4 subject images), Q8_0 denoiser, Qwen3-VL-8B Q8_0 text "
                 "encoder with its BF16 vision mmproj",
        "licence": "Qwen Research License: non-commercial (research or evaluation) use only; "
                   "https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE. The text encoder is Apache-2.0.",
        "files": [
            ("unsloth/Qwen-Image-2.1-GGUF", "2c31ccd392b367a6637841a143813320a02dff55",
             "qwen-image-2.1-Q8_0.gguf", "qwen-image-2.1-Q8_0.gguf", 7640860384,
             "c0ed4b2ffd56cbe9c3df1e4a4098045256484ebe94ba5a7e4338d35ec046baa5"),
            ("unsloth/Qwen3-VL-8B-Instruct-GGUF", "b93a7ee713758252c555be4210c00540df954dc2",
             "Qwen3-VL-8B-Instruct-Q8_0.gguf", "text_encoders/Qwen3-VL-8B-Instruct-Q8_0.gguf", 8709520224,
             "cb8616bf6ed228982d9e47d7b72b42195342efa26044b0ee1873e61d9e78d3d7"),
            # its vision tower (llama.cpp keeps it apart), for the reference images; ComfyUI-GGUF pairs it with the
            # text encoder by name, so its file name contains the encoder's ("Qwen3-VL-8B-Instruct")
            ("unsloth/Qwen3-VL-8B-Instruct-GGUF", "b93a7ee713758252c555be4210c00540df954dc2",
             "mmproj-BF16.gguf", "text_encoders/mmproj-Qwen3-VL-8B-Instruct-BF16.gguf", 1162569280,
             "6516bb64bae1503a0fcd7ec9fa39655f8c481580be0a0a066397941d9761c9f4"),
            ("Comfy-Org/Qwen-Image-2.1", "aacf31a6d48e707f352ecba714cee0680da3479b",
             "vae/qwen_image_2.1_vae_bf16.safetensors", "vae/qwen_image_2.1_vae_bf16.safetensors", 675509688,
             "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9"),
        ],
    },
    # the VAE is ComfyUI's own copy in full precision: Black Forest Labs' file (vae/ of black-forest-labs/FLUX.2-klein-4B)
    # is the same one rounded to bf16
    "flux.2-klein-4b": {
        "directory": "FLUX.2-klein-4B-GGUF",
        "about": "FLUX.2 [klein] 4B (text to image in 4 steps, up to 4 subject images), Q8_0 denoiser, Qwen3-4B Q8_0 "
                 "text encoder, FLUX.2 VAE",
        "licence": "Apache-2.0, commercial use included (black-forest-labs/FLUX.2-klein-4B, Qwen/Qwen3-4B-GGUF, "
                   "Comfy-Org/Flux-2-Klein-4B)",
        "files": [
            ("unsloth/FLUX.2-klein-4B-GGUF", "a09d5bb51ac4000ccd9643d10e9db3ed14200508",
             "flux-2-klein-4b-Q8_0.gguf", "flux-2-klein-4b-Q8_0.gguf", 4300644928,
             "24a812e8f9b640e21c784164ea48571d8017ca22873696f4badeeabb006d509c"),
            ("Qwen/Qwen3-4B-GGUF", "bc640142c66e1fdd12af0bd68f40445458f3869b",
             "Qwen3-4B-Q8_0.gguf", "text_encoders/Qwen3-4B-Q8_0.gguf", 4280404704,
             "8c2f07f26af9747e41988551106f149b03eb9b5cb6df636027b6bf6278473300"),
            ("Comfy-Org/Flux-2-Klein-4B", "5b3abca5c0dc1ecd4eaf3340868d09063fc1c965",
             "split_files/vae/flux2-vae.safetensors", "vae/flux2-vae.safetensors", 336211292,
             "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3"),
        ],
    },
    "wan2.2-ti2v-5b": {
        "directory": "Wan2.2-TI2V-5B-GGUF",
        "about": "Wan2.2 TI2V-5B (text to video, 720p 24 fps), Q8_0 denoiser, UMT5-XXL Q8_0 text encoder",
        "licence": "Apache-2.0 (Wan-AI/Wan2.2-TI2V-5B, google/umt5-xxl)",
        "files": [
            ("QuantStack/Wan2.2-TI2V-5B-GGUF", "57437632ddd08bdcbd1508c866aa22e126ed51d2",
             "Wan2.2-TI2V-5B-Q8_0.gguf", "Wan2.2-TI2V-5B-Q8_0.gguf", 5400179040,
             "57bece983817ab2f957546683bb670f13be7d99022d45674840cd999a050ea8f"),
            ("city96/umt5-xxl-encoder-gguf", "b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7",
             "umt5-xxl-encoder-Q8_0.gguf", "text_encoders/umt5-xxl-encoder-Q8_0.gguf", 6043068256,
             "2521d4de0bf9e1cc6549866463ceae85e4ec3239bc6063f7488810be39033bbc"),
            ("QuantStack/Wan2.2-TI2V-5B-GGUF", "57437632ddd08bdcbd1508c866aa22e126ed51d2",
             "VAE/Wan2.2_VAE.safetensors", "vae/Wan2.2_VAE.safetensors", 1409400960,
             "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156"),
        ],
    },
    "minimax-h3": {
        "directory": "MiniMax-H3-GGUF",
        "about": "MiniMax-H3 (20B, text to video with stereo audio; fl2va = text and up to two frames), Q4_K denoiser, "
                 "Qwen3-VL-32B Q4_K_M text encoder (the pairing the GGUF card names), video and audio VAEs; "
                 "for the sdcpp engine (stable-diffusion.cpp), the runtime these GGUFs are made for",
        "licence": "MiniMax H3 Community License: worldwide EXCEPT the EU, the UK, the Republic of Korea and the USA; "
                   "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE",
        "files": [
            ("unsloth/MiniMax-H3-GGUF", "babc040eff0084465460ead58fdb8ec44296f8dd",
             "minimax_h3_fl2va_pruned-Q4_K.gguf", "minimax_h3_fl2va_pruned-Q4_K.gguf", 11420663904,
             "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10"),
            ("unsloth/MiniMax-H3-GGUF", "babc040eff0084465460ead58fdb8ec44296f8dd",
             "qwen3vl_32b_minimax_h3-Q4_K_M.gguf", "text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf", 18218065024,
             "11e6efe70a57ce7f4838c47bdbd1a1c4b8ce10e2b7747f1b065990b70f4b05fc"),
            ("unsloth/MiniMax-H3-GGUF", "babc040eff0084465460ead58fdb8ec44296f8dd",
             "vae/minimax_h3_video_vae_fp16.safetensors", "vae/minimax_h3_video_vae_fp16.safetensors", 5207808496,
             "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"),
            ("unsloth/MiniMax-H3-GGUF", "babc040eff0084465460ead58fdb8ec44296f8dd",
             "vae/minimax_h3_audio_vae_fp32.safetensors", "vae/minimax_h3_audio_vae_fp32.safetensors", 605254808,
             "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"),
        ],
    },
    # MiniMax-H3's other checkpoint, beside the fl2va one: same tensors, other weights (media.py tells them apart by
    # a fingerprint of their content); reference images of subjects instead of first and last frames
    "minimax-h3-ref2va": {
        "directory": "MiniMax-H3-GGUF",
        "about": "MiniMax-H3 Ref2VA (reference images of subjects to video with stereo audio), Q8_0 denoiser only: "
                 "fetch the minimax-h3 set first for the text encoder and the VAEs",
        "licence": "MiniMax H3 Community License, as minimax-h3 (not licensed in the EU, the UK, the Republic of Korea "
                   "or the USA); https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE",
        "files": [
            ("unsloth/MiniMax-H3-GGUF", "babc040eff0084465460ead58fdb8ec44296f8dd",
             "minimax_h3_ref2va_pruned-Q8_0.gguf", "minimax_h3_ref2va_pruned-Q8_0.gguf", 21414002784,
             "60f8a47434ec9a925f0aea41d9e0db9cb78ebc46791b7488d621dbd6905e5d89"),
        ],
    },
    # HyperFlow's denoiser goes into MiniMax-H3's folder: it uses the same text encoder and VAEs, and the header checks
    # tell the two denoisers apart (media.py), so each companion role still has exactly one fitting file
    "hyperflow-h3-flash": {
        "directory": "MiniMax-H3-GGUF",
        "about": "HyperFlow H3 Flash (MiniMax-H3 pruned to 14B, 47 blocks, distilled for 4/6/8 steps without CFG), "
                 "fl2va Q8_0 denoiser only (the quantization measured best on this machine): "
                 "fetch the minimax-h3 set first for the text encoder and the VAEs",
        "licence": "MiniMax H3 Community License, as minimax-h3 (not licensed in the EU, the UK, the Republic of Korea "
                   "or the USA); https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash/blob/main/LICENSE",
        "files": [
            ("VideoRebirthAI/hyperflow-h3-flash", "61f1311bb1c8fac290d1c5121f4ebbb44525f446",
             "fl2va_gguf/minimax_h3_fl2va_hyperflow_flash_14b-Q8_0.gguf",
             "minimax_h3_fl2va_hyperflow_flash_14b-Q8_0.gguf", 14929689696,
             "9b7aebc17bd1be998bb82aa65409514c85e97e7b63559b75f206c44db17f7b2b"),
        ],
    },
    # Lightricks/LTX-2.5 is gated; these are ungated copies whose hashes agree across mirrors: unsloth's GGUFs come
    # from the distilled bf16 DiT 31eb3cad (also in comfyicu's mirror of the launch files) and unsloth copied Lightricks
    # revision 49b093a3; the diffusion VAE is comfyicu's launch copy (unchanged since)
    "ltx-2.5": {
        "directory": "LTX-2.5-GGUF",
        "about": "LTX-2.5 (22B audio-video DiT, distilled: 8 + 3 two-stage steps), Q8_0 DiT, Gemma4-12B text encoder "
                 "with the LTX projections, diffusion video VAE, audio VAE, x2 spatial latent upscaler, and "
                 "LiconStudio's Multiple Subject Reference LoRA V2 for subject images",
        "licence": "LTX-2.x Community License: worldwide, free unless the entity has 10 M$ or more annual revenue, "
                   "machine-generated output must be disclosed when published; "
                   "https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x. The MSR LoRA's card says Apache-2.0; "
                   "trained on LTX-2.5, it is also bound by the LTX-2.x licence",
        "files": [
            ("unsloth/LTX-2.5-GGUF", "ac3c540c6025903784336e99b2dc179385c4c3b7",
             "distilled/ltx-2.5-22b-distilled-Q8_0.gguf", "ltx-2.5-22b-distilled-Q8_0.gguf", 22779666816,
             "110f262ab19e1580613fd6d0cc9a58b91ddfd79b5dc603d137f4ba3b62a874ba"),
            # every published GGUF of this encoder was made from the launch-day weights (1c647a94); Lightricks has
            # replaced them since (layers 13-47), so the current bf16 file is converted here
            ("unsloth/LTX-2.5-GGUF", "ac3c540c6025903784336e99b2dc179385c4c3b7",
             "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
             "text_encoders/gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf", 14961325312,
             "e9d658b0b72e42116e7908697964103c9e6a084d039a38ebfbc4cc97668e532f",
             (26263858182, "ef7243612fdae7a75cb4d5cee9433e81380675fb6c213bd98ae74a9cd16561d1",
              ["--arch", "gemma4", "--name", "LTX-2.5 Gemma4-12B text encoder with projections", "--source-id",
               "unsloth/LTX-2.5-GGUF@ac3c540c6025903784336e99b2dc179385c4c3b7 "
               "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors sha256 "
               "ef7243612fdae7a75cb4d5cee9433e81380675fb6c213bd98ae74a9cd16561d1 "
               "(Lightricks/LTX-2.5 revision 49b093a3)"])),
            ("comfyicu/LTX-2.5", "1026e00f808dbd9601911479b22d65b760737dc8",
             "vae/ltx-2.5-video-vae-bf16.safetensors", "vae/ltx-2.5-video-vae-bf16.safetensors", 1472223346,
             "847e14ca7f3355debca0cea4eaa24ac0fbcdf0061da054ac89ca638a869ddba3"),
            ("unsloth/LTX-2.5-GGUF", "ac3c540c6025903784336e99b2dc179385c4c3b7",
             "vae/ltx-2.5-audio-vae-bf16.safetensors", "vae/ltx-2.5-audio-vae-bf16.safetensors", 364866540,
             "c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5"),
            ("unsloth/LTX-2.5-GGUF", "ac3c540c6025903784336e99b2dc179385c4c3b7",
             "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
             "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors", 995778752,
             "eb5a71fe4068ee87ccdb1c3aa635e547ca76bd2d30ae20ae889f2c325c0677e8"),
            # subject images (media.py `subject_lora`): ungated; V2 retrained the video LoRA of V1 and added audio
            # references, which the launcher does not use
            ("LiconStudio/LTX-2.5-Multiple-Subject-Reference", "aa19b48f845995525d8ace60cdc89b842e951ce6",
             "LTX-2.5-Licon-MSR-V2.safetensors", "loras/LTX-2.5-Licon-MSR-V2.safetensors", 2215094328,
             "7cf982168d4f77f44b02943fb458f937f90c89335dcf7cf71b2f425e78bab713"),
        ],
    },
}


def sha256_of(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, part: str, size: int) -> None:
    """Append to `part` from where it stops, until it holds `size` bytes."""
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > size:
        os.unlink(part)
        have = 0
    while have < size:
        request = urllib.request.Request(url, headers={"Range": "bytes=%d-" % have, "User-Agent": "firemine"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response, open(part, "ab") as out:
                if response.status != 206 and have:
                    raise OSError("the server ignored the range request (HTTP %d)" % response.status)
                for block in iter(lambda: response.read(4 << 20), b""):
                    out.write(block)
                    have += len(block)
                    print("\r    %6.2f of %.2f GiB" % (have / GIB, size / GIB), end="", flush=True)
        except (urllib.error.URLError, OSError, TimeoutError) as error:
            print("\n    interrupted (%s): resuming" % error, flush=True)
            have = os.path.getsize(part) if os.path.exists(part) else 0
    print()


def checked(path: str, size: int, sha256: str) -> bool:
    """Whether `path` holds `size` bytes with this SHA-256; says what it found when not."""
    found = sha256_of(path) if os.path.getsize(path) == size else "a size of %d bytes" % os.path.getsize(path)
    if found != sha256:
        print("error: %s has %s, expected SHA-256 %s; delete it and run again" % (path, found, sha256), file=sys.stderr)
    return found == sha256


def fetch(name: str, dest: str) -> int:
    chosen = SETS[name]
    directory = os.path.join(dest, chosen["directory"])
    missing = [f for f in chosen["files"] if not os.path.isfile(os.path.join(directory, f[3]))]
    # a converted file needs room for its source and itself at once
    need = sum(f[4] + (f[6][0] if len(f) > 6 else 0) for f in missing)
    os.makedirs(directory, exist_ok=True)
    free = shutil.disk_usage(directory).free
    print("%s -> %s\n  %s\n  licence: %s" % (name, directory, chosen["about"], chosen["licence"]))
    print("  to download and make: %.2f GiB, free on the disk: %.1f GiB" % (need / GIB, free / GIB))
    if need + 20 * GIB > free:
        print("error: that would leave under 20 GiB free", file=sys.stderr)
        return 1
    if any(len(f) > 6 for f in missing) and not os.access(COMFYUI_PYTHON, os.X_OK):
        print("error: %s is missing; run scripts/build-comfyui.sh first" % COMFYUI_PYTHON, file=sys.stderr)
        return 1
    for repo, revision, source, target, size, sha256, *conversion in missing:
        path = os.path.join(directory, target)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        url = "https://huggingface.co/%s/resolve/%s/%s" % (repo, revision, source)
        print("  %s (%s@%s%s)" % (target, repo, revision[:8], ", converted from %s" % source if conversion else ""))
        if conversion:
            source_size, source_sha256, arguments = conversion[0]
            if not os.path.isfile(path + ".source"):
                download(url, path + ".source.part", source_size)
                if not checked(path + ".source.part", source_size, source_sha256):
                    return 1
                os.replace(path + ".source.part", path + ".source")
            subprocess.run([COMFYUI_PYTHON, os.path.join(REPO_ROOT, "scripts/gguf-text-encoder.py"),
                            path + ".source", path + ".part", *arguments], check=True)
            if not checked(path + ".part", size, sha256):
                return 1
            os.unlink(path + ".source")
        else:
            download(url, path + ".part", size)
            if not checked(path + ".part", size, sha256):
                return 1
        os.replace(path + ".part", path)
    print("done. Register it with:\n  scripts/firemine add %s" % os.path.join(directory, chosen["files"][0][3]))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("set", nargs="?", choices=sorted(SETS), help="the set to download; none lists them")
    parser.add_argument("--dest", default=os.path.join(REPO_ROOT, "models"), help="models folder (default: models/)")
    args = parser.parse_args()
    if args.set:
        return fetch(args.set, os.path.abspath(args.dest))
    for name, chosen in SETS.items():
        directory = os.path.join(os.path.abspath(args.dest), chosen["directory"])
        print("%s: %s\n  licence: %s" % (name, chosen["about"], chosen["licence"]))
        for _, _, _, target, size, *_ in chosen["files"]:
            state = "on disk" if os.path.isfile(os.path.join(directory, target)) else "missing"
            print("  %6.2f GiB  %-8s %s" % (size / GIB, state, os.path.join(chosen["directory"], target)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
