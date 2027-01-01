"""stable-diffusion.cpp adapter: sd-server for the image and video GGUFs made for stable-diffusion.cpp (firemine/media.py
families with engine "sdcpp", such as MiniMax-H3; docs/multi-engine.md "Image and video").

    build-sdcpp/hip/bin/sd-server --listen-ip 127.0.0.1 --listen-port P --diffusion-model <gguf> --llm <gguf>
        --vae <safetensors> [--audio-vae <safetensors>] --offload-to-cpu --flash-attn on

scripts/build-sdcpp.sh builds it from a pinned commit with ROCm/HIP; nothing of it is stored here. One start serves one
registered model: the family names a flag for each of its files. `--offload-to-cpu` keeps the weights in RAM and
moves each model to the GPU only while it computes, so a 17 GiB text encoder and a 10.6 GiB denoiser take turns on a
24 GB card (from pinned memory: 8.6 GB in 0.33 s). `--flash-attn on` gives every module flash attention, the video
VAE's decoder included (`--diffusion-fa` gave it to the denoiser only: the VAE decoded 1.4 times slower).

Readiness: sd-server reads the files' headers before it opens its port (examples/server/main.cpp) and the weights
when a job first needs them; ready means GET /sdcpp/v1/capabilities answers 200 with "vid_gen" or "img_gen" among
`supported_modes`.
"""
from __future__ import annotations

import os

from .. import media
from .base import LOOPBACK, EngineAdapter, LaunchSpec, executable, get_json

DEFAULT_ARGS = ("--offload-to-cpu", "--flash-attn", "on")


class SdcppAdapter(EngineAdapter):
    name = "sdcpp"
    OPTIONS: dict = {}  # the settings travel with each request

    def __init__(self, server_bin: str, gpu: int = 0, extra_args=(), port_base: int = 18140, env=None):
        self.server_bin = server_bin
        self.gpu = gpu
        self.extra_args = list(extra_args)
        self.port_base = port_base
        self.env = dict(env or {})
        for key, value in self.env.items():
            if not isinstance(key, str) or not (value is None or isinstance(value, str)):
                raise ValueError("sdcpp env: %r must map to a string or null" % key)

    def is_built(self) -> bool:
        return executable(self.server_bin)

    def needs(self) -> dict:
        return {"program": self.server_bin, "python": None, "requirements": []}

    def build_launch(self, model: dict, options: dict, port: int) -> LaunchSpec:
        family = media.FAMILIES[model["descriptor"]["media"]["family"]]
        argv = [self.server_bin, "--listen-ip", LOOPBACK, "--listen-port", str(port)]
        for role, path in media.model_files(model).items():
            argv += [family["flags"][role], path]
        # HIP numbers the devices in ROCm order, as the launcher's `gpu` does: sd-server sees that GPU alone
        env_set = {"HIP_VISIBLE_DEVICES": str(self.gpu), **self.env}
        env = {key: value for key, value in {**os.environ, **env_set}.items() if value is not None}
        return LaunchSpec(argv + list(DEFAULT_ARGS) + self.extra_args, env, os.path.dirname(self.server_bin) or ".",
                          env_set=env_set)

    def is_ready(self, port: int, timeout: float = 1.0) -> bool:
        status, body = get_json(port, "/sdcpp/v1/capabilities", timeout)
        modes = body.get("supported_modes") if isinstance(body, dict) else None
        return status == 200 and isinstance(modes, list) and bool({"vid_gen", "img_gen"} & set(modes))

    def describe(self) -> dict:
        return {**super().describe(), "binary": self.server_bin}
