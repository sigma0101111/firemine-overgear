"""Engine adapters: how to launch each engine and how to tell that it is ready."""
from __future__ import annotations

from .. import hardware
from .base import EngineAdapter, LaunchSpec
from .comfyui import ComfyuiAdapter
from .inkling import InklingAdapter
from .llama import FLAVOURS, WRITTEN, LlamaAdapter
from .sdcpp import SdcppAdapter
from .strata import StrataAdapter
from .strata_nemochonk import StrataNemochonkAdapter
from .strata_q4 import StrataQ4Adapter


def _gfx_of(gpu: int):
    """The gfx target of AMD GPU `gpu` on this machine, or None."""
    return (hardware.select_gpu({"gpus": hardware.gpus()}, gpu) or {}).get("gfx")


def vulkan_device_of(gpu: int, root: str = "/"):
    """Mesa's device selector that shows a Vulkan program AMD GPU `gpu` and no other device: its PCI address with
    "!" ("pci-0000_03_00_0!", for DRI_PRIME), or None when there is no such GPU. By address, not by vendor and device
    id, so it also picks one of two identical cards."""
    pci = (hardware.select_gpu({"gpus": hardware.gpus(root)}, gpu) or {}).get("pci")
    return "pci-%s!" % pci.replace(":", "_").replace(".", "_") if pci else None


def llama_adapter(config: dict, name: str) -> LlamaAdapter:
    """The adapter of the llama.cpp engine `name`, from `config["llama"][name]`. Its backend is in FLAVOURS: Mesa's selector goes to every Vulkan build (the
    integrated GPU can be Vulkan0), and to no other."""
    entry = config["llama"][name]
    return LlamaAdapter(name, entry["server_bin"], entry.get("extra_args", []), entry.get("port_base", 18110), entry.get("kv_type", "f16"), entry.get("env"),
                        vulkan_device_of if FLAVOURS[name] == "vulkan" else None, config.get("gpu", 0), config.get("models_dir"), entry.get("patched", True),
                        entry.get("defer_to", ()), entry.get("moe_cache", False))


def from_config(config: dict) -> dict:
    """The adapters, keyed by engine name, configured from the launcher config."""
    strata = config["strata"]
    inkling = config.get("strata_inkling")
    q4 = config.get("strata_q4")
    nemochonk = config.get("strata_nemochonk")
    llama = {name: llama_adapter(config, name) for name in config.get("llama", {}) if name in FLAVOURS}
    return {
        "strata": StrataAdapter(strata["exe"], strata["python"], strata["root"], config["state_dir"],
                                strata["profile_dir"], strata["tuning_dir"], strata.get("mtp_dir"),
                                strata.get("extra_args", []), strata.get("port_base", 18095), strata.get("env"),
                                config["rocm_path"], _gfx_of, strata.get("kv_type", "int8"), strata.get("pcie_frac"),
                                strata.get("drafter", "auto"), strata.get("dflash2_dir"), strata.get("vision", "cpu"),
                                strata.get("vision_exe"), strata.get("vision_max_tokens", 1024)),
        **({"strata-inkling": InklingAdapter(inkling["exe"], inkling["python"], inkling["root"], config["state_dir"],
                                             inkling.get("extra_args", []), inkling.get("port_base", 18150),
                                             inkling.get("env"), inkling.get("drafter", "dflash2"),
                                             inkling.get("parallel", 1), inkling.get("conversation_cache_mib", 8192))}
           if inkling else {}),
        **({"strata-q4": StrataQ4Adapter(q4["exe"], q4["python"], q4["root"], config["state_dir"], q4.get("extra_args", []),
                                         q4.get("port_base", 18160), q4.get("env"), q4.get("kv_type", "q4_0"),
                                         q4.get("kv_resident_cells", 32768), q4.get("spec", 4), q4.get("dflash2_spec", 8),
                                         config.get("models_dir"))}
           if q4 else {}),
        **({"strata-nemochonk": StrataNemochonkAdapter(nemochonk["exe"], nemochonk["python"], nemochonk["root"], config["state_dir"],
                                                       nemochonk.get("extra_args", []), nemochonk.get("port_base", 18190), nemochonk.get("env"),
                                                       nemochonk.get("kv_type", "q4_0"), nemochonk.get("cpu_threads", 12), nemochonk.get("spec", 3), nemochonk.get("sampling"))}
           if nemochonk else {}),
        **llama,
        **({"comfyui": ComfyuiAdapter(config["comfyui"]["python"], config["comfyui"]["root"], config["state_dir"],
                                      config.get("gpu", 0), config["comfyui"].get("extra_args", []),
                                      config["comfyui"].get("port_base", 18130), config["comfyui"].get("env"),
                                      config["comfyui"].get("tunableop"), _gfx_of)}
           if config.get("comfyui") else {}),
        **({"sdcpp": SdcppAdapter(config["sdcpp"]["server_bin"], config.get("gpu", 0), config["sdcpp"].get("extra_args", []),
                                  config["sdcpp"].get("port_base", 18140), config["sdcpp"].get("env"))}
           if config.get("sdcpp") else {}),
    }


__all__ = ["ComfyuiAdapter", "SdcppAdapter", "EngineAdapter", "FLAVOURS", "InklingAdapter", "LaunchSpec", "LlamaAdapter",
           "StrataAdapter", "StrataNemochonkAdapter", "StrataQ4Adapter", "WRITTEN", "from_config", "llama_adapter"]
