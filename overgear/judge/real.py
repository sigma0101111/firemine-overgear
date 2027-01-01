"""The maker's real weights: the two steps on them that the judge's scripts, made for tiny models, do not have (`text`, `cut` and `file`).

    python real.py reference LLAMA_CHECKOUT MODEL [--own-code]
    python real.py convert LLAMA_CHECKOUT MODEL TABLE.json OUT.gguf OUTTYPE

`reference`: the maker's program on the first layers of his weights. MODEL is what cut.py wrote: config.json, model.safetensors and ids.txt. What comes out of each layer and the answer go to MODEL/ref, as `judge.py
compare` reads them. Weights that are published in a compression (`quantization_config`) are opened first, by the converter's own code (`ModelBase.dequant_model` of LLAMA_CHECKOUT): the maker's library reads them only with
programs that are not here, and on a card. The maker's program then gets plain numbers of 32 bits, those that the engine's file is made of. A text model that stands inside one that also sees or hears is taken out of it (`alone`).

`convert`: the converter as anybody runs it, with the vocabulary, but for the configuration, which it reads as the judge's convert.py does: a table that was judged right must not be refused, or mean another thing, for the
whole file.

Exit code 3: it stopped, and why stands after the word "stopped: ", the last thing that it says (as judge.py).
"""
import argparse
import json
import os
import shutil
import sys
import traceback

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


PARTS = ("text_config", "llm_config", "language_config")   # where the text model stands in the configuration of one that also sees or hears


def read(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def opened(checkout, model):
    """The folder of the same model with its weights as plain numbers: MODEL itself when they are."""
    config = read(os.path.join(model, "config.json"))
    parts = [part for part in (config, *(config.get(key) for key in PARTS)) if isinstance(part, dict)]
    if not any("quantization_config" in part for part in parts):
        return model
    from pathlib import Path
    import torch
    from safetensors.torch import save_file
    sys.path[:0] = [checkout, os.path.join(checkout, "gguf-py")]
    from conversion.base import ModelBase, gguf

    class Weights(ModelBase):
        model_arch = gguf.MODEL_ARCH.LLAMA   # some name: nothing is written
    weights, plain = Weights(Path(model), gguf.LlamaFileType.ALL_F32, Path(os.devnull), eager=True), os.path.join(model, "plain")
    weights.dequant_model()
    os.makedirs(plain)
    save_file({name: given().to(torch.float32).contiguous() for name, given in weights.model_tensors.items()}, os.path.join(plain, "model.safetensors"), metadata={"format": "pt"})
    for part in parts:
        part.pop("quantization_config", None)
    with open(os.path.join(plain, "config.json"), "w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=1)
    for name in os.listdir(model):
        if name.endswith(".py"):
            shutil.copy(os.path.join(model, name), plain)
    return plain


def alone(model):
    """The folder of the text model by itself, as the judge's small models are: MODEL itself when it stands inside no other. The weights are the same numbers, under the names that its own class has for them."""
    if not any(isinstance(read(os.path.join(model, "config.json")).get(key), dict) for key in PARTS):
        return model
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import AutoConfig, AutoModelForCausalLM
    import fill
    with torch.device("meta"):
        made = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model).get_text_config())
    weights, wanted = load_file(os.path.join(model, "model.safetensors")), {fill.numberless(name) for name, _ in made.named_parameters()}
    given = {fill.numberless(name) for name in weights}
    old, new = fill.beginning(wanted - given, given - wanted) or ("", "")
    out = os.path.join(model, "alone")
    made.config.architectures = [type(made).__name__]
    made.config.save_pretrained(out)
    save_file({name if fill.numberless(name) in wanted or not name.startswith(new) else old + name[len(new):]: tensor for name, tensor in weights.items()}, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    return out


def reference(checkout, model, own_code=False):
    with open(os.path.join(model, "ids.txt"), encoding="utf-8") as stream:
        ids = [int(word) for word in stream.read().split()]
    plain = opened(checkout, model)
    import reference as maker
    text = plain if own_code else alone(plain)
    maker.reference(text, ids, os.path.join(model, "ref"), level="layers", own_code=own_code, angles=True)
    for folder in {text, plain} - {model}:
        shutil.rmtree(folder, ignore_errors=True)   # as large as the engine's file, which comes next


def convert(checkout, model, table, out, outtype):
    """The library's class of a configuration may leave a key of the maker's out, or write the name of his class in a way of its own (MiniCPM5MoE, MiniCPM5Moe). The maker's file has the last word, as in convert.py."""
    sys.path[:0] = [checkout, os.path.join(checkout, "gguf-py")]
    import convert_hf_to_gguf as cli
    from conversion.base import ModelBase
    load = ModelBase.load_hparams

    def loaded(folder, *args, **kwargs):
        config = load(folder, *args, **kwargs)
        config.update({key: value for key, value in read(os.path.join(folder, "config.json")).items() if key == "architectures" or key not in config})
        return config
    ModelBase.load_hparams = staticmethod(loaded)
    sys.argv = ["convert_hf_to_gguf.py", model, "--fm-table", table, "--outfile", out, "--outtype", outtype]
    cli.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("reference"); one.add_argument("checkout"); one.add_argument("model")
    one.add_argument("--own-code", action="store_true", help="the class is Python code in MODEL: only inside a box, and only after the user said yes")
    one = commands.add_parser("convert")
    for place in ("checkout", "model", "table", "out", "outtype"):
        one.add_argument(place)
    given = parser.parse_args()
    try:
        reference(given.checkout, given.model, given.own_code) if given.command == "reference" else convert(given.checkout, given.model, given.table, given.out, given.outtype)
    except Exception as error:   # the maker's class, or the converter, may stop in any way
        traceback.print_exc()
        print("stopped: %s: %s" % (type(error).__name__, error), flush=True)
        return 3


if __name__ == "__main__":
    sys.exit(main())
