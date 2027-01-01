"""What a model is called.

The one rule for the name of a model: the classifier makes the descriptor's `name` with it (the registry, the Control Center and the campaign's `intake.json` show that
name), and overgear's drafter search and its records read the name through `overgear.drafters.model_name`, which calls the same function. A GGUF header's `general.name` is
whatever the tool that published the file wrote: `Hf_Nano_Src` is the `general.name` of `NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-00001-of-00002.gguf`, and a search for
`Hf_Nano_Src dflash` finds no published drafter of that model. The name is for people and for searches: a model's id is made from the file's path (`classify.model_id`) and never
from this name, so the rule can change without moving an id.
"""

from __future__ import annotations

import os
import re

# The quantization word of a GGUF file's name, defined here once (`overgear.quantword` reads it from here: firemine never imports overgear): a word stands alone in a file name
# (`Q4_K_M` in `m-Q4_K_M.gguf`, `m.Q4_K_M.gguf` and `m-Q4_K_M-00001-of-00002.gguf`, not inside `mQ4_K_Mx`). `Q[4-8]_[01]` includes `Q8_0`.
QUANT_WORD = re.compile(r"(?<![A-Za-z0-9])((?:UD-)?(?:IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_K(?:_XL|_XS|_S|_M|_L)?|Q[4-8]_[01]|TQ[12]_0|MXFP4|BF16|F16|F32))(?![A-Za-z0-9])",
                        re.IGNORECASE)
_SHARD = re.compile(r"-\d{5}-of-\d{5}$")
# `MXFP4_MOE` is one quantization (llama.cpp's `MOSTLY_MXFP4_MOE`): the quantization word of a file's name is `MXFP4` and the `_MOE` after it belongs to it.
_MOE_TAIL = re.compile(r"(?<=MXFP4)_MOE(?![A-Za-z0-9])", re.IGNORECASE)
_ALNUM = re.compile(r"[A-Za-z0-9]+")


def stem(name: str) -> str:
    """`name` of a model file without its extension, its shard suffix and its quantization word, the rest as it was."""
    text = _SHARD.sub("", re.sub(r"\.gguf$", "", name.strip(), flags=re.IGNORECASE))
    return QUANT_WORD.sub(" ", _MOE_TAIL.sub("", text))


def quant_word(name: str) -> str | None:
    """The quantization word of a model file's name as it is written there (`MXFP4_MOE` whole); None for a name without one."""
    found = QUANT_WORD.search(name)
    if not found:
        return None
    tail = _MOE_TAIL.match(name, found.end())
    return found.group(1) + (tail.group(0) if tail else "")


def joined(text: str) -> str:
    """The words of `text` (split at spaces) without the `-`, `_` and `.` at their ends, joined by one space."""
    return " ".join(word for word in (word.strip("-_.") for word in text.split()) if word)


def model_name(name, path: str) -> str:
    """What the model is called: `name`, the `general.name` of its header, when every word of it is a word of the file's own name (`Qwen4-35B-A3B` of
    `Qwen4-35B-A3B-UD-Q8_K_XL-heretic-00001-of-00002.gguf`, `Huihui Qwen3.5 4B Abliterated` of `Huihui-Qwen3.5-4B-abliterated.Q8_0.gguf`), else the file's name without its extension,
    its shard suffix and its quantization word (`NemoChonk-Nano-95B-A7B-Heretic` for the file whose header says `Hf_Nano_Src`). A file whose name is nothing but a quantization keeps
    its name as it is."""
    base = os.path.basename(path)
    own = joined(stem(base)) or base
    if isinstance(name, str) and name.strip() and {word.lower() for word in _ALNUM.findall(name)} <= {word.lower() for word in _ALNUM.findall(base)}:
        return name.strip()
    return own
