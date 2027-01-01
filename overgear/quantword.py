"""The quantization word of a GGUF file's name.

A published file names its quantization in its name (`m-Q4_K_M.gguf`, `m-UD-IQ1_S-00001-of-00005.gguf`). `find` lists a repository's files by that word, and
the campaign's quantization invariant (`arms.quant_matches`) accepts it as one of the two readings of a model file, beside the header's `general.file_type`:
unsloth's dynamic files say another quantization in the header than in the name. The definition of the word is firemine's (`firemine.modelname.QUANT_WORD`, which the classifier takes
the quantization out of a model's name with): this module reads a file's name with it and imports nothing else of overgear, so that `find` and `arms` can both use it (`find`
imports `numerics`, which imports `arms`).
"""

from __future__ import annotations

import os

from firemine.modelname import QUANT_WORD


def quant_of(filename: str) -> str | None:
    """The quantization word of a GGUF file's name, upper case, with the `UD-` prefix kept (`UD-Q8_K_XL`, `Q4_K_M`, `IQ3_XXS`, `BF16`, `MXFP4`); None for an `mmproj`
    file (whatever its name's order), for a name with none and for a name with two different ones (`...-BF16-MXFP4.gguf`, `...-Q8_0_ROCMFPX-MXFP4.gguf`): such a name
    does not say what the file is (a BF16 of 95 billion parameters would be 190 GB, and the file named so is 60 GB), so no word is taken from it, and the header's
    `general.file_type` is the only reading left. Only the file's own name is read, not the directories of its path."""
    name = os.path.basename(filename)
    if "mmproj" in name.lower():
        return None
    words = {found.upper() for found in QUANT_WORD.findall(name)}
    return words.pop() if len(words) == 1 else None
