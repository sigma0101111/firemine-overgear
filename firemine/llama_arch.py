"""The architectures that a llama.cpp checkout reads (docs/multi-engine.md).

llama.cpp reads a model when the name in `general.architecture` is an entry of the table of its source: `{ LLM_ARCH_X, "name" }` in
`src/llama-arch.cpp`. The launcher runs three builds of llama.cpp (the pinned one with firemine's patches, `llama-next` and `llama-fm`), and
each reads a different set, so the build scripts write the set beside every build, from the source that was built:

    python3 -m firemine.llama_arch CHECKOUT      prints the names, one to a line, sorted

`scripts/build-llama.sh`, `build-llama-next.sh` and `build-llama-fm.sh` store that output as `<build dir>/architectures.txt`, which the
launcher's llama adapter reads to know what the build can run; overgear reads the same table to judge a pin and a bump
(`overgear/enginecheck.py`, `adaptercheck.py`, `bumpfile.py`), so the form of an entry is written here once. The file is read as it is in the
checkout: firemine's patches do not register an architecture, and the one that is built is the one that is listed.

`llama-fm` is llama.cpp with the architectures that overgear writes. They stand in a table of their own, `src/models/fm-archs.def`, which
the patches of `scripts/llama-fm-patches` add: a line `FM_ARCH(ID, "fm-...", class)` for each. A checkout that has that table lists its names
and nothing else: that build is made for them, and an ordinary model stays on the builds that were measured with it. Every such name begins
with `fm-` (`WRITTEN_PREFIX`), and no other build reads a name that does.

A second list says less than the first. The MTP draft vocabulary (`LLAMA_MTP_DRAFT_VOCAB_FILE`, a patch of `scripts/llama-patches`) is loaded for
every model with an MTP head, but only the graphs that a patch taught to read it (`model.draft_head`) draft among its ids: the others multiply by
the whole LM head, and the list only takes room on the card.

    python3 -m firemine.llama_arch --draft-vocabulary CHECKOUT      prints the architectures whose drafts read the list, one to a line, sorted

`scripts/build-llama.sh` stores that as `<build dir>/draft-vocabulary.txt`. No line is an answer: no architecture reads it.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

# The file of a llama.cpp checkout that holds the table.
ARCH_TABLE_FILE = "src/llama-arch.cpp"
# The table of the architectures that overgear writes, in a checkout with the patches of scripts/llama-fm-patches, and how each name begins.
WRITTEN_TABLE_FILE = "src/models/fm-archs.def"
WRITTEN_PREFIX = "fm-"
# One entry of the table. The maps of the same file that are keyed by other enumerations (`LLM_KV_`, `LLM_TENSOR_`) have other prefixes.
_ARCH_ENTRY = re.compile(r'\{\s*(LLM_ARCH_[A-Z0-9_]+)\s*,\s*"([^"\\\n]*)"\s*\}')
_WRITTEN_ENTRY = re.compile(r'\bFM_ARCH\(\s*\w+\s*,\s*"(%s[^"\\\n]+)"\s*,\s*\w+\s*\)' % re.escape(WRITTEN_PREFIX))
# How an architecture gets its graph: the switch of `llama_model_create` (one or more `case`s, then `return new llama_model_x(params);`), the file of a model with the functions of that class, and
# the word by which a graph reads the draft vocabulary.
MODEL_SWITCH_FILE = "src/llama-model.cpp"
MODELS_DIR = "src/models"
_CASES = re.compile(r"((?:case\s+LLM_ARCH_[A-Z0-9_]+\s*:\s*)+)(?:\{\s*)?return\s+new\s+llama_model_(\w+)\s*\(")
_CLASS_OR_LIST = re.compile(r"^(?:[\w:<>*&]+\s+)*llama_model_(\w+)::|(\bdraft_head\b)", re.MULTILINE)
# A string literal (kept as it is, so that a `//` inside a name does not start a comment) or a comment of either kind.
_LITERAL_OR_COMMENT = re.compile(r'"(?:[^"\\\n]|\\.)*"|//[^\n]*|/\*.*?\*/', re.DOTALL)


def _without_comments(text: str) -> str:
    return _LITERAL_OR_COMMENT.sub(lambda found: found.group(0) if found.group(0).startswith('"') else " ", text)


def architectures(text: str) -> list[str]:
    """The names of the architecture table in the text of `src/llama-arch.cpp`, sorted, each once. A commented-out entry is no entry, and
    `LLM_ARCH_UNKNOWN` (the answer for a name the table does not know) is no architecture. An empty list is a file that lists none: the
    table moved, and no model can be checked against it."""
    return sorted({name for enum, name in _ARCH_ENTRY.findall(_without_comments(text)) if enum != "LLM_ARCH_UNKNOWN"})


def written(arch: str | None) -> bool:
    """Whether overgear wrote the architecture `arch` (`general.architecture` of a model): its name begins with `WRITTEN_PREFIX`."""
    return (arch or "").startswith(WRITTEN_PREFIX)


def read(checkout: str) -> tuple[str, list[str]]:
    """(the file of the checkout that holds the table, the sorted names in it): the table of the architectures that overgear writes when the
    checkout has one, else llama.cpp's own. OSError for a file that cannot be read, ValueError for one that lists none."""
    own = os.path.exists(os.path.join(checkout, WRITTEN_TABLE_FILE))
    path = os.path.join(checkout, WRITTEN_TABLE_FILE if own else ARCH_TABLE_FILE)
    with open(path, encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    names = sorted(set(_WRITTEN_ENTRY.findall(_without_comments(text)))) if own else architectures(text)
    if not names:
        raise ValueError("%s lists no architecture in the form `%s`: the table moved, and no model can be checked against it"
                         % (path, 'FM_ARCH(ID, "%s...", class)' % WRITTEN_PREFIX if own else '{ LLM_ARCH_X, "name" }'))
    return path, names


def draft_vocabulary(checkout: str) -> list[str]:
    """The names of the architectures whose graph drafts among the MTP draft vocabulary, sorted; an empty list when no graph does. OSError for a file that cannot be read, ValueError when a graph reads the list and
    its class is built for no architecture that the table names: the source moved, and the list would leave out a model that has it."""
    readers, directory = set(), os.path.join(checkout, MODELS_DIR)
    for name in sorted(os.listdir(directory)):
        if name.endswith(".cpp"):
            with open(os.path.join(directory, name), encoding="utf-8", errors="replace") as handle:
                text = _without_comments(handle.read())
            of = None
            for found in _CLASS_OR_LIST.finditer(text):
                of = found.group(1) or of
                if found.group(2):
                    if of is None:
                        raise ValueError("%s reads the draft vocabulary before the first function of a llama_model_ class" % os.path.join(directory, name))
                    readers.add(of)
    with open(os.path.join(checkout, MODEL_SWITCH_FILE), encoding="utf-8", errors="replace") as handle:
        built = [(set(re.findall(r"LLM_ARCH_[A-Z0-9_]+", cases)), of) for cases, of in _CASES.findall(_without_comments(handle.read()))]
    with open(os.path.join(checkout, ARCH_TABLE_FILE), encoding="utf-8", errors="replace") as handle:
        table = _ARCH_ENTRY.findall(_without_comments(handle.read()))
    names = {of: {name for enum, name in table if any(enum in enums for enums, each in built if each == of)} for of in readers}
    lost = sorted(of for of, found in names.items() if not found)
    if lost:
        raise ValueError("%s builds llama_model_%s for no architecture of the table: its graph reads the draft vocabulary, and no model can be told that" % (MODEL_SWITCH_FILE, lost[0]))
    return sorted(set().union(*names.values()))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m firemine.llama_arch", description=__doc__.split("\n\n")[0])
    parser.add_argument("checkout", help="a llama.cpp checkout: the directory that holds %s" % ARCH_TABLE_FILE)
    parser.add_argument("--draft-vocabulary", action="store_true", help="the architectures whose MTP drafts read LLAMA_MTP_DRAFT_VOCAB_FILE, instead of all that it reads")
    args = parser.parse_args(argv)
    try:
        names = draft_vocabulary(args.checkout) if args.draft_vocabulary else read(args.checkout)[1]
    except OSError as error:
        print("error: cannot read %s: %s" % (error.filename, error.strerror or error), file=sys.stderr)
        return 1
    except ValueError as error:
        print("error: %s" % error, file=sys.stderr)
        return 1
    if names:
        print("\n".join(names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
