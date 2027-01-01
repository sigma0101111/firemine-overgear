# Patches to upstream llama.cpp b13448 for `llama-fm`, the family of the written engines

A model whose architecture no engine reads is often a new combination of parts that llama.cpp has already. For such a model overgear writes the
engine support itself, and `llama-fm` is the llama.cpp that carries it: upstream's tag b13448 (commit
`3ea58b123c87a5a9f414fd9cd7476092655e6b8f`, 2026-12-18) with the patches of this directory. `scripts/build-llama-fm.sh` applies them and
builds the two engines of the family, `llama-fm-vulkan` and `llama-fm-hip` ([docs/multi-engine.md](../../docs/multi-engine.md#llama-fm)).

- **Every architecture made here has a name that begins with `fm-`.** `fm-composed` is the general one: its graph is chosen by keys of the GGUF
  and its converter is steered by a table in JSON, so a model made of known parts needs a table and no C++. A model with one part of its own is
  `fm-<name>`: one C++ file that inherits everything else from `fm-composed`.
- **The pin does not move.** The patches are written against the model interface of that commit, which upstream changed the day after (#35070).
  An architecture that upstream learns later is read by upstream's own release, in the family that follows it.
- No architecture that the pin already has is converted this way for daily use: its own file has the release's name, and other programs know it.

| File | What |
|---|---|
| `NNNN-what-it-does.patch` | the patches (below), applied in name order to a clean checkout of the pin |
| `interface.md` | the last word on the table, the keys of the file, the tensors, the named points of the graph and the C++ of a part of its own |
| `options.json` | the same options for a program: `key`, `kind`, `values`, the condition under which each exists (`needed_when`), the keys of a configuration that usually give it (`usual_configuration`), where a wrong value showed first (`first_point`; `by_point` gives the options of each point) and when it does not show at all (`not_seen`) |
| a patch `NNNN-<name>.patch` that no person made | `scripts/overgear arch land <aN>` (`overgear.archbrain.land`) added it, with its row below, in one commit: a part that the brain wrote and the judge found right |

A change of an option changes the patch, `interface.md` and `options.json` together: the first is what the engine does, and the programs that
fill and correct a table read the other two.

## The patches

- A patch is a file named `NNNN-what-it-does.patch` (four digits, then a short lowercase subject), made with `git format-patch` from a clone of
  llama.cpp at the pin where each change is one commit. Paths are those of the llama.cpp repository (`src/...`, `conversion/...`).
- A patch that changes numbers is judged against the maker's own program on tiny models with random weights, in double precision, before any
  real weights are converted: most wrong values load and write fluent text.
- No patch and no option names a model. A new option is worth its place when a second model has the same part. It has a value for "nothing",
  and it is required like the others: a table or a file made before it is refused, not guessed.

| Patch | What | Why | Tiny cases and their errors |
|---|---|---|---|
| 0001-models-one-general-graph-steered-by-keys | the architecture `fm-composed` (`src/models/fm-composed.{h,cpp}`), the list of the architectures made here (`src/models/fm-archs.def`), the converter (`conversion/fm_composed.py`, `convert_hf_to_gguf.py --fm-table TABLE.json MODEL`, or a file `fm-table.json` in the model's folder), and in shared code: a head size per layer, a cached key whose position moves keeps the rope's factor once, a model of this kind can be written back as it was read | an architecture that is a new combination of known parts (norms, windows, ropes, gates, scales, experts, residuals) then needs a table and no compiler. Every key is required, so a missing key, an unknown value, and a key or a tensor that nobody reads stop the load with its name | 2026-12-22, on processors: 29 tiny models of 19 classes of transformers. NMSE of the logits 1.4e-14 to 7.4e-13, each at most a 26th of its limit (30 times the maker's own rounding in 32 bits), for the whole text and in pieces of 1, 3 and 64 tokens; 25 of them also with two texts at once, a saved state and moved positions. The same bits as the hand-written file for 19 of the 24 that one reads; the other five (gemma2, gemma3_text, qwen2_moe, granitemoe, phi) differ from it and agree with the maker. Q8_0 and Q4_K_M of three of them: the bits of the hand-written file. `test-llama-archs -a fm-composed`, also with `--kv-shift`, passes. The other architectures: the same bits with and without it (157 files of 149 architectures, on the state of the patch). **Nothing ran on the card yet** |
| 0002-vocab-the-rules-that-cut-a-text-come-from-the-file | the rules that cut a text before the merges of a `gpt2` vocabulary come from the file: `tokenizer.ggml.pre` = `fm-rules`, the list `tokenizer.ggml.pre_rules`, applied in order by the general path of `unicode_regex_split()`, and `tokenizer.ggml.ignore_merges` (`src/llama-vocab.cpp`, `src/unicode.cpp`). In the converter's table: `"vocabulary": {"kind": "gpt2", "rules": [...]}` ([interface.md](interface.md), section 6) | in the program the rules of each tokenizer stand under a name, so a new tokenizer needed a compile. A list that is missing or empty, and a rule that the cutter cannot apply or would read in another way than the tokenizer's own library, stop the load with the rule and the reason | 2026-12-22, on processors; no number of a graph changes. Against the makers' library (`tokenizers` 0.23.3), with the published tokenizers of eight recent models and 6,869 texts made to be hard: the same pieces, but for 0.6 to 3.1 % of the texts, each with a titlecase letter, a long s or a Kelvin sign. Of eleven vocabularies that upstream tests, with their rules moved into the file, ten give the tokens of upstream's reference files and one is refused (its rule holds U+3000). A tiny model whose tokenizer has the three rules of a published one, through the converter: the tokens of the makers' library. `test-unicode`, with five rules that can be applied and 34 that cannot, and the whole of `test-llama-archs` pass |
| 0003-vocab-numbers-in-threes-from-the-right | the rule `\d{1,3}(?=(?:\d{3})*\b)` of the names `tiny_aya` and `cohere2moe` has a function of its own (`src/unicode.cpp`): the text before a number is a chunk of its own, digits are cut only where a word ends with them, and `\d` and `\b` see what the tokenizer's library sees | upstream gives the rule to the function of another one, which leaves the spaces before a number with its first digits: in a table the model reads other tokens than its maker's program (found by the step `text` of North-Micro-Vision, 2026-12-29) | no numbers change. 290,433 texts are cut as the library cuts them, but those with a letter younger than the engine's Unicode tables (4,353 letters); nine cases in `tests/test-unicode.cpp` |
| 0004-chat-an-answer-that-the-prompt-opened | the reader of a chat template whose content stands between two marks (`<\|CHATBOT_TOKEN\|>` and `<\|END_OF_TURN_TOKEN\|>`) knows when the prompt has written the first one already (`common/chat-auto-parser-generator.cpp`): the mark may come once more or not, and the end may be missing in an answer that was cut by its length | upstream wants the first mark in what the model writes, finds none and gives the text back as it was, so every answer of North-Micro-Vision ended with `<\|END_OF_TURN_TOKEN\|>` (2026-12-29). The other two llama.cpp builds have the same fault, and no installed model has such a template | no numbers change. Two answers of the kind in upstream's `test-chat`, which passes whole with `test-chat-auto-parser` |

## A part of its own: how it is added, and how it is taken away

One step that no option describes, inside one of the ten blocks that `interface.md` lists (section 5), is an architecture of its own. Two or more
such steps, or anything in the section "Out of reach", is not worth starting.

`scripts/overgear arch land <aN>` does the steps 2 to 4 for a part that the brain wrote, in another order: the judge's word on this model and on every model that is ready
comes first, then the patch, its row, the build, the judge's word on the build and the commit. When anything fails it takes the part away as below, and so does the next
`arch land` for one that was cut. By hand it is the same work.

To add `fm-<name>` (`<name>`: the maker's `model_type` in lower case; letters, digits and `-`):

1. In a clone of llama.cpp at the pin with the patches of this directory applied, each as one commit, write `src/models/fm-<name>.cpp`: the class
   that replaces the block, ended by `FM_CREATE(<class>)`. `interface.md`, section 5, has a whole file that was built and proved.
2. Add its one line to `src/models/fm-archs.def`: `FM_ARCH(FM_<NAME>, "fm-<name>", llama_model_fm_<name>)`. The enumerator, the name, the creation and
   the rest of the registration come from it. CMake lists the files of `src/models` when it configures, so it has to run again.
3. Commit the two files and write the commit as the next patch of this directory, `NNNN-<name>.patch` (`git format-patch -1`), with its row in the
   table above: the part, the model that needs it, and the errors of its tiny models.
4. Judge the model's tiny versions with the new build, and those of every model that was written before: a part may break none of them.

To take it away, in this order:

1. Delete its patch and its row of the table above. When a later patch was made on top of this one, both changed `fm-archs.def`: make the later one
   again without it, then check that every patch applies in name order to a clean checkout of the pin.
2. `scripts/build-llama-fm.sh --back`: the engines of before, which were built with the patches that are left, are in use again at once, with no compile.
   Not before the first step: `--back` compares the build in use with the patches of this directory, so while the patch is still here it finds the
   build with the part right and leaves it in use. When it answers that there is nothing to go back to, `scripts/build-llama-fm.sh` builds them.

A GGUF whose architecture is `fm-<name>` cannot be loaded from then on.
