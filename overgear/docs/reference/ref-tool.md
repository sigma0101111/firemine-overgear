# The programs that score an engine's answers

## ref_tool

`ref_tool` (`overgear/ref_tool/ref_tool.cpp`) is the instrument of the numerical checks: a small C++ program linked to a llama.cpp of this machine. It
reads token ids, runs one model file on the CPU or on a GPU, and prints for each position the log-probabilities that the model gives, or a greedy
continuation. The checks compare what two runs print for the same tokens.

It has no tokenizer: the ids come from llama-server (`/apply-template`, then `/tokenize`). `ref_tool` adds no BOS: the ids must be what the server
feeds, which `overgear.numerics.make_ids` checks.

### Build

```bash
scripts/build-ref-tool.sh llama              # the launcher's own llama.cpp, both flavours (default: all)
scripts/build-ref-tool.sh llama vulkan       # or: hip
scripts/build-ref-tool.sh llama-next         # the second llama.cpp
scripts/build-ref-tool.sh llama-fm           # the llama.cpp of the engines that overgear writes
scripts/build-ref-tool.sh --tree <tree> --libs <folder> --out <file>    # one tool, for a variant whose tree changes a header
```

- The output is `build-ref-tool/<family>/<flavour>/ref_tool`. Each family has tools of its own: a tool is compiled against one llama.cpp's headers and
  loads that one's libraries.
- Exit code 0: done, or already newer than its source and library. 1: a refusal; a missing build is named with the command that makes it. 2: a mistake
  in the command line.
- When a build changes place (a new pin, `--again`, `--back`), its script makes the tool again. When that fails there is no tool: adapt the source to
  the new API, then run this script.
- The libraries' folder is a DT_RUNPATH, not a DT_RPATH, because a plan lays a variant's libraries in `LD_LIBRARY_PATH`, which a DT_RPATH would win
  over. `overgear.numerics.check_tool` refuses a tool that has a DT_RPATH, with the two commands that make it again.
- **A variant that changes a header** (`include/llama.h`, `ggml/include/*.h`) needs a tool of its own: `overgear.numerics.variant_tool` makes it with
  `--tree`, beside the variant's `VARIANT.json`. `ref_tool.json` says what it was made of (`variant` and `source`, two sha256); it is made again when
  one is another.

### Command line

```
ref_tool --model M.gguf --dev cpu|gpu [--gpu-match 7900] [--cpu-moe K] [--moe-cache-mib N] [--moe-cache-cpu-share F] [--repack on|off]
         [--threads 16] [--ctx 4608] [--ubatch 512] [--ctk T] [--ctv T] [--fa on|off|auto] --mode gen|score|score1 [--window W]
         [--think OPEN,CLOSE --answer N [--thought T]] --in IN.tsv --out OUT [--topk 64]
```

- `--dev cpu` (default): no GPU at all. `--dev gpu`: every layer on the first device whose name has `--gpu-match`.
- `--cpu-moe K`: with `gpu`, the experts of the first K layers stay on the CPU. `--moe-cache-mib`, `--moe-cache-cpu-share`: llama-server's expert
  cache, with `gpu` only.
- `--repack` (`off`): `on` makes a second copy of the weights in RAM, as llama-server does without `-nr`.
- `--ctx`: the context, and the batch: a prompt with its continuation is one decode. `--ubatch`: the micro-batch.
- `--ctk`, `--ctv` (`f16`): `f16`, `bf16`, `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1`. A quantized V cache needs flash attention.
- `--window W`: with `score1`, the continuation is fed W tokens at a time, as a batch that verifies W - 1 drafts.
- `--think OPEN,CLOSE`, `--answer N`, `--thought T`: with `gen`, for a model that always thinks (below). `--topk`: the pairs of a row.

Exit codes: 0 done; 2 unknown option or value; 3 no GPU matches; 4 the model did not load; 5 no context could be made; 6 a decode failed. Progress
goes to stderr.

### Input and modes

`IN.tsv` has one line for each prompt, tab-separated: `name`, `n_gen`, the prompt's ids (with commas), the continuation's ids (may be empty),
`first_only` (`1` or `0`, may be absent).

- `gen`: a greedy continuation of `n_gen` tokens (the lowest id on a tie). It stops before an end-of-generation token. Output: `name<TAB>id,id,...`.
  - With `--think`, a continuation that begins with `OPEN` goes on until `CLOSE` and then N tokens more; any other is N tokens. With `--thought T`, a
    thought that has T tokens and no `CLOSE` gets `CLOSE` as its next token, whatever the model would write, and then its answer. When the model ends
    right after the marker, the marker is the last id.
- `score`: the prompt and the continuation in one decode; a row for each position from the last prompt token to the second to last token (only the
  first of these when `first_only` is `1`).
- `score1`: the prompt in one decode, then a token at a time, as the engine decodes. Comparing it with `score` shows what batching changes.

### Row format

`name`, `pos` (the token whose logits these are: the target is the id at `pos + 1`), `target`, `lp_target` (`%.9f`, natural log; `nan` with no
target), `argmax`, `lp_argmax`, then `--topk` pairs `id:logprob` (`%.6f`), the most likely first. A row of a run with `--topk 3`:

```
eog	13	7676	-0.000000058	7676	-0.000000058	7676:-0.000000	107348:-17.510734	22736:-17.771986
```

## strata logpos

What the engine of a strata-q4 plan writes into `STRATA_FOLLOW_LOGPOS` (`Verifier::window_logprobs` of the pinned checkout), and
`overgear.numerics.strata_rows` reads as rows of [ref_tool](#ref_tool). The file is `numerics/<run>.logpos`; `numerics/<run>.spans.json` says which
lines each request added.

A row has `8 + K` tab-separated fields, K being `STRATA_LOGPOS_TOPK` (the rule `kl.topk`): `pos`, `target`, `lp_target`, `argmax`, `lp_argmax`,
`match`, two log-probabilities of the extra id (`STRATA_LOGPOS_EXTRA`), then K pairs `id:logprob`. `match` and the two of the extra id are not read.

The engine writes one row for each token that it is forced to write, whatever the drafts. A row past the forced text has the target -1, and
`Verifier::window_logprobs` skips it (`if (tgt < 0 || tgt >= n_vocab_) continue;`); `strata_rows` drops a row whose `target` is negative anyway, and
rows before the last prompt token, and renormalises nothing. It refuses, with the file and the line or the prompt, a line that is not a row, a prompt
with no row, and positions that do not follow one another.

## strata-nemochonk

What differs from the other Strata engines ([docs/multi-engine.md](../../../docs/multi-engine.md#strata-nemochonk) describes the engine):

- **No bump.** Its pin is a commit of a fork, moved by hand after a static review is written into `scripts/strata-nemochonk-patches/README.md`.
  `bump new strata-nemochonk` refuses, the build script refuses a pin without that row, and `scout` marks the fork's commits as not reviewed.
- **A variant is the executable and the tree of the Python server**: `variants.identity` is the sha256 of both, and a variant replaces `exe` and
  `root` of the section `strata_nemochonk`.
- **An arm starts without an expert profile**, unless it names a file: an arm must not depend on the runs before it. Its `config_patch` may set
  `kv_type`, `cpu_threads`, `sampling`, `extra_args` and `env`; the depth of the drafts is the option `spec`.
- **The log** has the server's `[strata] done: ...` lines, no figure of the prompt reading and no pause of the graphics driver.
- **The knobs** (`cpu_threads`, `chunk`, `mtp_depth`, `promote`) are all `rounding`: the order of the experts' additions changes with the count of
  threads and from run to run.
- **Numerics.** Its server refuses `logprobs`, so `overgear numerics` cannot judge it: [`ncnumerics`](engine-numerics.md#overgear-ncnumerics) does.
