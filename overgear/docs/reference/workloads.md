# Workloads

## Workloads

What an arm is asked. The prompts are frozen in `overgear/prompts/` and read through `prompts/SHA256SUMS`.
The long text of `w4` and the deep texts are made of this project's own files. They were made again on 2027-01-01 from the published ones: earlier
figures of `w4`, and earlier limits of the deep texts, are of other texts of the same kind and length.

| Name | Prompt | Answer | Requests of an arm |
|---|---|---|---|
| `w1` | the launcher's calibration prompt | 128 tokens | 1 not timed + 5 |
| `w2` | Italian prose, one prompt | 256 | 1 + 5 |
| `w5` | code, one prompt | 512 | 1 + 5 |
| `w4` | a document of about 89,000 tokens | 128 | 3: the first reads the prompt, the others reuse it |
| `u2` | ten prose prompts, each once | 256 | 1 + 10 |
| `u5` | ten code prompts, each once | 512 | 1 + 10 |
| `cc` | the brain's own requests: whole requests of Claude Code | 1024 | one for each body, the first not timed |
| `ccn` | the same requests, for the models of architecture `nemochonk` (Mistral 5 Nano) | 1024 | as `cc` |
| `x3` | the exactness probe: three prompts, each cold and then cached, with logprobs | 128 | 6, none timed |

- **`u2` and `u5` judge prose and code** ([RULES.md](../RULES.md)): `w2` and `w5` repeat one prompt and flatter the caches.
- **The first `warmup` requests are not timed**: an engine that has just started has not adapted its expert cache, and ran 15 to 21 % slower on
  `strata-q4`. For `u2` and `u5` that prompt is one of its kind that is not in the rotation.
- **`x3` measures no speed**: a compare entry that names it is refused. `overgear exact` reads it. llama.cpp only:
  `arm '<name>': x3 needs llama.cpp: Strata answers differ run to run outside the reproducible mode`.
- **`cc` is what the brain does all day**: it judges a drafter or a build for code jobs. No baseline runs it: name it. `cc` and `ccn` are the same
  requests under two names, because the figures of months are under them; a campaign takes the one of its architecture and refuses the other.
- `w1`, `cc` and `ccn` leave the thinking as it is; every other workload asks with thinking off. `math.txt` is used by the numerics only.

**The decode speed** is the one of `firemine bench`: (tokens - 1) divided by the time from the first token to the last. For `cc` it is the engine's
own figure of the request, from its log, because the stream cannot time a short answer or a tool call. A request with no such figure is left out of
the median and never filled in from the stream; `engine_figures` of [RESULT.json](series.md#resultjson) counts them: read a series with those counts.

**The effort** is asked in the words of the model that is measured, as [the proxy](../../../docs/multi-engine.md#the-proxys-effort) does: the nearest
that its chat template lists. Two arms that were asked with different words did different work: `not evaluated (effort: ...)`.

**Thinking off** is asked in the way that the template has (`enable_thinking` false, or a `reasoning_effort` of `none` or `off`). A template that has
no switch gets nothing, and thinks: the record says so (`ran_with_thinking`).

A greedy arm sends `temperature` 0; a sampled one sends none. An `error` event of the stream fails the arm.

## overgear workload

```
scripts/overgear workload freeze <name> <transcript>... --arch <arch> [--per-session <N>] [--max-kb <N>]
```

Makes `cc` or `ccn` from the transcripts of Claude Code's sessions with the local model (`~/.claude/projects/<directory>/<session>.jsonl`). No GPU, no
network; it writes only `<lab root>/workloads/<name>/`.

- `--arch`: the architecture of the model that answered: `nemochonk` for `ccn`, any other for `cc`.
- `--per-session` (3): how many requests of each session: the first, the middle and the last. `--max-kb` (120): larger requests are left out: no
  engine reads them in a night.
- Each request is built again from its parts and checked against the digest that the transcript holds; one that does not match ends the command
  (`<transcript>: request <N> does not rebuild ...`).
- A frozen workload is never written over (`workload cc is frozen already ...`).
- **The bodies hold Claude Code's system prompt and the files that a session read: they are in the lab, never in the repository.**

## Files of a frozen workload

- `<lab root>/workloads/<name>/NN.json`: one request, as the engine received it, in the order in which an arm sends them. The arm replaces `model` and
  `max_tokens`, and asks the effort in the words of its model.
- `<lab root>/workloads/<name>/SHA256SUMS`: a body that is missing, differs or has no sum refuses the workload; so does a directory with none
  (`workload cc is not frozen`).
