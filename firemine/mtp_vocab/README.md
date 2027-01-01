# MTP draft vocabularies

One file per tokenizer, named `<tokenizer.ggml.model>-<tokenizer.ggml.pre>-<vocabulary size>.txt`: the token ids, one
per line, among which the MTP drafts of a model with that tokenizer choose. The launcher passes the file to llama.cpp
(`LLAMA_MTP_DRAFT_VOCAB_FILE`, a firemine patch, `scripts/llama-patches`) and to strata-nemochonk (`--draft-vocab`, patch 0003 of its pin)
when it starts a model with an MTP head whose GGUF header names a tokenizer listed here, and counts the copied LM-head rows in the
model's VRAM (docs/multi-engine.md, "MTP draft vocabulary").

A draft step then multiplies by those rows of the LM head instead of all of them. The target model still checks every
draft against its whole vocabulary, so a token missing from the list can only be missed by the drafts.

| File | Models | Made |
|---|---|---|
| `gpt2-qwen35-248320.txt` | Qwen3.6-35B-A3B, Qwen3.8-27B (the Qwen3.5 tokenizer) | 2026-10-29, 65536 ids: the control tokens, the ids of 100 answers of Qwen3.6-35B-A3B, then public Italian, English and code text (gettext catalogues, man pages, Python's library, llama.cpp, firemine) |
| `gpt2-qwen4-248320.txt` | Qwen4-35B-A3B (`tokenizer.ggml.pre` `qwen4`: the same 248320 tokens as Qwen3.5, a pre-tokenizer of its own name) | 2026-12-04, 65536 ids, the same way and order from 100 answers of Qwen4-35B-A3B-Abliterated Q4_K_M; 64211 ids are also in the Qwen3.5 list |
| `gpt2-tekken-num3-262144.txt` | Mistral 5 Nano (Tekken v15, strata-nemochonk) | 2026-12-19, 32768 ids: the control tokens, the ids of 100 answers of the Heretic MXFP4_MOE file, then the same public text. With this engine a list of 65536 was slower (code 141.5 tok/s against 153.4, one arm each): the head's rows also take the place of experts in the card |

Make a list with `scripts/make-mtp-vocab.py` (answers, text, list); docs/amd-rdna3.md has the measurements that chose
65536 ids and the order. The step `list` takes the control tokens from the GGUF's token types and the ids with llama-tokenize or,
for a GGUF it does not read, the engine's own tokenizer; without answers it makes a list without them and says so. The lists of
Qwen3.5 and Qwen4 were made with a fixed string of six control tokens: one made again with the same answers has the tokenizer's control
and user-defined tokens (Qwen3.5's: 27 and 6) in the head and as many fewer ids in the tail.
