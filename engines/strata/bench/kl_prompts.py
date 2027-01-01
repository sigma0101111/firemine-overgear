"""27 chat prompts -> token id files for strata-inkling --dump-ref (first used for the 2026-11-24 Q8H A/B).
Each prompt is rendered with the model's own chat template (generation prompt added) and tokenized with Strata's tokenizer, so the LAST
position of a dump is the distribution of the first generated token ("first-token KL"); every earlier position is a second sample.

    STRATA_PYTHON kl_prompts.py --tokenizer TOKENIZER_DIR --strata-checkout STRATA_CHECKOUT OUT_DIR

Needs jinja2 and the checkout's terminal/tools/strata_tokenizer.py (run it with the Strata venv's python). Writes
OUT_DIR/pNN.ids (comma-separated token ids, no newline) and OUT_DIR/pNN.txt (the rendered text) for each prompt and prints the token
counts. `strata-inkling --dump-ref` wants one prompt per line in a single file: see README.md, "kl_prompts.py and kl_compare.py".
"""
import argparse
import json
import os
import pathlib
import sys

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out", help="the folder the prompt files go to (made if missing)")
ap.add_argument("--tokenizer", default=os.environ.get("INKLING_TOKENIZER"), help="the tokenizer folder: vocab.json, merges.txt, "
                "token_type.json, chat_template.jinja (default: $INKLING_TOKENIZER, for example "
                "/path/to/.local/state/firemine/inkling-tokenizer/<model name>)")
ap.add_argument("--strata-checkout", default=os.environ.get("STRATA_CHECKOUT"), help="upstream's Strata checkout, for its "
                "terminal/tools/strata_tokenizer.py (default: $STRATA_CHECKOUT, for example /path/to/.cache/firemine/strata)")
args = ap.parse_args()
for flag in ("tokenizer", "strata_checkout"):
    if not getattr(args, flag):
        ap.error("--%s is required (or its environment variable, see --help)" % flag.replace("_", "-"))

import jinja2  # noqa: E402

TOK = pathlib.Path(args.tokenizer)
sys.path.insert(0, str(pathlib.Path(args.strata_checkout) / "terminal/tools"))
import strata_tokenizer as ST  # noqa: E402

vocab = json.loads((TOK / "vocab.json").read_text(encoding="utf-8"))
toks = [None] * len(vocab)
for t, i in vocab.items():
    toks[i] = t
tok = ST.Tokenizer(toks, [m for m in (TOK / "merges.txt").read_text(encoding="utf-8").split("\n") if m],
                   json.loads((TOK / "token_type.json").read_text()), "o200k")

PROMPTS = [
    "Spiega in italiano, in circa 200 parole, perche il cielo al tramonto diventa rosso.",
    "Write a Python function that parses an ISO-8601 duration like 'P3DT4H5M6S' into seconds, with unittest tests. Only code.",
    "Rewrite this function to be iterative instead of recursive, keep the behaviour:\n\ndef fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n",
    "What is the derivative of x^3 * sin(x)? Show the steps.",
    "Traduci in inglese: 'Domani mattina andremo al mercato per comprare frutta fresca e un po' di pane.'",
    "Explain the difference between a mutex and a semaphore in two short paragraphs.",
    "Summarize the plot of Romeo and Juliet in five sentences.",
    "Give me a bash one-liner that lists the ten largest files under the current directory.",
    "Quanto fa 17 per 23? Spiega il calcolo a mente.",
    "Write a SQL query that returns the three customers with the highest total order value from tables customers(id, name) and orders(id, customer_id, amount).",
    "What are the main causes of the French Revolution? Answer as a bulleted list.",
    "Scrivi una breve poesia sul mare d'inverno.",
    "Explain what a hash map is and give its average and worst-case lookup complexity.",
    "Fix the bug:\n\ndef average(xs):\n    return sum(xs) / len(xs)\n\nprint(average([]))\n",
    "Describe how TCP establishes a connection, step by step.",
    "Convert this JSON to YAML:\n{\"name\": \"firemine\", \"gpus\": [\"7900xtx\"], \"ram_gb\": 64, \"local\": true}",
    "Elenca cinque differenze tra un linguaggio compilato e uno interpretato.",
    "Write a regular expression that matches an IPv4 address and explain each part.",
    "What is the capital of Australia, and why is it not Sydney?",
    "Give a concise explanation of gradient descent for a high-school student.",
    "Write a C function that reverses a null-terminated string in place.",
    "Explain how a mixture-of-experts language model routes tokens, in about 150 words.",
    "Quali sono i vantaggi e gli svantaggi dell'energia solare? Rispondi in modo breve.",
    "Prove that the square root of 2 is irrational.",
    "Solve for x: 3x + 7 = 2x - 5, and check the answer.",
    "Write a haiku about debugging at night.",
    "How do I undo the last git commit but keep my changes in the working tree?",
]
tpl_src = (TOK / "chat_template.jinja").read_text(encoding="utf-8")
env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(RuntimeError(m))
tpl_src = tpl_src.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
tpl = env.from_string(tpl_src)
out = pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=True)
lens = []
for i, p in enumerate(PROMPTS):
    text = tpl.render(messages=[{"role": "user", "content": p}], add_generation_prompt=True, bos_token="", reasoning_effort="none") + "<|message_model|><|content_text|>"
    ids = tok.encode(text, parse_special=True)
    (out / ("p%02d.ids" % i)).write_text(",".join(map(str, ids)))
    (out / ("p%02d.txt" % i)).write_text(text)
    lens.append(len(ids))
print(len(PROMPTS), "prompts, token counts:", lens, "total", sum(lens))
print(repr(text[-200:]))
