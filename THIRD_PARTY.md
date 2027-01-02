# Work of other projects in this repository

[LICENSE](LICENSE) and the [Additional Terms](docs/legal/ADDITIONAL-TERMS.md) cover what was written for firemine and
overgear. They do not cover the files below, or the lines in them that come from others: each stays under the licence
of the project it comes from. The licence texts are in [docs/legal/licenses](docs/legal/licenses), except where a file
of the table keeps its own beside it.

The licences were read at their sources on 2026-12-31: in the checkouts of the commits that the build scripts name,
and on the pages of the models.

## Code and data

| Path here | Comes from | Licence | What it means here |
|---|---|---|---|
| `scripts/llama-patches/*.patch`, `scripts/llama-fm-patches/*.patch` | [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml, "The ggml authors" | [MIT](docs/legal/licenses/MIT-llama.cpp-and-ggml.txt) | A patch repeats lines of the file it changes. The whole patch, firemine's lines included, is offered under MIT, so anyone may use it with llama.cpp. Patches 0039 and 0040 are ports of upstream commits |
| `scripts/sdcpp-patches/*.patch` | ggml, as [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) carries it | [MIT](docs/legal/licenses/MIT-llama.cpp-and-ggml.txt) | The same |
| `scripts/strata-patches/*.patch`, `scripts/strata-q4-patches/*.patch` | [Strata](https://github.com/Niko1221/Strata), "Niko1221 and the Strata contributors" | [MIT](docs/legal/licenses/MIT-Strata.txt) | The same. The patch in `strata-q4-patches` is a port of Strata's pull request 7986, the work of its author |
| `scripts/strata-nemochonk-patches/*.patch` | the fork [RubenTorney/Strata](https://github.com/RubenTorney/Strata), Strata's pull request 10138, closed without a merge on 2026-12-22 | [MIT](docs/legal/licenses/MIT-Strata.txt), the licence file of the fork | The same. Patch 0005 uses an operand layout found by Strata 0.2.35, also MIT. Patches 0010 and 0011 take an idea and the order of the columns from [Pyroclast](https://github.com/AlienTekOrigin/Pyroclast), also MIT, and none of its code |
| `scripts/comfyui-patches/ComfyUI-0*.patch` | [ComfyUI](https://github.com/comfyanonymous/ComfyUI) | [GPL-3.0](docs/legal/licenses/GPL-3.0.txt) | These patches change files under the GPL, so they are under GPL-3.0 whole, and so is a ComfyUI built with them. They cannot be put under LICENSE. Nothing else here is a part of ComfyUI: firemine starts it as a separate program and speaks to it over HTTP |
| `scripts/comfyui-patches/ComfyUI-GGUF-*.patch` | [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF), "(c) City96" | [Apache-2.0](docs/legal/licenses/Apache-2.0.txt) | Offered under Apache-2.0 whole. The changes are marked `firemine:` in the code |
| `overgear/exams/*/*.patch` | llama.cpp and Strata: older and deliberately wrong versions of the patches above, for overgear's exams | MIT, as the patches above | The same |
| `engines/strata/tools`, `engines/strata/data` | Strata: tools and data of its repository, some changed here | MIT, [engines/strata/LICENSE](engines/strata/LICENSE) | These two folders stay under MIT, firemine's changes included. `engines/strata/bench` was written for firemine and is under LICENSE |
| `engines/strata/tools/quantscope.py` | [quantscope](https://github.com/star1872/quantscope) (commit bfdf205), through Strata | MIT or Apache-2.0, as you choose; [MIT](docs/legal/licenses/MIT-quantscope.txt) here | The two lines at its top name it and must stay |
| `firemine/gui/vendor/xterm` | [xterm.js](https://github.com/xtermjs/xterm.js) and its fit add-on | MIT, [the file beside it](firemine/gui/vendor/xterm/LICENSE) | Copied as published |
| the plain lines of `.gitignore` | [NInfer](https://github.com/Neroued/ninfer), the project that firemine began from in 2026 | [Apache-2.0](docs/legal/licenses/Apache-2.0.txt) | All that is left of it. No code of NInfer is in this repository |
| short quotations in `docs/`, `overgear/docs/`, comments and tests | log lines, options and single source lines of the engines above | the licence of each engine | Quoted to explain or to test how firemine reads them. `tests/overgear/fixtures/flags/*.help.txt` is what the engines print for `--help` |

## Files that model makers publish

No model is in this repository: no weights, and no tokenizer with its vocabulary. The tests and the exams hold a few
small text files that come with models.

| Path here | Comes from | Licence |
|---|---|---|
| `tests/overgear/fixtures/templates/qwen35.jinja`, `qwen4.jinja`, `qwen3vl-instruct.jinja` | chat templates of Qwen3.5, Qwen4 and Qwen3-VL, "Copyright 2026 Alibaba Cloud" | [Apache-2.0](docs/legal/licenses/Apache-2.0.txt) |
| `tests/overgear/fixtures/templates/muse-glimmer.jinja` | chat template of `meta-models/Muse-Glimmer-1.5-30B` | [Apache-2.0](docs/legal/licenses/Apache-2.0.txt) |
| `tests/overgear/fixtures/templates/deepseek41.jinja` | chat template of DeepSeek-V4.1-Flash, in the form that Unsloth ported to GGUF | [MIT](docs/legal/licenses/MIT-DeepSeek.txt), "Copyright (c) 2023 DeepSeek" |
| `tests/overgear/fixtures/templates/nemochonk.jinja` | chat template of `mistralai/NemoChonk-Nano-95B-A7B-Preview` | [Mistral 5 Ecosystem Open-Weight License](docs/legal/licenses/Mistral-5-Ecosystem-Open-Weight-License.md): free to copy with this notice; very large companies and those who sell access to the model need Mistral's own licence |
| `tests/overgear/fixtures/model-names.json` | the names, download counts and "made from" tags that Hugging Face's public search gave for 26 queries | facts of a public catalogue; no text of a model page is copied |
| `config.json` in `overgear/archexams/*`, `tests/overgear/fixtures/archs/*`, `tests/overgear/fixtures/judge/*` | the configuration files of published models: a list of sizes and switches for each | the model's own. Most are Apache-2.0 or MIT. Others: Dory (OpenMDW-1.1), Ergo (Amazon Ergo Open-Weights License), HyperCLOVA X SEED 14B Think and LFM3 (their makers' licences), Helium (CC-BY-SA-4.0), StarCoder2 (BigCode OpenRAIL-M) |
| `firemine/mtp_vocab/*.txt` | lists of token numbers made with `scripts/make-mtp-vocab.py`; the numbering is each tokenizer's | made for firemine, under LICENSE |

A configuration file states facts about a model and has little or nothing in it that copyright protects. They are named
here so that nobody has to guess where they come from. A maker who wants one removed can ask in an issue.

## Programs that the scripts fetch

These are not in the repository. The build scripts download them from their own projects, at the commits written in the
scripts, onto the machine of whoever runs the script. Each comes with its own licence.

| Program | Licence |
|---|---|
| llama.cpp, stable-diffusion.cpp, Strata and the fork of Strata above | MIT |
| ComfyUI | GPL-3.0 |
| ComfyUI-GGUF | Apache-2.0 |
| Vulkan-Headers | Apache-2.0 or MIT |
| SPIRV-Headers | MIT, some files CC-BY-4.0 |
| rocWMMA, and ROCm's other libraries on the machine | MIT for rocWMMA; see each package for the others |
| the Python packages of each engine (PyTorch and others) | see each package |

## Models

Models are downloaded by the user, never by copying them from here. Their licences are their makers' and some are
strict: some forbid commercial use, some exclude whole countries (the MiniMax H3 Community License does not cover the
European Union, for example), some ask large companies to pay. `scripts/fetch-media-models.py` prints the licence of
each set it knows; for any other model read the page it comes from.

## If something is missing

If you find work of yours, or of anyone else, that this list does not name, please open an issue. It will be named or
removed.
