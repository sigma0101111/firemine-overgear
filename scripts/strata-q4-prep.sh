#!/usr/bin/env bash
# Make the files the `strata-q4` engine reads beside one Qwen4-35B-A3B model (firemine/strata_q4_prep.py; docs/multi-engine.md,
# "strata-q4"): <model dir>/strata/{trunk40.gguf, pack/, pack-resident/, rt/, expert-profile-40x256.bin, dflash2.pack}.
#
#   scripts/strata-q4-prep.sh models/<dir>/<model>-00001-of-00002.gguf
#   scripts/strata-q4-prep.sh --force <shard 1>      make everything again
#
# It needs scripts/build-strata-q4.sh first (the checkout's tools and the venv). It reads and writes tens of gigabytes: run it under
# the GPU lock while the GPU is being measured. A second run does nothing, unless a shard is newer than the trunk (it is cut from the
# shards) or rt/ is not the MTP layer of Qwen's pinned revision (rt/source.txt: the layer is fetched, 1.72 GB, not cut from the model): it makes
# those again, and the pack after a new trunk. pack-resident/ (links to the pack without an
# engine-written experts.bin, which this tool never deletes, `--force` included) is checked every run; dflash2.pack is made from a DFlash2 checkpoint found in the
# model's folder or under the launcher's `models_dir` (none: said, and the rest is made).
set -euo pipefail
cd "$(dirname "$0")/.."
exec env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" "${PYTHON:-python3}" -m firemine.strata_q4_prep "$@"
