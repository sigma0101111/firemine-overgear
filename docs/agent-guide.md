# Working on firemine: the guide for contributors and AI agents

This guide is for whoever changes firemine, its patches to the engines, or overgear: a person, or a language model that a person has
asked. It tells you where things are, which steps to follow, and which mistakes were made before. An AI agent reads it whole before its first change.

The authorities (one per subject; update them, never copy them here):

| Subject | Document |
|---|---|
| Rules for every change | [AGENTS.md](../AGENTS.md) |
| How a change is proposed | [CONTRIBUTING.md](../CONTRIBUTING.md) |
| The launcher: engines, matrix, configuration, API, Claude Code and opencode | [multi-engine.md](multi-engine.md) |
| The Strata engines, how to verify a change to them | [engines/README.md](../engines/README.md) |
| firemine's patches | the README of each folder `scripts/*-patches/` |
| Measurements | [amd-rdna3.md](amd-rdna3.md) (RX 7900 XTX), [amd-rdna4.md](amd-rdna4.md) (R9700) |
| Settings, one row each | [optimizations.md](optimizations.md) |
| The measurement tools | [engines/strata/bench/README.md](../engines/strata/bench/README.md) |
| overgear | [overgear/docs/README.md](../overgear/docs/README.md), and to change it [its maintenance guide](../overgear/docs/MAINTAIN.md) |

"The user" is the person whose PC it is.

## 1. Rules that are never optional

1. **Plausible output proves nothing.** An answer that reads well can still come from a broken kernel. Check a change against a
   reference: identical bytes for a change claimed exact, a KL and top-1 gate for a change that alters numbers
   ([engines/README.md, How to verify a change](../engines/README.md#how-to-verify-a-change)).
2. **Write the criteria before you measure.** Write the baseline, the workload, the metrics and the pass rule in a file first. Then
   run old and new back to back (old, new, new, old). Report the worst runs and every regression, even a small one.
3. **One engine on the GPU at a time.** Wrap every GPU job in the shared lock ([section 6](#6-using-the-gpu-and-measuring-speed)).
4. **Never trade speed or context for something else** without the user's choice. A slower feature is off by default.
5. **Drafting is on by default** for every model whose drafter is faster on the card. Measure before you change a default.
6. **Commits only when the user asks for one, and never a push.** Conventional Commit subjects, lowercase type.
7. **Project contracts keep no backward compatibility.** Replace old behaviour completely: remove its aliases, fallbacks and tests. The
   `/v1` API is the one external contract.
8. **Ask before anything destructive or outside the project:** deleting files, stopping another program, downloading large files
   that are not in scope.
9. **Code of a stranger is read before it is built or run**, a pull request's included ([how](../overgear/docs/procedure/upstream.md#open-pull-requests-of-an-engines-upstream)).
10. **Leave every change self-explaining.** Add a comment where the reason is not obvious, update the authoritative document, remove
    dead code.

## 2. Where things are

Search only `firemine/`, `overgear/`, `tests/`, `scripts/`, `engines/` and `docs/`: `build-*`, `models/` and `profiles/` are build output and data, and Git ignores them.

| Path | What it is | Tests (`tests/launcher/` unless another folder is named) |
|---|---|---|
| `firemine/cli.py`, `scripts/firemine` | the `firemine` command. `serve` runs the launcher (one per GPU, a lock file). `start`, `stop`, `status`, `bench` and `calibrate` talk to the running launcher over HTTP; `report` needs none. `claude` starts Claude Code on a local model | `test_cli.py` |
| `scripts/firemine-open`, `scripts/firemine-rescue` | the desktop icon: it opens the page, and starts the launcher first when none answers. When none answers then either, it runs the second one, which takes back overgear's last repairs of `firemine/` (section 3) and imports nothing of the repository | `test_scripts.py`, `test_rescue.py` |
| `firemine/config.py` | the configuration. Precedence: command line, then `FIREMINE_*` variables, then `~/.config/firemine/config.json`, then `defaults()`. One section per engine | `test_hardware_config.py` |
| `firemine/registry.py`, `jsonstore.py`, `benchdb.py` | registered models (by explicit path), benchmark records, atomic JSON files with a lock | `test_registry.py` |
| `firemine/notice.py` | one notice on the desktop (`notify-send`) for what ended while the user did something else. `FIREMINE_NOTICES=off` switches it off: a test never shows one | `test_notice.py` |
| `firemine/gguf.py`, `classify.py` | GGUF header reader. A file becomes an engine-neutral descriptor. **Raise `DESCRIPTOR_VERSION` when the descriptor changes shape or `media.py` gains a family** | `test_gguf.py`, `test_classify.py` |
| `firemine/dflash2.py` | finds the drafter GGUF, DFlash2 or DSpark, that fits a target by its header | `test_dflash2.py` |
| `firemine/llama_arch.py` | the architectures that a llama.cpp checkout reads (`python3 -m firemine.llama_arch CHECKOUT`), and those whose MTP drafts read a draft vocabulary. The build scripts store them as `architectures.txt` and `draft-vocabulary.txt` beside `bin/` | `test_llama_arch.py` |
| `firemine/hardware.py`, `system.py`, `limits.py` | sysfs and procfs probes and the hardware key of the measurements; the versions of the system under the engines, and which engine lost a part to an update; the clock limits that `scripts/gpu-stability.sh` installed | `test_hardware_config.py`, `test_system.py`, `test_limits.py` |
| `firemine/matrix.py` | models x engines: gates (eligible or not), warnings, estimates, the choice | `test_matrix.py` |
| `firemine/engines/` | one adapter per engine: `strata.py`, `inkling.py`, `strata_q4.py`, `strata_nemochonk.py`, `llama.py` (the six llama.cpp engines), `comfyui.py`, `sdcpp.py`; `base.py` has `EngineAdapter` and `LaunchSpec` | `test_engines.py`, `test_inkling.py`, `test_strata_q4.py`, `test_strata_nemochonk.py`, `test_llama.py` |
| `firemine/strata_q4_prep.py`, `scripts/strata-q4-prep.sh` | makes the files that strata-q4 reads beside a Qwen4-35B-A3B model, with upstream's tools; never deletes an `experts.bin` that an engine wrote into the pack | `test_strata_q4.py` |
| `firemine/supervisor.py`, `cardroom.py` | starts and stops the one engine process, readiness, logs, memory guard; asks the kernel for room on the card before a start | `test_supervisor.py`, `test_cardroom.py` |
| `firemine/httpd.py`, `httpbase.py` | the Control Center's HTTP server (`/api/*` and the `/v1` proxy), and the base of its request handlers | `test_httpd.py` |
| `firemine/proxy.py`, `efforts.py` | the way of a `/v1` request to the engine and back: rewrites, the relayed answer, the hang-up when the client leaves; the effort words that a model's chat template accepts | `test_proxy_system.py`, `test_efforts.py` |
| `firemine/overgear_link.py` | what overgear does on this PC, read from its files; it never imports overgear | `test_overgear_link.py`, `tests/overgear/test_link.py` |
| `firemine/calibrate.py`, `bench.py` | calibration (tries every runnable engine, keeps the fastest) and benchmark suites | `test_calibrate.py`, `test_bench.py` |
| `firemine/report.py` | `firemine report`: what was measured, as a block for a public issue. **Print no text of a record**: a number, a word of a list of this program or the match of a strict pattern, and add the new field to `PrivacyTest` | `test_report.py` |
| `firemine/opencode.py`, `claudeterm.py` | opencode and Claude Code on a local model: flags, environment, the terminal in the browser | `test_httpd.py`, `test_claude_terminal.py` |
| `firemine/media.py`, `mediajobs.py`, `workflows/` | picture and clip jobs on ComfyUI and stable-diffusion.cpp | `test_media.py` |
| `firemine/gui/` | the Control Center page (strict CSP: no inline scripts in `index.html`), the strip of what overgear does (`overgear.js`), and the terminal page (`terminal.html`). Its texts are Italian | `test_gui_pages.py` (runs the scripts under node, in the small browser of `fake_browser.py`), `test_gui.py` |
| `scripts/build-*.sh`, `scripts/*-patches/` | one script for each engine: it fetches upstream at a pinned commit, applies firemine's patches and builds. `scripts/build-place.sh` holds what the language engines share ([the two folders of an engine](multi-engine.md#the-two-folders-of-an-engine)) | `tests/overgear/test_build_scripts.py`, `test_build_place.py` |
| `scripts/pr-intake` | reads a proposal from outside without running it ([CONTRIBUTING.md](../CONTRIBUTING.md)) | `test_pr_intake.py` |
| `scripts/lab/` | short checks on the card: sampling, memory of the card, the shared start of strata-nemochonk | `test_prova_temperatura.py`, `test_prova_spazio.py`, `test_nemochonk_shared_start.py` |
| `scripts/build-arch-env.sh`, `overgear/arch*.py`, `overgear/archexams/` | an engine that overgear writes for a model that none reads, and the makers' programs that judge it ([how](../overgear/docs/procedure/written-engines.md)) | `tests/overgear/test_arch*.py`, `test_judge.py` |
| `engines/strata/` | data and tools beside Strata: expert profiles, hipBLASLt tables, pack tools, `bench/` | `engines/strata/tools/test_*.py` |

Outside the repository:

| Path | What |
|---|---|
| `~/.cache/firemine/<engine>` | the launcher's checkouts of the engines. Never edit one: a checkout that was edited is made again at the next build |
| `~/.cache/firemine/strata-upstream` | the clone for work on Strata's patches (section 4) |
| `~/.local/share/firemine/` | data: `registry.json`, `bench.json`, `calibration.json`, the engines' Python environments |
| `~/.local/state/firemine/` | logs (`logs/`), run files and generated engine configurations (`run/`), notices not shown yet, `answered.json` (section 3) |
| `~/.cache/firemine/overgear/` | overgear's dossiers, trees and series |

How a request travels: the client calls `http://127.0.0.1:8080/v1/...`. `httpd.py` checks host, origin and key, and `proxy.py`
rewrites late system messages. If the request names a registered model that is not running, the launcher switches to it through the
matrix's choice (a model that cannot start is refused before the running engine is stopped). Then it forwards the request to the
engine's loopback port.

What to touch when you add something:

| Adding | Touch |
|---|---|
| a launch option | the key in the matrix row's `config` (`matrix.py`), the adapter's `OPTIONS`, its use in `build_launch`/`engine_args`, and a test. The first three must agree: an option that `build_launch` never reads is ignored without a word |
| a configuration key | `config.py` defaults (and `_ENV` if it needs a variable, `PATCHABLE` if an adopted start may change it), where it is read, a test in `test_hardware_config.py` |
| a gate or warning | the evaluator in `matrix.py`, a text in `gui/app.js`, a test in `test_matrix.py` |
| an API route | `Handler.ROUTES` and an `_api_<name>` method in `httpd.py` |
| a kind of overgear job, or a place of its files | its words in `overgear_link.KINDS`, or the place in `JOB_FILES`: `tests/overgear/test_link.py` fails without |
| something the page does | `gui/app.js`, `gui/media.js` or `gui/overgear.js`, and a test in `test_gui_pages.py` that clicks it and looks at the request and the words |
| an engine | an adapter, `engines/__init__.py`, a config section, a matrix evaluator and `ENGINES` entry, the GUI's engine list, `multi-engine.md` |
| a Strata patch | section 4 |

## 3. Launcher work

1. Make the change, with its test.
2. Run the launcher tests. They need no GPU, take a few minutes at most, and must all pass: `python3 -m unittest discover -s tests/launcher -t .`
   **Never run them while a speed measurement runs**: decode is bound by the host, so any CPU work slows it.
3. Update [multi-engine.md](multi-engine.md) where the behaviour is described.
4. The running launcher keeps the old code until it restarts. Restart it only when its engine is stopped, and only as the user service
   `firemine-serve`: `systemctl --user restart firemine-serve`. Two checks first:
   - `systemctl --user is-active firemine-serve` must say `active`. If it does not, the launcher was started by the desktop icon, and a
     second one refuses to start ("another firemine launcher already drives GPU 0"): the user closes the first.
   - A terminal opened from the Control Center runs inside the launcher: the stop ends it before the start. Restart from another terminal.
5. Check it: `curl -s http://127.0.0.1:8080/api/status`, and `scripts/firemine status`.

**Installing the service (once; the user does it, an agent does not).** The unit restarts the launcher on failure (after 3 s, at most 5 starts
in 10 minutes) and starts it at boot when linger is on (`loginctl enable-linger`). Its paths assume the checkout at `~/firemine`; for
another place, change `WorkingDirectory` and `ExecStart` in it first. Stop the engine and close a launcher that runs, then:

```bash
systemctl --user enable --now ~/firemine/scripts/firemine-serve.service   # links it into ~/.config/systemd/user and starts it
systemctl --user status firemine-serve                                    # active (running); its log is ~/.local/state/firemine/serve.log
~/firemine/scripts/firemine-rescue                                        # once: it writes answered.json, the proof that this version starts
```

A reservation of the GPU outlives a restart of the launcher while its holder runs. A launcher that crashes comes back with no engine: the
first `/v1` request that names a model loads it.

**When it does not start after a repair of overgear's.** No check of a repair starts the launcher with the user's configuration, so the next
start after a repair of `firemine/` is the first one. When the service has failed, `scripts/firemine-rescue` starts it once more; when it fails
again, it takes the repair back with `git revert` and starts the service. What it takes back, and what it leaves to a person, is in
[multi-engine.md](multi-engine.md#limits). It commits in the repository that it lies in: never run it from a worktree.

**Installing overgear's timer (once; the user does it, an agent does not).** Without it, an upgrade that a restart of the PC cut goes on only when
somebody types its command:

```bash
systemctl --user link ~/firemine/scripts/overgear-continue.service && systemctl --user enable --now ~/firemine/scripts/overgear-continue.timer
```

Three minutes after each start of the PC, at two every night, and once when it is installed, it runs `scripts/firemine-rescue`,
`scripts/overgear upgrade --continue` ([what it does](../overgear/docs/reference/upgrade-rules.md#an-upgrade-that-is-there)) and
`scripts/overgear night --due` ([overgear night](../overgear/docs/reference/night.md#overgear-night)). `journalctl --user -u overgear-continue` says what it did.

Things in the launcher that are easy to get wrong:

- **The engine's own log.** The Strata adapters put a `log` key in the run configuration. Without it, upstream's server sends the engine's
  stderr to /dev/null: the K/V choice, the errors and the conversation cache's lines are lost.
- **Speed in the Control Center** comes from regular expressions over engine log lines (`httpd.py`). A pin that rewords those lines breaks
  the display without an error. The logs go on from one start to the next, so they are read from the line of the last start (`App.START_LINE`).
- **A decision is made for the machine without the engine that runs** (`App.decision_hardware`): the memory of the launcher's engine counts
  as free. An engine that keeps memory where `hardware.py` does not look would leave every other model "not runnable" while it runs.
- **A start option's `max_context` makes the row again**, because `-ub`, `--n-cpu-moe` and the expert cache follow the context. A new matrix option
  that depends on the context reads `ctx.options["max_context"]`. llama.cpp's `drafter` works the same way.
- **strata-q4's files are looked at on every decision** (`StrataQ4Adapter.preparation`). A change to `scripts/strata-q4-prep.sh` that moves a file
  must change `firemine/engines/strata_q4.py` with it. Its MTP layer is fetched, not cut from the model: `MTP_REVISION` is the revision of its
  weights, and the checkout's `mtp_fetch.py` must pin the same one, or it checks nothing and exits 0.
- **strata-q4 in its resident mode** fills the RAM. The page cache of every registered model's files is dropped before the start, a memory guard stops a start that bursts into swap, and
  the engine's own files are dropped while it loads only when MemFree is under `supervisor.DROP_BELOW_FREE_MIB`: dropping them at every sample
  made loads of 219 and 232 s out of 146 to 150. A change to what the engine holds in RAM changes the cost constants `strata_q4_resident_*`.
- **Units.** `/proc/meminfo` divided by 1024 is MiB: 50,429 MiB are 49.25 GiB, not 50.43.
- **Pictures and clips.** Before you touch `media.py`, `mediajobs.py`, `scripts/comfyui-patches/` or the `memory` gate, read
  [multi-engine.md, Image and video](multi-engine.md#image-and-video) and
  [the first-load stall of LTX-2.5](amd-rdna3.md#ltx-25-host-memory-and-the-first-load-stall-2026-12-22). A run of many clips with memory per phase is `scripts/media-soak.py`.
- **The served model name must equal the registry id** (llama `--alias`, Strata `model_name`). The proxy and Claude Code use that id.
- **Claude Code's flags:** `--disallowedTools=Agent,Workflow` needs the `=`. The option takes a list, so without `=` it swallows the
  next argument, the prompt included.
- **`build_launch` runs under the supervisor's lock.** Keep it short: `GET /api/status` waits for it.

## 4. Strata work: a patch, or a new pin

Strata is upstream code (github.com/Niko1221/Strata) fetched at a pinned commit; firemine changes it only through patches. The same steps hold for
strata-q4, with `scripts/build-strata-q4.sh` and `scripts/strata-q4-patches/`.

**A working tree with the patches as commits.** Build it from the pin and the repository's patch files, so it always matches what
`build-strata.sh` builds:

```bash
PIN=$(grep -m1 '^PIN=' scripts/build-strata.sh | cut -d'"' -f2)        # the pinned commit
git clone https://github.com/Niko1221/Strata ~/.cache/firemine/strata-upstream        # once
git -C ~/.cache/firemine/strata-upstream worktree add -b <branch> <tree> "$PIN"
git -C <tree> am "$PWD"/scripts/strata-patches/0*.patch
```

Configure a HIP build once, with the GPU-free scheduler tests on, and build the engine and the mock:

```bash
export HIP_PLATFORM=amd ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm
cmake -S <tree>/engine -B <tree>/build-hip -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSTRATA_HIP_ARCHS=gfx1100 -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DSTRATA_INK_BUILD_PREFIX_TESTS=ON
cmake --build <tree>/build-hip --target strata-inkling ink_prefix_mock -j12
```

`ink_hip_test` (the HIP kernel tests) has no CMake target: `bash engines/strata/bench/build_ink_hip_test.sh <tree> <out>` builds it.

**Add a patch:** make the change in `<tree>`, verify it (section 5), commit it there, then export it:
`git -C <tree> format-patch -1 --stdout > scripts/strata-patches/NNNN-short-subject.patch`.

**Change an existing patch:** build a tree with only the patches up to that one (`git am` them one by one), change the code,
`git commit --amend`, `git am` the later patches, and export it and every later one again, one file each, with the same names.

**Then, for both:**

1. Write the patch's row in [scripts/strata-patches/README.md](../scripts/strata-patches/README.md): what it does, what was checked,
   with what result.
2. Copy the binaries in use first if you need them as the "old" side of a comparison for longer than one build: the next step leaves them
   in the other folder of the engine, and the build after it empties that folder.
3. Build the launcher's engines: `scripts/build-strata.sh`. A patch that does not apply stops the run and changes nothing.
4. Check that the patched checkout equals your tree: `diff -rq <tree>/engine ~/.cache/firemine/strata/engine`, and the same for `terminal`.
5. Write the numbers into [amd-rdna3.md](amd-rdna3.md), or into a document for your card.

**Move the pin.** Not by hand: the route is `scripts/overgear bump`, and
[overgear's Moving an engine's pin](../overgear/docs/procedure/bump.md) has each step, its refusals and what to do then. In this order:

1. `scripts/overgear scout <family>`: what upstream merged since the pin. Read the release notes of the tag too, for a changed flag or option that the
   adapters would need: `gh api repos/Niko1221/Strata/releases/tags/<tag> --jq .body`.
2. `scripts/overgear bump new <family>`: replays firemine's patches on the new commit, in a tree of the lab.
3. `scripts/overgear bump run <pN> --model <id>`: ports what conflicts, builds, checks and measures against the engine of now (the GPU for hours; no
   `--model` for an engine that no model uses).
4. `bump wait <pN> <jN>` waits for its job (call it again after a `124`). A final job that fails is repaired with `bump repair <pN> --flavour <build>`.
5. `scripts/overgear bump show <pN>`: the verdict: adoptable, or why not.
6. `scripts/overgear bump adopt <pN>`, **with the user's yes** (the sentence that asked for the bump is that yes): moves the pin and the patches and
   runs the real build script.
7. Rewrite the lines of the documents that still name the old version (`BUMP.md` lists them). Run the launcher's and overgear's tests.
8. `scripts/overgear bump commit <pN>`: one local commit, which that yes covers; nothing is pushed.

A code job that measured faster becomes a patch on the pin of today by the same commands: `scripts/overgear bump new <family> --carry <cN>`. An
adoption that was wrong is taken back with `scripts/overgear bump undo <pN>`, with the user's yes.

- A patch that `bump` ported is judged by the family's checks, not by those of its own row in the patch README: run these too (a kernel's own test, a
  KL against a reference), as AGENTS.md asks of a change to Strata.
- The `strata` family has no numerics, so its adoption needs the user's own words: first check its engine's answers in the reproducible mode of
  [engines/README.md](../engines/README.md#how-to-verify-a-change).
- Never edit a `PIN=` or a patch of an engine by hand, and never run a build script without `--tree` while a batch, a series or a job of a campaign or
  a duel runs
  ([what happens then](../overgear/docs/pitfalls/code-jobs.md#a-pin-edited-by-hand-while-a-batch-runs-stops-the-batchs-jobs)).

**strata-nemochonk's pin is a commit of a fork, and moves only after it was read.** `scripts/build-strata-nemochonk.sh` refuses a `PIN=` that has no
dated row in the table of reviewed pins of `scripts/strata-nemochonk-patches/README.md`, and `scripts/overgear bump` moves no pin of this family (it does
carry a change onto the reviewed one). To move it: read the difference between the reviewed commit and the new one (the build files first, then everything that opens files,
sockets, processes and libraries, then the Python server's changes), write the row with the date and what was read, and only then move the `PIN=` line. That
README also holds the conditions that the adapter keeps. Build with `--tests` once, which runs `nc_unit_test` under the GPU lock, and compare the engine with
the reference: `scripts/overgear ncnumerics <slug> --arm <arm.json>`.

## 5. Verifying an engine change

Pick the row that matches the change ([engines/README.md](../engines/README.md#how-to-verify-a-change) is the authority):

| Change | Check | How |
|---|---|---|
| claimed exact (a refactor, fewer launches) | the logits are byte-identical | `strata-inkling --dump-ref OUT --native MODEL --prompt-ids @FILE --gpu 0` with the old and the new binary, compared with `cmp`. Do it with `INK_DUMP_CHUNK=1` (one-token steps), 4, 12 and 16 (verify windows) and unset (whole prompt), with `--kv fp16` and `--kv fp8` |
| changes numbers (a quantization, a new kernel) | a reference for the kernel, then the first-token KL and top-1 | the kernel against a double-precision dequantization or ggml (`ink_hip_test`); then `engines/strata/bench/kl_prompts.py` and `kl_compare.py` between the two binaries' dumps |
| a new pin | byte-identical logits if the pin is meant to change nothing, else the KL and top-1 gate | the two rows above |
| the scheduler (`ink_serve.h`) | the GPU-free mock tests | the `ctest` command below |
| server answers | the same answers at temperature 0 | `engines/strata/bench/probe.py` (5 frozen prompts) on both binaries |
| the conversation cache | a conversation brought back answers exactly as if it had never left | `engines/strata/bench/alt.py`: ABABABAB against AAAA and BBBB alone |
| a drafter | the drafter does not change answers | the same prompts with `--draft off` and with the drafter on: byte-identical at temperature 0 |
| llama.cpp or strata-q4 | overgear's numerics and answers | `scripts/overgear numerics`, `scripts/overgear same` ([reference](../overgear/docs/REFERENCE.md)) |

The scheduler's mock tests (build `ink_prefix_mock` first, section 4):

```bash
ctest --test-dir <tree>/build-hip -R "ink_(shared_prefix|conversation_cache)" --output-on-failure
```

- A change that alters bits on purpose is an **opt-in switch**, off by default, until its KL gate passes and the user decides.
- **Test your tests.** Remove the fix for a moment and make sure the new test fails; then put the fix back.

## 6. Using the GPU and measuring speed

**A new model is not measured by hand.** overgear applies the rules of this section in code and keeps the record of each campaign
([overgear/docs/README.md](../overgear/docs/README.md): what it is, what to type, and which page to read).

- `scripts/overgear upgrade "<X>"`, with `--quant` and `--context` only when the user said them, takes a model from the words that they typed to its
  adoption, and asks them what is theirs to decide (in Italian today). An agent starts it, passes on what it prints, and drives nothing. `scripts/overgear brain set` makes the last
  installed model the brain of overgear; `upgrade "<X>" --brain` does both.
- What upstream has done since a pin: `scripts/overgear scout <family>`; its open pull requests: `scripts/overgear prscout <family>`
  ([the gate that a stranger's code passes before it is built](../overgear/docs/procedure/upstream.md#open-pull-requests-of-an-engines-upstream)). An
  engine's pin is moved by `scripts/overgear bump new <family>` and its commands (section 4).
- A night of code jobs from a model's profile or from upstream: [overgear's research night](../overgear/docs/procedure/night.md).

**The shared lock.** Every GPU job (a server, `--bench`, `--dump-ref`, `ink_hip_test`) runs inside
`flock ~/.cache/firemine/gpu-gate/gpu.lock <command>`. The job holds the lock for a whole session: start, requests, stop. Put
multi-step sessions in a bash script and run the script under the lock. **Inside the lock**, before the engine starts, check that the
card is free: `cat /sys/class/drm/card*/device/mem_info_vram_used` should be below about 1.5e9 for it; if not, wait and check again.
Which card is which: `grep -H . /sys/class/drm/card*/device/device` (`0x744c` is the RX 7900 XTX).
The launcher's own engine also occupies the card: stop it with `scripts/firemine stop` only when the user does not need it. With
pictures or clips in the queue this stop holds them until the queue is resumed (`POST /api/media/jobs/resume {}`).

**Before a speed measurement:**

1. No other engine, no build, no test and no agent reading the source tree: decode fell from about 70 to 15 tok/s while agents read files.
2. No monitor on the card. `grep -H . /sys/class/drm/card*-*/status`: the `connected` line names the card that drives the display.
3. Disk idle and GPU warm (one warm-up request that does not count). The bench README says when the model must be in the page cache.
4. Old and new back to back, a fresh engine per arm, in the order old, new, new, old.
5. Write down the binary's SHA-256, the arguments, the VRAM before and the free RAM.

**The tools** are in [engines/strata/bench/](../engines/strata/bench/README.md): `abbench.py` (`--bench` A/B), `probe.py` (server
prompts), `alt.py` with `alt_arm.sh` (two conversations), `slots/` (a coding agent's load with subagents), `ccsub.py` (a real Claude
Code task), `kl_prompts.py` and `kl_compare.py`, `ktrace/` (a kernel timeline through roctracer).

## 7. Mistakes made before

| Mistake | What to do instead |
|---|---|
| zsh does not split `$VAR` into words: `cmd $FLAGS` passed one argument | put multi-argument logic in a bash script, or use `${=VAR}` in zsh |
| `pkill -f <pattern>` killed the session's own shell, whose command line contained the pattern | kill by the PID whose `/proc/<pid>/cmdline` is the program |
| the launcher started from inside Claude Code inherited `CLAUDECODE` and `CLAUDE_CODE_*` | restart it as the service (section 3) |
| a server run without `log` in its run configuration hid the engine's lines | always set `log` |
| launcher tests ran during a speed arm | never run CPU work during a measurement; repeat the arm |
| a claim from memory ("Claude Code rereads 26K tokens every request") was wrong | measure first: one session already reused 98 to 99 % |
| a model's size taken from its VRAM and RAM footprint | read the file sizes |
| an agent started a GPU job while another held the card | every job uses the lock |
| a copy size taken from `GpuBuffer::bytes` (rounded up to 4 KiB) | compute the exact size from the tensor's geometry |

More, with their guards in the code: [overgear's pitfalls](../overgear/docs/PITFALLS.md) and [its lessons on finding speed](../overgear/docs/LESSONS.md).

## 8. Words used in this project

| Word | Meaning |
|---|---|
| decode / prefill | writing tokens one by one / reading the prompt |
| tok/s | tokens per second |
| MoE, expert | mixture of experts: each token uses a few of many expert networks |
| hybrid | experts that do not fit the VRAM run from the RAM |
| K/V, KV cache | the memory of the conversation's tokens; its size grows with the context |
| slot | one conversation the engine keeps (`--parallel N` gives N) |
| prompt checkpoint | the slot's saved state at the end of the last prompt, so the next turn resumes there |
| park / restore | the conversation cache copying a slot's state to RAM and back |
| drafter (DFlash2, MTP) | a small model that guesses the next tokens; the big model checks them in one step |
| bitwise identical / KL | the same bytes / a measure of how much two token distributions differ (0 = identical) |
| abliterated, heretic | a model whose refusal direction was removed by its publisher |
| pin | the upstream commit the build uses |
| arm | one start of an engine in a measured series; A-B-B-A is old, new, new, old |
| campaign, dossier | overgear's work on one model, and the folder that records it |
