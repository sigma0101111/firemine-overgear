# Rules: the machine, the arm, the workloads

## The machine

- **One GPU job at a time, under the shared lock.** An exclusive `flock` on `~/.cache/firemine/gpu-gate/gpu.lock`, which shell scripts take too
  (`flock <file> <command>`). A second job waits (`waiting for the GPU lock`). An engine that overgear has the launcher start is started under the
  lock and stopped before the lock is let go, unless it was up before; the requests that it serves finish first, for at most 120 s. `adopt` leaves its
  model served, except with `--not-loaded`. The builds and the CPU checks of a batch hold the lock too: nothing is measured beside them.
  - Enforced by: `overgear.gate.gpu_lock`, `overgear.paths.gpu_lock_path`, `overgear.launcher.guest`, `overgear.batch._Run.release_brain`,
    `overgear.batch._Run.alone`
- **The launcher's engine gives the GPU up, and takes it back.** A hold takes the lock, then reserves the GPU at the launcher, which stops its engine
  and makes requests wait ([The GPU hand-off](../MODES.md#the-gpu-hand-off)). The reservation names the job's process, is renewed every third of its
  120 s, and is released on exit, also on an error. When the launcher no longer holds it (`GPU reservation LOST`), the arm that ran is `DISTURBED`,
  the hold ends, and that arm is the first of the next one. Without a launcher the series goes on with the lock alone
  (`launcher not reachable: GPU lock only`); one that is restarting is waited for, up to a minute.
  - Enforced by: `overgear.launcher.reservation`, `overgear.series.wait_for_launcher`
- **The card is free before an engine starts.** The RX 7900 XTX (device `0x744c`, found by id, never by number) must hold less than 1.5e9 bytes of
  VRAM. It is waited for up to 300 s, then the series stops with the reason, and `series resume` goes on. The card is looked at again right before the
  engine starts. A card that cannot be read is not called free.
  - Enforced by: `overgear.gate.card`, `overgear.gate.card_free`, `overgear.series.wait_for_card`, `overgear.arms.run_arm`
- **What the memory cannot hold is refused when the series is planned, on the machine as it will be after the hand-over**: the RAM of the launcher's
  running engine is counted back. When something else holds the card it is only a warning (`judged on the memory left now`), and the arm decides when
  it starts. In the hold every arm is judged on the card (`firemine.matrix.CARD_GATES`); on the RAM only until one has passed, because the estimate is
  off by -1.6 to +0.7 GiB over 95 arms. The arm after one that failed waits up to two minutes for the memory to come back, less 2 GiB.
  - Enforced by: `overgear.phases.check_arms`, `overgear.launcher.engine_pid`, `overgear.arms.check_arm`, `overgear.series._RamGate`,
    `overgear.series.wait_for_memory`
- **The machine is quiet when an arm starts.** Over a 2 s sample:
  - CPU use under 0.5 cores, and the traffic of all the disks together under 2048 KiB/s;
  - the campaign's card busy below 10 %, and the GPU time of other processes on it below 20 ms per second;
  - no process but the engine holding the card's ROCm side (a queue or memory of the GPU in `/sys/class/kfd/kfd/proc`: the compute of a HIP or torch
    program shows nowhere else; one that only loaded the runtime does not count).

  A busy machine is waited for up to 180 s, and again up to 60 s just before the engine starts. Then the arm runs and is recorded as `DISTURBED` with
  the rule that it broke; it is run again once ([The series](series.md#the-series)), and when that run is disturbed too its verdicts are "not
  evaluated". A figure that cannot be read does not decide.
  - Enforced by: `overgear.gate.quiet`, `overgear.gate.kfd_clients`, `overgear.seriesresult.disturbed_arms`, `overgear.series.run`
- **The machine stays the arm's own while it runs.** Every 5 s the guard looks at what else runs. Another process on the card's ROCm side, or other
  programs that use more than 4 CPU cores together (`verdict.max_others_cores`), disturb the arm:
  `arm B2: DISTURBED: other programs used 21.1 CPU cores while the arm ran, during request 54, the busiest ffmpeg with 9.9 (limit 4)`. It is run again
  once, as above.
  - The 4 comes from the arms on disk on 2026-12-22: 107 of the 108 read 0.02 to 0.80 cores, and the one that met a burst of tests read 21.1. It is
    also what the 16 cores leave beside the 12 threads that compute the experts.
  - Programs that a CPU set keeps off half of the engine's CPUs (the queue of the heavy jobs: `AllowedCPUs=8-15,24-31`) are counted apart
    (`cpu_others.confined_max`) and disturb nothing: up to 16.6 cores of such work cost a model that is all on the card 1 % of its verify steps. What
    it costs an engine that computes on the CPU was not measured.
  - What the desktop starts (each `app-*.scope`: the editor and what runs in it, a terminal, a browser) is kept on that half while an arm runs, and
    has the whole processor again after it. On 2026-12-30 programs beside the queue disturbed the first arm of a series two times running (4.5 and
    6.1 cores) and ended it; confined, they disturbed no arm of the next one. A program opened while an arm runs is confined from the next arm on.
  - Every command of overgear takes the whole processor for itself before anything else, so an engine never keeps to the half of the terminal that
    its series was started from ([what happened](../pitfalls/machine.md#a-series-ran-on-half-of-the-processor-because-its-terminal-had-been-left-there)).
  - Enforced by: `overgear.confine.confined`, `overgear.confine.whole_processor`, `overgear.gate.Guard`, `overgear.arms.burst`, `overgear.seriesresult.disturbed_arms`, `overgear.explore.run`
- **Every arm starts from the same cache state.** The page cache of the files that the launch reads is dropped before the start. A llama.cpp launch
  drops nothing: its files are read through first (`warm_s`), because an arm that started with the file cold decoded 9 to 14 % slower until a long
  prompt had touched it.
  - Enforced by: `overgear.gate.drop_model_cache`, `overgear.gate.warm_model_cache`, `overgear.arms.run_arm`
- **The machine is not swapped to a halt.** Every 5 s: below 3 GiB of MemAvailable, or when the kernel swaps pages back in at 256 MiB/s or more over
  the last 15 s while MemAvailable is below 6 GiB, the engine's process group is stopped and the arm is failed (`guard`: `mem_available` or
  `swap_in`). Swap in use that only grows is no rule: with zram the kernel moves idle pages out without any pressure. A `RULES.json` frozen with that
  older rule (`guard.swap_growth_max_gib`) is refused.
  - Enforced by: `overgear.gate.Guard`
- **An engine that does not become ready, or dies, is a failed arm, not a hang.** The arm waits at most `ready_timeout_s` (900 s), and a request that
  gets nothing for `request_stall_s` (600 s; the longest first token on record took 186 s) fails it. The last 40 lines of the engine's log are kept.
  `max_start_failures` (2) arms in a row whose engine never became ready stop the series: that is a hung GPU or a broken driver, not two bad arms.
  - Enforced by: `overgear.arms.run_arm`, `overgear.arms.engine_start_failed`, `overgear.series.resume`
- **An engine that an update of the system broke is the machine's state, and no finding about an arm**
  ([An engine that lost a part](../../../docs/multi-engine.md#an-engine-that-lost-a-part)). Its Python environment, packages and libraries are looked
  at before an arm, after a start that failed, and when a step of the numerics fails. The series stops with the sentence that names the part, and the
  same command goes on once the engine is [mended](../procedure/mend.md). When the repair is a new build, files that the numerics had already made
  are refused: in a batch, move `<campaign>/numerics-<code id>` away before `batch run`.
  - Enforced by: `overgear.arms.EngineBroken`, `overgear.arms.check_arm`, `overgear.arms.run_arm`, `overgear.numerics.run`,
    `overgear.numerics.check_engine`
- **The model is on the campaign's card.** When the engine is ready, the VRAM in use of the card `0x744c` must have risen by at least 1 GiB, else the
  arm fails with `the model did not load on the campaign's card (0x744c): ...` and no request is sent. A model that takes under 1 GiB of the card
  cannot pass.
  - Enforced by: `overgear.arms.run_arm`
- **Processes are killed by process group, never by name.** The engine and each job lead a session of their own, and the group id is recorded. SIGTERM
  to a job unwinds it: its engine stops, and the lock and the reservation are released.
  - Enforced by: `overgear.gate.Guard`, `overgear.jobs.submit`, `overgear.jobs.tracked`
- **The GPU is given back with `scripts/overgear pause`, whatever runs, and taken up again with `scripts/overgear resume`.** Each kind of work is
  stopped in its own way, and what adopts a model or an engine is finished and never cut. What was stopped is in `<lab>/PAUSED.json`; while it names a
  job of a campaign, `next` of that campaign is no command, and a driver starts nothing. A `kill` of your own leaves nothing that says what to start
  again.
  - Enforced by: `overgear.pause.pause`, `overgear.pause.resume`, `overgear.campaign.Campaign.stopped`
- **A series stops the engine that a killed run left behind.** `progress.json` records the engine's process group and its start time; `series resume`
  stops that group only when both still match (`leftover <arm>: stopped`, `gone` or `not ours`).
  - Enforced by: `overgear.gate.stop_leftover`, `overgear.series.resume`
- **One process runs a series at a time**, under `series/<sid>/RUN.lock`: `series <sid> is being run by another process`. The system releases the lock
  when the process dies.
  - Enforced by: `overgear.series.resume`
- **A step that the machine went off with is not started again by itself.** Every GPU hold, and every long step of the CPU, keeps a load log. The
  first command after a boot looks for one that had no end, in a boot with no `shutdown` record: that is a power-off. An orderly reboot is none, and
  signs that disagree block nothing. A step under way at a power-off is refused, and so is any hold after two power-offs within 24 hours, until a
  person passes `scripts/overgear --after-power-off <command>`, which lets one start go. Nothing says why the machine went off.
  - Enforced by: `overgear.powerlog.guard`, `overgear.powerlog.watching`, `overgear.series.hold_gpu`, `overgear.series.gpu_lock`
- **No step takes the GPU while a clock limit against the power-offs is missing.** The clocks given to `scripts/gpu-stability.sh install` are compared
  with those in force; a lower one is in force, and what cannot be read stops nothing. `--after-power-off` does not pass it.
  - Enforced by: `overgear.powerlog.guard` (`LimitsError`), `firemine.limits`
- **Campaign data lives outside the repository**, in `$XDG_CACHE_HOME/firemine/overgear/<slug>/` (by default `~/.cache/firemine/overgear/<slug>/`).
  Only the program, its tests, its documents and the final records are in the repository.
  - Enforced by: `overgear.paths.campaign_root`
- **Nothing is written outside the campaign, the repository or a build directory**, and every JSON state file is written whole or not at all.
  - Enforced by: `overgear.arms.run_arm`, `overgear.fsio.write_json`

## The arm

- **A fresh engine per arm, one configuration per arm.** One start, one engine, one set of workloads, one stop. An arm that has an `arm.json` is never
  run again or written over, but for the first run of a disturbed arm, which is put aside whole.
  - Enforced by: `overgear.arms.run_arm`, `overgear.arms.keep_disturbed`
- **The engine is started as the launcher would start it**: the adapter's `build_launch` for the registered model, with the matrix's row at the
  campaign's context. The arm's `options`, `extra_argv`, `env` and `config_patch` go on top. The row decides again when the arm starts.
  - Enforced by: `overgear.arms.run_arm`, `overgear.arms.check_arm`, `overgear.arms.patch_config`
- **An arm cannot change the model, the quantization, the context or the device, by the routes that are guarded.**
  - `config_patch` holds the arm's own engine section only, with the keys that its adapter reads. The start option `gpu` of `strata`, `strata-q4` and
    `strata-inkling` is refused.
  - Refused in `extra_argv`, `env` and the patch: what changes the model, its prompt, context, slots or device, where tensors go (`-ot`), or the
    target's K/V type (that is `config_patch` `kv_type`); a draft K/V flag on a target that is not `f16`; any `extra_argv` of a Strata engine; a
    variable that its adapter sets; and every variable that selects a device (HIP, ROCm, CUDA, Vulkan, Mesa's `MESA_VK_DEVICE_SELECT*`,
    `NODEVICE_SELECT`, the Vulkan loader's `VK_LOADER_*` selectors, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_ADD_DRIVER_FILES`).
  - Not guarded by name: a flag that is in no table (a new spelling, slots, `-ngl`, `--cpu-moe`). The device is guarded by its result too: the model
    must be on the card.
  - Enforced by: `overgear.arms.check_spec`, `overgear.arms.check_additions`, `overgear.arms.check_invariants`
- **Everything needed to repeat the arm is recorded** in `arm.json`: the command line, the environment, the binary's SHA-256, the times, the memory,
  the quiet sample, the invariants, the guard.
  - Enforced by: `overgear.arms.run_arm`
- **Greedy and sampled arms are different arms.** A greedy request sends `temperature` 0; a sampled one sends no sampling at all, so the engine
  applies the model card's settings, as for any program that names none. strata-nemochonk has none for its model: a sampled arm of it needs `sampling` in its
  `config_patch`, or it is greedy.
  - Enforced by: `overgear.workloads.SAMPLED_POLICY`, `overgear.arms.run_arm`
- **The engine's own timing is kept beside the client's**: prompt and decode rates, draft acceptance, Strata's window split and KFD pauses (the
  printed count is of two nodes, so the real pause is half; llama.cpp prints none). Unknown lines are ignored.
  - Enforced by: `overgear.logs.parse`

## The workloads

- **The prompts are frozen.** Every prompt file has its SHA-256 in `prompts/SHA256SUMS`, and the bodies of `cc` and `ccn` have theirs in the lab. A
  series or an arm is refused when one is missing or changed.
  - Enforced by: `overgear.workloads.verify_prompts`, `overgear.workloads.verify_frozen`, `overgear.workloads.plan_requests`
- **A warm-up request is never timed.** Before the timed requests of every workload but `w4` the arm sends `warmup` (1) untimed request. For `cc` and
  `ccn` it is the first body, so they time one body fewer.
  - Enforced by: `overgear.workloads.plan_requests`
- **Enough runs for a median.** `runs` 5 timed requests for `w1`, `w2`, `w5`; ten for `u2`, `u5`; `w4_runs` 3 for the long prompt (the first request
  reads it, the others reuse it); one for each body of `cc` after the warm-up.
  - Enforced by: `overgear.workloads.plan_requests`, `overgear.rules.DEFAULTS`
- **Exactness: llama.cpp answers depend on the request history; the probe compares the first six requests of fresh servers.** The same prompt asked
  twice in one session can be answered differently. So an arm with the probe `x3` sends `quick.txt`, `code.txt` and `italiano.txt` before anything
  else, each cold and then cached, greedy, with logprobs, never timed. `overgear exact` compares two arms token by token, floats with `==`. Compare
  only arms that run the same drafter: another one differs by rounding. A Strata arm given `x3` is refused: its answers differ run to run outside the
  reproducible mode.
  - Enforced by: `overgear.exact.compare`, `overgear.workloads.plan_requests`, `overgear.arms.check_spec`
- **The decode speed is the launcher's definition**: (tokens - 1) divided by the time from the first token to the last. A stream that ends without a
  finish reason is an error, not a number.
  - Enforced by: `overgear.arms.run_arm`
