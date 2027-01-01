# Pitfalls: the machine, its memory and the card

## A recursive grep over the lab wrecked two arms

- **Symptom.** A search over the 92 GB lab ran beside two Strata arms. Their table of embeddings is read from the same disk: that stage went from 3.5
  to 11.5 ms, and nothing in the engine's log said why.
- **Date.** 2026-12-05
- **Guard.** `overgear.gate.quiet` samples the CPU, the disks and the card before every arm, and labels a busy one `DISTURBED`
  (`overgear.series.run`). It cannot prevent the damage: no search of `~/.cache/firemine` or `models/` while a job runs, by you or by another agent.

## `pkill -f` killed the agent's own shell

- **Symptom.** `pkill -f <pattern>` and `pgrep -f <pattern>` match the whole command line, the agent's own command included: the shell died and the
  engine lived.
- **Date.** 2026-10 (first), and again 2026-12-05
- **Guard.** overgear stops only the process group that it recorded (`overgear.gate.Guard`, `overgear.jobs.submit`). To find an engine that was left:
  `ps -eo pid,pgid,args | grep "[l]lama-server"`, then `kill -TERM -<pgid>`.

## KFD pauses mistaken for noise or for the setting

- **Symptom.** A run is slower than its neighbours and the engine's timing shows nothing. Its log says
  `the graphics driver paused the GPU for N ms ...`: N is the sum of two counters, so the pause is N/2. Pauses fall at random and take 4 to 14 % of a
  short prefill. Dismissed as noise they hide a regression; blamed on the setting they invent one (`sw-kvdma` read +5.9 % with them and +0.9 %
  without).
- **Date.** 2026-11-10
- **Guard.** `overgear.logs.parse` counts them (`kfd_pauses`; `null` for llama.cpp means not measured), and a paused request is left out of every arm
  of the comparison (`overgear.seriesresult.paused`). When a run is slow, read `kfd_pauses` first, and drop no run by hand.

## Swap bursts at resident starts

- **Symptom.** Two of eight starts of an engine with 20 GiB of pinned RAM were stopped by the memory guard: the swap grew by 4,247 MiB within 5 s,
  with 6,971 MiB available.
- **Date.** 2026-12-05
- **Guard.** `overgear.gate.drop_model_cache` drops the page cache of the launch's files before every start, and `overgear.gate.Guard` again while it
  starts, when MemFree is under 4096 MiB. A start that was stopped is reported so, not repeated until it passes.

## The local model did not load again after a series

- **Symptom.** After a series the launcher's own model failed to load twice (`the swap in use grew by 2170 MiB since the start ...`) and loaded at the
  third try. During such a load the engine's own reads fill the page cache, MemFree falls to about 300 MiB, and with `vm.swappiness` 150 the kernel
  swaps the engine out instead of dropping the cache. The first guess, another model's file in the cache, was refuted at the next hand-off.
- **Date.** 2026-12-06
- **Guard.** `firemine.supervisor.Supervisor` drops the page cache of the engine's files while it starts, when MemFree is under 4096 MiB
  (`firemine.supervisor.DROP_BELOW_FREE_MIB`), and of every registered model before such a start; the cache of a file that no registered model owns
  stays. When a model does not load after a series, retry once, then read the `=== memory ...` lines of
  `~/.local/state/firemine/logs/<engine>-<model id>.log` before you explain it.

## `hipHostRegister` did not pin the memory

- **Symptom.** A table was registered with `hipHostRegister` to have it page-locked. `VmPin` in `/proc/<pid>/status` was 0: registered is not pinned,
  the experts were evicted, and Italian ran slower than before. `mlock` is limited to 8 MiB.
- **Date.** 2026-12-05
- **Guard.** Partial: the memory columns of `arm.json` show the effect (`overgear.gate.Guard`). A claim that memory is "pinned" or "resident" is read
  from `grep -E 'VmPin|VmLck|VmSwap|VmRSS' /proc/<engine pid>/status`, never assumed from a flag.

## A launcher restart changes the tunnel address

- **Symptom.** Restarting the launcher gives a quick tunnel a new address, and a saved link stops working.
- **Date.** 2026-12-05
- **Guard.** overgear never restarts the launcher: `overgear.launcher.reservation` needs no restart. A restart is a decision of its own, made as
  [agent-guide.md](../../../docs/agent-guide.md) section 3 says, and the new address is told to the user.

## An overgear that was killed with SIGKILL leaves its engine

- **Symptom.** `kill -9` cannot run any cleanup: the engine of the arm kept the card, and the resume stopped with `card not free after 300 s: ...`.
- **Date.** 2026-12-06
- **Guard.** The engine's process group and start time are recorded when it starts, and the next `series resume` or exploration stops that group when
  both still match (`overgear.gate.stop_leftover`, `overgear.explore.run`). Stop a job with SIGTERM, which unwinds it (`overgear.jobs.tracked`). An
  engine that no file names is found and stopped by hand ([Resume after a crash](../MODES.md#resume-after-a-crash)).

## The local model's own engine makes the memory look short

- **Symptom.** While the model that drives you holds the card, `intake` says `eligible, cannot run here: ... GiB of weights do not fit: ...` for an
  engine that runs the model well once the GPU is reserved.
- **Date.** 2026-12-06
- **Guard.** `overgear.phases.intake` warns (`WARNING the card is not free`), and `overgear.phases.baseline` and `overgear.phases.check_arms` count
  the launcher's engine's RAM back. Read the warning before you drop an engine.

## A CPU reference beside the launcher's model sends it into swap

- **Symptom.** The CPU steps of the numerics map 15 to 37 GB of weights. Beside a model of the launcher that holds 50 GiB of this 64 GB machine, they
  push that model into swap. Found in a review, before a real run.
- **Date.** 2026-12-07
- **Guard.** `overgear.numerics.placement` runs the CPU steps inside the GPU hold, with the launcher's model stopped, when the memory does not hold
  both; `overgear.numerics.memory_guard` watches them. Partial: it samples every 5 s, and a burst can be faster.

## The swap guard stopped arms that had memory to spare

- **Symptom.** A guard on the growth of the swap in use stopped three good arms, one with 49.2 GiB available: with zram and `vm.swappiness` 150 the
  kernel moves idle pages out without any pressure. A first limit on the pages that come back, 32 MiB/s, stopped three more at 35 to 43 MiB/s while
  they decoded at full speed.
- **Date.** 2026-12-08
- **Guard.** `overgear.gate.Guard` stops the engine when MemAvailable is below 3 GiB, or when pages come back at 256 MiB/s or more over 15 s while
  MemAvailable is below 6 GiB (`overgear.gate.swap_in_rate`). The numbers are calls, not measured on a machine that thrashes: read an arm stopped on
  `swap_in` with its `swap_in_mib` and `mem_available_min` before you raise one.

## The same step was started again after a power-off, and the cause was written down as known

- **Symptom.** The reference PC went off three times in two days with no message in the journal, twice 4 to 6 s after the card and the CPU went from
  idle to full load together. The same kind of step was started again each time, because nothing recorded that it had been under way. The cause was
  never proved.
- **Date.** 2026-12-20
- **Guard.** `overgear.powerlog` keeps a load log of every hold and every long step of the CPU, finds the stop at the next boot, and refuses that step
  until a person passes `--after-power-off` ([After the machine went off](../procedure/hours-and-machine.md#after-the-machine-went-off)). Never write
  a cause, "the power supply" say, as a finding.

## A faster read of the prompt made every token of the answer slower, through memory that nobody used any more

- **Symptom.** A patch copied experts through 192 MiB of ordinary memory lent to the card (`VK_EXT_external_memory_host`). The prompt was read three
  times as fast and the answer fell from 9 to 5-8 tok/s: the driver checks every page of lent memory at each submission, 10 to 30 ms a token. The
  engine printed nothing.
- **Date.** 2026-12-28
- **Guard.** `overgear.gate.threads_kernel_ms`: `kernel_ms` of each request is the time that the engine's threads spent in the kernel, and the clue
  `engine-counter` rises when it is over its bound. In a patch, take memory for a copy from the driver (a host-visible buffer).

## The first long prompt was slow, because memory of the card had gone to the RAM

- **Symptom.** The first long prompt after a start was read at a third of its later speed, with the clocks at the top, 125 W, and 2.5 GiB of the card
  free. 912 MiB of the engine's memory were in the PC's: the driver gives freed memory back a moment late, and a buffer made in that moment goes to
  the RAM and stays there.
- **Date.** 2026-12-29
- **Guard.** llama.cpp patch 0052 waits, looks where the buffer went and makes it again. `overgear.gate.engine_memory` reads the engine's own
  counters, and such an arm has no word (`overgear.seriesresult.off_card_arms`, the clue `off-card`). For an engine that is slow with an idle look
  (clocks up, watts down) ask that first. A test needs the long prompt first as well as last.

## A model was refused for what an idle desktop holds

- **Symptom.** After a boot the desktop held 1,058 MiB of the card, and a model that had fitted hours before was refused. A ROCm engine pushes the
  desktop's memory out; a Vulkan engine does not: its own buffer goes to the RAM, with no error.
- **Date.** 2026-12-29
- **Guard.** What others hold and do not use is moved first, and the arm is planned again on what is left (`overgear.arms._plan_with_room`,
  `firemine/cardroom.py`); `card_room` of `arm.json` says what was moved.

## A series ran on half of the processor, because its terminal had been left there

- **Symptom.** DeepSeek V4.1 Flash, with most of its experts in the RAM, wrote 4.2 tok/s with a start that had written 10.7. No program disturbed
  the arm and nothing was in the log: `Cpus_allowed_list` in `/proc/<pid>/status` of the engine said `8-15,24-31`. An arm keeps the programs of the
  desktop on that half. Taking the CPU set away at the end left their processes there, and the editor gave its half to each job that it started.
- **Date.** 2026-12-31
- **Guard.** `overgear.confine.give_back` gives a set of every processor before it takes the set away: only a set that changes moves the processes.
  `overgear.cli.main` takes the whole processor before any command. The series of 30 and 31 December that a terminal started may have run so, all
  their arms alike: their verdicts hold, and their tok/s are no figure of the model where the CPU computes.
