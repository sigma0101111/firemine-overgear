# A research night

A batch that goes after speed in an engine that is already installed: overgear finds the code jobs, a driver works on them, and series and numerics
say whether each change is worth keeping. This page is the way to make one by hand. Most nights need nobody: the daily service starts
[`overgear night`](../reference/night.md#overgear-night) between one and five, which runs the loops, adoptions and repairs that wait and leaves a page
for the user. It touches no batch that a person made.

1. **Find the jobs** (no GPU). Two sources:
   - **An engine's upstream**: `scripts/overgear scout <family>` tries each new commit on firemine's tree and writes `SCOUT.md`: what applies, what
     conflicts, what was left out and why, and the merges (a pin bump brings them: `scripts/overgear bump new <family>`,
     [Moving an engine's pin](bump.md)). It is also the answer to "what has upstream done since the pin?". Then
     `scripts/overgear scout make <sN> --model <id>` makes the jobs and the batch, at most 8 jobs unless `--max` says another.
   - **A model's profile**: after `profile-report`, `scripts/overgear families <slug>`, then `scripts/overgear families <slug> --make`.

   The scout reads merged commits only. A gain is often in a pull request that is still open: [Speed from the outside](upstream.md) has the way to
   those and to other engines.
2. **Say when.** The batch holds the GPU for hours: start it when the user says so. By default its driver is the brain; where the user's list has
   `claude` after it, a job that the brain fails three times goes there, at most twice a batch. A night with no Claude is made with `--driver local`
   on `scout make` and on `families <slug> --make`.
3. **Run it**, with `batch wait` in the background and nothing else on the machine. When the user wants the GPU, `batch pause <id>` gives it back
   within seconds, and `batch resume <id>` goes on. `config["overgear"]["window"]` keeps a batch to the hours of the night
   ([Give the GPU back](../MODES.md#give-the-gpu-back-pause-resume-and-the-window)).
4. **Read it in the morning** with `scripts/overgear batch show <id>`. A `screened` series was not run: one arm of the job was not faster. A variant
   that is faster, passes its numerics and is slower nowhere is a candidate, nothing more: it goes into the launcher by hand, with the user's yes, as
   a patch (`scripts/overgear code diff <id>`), with its record in [amd-rdna3.md](../../../docs/amd-rdna3.md).
5. **Learn it**: `scripts/overgear cookbook learn <slug>` of the profiled campaign, so that the next night does not try again what was slower
   ([The cookbook](cookbook.md)).

```bash
scripts/overgear scout strata-q4
scripts/overgear scout make <sN> --model <id>
scripts/overgear batch run <id>
scripts/overgear batch show <id>
scripts/overgear batch pause <id>
scripts/overgear batch resume <id>
```

To make the brain itself faster at this work, `scripts/overgear workload freeze` keeps its own requests as the workload `cc`, which measures drafters
and builds on them, and `config["overgear"]["brain_options"]` gives the options that a batch starts it with
([overgear workload](../reference/workloads.md#overgear-workload)).

A busy machine does not spoil a night in silence: an arm that met another program on the card or the CPU is `DISTURBED` and run again once, and its
verdict is "not evaluated" when that run is disturbed too.
