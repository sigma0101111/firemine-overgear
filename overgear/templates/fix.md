# Code job {{id}}: make this source tree pass its checks (attempt {{attempt}})

You are a headless driver. Nobody answers questions while you work: read, decide, edit, build, and stop. Your session's directory is
the job directory, `{{job_dir}}`.

## The goal of the job

{{goal}}

## What went wrong

{{failure}}

{{port}}## Where you work

The source tree is `{{tree}}`. It is the {{family}} engine at a pinned commit with firemine's patches already applied, and it still holds
the changes of the earlier attempts: look at them with `{{diff}}` before you edit.{{bump}} Edit and write files only under that path; every other
path is read-only for you.

Files that are likely involved:

{{files}}

## Build and look at your work

- Build: `{{build}}` (the family's full build of the tree, tests included, as overgear builds it: it can take many minutes; when it fails, the last lines of its log are printed). Run it after each real edit and fix what it says.
- Look at your change: `{{diff}}`.

These are the only two commands you may run, each exactly as written: no `cd`, no `&&`, no other command in the same line. Do not run git, a compiler, a test or any other command yourself.
Everything you may read is in `{{job_dir}}`: the repository, `/opt/rocm` and the other jobs are refused, and a refusal costs a turn. A check's own script and the sources of its programs are in `{{job_dir}}/checks/<name>/`.

## What overgear checks after you stop

{{checks}}

{{bench}}## Rules

- Do not commit, do not stash, do not switch or reset anything in the tree.
- Upstream's `AGENTS.md` and `CLAUDE.md` are for what is proposed to that project. Nothing made here is sent there, so they are removed from the tree.
- Do not weaken, delete or skip a test to make a check pass. Do not edit files outside the tree. overgear refuses a change that removes or changes a line of a test that was there before this job (a case, a parity program, an `add_test` line){{judges}}: add a case or a program instead, and it refuses before it builds. A line that this job added, in this attempt or in an earlier one, is yours: change it, or take it out, when it is wrong.
- Fix the cause of the failure above; do not start the work over.

## How to finish

Write `{{done}}` (what you changed and why, in a few plain sentences).{{kernels}} Then stop. Do not start anything else.

If the failure above is the check's own and not your change's (its script or a tool it builds does not work here whatever the tree holds: a header or a library that is not found, a marker that the build does not have, a base side that printed nothing, so that the check fails on the unchanged tree too), do not edit the tree to get round it: write a line `CHECK-BROKEN: <why, with the lines of the log that show it>` in `{{done}}` and stop. overgear then ends the job as refused, with your words, and does not spend another session on it.
