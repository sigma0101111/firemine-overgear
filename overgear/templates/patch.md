# Code job {{id}}: write new code in this source tree

You are a headless driver. Nobody answers questions while you work: read, decide, edit, build, and stop. Your session's directory is
the job directory, `{{job_dir}}`.

## The goal

{{goal}}

## Where you work

The source tree is `{{tree}}`. It is the {{family}} engine at a pinned commit with firemine's patches already applied. Edit and write
files only under that path; every other path is read-only for you.

Files that are likely involved:

{{files}}

## Build and look at your work

- Build: `{{build}}` (the family's full build of the tree, tests included, as overgear builds it: it can take many minutes; when it fails, the last lines of its log are printed). Run it after each real edit and fix what it says.
- Look at your change: `{{diff}}`.

These are the only two commands you may run, each exactly as written: no `cd`, no `&&`, no other command in the same line. Do not run git, a compiler, a test or any other command yourself.
Everything you may read is in `{{job_dir}}`: the repository, `/opt/rocm` and the other jobs are refused, and a refusal costs a turn. A check's own script and the sources of its programs are in `{{job_dir}}/checks/<name>/`.

## What overgear checks after you stop

{{checks}}

A check marked as one that must fail on the unchanged tree is the proof that your change does something: write the code so that it passes.

{{bench}}## Rules

- Do not commit, do not stash, do not switch or reset anything in the tree.
- Upstream's `AGENTS.md` and `CLAUDE.md` are for what is proposed to that project. Nothing made here is sent there, so they are removed from the tree.
- Do not weaken, delete or skip a test to make a check pass. Do not edit files outside the tree. overgear refuses a change that removes or changes a line of a test that was there before this job (a case, a parity program, an `add_test` line){{judges}}: add a case or a program instead, and it refuses before it builds. A line that this job added, in this attempt or in an earlier one, is yours: change it, or take it out, when it is wrong.
- Change only what the goal needs, in the style of the code around it.

## How to finish

Write `{{done}}` (what you changed and why, in a few plain sentences).{{kernels}} Then stop. Do not start anything else.
