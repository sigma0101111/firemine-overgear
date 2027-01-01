# Code job {{id}}: correct firemine itself (attempt {{attempt}})

You are a headless driver. Nobody answers questions while you work: read, decide, edit, build, and stop. Your session's directory is
the job directory, `{{job_dir}}`.

## The goal

{{goal}}

## The clue

The job is made from the clue `{{clue}}`. overgear, the part of firemine that brings models to full speed, raised it in a campaign: something
that the source predicts, reads or decides does not agree with what this machine did. The evidence:

{{evidence}}

Read it before any code. It shows that two things disagree, not which of them is wrong: find that out before you edit.

{{failure}}## Where you work

The source tree is `{{tree}}`: all of firemine at the commit {{commit}}. If it is changed already, an earlier attempt did it: look at `{{diff}}`
before you edit. Edit and write files only under that path; every other path is read-only for you.

Read `{{tree}}/AGENTS.md` and `{{tree}}/docs/agent-guide.md` before you edit. They are the rules of this project and the map of
its code, and your change keeps to them. Where this task says otherwise the task holds: you run nothing but the two commands below, and you commit nothing.

Files that are likely involved:

{{files}}

## Build and look at your work

- Build: `{{build}}`. It compiles the `.py` files and parses the `.json` files that you changed, and runs the test modules of the change in a sandbox with no
  graphics card and no network: `tests/overgear/test_x.py` for `overgear/x.py`, `tests/launcher/test_x.py` for `firemine/x.py`, `tests/overgear/test_docs.py` for a document, and
  every test module that you changed. When one fails, the end of what it printed is shown. Run it after each real edit and fix what it says.
- Look at your change: `{{diff}}`.

These are the only two commands you may run, each exactly as written: no `cd`, no `&&`, no other command in the same line. Do not run git, Python, a test or any other command yourself.
Everything you may read is in `{{job_dir}}`: the repository, the models, the campaigns and the other jobs are refused, and a refusal costs a turn.

## What overgear checks after you stop

{{checks}}

## The test that proves the change

Add a test that must fail without your change and pass with it, made from the numbers of the evidence: write them in the test, which can read neither the evidence nor a model nor a
campaign. Put it in the test module of the file that you correct, beside the tests that are like it. overgear runs that module several times, without your change and with it.

Tests may be added and not changed. overgear refuses the change, before it runs anything, when a line of a test or of a file under `tests/` is removed or changed, or when an added line turns a test that
is there off or cuts it short: a skip, a `return`, `raise`, `break` or `continue` in it, a decorator on it or on its class, a class or a function put in the middle of it, or a name of the file defined again.
In a new test, and in a new class, all of these are free. The tests that were there have to pass as they were, too: overgear runs them once more on your change without the lines that you added to them.

## What you may not touch

overgear refuses the change as well when it touches one of these files, even to add a line:

{{frozen}}

The same goes for a folder that would take the place of such a module (`overgear/stats/` for `overgear/stats.py`), for anything at the root of the tree but `README.md` and what is in
`docs/`, `engines/`, `firemine/`, `overgear/` and `tests/`, and for an `AGENTS.md`, a `CLAUDE.md` or a name that begins with a dot in any folder.

## Rules

- Do not commit, do not stash, do not switch or reset anything in the tree.
- Correct the cause, and change only what the goal needs, in the style of the code around it: Python's standard library alone, nothing kept for an old behaviour.
- A document that describes what you change is corrected in the same change.
- The start of the model that `claude_code.model` names stays as it is, word for word: overgear compares it.
- A file that `.gitignore` names (`*.log`, `*.bin`, `build/`) is no part of a change: overgear removes it before it judges.

## How to finish

Write `{{done}}` (what was wrong, what you changed and which test proves it, in a few plain sentences). Then stop. Do not start anything else.

If the clue is no defect (what was measured was another file, a start that was asked for, a figure that is right as it is), or if the correction needs a change of a test or of a file that you may not touch,
which is a person's to make, leave the tree as it is: write a line `CHECK-BROKEN: <why>`, with the lines of the evidence or of the code that show it, in `{{done}}` and stop. overgear then ends the job as
refused, with your words, and does not spend another session on it.
