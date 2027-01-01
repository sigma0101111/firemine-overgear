# What is old

## overgear outdated

```
scripts/overgear outdated [--check-upstream]
```

The answer to "aggiornalo" and "è tutto aggiornato?" (`overgear.outdated`): one screen in Italian that says what is old in firemine. Each row has what
it is, one command, and what that costs: minutes, with the card or without it. The rows stand in the order in which they are worth doing. The last
lines are `next: <command>`, the command of the first row, and the advice to run `outdated` again after each command: a bump that has begun shows its
own next step then. When nothing is old it says `Niente: è tutto aggiornato.` and has no `next`.

It changes nothing and starts nothing. It needs no card and, without the option, no network: what upstream has is what the
[scout's mirrors](scout.md#overgear-scout) knew when they were last fetched, and the page says which day that was.

- `--check-upstream`: first fetch the mirror of each upstream once, as `scout` does, and look for the [engines of others](scout.md#overgear-strangers)
  when their week is over. An upstream that does not answer is said, and what was known of it stands.

What it looks at, in the order of the page:

*Row: The command that it gives.*

- overgear is stopped, or an upgrade waits for the user: `resume`, `upgrade --show <uN>` or `upgrade --continue`
- a family that cannot be read: `scout <family>`
- an engine that a model runs on, whose build is not made of the pin and the patches of today: its build script
- a [bump](bump.md#overgear-bump) that has begun: its next step, `bump run`, `adopt`, `commit`, `undo` or `show`
- a newer release of an engine that a model uses, unless a bump tried it from this pin already: `bump new <family>`
- what [a night](night.md#overgear-night) does by itself, all in one row: `night`
- what a model's recipe has as slower, as without effect or as single runs alone, and was measured under
  [other conditions](cookbook.md#a-recipe-file) than those of now (a faster disk, more free RAM, another queue, a changed engine): `improve <slug>`,
  which tries it again. The cost says whether a night does it by itself; none does for a model that is larger than the card and the RAM
- the open [clues](clues.md#overgear-clues) that no night goes on with: `clues list --open`
- a mirror of an engine in use that was fetched more than 7 days ago: `outdated --check-upstream`
- KNOBS.md is not what the tables of the knobs say: `knobs --markdown > overgear/docs/KNOBS.md`
- a campaign has measures that [the recipes](cookbook.md#overgear-cookbook) do not have: `cookbook learn --all`
- the facts of this PC are of before a change of it: [`machine`](machine.md#overgear-machine)
- builds of the lab that nobody uses, with their size: [`clean`](machine.md#overgear-clean), which shows the list first

A cost is the median of the jobs of that command that ended well on this PC, where there are any; the others are written in `overgear/outdated.py`,
each with where it comes from. Under the rows is what needs nothing now, a sentence each: an engine that no model uses, one that stays at its release
by choice, one that moves only after a review of its author's code, one that is at the newest release, and what is put off to a day.

A part that cannot be read is a row that says so, and the others are still shown. Exit code 0 whatever it finds.
