# An engine that does not start

An update of the system (Python, ROCm, Mesa) can take a part from under an engine that nobody touched. The launcher names the engine and the part and
does not start it. `mend` makes the part again beside the old one, so nothing is lost when it fails
([overgear mend](../reference/mend.md#overgear-mend)).

**When you see it.** `Il motore <whose> non parte dopo l'aggiornamento: <what is missing>.` or `Il motore <whose> non è installato.`: when the launcher
starts, as the answer to a start, or as the reason why a series, a batch or an `improve` ended.

1. Tell the user the sentence, and that the repair takes minutes, needs the network and leaves the other models usable. It needs no yes of theirs.
2. Start it. Without a name it mends every engine that a registered model starts on:

```bash
scripts/overgear mend
scripts/overgear mend strata-nemochonk
```

3. Tell the user the last line and end: the job waits by itself for whatever uses the engine or the card, and a notice on the desktop tells them the
   end. How it goes is in `<lab root>/mend/MEND.json` (`says`). To wait for it in your own shell run it with `--here`.
4. When it says `Il motore <whose> è di nuovo a posto.`, go on with what had stopped: `series resume <slug> <sid>`, `batch run <id>`,
   `improve <slug>`, or `engines <slug>` for an engine that was not there.

An arm on a variant (`della variante <id>`) is no engine of the launcher: build that variant again.

**While it waits.** Each sentence begins with `Il motore <whose> aspetta:`.

- `il modello acceso ne usa una parte, e lo sistemo appena lo fermi`: only they can say when. Do not stop their model.
- `la scheda video sta lavorando ...` or `overgear sta misurando ...`: nothing to do.
- `Il limite di 2500 MHz della scheda video, ... non è attivo ...`: the user restarts the PC
  ([After the machine went off](hours-and-machine.md#after-the-machine-went-off)).

**If it fails.** `Non sono riuscito a sistemare il motore <whose>: <the cause>. ...` is the user's sentence. It also says what still works, and that the
system of before the update is in the boot menu, under «Snapshots».

- `non riesco a scaricare i pacchetti, controlla la connessione`: the same command when the network is back.
- `il disco è pieno`: show the user what can go ([overgear clean](../reference/machine.md#overgear-clean)), then the same command.
- `manca <package> del sistema (sudo pacman -S <package>)`: the user runs the command in the brackets, which asks for their password; then `mend` again.
- `la costruzione non è riuscita, i dettagli sono in <log>`: read the end of the log. `there is no checkout: run the script with no option` is the
  environment of an engine that was never built here (strata-nemochonk uses strata-q4's): run `scripts/build-strata-q4.sh`.
  `the pin <commit> is not a reviewed one` is code that nobody here has read: it is not built. An error of the compiler after an update is upstream's
  to cure: look for a newer commit ([Moving an engine's pin](bump.md)); until then the user can go back to the snapshot.
- `il PC si è spento mentre lavorava: ...`: [After the machine went off](hours-and-machine.md#after-the-machine-went-off); then, with the user's word,
  `scripts/overgear --after-power-off mend`.
- `... per dodici ore: ...`: what the sentence names was in the way all that time. Do what it says, then `mend` again.

`overgear: una riparazione è già in corso: ...` is another repair that waits or works: let it end.
