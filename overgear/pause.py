"""`pause` and `resume`: one stop and one go-on for whatever of overgear runs, with nothing to name. The user's page starts them (`Ferma`, `Continua`) and shows the last line that they print, so what they say
is Italian.

`pause` stops each work in the way of its kind:

- an **upgrade** comes before all the others, and is asked as `upgrade --pause` asks it: its runner ends what works for it by its kind. That is never one of the works, or it would be started twice. The upgrades that wait
  for their turn are stopped first, because the one that works lets it go. One whose runner is gone is stopped too; one that waits with no job of its own is left alone, and stands on the list of what was stopped
  (`_Press.keep_those_that_wait`), or the timer would try it at two in the night (`overgear.again`);
- the **night** that works alone (`overgear.night`) comes after the upgrades and before the others: it is asked by `night.stop`, stops its own child by its kind and is one work, with nothing of its children beside it;
- a **batch** is asked (`batch.pause`) and not signalled: an attempt that a signal cuts counts against its driver. A `bump-run` or a `bump-repair` runs its batch in its own process and ends by itself once
  the batch is paused, so it is not signalled either while a batch that no job of its own runs holds the lab;
- what **adopts** (`adopts`: the start of a model, a recipe and a commit, the build of an engine) is finished and never cut, the command of an upgrade and one that somebody typed too: the pause says so and waits for it
  with no limit. The other works are stopped meanwhile, because it may wait for the card itself;
- every other **job** gets SIGTERM, which unwinds it (`jobs.sigterm_unwinds`): its engine is stopped, the card and the lock are let go. The repair of an engine (`overgear.mend`) is one of these, although it holds the lab
  with words of its own: nothing of the engine has changed before its end.

What is about to stop is written in `<lab>/PAUSED.json` (`jobs.paused`) before the first signal. A press dies with the launcher that started it, whose unit stops the whole control group, and the jobs do not, each
is in a scope of its own: so a second press finishes the work of the first, and joins what it finds with what is written there. The pause looks again until nothing runs: a job that began meanwhile is stopped
too. A work that does not end is stopped with its scope, and then said.

`resume` starts every work again with the same words: a job of any kind that is submitted again goes on from its files, or repeats only the step that was cut. Two are not only that: a series that had begun is
resumed and not run, and the pause of a batch is lifted first. An upgrade goes on as with `upgrade --resume`, and only one that is still paused: he may have answered it or left it since (`forget`). The lab runs one batch at a time, that of a bump too: while one has it, or is about to, no other batch and no bump is started. What it started is
taken out of PAUSED.json; what could not start, or is still on its way to the end, stays there with its reason said; and the file goes with the last one. What is left has `resumed`, the time of the press, which the next pause takes out: a work whose
folder is gone never starts, and must not keep the nights out for good. Last it does what the timer does (`again.go_on`): an upgrade that a restart cut goes on
too, which no pause had stopped."""

from __future__ import annotations

import contextlib
import fcntl
import glob
import os
import signal
import time

from firemine import config as firemine_config
from overgear import batch, cli, confine, find, fsio, gate, jobs, launcher, mend, paths, powerlog
from overgear.campaign import ADOPTING_FILE, ENV_JOB, Campaign, CampaignError, refuse_under_executor

LOCK_FILE = "PAUSE.lock"
# Between two looks at what runs.
POLL_S = 1.0
# How long a work may take to end once it was asked to; then its scope is stopped, and it has this long before the pause says that it did not end. An upgrade has more, `upgrade.STOP_S` and `SCOPE_S`: a command of it
# may take the whole of `upgrade.STOP_S` to stop its engine, and only then does its runner end.
STOP_S = 90.0
SCOPE_S = 30.0
# The jobs that run a batch in their own process.
RUN_A_BATCH = ("bump-run", "bump-repair")
# Why a work is not taken up yet: the pause that asked it to end was killed, or gave up, before it saw the end.
STILL_STOPS = "si sta ancora fermando"


class PauseError(ValueError):
    """What the user reads of a press that did nothing, or not all of it."""

    italian = property(str)  # `cli.guarded`


ERRORS = tuple(dict.fromkeys((PauseError, *batch.ERRORS, *jobs.ERRORS, OSError)))


@contextlib.contextmanager
def only_one():
    """Hold `<lab>/PAUSE.lock` for the body of the `with`: a press that stops and one that starts the same works would undo each other. PauseError when another process holds it; the system lets it go when the
    process ends, a kill included."""
    os.makedirs(paths.lab_root(), exist_ok=True)
    with open(os.path.join(paths.lab_root(), LOCK_FILE), "a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PauseError("overgear si sta già fermando o riprendendo") from None
        yield


def _write(record: dict) -> None:
    """Write PAUSED.json; with nothing left in it the file goes."""
    if record["works"] or record["batches"] or record["upgrades"]:
        fsio.write_json(jobs.paused_file(), record)
    else:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(jobs.paused_file())


def forget(upgrade_id: str) -> None:
    """Take an upgrade out of PAUSED.json: he has answered it, or went on with it alone. When only upgrades that wait are left there, nothing is stopped any more, and the file goes. The caller holds `only_one`."""
    record = jobs.paused()
    if upgrade_id in record["upgrades"]:
        record["upgrades"].remove(upgrade_id)
        if not (record["works"] or record["batches"] or set(record["upgrades"]) - set(_waiting())):
            record["upgrades"] = []
        _write(record)


# ------------------------------------------------------------------ what runs

def _running(within: str = "") -> list[dict]:
    """The jobs that run now (of the dossiers whose folder, from the campaign root, begins with `within`), each its file with its `path` and its `dossier` (a folder from the campaign root), in the order in which they began. A file that says `running` proves nothing: the process must be the
    one that was started (`jobs.current`), in this boot. The job that this process is, if it is one, is not among them."""
    own, boot, found = os.environ.get(ENV_JOB), powerlog.boot_id(), []
    for path in paths.job_files():
        if own and path == os.path.abspath(own) or not path.startswith(os.path.join(paths.campaign_root(), within)):
            continue
        try:
            job = jobs.current(path)
            if job["state"] == "running" and job["boot_id"] == boot:
                found.append({**job, **jobs.work_of(path, job), "path": path})
        except (OSError, ValueError, KeyError, TypeError, AttributeError):  # not the file of a job
            continue
    return sorted(found, key=lambda job: job["pid_start"])


def _holder() -> str | None:
    """What the process that holds the lab wrote in its lock: the id of a batch, or the words of an adoption. None when nobody holds it."""
    try:
        return batch._holder()
    except FileNotFoundError:  # there has never been a batch
        return None


def adopts(argv: list) -> bool:
    """Whether a command of overgear installs a model or an engine, or takes an engine back. It is finished and never cut: half an installation costs more than some minutes."""
    return argv[:1] == ["adopt"] or argv[:1] == ["bump"] and argv[1:2] in (["adopt"], ["commit"], ["undo"]) or argv[:2] == ["arch", "land"]


def _installs(child: dict | None) -> bool:
    """Whether what works for an upgrade (`child` of its record) adopts, and lives."""
    return bool(child) and adopts(child["argv"]) and jobs._running({"pid": child["pgid"], "pid_start": child["start_ticks"]})


def _a_campaign_adopts() -> bool:
    """Whether a process adopts for a campaign (`Campaign._adopting`), be it a job, the child of an upgrade or a command that somebody typed."""
    root = paths.campaign_root()
    for path in glob.glob(os.path.join(glob.escape(root), "*", ADOPTING_FILE)):
        with contextlib.suppress(CampaignError):
            if Campaign.open(root, os.path.relpath(path, root).split(os.sep)[0])._adopting():
                return True
    return False


def _upgrade(upgrade_id: str) -> dict | None:
    """The record of an upgrade, None when there is none that can be read: he may have thrown its folder away."""
    from overgear import upgrade  # here, as below: upgrade imports this module

    with contextlib.suppress(upgrade.UpgradeError):
        return upgrade.Upgrade.open(upgrade_id).read()
    return None


def _waiting() -> list[str]:
    """The ids of the upgrades that wait for something, as their records say."""
    from overgear import upgrade

    return [name for name in (made.state["slug"] for made in upgrade._every()) if (_upgrade(name) or {"state": None})["state"] == "waits"]


# ------------------------------------------------------------------ pause

class _Press:
    """One press of `pause`: what it wrote down, and what it asked to end."""

    def __init__(self, config: dict, note):
        self.config, self.note = config, note
        self.record = jobs.paused()
        self.goes_on = self.record.pop("resumed", None) is not None  # whether he pressed `Continua` since what is written there was stopped
        self.works: dict = {}  # the path of a job's file -> the job as the record names it
        self.upgrades: set = set()  # the ids of the upgrades that it wrote down
        self.asked: dict = {}  # the path of a job's file, or the id of a batch or of an upgrade -> when it was asked to end
        self.scopes: set = set()  # the jobs whose scope was stopped
        self.installs = False  # whether something that adopts was seen

    def look(self) -> bool:
        """Write down and ask to end what runs and was not asked yet; False when nothing runs any more."""
        goes, installs = self._upgrades()
        if goes and not installs:
            return True  # what works for it would be taken for a work
        self._night()
        began = time.monotonic()
        running = _running()
        if time.monotonic() - began >= jobs.LOST_GRACE_S:  # it waited for a job that is gone (`jobs.current`): what began meanwhile is not in it, nor the job of a batch that has the lab by now
            running = _running()
        holder = _holder()
        batch_id = holder if holder and batch._BATCH_ID.fullmatch(holder) else None
        # A batch lets the lab go before its process ends: the job that closes is known by the record then, and is no other work.
        batches = [batch_id] * bool(batch_id) + [held["id"] for held in self.record["batches"] if held["own"]]
        folders = [os.path.relpath(os.path.join(batch.batch_root(), found), paths.campaign_root()) for found in batches]
        own = [job for job in running if job["dossier"] in folders]
        works = [job for job in running if job not in own and not adopts(job["argv"]) and job["argv"][0] != "upgrade-run"]  # an upgrade that has begun since is for the next look
        holds = bool(batch_id) and any(job["dossier"] == folders[0] for job in own)  # whether a job of its own runs the batch that has the lab
        self._write_down(works, {"id": batch_id, "own": holds} if batch_id else None)
        if batch_id and batch_id not in self.asked:
            self.asked[batch_id] = time.monotonic()
            with contextlib.suppress(batch.BatchError):  # it is done, and lets the lab go by itself
                batch.pause(batch_id)
        for job in own + works:
            if job["path"] in self.asked:
                continue
            self.asked[job["path"]] = time.monotonic()
            if job in own or (batch_id and not holds and job["argv"][0] in RUN_A_BATCH):
                continue  # its batch was asked
            with contextlib.suppress(ProcessLookupError):
                os.killpg(job["pgid"], signal.SIGTERM)
        repairs = bool(holder) and holder.startswith(mend.HOLDER) and any(job["argv"][0] == "mend" for job in works)  # it was asked; one that somebody typed is no job, and is waited for
        installs = bool(installs or any(adopts(job["argv"]) for job in running) or (holder and not batch_id and not repairs) or _a_campaign_adopts())
        if installs:
            self._say_that_it_installs()
        self._late({job["path"]: job for job in own + works}, batch_id, installs)
        return bool(running or holder or installs)

    def _night(self) -> None:
        """Write down the night that works alone, and return when it has ended: what works for it are its own children, which it stops by their kind, and none of the works."""
        from overgear import night  # here: night imports this module

        nights = [job for job in _running() if job["argv"][0] == "night-run"]
        if nights:
            self._write_down(nights, None)
            self.asked.update({job["path"]: time.monotonic() for job in nights})
            night.stop(None, self.note)

    def _say_that_it_installs(self) -> None:
        if not self.installs:
            self.installs = True
            self.note("overgear finisce l'installazione in corso, poi si ferma.")

    def _upgrades(self) -> tuple[bool, bool]:
        """Write down and ask to end each upgrade that goes: one that is `running`, with a runner or without, and one whose job lives. (Whether one still goes; whether all of them were asked and are installing, which is no
        job, so that the works can be looked at.) PauseError for one that does not end."""
        from overgear import upgrade, upgradereport

        alive, docs = {os.path.basename(job["dossier"]): job for job in _running() if job["argv"][0] == "upgrade-run"}, {}
        for name in [made.state["slug"] for made in upgrade._every()]:
            doc = _upgrade(name)
            if doc and (doc["state"] == "running" or name in alive):
                docs[name] = doc
        working, waiting = ([name for name in docs if docs[name]["state"] == state] for state in ("running", "waits"))
        new = [name for name in working + waiting if name not in self.upgrades]  # they are taken up again in this order: the one that works has the turn first
        if new:
            self.upgrades.update(new)
            self.record.update(upgrades=new + [name for name in self.record["upgrades"] if name not in new], at=jobs._now())
            _write(self.record)
        installs = [name for name in docs if _installs(docs[name]["child"])]
        if installs:
            self._say_that_it_installs()

        def stuck(name: str) -> PauseError:
            return PauseError("%s non si è fermato: premi di nuovo Ferma" % upgradereport.title(docs[name]))

        for name in waiting or docs:
            # Asked again when its runner ended before it saw the pause. With no runner this call stops what is left: an installation is over by then, or the works would go on as long as it takes.
            if name in working + waiting and (name not in self.asked if name in alive else name not in installs):
                try:
                    upgrade.pause(name, self.config, note=lambda says: None)
                except upgrade.UpgradeError:  # it came to a question, or to its end, this moment
                    pass
                except gate.GateError:  # what worked for it is there after a SIGKILL too
                    raise stuck(name) from None
            self.asked.setdefault(name, time.monotonic())
        now = time.monotonic()
        for name in [name for name in docs if name in self.asked]:
            if name in installs:
                self.asked[name] = now  # its time begins with the end of that
            elif now - self.asked[name] > upgrade.STOP_S + 2 * SCOPE_S:
                raise stuck(name)
            elif now - self.asked[name] > upgrade.STOP_S + SCOPE_S and name in alive and name not in self.scopes:
                self.scopes.add(name)
                jobs._stop_scope(alive[name])
        return bool(docs), bool(docs) and all(name in installs and name in self.asked for name in docs)

    def _write_down(self, works: list, held: dict | None) -> None:
        """Join what is new with the record, before anything of it is asked to end."""
        new = {job["path"]: {"dossier": job["dossier"], "argv": job["argv"]} for job in works if job["path"] not in self.works}
        asked = held is None or held["id"] in self.asked
        if not new and asked:
            return
        self.works.update(new)
        for work in new.values():
            if work not in self.record["works"]:
                self.record["works"].append(work)
        if not asked:
            self.record["batches"] = [other for other in self.record["batches"] if other["id"] != held["id"]] + [held]
        self.record["at"] = jobs._now()
        _write(self.record)

    def _late(self, left: dict, batch_id: str | None, installs: bool) -> None:
        """Stop the scope of each job that was asked `STOP_S` ago and still runs; PauseError `SCOPE_S` later. While something is being installed there is no error, only the wait."""
        now, stuck = time.monotonic(), []
        for name, since in self.asked.items():
            if name not in left and name != batch_id:
                continue
            if name in left and now - since > STOP_S and name not in self.scopes:
                self.scopes.add(name)
                jobs._stop_scope(left[name])
            if now - since > STOP_S + SCOPE_S:
                stuck.append(os.path.basename(left[name]["dossier"]) if name in left else name)
        if stuck and not installs:
            raise PauseError("%s non si è fermato in due minuti: premi di nuovo Ferma" % ", ".join(dict.fromkeys(stuck)))

    def forget_the_finished(self) -> None:
        """Take out of the record the works that ended by themselves, with 0, before their signal came: the same words would begin them anew. And the upgrades that came to a question or to their end before they stopped."""
        done = [work for path, work in self.works.items() if jobs._read(path)["state"] == "done"]
        ended = [name for name in self.upgrades if (_upgrade(name) or {"state": None})["state"] not in ("paused", "waits")]
        if done or ended:
            self.record["works"] = [work for work in self.record["works"] if work not in done]
            self.record["upgrades"] = [name for name in self.record["upgrades"] if name not in ended]
            _write(self.record)

    def keep_those_that_wait(self) -> None:
        """Put the upgrades that wait on the list of what was stopped, when there is one: he reads that overgear is stopped, so `upgrade --continue` does not try them. `resume` only takes them off."""
        waits = [name for name in _waiting() if name not in self.record["upgrades"]]
        if waits and (self.record["works"] or self.record["batches"] or self.record["upgrades"]):
            self.record["upgrades"] += waits
            _write(self.record)


def pause(config: dict, note) -> int:
    """Stop whatever of overgear runs and give the card back; 0 once nothing runs. `config` is the launcher's configuration (`firemine.config.load`), `note` gets each sentence.

    What was stopped is in PAUSED.json, for `resume`. PauseError, in Italian: another press runs, a work did not end, or overgear still holds the card with nothing of its own left to stop, which is a command that
    somebody started by hand."""
    with only_one():
        press = _Press(config, note)
        if press.goes_on:  # stopped again: what is left there starts no more by itself
            press.record["at"] = jobs._now()
            _write(press.record)
        while press.look():
            time.sleep(POLL_S)
        confine.give_back()
        press.forget_the_finished()
        press.keep_those_that_wait()
        held = launcher.gpu_reservation(launcher.launcher_url(config), config.get("api_key"))
        if held and held.get("by") == "overgear":
            raise PauseError("la scheda video è ancora usata da un comando avviato a mano (%s): fermalo nella finestra da cui è partito" % held.get("reason"))
        note("overgear è fermo: la scheda video è libera." if press.asked or press.installs else "Nessun lavoro di overgear è in corso.")
        return 0


# ------------------------------------------------------------------ resume

def _runs_a_batch(argv: list) -> bool:
    return argv[0] in RUN_A_BATCH or argv[:2] == ["batch", "run"]


def _in_the_lab(begun: list) -> str | None:
    """Who has the lab, which runs one batch at a time: what its holder wrote in the lock, else the first of `begun`, the batches and the bumps whose job was started and may not hold it yet. None when nobody
    has it."""
    return _holder() or next(iter(begun), None)


def _refuse_a_second(holder: str | None, begun: list) -> None:
    """PauseError, for what runs a batch, while `holder` has the lab (`_in_the_lab`). One that is no batch and not of `begun` is an adoption, whose words are English."""
    if holder and (holder in begun or batch._BATCH_ID.fullmatch(holder)):
        raise PauseError("è in corso un altro lavoro sui motori (%s)" % holder)
    if holder:
        raise PauseError("è in corso l'installazione di un motore: riprova quando è finita")


def _batch_again(entry: dict, begun: list) -> int:
    """Lift the pause of a batch of PAUSED.json and, when a job of its own ran it, start it again; how many jobs were started. A batch that is done, or that goes on already, needs no job."""
    holder = _in_the_lab(begun)
    if holder == entry["id"] and os.path.exists(os.path.join(batch.batch_root(), holder, batch.PAUSE_FILE)):
        raise PauseError(STILL_STOPS)
    if entry["own"] and holder != entry["id"] and batch.Batch.open(entry["id"]).read()["state"] != "done":
        _refuse_a_second(holder, begun)
        batch.resume(entry["id"])
        begun.append(entry["id"])
        return 1
    batch.lift(entry["id"])
    return 0


def _work_again(work: dict, running: list, begun: list) -> int:
    """Submit a work of PAUSED.json in its dossier; how many jobs were started, none when it runs already. `running` is what ran before this press started anything: works that were stopped side by side go on
    side by side."""
    folder, argv = os.path.join(paths.campaign_root(), work["dossier"]), work["argv"]
    if argv[:2] == ["series", "run"] and os.path.exists(os.path.join(paths.campaign_root(), argv[2], "series", argv[3], "progress.json")):
        argv = ["series", "resume", *argv[2:]]  # `run` refuses a series that has begun
    beside = [job for job in running if job["dossier"] == work["dossier"]]
    if any(jobs._paused(job["path"], job) for job in beside):  # taken for a work that goes on, it would be off the list when it ends
        raise PauseError(STILL_STOPS)
    if any(job["argv"] in (argv, work["argv"]) for job in beside):
        return 0
    if beside:
        raise PauseError("un altro suo lavoro è in corso (%s)" % beside[0]["id"])
    if not os.path.isdir(folder):
        raise PauseError("la sua cartella non c'è più")
    if _runs_a_batch(argv):
        _refuse_a_second(_in_the_lab(begun), begun)
    # A campaign lists its jobs, and `next` asks it which one runs. Any other dossier is its folder and a journal, which is what a find is.
    is_campaign = os.path.exists(os.path.join(folder, "stato.json"))
    jobs.submit(Campaign.open(*os.path.split(folder)) if is_campaign else find.Find(folder, os.path.basename(folder)), argv)
    if _runs_a_batch(argv):
        begun.append(os.path.basename(folder))
    return 1


def _upgrade_again(upgrade_id: str) -> int:
    """Go on with an upgrade of PAUSED.json, as `upgrade --resume` does; how many jobs were started, none for one that is not paused any more. PauseError for one whose runner has not seen the pause yet."""
    from overgear import upgrade

    doc = _upgrade(upgrade_id)
    if not doc or not (doc["state"] == "paused" or doc["state"] in ("running", "waits") and os.path.exists(os.path.join(upgrade.upgrades_root(), upgrade_id, upgrade.PAUSE_FILE))):
        return 0
    try:
        upgrade.resume(upgrade_id)
    except upgrade.UpgradeError:  # a process has it
        raise PauseError(STILL_STOPS) from None
    return 1


def resume(config: dict, note) -> int:
    """Take up again what `pause` stopped, and then what a restart cut (`again.go_on`); 0 when everything that PAUSED.json names goes on, or there was nothing. `config` and `note` are as for `pause`. PauseError, in
    Italian, names what did not start and why, after the count of what did."""
    with only_one():
        from overgear import upgrade, upgradereport
        from overgear.again import go_on

        record, running = jobs.paused(), _running()
        record["resumed"] = jobs._now()
        _write(record)
        begun = [os.path.basename(job["dossier"]) for job in running if _runs_a_batch(job["argv"])]  # also what an earlier press started, maybe a second ago
        started, failed = 0, []
        for kind, again, name in (("batches", lambda entry: _batch_again(entry, begun), lambda entry: entry["id"]), ("works", lambda work: _work_again(work, running, begun), lambda work: os.path.basename(work["dossier"])),
                                  ("upgrades", _upgrade_again, lambda upgrade_id: upgradereport.title(_upgrade(upgrade_id)))):  # the last: an upgrade waits for a lab that is busy, a batch would not start
            for entry in list(record[kind]):
                try:
                    started += again(entry)
                except ERRORS as error:
                    why = error if isinstance(error, PauseError) else "errore del programma (%s)" % error
                    failed.append("%s non è ripartito: %s" % (name(entry), why))
                    continue
                record[kind].remove(entry)
                _write(record)
        more = go_on(config, note)
        if started:
            note("overgear riprende: %s." % ("1 lavoro" if started == 1 else "%d lavori" % started))
        if failed:
            raise PauseError("; ".join(dict.fromkeys(failed)))
        if not started and not more:
            note("Non c'è niente da riprendere.")
        return 0


# ------------------------------------------------------------------ commands

def _command(run, name: str):
    def command(args) -> int:
        refuse_under_executor(name)  # the first line: stopping and starting everything at once is the user's
        return run(firemine_config.load(), lambda text: print(text, flush=True))

    return cli.guarded(command, ERRORS)


def register(subparsers) -> None:
    cli.add_command(subparsers, "pause", "stop whatever of overgear runs, and give the GPU back", _command(pause, "pause"))
    cli.add_command(subparsers, "resume", "take up again what `pause` stopped", _command(resume, "resume"))
