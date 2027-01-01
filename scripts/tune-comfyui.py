#!/usr/bin/env python3
"""Tune the PyTorch TunableOp tables of the ComfyUI families whose switch is on, through the running launcher.

    scripts/tune-comfyui.py [--config FILE] [--model ID [--sizes 1024x1024,1344x768] [--frames 121,241]]

The launcher runs a family whose switch is on (config comfyui.tunableop: Qwen-Image-2.1 by default) with TunableOp
frozen (docs/multi-engine.md "Image and video"): the table <state>/comfyui/tunableop/<family>-<gfx>-torch-<version>-0.csv
gives the GEMM shapes it lists their tuned kernels and every other shape PyTorch's default one, so no job waits for
tuning. The table is named by what PyTorch validates it against (engines/comfyui.py ComfyuiAdapter.table: the GPU's
architecture, read here from the launcher's GET /api/hardware, and the venv's PyTorch), so after an upgrade of
PyTorch (and with it of its bundled ROCm libraries) the launcher finds no table, warns, and runs the family without
TunableOp until this command tunes a new one; the old table stays as it was. For each family it writes
the family's name, its own process id and start time to the flag file <state>/comfyui/tunableop/tuning, stops the
engine so the family's next start tunes, makes one job without reference images per size and stops the engine
again, which ends the tuning start; then it removes the flag, also on SIGTERM and SIGHUP. A flag left behind
(SIGKILL, a power loss) is ignored once its process is gone, and the next start removes it. PyTorch (2.14.1,
Tunable.cpp) appends each shape to the table as soon as it has tuned it, so an interrupted run keeps the shapes it
tuned, and a later run adds to them. A table whose validator lines do not match this PyTorch and GPU (PyTorch would
reject all of it, new rows included) is first moved aside to <table>.rejected-<date>. Each new size spends minutes
tuning; a tuning start caps the time per candidate kernel (engines/comfyui.py TUNING_CAP). A picture family makes a
picture at each of its sizes; a clip family one clip at its default size and length (the DiT's GEMM shapes follow the
token count, so 704x1280 shares 1280x704's), or at --sizes x --frames. Without --model it tunes the first registered
model of each family whose switch is on, one after the other; --model tunes that model's family even with its switch
off (the table is then not used until the switch is on); --sizes and --frames need --model. A job that would wait for
its user (ComfyUI does not start) is taken out of the queue, as with Ctrl-C, and the command ends with the reason
(exit code 1). When the card does not answer (the launcher's engine is `stuck`) it ends with the launcher's sentence,
exit code 1: only a restart of the PC helps.
Standard library only; the launcher must be running (`firemine serve`).
"""
from __future__ import annotations

import argparse
import contextlib
import os
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from firemine import config as config_module, hardware, media, mediajobs  # noqa: E402
from firemine.cli import CliError, call  # noqa: E402
from firemine.engines.comfyui import TUNING_FLAG, ComfyuiAdapter, table_validators, tuning_flag_text  # noqa: E402
from firemine.supervisor import CARD_STUCK  # noqa: E402

PROMPT = "a quiet harbour town at dawn, boats on calm water, photograph"
CANCEL_S = 15.0  # how long a cancel is repeated while the launcher does not answer: a restart takes some seconds
ANSWER_S = 5.0  # and how long each cancel waits for its answer: a launcher that hangs takes the connection and says nothing
# a job's limit while it tunes: a picture size tuned in 4.5 to 8 minutes; an LTX-2.5 clip at 1280x704x121 meets the
# DiT's 20 GEMM shapes of both passes (about 400 s of tuning at the cap, squad 1's microbenchmark of 2026-12-22) plus
# the text encoder's, the upscaler's and the decoder's
JOB_TIMEOUT = {"image": 1800, "video": 3600}


def flag_file(config: dict) -> str:
    return os.path.join(config["state_dir"], "comfyui", "tunableop", TUNING_FLAG)


def lower_flag(config: dict) -> None:
    """ComfyUI's next start does not tune."""
    with contextlib.suppress(FileNotFoundError):
        os.remove(flag_file(config))


def take_out(config: dict, job_id: str) -> bool:
    """Take the job out of the launcher's queue; False when it is still there. A launcher that does not answer may be restarting, and it brings its queue back: it is
    asked again each second, for CANCEL_S or until a second Ctrl-C. The flag goes first, or the engine that it starts for the queue's next job would tune."""
    end = None
    with contextlib.suppress(KeyboardInterrupt, SystemExit):
        while end is None or time.time() < end:
            try:
                call(config, "POST", "/api/media/jobs/cancel", {"id": job_id}, timeout=ANSWER_S)
                return True
            except CliError as error:
                if str(error).endswith("(not_found)"):  # it has left the queue by itself
                    return True
            if end is None:
                end = time.time() + CANCEL_S
                lower_flag(config)
            time.sleep(1)
    return False


def wait_job(config: dict, job_id: str, timeout: float = 1800) -> dict:
    """Job `job_id` once it has finished, followed by its id. The launcher's queue may run other jobs first, or wait for the GPU for hours: what keeps the job
    from starting is printed, and `timeout` counts only from its start. One that takes longer, one that waits until its user resumes the queue (`paused.owner`: ComfyUI does
    not start), Ctrl-C, SIGTERM and SIGHUP end the wait, and the job leaves the queue, or the error says that it is still there: without the flag it would only cost its time."""
    began, said, tried = None, None, False
    try:
        while True:
            job = call(config, "GET", "/api/media/jobs/" + job_id)[1]["job"]
            if job["state"] in mediajobs.FINISHED:
                return job
            if job["state"] == mediajobs.WAITING:
                paused = job.get("paused") or {}
                if paused.get("owner") and not tried:  # an old hold, seen late: until then the queue waited for this command's own stop of the engine
                    raise CliError("the job was not tried, as the queue already waits for its user: %s. Let the queue go on first (\"Riprendi\" on the page, or "
                                   "POST /api/media/jobs/resume), then run this command again" % paused["message"])
                tried = tried or paused.get("code") == "engine_unavailable"  # a wait that ends by itself: one for the user that follows it is new
                if paused.get("owner"):
                    raise CliError(paused["message"])
                if paused.get("reason") == CARD_STUCK:  # the queue keeps it until the PC is restarted
                    raise CliError(CARD_STUCK)
                began, why = None, paused.get("message")
                if why and why != said:
                    print("  the job waits: %s" % why, flush=True)
                said = why
            else:
                began, tried = began or time.time(), True
                if time.time() - began >= timeout:
                    raise CliError("the job did not finish in %d s" % timeout)
            time.sleep(2)
    except BaseException as error:  # KeyboardInterrupt and SIGTERM's SystemExit too
        if not take_out(config, job_id):
            raise CliError("%s; the job is still in the launcher's queue (%s): take it out on the page, or it is made, without the tuning, once the launcher runs"
                           % (str(error) or "interrupted", job_id)) from error
        raise


def tuning_jobs(family: str, sizes: str | None = None, frames: str | None = None) -> list:
    """The params of each tuning job of `family`: a picture family's sizes, a clip family's default size and length;
    `sizes` ("WxH,WxH") and `frames` ("N,N", clips only) choose others."""
    spec = media.FAMILIES[family]
    video = spec["kind"] == "video"
    if frames and not video:
        raise CliError("--frames is for clip families; %s makes pictures" % spec["label"])
    if sizes:
        dims = [list(map(int, size.split("x"))) for size in sizes.split(",")]
    elif video:
        dims = [[spec["params"]["width"]["default"], spec["params"]["height"]["default"]]]
    else:
        dims = spec["sizes"]
    lengths = [int(n) for n in frames.split(",")] if frames else [None]
    jobs = []
    for width, height in dims:
        for length in lengths:
            params = {"prompt": PROMPT, "width": width, "height": height, "seed": 1}
            if video:
                params["frames"] = length or spec["params"]["frames"]["default"]
            try:
                media.check_params(family, params)  # a bad size or length stops here, before the engine stops
            except media.ParamsError as error:
                raise CliError("%s: %s" % (spec["label"], error)) from error
            jobs.append(params)
    return jobs


def stop_engine(config: dict) -> None:
    """Stop the launcher's engine. Not for a person who wants the card (no `hold_queue`): its queue goes on by itself, this command's own jobs included."""
    call(config, "POST", "/api/engine/stop", {})
    for _ in range(240):
        engine = call(config, "GET", "/api/status")[1]["engine"]
        if engine["state"] == "stuck":
            raise CliError(engine["error"])
        if engine["state"] in ("stopped", "failed"):
            return
        time.sleep(0.5)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", help="the launcher's config file (default: the usual one)")
    parser.add_argument("--model", help="the registered model to tune with (default: the first of each family whose switch is on)")
    parser.add_argument("--sizes", help="only these sizes, WxH,WxH (needs --model)")
    parser.add_argument("--frames", help="clips of these lengths, N,N (needs --model; default: the family's)")
    args = parser.parse_args()
    if (args.sizes or args.frames) and not args.model:
        parser.error("--sizes and --frames need --model")
    config = config_module.load({}, file_path=args.config)
    switch = config["comfyui"].get("tunableop") or {}
    models = [m for m in call(config, "GET", "/api/models")[1]["models"]
              if (m.get("media") or {}).get("engine") == "comfyui" and not m["media"].get("problems")]
    if args.model:
        models = [m for m in models if m["id"] == args.model]
        if not models:
            print("%s is not a registered ComfyUI model whose files are all found" % args.model, file=sys.stderr)
            return 1
    else:
        first = {}
        for model in models:
            if switch.get(model["media"]["family"]):
                first.setdefault(model["media"]["family"], model)
        models = list(first.values())
        if not models:
            print("no registered model of a family whose TunableOp switch is on (config comfyui.tunableop: %s)"
                  % ", ".join(family for family, on in switch.items() if on), file=sys.stderr)
            return 1
    # the table's name as the launcher gives it: its GPU's architecture as the launcher reads it, ComfyUI's PyTorch
    reading = call(config, "GET", "/api/hardware")[1]
    gfx = (hardware.select_gpu(reading, reading.get("gpu", 0)) or {}).get("gfx")
    adapter = ComfyuiAdapter(config["comfyui"]["python"], config["comfyui"]["root"], config["state_dir"], reading.get("gpu", 0),
                             tunableop=switch, gfx_of=lambda gpu: gfx)
    plan = []
    for model in models:  # every check before the first engine stops
        family = model["media"]["family"]
        table = adapter.table(family)
        if table is None:
            raise CliError("%s: the GPU's architecture or the PyTorch of %s is unknown, so no table can be named"
                           % (family, adapter.python))
        plan.append((model, tuning_jobs(family, args.sizes, args.frames), table))
    flag = flag_file(config)
    os.makedirs(os.path.dirname(flag), exist_ok=True)
    for signum in (signal.SIGTERM, signal.SIGHUP):  # the flag goes in every case the process can see (the terminal closed too)
        signal.signal(signum, lambda signum, frame: sys.exit("terminated"))
    try:
        for model, jobs, table in plan:
            family = model["media"]["family"]
            if not switch.get(family):
                print("%s: its switch is off (config comfyui.tunableop): the table is tuned but not used until it is on"
                      % family, flush=True)
            path = table % 0  # the device ordinal (engines/comfyui.py ComfyuiAdapter.table)
            problem = adapter.table_problem(family, table, tuning=True)
            if problem:  # tuned for another PyTorch or GPU: new rows would sit under its old validator lines
                aside = "%s.rejected-%s" % (path, time.strftime("%Y-%m-%d", time.gmtime()))
                os.replace(path, aside)
                print("%s\n  moved to %s" % (problem, aside), flush=True)
            with open(flag, "w", encoding="utf-8") as stream:  # with this process: a flag it leaves behind is ignored
                stream.write(tuning_flag_text(family, os.getpid()))
            stop_engine(config)  # the family's next start reads the flag
            for params in jobs:
                started = time.time()
                job = call(config, "POST", "/api/media/jobs", {"model_id": model["id"], "params": params})[1]["job"]
                job = wait_job(config, job["id"], JOB_TIMEOUT[media.FAMILIES[family]["kind"]])
                print("%s %dx%d%s: %s in %.0f s" % (model["id"], params["width"], params["height"],
                                                   "x%d" % params["frames"] if "frames" in params else "", job["state"],
                                                   time.time() - started), flush=True)
                if job["state"] != "done":
                    print("  %s" % job.get("error"), file=sys.stderr)
            stop_engine(config)  # ends the tuning start (each shape is already in the table)
            print("%s: %d tuned shapes" % (path, table_validators(path)[1]), flush=True)
    finally:
        lower_flag(config)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CliError as error:
        print(error, file=sys.stderr)
        sys.exit(1)
