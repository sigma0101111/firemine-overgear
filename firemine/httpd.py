"""The launcher's HTTP server: Control Center files, the /api/* JSON API and the /v1/* proxy.

Security (docs/multi-engine.md): the Host header must name loopback or a configured host (DNS
rebinding); POST/PUT/PATCH/DELETE must carry no Origin or the launcher's own origin (CSRF);
/api/overgear refuses the pages of other sites whatever the method; with an API key configured,
/api/* and /v1/* require it (Authorization: Bearer or x-api-key); static files come only from the
GUI directory.
"""
from __future__ import annotations

import contextlib
import copy
import hmac
import json
import mimetypes
import os
import platform
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
from http.server import ThreadingHTTPServer

from . import __version__, bench, calibrate, cardroom, claudeterm, classify, dflash2, httpbase, jsonstore, limits, matrix, media, mediajobs, notice, opencode, proxy
from . import config as config_module, engines as engines_module, hardware as hardware_module, registry as registry_module, supervisor as supervisor_module, system
from .config import LOOPBACK_HOSTS
from .engines import strata_q4
from .overgear_link import Link, LinkError

GUI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gui")
# The line of the file NOTICE that has the address of the original project.
ORIGIN_LINE = re.compile(r"^Required Notice: This is firemine, with overgear\. The original project is at (\S.*)$", re.MULTILINE)
STATE_CHANGING = ("POST", "PUT", "PATCH", "DELETE")
MAX_API_BODY = 1 << 20
# A picture or clip job carries its reference images: every slot of the family that has the most, each filled to the limit an image has (in base64, with
# its data URL's head), beside what any other request may hold.
MAX_MEDIA_BODY = MAX_API_BODY + (media.REFERENCE_MAX_BYTES * 4 // 3 + 64) * max(len(family.get("references") or ()) for family in media.FAMILIES.values())
MAX_PROXY_BODY = 400 << 20  # room for base64 images; the engines apply their own, lower limits
# A GPU reservation (App.reserve_gpu): its default and longest time without a renewal, how long its holder or the
# Control Center may write about it, how often a load that waits for the GPU looks again, how long a reservation waits for the
# /v1 requests in flight to end before it stops the engine, and how long a request waits for a reservation that stands (the
# longest hold of overgear, 120 minutes, and ten minutes more).
GPU_RESERVE_TTL_S = 120
GPU_RESERVE_TTL_MAX_S = 3600
GPU_RESERVE_TEXT_MAX = 200
GPU_WAIT_POLL_S = 1.0
GPU_DRAIN_S = 120.0
LET_GO_WAIT_S = 2.0  # how long a program that is done with a model waits for the switch before it takes it that another model is being loaded
GPU_RESERVE_WAIT_MAX_S = 7800.0
# How long past its deadline a reservation is kept while the process that holds it (the `pid` it was made with) still runs: a launcher that stalled
# under memory pressure, or a holder whose renewal came late, must not hand the GPU to the next model beside a measurement that goes on. A holder
# that is gone ends its reservation at once; one that lives and is silent for this long is wedged.
GPU_RESERVE_SILENT_S = 900.0
# What is wrong with this PC (App.alarms): how often the clock limits are read at most, how long a file that was taken back from its copy is told, and how often the alarms are looked at for a notice.
LIMITS_EVERY_S = 60.0
RECOVERED_SHOWN_S = 86400
TELL_EVERY_S = 60
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    # blob: pictures and media: with an API key the Immagini and Video pages fetch a result with the key and show its bytes
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
                               "style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; "
                               "frame-ancestors 'none'; base-uri 'none'",
}


# A browser that once ran another program's web app on this address (llama-server's default port is 8080 too) may
# still hold that app's service worker, which answers for the address from its cache: the Control Center never shows.
# The browser asks the address for the worker's script when it checks for an update; this one removes the worker
# and reloads the pages it controlled.
SERVICE_WORKER_PATHS = ("/sw.js", "/service-worker.js", "/serviceworker.js")
SERVICE_WORKER_RESET = b"""self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil((async () => {
  for (const key of await caches.keys()) await caches.delete(key);
  await self.registration.unregister();
  for (const page of await self.clients.matchAll({ type: "window" })) page.navigate(page.url);
})()));
"""


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, **params):
        super().__init__(message)
        self.status, self.code, self.message, self.params = status, code, message, params


class ClientGone(Exception):
    """The client of a request that waits for the GPU has closed its connection: nobody is left to read the answer, and the engine must not be asked."""


class App:
    """Everything the handlers share: config, registry, bench results, supervisor, adapters."""

    def __init__(self, config: dict, registry, benchdb, supervisor, adapters: dict, hardware_fn,
                 gui_dir: str = GUI_DIR, bench_runner=None, root: str = "/", room=None):
        self.config = config
        self.registry = registry
        self.benchdb = benchdb
        self.supervisor = supervisor
        self.adapters = adapters
        self.hardware_fn = hardware_fn
        self.gui_dir = gui_dir
        self.origin = project_address(config["repo_root"])
        self.bench = bench_runner or bench.BenchRunner(benchdb)
        self.calibrator = calibrate.Calibrator(self, config["data_dir"])
        # which engines an update of the system has broken, on the machine under `root` (system.py)
        self.root = root
        self.health = system.Health(config["state_dir"], adapters, root, config["rocm_path"])
        # what makes room on the card before a start that needs it (`cardroom.Room`). None: what other programs hold of the card counts as taken, and no start touches it
        self.room = room
        self._starting = threading.Lock()  # no engine begins while room is made on the card for another start
        # where `log` writes: the launcher's own log, the stderr of `firemine serve`
        self.log_stream = sys.stderr
        # the files that `firemine serve` found cut and put the last good copy of in their place (`jsonstore.recover`): {file, broken, copy_at, at (when it did),
        # says (the sentence for the user)}
        self.recovered = []
        self._limits = None  # (time.monotonic(), what `limits.sentence` said then)
        self._launches = {}
        self._switch = threading.Lock()
        # the GPU reservation that stands, or None: {id, by, reason, ttl_s, since, granted and deadline (time.monotonic)}
        self._reservation = None
        # (by, time.monotonic()) of when the last reservation ended, however it ended (released, expired, its holder gone, a stop that failed):
        # the media queue waits a moment after it (`reservation_ended`), whether or not a job waited while it stood
        self._reservation_end = None
        self._reservation_lock = threading.Lock()
        # the /v1 requests being served (`serving`), counted under `_reservation_lock` so that a reservation sees them; it
        # notifies when the count falls
        self._inflight = 0
        self._drained = threading.Condition(self._reservation_lock)
        self.engine_used_at = None  # time.monotonic() when the last /v1 request that the engine worked on ended (Handler._proxy)
        # the folders opencode was opened in from the Control Center, the last one first
        self._opencode_folders = jsonstore.JsonStore(os.path.join(config["state_dir"], "opencode.json"), 1,
                                                     {"folders": [], "ssh": []})
        self.remote = opencode.Remote(os.path.join(config["state_dir"], "logs"))
        # what overgear does on this PC, and the presses that stop it, let it go on, add a model, answer its questions and mend an engine (overgear_link.py)
        self.overgear = Link(config, self.log, self.gpu_reservation, lambda model_id: self.registry.get(model_id) is not None, self.alarms)
        # Claude Code in the browser: its own server, sessions and password (claudeterm)
        self.claude_terminal = claudeterm.Terminal(self, config["state_dir"])
        # pictures and clips made through the comfyui engine (mediajobs.py)
        self.media = mediajobs.MediaJobs(self, config["data_dir"], config.get("gpu", 0))

    # ------------------------------------------------------------ views

    def builds(self) -> dict:
        return {name: adapter.is_built() for name, adapter in self.adapters.items()}

    def served_efforts(self) -> list:
        """The words that the chat template of the registered model the engine serves now accepts as an effort (`efforts` of its descriptor), [] for
        none (no model, or none that is registered). A /v1 request is asked of that model's template (`proxy.effort_to_template`): the request names a
        model that is made ready first, and a name that is no registered model, such as Claude Code's own model ids, is answered by the one that runs."""
        entry = self.registry.get(self.supervisor.status()["model_id"])
        return ((entry or {}).get("descriptor") or {}).get("efforts") or []

    def status(self) -> dict:
        return {"version": __version__, "origin": self.origin, "engine": self.supervisor.status(), "builds": self.builds(),
                "calibration": self.calibrator.job(), "gpu_reservation": self.gpu_reservation(), "broken": sorted(self.health.problems())}

    def engine_problems(self) -> dict:
        """The engines that are there and cannot start (`system.Health.problems`), each with its `text`, the sentence that the user reads: it names the engine by the registered models
        whose adopted start is on it."""
        problems = self.health.problems()
        started_on = [(((entry.get("options") or {}).get("start") or {}).get("engine"), entry["name"]) for entry in (self._registered() if problems else [])]
        return {name: {**problem, "text": system.sentence(system.whose(name, [model for engine, model in started_on if engine == name]), problem)}
                for name, problem in problems.items()}

    def _registered(self) -> list:
        """The registry's models, to name an engine by them: none when it cannot be read, for the engine is as broken."""
        with contextlib.suppress(jsonstore.StoreError):
            return self.registry.list()
        return []

    def engines_of_models(self) -> dict:
        """{engine: the names of the registered models that start on it}. This is the one place that says which engine that is: the one of the adopted start; for a model of pictures or
        clips, its family's; for any other, the one that the matrix would choose if no engine had lost a part. The matrix itself passes over a broken engine when another can run the
        model, which then has less speed or context, and nobody would say what is lost. An engine that is not built is named too, when a model has no other."""
        broken = self.health.problems()
        whole, builds, hardware, out = copy.copy(self), {**self.builds(), **dict.fromkeys(broken, True)}, None, {}
        whole.engine_problems, whole.builds = dict, lambda: builds
        for entry in self._registered():
            descriptor, adopted = entry.get("descriptor"), (entry.get("options") or {}).get("start")
            if not descriptor or entry.get("error"):  # a model that cannot be used starts nowhere
                continue
            if adopted:
                engine = adopted["engine"]
            elif descriptor.get("media"):
                engine = descriptor["media"]["engine"]
            else:
                hardware = hardware or self.decision_hardware()
                engine = whole.decide(descriptor, hardware)["choice"]
            if engine in self.adapters:
                out.setdefault(engine, []).append(entry["name"])
        return out

    def broken_engines(self) -> list:
        """The engines of `engines_of_models` that lost a part, as {"engine", "whose", "part", "names", "text"}: `whose` names the engine by those models (`system.whose`), and `text` is the
        sentence with it. They are what the user is told of and what a repair looks for: an engine that no model starts on is no loss."""
        problems, out = self.health.problems(), []
        for engine, models in (self.engines_of_models() if problems else {}).items():
            if engine in problems:
                whose, problem = system.whose(engine, models), problems[engine]
                out.append({"engine": engine, "whose": whose, "part": problem["part"], "names": problem["names"], "text": system.sentence(whose, problem)})
        return out

    def alarms(self) -> list:
        """What is wrong with the card, an engine or a file now, `{"code", "about", "text", "mend"}` each: `text` is what the user reads, `mend` whether a press can mend it, which is true of a broken engine alone, where
        overgear has the command `mend`."""
        mends = os.path.isfile(os.path.join(self.config["repo_root"], "overgear", "mend.py"))

        def alarm(code, about, text):
            return {"code": code, "about": about, "text": text, "mend": mends and code == "engine_broken"}

        engine, missing, kernel = self.supervisor.status(), self._missing_limits(), self.health.kernel_news()
        out = [alarm("card_stuck", engine["engine"], supervisor_module.CARD_STUCK)] if engine["state"] == "stuck" else []
        if missing:
            out.append(alarm("limits_missing", "", missing + " Finché manca, overgear non usa la scheda video."))
        out += [alarm("engine_broken", broken["engine"], broken["text"]) for broken in self.broken_engines()]
        out += [alarm("file_recovered", item["broken"], item["says"]) for item in self.recovered if time.time() - item["at"] < RECOVERED_SHOWN_S]
        if kernel:
            out.append(alarm("kernel_new", system.fingerprint(self.root, self.config["rocm_path"])["kernel"], kernel))
        return out

    def _missing_limits(self) -> str | None:
        """`limits.sentence`, read at most every LIMITS_EVERY_S: a page may ask every second."""
        read = self._limits
        if read is None or time.monotonic() - read[0] >= LIMITS_EVERY_S:
            read = self._limits = time.monotonic(), limits.sentence(self.root)
        return read[1]

    def tell_alarms(self) -> None:
        """One notice for each alarm that was not there at the last look (`Health.news`)."""
        for alarm in self.health.news(self.alarms()):
            notice.tell("firemine", alarm["text"] + (" Nella pagina di firemine c'è «Sistema adesso»." if alarm["mend"] else ""), self.config["state_dir"])

    def keep_telling(self, stop: threading.Event) -> None:
        """`tell_alarms` now and every TELL_EVERY_S until `stop` is set. An error of one round prints one line and the next round goes on."""
        while not stop.is_set():
            try:
                self.tell_alarms()
            except Exception as error:
                self.log("the alarms could not be told: %s" % error)
            stop.wait(TELL_EVERY_S)

    def hardware_view(self) -> dict:
        """The /api/hardware document: the machine's readings, which GPU the engines run on, the RAM the running engine holds, and how much of the VRAM that it asked for is in the RAM instead
        (`hardware.process_card_memory`)."""
        pid, reading = self.supervisor.status().get("pid"), self.hardware_fn()
        memory = hardware_module.process_card_memory(pid, (hardware_module.select_gpu(reading, self.config["gpu"]) or {}).get("pci")) if pid else None
        return {**reading, "gpu": self.config["gpu"], "engine_ram_mib": hardware_module.process_ram_mib(pid) if pid else None,
                "engine_vram_elsewhere_mib": None if memory is None else memory["short"] >> 20}

    def hardware_key(self, hardware: dict) -> str:
        return hardware_module.hardware_key(hardware, self.config["gpu"])

    def decide(self, descriptor: dict, hardware: dict, max_context=None, drafter=None, request=None, measured=None, start=None) -> dict:
        """The matrix's decision for a model. With `max_context`, the rows are made for that context: the engines that size
        their memory by it (llama.cpp, strata-q4) choose their -ub, the experts kept in RAM and the cache again for it. With
        `drafter` (a start option of llama.cpp and strata-q4), their rows are made for that drafter: its memory and draft length differ.
        With `request` (`adapter.plan_request`: llama.cpp's `ubatch`, `draft_ubatch`, `cpu_moe_layers`, `moe_cache_mib`, `load_mode`, `prompt_cache_mib`, `draft_cpu_moe` and `spec` 0), the
        llama.cpp rows are made for the micro-batches, the layers on the host, the expert cache, the load mode, the prompt cache and the place of the drafter's experts that
        were asked for, and with no drafter for a start that asks for no drafts. A llama.cpp row counts the memory by what real starts of the model measured on that engine, when the registry has it
        (`Registry.measured`) or `measured` gives it ({engine: figures}, taken as it is, {} too), in the place of the matrix's formula. With `start`, a start that a
        calibration measured, the engines are compared as they will be once the registry has it for the model (`calibrate.ModelRecords`)."""
        request = request or {}
        failures = self.calibrator.failures(descriptor.get("id"), self.hardware_key(hardware))
        # the K/V type of llama.cpp is this model's: the engine's configured one, or f16 in the place of one that cannot pack the model's heads
        llama = {name: adapter for name, adapter in self.adapters.items() if hasattr(adapter, "kv_type_for")}
        kv = {name: adapter.kv_bytes_for(descriptor) for name, adapter in llama.items()}
        kv_refused = {name: adapter.kv_type for name, adapter in llama.items() if adapter.kv_type_for(descriptor) != adapter.kv_type}
        # what each llama.cpp build says of itself: the architectures it reads (read again if its build script rewrote the list), whether it
        # carries firemine's patches, and the engines it defers to (the matrix's architecture gate)
        llama_builds = {name: {"architectures": adapter.architectures(), "patched": adapter.patched, "defer_to": adapter.defer_to,
                               "moe_cache": adapter.moe_cache, "draft_architectures": adapter.draft_architectures()}
                        for name, adapter in self.adapters.items() if hasattr(adapter, "architectures")}
        inkling = self.adapters.get("strata-inkling")
        q4 = self.adapters.get("strata-q4")
        nemochonk = self.adapters.get("strata-nemochonk")
        comfyui = self.adapters.get("comfyui")
        options = {"gpu": self.config["gpu"], "constants": self.config.get("cost"), "calibration_failures": failures,
                   "llama_kv_bytes": kv, "llama_kv_refused": kv_refused, "llama_builds": llama_builds, "max_context": max_context, "llama_drafter": drafter,
                   "llama_draft_ubatch": request.get("draft_ubatch"), "llama_cache_mib": request.get("moe_cache_mib"),
                   "llama_load_mode": request.get("load_mode"), "llama_ubatch": request.get("ubatch"),
                   "llama_prompt_cache_mib": request.get("prompt_cache_mib"), "llama_cpu_moe_layers": request.get("cpu_moe_layers"),
                   "llama_spec": request.get("spec"), "llama_draft_cpu_moe": request.get("draft_cpu_moe"),
                   "llama_measured": self.registry.measured(descriptor.get("id")) if measured is None else measured,
                   "llama_steps": self.registry.steps(descriptor.get("id")),
                   "strata_kv": self.adapters["strata"].kv_type if "strata" in self.adapters else None,
                   "strata_mtp_ready": self.adapters["strata"].mtp_ready() if "strata" in self.adapters else False,
                   "strata_drafter": self.adapters["strata"].chosen_drafter() if "strata" in self.adapters else None,
                   # the drafter file beside this model is looked for at every decision, so one added later is seen
                   "inkling_drafting": inkling.drafter if inkling else None,
                   "inkling_drafter_file": inkling.drafter_file(descriptor) if inkling else None,
                   # so are the files strata-q4 reads (scripts/strata-q4-prep.sh makes them beside the model)
                   "strata_q4_kv": q4.kv_type if q4 else None, "strata_q4_kv_resident": q4.kv_resident_cells if q4 else None,
                   "strata_q4_spec": q4.spec if q4 else None, "strata_q4_dflash2_spec": q4.dflash2_spec if q4 else None,
                   "strata_q4_drafter": drafter if q4 else None,
                   "strata_q4_problem": q4.preparation(descriptor) if q4 else None,
                   # strata-nemochonk's start options that change what the card holds (`adapter.plan_request`), over its configuration's
                   "strata_nemochonk_kv": nemochonk.kv_type if nemochonk else None,
                   "strata_nemochonk_spec": request.get("spec", nemochonk.spec if nemochonk else None),
                   "strata_nemochonk_chunk": request.get("chunk"),
                   # the patches ComfyUI was built with (its build script's record, read again at every decision): the media memory gate
                   "comfyui_patches": comfyui.patches() if comfyui else frozenset(),
                   # why a family whose TunableOp switch is on runs without its table (missing, or for another PyTorch or GPU): a warning
                   "comfyui_tunableop_problem": comfyui.tunableop_problem(descriptor["media"]["family"])
                   if comfyui and (descriptor.get("media") or {}).get("engine") == "comfyui" else None}
        # The drafter file is looked for (a scan of the model folders) when it is asked for, and when it is llama.cpp's default: a GGUF
        # with no MTP head that a llama.cpp build may run (matrix._llama_drafting): one that reads its architecture, or may (a build with no
        # architectures.txt: the matrix runs the model there unchecked, `architecture_unchecked`). Not for the other
        # models at every poll, not for an image or a video model, which no llama.cpp runs, and not for a start with no drafts (`spec` 0).
        headless = drafter is None and request.get("spec") != 0 and not descriptor.get("mtp") and not descriptor.get("media") and any(
            matrix.llama_reads(name, build, descriptor.get("arch")) is not False for name, build in llama_builds.items())
        if drafter in dflash2.KINDS or headless:
            finder = next((adapter.draft_model for adapter in self.adapters.values() if hasattr(adapter, "draft_model")), None)
            options["llama_draft_model"], options["llama_draft_model_problem"] = finder(descriptor, drafter) if finder else (None, "no llama.cpp engine")
        if drafter == "dflash2" and q4:  # strata-q4's drafter is the pack the preparation made from a checkpoint of it
            options["strata_q4_dflash2"], options["strata_q4_dflash2_problem"] = q4.dflash2_pack(descriptor)
        engines = {name: matrix.ENGINES[name] for name in self.adapters if name in matrix.ENGINES}
        options["engine_problems"] = problems = self.engine_problems()
        builds = {name: built and name not in problems for name, built in self.builds().items()}
        return matrix.evaluate(descriptor, hardware, builds, calibrate.ModelRecords(self.benchdb, self.registry, start), options, engines)

    def model_view(self, entry: dict, hardware: dict) -> dict:
        d = entry.get("descriptor") or {}
        view = {"id": entry["id"], "name": entry["name"], "path": entry["path"], "options": entry.get("options"),
                "arch": d.get("arch"),
                "params": d.get("params"), "quant": d.get("quant"), "bytes": d.get("bytes"),
                "total_bytes": (d.get("bytes") or {}).get("files"), "error": entry.get("error"), "decision": None,
                "start": None, "media": media_view(d.get("media"))}
        if d and not entry.get("error"):
            view["decision"] = self.decide(d, hardware)
            adopted = (entry.get("options") or {}).get("start")
            if adopted:
                # the decision is the matrix's own, made with the default options; what a start of this model gets is the adopted engine
                # with its row made for the adopted context, drafter and patch, and that is the context clients (opencode, Claude Code) are told
                try:
                    plan = self.start_plan(entry, None, {}, hardware, view["decision"])
                    view["start"] = {"engine": plan["engine"], "max_context": plan["config"].get("max_context"), **({"makes_room": True} if plan["makes_room"] else {})}
                except ApiError as error:  # a start would be refused: the page can say why
                    view["start"] = {"engine": adopted["engine"], "max_context": None, "error": error.message, "problem": error.params.get("problem")}
        return view

    def decision_hardware(self, moved: bool | None = None) -> dict:
        """The machine's readings for the matrix, as a start finds the machine: without the engine that runs now, which is stopped first. Two engines are taken off
        the card and the RAM (`hardware.with_engine_ram`). The launcher's own: a running Strata engine left its own model "not runnable". And, while the GPU is reserved,
        the one of the holder (its process and those it started: an arm of overgear's), because a request that names a model waits for the end of the reservation: judged on
        the card that the arm fills, a model that would have been served was refused, or another one taken in its place. How much of the card a holder that named no
        process has is not known, so the card's use is None, which the matrix takes for a card it cannot read. The programs that hold the card beside those two are in it by name
        (`hardware.with_holders`), and, for an App that can make `room`, how much of what they hold may be moved (`hardware.with_movable`). With `moved` that was tried, and what they hold counts as taken: true when it was done, so
        that a refusal can say it, and false when it was not."""
        status = self.supervisor.status() if self.supervisor else {}  # an App made for a decision alone may have no supervisor
        reading = hardware_module.with_engine_ram(self.hardware_fn(), status.get("pid"))
        with self._reservation_lock:
            held = self._current_reservation()
        if held and held["pid"] is None:
            return {**reading, "gpus": [{**gpu, "vram_used_mib": None} for gpu in reading.get("gpus") or []]}
        if held:
            reading = hardware_module.with_engine_ram(reading, held["pid"])
        own = (status.get("pid"), held and held["pid"])
        reading = hardware_module.with_holders(reading, self.config["gpu"], self.root, own)
        if moved is not None:
            return {**reading, "gpus": [{**gpu, "moved": moved} for gpu in reading.get("gpus") or []]}
        return reading if self.room is None else hardware_module.with_movable(reading, self.config["gpu"], self.root, own)

    def models(self) -> list:
        hardware = self.decision_hardware()
        return [self.model_view(entry, hardware) for entry in self.registry.list()]

    # ------------------------------------------------------------ actions

    def classify(self, path: str, options: dict) -> tuple:
        try:
            descriptor = self.registry.describe(path, options)
        except classify.Rejection as rejection:
            raise ApiError(400, rejection.code, rejection.message, **rejection.params) from rejection
        return descriptor, self.decide(descriptor, self.decision_hardware())

    def register(self, path: str, options: dict) -> dict:
        descriptor, _ = self.classify(path, options)
        try:
            entry = self.registry.add(descriptor, options)
        except registry_module.RegistryError as error:
            raise ApiError(409, error.code, error.message, **error.params) from error
        return self.model_view(entry, self.decision_hardware())

    def registered_cache_files(self) -> list:
        """Every file of every registered model that an engine may have read and left in the page cache: its GGUF files, the companions
        of an image or video model, and what strata-q4's preparation made beside a Qwen4 model. Models that cannot be used (rejected on
        the last look) and files that are gone are skipped."""
        paths = []
        for entry in self.registry.list():
            descriptor = entry.get("descriptor")
            if not descriptor or entry.get("error"):
                continue
            found = list(descriptor["files"])
            if descriptor.get("media"):
                found += [companion["path"] for companion in descriptor["media"]["files"].values() if companion]
            if descriptor.get("arch") == classify.QWEN4EXP:
                found += strata_q4.page_cache_files(descriptor)
            paths += [path for path in found if os.path.isfile(path)]
        return paths

    def start_plan(self, entry: dict, engine, options, hardware: dict, decision=None) -> dict:
        """What a start of registered model `entry` with `engine` and `options` (as the request gave them) begins, or the ApiError that
        refuses it: the `engine`, its `config`, the configuration it is started with, the `adapter` that starts it, and `makes_room`, whether the card has room for it only once what other
        programs do not use was moved off it (`start_engine` does that first). The start options
        adopted for the model are laid under the request's, the engine checks them, and its row of the matrix is made for the merged context
        and drafter; for an adopted start with a `config_patch`, the row and the adapter are those of the launcher that has it (`_patched`).
        Adopted larger steps for a prompt (`short_ubatch`) say that the start has them: how large, and up to how many cells, is what was measured
        last of a start like this one (`matrix.llama_steps`), and none where nothing was. The steps of a longer context, or of another
        micro-batch, need larger buffers than this start reserves.
        A start is this whoever asks: `start_engine`, which starts it, and `model_view`, which tells clients the context it gets. `decision`
        is the matrix's decision for the model's descriptor and `hardware` when the caller has just made it (`model_view` has): it is not
        made again, but for a patch, which it knows nothing of."""
        adopted, patch, steps_adopted = entry["options"].get("start"), None, False  # what overgear adopted for this model (Registry.set_start)
        if adopted and engine in (None, adopted["engine"]):  # a start of another engine is the matrix's, not the adopted one's
            steps_adopted = "short_ubatch" in adopted["options"] and "short_ubatch" not in (options or {})
            engine, options, patch = adopted["engine"], {**adopted["options"], **(options or {})}, adopted.get("config_patch")
        if engine is not None and engine not in self.adapters:
            raise ApiError(400, "unknown_engine", "unknown engine %r" % engine)
        app = self if patch is None else self._patched(engine, patch)
        if decision is None or app is not self:
            decision = app.decide(entry["descriptor"], hardware)
        chosen = engine is None
        engine = engine or decision["choice"]
        if engine is None:
            raise ApiError(400, "no_eligible_engine", decision["reason"]["message"],
                           resource=next(filter(None, map(_lacking, decision["engines"].values())), None))
        adapter = app.adapters[engine]
        try:
            options = adapter.check_options(options)
        except ValueError as error:
            raise ApiError(400, "bad_options", str(error)) from error
        requested = options.get("max_context")
        # `drafter` is llama.cpp's and strata-q4's, whose rows are made for it; strata-inkling's `drafter` is its own option
        drafter = options.get("drafter") if engine == "strata-q4" or hasattr(adapter, "draft_model") else None
        request = adapter.plan_request(options)  # the micro-batches, the layers on the host, the expert cache, the load mode, the prompt cache and no drafts change the memory too
        if requested or drafter or request:
            # a context other than the matrix's own changes what fits the card (the -ub, the experts kept in RAM, the cache of
            # experts): the row is made again for it, not the number merged into a configuration made for another. A drafter
            # other than the default changes the weights and the draft length the same way
            decision = app.decide(entry["descriptor"], hardware, requested, drafter, request)
        row = decision["engines"][engine]
        if not row["runnable"]:
            blocking = ("engine_not_built", "engine_broken", "strata_pack_missing", "strata_q4_not_prepared")
            problems = [g["message"] for g in row["gates"] if not g["ok"]] + \
                       [w["message"] for w in row["warnings"] if w["code"] in blocking]
            failed = ["%s %s" % (name, g["message"]) for name, other in decision["engines"].items() for g in other["gates"] if g["code"] == "calibration" and not g["ok"]] if chosen else []
            # nobody asked for this engine: it is the one that is left when those that are built did not run, and why they did not comes first
            who = "no engine can run %s now" % entry["id"] if failed else "%s cannot run %s" % (engine, entry["id"])
            raise ApiError(400, "engine_not_runnable", "%s: %s" % (who, "; ".join(failed + problems)),
                           engine=engine, resource=_lacking(row), problem=app.engine_problems().get(engine))
        limited = [w for w in row["warnings"] if w["code"] == "context_limited"]  # llama.cpp and strata-q4 make their row for it
        if requested and limited:
            raise ApiError(400, "bad_options", "max_context %d does not fit: %s" % (requested, limited[0]["message"]))
        unavailable = [w for w in row["warnings"] if w["code"] == "drafter_unavailable"]
        if unavailable:  # the row kept the default drafter: a start with another one was asked for, or the default is not one file (several fit)
            raise ApiError(400, "bad_options", unavailable[0]["message"])
        nothing = getattr(adapter, "drafts_problem", lambda options, row: None)(options, row)
        if nothing:  # drafts asked for a model that has nothing to draft with
            raise ApiError(400, "bad_options", nothing)
        config = {**{k: v for k, v in row["config"].items() if v is not None}, **options}
        if config.get("short_ubatch") and steps_adopted:
            config["short_ubatch"] = matrix.llama_steps(self.registry.steps(entry["id"]).get(engine), adapter.kv_bytes_for(entry["descriptor"]), config) or ""
        return {"engine": engine, "config": config, "adapter": adapter,
                "makes_room": any(w["code"] == "makes_room" for w in row["warnings"])}

    def _patched(self, engine: str, patch: dict) -> App:
        """The launcher that plans an adopted start of `engine` with this `config_patch`: itself when its configuration holds the patch, else a
        shallow copy whose `config` has the part that it does not hold (`config.unheld_patch`) and whose `adapters`, and the `health` that looks
        at them, are made from that. The copy is for one plan: this launcher, and so every other start, stays as it is. ApiError `bad_options`
        for a patch that does not keep to the engine's own section, or that no adapter can be made from."""
        try:
            config_module.engine_patch(engine, patch)
            unheld = config_module.unheld_patch(self.config, patch)
            if unheld is None:
                return self
            app = copy.copy(self)
            app.config = config_module.patch_config(self.config, unheld)
            app.adapters = engines_module.from_config(app.config)
            app.health = system.Health(app.config["state_dir"], app.adapters, self.root, app.config["rocm_path"])  # a patch may lead the loader to other libraries
        except (ValueError, TypeError) as error:
            raise ApiError(400, "bad_options", "the config_patch of the adopted start is refused: %s" % error) from error
        return app

    def resolve_start(self, model_id: str, engine, options, start=None, moved: bool | None = None) -> tuple:
        """(the registry's entry of `model_id`, its `start_plan`) for a start that begins now, or the ApiError that refuses it: 404 `unknown_model` for a model that is not
        registered or cannot be used (its files are gone), else `start_plan`'s. `start`, when given, stands in the place of the start that the registry has for the model:
        a calibration measures it before anything adopts it (`Calibrator.start`). `moved` as in `decision_hardware`."""
        entry = self.registry.get(model_id)
        if entry is None or not entry.get("descriptor") or entry.get("error"):
            raise ApiError(404, "unknown_model", "no usable registered model %r" % model_id)
        if start is not None:
            entry = {**entry, "options": {**entry["options"], "start": start}}
        return entry, self.start_plan(entry, engine, options, self.decision_hardware(moved))

    @staticmethod
    def _refuse_stuck_card(status: dict) -> None:
        """503 `card_stuck` when the supervisor's `status` is `stuck`: a process of the engine that its SIGKILL does not end holds the card until the PC is
        restarted, so nothing is started and nobody waits."""
        if status["state"] == "stuck":
            raise ApiError(503, "card_stuck", supervisor_module.CARD_STUCK)

    def _make_room(self, model_id: str) -> bool:
        """Have the kernel move to the PC's memory what other programs hold of the card and do not use (`cardroom.Room`), before the start of `model_id`, and say whether that was done; one line of the launcher's log. ApiError, and no start: 409 `engine_busy`
        beside an engine of the launcher's, whose memory would be moved too; 409 `gpu_reserved` when the GPU was reserved meanwhile; 503 `card_stuck` when the card does not answer."""
        running = self.supervisor.status()
        if running["state"] in supervisor_module.ACTIVE_STATES:
            raise ApiError(409, "engine_busy", "%s is %s (model %s); stop it first" % (running["engine"], running["state"], running["model_id"]))
        with self._reservation_lock:
            before = self._current_reservation()
        try:
            made = self.room.make((hardware_module.select_gpu(self.hardware_fn(), self.config["gpu"]) or {}).get("pci"))
        except cardroom.Stuck as error:
            self.log("room on the card for %s: %s" % (model_id, error))
            raise ApiError(503, "card_stuck", supervisor_module.CARD_STUCK) from error
        if made:
            self.log("room on the card for %s: %d MiB in use before, %d after, in %.1f s (%s)" % (model_id, made["before_mib"], made["after_mib"], made["seconds"], made["ended"]))
        with self._reservation_lock:
            held = self._current_reservation()
        if held is not None and held is not before:
            raise ApiError(409, "gpu_reserved", "the GPU is reserved by %s: %s" % (held["by"], held["reason"]))
        return bool(made and made["done"])

    def start_engine(self, model_id: str, engine, options, start=None) -> dict:
        """Start the model as `resolve_start` plans it. A start that has the room it needs only without what other programs hold of the card and do not use has that moved off first (`_make_room`), and is planned again on
        what the card then has: it begins, with less context when none was asked for, or is refused. What was launched is kept for the benchmark's record (`bench_context`), with the `start` that was given, if one was: a
        record that names a start is of the model's own only while the registry has that start (`calibrate.ModelRecords`)."""
        self._refuse_stuck_card(self.supervisor.status())  # before the machine is judged: what hangs keeps its memory, and no model would fit
        entry, plan = self.resolve_start(model_id, engine, options, start)
        with self._starting:
            if plan["makes_room"]:
                moved = self._make_room(model_id)
                entry, plan = self.resolve_start(model_id, engine, options, start, moved)
            engine, adapter, chosen = plan["engine"], plan["adapter"], plan["config"]
            try:
                # a start that fills the RAM (strata-q4's resident mode) drops the page cache of every registered model's files, not only
                # its own: an earlier run of another model leaves its file in the cache (2026-12-06, after an overgear series). The
                # registry is read only for a start that drops (the function is passed, not called)
                status = self.supervisor.start(adapter, entry, chosen, also_drop=self.registered_cache_files)
            except supervisor_module.CardStuck as error:
                raise ApiError(503, "card_stuck", str(error)) from error
            except supervisor_module.EngineBusy as error:
                raise ApiError(409, "engine_busy", str(error)) from error
            except OSError as error:
                raise ApiError(500, "launch_failed", str(error)) from error
        self._launches[model_id] = {"engine": engine, "options": chosen, "argv": status.get("argv"),
                                    "env": status.get("env") or {}, **({} if start is None else {"start": start})}
        return status

    def calibrate(self, model_id: str, then_start: bool, force: bool, engines=None, reservation=None, start=None) -> dict:
        """Begin a calibration (`Calibrator.start`); its job. A `start` to measure is checked first, by what checks every start of the model: one that cannot run is refused (400 `invalid_start`)
        with the card not looked at and nothing recorded or forgotten."""
        self._refuse_media_model(model_id)  # a calibration measures text generation
        self.check_reservation(reservation)
        if start is not None:
            self._refuse_stuck_card(self.supervisor.status())  # before the machine is judged, as in `start_engine`
            start = self._given_start(model_id, start)
        if reservation and then_start:  # the engine it would start is one more on a GPU that is held
            raise ApiError(400, "bad_request", "a calibration under a reservation cannot start the engine it chooses: send start false")
        try:
            return self.calibrator.start(model_id, then_start, force, engines, start)
        except calibrate.CalibrationError as error:
            raise ApiError({"unknown_model": 404, "card_stuck": 503}.get(error.code, 409), error.code, str(error)) from error

    def _given_start(self, model_id: str, start: dict) -> dict:
        """`start`, a request's, with the three keys that an adopted start has (`Registry.set_start`; `config_patch` null when it was left out), or ApiError 400 `invalid_start` for what is not one
        and for one that the model cannot be started with now, in the words of `start_plan`."""
        kinds = {"engine": str, "options": dict, "config_patch": (dict, type(None))}
        start = {"config_patch": None, **start}
        if set(start) != set(kinds) or not all(isinstance(start[key], kind) for key, kind in kinds.items()):
            raise ApiError(400, "invalid_start", 'a start is {"engine": str, "options": object, "config_patch"?: object or null}')
        try:
            self.resolve_start(model_id, None, {}, start)
        except ApiError as error:
            if error.code == "unknown_model":
                raise
            raise ApiError(400, "invalid_start", error.message, **error.params) from error
        return start

    def ensure_model(self, model_id: str, gone=None) -> float:
        """Make language model `model_id` the ready model (switch_model), and return the seconds it waited for the GPU. A
        client that names a registered model in a /v1 request selects it this way; an image or video model serves no /v1."""
        self._refuse_media_model(model_id)
        return self.switch_model(model_id, gone)

    def _refuse_media_model(self, model_id: str) -> None:
        entry = self.registry.get(model_id)
        if entry is not None and (entry.get("descriptor") or {}).get("media"):
            raise ApiError(400, "not_a_language_model", "%s is an image or video model: generate with it in the Control "
                           "Center's Immagini or Video page" % model_id)

    def switch_model(self, model_id: str, gone=None) -> float:
        """Make `model_id` the ready model: stop what runs and start it on its chosen engine. Refused while a picture
        or clip of another model is being made or waits in the queue (the engine would stop under a job, or between two
        of them: `MediaJobs.busy_model`). While the GPU is reserved or a benchmark
        or calibration runs it waits, looking every GPU_WAIT_POLL_S: for a reservation as long as it stands, at most
        GPU_RESERVE_WAIT_MAX_S (a hold of overgear may last two hours); for a benchmark or calibration at most
        `engine_start_timeout_s`; then 503. The time is that of the one it waits for: the next reservation or the next job has the whole of it again (overgear releases a hold and
        makes the next in the same second, for hours). Returns the seconds it waited for the GPU (0.0 if it never found it busy); a
        load is written to the launcher's log (`_load_model`), the fast path of a model that is already ready is not. `gone()`, when given, says
        whether the client of the request has closed its connection: it is asked at every look and once more under `_switch` right before the
        load, and `ClientGone` ends the wait (an abandoned request would load a model, or be forwarded to the engine, when the GPU is free)."""
        waiting_since, waiting_for = None, None  # when the GPU was first found busy, and the code of what was found last
        blocker, blocked_since = None, None  # the reservation or the job that is waited for now, and when it was found
        limits = {"gpu_reserved": GPU_RESERVE_WAIT_MAX_S, "bench_running": self.config["engine_start_timeout_s"]}
        while True:
            if gone is not None and gone():
                raise ClientGone()
            with self._switch:
                busy = self._gpu_busy()  # before the engine is looked at: who held the card may have begun this model just before letting it go, and it would be stopped and begun again
                status = self.supervisor.status()
                waited_s = 0.0 if waiting_since is None else time.monotonic() - waiting_since
                if status["model_id"] == model_id and status["state"] == "ready":
                    return waited_s
                self._refuse_stuck_card(status)
                if self.media.busy_model() not in (None, model_id):
                    raise ApiError(409, "media_running", "pictures or clips are being made or wait in the queue; %s cannot be "
                                   "loaded now" % model_id)
                if busy is None:
                    # asked again under the lock: a load may have held it for minutes, while a job was stopped, a reservation was refused
                    # for the job (it yields), or the client left
                    if gone is not None and gone():
                        raise ClientGone()
                    self._load_model(model_id, status, waited_s, waiting_for)
                    return waited_s
            waiting_for, reason, which = busy
            now = time.monotonic()
            if (waiting_for, which) != blocker:
                blocker, blocked_since = (waiting_for, which), now
            if now - blocked_since >= limits[waiting_for]:
                raise ApiError(503, waiting_for, "%s cannot be loaded: %s" % (model_id, reason))
            if waiting_since is None:
                waiting_since = now
            time.sleep(GPU_WAIT_POLL_S)

    def _load_model(self, model_id: str, status: dict, waited_s: float, waited_for) -> None:
        """The load of `switch_model` (the caller holds `_switch` and nothing keeps the GPU): stop what runs, start `model_id`,
        wait until it is ready. A model that cannot start is refused before anything is stopped (`resolve_start`, which counts the memory of the engine that runs as free);
        502 launch_failed if it does not load, 503 card_stuck if the stop or the start ends on a card that does not answer. One line of the launcher's log says how it went."""
        began, engine = time.monotonic(), None  # the engine is known once it is chosen (start_engine)
        waited = "waited %.1f s for the GPU (%s), " % (waited_s, waited_for) if waited_for else ""
        try:
            if status["model_id"] == model_id and status["state"] == "starting":  # another start of it is under way
                engine = status["engine"]
            else:
                if status["state"] in ("starting", "ready"):
                    # a model that cannot start is refused here, and costs nobody the engine that runs, nor its prompt cache. With an engine that is stopping there is
                    # nothing to keep, and the check would be wrong: the kernel shows no memory for a process that is exiting, although giving it back takes seconds
                    self.resolve_start(model_id, None, {})
                self._drain_requests(model_id, status)
                self.supervisor.stop(wait=True, timeout=self.supervisor.stop_wait_s)
                engine = self.start_engine(model_id, None, {})["engine"]
            self.supervisor.wait_for(("ready", "failed", "stopped", "stuck"), self.supervisor.start_timeout_s + self.supervisor.stop_wait_s)
            status = self.supervisor.status()
            self._refuse_stuck_card(status)
            if status["state"] != "ready":
                raise ApiError(502, "launch_failed", "%s did not load: %s"
                               % (model_id, (status.get("error") or status["state"]).splitlines()[0]))
        except ApiError as error:
            self.log("load of %s%s: %sfailed after %.1f s: %s" % (model_id, " on %s" % engine if engine else "", waited,
                                                                  time.monotonic() - began, error.message))
            raise
        self.log("load of %s on %s: %sready after %.1f s" % (model_id, engine, waited, time.monotonic() - began))

    def engine_last_used(self) -> float | None:
        """When somebody last worked with the launcher's engine (time.monotonic()): now while it is starting or stopping or a /v1 request is
        served, else when the last one that it answered ended, however short; None before the first. The media queue asks once a second after
        another program has stopped the engine (`MediaJobs._hold`): it leaves the card to that program, or to a chat, until a while after this."""
        with self._reservation_lock:
            served = self._inflight > 0
        return time.monotonic() if served or self.supervisor.status()["state"] in ("starting", "stopping") else self.engine_used_at

    def let_go(self, model_id: str) -> dict:
        """Stop the engine of `model_id` for a program that had it loaded and is done with it, and return the supervisor's status. Somebody else may use it by now: the /v1 requests that it serves finish first
        (`_drain_requests`), and it stays when another model has taken its place, or is taking it."""
        if self._switch.acquire(timeout=LET_GO_WAIT_S):  # a request that only looks at the engine has it for a moment, a load for as long as it takes
            try:
                status = self.supervisor.status()
                if status["model_id"] == model_id and status["state"] in ("starting", "ready"):
                    self._drain_requests("a program that is done with it", status)
                    return self.supervisor.stop()
            finally:
                self._switch.release()
        return self.supervisor.status()

    def _drain_requests(self, model_id: str, status: dict) -> None:
        """Let the /v1 requests being served finish before the engine that serves them is stopped for `model_id` (or whom these words name; the caller holds `_switch`, so no
        request that names a model gets in meanwhile), for at most GPU_DRAIN_S: what is still served after that is cut, as a reservation cuts it.
        Without this a request for another model stopped the engine under a stream in flight at once: the refusal count and the driver, each naming
        its own model, cut each other's answers (2026-12-18, 30 chunks of a stream: 5 got through). One line of the launcher's log when it waited."""
        with self._drained:
            in_flight = self._inflight
            if not in_flight:
                return
            began = time.monotonic()
            self._drained.wait_for(lambda: self._inflight == 0, GPU_DRAIN_S)
            cut = self._inflight
        self.log("%s stops for %s: /v1 requests: %d finished first in %.1f s, %d cut"
                 % (status["model_id"] or status["engine"] or "the engine", model_id, in_flight - cut, time.monotonic() - began, cut))

    @contextlib.contextmanager
    def serving(self, model_id: str | None, gone=None):
        """Count a /v1 request while it is served, so that a reservation of the GPU lets it finish before it stops the engine.
        With `model_id` the model is made ready first (`ensure_model`). A request is let in only while no reservation stands: one
        that finds a reservation (also one that has only begun to stop the engine) waits, looking every GPU_WAIT_POLL_S, until
        it ends; a request with no model to wait for is refused 503 `gpu_reserved` then. A request that waited for the GPU, in
        `ensure_model` or here, is written to the launcher's log once, when it is let in. `gone()` says whether the client has closed its connection
        (`switch_model`): the wait ends then, with `ClientGone`, and the request is not served."""
        waited_s = 0.0
        while True:
            if gone is not None and gone():
                raise ClientGone()
            if model_id:
                waited_s += self.ensure_model(model_id, gone)
            with self._reservation_lock:
                held = self._current_reservation()
                if held is None:
                    self._inflight += 1
                    break
            if not model_id:
                raise ApiError(503, "gpu_reserved", "the GPU is reserved by %s: %s" % (held["by"], held["reason"]))
            time.sleep(GPU_WAIT_POLL_S)
            waited_s += GPU_WAIT_POLL_S
        try:  # the count is already raised: whatever the log line does, it comes down again
            if waited_s > 0:
                self.log("/v1 request for %s let in after waiting %.1f s for the GPU" % (model_id, waited_s))
            yield
        finally:
            with self._drained:
                self._inflight -= 1
                self._drained.notify_all()

    def log(self, text: str) -> None:
        """One line in the launcher's log, `<date> <time> firemine: <text>`: `firemine serve` writes it to stderr, and what starts
        it appends that to serve.log (docs/multi-engine.md, GPU reservation). A stream that fails never fails the caller."""
        line = "%s firemine: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), " ".join(text.split()))
        with contextlib.suppress(OSError, ValueError):
            self.log_stream.write(line + "\n")  # one write: threads do not interleave their lines
            self.log_stream.flush()

    # ------------------------------------------------------------ GPU reservation

    def _current_reservation(self):
        """The reservation that stands (the caller holds _reservation_lock). One whose holder process (the `pid` it was made with) is gone ends at
        once; one that is not renewed for its ttl ends too, unless its holder runs: a holder that lives is kept for `GPU_RESERVE_SILENT_S` more, so a
        renewal that comes late (the launcher or the holder stalled) does not let the next model load beside a measurement. A holder without a
        pid (a `curl`) never blocks the launcher for longer than its ttl. The launcher's log says what ended it."""
        held = self._reservation
        if held is None:
            return None
        now, pid = time.monotonic(), held["pid"]
        if pid is not None and not supervisor_module.process_alive(pid, held["pid_start"]):
            ended = "ended: its holder (process %d) is gone" % pid
        elif now < held["deadline"]:
            return held
        else:
            overdue_s = now - held["deadline"]
            if pid is not None and overdue_s < GPU_RESERVE_SILENT_S:
                if not held["late"]:
                    held["late"] = True
                    self.log("GPU reservation of %s is not renewed for %d s: its holder (process %d) runs, so the GPU stays reserved for up to %d s more"
                             % (self._holder(held), held["ttl_s"], pid, GPU_RESERVE_SILENT_S))
                return held
            ended = "expired: not renewed for %d s" % (held["ttl_s"] if pid is None else held["ttl_s"] + overdue_s)
        self._end_reservation(held)
        self.log("GPU reservation of %s %s" % (self._holder(held), ended))
        return None

    def _end_reservation(self, held: dict) -> None:
        """The reservation `held` ends (the caller holds _reservation_lock): no record of it is left, and when it ended is kept."""
        self._reservation = None
        self._forget_reservation()
        self._reservation_end = (held["by"], time.monotonic())

    def reservation_ended(self):
        """(by, time.monotonic()) of when the last reservation ended, or None: the media queue waits RESERVE_GRACE_S after it."""
        with self._reservation_lock:
            return self._reservation_end

    def _reservation_path(self) -> str:
        return os.path.join(self.config["state_dir"], "run", "gpu-reservation.json")

    def _remember_reservation(self, held: dict) -> None:
        """Write the reservation of a holder with a process to `run/gpu-reservation.json`, so that a launcher that restarts while the holder measures
        (a crash, an out-of-memory kill, a service restart) takes it up again instead of loading a model beside the measurement. A failed write is
        logged, not fatal: the reservation then lasts as long as this launcher does."""
        if held["pid"] is None:
            return
        record = {key: held[key] for key in ("id", "by", "reason", "ttl_s", "since", "pid", "pid_start")}
        directory = os.path.dirname(self._reservation_path())
        try:
            os.makedirs(directory, exist_ok=True)
            handle, temporary = tempfile.mkstemp(prefix=".tmp-", dir=directory)  # a private file (0600): it holds the id that renews the hold
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(record, stream)
            os.replace(temporary, self._reservation_path())
        except OSError as error:
            self.log("the GPU reservation of %s cannot be written to %s: %s" % (self._holder(held), self._reservation_path(), error))

    def _forget_reservation(self) -> None:
        with contextlib.suppress(OSError):
            os.unlink(self._reservation_path())

    def restore_reservation(self) -> None:
        """Take up the reservation that the launcher before this one left in `run/gpu-reservation.json`, when its holder still runs: it keeps its id
        and is renewed by the holder as before (a record whose holder is gone is deleted). The engine stays stopped: a reservation stops it, and the
        previous launcher's engine, if one is left, is `Supervisor.reap_stale`'s. `firemine serve` calls it when it starts, holding the lock of the GPU; an App made for
        anything else (a local command, overgear's own decisions) is not the launcher, and leaves the record alone."""
        try:
            with open(self._reservation_path(), encoding="utf-8") as stream:
                record = json.load(stream)
            held = {"id": record["id"], "by": record["by"], "reason": record["reason"], "ttl_s": record["ttl_s"], "since": record["since"],
                    "pid": record["pid"], "pid_start": record["pid_start"], "late": False}
            alive = supervisor_module.process_alive(held["pid"], held["pid_start"])
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError):
            self._forget_reservation()
            return
        if not alive:
            self._forget_reservation()
            return
        held["granted"] = time.monotonic()
        held["deadline"] = held["granted"] + held["ttl_s"]
        self._reservation = held
        self.log("GPU reservation of %s taken up again after a restart of the launcher: its holder (process %d) runs" % (self._holder(held), held["pid"]))

    @staticmethod
    def _holder(held: dict) -> str:
        """Who holds a reservation and why, as the launcher's log names it: `overgear (series baseline of gemma-4-e4b)`."""
        return "%s (%s)" % (held["by"], held["reason"])

    def _expires(self, held: dict) -> float:
        """The deadline of `held` as a wall-clock time, for the clients; the launcher itself counts with the monotonic clock."""
        return time.time() + (held["deadline"] - time.monotonic())

    def gpu_reservation(self):
        """What /api/status shows of the reservation: who holds it, why, since when and until when. Not its id: that is the
        holder's, and the status is for every reader."""
        with self._reservation_lock:
            held = self._current_reservation()
            return None if held is None else {"by": held["by"], "reason": held["reason"], "since": held["since"],
                                              "expires": self._expires(held)}

    def _gpu_busy(self):
        """(code, message, id) of what keeps a model from loading now: a reservation, a benchmark or a calibration; None if none. The id (the
        reservation's or the job's) tells it from the next one of its kind."""
        with self._reservation_lock:
            held = self._current_reservation()
            if held is not None:
                return "gpu_reserved", "the GPU is reserved by %s: %s" % (held["by"], held["reason"]), held["id"]
        calibrating = self.calibrator.running()  # it runs benchmarks of its own: the calibration is the job that is waited for
        job = (self.calibrator.job() if calibrating else self.bench.job()) or {}
        if calibrating or job.get("state") == "running":
            return "bench_running", "a benchmark or a calibration is running", job.get("id")
        return None

    def reserve_gpu(self, by: str, reason: str, ttl_s: int, pid: int | None = None) -> dict:
        """Hold the GPU for `by` (overgear's measurements): stop the engine and keep every load waiting until `release_gpu`,
        or until `ttl_s` pass without `renew_gpu`. 409 gpu_reserved, media_running or bench_running while another holder or
        a job has the GPU. The engine is stopped under `_switch`, so a load in progress finishes first and is then stopped. The
        /v1 requests in flight (`serving`) finish first, for at most GPU_DRAIN_S: a stream the driver of overgear itself is
        reading when it reserves is not cut; a request that begins after the reservation waits for its end. `pid` is the holder's process: the
        reservation ends when that process does, and is kept past its ttl while the process runs (`_current_reservation`); 400 `bad_request` when
        it is not a running process. 503 `card_stuck` when the card does not answer, before or after that stop."""
        pid_start = None
        if pid is not None:
            pid_start = supervisor_module.start_ticks(pid)
            if not supervisor_module.process_alive(pid, pid_start):
                raise ApiError(400, "bad_request", "pid %d is not a running process" % pid)
        with self._switch:
            self._refuse_stuck_card(self.supervisor.status())
            with self._reservation_lock:
                held = self._current_reservation()
                if held is not None:
                    raise ApiError(409, "gpu_reserved", "the GPU is already reserved by %s: %s" % (held["by"], held["reason"]))
            if self.media.running_model() is not None:  # the jobs that wait yield: no other starts until this holder has the GPU
                self.media.reservation_refused(by)
                raise ApiError(409, "media_running", "a picture or clip is being made; ask again: the queue starts no other "
                               "job until the GPU is reserved")
            if self.calibrator.running() or (self.bench.job() or {}).get("state") == "running":
                raise ApiError(409, "bench_running", "a benchmark or a calibration is running; the GPU cannot be reserved now")
            # the ttl counts from the end of the drain and the stop, which may be slow: until then the deadline leaves room for them
            reservation = {"id": secrets.token_hex(8), "by": by, "reason": reason, "ttl_s": ttl_s, "since": time.time(), "pid": pid, "pid_start": pid_start,
                           "late": False, "granted": time.monotonic(), "deadline": time.monotonic() + GPU_DRAIN_S + self.supervisor.stop_wait_s + ttl_s}
            draining = time.monotonic()
            with self._drained:
                self._reservation = reservation  # before the drain and the stop: no request or start can slip in behind it
                in_flight = self._inflight
                self._drained.wait_for(lambda: self._inflight == 0, GPU_DRAIN_S)  # what is still served after that is cut
                cut = self._inflight
            drained_s = time.monotonic() - draining
            running = self.supervisor.status()
            after = self.supervisor.stop(wait=True, timeout=self.supervisor.stop_wait_s)
            stopped = after["state"] not in supervisor_module.ACTIVE_STATES
            with self._reservation_lock:
                if stopped:
                    reservation["granted"] = time.monotonic()
                    reservation["deadline"] = reservation["granted"] + ttl_s
                    if self._reservation is reservation:  # not already ended: its holder may have died meanwhile
                        self._remember_reservation(reservation)
                elif self._reservation is reservation:
                    self._end_reservation(reservation)
            if not stopped:
                self._refuse_stuck_card(after)
                raise ApiError(502, "stop_failed", "the engine did not stop in time: the GPU is not free")
            self.media.reservation_granted()  # the queue's memory of a refusal is answered
        engine = "none"
        if running["state"] in supervisor_module.ACTIVE_STATES:
            engine = "%s on %s" % (running["model_id"], running["engine"])
        self.log("GPU reserved by %s: /v1 requests: %d drained in %.1f s, %d cut; engine stopped: %s"
                 % (self._holder(reservation), in_flight - cut, drained_s, cut, engine))
        return {"id": reservation["id"], "expires": self._expires(reservation)}

    def renew_gpu(self, reservation_id: str) -> dict:
        """Give the reservation `reservation_id` its whole ttl again. 404 unknown_reservation if it was released or expired."""
        with self._reservation_lock:
            held = self._current_reservation()
            if held is None or held["id"] != reservation_id:
                raise ApiError(404, "unknown_reservation", "no GPU reservation %r: released or expired" % reservation_id)
            if held["late"]:
                held["late"] = False
                self.log("GPU reservation of %s renewed again after %d s without a renewal"
                         % (self._holder(held), time.monotonic() - held["deadline"] + held["ttl_s"]))
            held["deadline"] = time.monotonic() + held["ttl_s"]
            return {"id": held["id"], "expires": self._expires(held)}

    def release_gpu(self, reservation_id: str) -> None:
        with self._reservation_lock:
            held = self._current_reservation()
            if held is None or held["id"] != reservation_id:
                raise ApiError(404, "unknown_reservation", "no GPU reservation %r: released or expired" % reservation_id)
            self._end_reservation(held)
        self.log("GPU released by %s: held %.1f s" % (self._holder(held), time.monotonic() - held["granted"]))

    def check_reservation(self, reservation_id) -> None:
        """Let a job that takes the GPU (an engine start, a benchmark, a calibration) run only for the reservation's holder:
        409 gpu_reserved while one stands and `reservation_id` is not its id; 404 unknown_reservation for an id that stands
        for nothing."""
        with self._reservation_lock:
            held = self._current_reservation()
            if held is not None and held["id"] != reservation_id:
                raise ApiError(409, "gpu_reserved", "the GPU is reserved by %s: %s" % (held["by"], held["reason"]))
            if held is None and reservation_id is not None:
                raise ApiError(404, "unknown_reservation", "no GPU reservation %r: released or expired" % reservation_id)

    def chat_entry(self) -> dict:
        """opencode's provider entry, with the models that a chat can be opened with now (`opencode.provider_entry`)."""
        status = self.supervisor.status()
        return opencode.provider_entry(self.config, self.models(), status["model_id"] if status["state"] == "ready" else None)

    def opencode(self, write: bool) -> dict:
        path = opencode.default_path()
        entry = self.chat_entry()
        if write:
            try:
                opencode.install(path, entry)
            except (opencode.OpencodeError, OSError) as error:
                raise ApiError(409, "opencode_config", str(error)) from error
        terminal = opencode.find_terminal(self.config)
        return {"path": path, "provider": opencode.PROVIDER, "entry": entry,
                "installed": opencode.installed(path, entry), "program": opencode.find_program(self.config),
                "terminal": os.path.basename(terminal[0]) if terminal else None, "recent": self.opencode_folders(),
                "ssh_recent": self._opencode_folders.read().get("ssh") or []}

    def opencode_folders(self) -> list:
        return [folder for folder in self._opencode_folders.read()["folders"] if os.path.isdir(folder)]

    def folders(self, path: str) -> dict:
        """The folder chooser's listing of `path`; without one, of the last folder opencode was opened in, else home."""
        home = os.path.expanduser("~")
        recent = self.opencode_folders()
        try:
            return {**opencode.folders(path or (recent[0] if recent else home)), "home": home}
        except opencode.OpencodeError as error:
            raise ApiError(400, "not_a_folder", str(error)) from error

    def open_opencode(self, folder: str, model) -> dict:
        """Write the provider entry, so opencode lists the registered models, and open opencode in `folder`."""
        folder = self.folders(folder)["path"]
        entry = self.opencode(write=True)["entry"]
        if model is not None and model not in entry["models"]:
            raise ApiError(404, "unknown_model", "no runnable registered model %r" % model)
        program = self._opencode_program()
        terminal = opencode.find_terminal(self.config)
        if not terminal:
            raise ApiError(409, "no_terminal", "no terminal emulator was found; name one in opencode.terminal")
        env = dict(os.environ)
        if self.config.get("api_key"):
            env[opencode.KEY_VARIABLE] = self.config["api_key"]  # the provider entry reads the key from there
        try:
            opencode.launch(program, terminal, folder, model, env)
        except opencode.OpencodeError as error:
            raise ApiError(500, "terminal_failed", str(error)) from error
        self._remember_folder(folder)
        return {"path": folder, "model": model, "terminal": os.path.basename(terminal[0])}

    def open_claude_code(self, folder: str, model) -> dict:
        """Open Claude Code in `folder` in a terminal window, on registered model `model` (when none is named,
        `opencode.default_model`: the brain `claude_code.model`, else the ready one, else the first runnable one) through
        this launcher's /v1/messages. The proxy loads the model on the first request."""
        folder = self.folders(folder)["path"]
        models = self.opencode(write=False)["entry"]["models"]
        if model is None:
            ready = self.supervisor.status()
            model = opencode.default_model(self.config, models, ready["model_id"] if ready["state"] == "ready" else None)
        if model is None or model not in models:
            raise ApiError(404, "unknown_model", "no runnable registered model %r" % model)
        program = opencode.find_claude_code(self.config)
        if not program or not shutil.which(program):
            raise ApiError(409, "claude_code_missing", "Claude Code is not installed (npm install -g @anthropic-ai/claude-code), "
                           "or claude_code.bin in the config does not name it")
        terminal = opencode.find_terminal(self.config)
        if not terminal:
            raise ApiError(409, "no_terminal", "no terminal emulator was found; name one in opencode.terminal")
        base_url = "http://127.0.0.1:%d" % self.config["port"]
        try:
            opencode.launch_claude_code(program, terminal, folder, model, base_url, self.config.get("api_key") or "firemine",
                                        models[model]["limit"]["context"], dict(os.environ),
                                        skip_permissions=bool((self.config.get("claude_code") or {}).get("skip_permissions")))
        except opencode.OpencodeError as error:
            raise ApiError(500, "terminal_failed", str(error)) from error
        self._remember_folder(folder)
        return {"path": folder, "model": model, "terminal": os.path.basename(terminal[0])}

    # ------------------------------------------------------------ speed of the running engine

    LLAMA_SPEED = re.compile(r"(prompt eval|eval) time =\s+[\d.]+ ms /\s+(\d+) tokens? \(.*?([\d.]+) tokens per second\)")
    # a finished request (not a failed one: its time is mostly the prompt) or the progress line of the running one, whose
    # limit reads "max N" or, while a thinking budget applies, "budget B (max N)"
    STRATA_SPEED = re.compile(r"\[strata\] (?:done: (\d+) tokens? in [\d.]+ s \(([\d.]+) tok/s\) \((?!error)"
                              r"|[^\n]*?(\d+) of (?:max \d+|budget \d+ \(max \d+\)) tokens, ([\d.]+) tok/s)")
    # Strata's server divides the tokens of a progress line by at least 0.25 s since the first token (RATE_MIN_SPAN_S), so
    # the line printed just after the first token says "1 of max N tokens, 4.0 tok/s": a span this short is not a rate
    STRATA_MIN_SPAN_S = 0.3
    # the engine's own line for a finished request: the prompt (reused from the cache + read), the answer, the drafts
    STRATA_REQUEST = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ \d+ read in \d+ ms \(([\d.]+) tok/s\), "
                                r"\d+ generated in \d+ ms \([\d.]+ tok/s\)(?:, drafts accepted (\d+) of (\d+))?")
    CONTEXT_FLAGS = ("--max-context", "--ctx-size", "-c", "--ctx")  # Strata's, llama.cpp's two, strata-nemochonk's
    # The line that begins a start in the logs `speed` reads, which every start of a model goes on writing: the supervisor's in the launcher's log of
    # the engine, and the one Strata's server writes in the engine's own log
    START_LINE = re.compile(r"^(?:=== [-\d]{10} [:\d]{8} start|\[strata\] [-\d]{10} [:\d]{8} engine started): ", re.M)

    @staticmethod
    def run_file(argv: list) -> dict:
        """The run file Strata's server reads (--config FILE): the engine's own flags ("args") and the log the engine
        writes ("log"), which is not the server's; {} for another engine or an unreadable file."""
        if "--config" not in argv[:-1]:
            return {}
        try:
            with open(argv[argv.index("--config") + 1]) as stream:
                data = json.load(stream)
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    @classmethod
    def engine_args(cls, argv: list) -> list:
        """The engine's arguments: the command line, and for Strata the "args" of its run file."""
        return list(argv) + [str(a) for a in cls.run_file(argv).get("args") or []]

    @classmethod
    def log_tail(cls, path, size: int = 262144) -> str:
        """The end of a log, from the line of its last start on: at most `size` bytes, which are all the last start's when its line is further back."""
        with open(path, "rb") as stream:
            end = stream.seek(0, os.SEEK_END)
            stream.seek(max(0, end - size))
            text = stream.read().decode("utf-8", "replace")
        starts = [found.start() for found in cls.START_LINE.finditer(text)]
        return text[starts[-1]:] if starts else text

    def speed(self) -> dict:
        """The decode speed of the running engine's latest request, finished or (Strata) in progress, and the prompt
        speed, read from the engine's own log; null before the first request of this start (`log_tail`). `at` is when the log last grew. Also the
        model's name, the context the engine was started with, whether a control vector steers it, and for Strata the
        last prompt's length, how much of it came from the prompt cache and how many drafts were accepted."""
        status = self.supervisor.status()
        argv = self.engine_args(status.get("argv") or [])
        entry = self.registry.get(status["model_id"]) if status.get("model_id") else None
        context = next((argv[i + 1] for i, a in enumerate(argv[:-1]) if a in self.CONTEXT_FLAGS), None)
        out = {"model": status.get("model_id"), "name": entry["name"] if entry else None, "engine": status.get("engine"),
               "state": status["state"], "context": int(context) if context and context.isdigit() else None,
               "steered": any(str(a).startswith("--control-vector") for a in argv),
               "tok_s": None, "tokens": None, "prompt_tok_s": None, "prompt_tokens": None, "reused": None,
               "drafts": None, "at": None}
        path = status.get("log_file")
        if status["state"] != "ready" or not path:
            return out
        try:
            text = self.log_tail(path)
            out["at"] = os.path.getmtime(path)
        except OSError:
            return out
        engine_log = self.run_file(status.get("argv") or []).get("log")
        if engine_log and engine_log != path:  # Strata's per-request line is in the engine's own log
            try:
                text += "\n" + self.log_tail(engine_log)
            except OSError:
                pass
        for match in self.LLAMA_SPEED.finditer(text):
            if match.group(1) == "eval":
                out["tokens"], out["tok_s"] = int(match.group(2)), float(match.group(3))
            else:
                out["prompt_tok_s"] = float(match.group(3))
        for match in self.STRATA_SPEED.finditer(text):
            tokens, rate = int(match.group(1) or match.group(3)), float(match.group(2) or match.group(4))
            if match.group(3) and (rate <= 0 or tokens / rate < self.STRATA_MIN_SPAN_S):
                continue
            out["tokens"], out["tok_s"] = tokens, rate
        for match in self.STRATA_REQUEST.finditer(text):
            out["prompt_tokens"], out["reused"], out["prompt_tok_s"] = int(match.group(1)), int(match.group(2)), float(match.group(3))
            out["drafts"] = [int(match.group(4)), int(match.group(5))] if match.group(4) else None
        return out

    # ------------------------------------------------------------ Claude Code in the browser

    CLAUDE_WEB_ACCESS = ("local", "lan", "public")

    def _claude_web_config(self) -> dict:
        settings = self.config.get("claude_code") or {}
        return {"enabled": bool(settings.get("web", True)), "port": int(settings.get("web_port") or 3001)}

    def _cloudflared(self):
        tunnel = (self.config.get("opencode") or {}).get("cloudflared") or shutil.which("cloudflared", path=opencode.search_path())
        return tunnel if tunnel and shutil.which(tunnel) else None

    def claude_web_view(self) -> dict:
        settings = self._claude_web_config()
        return {"installed": bool(opencode.find_claude_code(self.config)), "enabled": settings["enabled"],
                "cloudflared": bool(self._cloudflared()), "brain": config_module.brain(self.config), **self.claude_terminal.status()}

    def start_claude_web(self) -> None:
        """Open the page for Claude Code with the access that was chosen (loopback only when that needs a password that
        is not set yet). A failure is kept in the view's `error`; the page stays up on loopback when the tunnel fails."""
        settings = self._claude_web_config()
        if not settings["enabled"]:
            return
        access = self.claude_terminal.settings()["access"]
        if access != "local" and not self.claude_terminal.settings()["password_set"]:
            access = "local"
        try:
            self.claude_terminal.start(access, settings["port"], self._cloudflared())
        except (opencode.RemoteError, OSError) as error:
            self.claude_terminal.error = str(error)
            if self.claude_terminal.port is None:
                with contextlib.suppress(opencode.RemoteError, OSError):
                    self.claude_terminal.start("local", settings["port"])

    def set_claude_web(self, access, password) -> dict:
        """Choose who can open the page and/or its password, then apply it (a public address is in the view when its name can be found)."""
        if access is not None and access not in self.CLAUDE_WEB_ACCESS:
            raise ApiError(400, "bad_request", "access is one of %s" % ", ".join(self.CLAUDE_WEB_ACCESS))
        if password is not None:
            try:
                self.claude_terminal.set_password(password)
            except ValueError as error:
                raise ApiError(400, "bad_password", str(error)) from error
        target = access or self.claude_terminal.settings()["access"]
        if target != "local" and not self.claude_terminal.settings()["password_set"]:
            raise ApiError(409, "password_missing", "set a password first: with it anyone who finds the address could open Claude Code")
        if target == "public" and not self._cloudflared():
            raise ApiError(409, "cloudflared_missing", "a public address needs cloudflared; install it or name it in opencode.cloudflared")
        if access is not None:
            self.claude_terminal.set_access(access)
        self.start_claude_web()
        return self.claude_web_view()

    def stop_claude_web(self) -> None:
        self.claude_terminal.stop()

    def _ssh(self) -> tuple:
        """The ssh program and the folder of its shared connections (sockets: the user's alone)."""
        ssh = (self.config.get("opencode") or {}).get("ssh") or shutil.which("ssh")
        if not ssh or not shutil.which(ssh):
            raise ApiError(409, "ssh_missing", "the ssh program was not found; name it in opencode.ssh")
        control_dir = os.path.join(self.config["state_dir"], "ssh")
        os.makedirs(control_dir, mode=0o700, exist_ok=True)
        return ssh, control_dir

    def _terminal(self) -> list:
        terminal = opencode.find_terminal(self.config)
        if not terminal:
            raise ApiError(409, "no_terminal", "no terminal emulator was found; name one in opencode.terminal")
        return terminal

    def _in_terminal(self, terminal: list, command: list) -> None:
        try:
            opencode.open_terminal(terminal, os.path.expanduser("~"), command, keep_on_error=True)
        except opencode.OpencodeError as error:
            raise ApiError(500, "terminal_failed", str(error)) from error

    def ssh_folders(self, target: str, port, path: str) -> dict:
        """The folder chooser's listing of `path` on another computer (its home without one)."""
        ssh, control_dir = self._ssh()
        try:
            return opencode.ssh_folders(ssh, target, port, path, control_dir)
        except opencode.RemoteError as error:
            status = {"ssh_not_connected": 409, "not_a_folder": 400}.get(error.code, 502)
            raise ApiError(status, error.code, str(error)) from error

    def ssh_login(self, target: str, port) -> dict:
        """Log in to another computer in a terminal window, where ssh asks for the password; the connection then
        stays open for the folder chooser and for opencode. Nothing opens when a login is open already."""
        ssh, control_dir = self._ssh()
        if opencode.ssh_connected(ssh, target, port, control_dir):
            return {"target": target, "port": port, "connected": True}
        terminal = self._terminal()
        self._in_terminal(terminal, opencode.ssh_login_command(ssh, target, port, control_dir))
        return {"target": target, "port": port, "connected": False, "terminal": os.path.basename(terminal[0])}

    def open_ssh(self, target: str, port, folder: str, model) -> dict:
        """Open opencode in `folder` of another computer, over ssh in a new terminal window (the password, if the
        other computer asks for one and no login is open, is typed there). The models are this launcher's, reached
        through the connection."""
        entry = self.chat_entry()
        if model is not None and model not in entry["models"]:
            raise ApiError(404, "unknown_model", "no runnable registered model %r" % model)
        ssh, control_dir = self._ssh()
        terminal = self._terminal()
        tunnel_port = 20000 + secrets.randbelow(40000)  # on the other computer, for this connection only
        self._in_terminal(terminal, opencode.ssh_command(ssh, target, port, folder, entry, self.config["port"],
                                                         tunnel_port, control_dir, model))
        self._remember_ssh(target, port, folder)
        return {"target": target, "port": port, "path": folder, "model": model,
                "terminal": os.path.basename(terminal[0]), "tunnel_port": tunnel_port}

    def _remember_folder(self, folder: str) -> None:
        with self._opencode_folders.update() as data:
            data["folders"] = ([folder] + [other for other in data["folders"] if other != folder])[:opencode.RECENT_FOLDERS]

    def _opencode_program(self) -> str:
        program = opencode.find_program(self.config)
        if not program or not shutil.which(program):
            raise ApiError(409, "opencode_missing", "opencode is not installed (npm install -g @opencode/cli), or "
                           "opencode.bin in the config does not name it")
        try:
            opencode.check_version(program)
        except opencode.OpencodeError as error:
            raise ApiError(409, "opencode_too_old", "%s; install the current opencode (npm uninstall -g opencode-ai "
                           "&& npm install -g @opencode/cli: npm refuses the second while opencode 1 is installed)"
                           % error) from error
        return program

    def open_remote(self, folder: str, access: str, target=None, port=None) -> dict:
        """Start opencode's server, with its web page, in `folder`: of this computer, or of computer `target` over ssh
        (through an open login; the page then comes here through a forwarded port)."""
        settings = self.config.get("opencode") or {}
        tunnel = None
        if access == "public":
            tunnel = settings.get("cloudflared") or shutil.which("cloudflared", path=opencode.search_path())
            if not tunnel or not shutil.which(tunnel):
                raise ApiError(409, "cloudflared_missing", "a public address needs cloudflared; install it or name it "
                               "in opencode.cloudflared")
        first_port = int(settings.get("remote_port") or 4096)
        try:
            if target is None:
                folder = self.folders(folder)["path"]
                self.opencode(write=True)
                env = dict(os.environ)
                if self.config.get("api_key"):
                    env[opencode.KEY_VARIABLE] = self.config["api_key"]
                state = self.remote.start(folder, access, first_port, self._opencode_program(), env, tunnel)
                self._remember_folder(folder)
            else:
                ssh, control_dir = self._ssh()
                entry = self.chat_entry()
                there = opencode.ssh_serve(ssh, target, port, folder, entry, self.config["port"], control_dir)
                state = self.remote.start(folder, access, first_port, cloudflared=tunnel, there=there, target=target)
                self._remember_ssh(target, port, folder)
        except opencode.RemoteError as error:
            status = {"remote_running": 409, "ssh_not_connected": 409, "opencode_not_there": 409,
                      "opencode_too_old": 409, "not_a_folder": 400}
            raise ApiError(status.get(error.code, 500), error.code, str(error)) from error
        return state

    def remote_link(self, here: bool) -> dict:
        """A link that signs a browser in to opencode's page (`opencode.Remote.link`)."""
        try:
            return self.remote.link(here)
        except opencode.RemoteError as error:
            raise ApiError(409 if error.code == "remote_not_running" else 502, error.code, str(error)) from error

    def ssh_install(self, target: str, port) -> dict:
        """Run opencode's installer on another computer, through the open login."""
        ssh, control_dir = self._ssh()
        try:
            return {"target": target, "port": port, **opencode.ssh_install(ssh, target, port, control_dir)}
        except opencode.RemoteError as error:
            raise ApiError(409 if error.code == "ssh_not_connected" else 502, error.code, str(error)) from error

    def _remember_ssh(self, target: str, port, folder: str) -> None:
        project = {"target": target, "port": port, "path": folder}
        with self._opencode_folders.update() as data:
            data["ssh"] = ([project] + [other for other in data.get("ssh") or [] if other != project])[:opencode.RECENT_FOLDERS]

    def bench_context(self) -> dict:
        port = self.supervisor.ready_port()
        if port is None or self.media_engine_running():
            raise ApiError(409, "no_engine", "no engine is ready" if port is None else
                           "the image and video engine is running: benchmarks measure language models")
        status = self.supervisor.status()
        hardware = self.hardware_fn()
        return {"port": port, "engine": status["engine"], "model_id": status["model_id"], "hardware": hardware,
                "hardware_key": self.hardware_key(hardware),
                "toolchain": self.toolchain(status["engine"], hardware),
                "launch": self._launches.get(status["model_id"], {"argv": status.get("argv")})}

    def media_engine_running(self) -> bool:
        return self.supervisor.status().get("engine") in ("comfyui", "sdcpp")

    def toolchain(self, engine: str, hardware: dict) -> dict:
        root = self.config["repo_root"]
        adapter = self.adapters.get(engine)
        binary = getattr(adapter, "exe", None) or getattr(adapter, "server_bin", None)
        return {"rocm_version": hardware.get("rocm_version"), "mesa_version": hardware_module.mesa_version(self.root), "python": platform.python_version(),
                "kernel": platform.release(), "firemine_commit": _git(root, "rev-parse", "HEAD"),
                "firemine_dirty": _git(root, "status", "--porcelain", "--untracked-files=no") not in (None, ""),
                "engine_binary": _file_facts(binary)}


def project_address(root: str) -> str | None:
    """The address of the original project, which the page shows (docs/legal/ADDITIONAL-TERMS.md, section 2): the file NOTICE of the repository says it. None when it does not."""
    try:
        with open(os.path.join(root, "NOTICE"), encoding="utf-8") as stream:
            found = ORIGIN_LINE.search(stream.read())
    except OSError:
        return None
    return found.group(1).strip() if found else None


def _git(root: str, *args: str):
    """A git command's output in the repository, or None when git or the repository is missing. A folder above `root` that is a repository of its own is not asked: its commits are not ours."""
    try:
        out = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, timeout=5, env={**os.environ, "GIT_CEILING_DIRECTORIES": os.path.dirname(root)})
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _file_facts(path):
    try:
        stat = os.stat(path)
    except (OSError, TypeError):
        return {"path": path, "exists": False}
    return {"path": path, "exists": True, "size": stat.st_size, "mtime": stat.st_mtime}


def static_path(gui_dir: str, relative: str):
    """The file under gui_dir that `relative` names, or None (no traversal, no hidden files)."""
    parts = relative.split("/")
    if not relative or "\\" in relative or "\x00" in relative or any(p in ("", ".", "..") or p.startswith(".")
                                                                      for p in parts):
        return None
    root = os.path.realpath(gui_dir)
    path = os.path.realpath(os.path.join(root, *parts))
    if os.path.commonpath([root, path]) != root or not os.path.isfile(path):
        return None
    return path


def host_name(header: str) -> str:
    """'[::1]:8080' -> '::1', 'localhost:8080' -> 'localhost'."""
    header = header.strip().lower()
    if header.startswith("["):
        return header[1:header.find("]")] if "]" in header else header
    return header.rsplit(":", 1)[0] if header.count(":") == 1 else header


class Handler(httpbase.RequestHandler):
    server_version = "firemine/" + __version__
    app: App = None
    quiet = True

    def do_GET(self):
        self._handle()

    do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = do_GET

    def log_message(self, fmt, *args):
        if not self.quiet:
            super().log_message(fmt, *args)

    # ------------------------------------------------------------ dispatch

    def _handle(self) -> None:
        self._response_started = False
        try:
            self._check_host()
            if self.command in STATE_CHANGING:
                self._check_origin()
            url = urllib.parse.urlsplit(self.path)
            if url.path == "/v1" or url.path.startswith("/v1/"):
                self._check_key()
                self._proxy()
            elif url.path.startswith("/api/"):
                if (url.path + "/").startswith("/api/overgear/") and self.foreign():
                    raise ApiError(403, "forbidden_origin", "a page of another site may not ask for %s" % url.path)
                self._check_key()
                self._api(url.path, urllib.parse.parse_qs(url.query))
            else:
                self._static(url.path)
        except ApiError as error:
            self._error(error.status, error.code, error.message, error.params)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except ClientGone:
            self.close_connection = True
            self.app.log("%s %s dropped: its client closed the connection while the request waited for the GPU" % (self.command, self.path.split("?")[0]))
        except Exception as error:  # a bug or a broken data file: answer, keep serving, show the traceback
            traceback.print_exc()
            self.close_connection = True
            if not self._response_started:
                with contextlib.suppress(OSError):
                    self._error(500, "internal_error", "%s: %s" % (type(error).__name__, error))

    def _client_gone(self) -> bool:
        """Whether the client has closed its end of the connection: the request is read (its body is `_read_body`), so what the socket has to say is
        the end of the stream, or the next request of a client that pipelines, which is not an end. It is asked while the request waits for the GPU, and
        from another thread while the engine answers it (`proxy.forward`): it reads nothing off the connection."""
        try:
            return self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
        except BlockingIOError:  # nothing to read: the client waits for its answer
            return False
        except OSError:
            return True

    def send_response(self, code, message=None):
        self._response_started = True
        super().send_response(code, message)

    def _check_host(self) -> None:
        allowed = set(LOOPBACK_HOSTS) | {h.lower() for h in self.app.config.get("allowed_hosts") or []}
        if self.app.config["host"] not in ("0.0.0.0", "::", ""):
            allowed.add(self.app.config["host"].lower())
        if host_name(self.headers.get("Host") or "") not in allowed:
            raise ApiError(403, "forbidden_host", "Host %r is not allowed (DNS rebinding protection); add it to "
                           "allowed_hosts" % self.headers.get("Host"))

    def _check_origin(self) -> None:
        origin = self.headers.get("Origin")
        if origin is not None and origin != "http://" + (self.headers.get("Host") or ""):
            raise ApiError(403, "forbidden_origin", "requests from %s are not allowed" % origin)

    def _check_key(self) -> None:
        key = self.app.config.get("api_key")
        if not key:
            return
        bearer = self.headers.get("Authorization") or ""
        given = bearer[7:].strip() if bearer[:7].lower() == "bearer " else self.headers.get("x-api-key") or ""
        if not hmac.compare_digest(given.encode("utf-8"), key.encode("utf-8")):
            raise ApiError(401, "unauthorized", "missing or invalid API key")

    # ------------------------------------------------------------ responses

    def _send(self, status: int, body: bytes, content_type: str, extra=None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in {**SECURITY_HEADERS, **(extra or {})}.items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload) -> None:
        body = b"" if status == 204 else json.dumps(payload).encode("utf-8")
        self._send(status, body, "application/json")

    def _error(self, status: int, code: str, message: str, params=None) -> None:
        self._json(status, {"error": {"code": code, "message": message, "params": params or {}}})

    def _read_body(self, limit: int) -> bytes:
        try:
            return self.read_body(limit)
        except httpbase.BodyError as error:
            raise ApiError(error.status, error.code, str(error)) from error

    def _json_body(self, limit: int = MAX_API_BODY) -> dict:
        raw = self._read_body(limit)
        try:
            data = json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, ValueError):
            raise ApiError(400, "bad_json", "the request body is not JSON") from None
        if not isinstance(data, dict):
            raise ApiError(400, "bad_json", "the request body must be a JSON object")
        return data

    # ------------------------------------------------------------ static files

    def _static(self, path: str) -> None:
        if self.command not in ("GET", "HEAD"):
            raise ApiError(405, "method_not_allowed", "%s %s" % (self.command, path))
        if path == "/health":
            self._json(200, {"ok": True})
            return
        if path in SERVICE_WORKER_PATHS:
            self._send(200, SERVICE_WORKER_RESET, "application/javascript; charset=utf-8")
            return
        if path in ("/", "/index.html"):
            relative = "index.html"
        else:
            relative = path[len("/gui/"):] if path.startswith("/gui/") else None
        file_path = static_path(self.app.gui_dir, urllib.parse.unquote(relative)) if relative else None
        if file_path is None:
            raise ApiError(404, "not_found", "no such file")
        with open(file_path, "rb") as stream:
            body = stream.read()
        content_type = mimetypes.guess_type(file_path)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type in ("application/javascript", "application/json"):
            content_type += "; charset=utf-8"
        self._send(200, body, content_type)

    # ------------------------------------------------------------ API

    ROUTES = [
        ("GET", r"/api/status", "_api_status"),
        ("GET", r"/api/hardware", "_api_hardware"),
        ("GET", r"/api/models", "_api_models"),
        ("POST", r"/api/models", "_api_add_model"),
        ("DELETE", r"/api/models/(?P<model_id>[^/]+)", "_api_remove_model"),
        ("POST", r"/api/classify", "_api_classify"),
        ("GET", r"/api/matrix", "_api_matrix"),
        ("POST", r"/api/engine/start", "_api_start"),
        ("POST", r"/api/engine/stop", "_api_stop"),
        ("GET", r"/api/engine/logs", "_api_logs"),
        ("GET", r"/api/bench", "_api_bench_records"),
        ("POST", r"/api/bench", "_api_bench_start"),
        ("GET", r"/api/bench/job", "_api_bench_job"),
        ("POST", r"/api/calibrate", "_api_calibrate"),
        ("GET", r"/api/calibrate/job", "_api_calibrate_job"),
        ("POST", r"/api/gpu/reserve", "_api_gpu_reserve"),
        ("POST", r"/api/gpu/renew", "_api_gpu_renew"),
        ("POST", r"/api/gpu/release", "_api_gpu_release"),
        ("GET", r"/api/overgear", "_api_overgear"),
        ("POST", r"/api/overgear/(?P<action>[^/]+)", "_api_overgear_press"),
        ("GET", r"/api/opencode", "_api_opencode"),
        ("POST", r"/api/opencode", "_api_opencode_install"),
        ("POST", r"/api/opencode/open", "_api_opencode_open"),
        ("POST", r"/api/claude-code/open", "_api_claude_code_open"),
        ("GET", r"/api/speed", "_api_speed"),
        ("GET", r"/api/claude-web", "_api_claude_web"),
        ("POST", r"/api/claude-web", "_api_claude_web_access"),
        ("POST", r"/api/opencode/ssh", "_api_opencode_ssh"),
        ("POST", r"/api/opencode/ssh/login", "_api_ssh_login"),
        ("POST", r"/api/opencode/ssh/install", "_api_ssh_install"),
        ("POST", r"/api/opencode/ssh/folders", "_api_ssh_folders"),  # it changes nothing, but it runs ssh: only the page may ask (the Origin of a GET is not checked)
        ("GET", r"/api/opencode/remote", "_api_remote"),
        ("POST", r"/api/opencode/remote", "_api_remote_start"),
        ("DELETE", r"/api/opencode/remote", "_api_remote_stop"),
        ("POST", r"/api/opencode/remote/link", "_api_remote_link"),
        ("GET", r"/api/folders", "_api_folders"),
        ("GET", r"/api/media/jobs", "_api_media_jobs"),
        ("POST", r"/api/media/jobs", "_api_media_submit"),
        ("GET", r"/api/media/jobs/(?P<job_id>[0-9a-f]{16})", "_api_media_job"),
        ("POST", r"/api/media/jobs/cancel", "_api_media_cancel"),
        ("POST", r"/api/media/jobs/resume", "_api_media_resume"),
        ("POST", r"/api/media/jobs/dismiss", "_api_media_dismiss"),
        ("GET", r"/api/media/history", "_api_media_history"),
        ("DELETE", r"/api/media/history/(?P<item_id>[0-9a-f]{16})", "_api_media_remove"),
        ("GET", r"/api/media/files/(?P<name>[^/]+)", "_api_media_file"),
    ]

    def _api(self, path: str, query: dict) -> None:
        known_path = False
        for method, pattern, name in self.ROUTES:
            match = re.fullmatch(pattern, path)
            if match:
                known_path = True
                if method == self.command or (method == "GET" and self.command == "HEAD"):
                    getattr(self, name)(query=query, **match.groupdict())
                    return
        if known_path:
            raise ApiError(405, "method_not_allowed", "%s %s" % (self.command, path))
        raise ApiError(404, "not_found", "no such endpoint %s" % path)

    def _api_status(self, query):
        self._json(200, self.app.status())

    def _api_hardware(self, query):
        self._json(200, self.app.hardware_view())

    def _api_models(self, query):
        self._json(200, {"models": self.app.models()})

    def _api_add_model(self, query):
        body = self._json_body()
        path, options = _required_path(body), _model_options(body)
        self._json(201, {"model": self.app.register(path, options)})

    def _api_remove_model(self, query, model_id):
        model_id = urllib.parse.unquote(model_id)
        status = self.app.supervisor.status()
        if status["model_id"] == model_id and status["state"] in supervisor_module.ACTIVE_STATES:
            raise ApiError(409, "model_running", "stop the engine before removing %s" % model_id)
        if not self.app.registry.remove(model_id):
            raise ApiError(404, "unknown_model", "no registered model %r" % model_id)
        self._json(204, None)

    def _api_classify(self, query):
        body = self._json_body()
        descriptor, decision = self.app.classify(_required_path(body), _model_options(body))
        self._json(200, {"descriptor": descriptor, "decision": decision})

    def _api_matrix(self, query):
        models = self.app.models()
        self._json(200, {"hardware": self.app.hardware_fn(), "rows": [m["decision"] for m in models if m["decision"]],
                         "constants": matrix.constants_table()})

    def _api_start(self, query):
        body = self._json_body()
        model_id, engine, options = body.get("model_id"), body.get("engine"), body.get("options") or {}
        if not isinstance(model_id, str) or not isinstance(options, dict) or not isinstance(engine, (str, type(None))):
            raise ApiError(400, "bad_request", 'send {"model_id": str, "engine"?: str, "options"?: {}, "reservation"?: id}')
        reservation = _reservation_id(body, "reservation")
        self.app.check_reservation(reservation)
        busy = self.app.media.busy_model()
        if reservation is None and busy not in (None, model_id):  # the queue keeps the engine for its jobs; a reservation's holder goes first
            raise ApiError(409, "media_running", "pictures or clips are being made or wait in the queue for %s; %s cannot be started now"
                           % (busy, model_id))
        self._json(202, self.app.start_engine(model_id, engine, options))

    def _api_stop(self, query):
        body = self._json_body()
        hold, model_id = body.get("hold_queue", False), body.get("model_id")
        if not isinstance(hold, bool) or not (model_id is None or isinstance(model_id, str) and model_id and not hold):
            raise ApiError(400, "bad_request", 'send {}, {"hold_queue": true} for a person who wants the card: the queue of pictures and '
                                               'clips then waits until it is resumed, or {"model_id": "..."} for a program that is done with the model')
        if model_id is not None:
            self._json(202, {**self.app.let_go(model_id), "queue_held": False})
            return
        self.app.calibrator.cancel()
        held = self.app.media.engine_stop_asked(hold)  # before the stop: the job under it goes back to the queue instead of failing
        self._json(202, {**self.app.supervisor.stop(), "queue_held": held})

    def _api_logs(self, query):
        try:
            tail = int((query.get("tail") or ["200"])[0])
        except ValueError:
            raise ApiError(400, "bad_request", "tail must be a number") from None
        self._json(200, {"lines": self.app.supervisor.logs(max(1, min(tail, 2000)))})

    def _api_bench_records(self, query):
        self._json(200, {"records": self.app.benchdb.records()})

    def _api_bench_start(self, query):
        body = self._json_body()
        suite = body.get("suite") or "quick"
        self.app.check_reservation(_reservation_id(body, "reservation"))
        try:
            job = self.app.bench.start(suite, self.app.bench_context())
        except bench.BenchError as error:
            raise ApiError(409 if error.code == "bench_running" else 400, error.code, str(error)) from error
        self._json(202, {"job": job})

    def _api_bench_job(self, query):
        self._json(200, {"job": self.app.bench.job()})

    def _api_calibrate(self, query):
        body = self._json_body()
        model_id, start, force = body.get("model_id"), body.get("start", True), body.get("force", False)
        engines = body.get("engines")
        listed = engines is None or (isinstance(engines, list) and all(name in self.app.adapters for name in engines))
        given = start if isinstance(start, dict) else None  # the start to measure, in the place of whether to start the engine that is chosen
        asked = isinstance(start, bool) if given is None else "force" not in body and "engines" not in body  # it is always measured, and names its engine
        if not isinstance(model_id, str) or not asked or not isinstance(force, bool) or not listed:
            raise ApiError(400, "bad_request", 'send {"model_id": str, "start"?: bool, "force"?: bool, "engines"?: [engine names], "reservation"?: id}, '
                                               'or {"model_id": str, "start": {"engine": str, "options": object, "config_patch"?: object or null}, "reservation"?: id}')
        self._json(202, {"job": self.app.calibrate(model_id, start is True, force, engines, _reservation_id(body, "reservation"), given)})

    def _api_calibrate_job(self, query):
        self._json(200, {"job": self.app.calibrator.job()})

    def _api_gpu_reserve(self, query):
        body = self._json_body()
        by, reason, ttl_s, pid = body.get("by"), body.get("reason"), body.get("ttl_s", GPU_RESERVE_TTL_S), body.get("pid")
        texts = [text.strip() for text in (by, reason) if isinstance(text, str)]
        if (len(texts) != 2 or not all(texts) or any(len(text) > GPU_RESERVE_TEXT_MAX for text in texts)
                or isinstance(ttl_s, bool) or not isinstance(ttl_s, int) or not 1 <= ttl_s <= GPU_RESERVE_TTL_MAX_S
                or (pid is not None and (isinstance(pid, bool) or not isinstance(pid, int) or pid < 1))):
            raise ApiError(400, "bad_request", 'send {"by": str, "reason": str (each 1 to %d characters), "ttl_s"?: 1 to %d, "pid"?: the holder\'s process id}'
                           % (GPU_RESERVE_TEXT_MAX, GPU_RESERVE_TTL_MAX_S))
        self._json(200, self.app.reserve_gpu(texts[0], texts[1], ttl_s, pid))

    def _api_gpu_renew(self, query):
        self._json(200, self.app.renew_gpu(_reservation_id(self._json_body(), "id", required=True)))

    def _api_gpu_release(self, query):
        self.app.release_gpu(_reservation_id(self._json_body(), "id", required=True))
        self._json(204, None)

    def _api_overgear(self, query):
        self._json(200, self.app.overgear.state())

    def _api_overgear_press(self, query, action):
        try:
            self._json(202, self.app.overgear.press(action, self._json_body()))
        except LinkError as error:
            raise ApiError(error.status, error.code, str(error)) from error

    def _api_opencode(self, query):
        self._json(200, self.app.opencode(write=False))

    def _api_opencode_install(self, query):
        self._json_body()
        self._json(200, self.app.opencode(write=True))

    def _api_opencode_open(self, query):
        body = self._json_body()
        path, model = body.get("path"), body.get("model")
        if not isinstance(path, str) or not path.strip() or not isinstance(model, (str, type(None))):
            raise ApiError(400, "bad_request", 'send {"path": "<folder>", "model"?: "<registered model id>"}')
        self._json(202, self.app.open_opencode(path.strip(), model or None))

    def _api_speed(self, query):
        self._json(200, self.app.speed())

    def _api_claude_web(self, query):
        self._json(200, self.app.claude_web_view())

    def _api_claude_web_access(self, query):
        body = self._json_body()
        self._json(200, self.app.set_claude_web(body.get("access"), body.get("password")))

    def _api_claude_code_open(self, query):
        body = self._json_body()
        path, model = body.get("path"), body.get("model")
        if not isinstance(path, str) or not path.strip() or not isinstance(model, (str, type(None))):
            raise ApiError(400, "bad_request", 'send {"path": "<folder>", "model"?: "<registered model id>"}')
        self._json(202, self.app.open_claude_code(path.strip(), model or None))

    @staticmethod
    def _ssh_target(target, port) -> None:
        """400 unless `target` is user@host (or a host, or a name of ~/.ssh/config) and `port` a port number or None."""
        if not (isinstance(target, str) and opencode.SSH_TARGET.fullmatch(target)
                and (port is None or (isinstance(port, int) and not isinstance(port, bool) and 0 < port < 65536))):
            raise ApiError(400, "bad_request", 'the computer is "user@host" without spaces, the port a number')

    def _api_opencode_ssh(self, query):
        body = self._json_body()
        target, path, port, model = body.get("target"), body.get("path"), body.get("port"), body.get("model")
        self._ssh_target(target, port)
        if not isinstance(path, str) or not path.strip() or "\n" in path or not isinstance(model, (str, type(None))):
            raise ApiError(400, "bad_request", 'send {"target": "user@host", "path": "<folder there>", "port"?: number, '
                           '"model"?: "<registered model id>"}')
        self._json(202, self.app.open_ssh(target, port, path.strip(), model or None))

    def _api_ssh_login(self, query):
        body = self._json_body()
        self._ssh_target(body.get("target"), body.get("port"))
        self._json(202, self.app.ssh_login(body["target"], body.get("port")))

    def _api_ssh_install(self, query):
        body = self._json_body()
        self._ssh_target(body.get("target"), body.get("port"))
        self._json(200, self.app.ssh_install(body["target"], body.get("port")))

    def _api_ssh_folders(self, query):
        body = self._json_body()
        path = body.get("path", "")
        self._ssh_target(body.get("target"), body.get("port"))
        if not isinstance(path, str) or "\n" in path:
            raise ApiError(400, "bad_request", 'send {"target": "user@host", "port"?: number, "path"?: "<folder there>"}')
        self._json(200, self.app.ssh_folders(body["target"], body.get("port"), path.strip()))

    def _api_remote(self, query):
        self._json(200, self.app.remote.status())

    def _api_remote_start(self, query):
        body = self._json_body()
        path, access, target, port = body.get("path"), body.get("access", "local"), body.get("target"), body.get("port")
        if not isinstance(path, str) or not path.strip() or "\n" in path or access not in opencode.REMOTE_ACCESS:
            raise ApiError(400, "bad_request", 'send {"path": "<folder>", "access"?: "local", "lan" or "public", '
                           '"target"?: "user@host", "port"?: number}')
        if target is not None:
            self._ssh_target(target, port)
        self._json(202, self.app.open_remote(path.strip(), access, target, port if target is not None else None))

    def _api_remote_stop(self, query):
        self._json(200, self.app.remote.stop())

    def _api_remote_link(self, query):
        here = self._json_body().get("here", False)
        if not isinstance(here, bool):
            raise ApiError(400, "bad_request", 'send {"here"?: true for this computer, false for another device}')
        self._json(200, self.app.remote_link(here))

    def _api_folders(self, query):
        self._json(200, self.app.folders((query.get("path") or [""])[0]))

    # ------------------------------------------------------------ pictures and clips (mediajobs.py)

    MEDIA_STATUS = {"unknown_model": 404, "not_a_media_model": 400, "bad_params": 400, "queue_full": 409, "not_found": 404,
                    "storage_failed": 507}

    def _api_media_jobs(self, query):
        self._json(200, self.app.media.overview())

    def _api_media_job(self, query, job_id):
        job = self.app.media.job(job_id)
        if job is None:
            raise ApiError(404, "not_found", "no job %s: it may have finished too long ago, or before the launcher started" % job_id)
        self._json(200, {"job": job})

    def _api_media_submit(self, query):
        body = self._json_body(MAX_MEDIA_BODY)
        model_id, params = body.get("model_id"), body.get("params")
        if not isinstance(model_id, str) or not isinstance(params, dict):
            raise ApiError(400, "bad_request", 'send {"model_id": str, "params": {"prompt": str, ...}}')
        try:
            self._json(202, {"job": self.app.media.submit(model_id, params)})
        except mediajobs.MediaError as error:
            raise ApiError(self.MEDIA_STATUS.get(error.code, 409), error.code, str(error)) from error

    def _api_media_cancel(self, query):
        body = self._json_body()
        job_id, everything = body.get("id"), body.get("all", False)
        if not isinstance(everything, bool) or (job_id is not None and (everything or not isinstance(job_id, str)
                                                                         or not re.fullmatch(r"[0-9a-f]{16}", job_id))):
            raise ApiError(400, "bad_request", 'send {} for the running job, {"id": "<job id>"} for one job or {"all": true} '
                           "for every job")
        try:
            self._json(200, {"job": self.app.media.cancel(job_id, everything)})
        except mediajobs.MediaError as error:
            raise ApiError(self.MEDIA_STATUS.get(error.code, 409), error.code, str(error)) from error

    def _api_media_resume(self, query):
        self._json_body()
        self._json(200, self.app.media.resume_queue())

    def _api_media_dismiss(self, query):
        body = self._json_body()
        job_id, everything = body.get("id"), body.get("all", False)
        if everything is not True and (not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{16}", job_id)):
            raise ApiError(400, "bad_request", 'send {"id": "<failed job id>"} or {"all": true}')
        try:
            self.app.media.dismiss(None if everything is True else job_id)
        except mediajobs.MediaError as error:
            raise ApiError(self.MEDIA_STATUS.get(error.code, 409), error.code, str(error)) from error
        self._json(200, self.app.media.overview())

    def _api_media_history(self, query):
        self._json(200, {"items": self.app.media.history()})

    def _api_media_remove(self, query, item_id):
        if not self.app.media.remove(item_id):
            raise ApiError(404, "not_found", "no such picture or clip")
        self._json(204, None)

    def _api_media_file(self, query, name):
        path = self.app.media.file_path(urllib.parse.unquote(name))
        if path is None:
            raise ApiError(404, "not_found", "no such file")
        with open(path, "rb") as stream:
            body = stream.read()
        extra = {"Accept-Ranges": "bytes"}
        if (query.get("download") or [""])[0] == "1":
            extra["Content-Disposition"] = 'attachment; filename="firemine-%s"' % os.path.basename(path)
        # One byte range (RFC 9110): Safari plays a <video> only from a server that answers them
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", (self.headers.get("Range") or "").strip())
        status = 200
        if match and (match.group(1) or match.group(2)):
            size = len(body)
            first, last = match.group(1), match.group(2)
            start = int(first) if first else max(0, size - int(last))
            end = min(size - 1, int(last)) if first and last else size - 1
            if start >= size or start > end:
                self._send(416, b"", "application/octet-stream", {"Content-Range": "bytes */%d" % size})
                return
            body, status = body[start:end + 1], 206
            extra["Content-Range"] = "bytes %d-%d/%d" % (start, end, size)
        self._send(status, body, mediajobs.MIME[os.path.splitext(path)[1]], extra)

    # ------------------------------------------------------------ proxy

    def _proxy(self) -> None:
        body = self._read_body(MAX_PROXY_BODY) if self.command in ("POST", "PUT", "PATCH") else None
        path = self.path.split("?")[0]
        body, dropped = proxy.without_engine_keys(body)
        if dropped:
            self.app.log("/v1 request to %s: dropped the key%s %s, which only the launcher may set for the engine"
                         % (path, "s" if len(dropped) > 1 else "", ", ".join(repr(key)[:80] for key in dropped[:5])))
        if body and self.command == "POST":
            body = proxy.late_system_to_user(path, body)
        wanted = _requested_model(body)
        # `serving` waits while the GPU is reserved (the request is held before its first byte) and counts the request, so that a
        # reservation made while it is streamed lets it finish
        with self.app.serving(wanted if wanted and self.app.registry.get(wanted) is not None else None, self._client_gone):
            port = self.app.supervisor.ready_port()
            if port is not None and self.app.media_engine_running():
                port = None  # the image and video engines (ComfyUI, sd-server) serve no /v1
            if port is None:
                raise ApiError(503, "no_engine", "no engine is ready; start one in the Control Center")
            if (self.app.bench.job() or {}).get("state") == "running":
                raise ApiError(409, "bench_running", "a benchmark is running; other requests would change its result")
            # the words of the effort are the chat template's of the model that answers, once it is ready; it is looked up for such a request only
            if self.command == "POST" and proxy.names_effort(path, body):
                body = proxy.effort_to_template(path, body, self.app.served_efforts())
            headers = proxy.request_headers(self.headers, port, strip_credentials=bool(self.app.config.get("api_key")))
            try:
                if not proxy.forward(self, headers, body, port, self._client_gone):
                    self.close_connection = True  # the client left, as when a write to it fails
            except proxy.BackendUnavailable as error:
                raise ApiError(502, "backend_unavailable", "the engine did not answer: %s" % error) from error
            finally:
                if self.command == "POST":  # not the list of models, which a client may ask for over and over: it uses no card
                    self.app.engine_used_at = time.monotonic()


def _requested_model(body) -> str | None:
    """The "model" of a JSON request body, when it has one."""
    if not body or len(body) > MAX_API_BODY * 64 or not body.lstrip().startswith(b"{"):
        return None
    try:
        model = json.loads(body.decode("utf-8")).get("model")
    except (UnicodeDecodeError, ValueError, AttributeError):
        return None
    return model if isinstance(model, str) and model else None


def _lacking(row: dict) -> list | None:
    """The gates that keep an engine that reads the model from running it when that is only the machine as it is now (all of kind `resource`:
    the memory), which may change by itself: the media queue then tries the job again instead of failing it, and the page says what is
    missing from their `params`. None for any other row."""
    failing = [g for g in row["gates"] if not g["ok"]]
    return failing if failing and all(g["kind"] == "resource" for g in failing) else None


def media_view(info):
    """The Control Center's view of an image or video model: family, kind, companion files and what can be set."""
    if not info:
        return None
    return {"kind": info["kind"], "family": info["family"], "label": info["label"], "engine": info.get("engine"),
            "audio": bool(info.get("audio")), "files": info.get("files") or {}, "problems": info.get("problems") or [],
            "weights": info.get("weights"), "recommended": info.get("recommended"),
            "preferred": bool(media.FAMILIES.get(info["family"], {}).get("preferred")),
            **({"settings": media.params_spec(info["family"], info.get("files") or {})}
               if info["family"] in media.FAMILIES else {})}


def _reservation_id(body: dict, key: str, required: bool = False):
    """The GPU reservation id the request names under `key`; None when it names none."""
    value = body.get(key)
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value:
        raise ApiError(400, "bad_request", 'send {"%s": the reservation id}' % key)
    return value


def _required_path(body: dict) -> str:
    path = body.get("path")
    if not isinstance(path, str) or not path.strip():
        raise ApiError(400, "bad_request", 'send {"path": "<model file>"}')
    return path


def _model_options(body: dict) -> dict:
    pack = body.get("pack_dir")
    if pack is not None and not isinstance(pack, str):
        raise ApiError(400, "bad_request", "pack_dir must be a path")
    return {"pack_dir": pack} if pack else {}


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_server(app: App, host: str, port: int, quiet: bool = True) -> Server:
    handler = type("FiremineHandler", (Handler,), {"app": app, "quiet": quiet})
    server_class = type("Server6", (Server,), {"address_family": socket.AF_INET6}) if ":" in host else Server
    return server_class((host, port), handler)
