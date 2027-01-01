"""The pages of firemine/gui run, with their own HTML and scripts, in the small browser of fake_browser.py: what a click sends to the launcher, and what the
page says of the launcher's answers, which each test gives. What only has to be in a page's text is test_gui.py's."""
import json
import os
import unittest
from datetime import datetime, timedelta

from firemine import httpd, matrix, media

from . import fake_browser

JPEG = "data:image/jpeg;base64,/9j/4A=="


# ---------------------------------------------------------------- the launcher's answers

def status(state: str = "stopped", engine=None, model=None, **more) -> dict:
    """GET /api/status with the engine in this state."""
    return {"version": "test", "builds": {}, "calibration": None, "gpu_reservation": None,
            "engine": {"state": state, "engine": engine, "model_id": model, "started_at": 1.0, **more}}


def refusal(code: str, message: str, http_status: int = 400) -> dict:
    return {"$status": http_status, "error": {"code": code, "message": message, "params": {}}}


def row(context, measured=None) -> dict:
    """An engine of a decision that can run the model, with this context."""
    return {"supported": True, "eligible": True, "runnable": True, "gates": [], "warnings": [], "config": {"max_context": context},
            "estimate": {"decode_tok_s": 30.0, "prefill_tok_s": 300.0, "memory": {"vram_gib": 20.0, "ram_gib": 40.0}},
            "measured": {"suite": "quick", "created_at": 1.0, "decode_tok_s": {"median": measured}} if measured else None}


def model(name: str, engines: dict, choice: str, pending=(), **more) -> dict:
    """A registered model of GET /api/models (httpd.App.model_view); `pending` names the engines a first start would measure."""
    return {"id": name, "name": name, "path": "/m/%s.gguf" % name, "arch": "test", "params": {}, "quant": {}, "total_bytes": 1 << 30, "options": {},
            "error": None, "start": None, "media": None,
            "decision": {"model_id": name, "choice": choice, "basis": "estimate", "engines": engines,
                         "reason": {"code": "estimate_faster", "message": "the fastest by the estimate", "params": {}},
                         "calibration": {"needed": bool(pending), "pending": list(pending)}}, **more}


def media_model(family: str) -> dict:
    """A registered model of this image or video family, its settings those the launcher gives the page."""
    spec = media.FAMILIES[family]
    info = {"kind": spec["kind"], "family": family, "label": spec["label"], "engine": spec["engine"], "audio": spec.get("audio"), "problems": [],
            "files": {role: {"path": "/m/lora.safetensors", "bytes": 1} for role in (spec.get("reference_files") or {}).values()}}
    return model(family, {spec["engine"]: row(None)}, spec["engine"], media=httpd.media_view(info))


def made(family: str, **request) -> dict:
    """What the history keeps of a finished request (mediajobs.MediaJobs)."""
    spec, params = media.FAMILIES[family], media.check_params(family, {"seed": 7, **request})
    return {"id": family, "kind": spec["kind"], "model_id": family, "model_name": spec["label"], "family": family, "label": spec["label"],
            "engine": spec["engine"], "audio": False, "prompt": params["prompt"],
            "params": {key: value for key, value in media.public_params(params).items() if key != "prompt"}, "file": "result.png", "mime": "image/png",
            "bytes": 10, "created_at": 1.0, "timings": {"total_s": 30.0, "load_s": 0.0, "generate_s": 30.0}, "engine_loaded": False}


def ltx_decision(free_gib: float, patches=matrix.COMFYUI_STAGED_PATCHES) -> dict:
    """The matrix's own decision on LTX-2.5, its files as long as the user's, for a RX 7900 XTX with this much RAM free; `patches` the patches of the ComfyUI build:
    with none, the memory gate is the one of every other image and video model."""
    files = {"text_encoder": ("text_encoders/gemma4.gguf", 14961325312), "vae": ("vae/video.safetensors", 1472223346),
             "audio_vae": ("vae/audio.safetensors", 364866540), "upscaler": ("latent_upscale_models/x2.safetensors", 995778752),
             "subject_lora": ("loras/msr.safetensors", 2215094328)}
    d = {"id": "ltx", "bytes": {"files": 22779666816},
         "media": {"engine": "comfyui", "label": "LTX-2.5", "kind": "video", "family": "ltx25", "problems": [],
                   "files": {role: {"path": "/m/" + path, "bytes": size} for role, (path, size) in files.items()}}}
    hardware = {"gpus": [{"index": 0, "vram_total_mib": 24560, "vram_used_mib": None, "display_connected": False, "gfx": "gfx1100"}],
                "ram_total_mib": 60 * 1024, "ram_available_mib": int(free_gib * 1024)}
    return matrix.evaluate(d, hardware, {"comfyui": True}, options={"comfyui_patches": patches}, engines={"comfyui": matrix.ENGINES["comfyui"]})


def answers(*models) -> dict:
    """What the launcher answers on the routes that the Control Center asks by itself."""
    return {"GET /api/status": status(), "GET /api/hardware": {}, "GET /api/models": {"models": list(models)}, "GET /api/opencode": {},
            "GET /api/opencode/remote": {}, "GET /api/claude-web": {}, "GET /api/media/jobs": {"job": None}, "GET /api/media/history": {"items": []},
            "GET /api/bench": {"records": []}, "GET /api/bench/job": {"job": None}, "GET /api/engine/logs": {"lines": []}, "GET /api/overgear": overgear_state()}


def overgear_state(*works: dict, **more) -> dict:
    """GET /api/overgear (overgear_link.Link.state): these works, and nothing else but what `more` says."""
    return {"works": list(works), "paused": None, "reserved": None, "upgrades": [], "press": None, "alarms": [], "mend": None, "night": None, **more}


def broken(engine: str = "strata-q4", text: str = "Il motore di Nano non parte: manca il suo ambiente Python.") -> dict:
    """The alarm of an engine that lost a part (httpd.App.alarms), which a press mends."""
    return {"code": "engine_broken", "about": engine, "text": text, "mend": True}


def repair(state: str, engine: str = "strata-q4") -> dict:
    return {"engine": engine, "state": state, "says": "la riparazione: " + state}


@unittest.skipUnless(fake_browser.NODE, "node, which runs the pages' scripts, is not installed")
class PageTest(unittest.TestCase):
    page = "index.html"

    def setUp(self):
        self.api = answers()

    def do(self, steps: str, **given):
        return fake_browser.run(self.page, self.api, steps, **given)


class OriginTest(PageTest):
    def test_the_page_says_where_the_original_project_is(self):
        for address, link in (("https://example.org/firemine", "https://example.org/firemine"), ("<PROJECT ADDRESS>", None), (None, None)):
            with self.subTest(address):
                self.api["GET /api/status"]["origin"] = address
                seen = self.do("""const origin = document.querySelector("#origin"); return { says: origin.textContent, link: origin.getAttribute("href") };""")
                self.assertEqual((seen["says"], seen["link"]), (address or "—", link))


# ---------------------------------------------------------------- the start of a model

class StartTest(PageTest):
    """The start form and the model cards. A model may carry start options that overgear adopted for it: `start` of GET /api/models is what a start that
    names no engine begins, whatever the matrix chooses (docs/multi-engine.md, "Adopted start options")."""

    ENGINES = {"strata-nemochonk": row(262144, measured=121.9), "llama-next-vulkan": row(131072), "llama-next-hip": row(131072)}
    ADOPTED = {"engine": "strata-nemochonk", "max_context": 1048576}
    REFUSED = {"engine": "strata-nemochonk", "max_context": None, "error": "strata-nemochonk cannot run it: 9.0 GiB of RAM are missing"}

    def registered(self, start) -> None:
        self.api = answers(model("m1", self.ENGINES, "llama-next-vulkan", pending=("llama-next-vulkan", "llama-next-hip"), start=start))
        self.api["POST /api/calibrate"] = {"job": {"id": "c1", "state": "running", "model_id": "m1", "engines": []}}
        self.api["POST /api/engine/start"] = status("starting", "strata-nemochonk", "m1")["engine"]

    def test_a_model_with_an_adopted_start_begins_on_it_with_no_calibration(self):
        self.registered(self.ADOPTED)
        for place in ("#start-btn", ".model-start"):
            with self.subTest(place):
                seen = self.do("""
                    await click(given.place);
                    return { starts: posted("/api/engine/start"), measures: posted("/api/calibrate"), toasts: toasts() };
                """, place=place)
                self.assertEqual((seen["starts"], seen["measures"]), ([{"model_id": "m1"}], []))
                self.assertNotIn("misuro", " ".join(seen["toasts"]))

    def test_the_page_names_the_adopted_engine_and_its_context(self):
        self.registered(self.ADOPTED)
        seen = self.do("""
            const cells = all("#speed-table tbody td");
            return { option: text("#start-model"), hint: text("#start-hint"), card: text(".model-card .verdict"),
                     chosen: all(".model-card .engine-eval[data-chosen=true] h4").map(text),
                     fastest: all("#speed-table td[data-chosen=true]").map(text), context: text(cells[cells.length - 1]) };
        """)
        for place in ("option", "hint", "card"):
            self.assertIn("Strata Mistral 5", seen[place], place)
            self.assertNotIn("llama.cpp", seen[place], place)
        for place in ("hint", "card"):
            self.assertIn("adottato da overgear", seen[place], place)
            self.assertIn("1.048.576 token", seen[place], place)
            self.assertNotIn("sposta nella RAM", seen[place], place)
        self.assertEqual((seen["chosen"], seen["fastest"], seen["context"]), (["Strata Mistral 5"], ["122 token/s"], "1.048.576 token"))

    def test_an_adopted_start_that_has_other_programs_memory_moved_first_says_so(self):
        self.registered({**self.ADOPTED, "makes_room": True})
        seen = self.do("""return { off: $("#start-btn").disabled, hint: text("#start-hint"), card: text(".model-card .verdict") };""")
        self.assertFalse(seen["off"])
        for place in ("hint", "card"):
            self.assertIn("1.048.576 token di contesto. Prima sposta nella RAM del PC la parte della scheda video che gli altri programmi non stanno usando.", seen[place], place)

    def test_a_model_whose_engine_overgear_wrote_is_shown_and_started_with_it(self):
        """It has a name of its own on the page: with none the page would show the engine's identifier."""
        refused = {**row(131072), "supported": False, "eligible": False, "runnable": False}
        self.api = answers(model("m1", {"llama-vulkan": refused, "llama-next-vulkan": refused, "llama-fm-vulkan": row(131072), "llama-fm-hip": row(131072)}, "llama-fm-vulkan"))
        self.api["POST /api/engine/start"] = status("starting", "llama-fm-vulkan", "m1")["engine"]
        seen = self.do("""
            const engines = [...$("#start-engine").options].map((option) => [option.value, option.textContent, option.disabled]);
            const shown = { option: text("#start-model"), hint: text("#start-hint"), card: text(".model-card .verdict") };
            await click("#start-btn");
            return { ...shown, engines, starts: posted("/api/engine/start") };
        """)
        for place in ("option", "hint", "card"):
            self.assertIn("llama.cpp overgear Vulkan", seen[place], place)
        offered = {name: (label, off) for name, label, off in seen["engines"]}
        self.assertEqual((offered["llama-fm-vulkan"], offered["llama-fm-hip"]), (("llama.cpp overgear Vulkan", False), ("llama.cpp overgear HIP", False)))
        self.assertTrue(offered["llama-vulkan"][1] and offered["llama-next-vulkan"][1])
        self.assertEqual(seen["starts"], [{"model_id": "m1"}])

    def test_an_adopted_start_that_would_be_refused_says_why_and_leaves_the_other_engines(self):
        self.registered(self.REFUSED)
        seen = self.do("""
            const automatic = { off: $("#start-btn").disabled, card: $(".model-start").disabled, hint: text("#start-hint"), verdict: text(".model-card .verdict") };
            const engines = [...$("#start-engine").options].map((option) => [option.value, option.disabled]);
            await choose("#start-engine", "llama-next-hip");
            const other = $("#start-btn").disabled;
            await click("#start-btn");
            return { ...automatic, engines, other, starts: posted("/api/engine/start"), measures: posted("/api/calibrate") };
        """)
        self.assertEqual((seen["off"], seen["card"], seen["other"]), (True, True, False))
        for place in ("hint", "verdict"):
            self.assertIn("Strata Mistral 5", seen[place], place)
            self.assertIn("9.0 GiB of RAM are missing", seen[place], place)
        # the adopted engine named by hand is the same start, so it is not offered either
        self.assertEqual(dict(seen["engines"]), {"": False, "strata-nemochonk": True, "llama-next-vulkan": False, "llama-next-hip": False})
        self.assertEqual((seen["starts"], seen["measures"]), ([{"model_id": "m1", "engine": "llama-next-hip"}], []))

    LOST = {"part": "python", "names": [], "changed": [], "text": "Il motore di m1 non parte: manca il suo ambiente Python."}
    BROKEN = {**REFUSED, "error": "strata-nemochonk cannot run it: the engine is broken", "problem": LOST}

    def test_a_model_on_a_broken_engine_cannot_be_started_from_its_card(self):
        self.registered(self.BROKEN)
        self.api["GET /api/overgear"] = overgear_state(alarms=[broken("strata-nemochonk", self.LOST["text"])])
        self.api["POST /api/overgear/mend"] = refusal("overgear_busy", "x", 409)
        seen = self.do("""
            const look = () => ({ says: text(".model-card .model-mend"), off: $(".model-mend button") ? $(".model-mend button").disabled : null });
            const seen = { start: $(".model-start").disabled, verdict: text(".model-card .verdict"), hint: text("#start-hint"), before: look() };
            await click(".model-mend button");
            seen.sent = posted("/api/overgear/mend");
            seen.toasts = toasts();
            for (const state of ["mending", "failed"]) {
                api["GET /api/overgear"] = given[state];
                document.dispatchEvent(new Event("visibilitychange"));
                await settle();
                seen[state] = look();
            }
            api["GET /api/overgear"] = given.whole;
            document.dispatchEvent(new Event("visibilitychange"));
            await settle();
            return { ...seen, hidden: $(".model-mend").hidden };
        """, whole=overgear_state(), **{state: overgear_state(alarms=[broken("strata-nemochonk")], mend=repair(state, "strata-nemochonk")) for state in ("mending", "failed")})
        self.assertTrue(seen["start"])
        for place in ("verdict", "hint"):
            self.assertIn(self.LOST["text"], seen[place], place)
            self.assertNotIn("cannot run", seen[place], place)
        self.assertEqual((seen["before"], seen["sent"]), ({"says": "Sistema adesso", "off": False}, [{"engine": "strata-nemochonk"}]))
        self.assertEqual(seen["toasts"], ["Un momento: overgear sta ancora eseguendo l'ultima richiesta."])
        self.assertEqual((seen["mending"], seen["failed"]), ({"says": "la riparazione: mending", "off": None}, {"says": "Sistema adessola riparazione: failed", "off": False}))
        self.assertTrue(seen["hidden"])

    def test_a_start_that_is_refused_for_a_broken_engine_says_its_sentence(self):
        self.registered(self.ADOPTED)
        said = refusal("engine_not_runnable", "strata-nemochonk cannot run m1")
        for problem, toast in ((self.LOST, self.LOST["text"]), (None, "Il motore scelto non è pronto per questo modello: guarda i controlli nella scheda Modelli.")):
            self.api["POST /api/engine/start"] = {**said, "error": {**said["error"], "params": {"engine": "strata-nemochonk", "resource": None, "problem": problem}}}
            self.assertEqual(self.do('await click("#start-btn"); return toasts();'), [toast])

    def test_a_card_that_does_not_answer_lets_nothing_start(self):
        self.registered(self.ADOPTED)
        words = "La scheda video non risponde: riavvia il PC."
        self.api["GET /api/status"] = status("stuck", "strata-nemochonk", "m1", error=words, exit={"code": None, "signal": 9, "oom_kill": 1, "at": 1.0})
        seen = self.do("""
            return { chips: [text("#top-chip"), text("#engine-chip"), $("#engine-chip").dataset.state], off: [$("#start-btn").disabled, $("#stop-btn").disabled, ...all(".model-start").map((node) => node.disabled)],
                     error: [$("#engine-error").hidden, text("#engine-error-text")], hint: text("#start-hint") };
        """)
        self.assertEqual(seen["chips"], ["Non risponde · Strata Mistral 5", "Non risponde", "stuck"])
        self.assertEqual((seen["off"], seen["error"], seen["hint"]), ([True, True, True], [False, words], words))

    def test_the_models_are_read_again_when_an_engine_breaks_and_when_it_is_mended(self):
        self.registered(self.ADOPTED)
        built = {"builds": {"strata-nemochonk": True, "strata": False}}
        seen = self.do("""
            const reads = (path) => calls.filter((call) => call.path === path).length;
            const seen = [];
            for (const status of given.statuses) {
                const before = [reads("/api/models"), reads("/api/overgear")];
                api["GET /api/status"] = status;
                await advance(4000);
                seen.push([reads("/api/models") - before[0], reads("/api/overgear") - before[1], ...["strata-nemochonk", "strata"].map((name) => text(`[data-fact="build-${name}"]`))]);
            }
            return seen;
        """, statuses=[{**status(), **built, "broken": names} for names in ([], ["strata-nemochonk"], ["strata-nemochonk"], [])])
        self.assertEqual(seen[1:], [[1, 1, "sì, ma non parte", "no, ancora da compilare"], [0, 0, "sì, ma non parte", "no, ancora da compilare"], [1, 1, "sì", "no, ancora da compilare"]])

    def refused_and_accepted(self) -> dict:
        """What the launcher says of a model (GET /api/models) while a program holds the memory that it needs, and after: with a start that overgear adopted, and with none."""
        def without(**more) -> dict:
            return {name: {**row(131072), **more} for name in ("llama-next-vulkan", "llama-next-hip")}

        return {"adopted": [{"models": [model("m1", self.ENGINES, "llama-next-vulkan", start=start)]} for start in (self.REFUSED, self.ADOPTED)],
                "chosen by the matrix": [{"models": [model("m1", without(eligible=False, runnable=False), None)]}, {"models": [model("m1", without(), "llama-next-vulkan")]}]}

    def test_a_refused_start_comes_back_when_the_memory_is_there_again(self):
        """What can start is judged on the memory of the moment the models are read. The button stayed off after the program that held the memory was closed, until the page was loaded again."""
        for name, (refused, accepted) in self.refused_and_accepted().items():
            with self.subTest(name):
                self.registered(None)
                self.api["GET /api/models"] = refused
                seen = self.do("""
                    const look = () => [$("#start-btn").disabled, calls.filter((call) => call.path === "/api/models").length];
                    const seen = { opened: look(), refused: text("#start-hint") };
                    api["GET /api/models"] = given.accepted;
                    await advance(13500);
                    seen.early = look();
                    await advance(1500);
                    seen.back = look();
                    seen.hint = text("#start-hint");
                    await advance(600000);
                    seen.after = look();
                    await click("#start-btn");
                    return { ...seen, starts: posted("/api/engine/start") };
                """, accepted=accepted)
                self.assertIn("non può partire", seen["refused"])
                self.assertEqual((seen["opened"], seen["early"]), ([True, 1], [True, 1]))
                self.assertEqual((seen["back"], seen["after"]), ([False, 2], [False, 2]))  # and nothing is asked again once the start is there
                self.assertNotIn("non può partire", seen["hint"])
                self.assertEqual(seen["starts"], [{"model_id": "m1"}])

    def test_an_old_refusal_is_judged_again_at_once_when_the_page_is_looked_at_again(self):
        refused, accepted = self.refused_and_accepted()["adopted"]
        self.registered(None)
        self.api["GET /api/models"] = refused
        seen = self.do("""
            const asked = () => calls.filter((call) => call.path === "/api/models").length;
            document.hidden = true;
            await advance(3600000);
            const away = asked();
            api["GET /api/models"] = given.accepted;
            document.hidden = false;
            document.dispatchEvent(new Event("visibilitychange"));
            await advance(100);
            return { away, back: asked(), off: $("#start-btn").disabled };
        """, accepted=accepted)
        self.assertEqual(seen, {"away": 1, "back": 2, "off": False})

    def test_the_models_are_read_again_for_a_refusal_on_screen_and_for_nothing_else(self):
        """The launcher judges every model at each reading, and the page draws every model's card again."""
        held = {**status(), "gpu_reservation": {"by": "overgear", "reason": "series s1"}}
        for name, start, now, steps in (("nothing is refused", self.ADOPTED, status(), ""), ("another tab is on screen", self.REFUSED, status(), 'await click("#tab-log");'),
                                        ("an engine is on", self.REFUSED, status("ready", "llama-vulkan", "m2"), ""), ("the GPU is reserved", self.REFUSED, held, "")):
            with self.subTest(name):
                self.registered(start)
                self.api["GET /api/status"] = now
                self.assertEqual(self.do(steps + 'await advance(60000); return calls.filter((call) => call.path === "/api/models").length;'), 1)

    def test_a_model_without_one_is_measured_the_first_time(self):
        self.registered(None)
        seen = self.do("""
            const hint = text("#start-hint");
            await click("#start-btn");
            return { hint, starts: posted("/api/engine/start"), measures: posted("/api/calibrate"), toasts: toasts() };
        """)
        self.assertIn("llama.cpp next Vulkan", seen["hint"])
        self.assertEqual((seen["starts"], seen["measures"]), ([], [{"model_id": "m1"}]))
        self.assertIn("misuro ogni motore", " ".join(seen["toasts"]))

    def test_a_calibration_says_what_it_starts_at_its_end(self):
        for start, said in ((None, "poi avvio il più veloce"), (self.ADOPTED, "poi avvio Strata Mistral 5")):
            with self.subTest(said):
                self.registered(start)
                self.api["GET /api/status"]["calibration"] = {"id": "c1", "state": "running", "model_id": "m1", "then_start": True, "engines": []}
                self.assertIn(said, self.do('await advance(1500); return text("#calibration-title");'))

    def test_the_matrix_tab_says_that_the_model_starts_elsewhere(self):
        for start, said in ((None, False), (self.ADOPTED, True)):
            with self.subTest(said):
                self.registered(start)
                decision = self.api["GET /api/models"]["models"][0]["decision"]
                self.api["GET /api/matrix"] = {"rows": [decision], "constants": [], "hardware": {}}
                seen = self.do('await click("#tab-matrix"); return { detail: text("#matrix-detail"), verdict: text("#matrix-detail .verdict") };')
                self.assertEqual("Strata Mistral 5, l'avvio adottato da overgear" in seen["detail"], said)
                self.assertIn("llama.cpp next Vulkan", seen["verdict"])  # the matrix's own choice, which the tab is about

    def test_refused_start_options_say_what_was_wrong(self):
        self.registered(None)
        self.api["POST /api/engine/start"] = refusal("bad_options", "max_context 1048576 does not fit: 900000 fit")
        toast = self.do("""
            await choose("#start-engine", "llama-next-hip");
            await click("#start-btn");
            return toasts().pop();
        """)
        self.assertIn("max_context 1048576 does not fit: 900000 fit", toast)


# ---------------------------------------------------------------- the tabs

class TabsTest(PageTest):
    TABS = ["overview", "models", "opencode", "matrix", "images", "video", "bench", "log"]

    @staticmethod
    def on(name: str) -> list:
        """The tab that has the focus: chosen, the only one that Tab reaches, with its panel alone on screen."""
        return [name, "true", 0, "panel-" + name]

    def test_the_page_opens_on_the_overview_and_the_keys_go_through_every_tab_and_round(self):
        """An address that names no tab of the page changes nothing."""
        for address in ("", "#none"):
            with self.subTest(address=address):
                seen = self.do("""
                    location.hash = given.address;
                    await settle();
                    const tabs = all("[role=tab]"), shown = () => all("[role=tabpanel]").filter((panel) => !panel.hidden).map((panel) => panel.id).join();
                    const focused = () => { const one = document.activeElement; return [one.dataset.tab, one.getAttribute("aria-selected"), one.tabIndex, shown()]; };
                    const press = async (key) => {
                        const event = Object.assign(new Event("keydown", { bubbles: true }), { key });
                        document.activeElement.dispatchEvent(event);
                        await settle();
                        return focused();
                    };
                    const first = shown();
                    tabs[0].focus();
                    const right = [];
                    for (const _ of tabs) right.push(await press("ArrowRight"));
                    return { first, right, left: await press("ArrowLeft"), home: await press("Home"), end: await press("End"),
                             reached: tabs.filter((tab) => tab.tabIndex === 0).map((tab) => tab.dataset.tab) };
                """, address=address)
                self.assertEqual(seen, {"first": "panel-overview", "right": [self.on(name) for name in self.TABS[1:] + self.TABS[:1]],
                                        "left": self.on("log"), "home": self.on("overview"), "end": self.on("log"), "reached": ["log"]})


# ---------------------------------------------------------------- the engine of pictures and clips

class PictureEngineTest(PageTest):
    """ComfyUI and stable-diffusion.cpp serve no /v1 and cannot be measured: ready, they are no engine for the Benchmark, and the page does not say that a model can answer."""

    def ready(self, engine: str) -> dict:
        self.api["GET /api/status"] = status("starting", engine, "m1")
        return self.do("""
            api["GET /api/status"] = given.ready;
            await advance(1500);
            return { said: text("#bench-hint"), start: !$("#bench-start").disabled, toasts: toasts() };
        """, ready=status("ready", engine, "m1"))

    def test_the_engines_of_pictures_and_clips_do_not_open_the_benchmark(self):
        for engine in sorted({spec["engine"] for spec in media.FAMILIES.values()}):
            with self.subTest(engine):
                seen = self.ready(engine)
                self.assertFalse(seen["start"])
                self.assertNotIn("può rispondere", " ".join(seen["toasts"]))
                self.assertIn("immagini e video", seen["said"])

    def test_a_language_engine_opens_it(self):
        seen = self.ready("llama-vulkan")
        self.assertTrue(seen["start"])
        self.assertIn("llama.cpp Vulkan è pronto: il modello può rispondere.", seen["toasts"])


class MemoryGateTest(PageTest):
    """The memory gate of an image or video model says in Italian, from its params, the free RAM it needs, the free RAM there is and, refused, about how much to free: with a ComfyUI
    built with ComfyUI-GGUF 0004 and 0005 part by part for LTX-2.5, else by the size of the files. The row is the matrix's own."""

    def seen(self, free_gib: float, **build) -> dict:
        self.api = answers({**model("ltx", {}, "comfyui"), "decision": ltx_decision(free_gib, **build)})
        return self.shown()

    def shown(self) -> dict:
        return self.do("""
            const check = all(".model-card .engine-eval .check").find((item) => text(item).includes("VRAM e RAM bastano per il modello"));
            return { italian: check ? text(check.querySelector(".detail-it")) : null, english: check ? text(check.querySelector(".detail-en")) : null,
                     ok: check ? check.dataset.ok : null };
        """)

    def test_a_refusal_says_in_italian_what_is_needed_what_is_free_and_how_much_to_free(self):
        seen = self.seen(14.2)
        self.assertEqual(seen["ok"], "false")
        self.assertEqual(seen["italian"], "Servono 22,1 GiB di RAM libera (8 del motore + 2,1 della LoRA + 4 di cache dei file + 8 da lasciare), ce ne sono "
                                          "14,2: chiudi programmi per circa 7,9 GiB (il motore acceso è già contato come fermo)")
        self.assertIn("needs 22.1 GiB of free RAM", seen["english"])  # the launcher's own words stay beside it

    def test_a_pass_says_what_is_needed_and_what_is_free(self):
        seen = self.seen(30.0)
        self.assertEqual(seen["ok"], "true")
        self.assertEqual(seen["italian"], "Servono 22,1 GiB di RAM libera (8 del motore + 2,1 della LoRA + 4 di cache dei file + 8 da lasciare), ce ne sono 30,0.")

    def test_the_rule_of_every_other_model_counts_the_files_that_do_not_fit_in_the_card(self):
        for free, ok, end in ((16.5, "false", "8,5: chiudi programmi per circa 7,9 GiB (il motore acceso è già contato come fermo)"), (30.0, "true", "22,0.")):
            with self.subTest(free=free):
                seen = self.seen(free, patches=frozenset())
                self.assertEqual((seen["ok"], seen["italian"]), (ok, "Servono 16,4 GiB di RAM libera per i file che non stanno nella scheda video (39,9 in tutto, "
                                                                     "23,5 nella scheda), ce ne sono " + end))

    def test_what_other_programs_hold_of_the_card_is_said_in_italian(self):
        decision = ltx_decision(30.0)
        gate = next(gate for gate in decision["engines"]["comfyui"]["gates"] if gate["code"] == "memory")
        for holders, names in (([{"name": "cosmic-comp", "vram_mib": 512}, {"name": "code", "vram_mib": 90}], " (i più grandi: cosmic-comp 512 MiB, code 90 MiB)"), ([], "")):
            with self.subTest(holders=holders):
                gate["params"].update(held_mib=958, holders=holders)
                self.api = answers({**model("ltx", {}, "comfyui"), "decision": decision})
                self.assertTrue(self.shown()["italian"].endswith("ce ne sono 30,0. Altri programmi occupano 958 MiB della scheda video%s." % names))


# ---------------------------------------------------------------- what overgear does

def ago(**time) -> str:
    """The time this long ago, as overgear and the launcher write one."""
    return (datetime.now().astimezone() - timedelta(**time)).isoformat(timespec="seconds")


class OvergearStripTest(PageTest):
    """The strip under the tabs that says what overgear does, with the button that stops it or lets it go on (gui/overgear.js)."""

    # what the strip shows: its words, and its button's when it has one
    LOOK = """
        const look = () => {
            const button = $("#og-strip button");
            return $("#og-strip").hidden ? null : { says: text("#og-strip p"), button: button.hidden ? null : text(button), off: button.disabled };
        };
        const asked = () => calls.filter((call) => call.path === "/api/overgear").length;
    """

    def setUp(self):
        super().setUp()
        self.series = {"kind": "series", "name": "nano", "says": "confronto delle velocità", "since": ago(hours=2, minutes=10, seconds=2)}
        self.adoption = {"kind": "adopt", "name": "nano", "says": "installazione del modello", "since": ago(minutes=3, seconds=2)}

    @staticmethod
    def press(action: str, running: bool = True, code=None, says=None, **time) -> dict:
        return {"action": action, "at": ago(**time), "running": running, "code": code, "says": says}

    def look(self, *works: dict, **more):
        self.api["GET /api/overgear"] = overgear_state(*works, **more)
        return self.do(self.LOOK + "return look();")

    def test_a_work_shows_its_words_and_ferma_posts_a_pause(self):
        self.api["GET /api/overgear"] = overgear_state(self.series)
        self.api["POST /api/overgear/pause"] = overgear_state(self.series, press=self.press("pause"))
        seen = self.do(self.LOOK + """
            const seen = { works: look() };
            $("#og-strip button").click();
            seen.pressed = look();
            await settle();
            seen.pausing = look();
            api["GET /api/overgear"] = given.paused;
            await advance(1000);
            return { ...seen, paused: look(), sent: posted("/api/overgear/pause") };
        """, paused=overgear_state(paused=ago(), press=self.press("pause", False, 0, "overgear è fermo: la scheda video è libera.")))
        words = "overgear lavora: confronto delle velocità (nano), da 2 h 10 min"
        self.assertEqual(seen["works"], {"says": words, "button": "Ferma", "off": False})
        self.assertEqual(seen["pressed"], {"says": words, "button": "Ferma", "off": True})  # a second press has nothing to press
        self.assertEqual(seen["pausing"], {"says": "overgear si ferma…", "button": None, "off": False})
        self.assertRegex(seen["paused"]["says"], r"^overgear è fermo dalle \d\d:\d\d\.$")
        self.assertEqual((seen["paused"]["button"], seen["sent"]), ("Continua", [None]))

    def test_the_other_works_are_counted_and_the_time_is_said_in_words(self):
        for works, end in (([self.adoption], "da 3 min"), ([{**self.adoption, "since": ago(seconds=5)}], "da meno di un minuto"), ([{**self.adoption, "since": None}], "(nano)"),
                           ([self.series, self.adoption], "da 2 h 10 min e un altro lavoro"), ([self.series, self.adoption, self.adoption], "da 2 h 10 min e altri 2 lavori")):
            with self.subTest(end):
                self.assertTrue(self.look(*works)["says"].endswith(end))

    def test_a_pause_shows_since_when_and_continua_posts_a_resume(self):
        for days, form in ((0, "dalle %H:%M"), (3, "dal %d/%m alle %H:%M")):
            then = datetime.now().replace(hour=21, minute=40) - timedelta(days=days)
            at, since = then.astimezone().isoformat(timespec="seconds"), then.strftime(form)
            with self.subTest(since):
                self.api["GET /api/overgear"] = overgear_state(paused=at)
                self.api["POST /api/overgear/resume"] = overgear_state(paused=at, press=self.press("resume"))
                seen = self.do(self.LOOK + """
                    const before = look();
                    await click("#og-strip button");
                    return { before, after: look(), sent: posted("/api/overgear/resume") };
                """)
                self.assertEqual(seen, {"before": {"says": "overgear è fermo %s." % since, "button": "Continua", "off": False},
                                        "after": {"says": "overgear riprende…", "button": None, "off": False}, "sent": [None]})

    def test_an_adoption_is_finished_first(self):
        for works in ([self.adoption], [self.series, self.adoption]):
            self.assertEqual(self.look(*works, press=self.press("pause")), {"says": "overgear finisce l'installazione, poi si ferma.", "button": None, "off": False})

    def test_the_button_starts_a_night_and_its_page_is_text(self):
        page = "# Cosa ha fatto overgear da solo\n\n<b>Nano</b>: u2 100,0 tok/s, prima 90,0.\n"
        night = {"id": "n3", "state": "done", "says": "Ho provato 1 cosa: 1 più veloce.", "text": page, "undo": []}
        self.api["GET /api/overgear"] = overgear_state(night=night)
        self.api["POST /api/overgear/night"] = overgear_state(night=night, press=self.press("night"))
        seen = self.do("""
            const box = $("#og-night"), [seek] = box.querySelectorAll("button"), page = $("#og-night details");
            const seen = { says: text("#og-night .og-doing"), button: text(seek), title: text("#og-night summary"), open: page.open, page: $("#og-night pre").textContent, bold: box.querySelectorAll("b").length };
            seek.click();
            await settle();
            return { ...seen, sent: posted("/api/overgear/night"), off: seek.disabled };
        """)
        self.assertEqual(seen, {"says": night["says"], "button": "Cerca più velocità adesso", "title": "Cosa ha fatto overgear da solo", "open": False, "page": page, "bold": 0, "sent": [None], "off": True})

    def test_the_button_takes_one_repair_back(self):
        undo = [{"night": "n%d" % number, "step": number + 1, "says": "Corregge il conto %d." % number} for number in (3, 2)]
        night = {"id": "n3", "state": "done", "says": "Ho provato 1 cosa.", "text": "# x\n", "undo": undo}
        self.api["GET /api/overgear"] = overgear_state(night=night)
        self.api["POST /api/overgear/undo"] = overgear_state(night={**night, "undo": undo[:1]}, press=self.press("undo", False, 0, "Ho tolto la riparazione: vale dal prossimo riavvio del PC."))
        seen = self.do("""
            const lines = () => [...document.querySelectorAll("#og-night .og-undos .og-line")].map((line) => [text(line.querySelector("p")), text(line.querySelector("button"))]);
            const before = lines();
            document.querySelectorAll("#og-night .og-undos button")[1].click();
            await settle();
            return { before, after: lines(), sent: posted("/api/overgear/undo"), says: text("#og-night [role=status]") };
        """)
        self.assertEqual(seen, {"before": [["Corregge il conto 3.", "Torna indietro"], ["Corregge il conto 2.", "Torna indietro"]], "after": [["Corregge il conto 3.", "Torna indietro"]],
                                "sent": [{"night": "n2", "step": 3}], "says": "Ho tolto la riparazione: vale dal prossimo riavvio del PC."})

    def test_overgears_reservation_is_not_shown_twice(self):
        held = {**status(), "gpu_reservation": {"by": "overgear", "reason": "overgear machine"}}
        seen = self.do(self.LOOK + """
            const page = () => ({ strip: look(), banner: $("#gpu-banner").hidden ? null : text("#gpu-banner"), asked: asked() });
            const seen = [page()];
            for (const [answer, now] of given.times) { // each time the status is read, long before the strip would ask by itself
                api["GET /api/overgear"] = answer;
                api["GET /api/status"] = now;
                await advance(1500);
                seen.push(page());
            }
            return seen;
        """, times=[(overgear_state(reserved="overgear machine"), held), (overgear_state(), status()),
                    (overgear_state(), {**status(), "gpu_reservation": {"by": "un altro", "reason": "la sua prova"}})])
        self.assertEqual(seen, [{"strip": None, "banner": None, "asked": 1},
                                {"strip": {"says": "overgear usa la scheda video: overgear machine", "button": "Ferma", "off": False}, "banner": None, "asked": 2},
                                {"strip": None, "banner": None, "asked": 3},
                                {"strip": None, "banner": "GPU riservata da un altro: la sua prova", "asked": 3}])

    def test_a_failed_press_says_why_and_keeps_the_button(self):
        why = "la scheda video è ancora usata da un comando avviato a mano (overgear machine): fermalo nella finestra da cui è partito"
        seen = self.look(reserved="overgear machine", press=self.press("pause", False, 1, why, minutes=9))
        self.assertEqual(seen, {"says": "overgear usa la scheda video: overgear machine Non ci sono riuscito: " + why, "button": "Ferma", "off": False})
        self.assertEqual(self.look(self.series, press=self.press("pause", False, None, None))["says"].count("Non ci sono riuscito."), 1)
        for old in (self.press("pause", False, 1, why, minutes=11), self.press("pause", False, 0, "overgear è fermo: la scheda video è libera.")):
            self.assertNotIn("Non ci sono riuscito", self.look(self.series, press=old)["says"])

    def test_what_overgear_does_is_told_before_what_is_paused(self):
        """More than one line may be true: a resume starts one work and leaves another paused, and he must be able to stop the one that runs."""
        lines = [({"press": self.press("resume")}, "overgear riprende…", None), ({"works": [self.series]}, "overgear lavora: confronto delle velocità (nano), da 2 h 10 min", "Ferma"),
                 ({"reserved": "overgear machine"}, "overgear usa la scheda video: overgear machine", "Ferma"), ({"paused": ago(hours=3)}, "overgear è fermo dal", "Continua")]
        for first, (_, says, button) in enumerate(lines):
            with self.subTest(says):
                seen = self.look(**{name: value for line, _, _ in lines[first:] for name, value in line.items()})
                self.assertTrue(seen["says"].startswith(says), seen)
                self.assertEqual(seen["button"], button)

    def test_a_pause_that_failed_is_not_told_once_overgear_has_stopped(self):
        """The two reasons of `overgear pause`: he stopped the command, as he was asked to; the job died just after the two minutes. Beside `Continua` both are false."""
        for why in ("la scheda video è ancora usata da un comando avviato a mano (overgear machine): fermalo nella finestra da cui è partito", "nano non si è fermato in due minuti: premi di nuovo Ferma"):
            with self.subTest(why):
                seen = self.look(paused=ago(minutes=4), press=self.press("pause", False, 1, why, minutes=2))
                self.assertRegex(seen["says"], r"^overgear è fermo dal.* \d\d:\d\d\.$")
                self.assertEqual(seen["button"], "Continua")

    def test_a_resume_that_failed_says_why_as_long_as_it_may_be_pressed_again(self):
        why = "nano non è ripartito: the arm file s1.json is missing"
        failed = self.press("resume", False, 1, why, minutes=2)
        self.assertRegex(self.look(paused=ago(minutes=4), press=failed)["says"], r"^overgear è fermo dal.* Non ci sono riuscito: %s$" % why)
        self.assertTrue(self.look(self.adoption, paused=ago(minutes=4), press=failed)["says"].endswith(" Non ci sono riuscito: " + why))  # one work of two began again

    def test_a_press_that_is_refused_says_why_and_keeps_the_button(self):
        """The first is a press while the other page's program runs; the second a launcher that is down."""
        works, busy = overgear_state(self.series), "Un momento: overgear sta ancora eseguendo l'ultima richiesta."
        self.api["GET /api/overgear"] = works
        self.api["POST /api/overgear/pause"] = refusal("overgear_busy", "overgear is still at the last request", 409)
        seen = self.do(self.LOOK + """
            api["GET /api/overgear"] = given.pausing;
            await click("#og-strip button");
            const pausing = look();
            api["GET /api/overgear"] = given.works;
            await advance(1000);
            const over = look();
            api["POST /api/overgear/pause"] = null;
            await click("#og-strip button");
            const down = look();
            await advance(5000);
            const still = look();
            api["GET /api/overgear"] = given.stopped;
            await advance(5000);
            const stopped = look();
            api["GET /api/overgear"] = { ...given.works, press: { ...given.pausing.press, at: new Date(Date.now() + 1000).toISOString(), running: false, code: 0 } };
            await advance(5000);
            return { pausing, over, down, still, stopped, later: look() };
        """, works=works, pausing=overgear_state(self.series, press=self.press("pause")), stopped=overgear_state(paused=ago()))
        words = "overgear lavora: confronto delle velocità (nano), da 2 h 10 min"
        self.assertEqual(seen["pausing"], {"says": "overgear si ferma… " + busy, "button": None, "off": False})
        self.assertEqual(seen["over"], {"says": words, "button": "Ferma", "off": False})
        self.assertEqual(seen["down"], {"says": words + " Non ci sono riuscito: il launcher non risponde.", "button": "Ferma", "off": False})
        self.assertEqual((seen["still"], seen["later"]["says"]), (seen["down"], words))  # until a press works, from here or from the other page
        self.assertRegex(seen["stopped"]["says"], r"^overgear è fermo dal.* \d\d:\d\d\.$")  # or overgear has stopped without one: from a terminal

    def test_a_page_that_was_told_to_wait_says_nothing_of_the_next_press(self):
        """This page pressed while the pause that another page asked for ran; an hour later the other presses `Continua`, and this one, still open, has asked for nothing."""
        self.api["GET /api/overgear"] = overgear_state(self.series)
        self.api["POST /api/overgear/pause"] = refusal("overgear_busy", "overgear is still at the last press", 409)
        seen = self.do(self.LOOK + """
            const [pausing, ...later] = given.times;
            api["GET /api/overgear"] = pausing;
            await click("#og-strip button");
            const seen = [look().says];
            for (const answer of later) {
                api["GET /api/overgear"] = answer;
                await advance(5000);
                seen.push(look().says);
            }
            return seen;
        """, times=[overgear_state(self.series, press=self.press("pause", seconds=30)), overgear_state(paused=ago(), press=self.press("pause", False, 0, "overgear è fermo: la scheda video è libera.")),
                    overgear_state(paused=ago(), press=self.press("resume", hours=-1))])
        self.assertEqual((seen[0], seen[2]), ("overgear si ferma… Un momento: overgear sta ancora eseguendo l'ultima richiesta.", "overgear riprende…"))

    def test_an_old_answer_does_not_bring_back_what_a_press_changed(self):
        """The state is asked for all the time: a request may be under way when he presses, and be answered after the press."""
        self.api["GET /api/overgear"] = overgear_state(self.series)
        self.api["POST /api/overgear/pause"] = overgear_state(self.series, press=self.press("pause"))
        seen = self.do(self.LOOK + """
            const { fetch } = window;
            const answer = {};
            window.fetch = async (path, init) => {
                const response = await fetch(path, init);
                if (path.startsWith("/api/overgear")) await new Promise((go) => { answer[init.method] = go; });
                return response;
            };
            await advance(5000);
            await click("#og-strip button");
            const before = asked();
            document.dispatchEvent(new Event("visibilitychange"));
            await settle();
            const seen = { off: look().off, more: asked() - before };
            answer.POST();
            await settle();
            seen.pressed = look().says;
            answer.GET();
            await settle();
            return { ...seen, late: look().says };
        """)
        self.assertEqual(seen, {"off": True, "more": 0, "pressed": "overgear si ferma…", "late": "overgear si ferma…"})

    def test_the_strip_comes_with_the_key_that_the_launcher_asks_for(self):
        self.api["GET /api/status"] = self.api["GET /api/overgear"] = refusal("unauthorized", "missing or invalid API key", 401)
        seen = self.do(self.LOOK + """
            const before = look();
            api["GET /api/status"] = given.status;
            api["GET /api/overgear"] = given.works;
            await type("#api-key", "sesamo");
            await submit("#key-banner");
            return [before, look().button];
        """, status=status(), works=overgear_state(self.series))
        self.assertEqual(seen, [None, "Ferma"])

    def test_nothing_to_say_shows_nothing(self):
        self.assertIsNone(self.look())
        self.assertIsNone(self.look(press=self.press("pause", False, 0, "Nessun lavoro di overgear è in corso.")))
        self.api["GET /api/overgear"] = None  # a launcher that is down
        self.assertIsNone(self.do(self.LOOK + "return look();"))

    def test_the_strip_is_asked_for_as_often_as_it_changes(self):
        """A launcher that does not answer for a moment changes nothing of what is shown, and a page that nobody looks at asks for nothing."""
        pausing = overgear_state(self.series, press=self.press("pause"))
        seen = self.do(self.LOOK + """
            const during = async (answer, ms) => {
                api["GET /api/overgear"] = answer;
                document.dispatchEvent(new Event("visibilitychange")); // looked at again: it asks at once
                await settle();
                const before = asked();
                await advance(ms);
                return asked() - before;
            };
            const seen = { nothing: await during(given.nothing, 120000), works: await during(given.works, 10000), press: await during(given.pausing, 5000) };
            seen.down = await during(null, 5000);
            seen.shown = look().says;
            document.hidden = true;
            seen.hidden = await during(given.works, 3600000);
            document.hidden = false;
            document.dispatchEvent(new Event("visibilitychange"));
            await settle();
            return { ...seen, back: look().button };
        """, nothing=overgear_state(), works=overgear_state(self.series), pausing=pausing)
        self.assertEqual(seen, {"nothing": 2, "works": 2, "press": 5, "down": 5, "shown": "overgear si ferma…", "hidden": 0, "back": "Ferma"})

    def test_the_log_makes_room_for_the_strip(self):
        """It fills the window under what is above it, which any strip under the tabs changes.

        One pixel more than `offsetTop`, which is rounded: on a scaled screen a part of a pixel too little gives the page a scroll bar, that makes the strip one line longer, that takes the bar away, at every frame."""
        seen = self.do("""
            const style = document.documentElement.style;
            $("#chrome").offsetHeight = 112;
            const seen = [];
            for (const strip of ["#chrome", ...all(".banner")]) {
                $("#main").offsetTop += 70;
                resized(strip);
                seen.push([style["--header-h"], style["--above-h"]]);
            }
            return seen;
        """)
        self.assertEqual(seen, [["112px", "%dpx" % (70 * number + 1)] for number in range(1, 6)])  # the header and the four strips
        with open(os.path.join(fake_browser.GUI, "app.css"), encoding="utf-8") as stream:
            self.assertEqual(stream.read().count("height: calc(100dvh - var(--above-h) - "), 1)

    def test_a_name_with_markup_is_shown_as_text(self):
        markup = '<img src=x onerror="alert(1)"><b>nano</b>'
        for works in ([{**self.series, "name": markup, "says": markup}], []):
            with self.subTest(works=len(works)):
                self.api["GET /api/overgear"] = overgear_state(*works, reserved=markup, press=self.press("pause", False, 1, markup))
                seen = self.do('return { says: text("#og-strip"), made: all("#og-strip img, #og-strip b").length };')
                self.assertEqual((seen["says"].count(markup), seen["made"]), (3 if works else 2, 0))


# ---------------------------------------------------------------- a model that overgear adds

def upgrade(state: str = "running", number: int = 1, **more) -> dict:
    """An upgrade of GET /api/overgear: its UPGRADE.json, with `alive`."""
    return {"id": "u%d" % number, "state": state, "alive": state == "running", "asked": {"words": "Gemma 4 E4B", "campaign": None}, "steps": [], "ask": None, "notices": [], "waits_for": None,
            "installed": None, **more}


def ask(what: str = "failed", *answers: str, **names) -> dict:
    return {"id": "u1-q2", "what": what, "says": "Che cosa faccio?", "names": names, "answers": [*(answers or ("Riprova",)), "Lascia stare, resta il modello di prima"]}


def step(name: str, says: str, state: str = "done") -> dict:
    return {"name": name, "state": state, "says": says, "at": "2026-12-22T05:00:00+01:00"}


class AlarmsTest(PageTest):
    """The lines of the strip that say what is wrong with an engine, the card or a file, and the button that mends an engine (gui/overgear.js)."""

    WORK = {"kind": "upgrade-run", "name": "Gemma 4 E4B", "says": "aggiunta di un modello", "since": "2026-12-22T05:00:00+01:00"}
    LINES = """
        const lines = () => $("#og-strip").hidden ? null : all("#og-strip .og-alarms .og-line").map((line) => ({
            says: line.querySelectorAll("p").map(text), button: line.querySelector("button") ? [text(line.querySelector("button")), line.querySelector("button").disabled] : null }));
        const troubles = () => all("#og-strip .og-trouble").map(text).filter(Boolean);
        const asked = () => calls.filter((call) => call.path === "/api/overgear").length;
    """
    KERNEL = {"code": "kernel_new", "about": "7.2.10", "text": "Linux è passato da 7.2.9 a 7.2.10.", "mend": False}

    def lines(self, steps: str = "return [lines(), troubles()];", **more):
        self.api["GET /api/overgear"] = overgear_state(**more)
        return self.do(self.LINES + steps)

    def test_a_broken_engine_shows_its_sentence_and_sistema_adesso_posts_its_name(self):
        after = overgear_state(alarms=[self.KERNEL, broken()], press={"action": "mend", "at": ago(), "running": True, "code": None, "says": None})
        self.api["POST /api/overgear/mend"] = after
        seen = self.lines("""
            const before = lines();
            const own = all("#og-strip .og-own").map((node) => node.hidden);
            await click(button("Sistema adesso", "#og-strip"));
            return { before, own, sent: posted("/api/overgear/mend"), after: lines() };
        """, alarms=[self.KERNEL, broken()])
        self.assertEqual(seen["before"], [{"says": [self.KERNEL["text"]], "button": None}, {"says": [broken()["text"]], "button": ["Sistema adesso", False]}])
        self.assertEqual((seen["own"], seen["sent"]), ([True], [{"engine": "strata-q4"}]))
        self.assertEqual(seen["after"][1]["button"], ["Sistema adesso", True])  # while a press runs

    def test_a_repair_that_runs_has_no_button(self):
        for state in ("waits", "mending"):
            with self.subTest(state=state):
                seen, troubles = self.lines(alarms=[broken(), broken("sdcpp", "Il motore dei filmati non parte.")], mend=repair(state))
                self.assertEqual(seen, [{"says": [broken()["text"], "la riparazione: " + state], "button": None}, {"says": ["Il motore dei filmati non parte."], "button": ["Sistema adesso", False]}])
                self.assertEqual(troubles, [])

    def test_a_repair_that_failed_says_why_and_gives_the_button_back(self):
        for state in ("failed", "stopped"):
            with self.subTest(state=state):
                seen, troubles = self.lines(alarms=[broken()], mend=repair(state))
                self.assertEqual((seen, troubles), ([{"says": [broken()["text"]], "button": ["Sistema adesso", False]}], ["la riparazione: " + state]))
        self.assertEqual(self.lines(mend=repair("failed"))[0], None)  # it starts again all the same: nothing to say

    def test_a_repair_of_an_engine_with_no_alarm_is_told_while_it_runs_and_once_it_is_done(self):
        for state in ("waits", "mending", "done"):
            with self.subTest(state=state):
                self.assertEqual(self.lines(mend=repair(state)), [[{"says": ["la riparazione: " + state], "button": None}], []])

    def test_an_alarm_that_the_page_does_not_know_shows_its_text(self):
        seen = self.lines('return { lines: lines(), made: all("#og-strip b").length };', alarms=[{"code": "new", "text": "<b>x</b>"}])
        self.assertEqual(seen, {"lines": [{"says": ["<b>x</b>"], "button": None}], "made": 0})

    def test_the_works_are_told_under_the_alarms(self):
        seen = self.lines("""
            const works = all("#og-strip .og-own");
            await click(works[0].querySelector("button"));
            return { alarms: lines().length, works: works.map(text), sent: posted("/api/overgear/pause").length };
        """, alarms=[broken()], works=[self.WORK])
        self.assertEqual((seen["alarms"], len(seen["works"]), seen["sent"]), (1, 1, 1))
        self.assertRegex(seen["works"][0], r"^overgear lavora: .*Ferma$")

    def test_a_press_that_does_not_mend_says_why(self):
        self.api["POST /api/overgear/mend"] = refusal("not_broken", "x", 409)
        seen = self.lines("""
            api["GET /api/overgear"] = given.whole;
            await click(button("Sistema adesso", "#og-strip"));
            return [lines(), troubles()];
        """.replace("given.whole", json.dumps(overgear_state())), alarms=[broken()])
        self.assertEqual(seen, [[], ["Questo motore non ha più niente da sistemare."]])
        failed = {"action": "mend", "at": ago(), "running": False, "code": 1, "says": "una riparazione è già in corso"}
        self.assertEqual(self.lines(alarms=[broken()], press=failed)[1], ["Non ci sono riuscito: una riparazione è già in corso"])
        self.assertEqual(self.lines(press=failed), [None, []])  # nothing is broken any more

    def test_alarms_alone_are_asked_every_minute(self):
        """Some of them stay for days."""
        steps = "const before = asked(); await advance(60000); return asked() - before;"
        for more, times in (({"alarms": [broken()]}, 1), ({"alarms": [broken()], "mend": repair("failed")}, 1), ({"alarms": [broken()], "mend": repair("mending")}, 12), ({"alarms": [broken()], "paused": ago()}, 12)):
            with self.subTest(**more):
                self.assertEqual(self.lines(steps, **more), times)


class OvergearBoxTest(PageTest):
    """The first card of Modelli: the field where a model is added by its name, and a card for each upgrade (gui/overgear.js), what they say and what their buttons send; and the button on the card of a model."""

    WORK = AlarmsTest.WORK
    CARDS = """
        const cards = () => all("#og-box .og-upgrade").map((card) => ({
            name: text(card.querySelector("h3")), says: card.querySelectorAll("p").map(text),
            files: card.querySelectorAll(".og-files li").map(text), buttons: card.querySelectorAll("button").map(text),
        }));
        const off = () => all("#og-box button").filter((node) => node.disabled && !($("#og-box form").hidden && node.closest("form"))).map(text);
        const trouble = () => text("#og-box .og-trouble");
    """

    def cards(self, *upgrades: dict, **more) -> list:
        self.api["GET /api/overgear"] = overgear_state(upgrades=list(upgrades), **more)
        return self.do(self.CARDS + "return cards();")

    def says(self, *upgrades: dict) -> list:
        """What the one card says, a paragraph each."""
        return self.cards(*upgrades)[0]["says"]

    def pressed(self, action: str, running: bool = True, code=None, says=None, **more) -> dict:
        return {"action": action, "at": ago(), "running": running, "code": code, "says": says, **more}

    # ---- what a card says

    def test_a_question_shows_its_buttons_and_sends_its_number(self):
        question = ask("disk", "Cancella questi 2 file e una cartella di prove (31,2 GB)", "Ho fatto spazio io: riprova",
                       files=["/home/tu/modelli/gemma/gemma-Q4_K_M.gguf", "/home/tu/modelli/qwen/qwen-Q8_0.gguf"], builds=["/home/tu/lab/builds/b7"], bytes=3, stats={})
        self.api["GET /api/overgear"] = overgear_state(upgrades=[upgrade("asks", ask=question)])
        self.api["POST /api/overgear/answer"] = overgear_state(upgrades=[upgrade("asks", ask=question)], press=self.pressed("answer"))
        seen = self.do(self.CARDS + """
            const before = cards();
            await click(button("Ho fatto spazio io", "#og-box"));
            return { before, sent: posted("/api/overgear/answer"), off: off() };
        """)
        self.assertEqual(seen["before"], [{"name": "«Gemma 4 E4B»", "says": ["Che cosa faccio?"], "files": ["gemma/gemma-Q4_K_M.gguf", "qwen/qwen-Q8_0.gguf", "builds/b7"],
                                           "buttons": question["answers"]}])
        self.assertEqual(seen["sent"], [{"upgrade": "u1", "ask": "u1-q2", "answer": 2}])
        self.assertEqual(seen["off"], ["Aggiungi", *question["answers"]])  # while a press runs

    def test_a_question_that_changed_is_told_and_shown_as_it_is_now(self):
        self.api["GET /api/overgear"] = overgear_state(upgrades=[upgrade("asks", ask=ask())])
        self.api["POST /api/overgear/answer"] = refusal("question_changed", "x", 409)
        seen = self.do(self.CARDS + """
            api["GET /api/overgear"] = given.now;
            await click(button("Riprova", "#og-box"));
            return { trouble: trouble(), cards: cards(), off: off() };
        """, now=overgear_state(upgrades=[upgrade("asks", ask={**ask("name", "Gemma 4 27B"), "id": "u1-q3"})]))
        self.assertEqual((seen["trouble"], seen["cards"][0]["buttons"][0], seen["off"]), ("La domanda è cambiata: rileggi quella nuova.", "Gemma 4 27B", []))

    def test_an_unknown_state_shows_its_name_and_no_button(self):
        self.assertEqual(self.cards(upgrade("tomorrow")), [{"name": "«Gemma 4 E4B»", "says": ["tomorrow"], "files": [], "buttons": []}])
        self.assertEqual(self.cards(upgrade("tomorrow", ask=ask()))[0]["buttons"], ["Riprova", "Lascia stare, resta il modello di prima"])  # but a question is a question

    def test_a_paused_and_a_waiting_upgrade_show_their_answers(self):
        seen = self.cards(upgrade("paused", 2, ask={**ask("paused", "Continua"), "says": "Questo aggiornamento è fermo."}),
                          upgrade("waits", 1, waits_for="Aspetto che si liberino 12,0 GB sul disco.", ask={**ask("waits", "Riprova adesso"), "says": "Ci riprovo da solo a ogni avvio del PC e ogni notte."}))
        self.assertEqual([(card["says"], card["buttons"]) for card in seen],
                         [(["Fermo."], ["Continua", "Lascia stare, resta il modello di prima"]),
                          (["Aspetto che si liberino 12,0 GB sul disco.", "Ci riprovo da solo a ogni avvio del PC e ogni notte."], ["Riprova adesso", "Lascia stare, resta il modello di prima"])])

    def test_an_upgrade_that_was_cut_says_so_and_can_go_on_or_stop(self):
        for label, action in (("Continua", "resume"), ("Ferma", "pause")):
            with self.subTest(label=label):
                self.api["GET /api/overgear"] = overgear_state(upgrades=[upgrade(alive=False, steps=[step("find", "Trovato")])])
                self.api["POST /api/overgear/" + action] = overgear_state(upgrades=[upgrade()], press=self.pressed(action))
                seen = self.do(self.CARDS + """
                    const before = cards();
                    await click(button(given.label, "#og-box"));
                    return { before, sent: posted(given.path) };
                """, label=label, path="/api/overgear/" + action)
                self.assertEqual(seen["before"][0]["says"], ["Si è interrotto: premi Continua per riprendere."])
                self.assertEqual((seen["before"][0]["buttons"], seen["sent"]), (["Continua", "Ferma"], [None]))

    def test_a_press_that_failed_on_a_cut_upgrade_is_told_in_the_box(self):
        """No work runs, so the strip, which tells it otherwise, is not there."""
        self.api["GET /api/overgear"] = overgear_state(upgrades=[upgrade(alive=False)], press=self.pressed("resume", False, 1, "manca un file"))
        self.assertEqual(self.do(self.CARDS + "return trouble();"), "Non ci sono riuscito: manca un file")
        self.api["GET /api/overgear"] = overgear_state(upgrades=[upgrade("done")], press=self.pressed("resume", False, 1, "manca un file"))
        self.assertEqual(self.do(self.CARDS + "return trouble();"), "")

    def test_the_card_says_the_download_and_the_free_disk(self):
        find = "Trovato: Gemma 4 E4B. Scarico al massimo 31,0 GB; sul disco restano liberi 120,5 GB."
        steps = [step("limits", "Tutto pronto"), step("find", "Cerco il modello", "running")]
        self.assertEqual(self.says(upgrade(steps=[])), ["Comincio…"])
        self.assertEqual(self.says(upgrade(steps=steps)), ["Cerco il modello"])
        steps[1] = step("find", find)
        self.assertEqual(self.says(upgrade(steps=steps)), [find])  # once, although it is the last step too
        steps += [step("reference", "L'originale è qui"), step("files", "Scelgo i file e li scarico", "running")]
        self.assertEqual(self.says(upgrade(steps=steps)), ["Scelgo i file e li scarico", find])
        steps[3:] = [step("files", "Tre file da confrontare"), step("duel", "Confronto i file con l'originale", "running")]
        self.assertEqual(self.says(upgrade(steps=steps)), ["Confronto i file con l'originale"])

    def test_the_steps_that_are_done_are_closed_until_he_opens_them(self):
        steps = [step("limits", "Tutto pronto"), step("find", "Trovato"), step("files", "Scelgo i file", "running")]
        self.api["GET /api/overgear"] = overgear_state(self.WORK, upgrades=[upgrade(steps=steps)])
        seen = self.do("""
            const look = () => [$(".og-upgrade details").open, all(".og-upgrade details li").map(text)];
            const seen = [look()];
            $(".og-upgrade details").open = true;
            const card = $(".og-upgrade");
            await advance(5000);
            seen.push($(".og-upgrade") === card); // nothing changed: it is not made again
            api["GET /api/overgear"] = given.then;
            await advance(5000);
            seen.push(look());
            return seen;
        """, then=overgear_state(self.WORK, upgrades=[upgrade(steps=[*steps[:2], step("files", "Tre file"), step("duel", "Confronto i file", "running")])]))
        self.assertEqual(seen, [[False, ["Tutto pronto", "Trovato"]], True, [True, ["Tutto pronto", "Trovato", "Tre file"]]])

    def test_the_end_says_file_context_speed_and_pictures(self):
        made = {"model_id": "g", "name": "Gemma 4 E4B", "file": "/home/tu/modelli/gemma/gemma-Q6_K.gguf", "quant": "Q6_K", "context": 262144, "engine": "llama-vulkan", "tok_s": 68.46, "brain": True,
                "pictures": True}
        lines = ["Gemma 4 E4B", "File: gemma/gemma-Q6_K.gguf", "Contesto: 262.144 token", "Velocità: 68,5 token al secondo"]
        self.assertEqual(self.says(upgrade("done", installed=made)), [*lines, "È il motore di overgear.", "Questo modello sa leggere le immagini; qui è installato senza."])
        self.assertEqual(self.says(upgrade("done", installed={**made, "brain": False, "pictures": False})), lines)
        self.assertEqual(self.says(upgrade("done", installed={**made, "brain": False, "pictures": False, "tok_s": None})), lines[:3])
        self.assertEqual(self.says(upgrade("done")), ["Installato."])  # the phase was closed by hand

    def test_an_end_that_leaves_files_asks_about_them(self):
        discard = {**ask("discard", "Cancella i file che non servono (3,1 GB)", files=["/m/gemma/a.gguf"], builds=[]), "says": "Sul disco restano 3,1 GB che nessuno usa."}
        discard["answers"][-1] = "Tieni tutto"
        why = "«Gemma 4 E4B» non si è installato: ogni file rifiuta troppo. Resta il modello di prima."
        for state, says in (("stopped", "Lasciato stare: resta il modello di prima."), ("failed", why)):
            with self.subTest(state=state):
                seen = self.cards(upgrade(state, notices=[{"at": "x", "says": "prima"}, {"at": "x", "says": why}], ask=discard))[0]
                self.assertEqual((seen["says"], seen["files"], seen["buttons"]), ([says, discard["says"]], ["gemma/a.gguf"], discard["answers"]))
                self.assertEqual(self.cards(upgrade(state, notices=[{"at": "x", "says": why}]))[0]["buttons"], [])

    def test_what_a_record_holds_is_shown_as_text(self):
        markup = '<img src=x onerror="alert(1)"><b>x</b>'
        record = upgrade("asks", asked={"words": markup}, ask={**ask("disk", markup, files=["/a/" + markup.replace("/", "")]), "says": markup})
        self.api["GET /api/overgear"] = overgear_state(upgrades=[record, upgrade("done", 2, installed={"name": markup, "file": markup, "context": 1, "tok_s": 1})],
                                                       press=self.pressed("add", True, words=markup))
        seen = self.do('return { said: text("#og-box").split("onerror").length - 1, made: all("#og-box img, #og-box b").length };')
        self.assertEqual((seen["said"] >= 6, seen["made"]), (True, 0))

    # ---- a model is added

    def test_a_name_is_sent_with_the_tick(self):
        self.api["POST /api/overgear/add"] = overgear_state(press=self.pressed("add", words="Gemma 4 E4B"))
        seen = self.do(self.CARDS + """
            await type("#og-words", "  Gemma 4 E4B ");
            $("#og-brain").click();
            await submit("#og-box form");
            api["GET /api/overgear"] = given.done;
            await advance(1000);
            const left = [$("#og-words").value, $("#og-brain").checked];
            await type("#og-words", "Qwen");
            await type("#og-quant", "Q4_K_M");
            await type("#og-context", "131072");
            await submit("#og-box form");
            return { left, sent: posted("/api/overgear/add") };
        """, done=overgear_state(press=self.pressed("add", False, 0)))
        self.assertEqual(seen, {"left": ["", False], "sent": [{"words": "Gemma 4 E4B", "brain": True}, {"words": "Qwen", "brain": False, "quant": "Q4_K_M", "context": 131072}]})

    def test_the_other_choices_are_closed_and_open_for_a_field_that_is_wrong(self):
        seen = self.do("""
            const open = () => $("#og-box form details").open;
            const seen = [open(), text("#og-box form summary")];
            $("#og-context").dispatchEvent(new Event("invalid"));
            await submit("#og-box form"); // with no name: nothing is sent
            return [...seen, open(), posted("/api/overgear/add").length];
        """)
        self.assertEqual(seen, [False, "Altre scelte", True, 0])

    def test_a_search_can_be_stopped(self):
        searching = overgear_state(upgrades=[upgrade("waits", waits_for="Aspetto.", ask=ask("waits", "Riprova adesso"))], press=self.pressed("add", words="Gemma 4 E4B"))
        self.api["GET /api/overgear"] = searching
        self.api["POST /api/overgear/pause"] = {**searching, "press": self.pressed("pause")}
        seen = self.do(self.CARDS + """
            const look = () => ({ form: !$("#og-box form").hidden, search: $("#og-box form").parentNode.children.find((node) => text(node).startsWith("Cerco")), off: off() });
            const before = look();
            before.search = text(before.search);
            await click(button("Ferma", "#og-box"));
            return { before, sent: posted("/api/overgear/pause"), form: look().form, strip: text("#og-strip") };
        """)
        self.assertEqual(seen["before"], {"form": False, "search": "Cerco «Gemma 4 E4B»…Ferma", "off": ["Riprova adesso", "Lascia stare, resta il modello di prima"]})
        self.assertEqual((seen["sent"], seen["form"], seen["strip"]), ([None], True, "overgear si ferma…"))

    def test_a_second_model_is_told_to_wait_and_what_he_wrote_stays(self):
        self.api["GET /api/overgear"] = overgear_state(upgrades=[upgrade("asks", ask=ask())])
        self.api["POST /api/overgear/add"] = refusal("upgrade_open", "x", 409)
        seen = self.do(self.CARDS + """
            await type("#og-words", "Qwen");
            await submit("#og-box form");
            const refused = [trouble(), $("#og-words").value];
            api["GET /api/overgear"] = given.left;
            await advance(60000);
            return [...refused, trouble()];
        """, left=overgear_state(upgrades=[upgrade("stopped")]))
        self.assertEqual(seen, ["Un modello alla volta: aspetta che finisca, oppure premi Ferma e poi Lascia stare.", "Qwen", ""])

    def test_an_add_that_failed_says_why_in_the_box(self):
        self.api["GET /api/overgear"] = overgear_state(self.WORK, press=self.pressed("add", False, 1, "In quel percorso non c'è nessun file."))
        seen = self.do(self.CARDS + "return [trouble(), text('#og-strip .og-trouble')];")
        self.assertEqual(seen, ["Non ci sono riuscito: In quel percorso non c'è nessun file.", ""])

    def test_an_older_launcher_shows_no_field(self):
        older = overgear_state(self.WORK)
        del older["upgrades"]
        self.api["GET /api/overgear"] = older
        seen = self.do('return [$("#og-box").hidden, $("#og-strip").hidden, all(".model-brain").filter((node) => !node.hidden).length];')
        self.assertEqual(seen, [True, False, 0])


    def test_a_card_makes_its_model_the_brain(self):
        self.api["GET /api/models"] = {"models": [model("Gemma", {"strata": row(4096)}, "strata"), media_model("ltx25")]}
        self.api["POST /api/overgear/brain"] = overgear_state(upgrades=[], press=self.pressed("brain"))
        seen = self.do("""
            await advance(100);
            const asked = [];
            const buttons = () => all(".model-brain").map((node) => [text(node), node.hidden, node.disabled]);
            const seen = { before: buttons() };
            window.confirm = (says) => { asked.push(says); return asked.length > 1; };
            await click(".model-brain");
            seen.refused = posted("/api/overgear/brain").length;
            await click(".model-brain");
            return { ...seen, asked: asked[1], sent: posted("/api/overgear/brain"), after: buttons(), toasts: toasts() };
        """)
        self.assertEqual(seen["before"], [["Usa come motore di overgear", False, False]])  # none for the model of clips
        self.assertIn("«Gemma»", seen["asked"])
        self.assertEqual((seen["refused"], seen["sent"], seen["after"][0][2]), (0, [{"model": "Gemma"}], True))
        self.assertEqual(seen["toasts"], ["overgear prova «Gemma»."])

    def test_a_brain_that_is_refused_is_told(self):
        self.api["GET /api/models"] = {"models": [model("Gemma", {"strata": row(4096)}, "strata")]}
        self.api["POST /api/overgear/brain"] = refusal("overgear_busy", "x", 409)
        self.assertEqual(self.do('await advance(100); await click(".model-brain"); return toasts();'), ["Un momento: overgear sta ancora eseguendo l'ultima richiesta."])

    def test_the_box_is_the_first_card_of_the_models(self):
        self.assertEqual(self.do('return $("#panel-models").children.map((node) => node.id || node.localName).slice(1, 3);'), ["og-box", "add-form"])


# ---------------------------------------------------------------- the end of the log

class EndOfViewTest(PageTest):
    """The lines of the log have what is left of the window, so a strip that comes takes room from them. A view that was at its end is still there afterwards: the log follows what is new only
    from its last 40 px. One that he scrolled back stays where it is."""

    # The log as a browser lays it out: each line in it is `tall` px high. It has 400 px, less what the strip takes. While the page has not heard of the strip it is taller than the window, and its
    # scroll bar makes the view narrower, so that some lines wrap. A scroll bar is `given.bar` px wide: 15, or 0 where it is drawn over the text.
    LAID = """
        const view = $("#log-view"), panel = $("#panel-log"), strip = $("#og-strip"), style = document.documentElement.style;
        const { bar = 15, tall = 20 } = given;
        const above = () => (strip.hidden ? 111 : 181), room = () => Number.parseInt(style["--above-h"], 10), wraps = () => bar > 0 && above() > room();
        const holds = () => tall * view.children.length + (wraps() ? 60 : 0);
        let top = 0; // kept while the panel is hidden
        const laid = (size, get, set) => Object.defineProperty(view, size, { get: () => (panel.hidden ? 0 : get()), set });
        laid("clientWidth", () => 900 - (wraps() ? bar : 0) - (holds() > view.clientHeight ? bar : 0));
        laid("clientHeight", () => 512 - room());
        laid("scrollHeight", () => Math.max(view.clientHeight, holds()));
        const held = (to) => Math.max(0, Math.min(to, view.scrollHeight - view.clientHeight));
        laid("scrollTop", () => { top = held(top); return top; }, (to) => { if (!panel.hidden) top = held(to); });
        Object.defineProperty($("#main"), "offsetTop", { get: above });
        resized("#chrome");

        const size = () => `${view.clientWidth} ${view.clientHeight}`;
        const known = { strip: strip.hidden, size: "0 0", top: 0 }; // what the page has heard
        /** A browser's next frame: the scroll event, which Firefox has for a view that is shown again too, and then the new sizes, the strip's before that of the view under it. */
        const frame = async () => {
            if (!panel.hidden && view.scrollTop !== known.top) view.dispatchEvent(new Event("scroll"));
            known.top = view.scrollTop;
            if (strip.hidden !== known.strip) resized(strip);
            known.strip = strip.hidden;
            if (size() !== known.size) resized(view);
            known.size = size();
            await settle();
        };
        const visit = async (tab) => { await click(`#tab-${tab}`); await frame(); };
        const scroll = async (to) => { view.scrollTop = to; await frame(); };
        const overgear = async (answer) => {
            api["GET /api/overgear"] = answer;
            document.dispatchEvent(new Event("visibilitychange")); // it is asked at once
            await settle();
            await frame();
        };
        const lines = (count) => { api["GET /api/engine/logs"] = { lines: Array.from({ length: count }, (_, number) => `riga ${number}`) }; };
        const left = () => view.scrollHeight - view.scrollTop - view.clientHeight; // how far it is from its end
    """

    def laid(self, steps: str, **given):
        return self.do(self.LAID + steps, stopped=overgear_state(paused=ago(minutes=4)), nothing=overgear_state(), **given)

    def test_the_strip_does_not_take_the_log_from_its_end(self):
        """The strip comes while he looks at the log, or while another tab is on screen and the view has no size."""
        for away in (False, True):
            for bar in (15, 0):
                with self.subTest(away=away, bar=bar):
                    seen = self.laid("""
                        lines(50);
                        await visit("log");
                        await frame();
                        const seen = [left()];
                        for (const back of [0, 39, 40, 300]) { // how far from the end he is when it comes
                            if (back) await scroll(view.scrollHeight - view.clientHeight - back);
                            if (given.away) await visit("overview");
                            await overgear(given.stopped);
                            if (given.away) await visit("log");
                            seen.push(left());
                            await overgear(given.nothing);
                        }
                        return seen;
                    """, away=away, bar=bar)
                    self.assertEqual(seen, [0, 0, 0, 110, 370])  # the strip takes 70 px

    def test_the_log_still_follows_its_new_lines_after_a_strip_that_came_while_it_was_hidden(self):
        """He leaves the log at its end, a work of overgear begins, an engine fails: "Apri il Log per i dettagli" must show the lines with the error, which may be drawn before the browser's next frame."""
        seen = self.laid("""
            lines(50);
            await visit("log");
            await visit("overview");
            await overgear(given.stopped);
            lines(55);
            await visit("log");
            const seen = [[view.children.length, left()]];
            lines(60);
            await advance(2000);
            await frame();
            return [...seen, [view.children.length, left()]];
        """)
        self.assertEqual(seen, [[55, 0], [60, 0]])

    def test_a_log_that_grew_while_it_was_hidden_is_found_where_he_left_it(self):
        """At its end, when he left it there; at the line that he was reading, when he had scrolled back. The browser tells of a scroll when it draws, and on a PC with much to do he may have left the tab by then."""
        for back, seen in ((0, [0, 200]), (300, [500, 0])):
            for drawn in (True, False):
                with self.subTest(back=back, drawn=drawn):
                    self.assertEqual(self.laid("""
                        lines(50);
                        await visit("log");
                        await scroll(given.back ? 1000 : 0);
                        view.scrollTop = view.scrollHeight - view.clientHeight - given.back;
                        if (given.drawn) await frame();
                        const before = view.scrollTop;
                        await visit("overview");
                        lines(60);
                        await visit("log");
                        return [left(), view.scrollTop - before];
                    """, back=back, drawn=drawn), seen)

    def test_a_log_that_a_filter_made_short_is_at_its_end(self):
        """He had gone up to its first line, and what the filter leaves just fits: nothing scrolls, and where the scroll bars are drawn over the text the view keeps its size too."""
        seen = self.laid("""
            lines(100);
            await visit("log");
            await scroll(0);
            await type("#log-filter", "riga 9"); // eleven lines
            await frame();
            const seen = [view.children.length, left()];
            await overgear(given.stopped);
            return [...seen, left()];
        """, bar=0, tall=36)
        self.assertEqual(seen, [11, 0, 0])


# ---------------------------------------------------------------- Immagini and Video

class MediaFormTest(PageTest):
    """The two forms with every family registered. What they send must pass the launcher's own check of a request (media.check_params)."""

    def setUp(self):
        self.api = answers(*map(media_model, media.FAMILIES))
        self.api["POST /api/media/jobs"] = {"job": None}

    def accepted(self, family: str, sent: dict) -> dict:
        self.assertEqual(sent["model_id"], family)
        return media.check_params(family, sent["params"])

    # -- the steps

    def test_the_steps_of_a_template_are_not_sent_to_a_model_that_has_no_such_setting(self):
        seen = self.do("""
            await choose("#video-template", "Bozza veloce");
            const draft = $("#video-steps-choice").value;
            await choose("#video-template", "Clip cinematografica");
            await submit("#video-form");
            return { draft, sent: posted("/api/media/jobs")[0] };
        """)
        self.assertEqual(seen["draft"], "6")
        self.accepted("ltx25", seen["sent"])

    def test_a_typed_step_count_does_not_outlive_its_field_or_its_bounds(self):
        seen = self.do("""
            const steps = [];
            for (const [name, typed] of given.visits) {
              await choose("#video-model", name);
              steps.push($("#video-steps").value);
              if (typed) await type("#video-steps", typed);
            }
            return steps;
        """, visits=[["wan22_ti2v_5b", "50"], ["minimax_h3", "12"], ["wan22_ti2v_5b", ""], ["ltx25", ""], ["wan22_ti2v_5b", "9"], ["hyperflow_h3_flash", ""],
                     ["minimax_h3", ""]])
        # 50 is past MiniMax-H3's 40; 12 is a count of both; LTX-2.5 has no steps to choose and HyperFlow offers a few in a select: neither shows the field
        self.assertEqual(seen, ["", "", "12", "", "", "", ""])

    def test_the_chosen_steps_are_sent(self):
        seen = self.do("""
            await choose("#video-template", "Clip HD 5 s");
            await choose("#video-steps-choice", "4");
            await submit("#video-form");
            await choose("#video-template", "Soggetti fedeli HD 5 s");
            await submit("#video-form");
            await type("#video-steps", "12");
            await submit("#video-form");
            await type("#video-steps", "");
            await submit("#video-form");
            return posted("/api/media/jobs");
        """)
        self.assertEqual([sent["params"].get("steps") for sent in seen], [4, 8, 12, None])
        for sent, family in zip(seen, ("hyperflow_h3_flash", "minimax_h3", "minimax_h3", "minimax_h3")):
            self.accepted(family, sent)

    # -- the two picture families

    def test_a_picture_preset_keeps_the_chosen_model(self):
        for family in ("qwen_image21", "flux2_klein_4b"):
            with self.subTest(family):
                sent = self.do("""
                    await choose("#images-model", given.family);
                    await choose("#images-template", "Paesaggio");
                    await submit("#images-form");
                    return posted("/api/media/jobs")[0];
                """, family=family)
                params = self.accepted(family, sent)
                self.assertEqual((params["width"], params["height"]), (1344, 768))

    def test_what_a_picture_model_does_not_take_is_neither_shown_nor_sent(self):
        seen = self.do("""
            await choose("#images-model", "qwen_image21");
            await type("#images-prompt", "una volpe");
            await type("#images-steps", "40");
            await type("#images-negative", "scritte");
            await submit("#images-form");
            await choose("#images-model", "flux2_klein_4b");
            const shown = [!$("#images-steps").hidden, !$("#images-negative-field").hidden, text("#images-steps-fixed").slice(0, 2)];
            await submit("#images-form");
            return { shown, sent: posted("/api/media/jobs") };
        """)
        self.assertEqual(self.accepted("qwen_image21", seen["sent"][0])["negative"], "scritte")
        self.assertEqual(seen["shown"], [False, False, "4,"])
        self.accepted("flux2_klein_4b", seen["sent"][1])

    # -- the reference images

    PICTURE = made("qwen_image21", prompt="immagine 1 su una spiaggia", reference_images=[JPEG])

    def animated(self, steps: str, **given):
        """`steps` after a picture's "Anima con LTX-2.5", which puts the picture in the slot of the clip's first frame."""
        self.api["GET /api/media/history"] = {"items": [self.PICTURE]}
        return self.do("""
            await click("#images-history .media-thumb");
            await click(button("Anima con LTX-2.5", "#images-view"));
        """ + steps, **given)

    SENT = """
        await submit("#video-form");
        return { shown: all("#video-refs img").length, count: text("#video-refs-count"), toasts: toasts(), sent: posted("/api/media/jobs")[0] };
    """

    def test_a_frame_moves_to_the_same_frame_of_another_model(self):
        for family in ("ltx25", "minimax_h3", "hyperflow_h3_flash"):
            with self.subTest(family):
                seen = self.animated('await choose("#video-model", given.family);' + self.SENT, family=family)
                images = self.accepted(family, seen["sent"])["reference_images"]
                self.assertEqual([role for role, image in zip(media.reference_slots(family), images) if image], ["first"])
                self.assertEqual(seen["shown"], 1)

    def test_an_image_the_new_model_has_no_slot_for_leaves_the_form_and_is_named(self):
        seen = self.animated('await choose("#video-model", "minimax_h3_ref2va");' + self.SENT)
        self.assertNotIn("reference_images", self.accepted("minimax_h3_ref2va", seen["sent"]))
        self.assertEqual((seen["shown"], seen["count"]), (0, "0 / 9"))
        self.assertIn("che questo modello non accetta: immagine creata.", " ".join(seen["toasts"]))

    def test_subjects_do_not_become_frames(self):
        steps = """
            await choose("#video-model", "ltx25");
            await pickFiles("#video-refs-add", "gatto.png", "cane.png");
            await type("#video-prompt", "immagine 1 e immagine 2 giocano");
            await choose("#video-model", given.family);
        """
        seen = self.do(steps + self.SENT, family="minimax_h3")
        self.assertNotIn("reference_images", self.accepted("minimax_h3", seen["sent"]))
        self.assertEqual(seen["shown"], 0)
        self.assertIn("che questo modello non accetta: gatto.png, cane.png.", " ".join(seen["toasts"]))
        seen = self.do(steps + self.SENT, family="minimax_h3_ref2va")
        self.assertEqual(len(self.accepted("minimax_h3_ref2va", seen["sent"])["reference_images"]), 2)
        self.assertEqual((seen["shown"], seen["toasts"]), (2, []))

    def test_a_subject_taken_out_leaves_no_gap(self):
        seen = self.do("""
            await choose("#images-model", "qwen_image21");
            await pickFiles("#images-refs-add", "a.png", "b.png", "c.png");
            await click(all("#images-refs .media-ref-remove")[0]);
            await submit("#images-form");
            return { tiles: all("#images-refs .media-ref-slot").map((tile) => tile.title), sent: posted("/api/media/jobs")[0] };
        """)
        self.assertEqual(seen["tiles"], ["Cambia immagine 1: b.png", "Cambia immagine 2: c.png", "Aggiungi immagine 3"])
        self.assertEqual(len(self.accepted("qwen_image21", seen["sent"])["reference_images"]), 2)

    def test_the_second_pass_and_a_reference_image_are_not_sent_together(self):
        seen = self.do("""
            await choose("#video-template", "Soggetti fedeli HD 5 s");
            await choose("#video-hires", "1.4");
            await submit("#video-form");
            const field = () => ({ value: $("#video-hires").value, off: $("#video-hires").disabled, why: text("#video-hires-field").includes("Non va insieme")
                                   && !$("#video-hires-note").hidden });
            await pickFiles("#video-refs-add", "inizio.png");
            const held = field();
            await submit("#video-form");
            await click("#video-refs .media-ref-remove");
            return { held, free: field(), sent: posted("/api/media/jobs") };
        """)
        self.assertEqual(self.accepted("minimax_h3", seen["sent"][0])["hires_width"], 1888)
        self.assertEqual(self.accepted("minimax_h3", seen["sent"][1])["hires_width"], 0)
        self.assertEqual((seen["held"], seen["free"]), ({"value": "", "off": True, "why": True}, {"value": "", "off": False, "why": False}))

    # -- a result used again

    def test_reuse_gives_back_the_words_that_were_typed_and_asks_for_the_images_again(self):
        typed = "immagine 1 e immagine 2 su una spiaggia"
        for family in (name for name, spec in media.FAMILIES.items() if spec.get("image_name")):
            with self.subTest(family):
                item = made(family, prompt=typed, reference_images=[JPEG, JPEG])
                self.assertNotEqual(item["prompt"], typed)  # the history keeps what the engine was sent
                self.api["GET /api/media/history"] = {"items": [item]}
                seen = self.do("""
                    await choose(`#${given.tab}-model`, given.family);
                    await pickFiles(`#${given.tab}-refs-add`, "altra.png");
                    await click(button("Riusa le impostazioni", `#${given.tab}-view`));
                    return { prompt: $(`#${given.tab}-prompt`).value, images: all(`#${given.tab}-refs img`).length, toast: toasts().pop() };
                """, family=family, tab="images" if item["kind"] == "image" else "video")
                self.assertEqual((seen["prompt"], seen["images"]), (typed, 0))
                self.assertIn("aggiungi di nuovo immagine 1, immagine 2", seen["toast"])

    def test_reuse_of_a_result_without_images_clears_the_form_s_own(self):
        self.api["GET /api/media/history"] = {"items": [made("ltx25", prompt="Image 1, una scritta sul muro")]}
        seen = self.do("""
            await choose("#video-model", "ltx25");
            await pickFiles("#video-refs-add", "altra.png");
            await click(button("Riusa le impostazioni", "#video-view"));
            return { prompt: $("#video-prompt").value, images: all("#video-refs img").length, toast: toasts().pop() };
        """)
        self.assertEqual((seen["prompt"], seen["images"]), ("Image 1, una scritta sul muro", 0))
        self.assertIn("con lo stesso seme il risultato è lo stesso", seen["toast"])

    def reused(self, item: dict, steps: str = "") -> dict:
        """The toast of "Riusa le impostazioni" on this result, the formats and lengths then offered, and what the form sends after `steps`."""
        self.api["GET /api/media/history"] = {"items": [item]}
        return self.do("""
            await click(button("Riusa le impostazioni", `#${given.tab}-view`));
            const toast = toasts().pop();
            const offered = { sizes: all(`#${given.tab}-sizes input`).map((one) => one.value), lengths: all("#video-length option").map((one) => Number(one.value)) };
        """ + steps + """
            await submit(`#${given.tab}-form`);
            return { toast, ...offered, sent: posted("/api/media/jobs")[0] };
        """, tab="images" if item["kind"] == "image" else "video")

    SAME = "con lo stesso seme il risultato è lo stesso"

    def test_reuse_sends_the_settings_of_the_result_whatever_they_were(self):
        """Also a format and a length that the form does not offer (every picture that a program asks for in 1280x704), and a clip's own negative prompt."""
        for family, asked in (("qwen_image21", {"width": 1280, "height": 704, "steps": 33, "negative": "scritte"}),
                              ("flux2_klein_4b", {"width": 1536, "height": 640}),
                              ("ltx25", {"width": 1280, "height": 704, "frames": 97, "sound": 0}),
                              ("ltx25", {"width": 1088, "height": 1920, "frames": 73}),
                              ("wan22_ti2v_5b", {"width": 640, "height": 640, "frames": 29, "steps": 30, "negative": "sfocato, mani deformi"}),
                              ("wan22_ti2v_5b", {}),
                              ("hyperflow_h3_flash", {"width": 1280, "height": 704, "frames": 90, "steps": 8}),
                              ("minimax_h3", {"frames": 107, "steps": 12, "hires_width": 1216, "hires_height": 672, "negative": "sfocato"})):
            with self.subTest(family, **asked):
                item = made(family, prompt="una volpe", **asked)
                seen = self.reused(item)
                again = media.public_params(self.accepted(family, seen["sent"]))
                self.assertEqual({**again, "prompt": None}, {**item["params"], "prompt": None})
                self.assertIn(self.SAME, seen["toast"])

    def test_the_format_and_the_length_of_a_result_are_one_more_choice(self):
        spec = media.FAMILIES["ltx25"]
        listed = ["%dx%d" % tuple(size) for size in spec["sizes"]]
        seen = self.reused(made("ltx25", prompt="una volpe", width=1152, height=640, frames=97))
        self.assertEqual((seen["sizes"], seen["lengths"]), (listed + ["1152x640"], sorted(spec["lengths"] + [97])))
        seen = self.reused(made("ltx25", prompt="una volpe"))  # the family's own: nothing to add
        self.assertEqual((seen["sizes"], seen["lengths"]), (listed, spec["lengths"]))
        # they stay with a model that takes them and go with one that does not: 1152x640 is on MiniMax-H3's grid, 97 frames are not
        seen = self.reused(made("ltx25", prompt="una volpe", width=1152, height=640, frames=97), """await choose("#video-model", "minimax_h3");""")
        params = self.accepted("minimax_h3", seen["sent"])
        self.assertEqual((params["width"], params["height"], params["frames"]), (1152, 640, media.FAMILIES["minimax_h3"]["params"]["frames"]["default"]))

    def test_a_format_of_more_pixels_than_a_model_makes_goes_with_the_model(self):
        """2048x2048 is on the grid of both picture families, and twice the pixels that FLUX.2 klein makes (`max_pixels`)."""
        self.api["GET /api/media/history"] = {"items": [made("qwen_image21", prompt="una volpe", width=2048, height=2048)]}
        seen = self.do("""
            const sizes = () => all("#images-sizes input").map((one) => one.value);
            await click(button("Riusa le impostazioni", "#images-view"));
            const before = sizes();
            await choose("#images-model", "flux2_klein_4b");
            const after = sizes();
            await submit("#images-form");
            return { before, after, sent: posted("/api/media/jobs")[0] };
        """)
        self.assertIn("2048x2048", seen["before"])
        self.assertNotIn("2048x2048", seen["after"])
        self.accepted("flux2_klein_4b", seen["sent"])

    def test_the_family_s_own_negative_prompt_is_not_shown_as_typed(self):
        seen = self.reused(made("wan22_ti2v_5b", prompt="una volpe"))
        self.assertNotIn("negative", seen["sent"]["params"])  # an empty field: the launcher puts the family's

    def test_reuse_names_what_the_form_cannot_give_back(self):
        """A result made under other limits, or by a request that the form has no control for: a second pass of twice the size."""
        for changed, named in (({"steps": 50}, "tranne passi:"), ({"frames": 100, "width": 1300}, "tranne formato e durata:"),
                               ({"hires_width": 1728, "hires_height": 960}, "tranne seconda passata:")):
            with self.subTest(**changed):
                item = made("minimax_h3", prompt="una volpe", width=864, height=480)
                item["params"].update(changed)
                seen = self.reused(item)
                self.assertIn(named, seen["toast"])
                self.assertNotIn(self.SAME, seen["toast"])
                self.accepted("minimax_h3", seen["sent"])
        item = made("qwen_image21", prompt="immagine 1 su una spiaggia", reference_images=[JPEG])
        item["params"]["steps"] = 99
        toast = self.reused(item)["toast"]
        self.assertIn("tranne passi: il risultato cambia. ", toast)
        self.assertIn("aggiungi di nuovo immagine 1.", toast)

    def test_reuse_without_the_result_s_model_does_not_promise_the_same_result(self):
        # Wan2.2's 50 steps and 121 frames are not MiniMax-H3's: the form keeps what the model that is on it takes
        self.api["GET /api/media/history"] = {"items": [{**made("wan22_ti2v_5b", prompt="una volpe", steps=50, frames=121), "model_id": "tolto"}]}
        seen = self.do("""
            await choose("#video-model", "minimax_h3");
            await click(button("Riusa le impostazioni", "#video-view"));
            const toast = toasts().pop(), length = $("#video-length").value;
            await submit("#video-form");
            return { toast, length, sent: posted("/api/media/jobs")[0] };
        """)
        self.assertNotIn("il risultato è lo stesso", seen["toast"])
        self.assertEqual(self.accepted("minimax_h3", seen["sent"])["prompt"], "una volpe")
        self.assertEqual(seen["length"], str(media.FAMILIES["minimax_h3"]["params"]["frames"]["default"]))

    def test_a_picture_to_animate_brings_its_words_as_they_were_typed(self):
        seen = self.animated("""return { prompt: $("#video-prompt").value, toasts: toasts() };""")
        self.assertEqual(seen["prompt"], "immagine 1 su una spiaggia")
        self.assertIn("«immagine 1»", " ".join(seen["toasts"]))  # a name the clip has no image for: the page says to describe the subject

    # -- what the page says of a job

    def test_a_refused_request_says_what_was_wrong(self):
        why = "seed must be a whole number from 0 to 9007199254740991"
        self.api["POST /api/media/jobs"] = refusal("bad_params", why)
        toast = self.do("""
            await type("#images-prompt", "una volpe");
            await submit("#images-form");
            return toasts().pop();
        """)
        self.assertIn(why, toast)
        self.assertNotIn("descrizione vuota", toast)

    def job(self, family: str, **more) -> dict:
        return {"id": "j1", "kind": media.FAMILIES[family]["kind"], "model_id": family, "family": family, "params": {}, "state": "loading", "stage": None,
                "step": None, "steps": None, "message": None, "error": None, "elapsed_s": 1.0, "item": None, "timeline": [], **more}

    def test_a_loading_job_names_its_own_engine(self):
        for family, said in (("hyperflow_h3_flash", "Avvio di stable-diffusion.cpp e del modello…"), ("ltx25", "Avvio di ComfyUI e del modello…"),
                             ("tolto", "Avvio del motore e del modello…")):
            with self.subTest(family):
                self.api["GET /api/media/jobs"] = {"job": {**self.job("ltx25"), "model_id": family}}
                self.assertEqual(self.do('return text("#video-job-label");'), said)

    def test_a_failed_job_blames_no_engine_that_was_not_running_and_says_its_reason_once(self):
        why = "the engine stopped while generating"
        for code in ("engine_stopped", "no_output", "workflow_refused", "bad_options"):
            with self.subTest(code):
                failed = self.job("hyperflow_h3_flash", state="failed", message=code, error=why)
                self.api["GET /api/media/jobs"] = {"job": failed, "failed": [failed]}
                said = self.do('return text("#video-failed-list");')
                self.assertNotIn("ComfyUI", said)
                self.assertEqual(said.count(why), 1)


    def test_the_stop_names_the_job_on_the_page_and_says_that_it_was_received(self):
        """A stop of "whatever runs" sent twice stops the next job too: the second tap comes easily, as an engine obeys between two steps."""
        self.api["GET /api/media/jobs"] = {"job": self.job("ltx25", id="a" * 16, state="running", stopping=False)}
        self.api["POST /api/media/jobs/cancel"] = {"job": None}
        seen = self.do("""
            const before = [text("#video-stop"), $("#video-stop").disabled];
            api["GET /api/media/jobs"] = given.stopping;
            await click("#video-stop");
            return { before, after: [text("#video-stop"), $("#video-stop").disabled], sent: posted("/api/media/jobs/cancel") };
        """, stopping={"job": self.job("ltx25", id="a" * 16, state="running", stopping=True)})
        self.assertEqual(seen["sent"], [{"id": "a" * 16}])
        self.assertEqual((seen["before"], seen["after"]), (["Ferma", False], ["Mi sto fermando…", True]))

    def test_the_failed_jobs_are_listed_with_the_reason_until_they_are_dismissed(self):
        lost = self.job("ltx25", id="b" * 16, state="failed", message="engine_stopped", error="the engine exited with code 134", params={"prompt": "una volpe"})
        last = self.job("ltx25", id="c" * 16, state="failed", message="no_output", error="x", params={"prompt": "un gatto"})
        self.api["GET /api/media/jobs"] = {"job": last, "failed": [lost, last]}
        self.api["POST /api/media/jobs/dismiss"] = {}
        seen = self.do("""
            const list = { hidden: $("#video-failed").hidden, title: text("#video-failed-title"), items: all("#video-failed-list .media-queue-text").map(text) };
            api["GET /api/media/jobs"] = { job: null, failed: [] };
            await click(all("#video-failed-list button")[1]);
            return { ...list, sent: posted("/api/media/jobs/dismiss"), after: $("#video-failed").hidden };
        """)
        self.assertEqual((seen["hidden"], seen["title"], len(seen["items"])), (False, "Non riusciti (2)", 2))
        self.assertIn("un gatto", seen["items"][0])  # the last one first
        for part in ("una volpe", "code 134"):
            self.assertIn(part, seen["items"][1])
        self.assertEqual((seen["sent"], seen["after"]), ([{"id": "b" * 16}], True))

    def test_the_job_that_failed_last_is_said_once_on_both_pages_and_can_be_dismissed(self):
        """The box above the list kept it, on the page of its own kind only and with no button: of a clip that failed last the Immagini page said nothing, and on
        the Video page nobody could take it away until another job ran."""
        clip = self.job("ltx25", id="b" * 16, state="failed", message="no_output", error="ComfyUI finished without a file", params={"prompt": "una volpe"})
        self.api["GET /api/media/jobs"] = {"job": clip, "failed": [clip]}
        self.api["POST /api/media/jobs/dismiss"] = {}
        seen = self.do("""
            const look = (kind) => ({ box: !$(`#${kind}-job`).hidden, list: $(`#${kind}-failed`).hidden ? [] : all(`#${kind}-failed-list .media-queue-text`).map(text) });
            const pages = { video: look("video"), images: look("images") };
            api["GET /api/media/jobs"] = { job: given.clip, failed: [] }; // it is still the job that ran last
            await click("#video-failed-list button");
            return { ...pages, sent: posted("/api/media/jobs/dismiss"), after: [look("video"), look("images")] };
        """, clip=clip)
        for kind in ("video", "images"):
            self.assertEqual((seen[kind]["box"], len(seen[kind]["list"])), (False, 1), kind)
            self.assertIn("una volpe", seen[kind]["list"][0])
        self.assertEqual((seen["sent"], seen["after"]), ([{"id": "b" * 16}], [{"box": False, "list": []}] * 2))

    # -- a model that lacks the RAM of this moment, and a queue whose jobs wait for different things

    def ltx(self, free_gib: float) -> dict:
        """LTX-2.5 registered, its fit judged by the matrix with this much RAM free (it needs 22.1 GiB)."""
        return {**media_model("ltx25"), "decision": ltx_decision(free_gib)}

    def kept(self, decision: dict, **more) -> dict:
        """What the launcher says of a job whose model lacks memory (mediajobs.MediaJobs._keep), from the matrix's refusal."""
        gates = [gate for gate in decision["engines"]["comfyui"]["gates"] if not gate["ok"]]
        why = "; ".join(gate["message"] for gate in gates)
        return {"code": "engine_unavailable", "by": None, "message": "the engine could not start, tried again every 60 s: " + why, "reason": why, "gates": gates, "model_id": "ltx25", **more}

    def test_a_clip_can_be_queued_when_only_the_ram_of_this_moment_is_missing(self):
        """The launcher keeps such a job until the RAM is there: the button was off, with "Questo modello non è pronto", as for a model whose files are missing."""
        self.api = answers(self.ltx(14.2))
        self.api["POST /api/media/jobs"] = {"job": None}
        form = """
            const seen = { off: $("#video-go").disabled, button: text("#video-go"), hint: text("#video-hint"), option: text("#video-model") };
            await type("#video-prompt", "una volpe");
            await submit("#video-form");
            return { ...seen, sent: posted("/api/media/jobs").length };
        """
        seen = self.do(form)
        self.assertEqual((seen["off"], seen["button"], seen["sent"]), (False, "Metti in coda", 1), seen)
        for part in ("Adesso manca la RAM", "Servono 22,1 GiB", "ce ne sono 14,2", "chiudi programmi per circa 7,9 GiB", "il lavoro parte da solo appena la RAM c'è"):
            self.assertIn(part, seen["hint"])
        self.assertNotIn("non è pronto", seen["hint"])
        self.assertIn("aspetta la RAM", seen["option"])
        broken = self.ltx(14.2)  # a file is missing too: freeing RAM changes nothing, and the launcher would fail the job
        files = next(gate for gate in broken["decision"]["engines"]["comfyui"]["gates"] if gate["code"] == "media_files")
        files.update(ok=False)
        self.api["GET /api/models"] = {"models": [broken]}
        seen = self.do(form)
        self.assertTrue(seen["off"])
        self.assertIn("non è pronto", seen["hint"])
        self.assertIn("non pronto", seen["option"])

    def test_why_the_clips_wait_for_ram_is_said_once_and_in_italian(self):
        """It was said above the button and again in the list, each time with the launcher's English reason in brackets, and without how much is missing."""
        paused = self.kept(ltx_decision(14.2))
        waiting = [self.job("ltx25", id=letter * 16, state="waiting", position=n + 1, paused=paused, model_name="LTX-2.5", params={"prompt": "clip %s" % letter})
                   for n, letter in enumerate("de")]
        self.api = answers(self.ltx(14.2), media_model("qwen_image21"))
        self.api["GET /api/media/jobs"] = {"job": None, "queue": waiting, "paused": paused, "failed": []}
        seen = self.do("""
            const page = (kind) => ({ hint: text(`#${kind}-hint`), why: text(`#${kind}-queue-paused`), title: text(`#${kind}-queue-title`), off: $(`#${kind}-go`).disabled,
                                      lines: all(`#${kind}-queue-list .media-queue-text`).map(text), resume: !$(`#${kind}-queue-resume`).hidden });
            return { video: page("video"), images: page("images") };
        """)
        why = "LTX-2.5 aspetta la RAM, e riprovo ogni minuto. Servono 22,1 GiB di RAM libera (8 del motore + 2,1 della LoRA + 4 di cache dei file + 8 da lasciare), " \
              "ce ne sono 14,2: chiudi programmi per circa 7,9 GiB (il motore acceso è già contato come fermo)."
        for page, then in (("video", "il tuo va in coda e aspetta la RAM come gli altri di questo modello"), ("images", "il tuo va in coda e parte da solo")):
            with self.subTest(page):
                self.assertEqual((seen[page]["why"], seen[page]["title"], seen[page]["resume"], seen[page]["off"]), (why, "In coda (2), in pausa", False, False))
                self.assertEqual(seen[page]["hint"], "2 lavori sono in coda: %s." % then)
                self.assertEqual([line.endswith("aspetta la RAM") for line in seen[page]["lines"]], [True, True], seen[page]["lines"])

    def test_a_clip_that_the_others_overtake_says_so_while_they_run(self):
        kept = self.job("ltx25", id="d" * 16, state="waiting", position=1, paused=self.kept(ltx_decision(14.2)), model_name="LTX-2.5", params={"prompt": "una volpe"})
        after = self.job("qwen_image21", id="e" * 16, state="waiting", position=2, paused=None, model_name="Qwen-Image-2.1", params={"prompt": "un gatto"})
        self.api = answers(self.ltx(14.2), media_model("qwen_image21"))
        self.api["GET /api/media/jobs"] = {"job": self.job("qwen_image21", state="running"), "queue": [kept, after], "paused": None, "failed": []}
        seen = self.do("""
            return { title: text("#images-queue-title"), why: text("#images-queue-paused"), lines: all("#images-queue-list .media-queue-text").map(text),
                     resume: !$("#images-queue-resume").hidden, hint: text("#images-hint") };
        """)
        self.assertEqual((seen["title"], seen["resume"]), ("In coda (2)", False))  # the queue goes on
        self.assertIn("LTX-2.5 aspetta la RAM", seen["why"])
        self.assertEqual([line.endswith("aspetta la RAM") for line in seen["lines"]], [True, False], seen["lines"])
        self.assertEqual(seen["hint"], "Si sta creando un'immagine e 2 sono in coda: il tuo va in coda e parte da solo.")

    def test_a_media_engine_that_does_not_start_asks_for_its_owner_while_the_jobs_of_the_other_run(self):
        paused = {"code": "engine_unavailable", "by": None, "message": "the engine did not start 3 times: x", "reason": "libamdhip64 is missing", "gates": [], "owner": True}
        kept = self.job("ltx25", id="d" * 16, state="waiting", position=1, paused=paused, model_name="LTX-2.5", params={"prompt": "una volpe"})
        self.api["GET /api/media/jobs"] = {"job": self.job("minimax_h3", state="running"), "queue": [kept], "paused": None, "failed": []}
        self.api["POST /api/media/jobs/resume"] = {}
        seen = self.do("""
            const seen = { title: text("#video-queue-title"), why: text("#video-queue-paused"), line: text("#video-queue-list .media-queue-text"), offered: !$("#video-queue-resume").hidden };
            await click("#video-queue-resume");
            return { ...seen, sent: posted("/api/media/jobs/resume") };
        """)
        self.assertEqual((seen["title"], seen["offered"], seen["sent"]), ("In coda (1)", True, [{}]))
        self.assertEqual(seen["why"], "ComfyUI non si avvia. Guarda il Log, poi premi «Riprendi» (libamdhip64 is missing).")
        self.assertTrue(seen["line"].endswith("aspetta ComfyUI"), seen["line"])

    def test_what_becomes_of_a_new_job_depends_on_its_own_engine(self):
        """ComfyUI does not start and nothing else waits: a clip of stable-diffusion.cpp sent now is made at once, while one of ComfyUI's waits with the others."""
        for owner, waits in ((True, "aspetta ComfyUI, che riparte con «Riprendi»"), (None, "aspetta ComfyUI come gli altri")):
            paused = {"code": "engine_unavailable", "by": None, "message": "x", "reason": "x", "gates": [], "owner": owner}
            kept = self.job("ltx25", id="d" * 16, state="waiting", position=1, paused=paused, params={"prompt": "una volpe"})
            for running, view in ((False, {"job": None, "paused": paused}), (True, {"job": self.job("minimax_h3", state="running"), "paused": None})):
                with self.subTest(owner=owner, running=running):
                    self.api["GET /api/media/jobs"] = {**view, "queue": [kept], "failed": []}
                    seen = self.do("""
                        const hints = [];
                        for (const [form, model] of [["video", "ltx25"], ["images", "qwen_image21"], ["video", "minimax_h3"]]) {
                          await choose(`#${form}-model`, model);
                          hints.push(text(`#${form}-hint`));
                        }
                        return hints;
                    """)
                    now = "Si sta creando un video e uno è in coda" if running else "Un lavoro è in coda"
                    self.assertEqual(seen, ["%s: il tuo va in coda e %s." % (now, then) for then in (waits, waits, "parte da solo")])

    def test_the_ram_is_judged_again_while_the_form_says_that_it_is_missing(self):
        """A program that gives its memory back tells nobody. A reading that changes nothing leaves the form as it is: the user may be choosing in it."""
        self.api = answers(self.ltx(14.2))
        seen = self.do("""
            await click("#tab-video");
            const asked = () => calls.filter((call) => call.path === "/api/models").length;
            const first = [asked(), text("#video-model")];
            const options = all("#video-model option");
            await advance(16500);
            const same = [asked(), all("#video-model option")[0] === options[0]];
            api["GET /api/models"] = given.freed;
            await advance(16500);
            const freed = [asked(), text("#video-model"), text("#video-hint")];
            await advance(60000);
            return { first, same, freed, then: asked() };
        """, freed={"models": [self.ltx(30.0)]})
        self.assertEqual(seen["same"], [seen["first"][0] + 1, True])
        self.assertIn("aspetta la RAM", seen["first"][1])
        self.assertEqual(seen["freed"][0], seen["first"][0] + 2)
        self.assertNotIn("aspetta la RAM", seen["freed"][1])
        self.assertNotIn("manca la RAM", seen["freed"][2])
        self.assertEqual(seen["then"], seen["freed"][0])  # nothing is asked once the memory is there

    def test_a_queue_that_waits_for_its_owner_says_why_and_is_resumed(self):
        waiting = self.job("ltx25", id="d" * 16, state="waiting", position=1, params={"prompt": "una volpe"})
        self.api["POST /api/media/jobs/resume"] = {}
        for code, said, then in (("interrupted", "si è spento", "coda, che"), ("engine_stop_asked", "hai fermato il motore", "coda, che"),
                                 ("engine_unavailable", "non si avvia", "coda e aspetta ComfyUI, che")):
            with self.subTest(code):
                paused = {"code": code, "by": None, "message": "x", "reason": "libamdhip64", "gates": [], "owner": True}
                self.api["GET /api/media/jobs"] = {"job": None, "queue": [{**waiting, "paused": paused}], "paused": paused}
                seen = self.do("""
                    const offered = !$("#video-queue-resume").hidden;
                    const why = text("#video-queue-paused"), hint = text("#video-hint");
                    await click("#video-queue-resume");
                    return { offered, why, hint, sent: posted("/api/media/jobs/resume") };
                """)
                self.assertIn(said, seen["why"])
                self.assertIn("Riprendi", seen["why"])
                self.assertEqual((seen["offered"], seen["sent"]), (True, [{}]))
                self.assertEqual(seen["hint"], "Un lavoro è in coda: il tuo va in %s riparte con «Riprendi»." % then)  # not the reason again
        reserved = {"code": "gpu_reserved", "by": "overgear", "message": "x"}
        self.api["GET /api/media/jobs"] = {"job": None, "queue": [{**waiting, "paused": reserved}], "paused": reserved}
        seen = self.do('return { hidden: $("#video-queue-resume").hidden, why: text("#video-queue-paused") };')
        self.assertTrue(seen["hidden"])
        self.assertIn("riparte da sola", seen["why"])

    def test_a_queue_that_waits_for_a_program_can_be_resumed_at_once(self):
        """A program stopped the engine, and another one uses the model for the whole evening: the queue goes on by itself only once nobody uses the engine."""
        paused = {"code": "engine_told_to_stop", "by": None, "message": "x"}
        self.api["GET /api/media/jobs"] = {"job": None, "queue": [self.job("ltx25", id="d" * 16, state="waiting", position=1, paused=paused, params={"prompt": "una volpe"})],
                                           "paused": paused, "failed": []}
        self.api["POST /api/media/jobs/resume"] = {}
        seen = self.do("""
            const seen = { offered: !$("#video-queue-resume").hidden, why: text("#video-queue-paused"), hint: text("#video-hint") };
            await click("#video-queue-resume");
            return { ...seen, sent: posted("/api/media/jobs/resume") };
        """)
        self.assertEqual((seen["offered"], seen["sent"]), (True, [{}]))
        self.assertIn("La coda riparte da sola quando nessuno usa il motore per 30 secondi, o subito se premi «Riprendi».", seen["why"])
        self.assertEqual(seen["hint"], "Un lavoro è in coda: il tuo va in coda e parte da solo.")

    def test_a_model_that_its_engine_does_not_start_with_is_named_with_the_two_ways_out(self):
        """One damaged file stops stable-diffusion.cpp's server, which starts with its other models: their clips are made, and this model's wait."""
        self.api["POST /api/media/jobs/resume"] = {}
        for owner, said in ((True, "HyperFlow non si avvia. Guarda il Log, poi premi «Riprendi» per riprovare, oppure togli dalla coda i lavori che lo usano (bad magic)."),
                            (None, "HyperFlow non si avvia, e tra poco riprovo da solo: premi «Riprendi» per riprovare subito, oppure togli dalla coda i lavori che lo usano (bad magic).")):
            paused = {"code": "engine_unavailable", "by": None, "message": "x", "reason": "bad magic", "gates": [], "model_id": "hyperflow_h3_flash", "owner": owner}
            kept = [self.job("hyperflow_h3_flash", id=letter * 16, state="waiting", position=n + 1, paused=paused, model_name="HyperFlow", params={"prompt": "clip %s" % letter})
                    for n, letter in enumerate("de")]
            self.api["GET /api/media/jobs"] = {"job": self.job("minimax_h3", state="running"), "queue": kept, "paused": None, "failed": []}
            with self.subTest(owner=owner):
                seen = self.do("""
                    const hints = [];
                    for (const model of ["hyperflow_h3_flash", "minimax_h3"]) {
                      await choose("#video-model", model);
                      hints.push(text("#video-hint"));
                    }
                    const seen = { hints, why: text("#video-queue-paused"), offered: !$("#video-queue-resume").hidden, lines: all("#video-queue-list .media-queue-text").map(text) };
                    await click("#video-queue-resume");
                    return { ...seen, sent: posted("/api/media/jobs/resume") };
                """)
                self.assertEqual((seen["why"], seen["offered"], seen["sent"]), (said, True, [{}]))
                self.assertEqual([line.endswith("non si avvia") for line in seen["lines"]], [True, True], seen["lines"])
                self.assertEqual(seen["hints"], ["Si sta creando un video e 2 sono in coda: il tuo va in coda e %s." % then
                                                 for then in ("aspetta come gli altri di questo modello, che non si avvia", "parte da solo")])

    def test_the_stop_of_the_engine_says_that_the_queue_waits(self):
        self.api["GET /api/status"] = status("ready", "comfyui", "ltx25")
        self.api["POST /api/engine/stop"] = {**status("stopping", "comfyui", "ltx25")["engine"], "queue_held": True}
        seen = self.do('await click("#stop-btn"); return { toast: toasts().pop() || "", sent: posted("/api/engine/stop") };')
        self.assertIn("Riprendi", seen["toast"])
        self.assertEqual(seen["sent"], [{"hold_queue": True}])  # a person's stop: a program's lets the queue go on by itself


# ---------------------------------------------------------------- the full terminal

class TerminalPageTest(PageTest):
    """terminal.html: a page that outlives its link, and a launcher that restarts under it."""
    page = "terminal.html"
    SESSION = {"id": "s1", "kind": "terminal", "folder": "/home/tu/progetto", "model": "m1", "started": 1.0, "running": True, "exit_code": None}

    @staticmethod
    def state(*sessions) -> dict:
        return {"models": [{"id": "m1", "name": "Modello", "context": 262144}], "recent": ["/home/tu/progetto"], "sessions": list(sessions),
                "ready": "m1", "brain": None}

    def setUp(self):
        self.api = {"GET /api/state": self.state(self.SESSION), "WS /ws/s1": True}

    # the page is attached and has drawn some output; then the launcher goes away
    LOST = """
        const menu = () => !$("#bar").classList.contains("hidden");
        await advance(100);
        sockets[0].say(bytes("ultima riga"));
        const opened = { menu: menu(), focused: terminals[0].focused };
        const up = api["GET /api/state"];
        api["GET /api/state"] = null;
        api["WS /ws/s1"] = false;
        sockets[0].end();
    """

    def test_a_session_that_is_gone_is_said_and_the_menu_opens(self):
        seen = self.do(self.LOST + """
            await advance(5000);
            api["GET /api/state"] = given.restarted;
            await advance(5000);
            const tries = sockets.length;
            await advance(60000);
            return { opened, menu: menu(), tabs: all("#tabs button").length, screen: terminals[0].screen, more: sockets.length - tries };
        """, restarted=self.state())
        self.assertEqual(seen["opened"], {"menu": False, "focused": 1})
        self.assertEqual((seen["menu"], seen["tabs"], seen["more"]), (True, 0, 0))
        self.assertIn("ultima riga", seen["screen"])  # what Claude Code had written stays to be read
        self.assertIn("Questa sessione non c'è più", seen["screen"])

    def test_the_retries_leave_the_menu_the_words_typed_and_the_screen(self):
        seen = self.do(self.LOST + """
            await click("#menu");
            await type("#folder", "/home/tu/altro");
            await advance(20000);
            const during = { menu: menu(), folder: $("#folder").value, screen: terminals[0].screen, tries: sockets.length };
            api["GET /api/state"] = up;
            api["WS /ws/s1"] = true;
            await advance(5000);
            sockets[sockets.length - 1].say(bytes("tutto di nuovo"));
            return { during, after: { menu: menu(), folder: $("#folder").value, screen: terminals[0].screen, focused: terminals[0].focused, live: sockets.filter((s) => s.readyState === 1).length } };
        """)
        self.assertEqual((seen["during"]["menu"], seen["during"]["folder"]), (True, "/home/tu/altro"))
        self.assertGreater(seen["during"]["tries"], 5)
        self.assertIn("ultima riga", seen["during"]["screen"])
        self.assertEqual(seen["during"]["screen"].count("riprovo"), 1)
        # back: the launcher replays the session's output on a clean screen, and the menu in use is left alone
        self.assertEqual(seen["after"], {"menu": True, "folder": "/home/tu/altro", "screen": "tutto di nuovo", "focused": 1, "live": 1})

    def test_a_password_changed_meanwhile_asks_for_it_and_stops_trying(self):
        seen = self.do(self.LOST + """
            api["GET /api/state"] = { $status: 401, error: "login" };
            await advance(5000);
            const tries = sockets.length;
            await advance(60000);
            return { login: !$("#login").classList.contains("hidden"), more: sockets.length - tries };
        """)
        self.assertEqual(seen, {"login": True, "more": 0})

    def test_another_session_opened_meanwhile_is_not_disturbed(self):
        self.api["GET /api/state"] = self.state({**self.SESSION, "id": "s2"}, self.SESSION)
        self.api["WS /ws/s2"] = True
        seen = self.do(self.LOST + """
            api["GET /api/state"] = up;
            await click(all("#tabs button")[0]);
            await advance(100);
            sockets[sockets.length - 1].say(bytes("altra sessione"));
            const tries = sockets.length;
            await advance(20000);
            return { to: sockets[sockets.length - 1].url.split("/ws/").pop(), more: sockets.length - tries, screen: terminals[0].screen, menu: menu() };
        """)
        self.assertEqual(seen, {"to": "s2", "more": 0, "screen": "altra sessione", "menu": False})


if __name__ == "__main__":
    unittest.main()
