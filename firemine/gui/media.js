/* firemine Control Center: the Immagini and Video pages.
 *
 * They drive the launcher's /api/media API (docs/multi-engine.md, "Image and video"): the models come from
 * /api/models (those with a `media` part), a job is POST /api/media/jobs, which puts it in the launcher's queue; the
 * running job and the waiting ones GET /api/media/jobs, a finished one GET /api/media/jobs/<id>, the results
 * /api/media/history and /api/media/files/<name>. The launcher starts ComfyUI itself; this page never talks to ComfyUI.
 * It uses the helpers app.js shares as window.firemine and, like app.js, writes every string from the server or the
 * user with textContent, never innerHTML.
 */
(function () {
  "use strict";

  const F = window.firemine;
  if (!F) return;
  const { api, el, icon, callout, toast, errorText, fmtNum, fmtBytes, fmtDuration, fmtDate, asObject, asArray, isNum, DASH } = F;
  const $ = (selector, root) => (root || document).querySelector(selector);

  const POLL_MS = 1000;
  const HISTORY_SHOWN = 60; // the newest results of each kind in the grid
  const ACTIVE = ["loading", "queued", "running", "saving"];

  // kind (media.py) -> the page: its tab and the words it uses
  const KINDS = {
    image: { tab: "images", one: "un'immagine", the: "l'immagine", stored: "Immagine salvata" },
    video: { tab: "video", one: "un video", the: "il video", stored: "Video salvato" },
  };
  // mediajobs.py stages -> what the page says while they run
  const STAGE_TEXT = {
    load: "Caricamento dei pesi nella scheda video…",
    encode: "Lettura della descrizione…",
    sample: "Generazione",
    decode: { image: "Decodifica dell'immagine…", video: "Decodifica dei fotogrammi…" },
    audio: "Decodifica dell'audio…",
    save: "Salvataggio del file…",
  };

  // ready presets: a description to complete and the settings, for the chosen model when it is of a family the preset names,
  // else for the first registered one that is (the steps and sizes come from the measurements in docs/amd-rdna3.md)
  const TEMPLATES = {
    image: [
      { name: "Ritratto", families: ["flux2_klein_4b", "qwen_image21"], size: [864, 1152],
        prompt: "Ritratto fotografico di …, luce morbida da una finestra, sfondo sfocato, 85 mm, pelle naturale" },
      { name: "Paesaggio", families: ["flux2_klein_4b", "qwen_image21"], size: [1344, 768],
        prompt: "Paesaggio di …, ora d'oro, grande profondità di campo, fotografia ad alta risoluzione" },
      { name: "Foto di prodotto", families: ["flux2_klein_4b", "qwen_image21"], size: [1024, 1024],
        prompt: "Foto di prodotto: … su un fondo neutro, luce da studio, ombre morbide, nitida" },
      { name: "Soggetto dalle immagini di riferimento", families: ["flux2_klein_4b", "qwen_image21"], size: [1024, 1024],
        prompt: "immagine 1 …, fotografia" },
    ],
    video: [
      { name: "Clip cinematografica (LTX-2.5)", families: ["ltx25"], size: [1280, 704], frames: 121,
        prompt: "Inquadratura cinematografica: … La camera … Luce naturale. Suono: …" },
      { name: "Dialogo con sonoro (LTX-2.5)", families: ["ltx25"], size: [1280, 704], frames: 121,
        prompt: "Due persone … parlano, inquadrate da vicino. Lei dice: \"…\" Lui risponde: \"…\" Suono: le loro voci e l'ambiente." },
      { name: "Azione veloce (LTX-2.5)", families: ["ltx25"], size: [1280, 704], frames: 121,
        prompt: "… a tutta velocità, la camera lo segue da vicino. Suono: vento, …" },
      // the times in the names: measured on the RX 7900 XTX with the engine running; its first clip adds about a
      // minute of file reads
      { name: "Bozza veloce (HyperFlow, circa 20 secondi)", families: ["hyperflow_h3_flash"], size: [640, 384], frames: 39,
        steps: 6, prompt: "…, la camera …. Suono: …" },
      { name: "Clip HD 5 s (HyperFlow, circa 7 minuti)", families: ["hyperflow_h3_flash"], size: [1344, 768], frames: 124,
        steps: 6, prompt: "…, la camera …. Suono: …" },
      { name: "Clip lunga 10 s (HyperFlow, circa 20 minuti)", families: ["hyperflow_h3_flash"], size: [1344, 768], frames: 243,
        steps: 6, prompt: "…, la camera …. Suono: …" },
      { name: "Soggetti fedeli (MiniMax-H3, circa 1 minuto)", families: ["minimax_h3"], size: [864, 480], frames: 56, steps: 8,
        prompt: "… (animali, volti, persone che parlano). Suono: …" },
      { name: "Soggetti fedeli HD 5 s (MiniMax-H3, circa 10 minuti)", families: ["minimax_h3"], size: [1344, 768],
        frames: 124, steps: 8, prompt: "… (animali, volti, persone che parlano). Suono: …" },
    ],
  };
  const SUBJECT_MAX_SIDE = 1024; // a subject image is sent at most this many pixels on its longer side

  const media = {
    refs: { image: [], video: [] }, // per slot: { img, name, role } of the reference image chosen (role: the slot it was given to), or undefined
    job: null, // the job that runs, or the last that ran
    queue: [], // the waiting jobs, both kinds, in the order they came; `paused` of each says what keeps it, also while others go ahead of it
    paused: null, // what keeps the queue from starting any job: {code, by, message}, with `owner` when only "Riprendi" ends it, or null
    failed: [], // the failed jobs that nobody has dismissed, oldest first
    items: [],
    shown: { image: null, video: null }, // the history item in each result card
    own: { image: {}, video: {} }, // width, height and frames of the last result used again: one more format and length to choose
    drawn: { image: "", video: "" }, // the models each form was last drawn for (`populate`)
    blobs: new Map(), // file -> object URL, only when the launcher asks for an API key
    notified: null, // the id of the last finished job already announced
    submitting: false,
  };

  // ------------------------------------------------------------------ helpers

  const ids = (kind, name) => `#${KINDS[kind].tab}-${name}`;
  const node = (kind, name) => $(ids(kind, name));
  const modelsOf = (kind) => asArray(F.state.models).filter((model) => asObject(model.media) && model.media.kind === kind);
  // runnable on its own engine (ComfyUI or stable-diffusion.cpp): the matrix chose the engine the family names
  const runnable = (model) => Boolean(model && asObject(model.decision) && asObject(model.media)
    && model.decision.choice === model.media.engine);

  /** What the machine lacks now for a model it can run: the gates of its engine's row that refuse it when all of them are about this machine (kind `resource`: the
   * free RAM), else none. The launcher keeps such a job in its queue until the memory is there (mediajobs.py), so it can be sent. */
  function lacking(model) {
    const engines = asObject(asObject(model && model.decision) && model.decision.engines) || {};
    const failing = asArray((asObject(engines[model && model.media.engine]) || {}).gates).filter((gate) => !gate.ok);
    return failing.every((gate) => gate.kind === "resource") ? failing : [];
  }

  const queueable = (model) => runnable(model) || lacking(model).length > 0;
  const active = (job) => Boolean(job && ACTIVE.includes(job.state));
  const storageKey = (kind) => `firemine.media.${kind}.model`;

  function selectedModel(kind) {
    const id = node(kind, "model").value;
    return modelsOf(kind).find((model) => String(model.id) === id) || null;
  }

  function settingsOf(model) {
    return asObject(model && model.media && model.media.settings) || { params: {}, sizes: [] };
  }

  /** Whether the model takes these settings (media.py check_params: the bounds and the step of each, the most pixels). */
  function takes(settings, values) {
    return Object.entries(values).every(([name, value]) => {
      const bounds = asObject((asObject(settings.params) || {})[name]);
      return bounds && isNum(value) && value >= bounds.min && value <= bounds.max && (value - bounds.min) % (bounds.step || 1) === 0;
    }) && !(values.width * values.height > settings.max_pixels);
  }

  function shapeName(width, height) {
    return width === height ? "Quadrato" : width > height ? "Orizzontale" : "Verticale";
  }

  /** "Quadrato, 1024 × 1024": the shape in words, then the pixels. */
  function sizeLabel(width, height) {
    return `${shapeName(width, height)}, ${width} × ${height}`;
  }

  /** The format drawn to scale: its longer side 22 px. */
  function shapeStyle(width, height) {
    const side = 22;
    const w = width >= height ? side : Math.round((side * width) / height);
    const h = height >= width ? side : Math.round((side * height) / width);
    return `width: ${w}px; height: ${h}px`;
  }

  /** Seconds of a clip: its frames at its frame rate. */
  function seconds(frames, fps) {
    return isNum(frames) && isNum(fps) && fps > 0 ? frames / fps : null;
  }

  /** "2,3 s": a clip's length for labels. */
  function secondsText(frames, fps) {
    const s = seconds(frames, fps);
    return isNum(s) ? `${fmtNum(s, s < 10 && Math.abs(s - Math.round(s)) > 0.05 ? 1 : 0)} s` : "video";
  }

  /** The address of a result: direct when the launcher needs no key (the browser loads it lazily and can seek a
   * video), else an object URL of the bytes fetched with the key (an <img> cannot send a header). */
  async function fileUrl(item, download) {
    const path = `/api/media/files/${encodeURIComponent(item.file)}`;
    if (!Object.keys(F.authHeaders()).length) return download ? `${path}?download=1` : path;
    if (!media.blobs.has(item.file)) {
      const response = await fetch(path, { headers: F.authHeaders() });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      media.blobs.set(item.file, URL.createObjectURL(await response.blob()));
    }
    return media.blobs.get(item.file);
  }

  function mediaElement(item, controls) {
    const element = item.kind === "video"
      ? el("video", { class: "media-asset", playsinline: true, muted: !controls, loop: true, preload: "metadata",
        controls, "aria-label": item.prompt })
      : el("img", { class: "media-asset", alt: item.prompt, loading: "lazy", decoding: "async" });
    if (item.kind === "video" && !controls) element.muted = true;
    fileUrl(item, false).then((url) => { element.src = url; }).catch(() => {
      element.replaceWith(el("p", { class: "empty", text: "File non disponibile." }));
    });
    return element;
  }

  // ------------------------------------------------------------------ the form

  function populate(kind) {
    const select = node(kind, "model");
    const models = modelsOf(kind);
    const previous = select.value || F.readStorage(storageKey(kind)) || "";
    // a family can name the quantization measured best (media.py `quant`): that file is marked and proposed first
    const recommended = (model) => model.media.recommended === true;
    // the user's preferred family (media.py `preferred`) comes before everything else
    const preferred = (model) => model.media.preferred === true;
    const labels = models.map((model) => `${model.name || model.id}${preferred(model) ? " (preferito)" : recommended(model) ? " (consigliato)" : ""}${
      runnable(model) ? "" : queueable(model) ? " — aspetta la RAM" : " — non pronto"}`);
    // the models are read again every few seconds while one waits for RAM (`followRefusal`): a form that would show the same is left as it is, focus and all
    const drawn = JSON.stringify(models.map((model, index) => [model.id, labels[index], model.media]));
    if (drawn === media.drawn[kind]) {
      updateControls();
      return;
    }
    media.drawn[kind] = drawn;
    const options = models.map((model, index) => el("option", { value: String(model.id), text: labels[index] }));
    if (!options.length) options.push(el("option", { value: "", text: "Nessun modello registrato" }));
    select.replaceChildren(...options);
    const known = models.map((model) => String(model.id));
    const first = models.find((model) => runnable(model) && preferred(model))
      || models.find((model) => runnable(model) && recommended(model)) || models.find(runnable) || models.find(queueable) || models[0];
    select.value = known.includes(previous) ? previous : first ? String(first.id) : "";
    node(kind, "nomodel").hidden = models.length > 0;
    populateTemplates(kind);
    renderSettings(kind);
    updateControls();
  }

  function renderSettings(kind) {
    const settings = settingsOf(selectedModel(kind));
    const params = asObject(settings.params) || {};
    const picker = node(kind, "sizes");
    const checked = $("input:checked", picker);
    const previous = checked ? checked.value : "";
    const sizes = asArray(settings.sizes).filter((size) => Array.isArray(size) && size.length === 2);
    const { width: ownWidth, height: ownHeight, frames: ownFrames } = media.own[kind];
    if (takes(settings, { width: ownWidth, height: ownHeight }) && !sizes.some(([w, h]) => w === ownWidth && h === ownHeight)) sizes.push([ownWidth, ownHeight]);
    const cards = sizes.map(([width, height], index) => el("label", { class: "radio-card size-card" }, [
      el("input", { type: "radio", name: `${kind}-size`, value: `${width}x${height}`,
        checked: previous ? previous === `${width}x${height}` : index === 0 }),
      el("span", { class: "size-shape", style: shapeStyle(width, height), "aria-hidden": "true" }),
      el("span", { class: "size-text", "aria-label": sizeLabel(width, height) }, [
        el("span", { text: shapeName(width, height) }), el("span", { class: "size-dims", text: `${width} × ${height}` }),
      ]),
    ]));
    if (cards.length && !cards.some((card) => $("input", card).checked)) $("input", cards[0]).checked = true;
    picker.replaceChildren(el("legend", { text: "Formato" }), ...cards);
    // at most six formats a row, and balanced rows (seven make four and three, not six and one)
    picker.style.setProperty("--size-cols", String(Math.ceil(cards.length / Math.ceil(cards.length / 6)) || 1));
    picker.hidden = !cards.length;

    const steps = asObject(params.steps);
    const stepsInput = node(kind, "steps");
    const choice = stepsChoice(kind);
    // a few fixed step counts (HyperFlow: 4, 6 or 8, each with its own schedule) are a choice, not a number to type
    const counts = steps ? Math.floor((steps.max - steps.min) / (steps.step || 1)) + 1 : 0;
    const few = counts > 0 && counts <= 4;
    stepsInput.hidden = few;
    choice.hidden = !few;
    if (steps && few) {
      const before = choice.value;
      const values = Array.from({ length: counts }, (_, i) => steps.min + i * (steps.step || 1));
      choice.replaceChildren(...values.map((value) => el("option", {
        value: String(value), text: `${value}${value === steps.default ? " (consigliato)" : ""}`,
      })));
      choice.value = values.map(String).includes(before) ? before : String(steps.default);
    } else if (steps) {
      Object.assign(stepsInput, { min: steps.min, max: steps.max, step: steps.step || 1 });
      stepsInput.placeholder = `${steps.default} (consigliato)`;
    } else {
      stepsInput.hidden = true;
    }
    // a count typed for another model goes when this one does not show the field, or does not take the count
    const typed = Number(stepsInput.value);
    if (stepsInput.hidden || typed < steps.min || typed > steps.max) stepsInput.value = "";
    // a distilled schedule (LTX-2.5: 8 + 3, FLUX.2 klein: 4) is the one the model was trained for: shown, not offered
    const fixed = node(kind, "steps-fixed");
    fixed.hidden = !settings.steps_fixed;
    fixed.textContent = settings.steps_fixed ? `${settings.steps_fixed}, fissi: il modello distillato è addestrato per questi passi` : "";
    // a model without a negative prompt (FLUX.2 klein) refuses one (media.py takes_negative)
    node(kind, "negative-field").hidden = settings.negative === false;
    const sound = node(kind, "sound-field");
    if (sound) sound.hidden = !asObject(params.sound);
    if (kind === "video") {
      // the lengths the family offers (media.py `lengths`: on its frame grid, 4k+1 for Wan, 8k+1 for LTX-2.5,
      // 17k+5 for MiniMax-H3)
      const frames = asObject(params.frames) || {};
      const fps = isNum(settings.fps) ? settings.fps : 24;
      const select = $("#video-length");
      const before = select.value;
      const choices = asArray(settings.lengths).filter(isNum);
      if (takes(settings, { frames: ownFrames }) && !choices.includes(ownFrames)) choices.push(ownFrames);
      choices.sort((a, b) => a - b);
      select.replaceChildren(...choices.map((count) => el("option", {
        value: String(count),
        text: `${secondsText(count, fps)} · ${count} fotogrammi${count === frames.default ? " (consigliato)" : ""}`,
      })));
      select.value = choices.map(String).includes(before) ? before : String(choices.includes(frames.default) ? frames.default : choices[0] || "");
    }
    const audio = node(kind, "audio");
    if (audio) audio.hidden = !settings.audio;
    const hires = node(kind, "hires-field");
    if (hires) hires.hidden = !asObject(params.hires_width);
    renderRefs(kind);
  }

  /** The select that replaces the steps field when a family offers only a few step counts (made once). */
  function stepsChoice(kind) {
    let choice = node(kind, "steps-choice");
    if (!choice) {
      choice = el("select", { id: `${KINDS[kind].tab}-steps-choice`, "aria-label": "Passi", hidden: true });
      node(kind, "steps").after(choice);
    }
    return choice;
  }

  /** Puts a step count in the control that the selected model shows for it: the field (without a count it is emptied) or the select. */
  function setSteps(kind, count) {
    const field = node(kind, "steps");
    const choice = stepsChoice(kind);
    if (!field.hidden) field.value = isNum(count) ? String(count) : "";
    else if (!choice.hidden && isNum(count)) choice.value = String(count);
  }

  // ------------------------------------------------------------------ templates and reference images

  function populateTemplates(kind) {
    const select = node(kind, "template");
    const families = new Set(modelsOf(kind).map((model) => model.media.family));
    select.replaceChildren(el("option", { value: "", text: "Nessuno" }), ...TEMPLATES[kind].map((template, index) => {
      const installed = template.families.some((family) => families.has(family));
      return el("option", { value: String(index), disabled: !installed,
        text: `${template.name}${installed ? "" : " — modello non installato"}` });
    }));
  }

  function applyTemplate(kind) {
    const template = TEMPLATES[kind][Number(node(kind, "template").value)];
    if (!node(kind, "template").value || !template) return;
    const fitting = modelsOf(kind).filter((m) => template.families.includes(m.media.family));
    const chosen = selectedModel(kind);
    const model = fitting.includes(chosen) && queueable(chosen) ? chosen : fitting.find(runnable) || fitting.find(queueable) || fitting[0];
    if (!model) return;
    node(kind, "model").value = String(model.id);
    renderSettings(kind);
    node(kind, "prompt").value = template.prompt;
    const size = $(`input[value="${template.size[0]}x${template.size[1]}"]`, node(kind, "sizes"));
    if (size) size.checked = true;
    if (template.frames) $("#video-length").value = String(template.frames);
    if (template.steps) setSteps(kind, template.steps);
    renderRefs(kind);
    updateControls();
    node(kind, "prompt").focus();
  }

  function roleText(role) {
    if (role === "subject") return "soggetto";
    if (role === "first") return "fotogramma iniziale";
    if (role === "last") return "fotogramma finale";
    const fraction = Number(String(role).split(":")[1]);
    const settings = settingsOf(selectedModel("video"));
    const total = seconds(Number($("#video-length").value), isNum(settings.fps) ? settings.fps : 24);
    return isNum(total) ? `fotogramma a ${fmtNum(fraction * total, 1)} s` : "fotogramma intermedio";
  }

  /** What the page calls the image of slot `index`: "immagine 1" for a subject, a frame by its role. */
  function refLabel(role, index) {
    return role === "subject" ? `immagine ${index + 1}` : roleText(role);
  }

  /** The slots of another model mean something else: each reference image moves to the first free slot of its own role, and one that the model has no slot
   * for leaves the form, with a toast that names it (it would be sent from a slot the page does not draw, or as another role). */
  function fitRefs(kind, slots) {
    const refs = media.refs[kind];
    const fitted = refs.map((ref, index) => (ref && ref.role === slots[index] ? ref : undefined));
    const dropped = [];
    for (const ref of refs.filter((held) => held && !fitted.includes(held))) {
      const slot = slots.findIndex((role, index) => role === ref.role && !fitted[index]);
      if (slot < 0) dropped.push(ref.name);
      else fitted[slot] = ref;
    }
    media.refs[kind] = fitted;
    if (dropped.length) toast(`${dropped.length === 1 ? "Tolta dal modulo l'immagine" : "Tolte dal modulo le immagini"} di riferimento che questo modello non accetta: ${dropped.join(", ")}.`, "warn");
  }

  function renderRefs(kind) {
    const slots = asArray(asObject(settingsOf(selectedModel(kind))).references);
    fitRefs(kind, slots);
    const refs = media.refs[kind];
    // subject slots come first ("immagine 1", "immagine 2"…), then the frames, named by their role; a model may have both
    const subjects = slots.filter((role) => role === "subject").length;
    const frames = slots.length - subjects;
    const usedSubjects = refs.slice(0, subjects).filter(Boolean).length;
    const usedFrames = refs.slice(subjects).filter(Boolean).length;
    node(kind, "refs-count").textContent = !slots.length ? ""
      : subjects && frames ? `soggetti ${usedSubjects} / ${subjects} · fotogrammi ${usedFrames} / ${frames}`
        : `${usedSubjects + usedFrames} / ${slots.length}`;
    const subjectHelp = "Chiama i soggetti nella descrizione «immagine 1», «immagine 2»…: il modello ne tiene l'aspetto (persona, animale, oggetto). Usa immagini del solo soggetto su sfondo semplice: una scena intera viene ricopiata come scena.";
    node(kind, "refs-help").textContent = !slots.length
      ? `Questo modello non accetta immagini di riferimento.${kind === "video"
        ? " Per un soggetto preciso: crealo in Immagini con le immagini di riferimento, poi «Anima con LTX-2.5»." : ""}`
      : subjects && frames
        ? `${subjectHelp} In alternativa ai soggetti, i fotogrammi (iniziale, intermedio, finale), ritagliati al formato scelto.${asObject(settingsOf(selectedModel(kind))).reference_exclusive ? " Soggetti e fotogrammi non vanno insieme nello stesso video: per un fotogramma iniziale con i tuoi soggetti crea prima l'immagine in Immagini, poi «Anima con LTX-2.5»." : ""}`
        : subjects
          ? subjectHelp
          : "Le immagini diventano fotogrammi del video, ritagliate al formato scelto; ognuna è facoltativa.";
    // subjects fill in order, so only the filled ones and the next empty one are shown; every frame slot is shown
    const shown = slots.map((role, index) => index).filter((index) => slots[index] !== "subject" || index <= usedSubjects);
    node(kind, "refs").replaceChildren(...shown.map((index) => {
      const role = slots[index];
      const ref = refs[index];
      const name = refLabel(role, index);
      // under a small tile a frame says only where it goes: "inizio", "a 2,5 s", "fine" (the title keeps the full name)
      const caption = role === "first" ? "inizio" : role === "last" ? "fine"
        : role === "subject" ? name : name.replace(/^fotogramma /, "");
      const pick = el("button", { class: "media-ref-slot", type: "button",
        title: ref ? `Cambia ${name}: ${ref.name}` : `Aggiungi ${name}` },
      [ref ? el("img", { src: ref.img.src, alt: `${name}: ${ref.name}` }) : icon("plus")]);
      pick.addEventListener("click", () => {
        media.pick = { kind, slot: index };
        node(kind, "refs-add").click();
      });
      const parts = [pick, el("span", { class: "media-ref-name", text: caption, title: name })];
      if (ref) {
        const remove = el("button", { class: "media-ref-remove", type: "button", title: `Togli ${name}`,
          "aria-label": `Togli ${name}` }, [icon("x")]);
        remove.addEventListener("click", () => {
          if (role === "subject") { // the other subjects move up and stay numbered in order; the frames stay put
            refs.splice(index, 1);
            refs.splice(subjects - 1, 0, undefined);
          } else refs[index] = undefined;
          renderRefs(kind);
        });
        parts.push(remove);
      }
      return el("div", { class: "media-ref" }, parts);
    }));
    // reference images and the second pass do not go together (media.py check_params): with an image its choice is "No", and a line says why
    const hires = node(kind, "hires");
    if (hires) {
      hires.disabled = usedSubjects + usedFrames > 0;
      if (hires.disabled) hires.value = "";
      node(kind, "hires-note").hidden = !hires.disabled;
    }
  }

  function addRefs(kind, files) {
    const slots = asArray(asObject(settingsOf(selectedModel(kind))).references);
    const refs = media.refs[kind];
    const subjects = slots.filter((role) => role === "subject").length; // subject slots come first
    // the first empty slot from `start` on, or -1 when every slot is taken
    const free = (start) => slots.findIndex((_, i) => i >= start && !refs[i]);
    const exclusive = Boolean(asObject(settingsOf(selectedModel(kind))).reference_exclusive);
    // without a chosen slot: the first free one; with frames in use on an exclusive model, the first free frame slot
    let slot = media.pick && media.pick.kind === kind ? media.pick.slot
      : free(exclusive && refs.slice(subjects).some(Boolean) ? subjects : 0);
    if (slot >= 0 && slots[slot] === "subject") {
      slot = Math.min(slot, refs.slice(0, subjects).filter(Boolean).length); // no gaps between subject images
    }
    // a model whose subjects and frames do not go together (reference_exclusive): refuse the second kind, say why
    if (slot >= 0 && exclusive
        && refs.some((ref, i) => ref && (slots[i] === "subject") !== (slots[slot] === "subject"))) {
      media.pick = null;
      toast("Soggetti e fotogrammi non vanno insieme nello stesso video. Per un fotogramma iniziale con i tuoi soggetti: crea l'immagine in Immagini con i soggetti, poi «Anima con LTX-2.5».", "warn");
      return;
    }
    let ignored = 0;
    for (const file of files) {
      if (slot < 0 || slot >= slots.length) { ignored += 1; continue; }
      const index = slot;
      const img = new Image();
      img.onload = () => {
        media.refs[kind][index] = { img, name: file.name, role: slots[index] };
        const prompt = node(kind, "prompt");
        const name = `immagine ${index + 1}`;
        if (slots[index] === "subject" && !new RegExp(`\\b${name}\\b`, "i").test(prompt.value)) {
          prompt.value = `${prompt.value.trim()} ${name}`.trim();
        }
        renderRefs(kind);
      };
      img.src = URL.createObjectURL(file);
      // several files: subjects fill the subject slots in order and stop there; frames fill the free frame slots
      slot = slots[index] === "subject" ? (index + 1 < subjects ? index + 1 : -1) : free(index + 1);
    }
    media.pick = null;
    if (ignored) toast(`Questo modello accetta al massimo ${slots.length} immagini: ${ignored === 1 ? "una non aggiunta" : `${ignored} non aggiunte`}.`, "warn");
  }

  /** A reference image as the request carries it: frames cropped to the clip's format, subjects scaled down. */
  function refUrl(ref, role, params) {
    const frame = role !== "subject";
    const { naturalWidth: w, naturalHeight: h } = ref.img;
    const scale = frame ? Math.max(params.width / w, params.height / h) : Math.min(1, SUBJECT_MAX_SIDE / Math.max(w, h));
    const canvas = document.createElement("canvas");
    canvas.width = frame ? params.width : Math.round(w * scale);
    canvas.height = frame ? params.height : Math.round(h * scale);
    canvas.getContext("2d").drawImage(ref.img, (canvas.width - w * scale) / 2, (canvas.height - h * scale) / 2,
      w * scale, h * scale);
    return canvas.toDataURL("image/jpeg", 0.92);
  }

  /** The video model that takes a first frame, one that can start now before one that waits for RAM; or undefined. */
  function animator() {
    const fitting = modelsOf("video").filter((model) => asArray(settingsOf(model).references).includes("first"));
    return fitting.find(runnable) || fitting.find(queueable);
  }

  /** A picture's "Anima con LTX-2.5": the two-step path for a subject in a clip (the picture made from the reference
   * images becomes the clip's first frame); only when a video model takes a first frame. */
  function animateButton(kind, item) {
    const model = animator();
    if (kind !== "image" || !model) return null;
    const button = el("button", { class: "btn small", type: "button" },
      [icon("play"), el("span", { text: `Anima con ${model.media.label || model.name}` })]);
    button.addEventListener("click", () => animate(item));
    return button;
  }

  async function animate(item) {
    const model = animator();
    if (!model) return;
    const img = new Image();
    img.onload = () => {
      node("video", "model").value = String(model.id);
      media.refs.video = [{ img, name: "immagine creata", role: "first" }]; // renderRefs moves it to the slot of the first frame
      renderSettings("video");
      const prompt = typedPrompt(item);
      node("video", "prompt").value = prompt;
      updateControls();
      const names = [...new Set(prompt.match(/\bimmagine \d+\b/gi))];
      if (names.length) toast(`Il video parte dall'immagine creata e non riceve ${names.map((name) => `«${name}»`).join(", ")}: nella descrizione scrivi chi è il soggetto.`, "info");
      window.location.hash = "#video";
    };
    img.src = await fileUrl(item, false);
  }

  function readParams(kind) {
    const settings = settingsOf(selectedModel(kind));
    const spec = asObject(settings.params) || {};
    const prompt = node(kind, "prompt").value.trim();
    const params = { prompt };
    const size = $("input:checked", node(kind, "sizes"));
    if (size) {
      const [width, height] = size.value.split("x").map(Number);
      Object.assign(params, { width, height });
    }
    const choice = stepsChoice(kind);
    const steps = choice.hidden ? node(kind, "steps").value.trim() : choice.value;
    if (steps && asObject(spec.steps)) params.steps = Number(steps); // the launcher refuses a setting that the model does not have
    const seed = node(kind, "seed").value.trim();
    if (seed) params.seed = Number(seed);
    const negative = node(kind, "negative-field").hidden ? "" : node(kind, "negative").value.trim();
    if (negative) params.negative = negative;
    if (kind === "video" && $("#video-length").value) params.frames = Number($("#video-length").value);
    const sound = node(kind, "sound-field");
    if (sound && !sound.hidden) params.sound = node(kind, "sound").checked ? 1 : 0;
    const slots = asArray(settings.references);
    const refs = media.refs[kind].slice(0, slots.length);
    if (refs.some(Boolean) && params.width) {
      const last = refs.reduce((found, ref, index) => (ref ? index : found), -1);
      params.reference_images = slots.slice(0, last + 1).map((role, index) => (refs[index] ? refUrl(refs[index], role, params) : null));
    }
    // the second pass (MiniMax-H3): the chosen size times the factor, on the 32-pixel grid, within the family's bounds
    const hires = node(kind, "hires");
    const bounds = asObject(spec.hires_width);
    if (hires && bounds && hires.value && params.width) {
      const scale = Number(hires.value);
      const grow = (value) => Math.min(bounds.max, Math.round((value * scale) / 32) * 32);
      Object.assign(params, { hires_width: grow(params.width), hires_height: grow(params.height) });
    }
    return params;
  }

  function engineHint(kind, model) {
    const engine = asObject(F.state.status && F.state.status.engine) || {};
    if (!model) return "";
    const missing = lacking(model);
    if (missing.length) return `Adesso manca la RAM. ${lackText(missing)}. Se lo metti in coda, il lavoro parte da solo appena la RAM c'è.`;
    if (!runnable(model)) {
      const problems = asArray(model.media && model.media.problems).map((problem) => problem.message).filter(Boolean);
      return problems.length ? `Questo modello non è pronto: ${problems.join("; ")}.`
        : "Questo modello non è pronto su questo computer: guarda il perché nella scheda Modelli.";
    }
    const name = F.engineLabel(model.media.engine);
    if (engine.state === "ready" && engine.engine === model.media.engine && engine.model_id === model.id) {
      return `${name} è già acceso con questo modello: si parte subito.`;
    }
    const running = ["starting", "ready"].includes(engine.state) && engine.model_id
      ? `firemine spegne ${F.modelLabel(engine.model_id)} e ` : "firemine ";
    return `${running}avvia ${name} prima di cominciare: la prima volta serve un minuto in più per caricare il modello.`;
  }

  /** What the machine lacks, from the gates that refuse a model, without a full stop: in Italian and with the GiB to free where the page has the words for the gate. */
  function lackText(gates) {
    return gates.map((gate) => {
      const said = F.explain("gate", gate);
      return (said.italian || said.detail || said.title).replace(/\.$/, "");
    }).join("; ");
  }

  /** Why the queue starts no job at all now (mediajobs.py `_hold`), and what ends it. */
  function pausedText(paused) {
    const why = {
      interrupted: "La coda è ferma: il computer o firemine si è spento all'improvviso con dei lavori in coda",
      engine_stop_asked: "La coda è ferma perché hai fermato il motore",
      engine_told_to_stop: "In attesa: un altro programma ha fermato il motore, e forse la scheda video gli serve ancora",
      gpu_asked: `In attesa della scheda video: la chiede ${paused.by || "un altro programma"}`,
      gpu_released: `In attesa della scheda video: ${paused.by || "un altro programma"} l'ha appena lasciata e potrebbe riprenderla`,
      bench_running: "In attesa della scheda video: è in corso un benchmark o una calibrazione",
    }[paused.code] || `In attesa della scheda video${paused.by ? `: la usa ${paused.by}` : ""}`;
    const then = paused.owner ? "Premi «Riprendi» per farla ripartire."
      : paused.code === "engine_told_to_stop" ? "La coda riparte da sola quando nessuno usa il motore per 30 secondi, o subito se premi «Riprendi»." : "La coda riparte da sola.";
    return `${why}. ${then}`;
  }

  /** Whether `paused` is that of one model alone: the engine does not start with it, and did with another or had no other to try (mediajobs.py `_keep`). Its file may be damaged. */
  const refused = (paused) => Boolean(paused.model_id) && !asArray(paused.gates).length;

  /** Whether "Riprendi" is offered for what keeps the queue or a job: it waits for a person, or for longer than a person may want. */
  const resumable = (paused) => Boolean(paused && (paused.owner || paused.code === "engine_told_to_stop" || refused(paused)));

  /** The waiting jobs that something of their own keeps (mediajobs.py `_waits`: the RAM for their model, an engine that does not start), while the others go ahead. */
  const keptJobs = () => media.queue.filter((job) => asObject(job.paused) && job.paused.code === "engine_unavailable");

  const engineOf = (job) => {
    const model = modelsOf(job.kind).find((one) => String(one.id) === String(job.model_id));
    return model ? F.engineLabel(model.media.engine) : "il motore";
  };

  /** Whether a job of `keptJobs` waits for the RAM, as every job of its model; else for its engine, as every job of that engine, or of its model (`refused`). */
  const forRam = (job) => asArray(job.paused.gates).length > 0;

  /** What a job of `keptJobs` waits for, in two words for its line of the queue, and in full. */
  const keptMark = (job) => (forRam(job) ? "aspetta la RAM" : refused(job.paused) ? "non si avvia" : `aspetta ${engineOf(job)}`);

  function keptText(job) {
    const { gates, owner, reason, message } = job.paused;
    const model = job.model_name || job.model_id;
    if (forRam(job)) return `${model} aspetta la RAM, e riprovo ogni minuto. ${lackText(gates)}.`;
    if (refused(job.paused)) {
      return `${model} non si avvia${owner ? ". Guarda il Log, poi" : ", e tra poco riprovo da solo:"} premi «Riprendi» per riprovare${owner ? "" : " subito"}, `
        + `oppure togli dalla coda i lavori che lo usano (${reason || message}).`;
    }
    const name = engineOf(job).replace(/^i/, "I");
    const what = owner ? "non si avvia. Guarda il Log, poi premi «Riprendi»" : "non è partito: riprovo tra un minuto";
    return `${name} ${what} (${reason || message}).`;
  }

  function updateControls() {
    const job = media.job;
    const waiting = media.queue.length;
    // a job sent while another runs or waits goes to the end of the launcher's queue
    const busy = active(job) || waiting > 0 || Boolean(media.paused);
    for (const kind of Object.keys(KINDS)) {
      const model = selectedModel(kind);
      const mine = job && job.kind === kind && active(job);
      const go = node(kind, "go");
      go.disabled = media.submitting || !queueable(model) || !F.state.online;
      const label = $("span", go);
      if (!go.dataset.label) go.dataset.label = label.textContent;
      label.textContent = busy || lacking(model).length ? "Metti in coda" : go.dataset.label;
      const stop = node(kind, "stop");
      stop.hidden = !mine;
      stop.disabled = Boolean(mine && job.stopping); // received: the engine obeys between two steps, and a second stop has nothing to hit
      $("span", stop).textContent = stop.disabled ? "Mi sto fermando…" : "Ferma";
      let hint = engineHint(kind, model);
      if (busy && queueable(model)) {
        const now = active(job) ? `Si sta creando ${KINDS[job.kind].one}${waiting ? ` e ${waiting === 1 ? "uno è" : `${waiting} sono`} in coda` : ""}`
          : waiting === 1 ? "Un lavoro è in coda" : `${waiting} lavori sono in coda`;
        // why the queue or a job of it waits is said once, in the list below: here only what becomes of a new job of this model
        const held = media.paused && media.paused.owner && media.paused.code !== "engine_unavailable"; // the whole queue
        const like = keptJobs().find((other) => (other.paused.model_id ? String(other.model_id) === String(model.id) : engineOf(other) === F.engineLabel(model.media.engine)));
        const then = held ? "il tuo va in coda, che riparte con «Riprendi»" : !like ? "il tuo va in coda e parte da solo"
          : refused(like.paused) ? "il tuo va in coda e aspetta come gli altri di questo modello, che non si avvia"
          : `il tuo va in coda e ${keptMark(like)}${forRam(like) ? " come gli altri di questo modello" : like.paused.owner ? ", che riparte con «Riprendi»" : " come gli altri"}`;
        hint = `${now}: ${then}.${lacking(model).length && !(like && forRam(like)) ? ` Adesso però manca la RAM. ${lackText(lacking(model))}.` : ""}`;
      }
      node(kind, "hint").textContent = hint;
    }
  }

  async function submit(kind) {
    const model = selectedModel(kind);
    const params = readParams(kind);
    if (!params.prompt) {
      toast("Scrivi prima una descrizione.", "warn");
      node(kind, "prompt").focus();
      return;
    }
    if (!model) return;
    media.submitting = true;
    updateControls();
    try {
      const data = await api("/api/media/jobs", { method: "POST", body: { model_id: model.id, params } });
      const job = asObject(data && data.job);
      F.writeStorage(storageKey(kind), String(model.id));
      if (job && isNum(job.position) && (job.position > 1 || active(media.job))) toast(`In coda: posizione ${job.position}.`, "info");
      await refreshJob();
      poller.kick();
    } catch (err) {
      toast(errorText(err), "bad");
    } finally {
      media.submitting = false;
      updateControls();
    }
  }

  /** POST /api/media/jobs/<action>: `cancel` ({id} one job, {all: true} everything; the job on the page is stopped by its id, so that a second tap
   * cannot stop the next one), `resume` the queue (`resumable`), `dismiss` a failed job ({id}). */
  async function queueAction(action, body) {
    try {
      await api(`/api/media/jobs/${action}`, { method: "POST", body });
      await refreshJob();
      poller.kick();
    } catch (err) {
      toast(errorText(err), "bad");
    }
  }

  const cancel = (body) => queueAction("cancel", body);

  // ------------------------------------------------------------------ progress

  function stageText(job) {
    if (job.state === "loading") {
      const model = modelsOf(job.kind).find((one) => String(one.id) === String(job.model_id));
      return `Avvio ${model ? `di ${F.engineLabel(model.media.engine)}` : "del motore"} e del modello…`;
    }
    if (job.state === "queued") return "In coda…";
    if (job.state === "saving") return STAGE_TEXT.save;
    const text = STAGE_TEXT[job.stage];
    if (job.stage === "sample") {
      return isNum(job.step) && isNum(job.steps) ? `Generazione: passo ${job.step} di ${job.steps}` : "Generazione…";
    }
    if (asObject(text)) return text[job.kind];
    return text || "In corso…";
  }

  /** The job that runs, on the page of its kind. One that failed is in the list "Non riusciti" of both pages (`renderFailed`). */
  function renderJob() {
    const job = media.job;
    for (const kind of Object.keys(KINDS)) {
      const box = node(kind, "job");
      box.hidden = !(active(job) && job.kind === kind);
      if (box.hidden) continue;
      const progress = node(kind, "progress");
      const sampling = job.stage === "sample" && isNum(job.step) && isNum(job.steps) && job.steps > 0;
      node(kind, "job-label").textContent = stageText(job);
      if (sampling) {
        const pct = Math.round((job.step / job.steps) * 100);
        progress.value = pct;
        node(kind, "job-pct").textContent = `${pct}%`;
      } else {
        progress.removeAttribute("value"); // indeterminate while the stage has no steps
        node(kind, "job-pct").textContent = "";
      }
      const elapsed = isNum(job.elapsed_s) ? `Trascorsi ${fmtDuration(job.elapsed_s)}.` : "";
      const detail = job.state === "loading" ? " Il modello di linguaggio viene spento per liberare la scheda video." : "";
      node(kind, "job-msg").textContent = `${elapsed}${detail}`;
      renderSteps(kind, job);
    }
    updateControls();
  }

  // the list of steps: mediajobs.py `timeline` (the stages seen, each with its start from the job's start) and the
  // family's `stage_plan` (all its stages in order); a launcher without them shows the running stage only
  const STEP_TEXT = {
    start: "Avvio del motore e del modello", load: "Caricamento dei pesi", encode: "Lettura della descrizione",
    sample: "Generazione", decode: { image: "Decodifica dell'immagine", video: "Decodifica dei fotogrammi" },
    audio: "Decodifica dell'audio", save: "Salvataggio del file",
  };
  const STAGE_ORDER = ["load", "encode", "sample", "decode", "audio", "save"];

  function stepName(stage, kind, pass, passes) {
    const text = asObject(STEP_TEXT[stage]) ? STEP_TEXT[stage][kind] : STEP_TEXT[stage] || stage;
    return stage === "sample" && passes > 1 ? `${text} · passata ${pass}` : text;
  }

  function renderSteps(kind, job) {
    const model = modelsOf(kind).find((m) => String(m.id) === String(job.model_id));
    const settings = settingsOf(model);
    const failed = job.state === "failed";
    const now = isNum(job.elapsed_s) ? job.elapsed_s : 0;
    let seen = asArray(job.timeline).filter((entry) => asObject(entry) && entry.stage);
    if (!seen.length) {
      seen = [{ stage: "start", t: 0 }];
      if (job.stage) seen.push({ stage: job.stage, t: null, step: job.step, steps: job.steps, pass: 1 });
    }
    // LTX-2.5's distilled schedule names its passes ("8 + 3"): the passes still to come are listed with their steps
    const planned = String(settings.steps_fixed || "").split("+").map((part) => Number(part.trim())).filter(isNum);
    const passesSeen = seen.filter((entry) => entry.stage === "sample").length;
    const passes = Math.max(planned.length, passesSeen);
    const sound = !(asObject(job.params) && job.params.sound === 0);
    const plan = (asArray(settings.stage_plan).length ? settings.stage_plan : STAGE_ORDER)
      .filter((stage) => sound || stage !== "audio");
    const current = seen[seen.length - 1];
    const items = seen.map((entry, index) => {
      const next = seen[index + 1];
      const last = !next;
      const state = !last || job.state === "succeeded" ? "done" : failed ? "failed" : "current";
      let meta = "";
      if (state === "done" && isNum(entry.t) && next && isNum(next.t)) meta = fmtDuration(Math.max(0, next.t - entry.t));
      if (state === "current") {
        const running = isNum(entry.t) ? Math.max(0, now - entry.t) : null;
        if (entry.stage === "sample" && isNum(job.step) && isNum(job.steps) && job.steps > 0) {
          const left = job.step > 0 && running !== null ? (running / job.step) * (job.steps - job.step) : null;
          meta = `passo ${job.step} di ${job.steps}${left !== null && job.step < job.steps ? ` · circa ${fmtDuration(left)} alla fine` : ""}`;
        } else if (running !== null) meta = `da ${fmtDuration(running)}`;
      }
      if (state === "done" && entry.stage === "sample" && isNum(entry.steps)) meta = `${entry.steps} passi${meta ? ` · ${meta}` : ""}`;
      return { name: stepName(entry.stage, kind, entry.pass || 1, passes), state, meta };
    });
    if (!failed && job.state !== "succeeded") {
      // what is left: the further passes the schedule names, then the stages after the running one
      // past the furthest stage seen (a workflow may load again after reading the description)
      const at = Math.max(-1, ...seen.map((entry) => plan.indexOf(entry.stage)));
      if (current.stage === "sample") {
        for (let pass = (current.pass || 1) + 1; pass <= planned.length; pass += 1) {
          items.push({ name: stepName("sample", kind, pass, passes), state: "pending", meta: `${planned[pass - 1]} passi` });
        }
      }
      for (const stage of plan.slice(at + 1)) {
        if (stage === "sample" && !passesSeen && planned.length > 1) {
          planned.forEach((count, i) => items.push({ name: stepName("sample", kind, i + 1, passes), state: "pending", meta: `${count} passi` }));
        } else items.push({ name: stepName(stage, kind, 1, passes), state: "pending", meta: "" });
      }
    }
    node(kind, "job-list").replaceChildren(...items.map((item) => el("li", { class: "media-step", "data-state": item.state }, [
      item.state === "done" ? icon("check") : el("span", { class: "media-step-mark", "aria-hidden": "true" }),
      el("span", { text: item.name }),
      el("span", { class: "media-step-meta", text: item.meta }),
    ])));
    const done = items.filter((item) => item.state === "done").length;
    $("summary", node(kind, "job-steps")).textContent = `Tutti i passaggi (${done} di ${items.length})`;
  }

  function failureText(job) {
    const code = job.message || "";
    const known = code === "engine_stopped" ? stoppedText(job) : errorText(new F.ApiError(500, code, job.error || ""));
    return job.error && !known.includes(job.error) ? `${known} (${job.error})` : known;
  }

  /** engine_stopped: the job's engine by name, and how it ended (`engine_exit`, the launcher's record of the exit). */
  function stoppedText(job) {
    const model = asArray(F.state.models).find((entry) => entry.id === job.model_id);
    const name = model && asObject(model.media) ? F.engineLabel(model.media.engine) : "Il motore";
    const end = asObject(job.engine_exit) || {};
    if (end.oom_kill > 0) return `${name} si è fermato: memoria finita (il kernel ha chiuso ${end.oom_kill === 1 ? "un processo" : `${end.oom_kill} processi`} per liberare la RAM).`;
    if (end.signal) return `${name} si è fermato durante la generazione (segnale ${end.signal}).`;
    if (isNum(end.code)) return `${name} si è fermato durante la generazione (codice di uscita ${end.code}).`;
    return `${name} si è fermato durante la generazione.`;
  }

  async function refreshJob() {
    let data;
    try {
      data = await api("/api/media/jobs");
    } catch (err) {
      return; // app.js shows the launcher as unreachable
    }
    const before = media.job;
    media.job = asObject(data && data.job);
    media.queue = asArray(data && data.queue).map(asObject).filter(Boolean);
    media.paused = asObject(data && data.paused);
    media.failed = asArray(data && data.failed).map(asObject).filter(Boolean);
    const job = media.job;
    renderJob();
    renderQueue();
    // the job followed so far may have ended, and the next one started, between two looks: its end is told all the same
    if (before && active(before) && (!job || job.id !== before.id)) {
      try {
        const ended = asObject((await api(`/api/media/jobs/${encodeURIComponent(before.id)}`)).job);
        if (ended) await settle(ended, true);
      } catch (err) {
        // the launcher no longer knows it (restarted): nothing to tell
      }
    }
    if (job) await settle(job, Boolean(before && before.id === job.id && active(before)));
  }

  /** A finished job: its result shown (and the history loaded again), and with `announce` a toast. Once per job. */
  async function settle(job, announce) {
    if (active(job) || job.state === "waiting" || media.notified === job.id) return;
    media.notified = job.id;
    if (job.state === "done") {
      await loadHistory();
      const item = media.items.find((entry) => entry.id === (job.item && job.item.id));
      if (item) showItem(item.kind, item);
      if (announce) toast(`${KINDS[job.kind].stored} in ${fmtDuration(job.item && job.item.timings && job.item.timings.total_s)}.`, "ok");
    } else if (announce && job.state === "failed") {
      toast(failureText(job), "bad");
    } else if (announce && job.state === "cancelled") {
      toast("Generazione fermata.", "info");
    }
  }

  /** One line of the lists under the form: a job by its description, with a button that takes it out (`act`). */
  function queueItem(job, mark, detail, verb, act) {
    const params = asObject(job.params) || {};
    const what = KINDS[job.kind] ? KINDS[job.kind].one : job.kind;
    const remove = el("button", { class: "btn ghost small", type: "button", title: verb,
      "aria-label": `${verb}: ${params.prompt || what}` }, [icon("x")]);
    remove.addEventListener("click", act);
    return el("li", { class: "media-queue-item" }, [
      el("span", { class: "media-queue-pos", text: mark }),
      el("span", { class: "media-queue-text" }, [
        el("span", { class: "media-queue-prompt", text: params.prompt || DASH, title: params.prompt || "" }),
        el("span", { class: "media-queue-meta", text: detail(what, params) }),
      ]),
      remove,
    ]);
  }

  /** The failed jobs that nobody has dismissed, both kinds on both pages, the last one first: it stands where the box of its progress was. */
  function renderFailed() {
    for (const kind of Object.keys(KINDS)) {
      node(kind, "failed").hidden = !media.failed.length;
      node(kind, "failed-title").textContent = `Non riusciti (${media.failed.length})`;
      node(kind, "failed-list").replaceChildren(...media.failed.map((job) => queueItem(job, "!", (what) => `${what} · ${job.model_name || job.model_id} · ${failureText(job)}`,
        "Togli dall'elenco", () => queueAction("dismiss", { id: job.id }))).reverse());
    }
  }

  /** The waiting jobs under the form of each kind: both kinds, since they share the GPU, each with a button that takes
   * it out of the queue. Above them why the queue waits, or each reason that keeps single jobs while the others go, said once: their lines name it in two words. */
  function renderQueue() {
    renderFailed();
    const kept = keptJobs();
    const whole = media.paused && media.paused.code !== "engine_unavailable" ? media.paused : null; // else it is the wait of one of the jobs
    const reasons = whole ? [pausedText(whole)] : [...new Set(kept.map(keptText))];
    const offered = resumable(media.paused) || kept.some((job) => resumable(job.paused));
    for (const kind of Object.keys(KINDS)) {
      const box = node(kind, "queue");
      box.hidden = !media.queue.length;
      if (box.hidden) continue;
      node(kind, "queue-title").textContent = `In coda (${media.queue.length})${media.paused ? ", in pausa" : ""}`;
      node(kind, "queue-paused").hidden = !reasons.length;
      node(kind, "queue-paused").replaceChildren(...reasons.map((text) => el("p", { class: "help", text })));
      node(kind, "queue-resume").hidden = !offered;
      node(kind, "queue-list").replaceChildren(...media.queue.map((job) => queueItem(job, isNum(job.position) ? String(job.position) : DASH,
        (what, params) => [what, job.model_name || job.model_id, job.kind === "video" && isNum(params.frames) ? secondsText(params.frames, params.fps) : "",
          kept.includes(job) ? keptMark(job) : ""].filter(Boolean).join(" · "),
        "Togli dalla coda", () => cancel({ id: job.id }))));
    }
  }

  // ------------------------------------------------------------------ results

  async function loadHistory() {
    try {
      const data = await api("/api/media/history");
      media.items = asArray(data && data.items).map(asObject).filter((item) => item && item.file && KINDS[item.kind]);
    } catch (err) {
      return;
    }
    for (const kind of Object.keys(KINDS)) {
      renderHistory(kind);
      const shown = media.shown[kind];
      if (!shown || !media.items.some((item) => item.id === shown.id)) {
        const newest = media.items.find((item) => item.kind === kind);
        if (newest) showItem(kind, newest);
        else clearResult(kind);
      }
    }
  }

  function renderHistory(kind) {
    const items = media.items.filter((item) => item.kind === kind).slice(0, HISTORY_SHOWN);
    const grid = node(kind, "history");
    grid.replaceChildren(...items.map((item) => {
      const selected = media.shown[kind] && media.shown[kind].id === item.id;
      const button = el("button", { class: "media-thumb", type: "button", "aria-pressed": String(Boolean(selected)),
        "aria-label": `${fmtDate(item.created_at)}: ${item.prompt}` }, [
        el("span", { class: "media-thumb-frame" }, [
          mediaElement(item, false),
          item.kind === "video" ? el("span", { class: "media-thumb-badge", text: `${durationText(item)}${item.audio ? " · audio" : ""}` }) : null,
        ]),
        el("span", { class: "media-thumb-text" }, [
          el("span", { class: "media-thumb-date", text: fmtDate(item.created_at) }),
          el("span", { class: "media-thumb-prompt", text: item.prompt }),
        ]),
      ]);
      button.addEventListener("click", () => {
        showItem(kind, item);
        node(kind, "result").scrollIntoView({ behavior: F.reducedMotion() ? "auto" : "smooth", block: "start" });
      });
      return button;
    }));
    node(kind, "history-empty").hidden = items.length > 0;
  }

  function durationText(item) {
    const params = asObject(item.params) || {};
    return secondsText(params.frames, params.fps);
  }

  function clearResult(kind) {
    media.shown[kind] = null;
    node(kind, "view").hidden = true;
    node(kind, "view").replaceChildren();
    node(kind, "result-empty").hidden = false;
  }

  function fact(label, value) {
    return el("div", null, [el("dt", { text: label }), el("dd", { text: value === null || value === undefined || value === "" ? DASH : value })]);
  }

  function showItem(kind, item) {
    media.shown[kind] = item;
    const params = asObject(item.params) || {};
    const timings = asObject(item.timings) || {};
    const download = el("a", { class: "btn primary small", download: `firemine-${item.file}`, href: "#" },
      [icon("download"), el("span", { text: "Scarica" })]);
    fileUrl(item, true).then((url) => { download.href = url; }).catch(() => { download.hidden = true; });
    const reuse = el("button", { class: "btn small", type: "button" }, [icon("refresh"), el("span", { text: "Riusa le impostazioni" })]);
    reuse.addEventListener("click", () => reuseSettings(kind, item));
    const remove = el("button", { class: "btn ghost small", type: "button" }, [icon("trash"), el("span", { text: "Elimina" })]);
    remove.addEventListener("click", () => removeItem(kind, item));
    const time = isNum(timings.generate_s)
      ? `${fmtDuration(timings.generate_s)}${item.engine_loaded && isNum(timings.load_s) && timings.load_s >= 1 ? ` + ${fmtDuration(timings.load_s)} di avvio` : ""}`
      : DASH;
    const facts = [
      fact("Modello", item.model_name || item.label),
      fact("Dimensioni", isNum(params.width) ? `${params.width} × ${params.height}` : DASH),
      item.kind === "video" ? fact("Durata", `${durationText(item)} · ${params.frames} fotogrammi a ${fmtNum(params.fps, 0)}/s`) : null,
      item.kind === "video" ? fact("Audio", item.audio ? "sì, stereo (generato con il video)" : "no") : null,
      fact("Passi", isNum(params.steps) ? String(params.steps) : params.steps_fixed || DASH),
      params.hires_width ? fact("Seconda passata", `${params.hires_width} × ${params.hires_height}`) : null,
      fact("Seme", isNum(params.seed) ? String(params.seed) : DASH),
      fact("Tempo", time),
      fact("VRAM di picco", isNum(item.peak_vram_mib) ? `${fmtNum(item.peak_vram_mib / 1024, 1)} GiB` : DASH),
      fact("File", `${fmtBytes(item.bytes)} · ${fmtDate(item.created_at)}`),
    ];
    const view = node(kind, "view");
    view.replaceChildren(
      el("div", { class: "media-stage" }, mediaElement(item, true)),
      el("p", { class: "media-prompt", text: item.prompt }),
      el("dl", { class: "facts media-facts" }, facts),
      el("div", { class: "actions" }, [download, reuse, animateButton(kind, item), remove].filter(Boolean)),
    );
    view.hidden = false;
    node(kind, "result-empty").hidden = true;
    renderHistorySelection(kind);
  }

  function renderHistorySelection(kind) {
    const items = media.items.filter((entry) => entry.kind === kind).slice(0, HISTORY_SHOWN);
    const buttons = node(kind, "history").querySelectorAll(".media-thumb");
    items.forEach((entry, index) => {
      if (buttons[index]) buttons[index].setAttribute("aria-pressed", String(media.shown[kind] && media.shown[kind].id === entry.id));
    });
  }

  // the words in which each family names reference image N: the launcher writes "immagine N" so (media.py `image_name`), and the history keeps what it wrote
  const IMAGE_NAMES = { flux2_klein_4b: /\bimage (\d+)\b/g, qwen_image21: /<image(\d+)>/g, ltx25: /\bImage (\d+)\b/g,
    minimax_h3_ref2va: /<Picture (\d+)>/g };

  /** Which slots of a result's request held a reference image. */
  function refsOf(item) {
    return asArray((asObject(item.params) || {}).reference_images).map(Boolean);
  }

  /** A result's description as it was typed: with reference images the launcher rewrote their names. */
  function typedPrompt(item) {
    const prompt = item.prompt || "";
    return refsOf(item).includes(true) && IMAGE_NAMES[item.family] ? prompt.replace(IMAGE_NAMES[item.family], "immagine $1") : prompt;
  }

  // the settings of a result by their names in the form
  const SETTING_NAMES = { prompt: "descrizione", width: "formato", height: "formato", frames: "durata", steps: "passi", sound: "audio",
    hires_width: "seconda passata", hires_height: "seconda passata", negative: "«Da evitare»", seed: "seme" };

  /** The names of a result's settings that the form, as it is now, would send otherwise: an empty field sends the family's default. */
  function changedSettings(kind, item) {
    const settings = settingsOf(selectedModel(kind));
    const sent = { negative: settings.negative_default || "" };
    for (const [name, bounds] of Object.entries(asObject(settings.params) || {})) sent[name] = bounds.default;
    Object.assign(sent, readParams(kind));
    const made = { ...asObject(item.params), prompt: typedPrompt(item) };
    return [...new Set(Object.keys(SETTING_NAMES).filter((name) => name in made && made[name] !== sent[name]).map((name) => SETTING_NAMES[name]))];
  }

  function reuseSettings(kind, item) {
    const params = asObject(item.params) || {};
    const select = node(kind, "model");
    const known = [...select.options].some((option) => option.value === String(item.model_id));
    media.refs[kind] = []; // the images in the form are another request's; the result's own are not kept
    media.own[kind] = { width: params.width, height: params.height, frames: params.frames };
    if (known) select.value = String(item.model_id);
    renderSettings(kind);
    node(kind, "prompt").value = typedPrompt(item);
    const size = $(`input[value="${params.width}x${params.height}"]`, node(kind, "sizes"));
    if (size) size.checked = true;
    setSteps(kind, params.steps);
    node(kind, "seed").value = isNum(params.seed) ? String(params.seed) : "";
    if (kind === "video" && isNum(params.frames)) $("#video-length").value = String(params.frames);
    const sound = node(kind, "sound");
    if (sound && isNum(params.sound)) sound.checked = params.sound === 1;
    const hires = node(kind, "hires");
    if (hires) hires.value = params.hires_width ? "1.4" : "";
    // a request with no negative prompt gets the family's own (Wan2.2's long one), which is not the user's: the field stays empty
    const relative = modelsOf(kind).find((model) => model.media.family === item.family);
    node(kind, "negative").value = relative && params.negative !== settingsOf(relative).negative_default ? params.negative || "" : "";
    if (isNum(params.seed)) $("details.media-advanced", node(kind, "form")).open = true;
    renderSettings(kind); // without the result's model, a count or a length that the one on the form does not take goes
    node(kind, "prompt").focus();
    const slots = asArray(settingsOf(selectedModel(kind)).references);
    const missing = refsOf(item).map((held, index) => held && refLabel(slots[index], index)).filter(Boolean);
    const changed = changedSettings(kind, item);
    const copied = `Impostazioni copiate${changed.length ? `, tranne ${new Intl.ListFormat("it").format(changed)}` : ""}`;
    const add = (why) => (missing.length ? ` Le immagini di riferimento non vengono conservate: ${why}aggiungi di nuovo ${missing.join(", ")}.` : "");
    if (!known) toast(`${copied}. Il modello di questo risultato non è più registrato: con un altro il risultato cambia.`, "warn");
    else if (changed.length) toast(`${copied}: il risultato cambia.${add("")}`, "warn");
    else if (missing.length) toast(`${copied}.${add("per lo stesso risultato ")}`, "warn");
    else toast(`${copied}: con lo stesso seme il risultato è lo stesso.`, "info");
  }

  async function removeItem(kind, item) {
    if (!window.confirm(`Eliminare ${kind === "video" ? "questo video" : "questa immagine"}? Il file viene cancellato.`)) return;
    try {
      await api(`/api/media/history/${encodeURIComponent(item.id)}`, { method: "DELETE" });
      const url = media.blobs.get(item.file);
      if (url) URL.revokeObjectURL(url);
      media.blobs.delete(item.file);
      if (media.shown[kind] && media.shown[kind].id === item.id) media.shown[kind] = null;
      await loadHistory();
    } catch (err) {
      toast(errorText(err), "bad");
    }
  }

  // ------------------------------------------------------------------ start

  /** While the model on the page lacks RAM its reading is taken again every REFUSAL_POLL_MS, as the start form does (app.js `judgeRefusalAgain`): a program that gives
   * its memory back tells nobody. */
  function followRefusal() {
    const kind = Object.keys(KINDS).find((one) => KINDS[one].tab === F.state.activeTab);
    if (!kind || !lacking(selectedModel(kind)).length) return;
    if (performance.now() - F.state.modelsReadAt >= F.REFUSAL_POLL_MS) F.loadModels({ quiet: true });
  }

  const poller = F.makePoller(refreshJob, POLL_MS,
    () => active(media.job) || media.queue.length > 0 || ["images", "video"].includes(F.state.activeTab));

  function init() {
    for (const kind of Object.keys(KINDS)) {
      node(kind, "form").addEventListener("submit", (event) => {
        event.preventDefault();
        submit(kind);
      });
      node(kind, "model").addEventListener("change", () => {
        F.writeStorage(storageKey(kind), node(kind, "model").value);
        renderSettings(kind);
        updateControls();
      });
      node(kind, "template").addEventListener("change", () => applyTemplate(kind));
      node(kind, "refs-add").addEventListener("change", (event) => {
        addRefs(kind, [...event.target.files]);
        event.target.value = "";
      });
      node(kind, "stop").addEventListener("click", () => { if (media.job) cancel({ id: media.job.id }); });
      node(kind, "queue-resume").addEventListener("click", () => queueAction("resume", {}));
      node(kind, "queue-clear").addEventListener("click", () => {
        if (window.confirm("Fermare il lavoro in corso e togliere tutti quelli in coda?")) cancel({ all: true });
      });
      // a click on the bar or its line opens (or closes) the list of every step
      for (const part of [$(".bench-job-head", node(kind, "job")), node(kind, "progress")]) {
        part.addEventListener("click", () => { node(kind, "job-steps").open = !node(kind, "job-steps").open; });
      }
      node(kind, "seed-clear").addEventListener("click", () => { node(kind, "seed").value = ""; });
      node(kind, "prompt").addEventListener("keydown", (event) => {
        if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
          event.preventDefault();
          node(kind, "form").requestSubmit();
        }
      });
    }
    $("#video-length").addEventListener("change", () => renderRefs("video")); // keyframe times follow the length
    document.addEventListener("firemine:models", () => Object.keys(KINDS).forEach(populate));
    document.addEventListener("firemine:status", () => {
      updateControls();
      followRefusal();
    });
    document.addEventListener("firemine:tab", (event) => {
      if (event.detail === "images" || event.detail === "video") {
        loadHistory();
        poller.kick();
      }
    });
    document.addEventListener("visibilitychange", () => { if (!document.hidden) poller.kick(); });
    Object.keys(KINDS).forEach(populate);
    poller.start();
    refreshJob().then(() => poller.kick()); // a job may be running already (started from another device)
    loadHistory();
  }

  init();
})();
