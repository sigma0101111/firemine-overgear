/* What overgear does on this PC and what is wrong with it, for the page that mounts it: one strip with a line for each alarm, where a press mends an engine that lost a part, and the words and the
 * button that stops overgear or lets it go on, and one box where a model is added by its name, with a card for
 * each upgrade: what it does, what it asks, how it ended. Under the strip a press has overgear look for more speed now, and what it did alone is there to read, with a button that takes a repair back. It uses nothing of the page but the `call` and the elements that
 * it is given, and `hidden` is how it takes something off the page. It asks the launcher for
 * GET /api/overgear and sends POST /api/overgear/<action> (docs/multi-engine.md, "What overgear does"). The names and the sentences come from files and from what the user typed: they are written
 * with textContent, never as markup.
 */
(function () {
  "use strict";

  // how often it asks: while a press runs, while the strip shows something, and otherwise
  const PRESS_MS = 1000;
  const SHOWN_MS = 5000;
  const IDLE_MS = 60000;
  const TOLD_MS = 600000; // how long a press that did not work is told
  const BUTTON = { pause: "Ferma", resume: "Continua", mend: "Sistema adesso" };
  const ALONE = { night: "Cerca più velocità adesso", undo: "Torna indietro" }; // the buttons of what overgear does alone
  const REPAIRS = ["waits", "mending"]; // the states of a repair that has not ended
  const TAKEN = ["running", "asks", "paused"]; // the states of an upgrade beside which no other model is added
  // what he reads when the launcher refuses a press, for the codes that have words of their own
  const REFUSED = {
    overgear_busy: "Un momento: overgear sta ancora eseguendo l'ultima richiesta.",
    question_changed: "La domanda è cambiata: rileggi quella nuova.",
    not_broken: "Questo motore non ha più niente da sistemare.",
    card_stuck: "La scheda video non risponde: riavvia il PC.",
    upgrade_open: "Un modello alla volta: aspetta che finisca, oppure premi Ferma e poi Lascia stare.",
  };

  const recent = (time) => Date.now() - time < TOLD_MS;
  const two = (number) => String(number).padStart(2, "0");

  /** How long it has been since `iso`: "2 h 10 min"; "" for a time that is not there. */
  function since(iso) {
    const minutes = Math.floor((Date.now() - Date.parse(iso)) / 60000);
    if (Number.isNaN(minutes)) return "";
    if (minutes < 1) return "meno di un minuto";
    return minutes < 60 ? `${minutes} min` : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
  }

  /** From when: "dalle 21:40" today, "dal 19/12 alle 21:40" on another day. */
  function from(iso) {
    const then = new Date(iso);
    const time = `${two(then.getHours())}:${two(then.getMinutes())}`;
    return then.toDateString() === new Date().toDateString() ? `dalle ${time}` : `dal ${two(then.getDate())}/${two(then.getMonth() + 1)} alle ${time}`;
  }

  /** What the strip says of an answer of GET /api/overgear, and the press that its button makes; null when there is nothing to say. */
  function telling({ works, reserved, paused, press }) {
    const running = press && press.running ? press.action : null;
    if (running === "pause") return { says: works.some((work) => work.kind === "adopt") ? "overgear finisce l'installazione, poi si ferma." : "overgear si ferma…" };
    if (running === "resume") return { says: "overgear riprende…" };
    if (works.length) {
      const [first, ...others] = works;
      const time = since(first.since);
      const more = others.length === 1 ? " e un altro lavoro" : others.length ? ` e altri ${others.length} lavori` : "";
      return { says: `overgear lavora: ${first.says} (${first.name})${time && `, da ${time}`}${more}`, action: "pause" };
    }
    if (reserved) return { says: `overgear usa la scheda video: ${reserved}`, action: "pause" };
    if (paused) return { says: `overgear è fermo ${from(paused)}.`, action: "resume" };
    return null;
  }

  /** What a page shows for the repair of `engine`, from an answer of GET /api/overgear: `says` alone in the place of the button while it waits or works, else whether there is something to mend
   * (`button`), and why the last repair did not (`why`). null when no alarm says that a press mends it. */
  function repair(answer, engine) {
    if (!list(answer.alarms).some((alarm) => alarm.mend && alarm.about === engine)) return null;
    const mend = answer.mend && answer.mend.engine === engine ? answer.mend : null;
    if (mend && REPAIRS.includes(mend.state)) return { button: false, says: mend.says, why: "" };
    return { button: true, says: "", why: mend && ["failed", "stopped"].includes(mend.state) ? mend.says : "" };
  }

  /** What is said of a repair that no alarm has a line for: the engine that it mends is whole already, or was not there at all. Its failure is no news then. */
  function repairAlone(answer) {
    const { mend } = answer;
    return mend && (REPAIRS.includes(mend.state) || mend.state === "done") && !repair(answer, mend.engine) ? mend.says : "";
  }

  /** An element with this class, holding what is given: other elements, or text, which is never markup. */
  function el(tag, className, ...inside) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    node.append(...inside.filter((one) => one !== null && one !== undefined));
    return node;
  }

  function button(label, className = "btn small") {
    const node = el("button", className, label);
    node.setAttribute("type", "button");
    return node;
  }

  const put = (node, said) => { if (node.textContent !== said) node.textContent = said; };
  const list = (value) => (Array.isArray(value) ? value : []);
  const last = (items) => list(items)[list(items).length - 1];
  const short = (path) => String(path).split("/").filter(Boolean).slice(-2).join("/"); // the folder says which model a file is of
  const number = (value) => Number(value).toLocaleString("it-IT", { maximumFractionDigits: 1 });
  const cut = (upgrade) => upgrade.state === "running" && !upgrade.alive;

  /** The step `find` of an upgrade from its end to that of the step `files`: it says what is downloaded at most, and what stays free on the disk. */
  function download(steps) {
    const done = (name) => steps.find((step) => step.name === name && step.state === "done");
    return done("files") ? null : done("find") || null;
  }

  /** What the card of an upgrade says, a paragraph each. */
  function sentences(upgrade) {
    const steps = list(upgrade.steps);
    if (upgrade.state === "running") {
      if (!upgrade.alive) return ["Si è interrotto: premi Continua per riprendere."];
      const now = last(steps);
      const found = download(steps);
      return [now ? now.says : "Comincio…", found && found !== now ? found.says : null];
    }
    if (upgrade.state === "asks") return [];
    if (upgrade.state === "paused") return ["Fermo."];
    if (upgrade.state === "waits") return [upgrade.waits_for];
    if (upgrade.state === "stopped") return ["Lasciato stare: resta il modello di prima."];
    if (upgrade.state === "failed") return [(last(upgrade.notices) || { says: "Non si è installato: resta il modello di prima." }).says];
    if (upgrade.state !== "done") return [upgrade.state];
    const made = upgrade.installed;
    if (!made) return ["Installato."];
    return [
      made.name,
      made.file && `File: ${short(made.file)}`,
      made.context && `Contesto: ${number(made.context)} token`,
      made.tok_s && `Velocità: ${number(made.tok_s)} token al secondo`,
      made.brain && "È il motore di overgear.",
      made.pictures && "Questo modello sa leggere le immagini; qui è installato senza.",
    ];
  }

  /** What the page is told when a press came to nothing: `error` is what `call` rejected with. */
  function refusal(error) {
    return REFUSED[error.code] || `Non ci sono riuscito: ${error.code === "network" ? "il launcher non risponde." : error.code}`;
  }

  /** Puts the strip in the element `strip`, what overgear does alone in the element `night` and the box in the element `box`, after what they hold already, and keeps them up to date. `call(method, path, body)` gives the launcher's JSON, or rejects
   * with an error whose `code` is the launcher's code. `seen(state)` is told each answer of the launcher. The box stays off the page while the launcher's answer has no `upgrades`:
   * it is an older one, which goes on until it is started again and has no address for what the box sends.
   *
   * `refresh` asks at once. `press(action, body)` makes a press, and gives what he is to be told when it was refused, else ""; `mend(engine)` is the one that mends this engine. */
  function mount({ call, strip, night, box, seen = () => {} }) {
    const words = el("span");
    const trouble = el("span", "og-trouble"); // why the last press of `Ferma` or `Continua` did not work
    trouble.setAttribute("role", "status");
    const main = button(""); // stops what works, or lets what is paused go on
    const alarms = el("div", "og-alarms");
    const own = el("div", "og-line og-own", el("p", "", words, " ", trouble), main);
    strip.append(el("div", "og-lines", alarms, own));

    const seek = button(ALONE.night);
    const doing = el("p", "og-doing"); // what the last night does or how it ended
    const report = el("pre", "og-page");
    const page = el("details", "disclosure", el("summary", "", "Cosa ha fatto overgear da solo"), report);
    const undos = el("div", "og-undos");
    const outcome = el("p", "og-trouble"); // how the last press of these buttons ended
    outcome.setAttribute("role", "status");
    night.append(el("div", "og-line", doing, seek), page, undos, outcome);

    const name = field("og-words", "text", { required: "", maxlength: "200", placeholder: "per esempio Gemma 4 E4B" });
    const brain = field("og-brain", "checkbox", {});
    const quant = field("og-quant", "text", { pattern: "[A-Za-z0-9_]{2,24}", title: "per esempio Q4_K_M", placeholder: "la sceglie overgear" });
    const context = field("og-context", "number", { min: "1024", max: "1048576", step: "1", placeholder: "il più lungo che ci sta" });
    const add = el("button", "btn primary", "Aggiungi");
    const choices = el("details", "disclosure", el("summary", "", "Altre scelte"),
      el("div", "og-row", labelled("Quantizzazione", quant), labelled("Contesto", context)));
    const form = el("form", "og-add", el("div", "og-row", labelled("Nome del modello", name), add), el("label", "og-tick", brain, "e mettilo come motore di overgear"), choices);
    const looking = el("span");
    const stop = button(BUTTON.pause);
    const search = el("div", "og-row", looking, stop);
    const boxTrouble = el("p", "og-trouble"); // why the last of the other presses did not work
    const cards = el("div", "og-cards");
    boxTrouble.setAttribute("role", "status");
    box.append(form, search, boxTrouble, cards);

    let state = null; // the launcher's last answer
    let action = null; // what the button of the strip asks for
    let refused = null; // the last press from here, when the launcher did not take it: {action, code, at, says}
    let pressing = false; // a press is on its way to the launcher
    let question = 0; // the number of the last request: an answer that comes after a later one was asked is old
    let timer = 0;
    let undoable = ""; // what the lines of the repairs were drawn from
    let alarmed = ""; // what the lines of the alarms were drawn from
    let shown = new Map(); // the cards by the id of their upgrade: {sign, node}

    function field(id, type, attributes) {
      const input = el("input");
      for (const [key, value] of Object.entries({ id, type, autocomplete: "off", autocapitalize: "off", spellcheck: "false", ...attributes })) input.setAttribute(key, value);
      return input;
    }

    function labelled(says, input) {
      const label = el("label", "field-label", says);
      label.setAttribute("for", input.id);
      return el("div", "og-field", label, input);
    }

    const running = () => (state && state.press && state.press.running ? state.press.action : null);

    /** Whether overgear is at something that the strip tells of, or a repair is under way: what is shown changes soon. Alarms alone may stay for days. */
    const moves = () => Boolean(telling(state) || (state.mend && REPAIRS.includes(state.mend.state)));

    /** Where he reads that this press did not work: beside the button of the strip, or in the box, also for a `Ferma` or a `Continua` that the box has while the strip is not there. */
    function place(pressed) {
      if (ALONE[pressed]) return "night";
      if (!BUTTON[pressed]) return "box";
      if (pressed === "mend" || telling(state)) return "strip";
      return running() === "add" || list(state.upgrades).some(cut) ? "box" : null;
    }

    /** Why the last press did not work, whichever page made it, for one of the two places: the launcher refused the one from here (as busy, while the program of another runs), or the program that it
     * started failed. In the strip a pause that did not work is told only while something of overgear's still runs or holds the card: once nothing does, what kept it from working is gone. So is what
     * kept a second model out, once the first is no longer being added. */
    function why(where) {
      const { press, works, reserved } = state;
      const at = press ? Date.parse(press.at) : 0;
      if (press && press.running) { // a press that began after the refusal is not the one that it met
        const met = refused && (refused.code === "overgear_busy" || press.action === "add") && refused.at >= at;
        return met && place(refused.action) === where ? refused.says : "";
      }
      let failed = null;
      if (refused && refused.code !== "overgear_busy" && refused.at > at) failed = refused;
      else if (press && press.code !== 0) failed = { action: press.action, at, says: press.says ? `Non ci sono riuscito: ${press.says}` : "Non ci sono riuscito." };
      if (!failed || place(failed.action) !== where) return "";
      const over = (where === "strip" && failed.action === "pause" && !works.length && !reserved)
        || (failed.action === "mend" && failed.code !== "not_broken" && !list(state.alarms).some((alarm) => alarm.mend))
        || (failed.code === "upgrade_open" && !list(state.upgrades).some((upgrade) => TAKEN.includes(upgrade.state)));
      return !over && recent(failed.at) ? failed.says : "";
    }

    /** The card of an upgrade. Each of its buttons sends what it said when it was drawn: the launcher refuses the answer to a question that has changed since. */
    function card(upgrade, open) {
      const { id, asked, ask } = upgrade;
      const named = el("div", "og-upgrade", el("h3", "", `«${(asked && (asked.words || asked.campaign)) || id}»`), ...sentences(upgrade).filter(Boolean).map((says) => el("p", "", says)));
      const done = upgrade.state === "running" && upgrade.alive ? list(upgrade.steps).filter((step) => step.state === "done") : [];
      if (done.length) {
        const steps = el("details", "disclosure", el("summary", "", "Che cosa ha già fatto"), el("ul", "", ...done.map((step) => el("li", "", step.says))));
        steps.open = open;
        named.append(steps);
      }
      const buttons = [];
      const offer = (label, ...what) => {
        const node = button(label);
        node.addEventListener("click", () => press(...what));
        buttons.push(node);
      };
      if (cut(upgrade)) {
        offer(BUTTON.resume, "resume");
        offer(BUTTON.pause, "pause");
      }
      if (ask) {
        const { files, builds } = ask.names || {};
        const paths = [...list(files), ...list(builds)];
        if (ask.what !== "paused") named.append(el("p", "og-ask", ask.says)); // that one says again that it is paused
        if (paths.length) named.append(el("ul", "og-files", ...paths.map((path) => el("li", "", short(path)))));
        list(ask.answers).forEach((label, at) => offer(label, "answer", { upgrade: id, ask: ask.id, answer: at + 1 }));
      }
      if (buttons.length) named.append(el("div", "og-answers", ...buttons));
      return named;
    }

    /** The cards that changed are made again; the others stay as they are, with what he opened, selected or has the focus on. */
    function drawCards() {
      const before = shown;
      shown = new Map(state.upgrades.map((upgrade) => {
        const sign = JSON.stringify([upgrade.asked, sentences(upgrade), upgrade.steps, upgrade.ask, upgrade.state, upgrade.alive]);
        const old = before.get(upgrade.id);
        const opened = old && old.node.querySelector("details");
        return [upgrade.id, old && old.sign === sign ? old : { sign, node: card(upgrade, Boolean(opened && opened.open)) }];
      }));
      const nodes = [...shown.values()].map((one) => one.node);
      if (nodes.length !== cards.children.length || nodes.some((node, at) => cards.children[at] !== node)) cards.replaceChildren(...nodes);
    }

    function drawBox() {
      box.hidden = !state || !Array.isArray(state.upgrades);
      if (box.hidden) return;
      const searches = running() === "add";
      form.hidden = searches;
      search.hidden = !searches;
      if (searches) put(looking, `Cerco «${state.press.words}»…`);
      put(boxTrouble, why("box"));
      boxTrouble.hidden = !boxTrouble.textContent;
      drawCards();
      const off = pressing || Boolean(running());
      for (const node of [add, ...cards.querySelectorAll("button")]) node.disabled = off;
      stop.disabled = pressing; // the one press that another does not keep out: it ends the search
    }

    /** What overgear does alone: the button, how the last night went, its page, closed until he opens it, and what a press takes back. A launcher that is older than this page has none of it. */
    function drawNight() {
      night.hidden = !state || state.night === undefined;
      if (night.hidden) return;
      const last = state.night || { says: "", text: "", undo: [] };
      put(doing, last.says || "");
      put(report, last.text || "");
      page.hidden = !last.text;
      const sign = JSON.stringify(last.undo);
      if (sign !== undoable) {
        undos.replaceChildren(...list(last.undo).map((one) => {
          const back = button(ALONE.undo);
          back.addEventListener("click", () => press("undo", { night: one.night, step: one.step }));
          return el("div", "og-line", el("p", "", one.says), back);
        }));
      }
      undoable = sign;
      undos.hidden = !undos.children.length;
      const { press: made } = state;
      const ended = made && ALONE[made.action] && !made.running && made.code === 0 && recent(Date.parse(made.at)) ? made.says : "";
      put(outcome, why("night") || ended || "");
      outcome.hidden = !outcome.textContent;
      for (const node of [seek, ...undos.querySelectorAll("button")]) node.disabled = pressing || Boolean(running());
    }

    /** The line of an alarm: what it says, and the button that mends it or what the repair says. */
    function line(alarm) {
      const mending = repair(state, alarm.about);
      const node = el("div", "og-line", el("p", "", alarm.text));
      if (!alarm.mend || !mending) return node;
      if (!mending.button) {
        node.append(el("p", "og-mending", mending.says));
        return node;
      }
      const press = button(BUTTON.mend);
      press.addEventListener("click", () => mend(alarm.about));
      node.append(press);
      return mending.why ? el("div", "", node, el("p", "og-trouble", mending.why)) : node;
    }

    /** The lines are made again only when something of them changed: a button keeps the focus that it has. */
    function drawAlarms() {
      const says = repairAlone(state);
      const sign = JSON.stringify([state.alarms, state.mend]);
      if (sign !== alarmed) alarms.replaceChildren(...list(state.alarms).map(line), ...(says ? [el("div", "og-line", el("p", "", says))] : []));
      alarmed = sign;
      alarms.hidden = !alarms.children.length;
      for (const node of alarms.querySelectorAll("button")) node.disabled = pressing || Boolean(running());
    }

    function draw() {
      drawBox();
      drawNight();
      if (!state) {
        strip.hidden = true;
        return;
      }
      const told = telling(state);
      drawAlarms();
      put(words, told ? told.says : "");
      put(trouble, why("strip"));
      own.hidden = !told && !trouble.textContent;
      strip.hidden = own.hidden && alarms.hidden;
      action = told ? told.action : null;
      main.hidden = !action;
      main.disabled = pressing || ["answer", "brain", "mend", "night", "undo"].includes(running()); // an `add` is ended by it
      if (action) put(main, BUTTON[action]);
    }

    /** Shows the state, and sets when to ask for the next one. */
    function show() {
      draw();
      if (state) seen(state);
      window.clearTimeout(timer);
      timer = window.setTimeout(refresh, !state ? IDLE_MS : running() ? PRESS_MS : moves() ? SHOWN_MS : IDLE_MS);
    }

    async function refresh() {
      if (document.hidden || pressing) return; // asked again when the page is looked at, or when the press has its answer
      question += 1;
      const asked = question;
      let answer = state;
      try {
        answer = await call("GET", "/api/overgear");
      } catch (error) {
        // what is shown stays, and it asks again: that the launcher does not answer is the page's to say
      }
      if (asked !== question) return;
      state = answer;
      show();
    }

    async function press(pressed, body) {
      question += 1;
      pressing = true;
      refused = null;
      draw();
      try {
        state = await call("POST", `/api/overgear/${pressed}`, body);
      } catch (error) {
        refused = { action: pressed, code: error.code || error.message, at: Date.now(), says: refusal(error) };
      }
      const says = refused ? refused.says : "";
      pressing = false;
      show();
      if (refused) refresh(); // what is shown may be old: another page's press runs, or its answer came first
      return says;
    }

    const mend = (engine) => press("mend", { engine });

    main.addEventListener("click", () => press(action));
    stop.addEventListener("click", () => press("pause"));
    seek.addEventListener("click", () => press("night"));
    for (const input of [quant, context]) input.addEventListener("invalid", () => { choices.open = true; }); // the browser shows what is wrong only in a field that can be seen
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const said = name.value.trim();
      if (!said || add.disabled) return;
      const body = { words: said, brain: brain.checked };
      if (quant.value.trim()) body.quant = quant.value.trim();
      if (context.value) body.context = Number(context.value);
      await press("add", body);
      if (refused) return; // what he wrote stays, to be sent again
      for (const input of [name, quant, context]) input.value = "";
      brain.checked = false;
    });
    document.addEventListener("visibilitychange", refresh);
    refresh();
    return { refresh, press, mend };
  }

  window.overgear = { mount, repair };
})();
