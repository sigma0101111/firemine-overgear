/* firemine Control Center.
 *
 * Talks only to the launcher HTTP API described in docs/multi-engine.md. Every string that comes
 * from the server or the user (model names, paths, log lines) is written with
 * textContent; this file never assigns innerHTML. Unknown fields are ignored and missing ones are
 * shown as "—", so the page keeps working while the API grows.
 */
(function () {
  "use strict";

  // ------------------------------------------------------------------ constants

  const POLL_MS = 1500;
  const REFUSAL_POLL_MS = 15000; // while a form refuses its model (the start form, the picture and video forms), how old the reading that says so may be
  const LOG_POLL_MS = 2000;
  const BENCH_POLL_MS = 1000;
  const TOAST_MS = 5200; // a toast stays readable, then it plays its exit
  const TOAST_OUT_MS = 350; // the same as --duration-medium, the toast-out animation of app.css
  const VRAM_ELSEWHERE_MIB = 64; // hardware.ELSEWHERE_BYTES: less of the model's video memory in the RAM is not worth a word
  const SPARK_POINTS = 80; // 80 samples x 1.5 s = two minutes of history
  const THEME_KEY = "firemine.theme";
  const API_KEY_KEY = "firemine.apiKey"; // sessionStorage: a secret should not outlive the tab
  const DASH = "—";

  // Gauge scales and colour thresholds. They only drive the drawing, nothing is enforced.
  const TEMP_SCALE_C = 110;
  const TEMP_WARN_C = 85;
  const TEMP_BAD_C = 100;
  // Radeon RX 7900 XTX total board power is 355 W; used as the dial's full scale when the
  // launcher reports no power cap for the card.
  const POWER_SCALE_W = 355;

  const TABS = ["overview", "models", "opencode", "matrix", "images", "video", "bench", "log"];

  // ------------------------------------------------------------------ DOM helpers

  const $ = (selector, root) => (root || document).querySelector(selector);
  const $$ = (selector, root) => Array.from((root || document).querySelectorAll(selector));
  const SVG_NS = "http://www.w3.org/2000/svg";

  /** Creates an element. Text goes through textContent; there is no HTML path. */
  function el(tag, props, children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === "text") node.textContent = String(value);
      else if (key === "class") node.className = value;
      else if (key === "dataset") Object.assign(node.dataset, value);
      else node.setAttribute(key, value === true ? "" : String(value));
    }
    appendChildren(node, children);
    return node;
  }

  function appendChildren(node, children) {
    if (children === undefined || children === null) return;
    for (const child of [].concat(children)) {
      if (child === undefined || child === null || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
  }

  function svgEl(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, String(value));
    return node;
  }

  function icon(name) {
    const node = svgEl("svg", { class: "icon", "aria-hidden": "true", focusable: "false" });
    node.append(svgEl("use", { href: `#i-${name}` }));
    return node;
  }

  function callout(kind, title, text, extra) {
    const iconName = { ok: "check", bad: "warn", warn: "warn", info: "info" }[kind] || "info";
    return el("div", { class: `callout ${kind}` }, [
      icon(iconName),
      el("div", {}, [
        title ? el("p", { class: "callout-title", text: title }) : null,
        text ? el("p", { text }) : null,
        extra || null,
      ]),
    ]);
  }

  function badge(kind, text) {
    return el("span", { class: `badge ${kind}`, text });
  }

  function reducedMotion() {
    return window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  }

  function restartAnimation(node, className) {
    node.classList.remove(className);
    void node.offsetWidth; // restart the CSS animation
    node.classList.add(className);
  }

  function nearBottom(node, slack) {
    return node.scrollHeight - node.scrollTop - node.clientHeight < slack;
  }

  // ------------------------------------------------------------------ value helpers

  const isNum = (value) => typeof value === "number" && Number.isFinite(value);
  const asObject = (value) => (value && typeof value === "object" && !Array.isArray(value) ? value : null);
  const asArray = (value) => (Array.isArray(value) ? value : []);
  const clamp = (value, lo, hi) => Math.min(hi, Math.max(lo, value));

  function firstDefined(...values) {
    for (const value of values) if (value !== undefined && value !== null && value !== "") return value;
    return null;
  }

  function firstNum(...values) {
    for (const value of values) if (isNum(value)) return value;
    return null;
  }

  function fmtNum(value, digits) {
    if (!isNum(value)) return DASH;
    const d = digits || 0;
    return value.toLocaleString("it-IT", { minimumFractionDigits: d, maximumFractionDigits: d });
  }

  function fmtGiB(mib) {
    return isNum(mib) ? fmtNum(mib / 1024, 1) : DASH;
  }

  function fmtBytes(bytes) {
    if (!isNum(bytes) || bytes < 0) return DASH;
    const units = ["B", "KiB", "MiB", "GiB", "TiB"];
    let value = bytes;
    let unit = 0;
    while (value >= 1024 && unit < units.length - 1) {
      value /= 1024;
      unit += 1;
    }
    return `${fmtNum(value, unit === 0 ? 0 : 1)} ${units[unit]}`;
  }

  function fmtDuration(seconds) {
    if (!isNum(seconds) || seconds < 0) return DASH;
    const s = Math.floor(seconds);
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    if (h) return `${h} h ${m} min`;
    if (m) return `${m} min ${s % 60} s`;
    return `${s % 60} s`;
  }

  function fmtTokS(value, approx) {
    if (!isNum(value)) return DASH;
    return `${approx ? "≈ " : ""}${fmtNum(value, value < 10 ? 1 : 0)} token/s`;
  }

  function toDate(value) {
    if (isNum(value)) return new Date(value > 1e12 ? value : value * 1000);
    if (typeof value === "string" && value) {
      const time = Date.parse(value);
      return Number.isNaN(time) ? null : new Date(time);
    }
    return null;
  }

  const dateFormat = new Intl.DateTimeFormat("it-IT", { dateStyle: "short", timeStyle: "short" });
  const timeFormat = new Intl.DateTimeFormat("it-IT", { timeStyle: "medium" });

  function fmtDate(value) {
    const date = toDate(value);
    return date ? dateFormat.format(date) : DASH;
  }

  /** Any JSON value as short text for key/value lists. */
  function display(value) {
    if (value === undefined || value === null || value === "") return DASH;
    if (typeof value === "boolean") return value ? "sì" : "no";
    if (typeof value === "number") return fmtNum(value, Number.isInteger(value) ? 0 : 2);
    const text = Array.isArray(value) ? value.map(display).join(", ")
      : typeof value === "object" ? JSON.stringify(value) : String(value);
    return text.length > 240 ? `${text.slice(0, 240)}…` : text;
  }

  function readStorage(key, area) {
    try {
      return window[area || "localStorage"].getItem(key);
    } catch (err) {
      return null; // storage blocked (private mode, policy): fall back to the default
    }
  }

  function writeStorage(key, value, area) {
    try {
      window[area || "localStorage"].setItem(key, value);
    } catch (err) {
      // storage blocked: the choice simply lasts for this visit
    }
  }

  // ------------------------------------------------------------------ API

  class ApiError extends Error {
    constructor(status, code, message, params) {
      super(message);
      this.status = status;
      this.code = code;
      this.params = params || {};
    }
  }

  let apiKey = readStorage(API_KEY_KEY, "sessionStorage") || "";

  /** The launcher checks this on /api and /v1 only when it was started with an API key. */
  function authHeaders() {
    return apiKey ? { Authorization: `Bearer ${apiKey}` } : {};
  }

  async function api(path, options) {
    const opts = options || {};
    const request = { method: opts.method || "GET", headers: { Accept: "application/json", ...authHeaders() }, signal: opts.signal };
    if (opts.body !== undefined) {
      request.headers["Content-Type"] = "application/json";
      request.body = JSON.stringify(opts.body);
    }
    let response;
    try {
      response = await fetch(path, request);
    } catch (err) {
      if (err && err.name === "AbortError") throw err;
      throw new ApiError(0, "network", "the launcher did not answer");
    }
    const text = await response.text().catch(() => "");
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch (err) {
      data = null; // a non-JSON error page: the status code still tells what happened
    }
    if (!response.ok) {
      const error = asObject(data && data.error) || {};
      throw new ApiError(response.status, error.code || `http_${response.status}`, error.message || response.statusText || "", asObject(error.params));
    }
    return data;
  }

  // ------------------------------------------------------------------ Italian texts

  const STATE_TEXT = {
    stopped: "Fermo",
    starting: "In avvio…",
    ready: "Pronto",
    stopping: "In arresto…",
    failed: "Errore",
    stuck: "Non risponde",
    offline: "Launcher irraggiungibile",
    unknown: "Collegamento…",
  };

  const ENGINE_INFO = {
    strata: {
      label: "Strata",
      desc: "Legge file GGUF di Qwen3.8-Flash-Next: tiene gli esperti nella RAM e il resto nella VRAM.",
    },
  };
  ENGINE_INFO["strata-inkling"] = {
    label: "Strata Inkling",
    desc: "Legge i GGUF di Inkling-2-Mini con il motore separato di Strata e anticipa i token con il bozzatore DFlash 2.",
  };
  ENGINE_INFO["strata-q4"] = {
    label: "Strata Qwen4",
    desc: "Legge i GGUF di Qwen4-35B-A3B con la versione di Strata fatta per questo modello: gli esperti che non entrano nella VRAM restano nella RAM, e anticipa i token con lo strato MTP.",
  };
  ENGINE_INFO["strata-nemochonk"] = {
    label: "Strata Mistral 5",
    desc: "Legge i GGUF di Mistral 5 Nano con il motore NemoChonk di Strata: gli esperti restano tutti nella RAM, quelli che entrano nella VRAM sono già pronti sulla scheda, e anticipa i token con il blocco MTP del modello.",
  };
  ENGINE_INFO["llama-vulkan"] = {
    label: "llama.cpp Vulkan",
    desc: "Legge i GGUF con la versione fissata di llama.cpp (con le patch di firemine) e i driver grafici Vulkan: tutte le architetture che quella versione conosce.",
  };
  ENGINE_INFO["llama-hip"] = {
    label: "llama.cpp HIP",
    desc: "Legge i GGUF con la versione fissata di llama.cpp (con le patch di firemine) e i driver di calcolo ROCm: tutte le architetture che quella versione conosce.",
  };
  ENGINE_INFO["llama-next-vulkan"] = {
    label: "llama.cpp next Vulkan",
    desc: "Legge solo i GGUF che la versione fissata di llama.cpp non conosce, come Mistral 5 Nano, con una seconda versione di llama.cpp senza patch e i driver grafici Vulkan.",
  };
  ENGINE_INFO["llama-next-hip"] = {
    label: "llama.cpp next HIP",
    desc: "Legge solo i GGUF che la versione fissata di llama.cpp non conosce, come Mistral 5 Nano, con una seconda versione di llama.cpp senza patch e i driver di calcolo ROCm.",
  };
  ENGINE_INFO["llama-fm-vulkan"] = {
    label: "llama.cpp overgear Vulkan",
    desc: "Legge solo i modelli di cui overgear ha scritto il motore da solo, perché nessun altro li sapeva leggere, con una terza versione di llama.cpp e i driver grafici Vulkan.",
  };
  ENGINE_INFO["llama-fm-hip"] = {
    label: "llama.cpp overgear HIP",
    desc: "Legge solo i modelli di cui overgear ha scritto il motore da solo, perché nessun altro li sapeva leggere, con una terza versione di llama.cpp e i driver di calcolo ROCm.",
  };
  ENGINE_INFO.comfyui = {
    label: "ComfyUI",
    desc: "Crea immagini e video con i modelli di diffusione GGUF (le pagine Immagini e Video).",
  };
  ENGINE_INFO.sdcpp = {
    label: "stable-diffusion.cpp",
    desc: "Crea video (anche con l'audio) dai GGUF fatti per stable-diffusion.cpp, come MiniMax-H3.",
  };
  // the language engines, in the order of the speed table
  const ENGINE_ORDER = ["strata", "strata-inkling", "strata-q4", "strata-nemochonk", "llama-vulkan", "llama-hip", "llama-next-vulkan", "llama-next-hip", "llama-fm-vulkan", "llama-fm-hip"];
  // the engines of Immagini and Video: they serve no /v1 and have no token speed to measure (httpd.App.media_engine_running)
  const PICTURE_ENGINES = ["comfyui", "sdcpp"];

  // calibrate.py step states -> Italian
  const CALIBRATION_STEP_TEXT = {
    pending: "in attesa",
    loading: "caricamento del modello…",
    measuring: "misura in corso…",
    measured: "misurato",
    failed: "non è partito",
  };

  // Decision.basis -> [badge style, Italian label]
  const BASIS_TEXT = {
    measured: ["measured", "misurato"],
    estimate: ["estimate", "stima"],
    "only-eligible": ["neutral", "unico idoneo"],
  };

  const SUITE_TEXT = { quick: "Rapida", standard: "Standard" };

  // Descriptor params (firemine/classify.py) shown under "Dettagli tecnici del file".
  const PARAM_TEXT = {
    layers: "Strati",
    num_hidden_layers: "Strati",
    hidden_size: "Dimensione interna",
    intermediate_size: "Dimensione del blocco denso",
    num_attention_heads: "Teste di attenzione",
    num_key_value_heads: "Teste KV",
    head_dim: "Dimensione di una testa",
    vocab_size: "Parole del vocabolario",
    max_position_embeddings: "Contesto massimo del modello (token)",
    num_experts: "Esperti per strato",
    num_experts_per_tok: "Esperti usati per token",
    moe_intermediate_size: "Dimensione di un esperto",
    kv_source_layers: "Strati che tengono la cache KV",
  };
  const HIDDEN_PARAMS = new Set(["present", "compress_codes"]); // long key lists and one number per layer that help no one here

  // Suggested launch options (matrix.py `config`), with the engine flag they become.
  const CONFIG_TEXT = {
    max_context: "Contesto massimo in token",
    kv: "Formato della cache KV (--kv)",
    kv_resident: "Celle KV per strato tenute in VRAM, il resto in RAM (--kv-resident)",
    gpu: "Numero della GPU",
    resident_budget_gib: "RAM per gli esperti, GiB (--resident-budget-gib)",
    vram_reserve_mib: "VRAM lasciata libera, MiB (--vram-reserve-mib)",
    expert_cache: "Cache degli esperti in VRAM (--expert-cache)",
    prefill: "Modalità di lettura del prompt (--prefill)",
    file_tier: "Lettura dal disco degli esperti fuori da VRAM e RAM (STRATA_UNBUFFERED_LOAD)",
    spec: "Token anticipati con MTP (--spec)",
    drafter: "Bozzatore: dflash2 o off (--draft)",
    ubatch: "Dimensione del micro-batch (-ub): più piccola, più contesto nella VRAM e prompt letti più lentamente",
    cpu_moe_layers: "Strati i cui esperti restano nella RAM (--n-cpu-moe)",
    draft_cpu_moe: "Esperti del modello delle bozze tenuti nella RAM (-cmoed)",
    no_repack: "Nessuna copia dei pesi nella RAM, il file resta mappato (-nr)",
    expert_readahead: "Lettura anticipata dal disco degli esperti usati (GGML_CPU_MOE_WILLNEED)",
    short_ubatch: "Passi più grandi per leggere il prompt finché il contesto in uso è corto, passo:celle (LLAMA_UBATCH_SHORT)",
    moe_cache_mib: "VRAM della cache degli esperti, MiB (--moe-cache-mib): gli esperti più usati, gli altri restano nella RAM",
    moe_cache_cpu_share: "Quota dei mancati della cache che calcola la CPU invece di caricarli nella scheda (--moe-cache-cpu-share)",
    load_mode: "Caricamento dei pesi che restano nella RAM (-lm): none li fissa, senza poterli scaricare; mmap mappa il file",
    threads: "Thread della CPU per gli esperti nella RAM (-t)",
    draft_ubatch: "Micro-batch del contesto delle bozze (--spec-draft-n-ubatch): più piccolo, meno VRAM",
    resident_experts: "Esperti fuori dalla VRAM tenuti una sola volta nella RAM, con la tabella PLE (--resident-experts, --ple-io ram)",
    conversation_cache_mib: "RAM per le conversazioni parcheggiate, MiB (--conversation-cache-mib)",
  };

  // The rows of llama.cpp (matrix.py `_llama_drafting`) name the drafter of the speculative drafts. The rows this page gets are
  // made for the default: the model's own MTP head (chat, Italian), or, for a GGUF with no head, the drafter file that fits it, DFlash2 or
  // DSpark. One in place of a head (code) is a start option of the command line and the API (`firemine start --drafter dflash2`) that
  // this page does not send. `drafter` and `spec` mean other things for the Strata engines above.
  const LLAMA_CONFIG_TEXT = {
    drafter: "Bozze",
    spec: "Token anticipati per passo (--spec-draft-n-max)",
  };
  const LLAMA_DRAFTER_TEXT = { mtp: "MTP (chat, italiano)", dflash2: "DFlash2 (il modello non ha un blocco MTP)", dspark: "DSpark (il modello non ha un blocco MTP)" };

  // strata-q4 (Qwen4-35B-A3B) names its drafter the same way: the rows this page gets are made for the default, the MTP layer; DFlash2 (code) is
  // the start option `drafter` of the command line and the API (`firemine start --drafter dflash2`).
  const Q4_CONFIG_TEXT = {
    drafter: "Bozze",
    spec: "Token anticipati per passo (--spec)",
  };
  const Q4_DRAFTER_TEXT = { mtp: "MTP (chat, italiano)", dflash2: "DFlash2 (codice)" };

  // strata-nemochonk (Mistral 5 Nano): the drafter is always the model's own MTP block, and `spec` is its depth; 0 is a start without drafts.
  const NEMOCHONK_CONFIG_TEXT = {
    spec: "Token anticipati con il blocco MTP (--mtp-depth, 0 senza bozze)",
    chunk: "Token letti insieme nel prompt (--chunk)",
    vram_reserve_mib: "VRAM lasciata libera, MiB (--vram-reserve-gb)",
    kv: "Formato della cache KV (--kv)",
  };

  // Italian for the stable codes the launcher emits: gates/warnings/reasons from firemine/matrix.py,
  // rejections from classify.py, gguf.py and registry.py, errors from httpd.py
  // and bench.py. A few contract spellings are kept as aliases. Unknown codes fall back to a
  // generic title plus the backend's English message.
  const GATE_TEXT = [
    [["architecture", "config_pair"], "Architettura del modello conosciuta dal motore"],
    [["architecture_deferred"], "Il modello va alla versione fissata di llama.cpp, con le patch"],
    [["model_geometry"], "Dimensioni del modello uguali a Qwen3.8-Flash-Next (48 strati, 2560 di dimensione, teste 24/2)"],
    [["tensor_set"], "Tutti i tensori attesi presenti (esperti, router, embedding, testa)"],
    [["q4_geometry"], "Dimensioni del modello uguali a Qwen4-35B-A3B (40 strati più il blocco MTP, 2048 di dimensione, teste 16/2, 256 esperti)"],
    [["q4_expert_quant"], "Quantizzazione degli esperti con kernel GPU nella versione di Strata per Qwen4"],
    [["expert_quant"], "Quantizzazione degli esperti con kernel GPU (i programmi che girano sulla scheda video)"],
    [["nemochonk_geometry"], "Intestazione del modello leggibile dal motore NemoChonk (strati, convoluzione, indicizzatore, matrice di uscita)"],
    [["nemochonk_quant"], "Tipi di tensori che il motore NemoChonk legge (esperti MXFP4, oppure due formati k-quant)"],
    [["expert_slots"], "La VRAM tiene abbastanza esperti per strato dopo la parte densa e la cache KV"],
    [["ram_fit"], "La RAM libera basta per tutti gli esperti, che il motore tiene nella RAM, e lascia il margine fissato"],
    [["vram_fit"], "La parte densa del modello e la cache entrano nella VRAM"],
    [["q4_ram_fit"], "La RAM libera basta per gli esperti che la VRAM non tiene, la tabella PLE e la cache KV (Strata Qwen4, modalità residente)"],
    [["memory"], "VRAM e RAM bastano per il modello"],
    [["calibration"], "Il motore è partito quando firemine lo ha misurato"],
    [["ram_budget"], "RAM libera sufficiente per gli esperti di Strata"],
    [["engine_built", "built"], "Motore compilato su questo computer"],
    [["language_model"], "È un modello di linguaggio (un modello di immagini o video va a ComfyUI o a stable-diffusion.cpp)"],
    [["media_model"], "È un modello di immagini o di video che firemine conosce"],
    [["media_files"], "Accanto al modello ci sono il suo codificatore del testo (cartella text_encoders) e il suo VAE (cartella vae)"],
    [["pack_ready", "pack"], "Pack di Strata pronto (i pesi preparati per il motore)"],
  ];

  const WARNING_TEXT = [
    [["engine_not_built"], "Il motore non è ancora compilato: va costruito una volta prima di poterlo avviare."],
    [["engine_broken"], "Il motore non parte: gli manca una parte."],
    [["hardware_unknown"], "Nessuna lettura della GPU AMD: la memoria non è stata controllata."],
    [["display_on_gpu"], "Uno schermo è collegato a questa GPU: si lascia un po' di VRAM libera per il desktop."],
    [["untested_expert_shape"], "Numero di esperti mai provato con Strata: potrebbe non funzionare."],
    [["untested_file"], "Questo file preciso non è nell'elenco dei modelli già provati con Strata."],
    [["strata_pack_missing", "pack_missing"],
      "Manca il pack di Strata: i pesi vanno preparati una volta con tools/iq_pack.py --compat-bf16."],
    [["strata_mtp_missing", "mtp_missing"],
      "Mancano i file MTP (facoltativi): Strata funziona, ma anticipa i token solo quando il testo ripete qualcosa di già scritto."],
    [["strata_q4_not_prepared"],
      "Mancano i file che Strata Qwen4 legge accanto al modello: vanno preparati una volta con scripts/strata-q4-prep.sh."],
    [["strata_q4_ram_tight"],
      "La modalità residente di Strata Qwen4 lascia poca RAM libera: il sistema scambia memoria su disco al margine. Chiudere altri programmi o usare un contesto più corto."],
    [["drafts_off"],
      "L'avvio chiede di non anticipare i token: il file ha il blocco MTP, e firemine lo usa di solito."],
    [["no_mtp_block"],
      "Il file non ha il blocco MTP: il motore parte senza anticipare i token."],
    [["chunk_not_measured"],
      "Il blocco di lettura del prompt non è tra quelli misurati con questo motore (il messaggio dice quali): la sua memoria è calcolata in proporzione, non misurata."],
    [["drafter_unavailable"],
      "Il bozzatore chiesto, o quello di partenza del modello, non può partire: il messaggio dice cosa manca o quali file delle bozze stanno bene allo stesso modello (se ne tiene uno solo)."],
    [["context_limited"],
      "Il contesto chiesto non entra nella scheda video: il motore ne serve meno (il numero è nel messaggio)."],
    [["makes_room"],
      "Prima di avviare il motore firemine sposta nella RAM del PC la parte della scheda video che gli altri programmi non stanno usando. Se quella che usano è troppa, il contesto è più corto o l'avvio viene rifiutato."],
    [["prompt_reading_slows"],
      "Oltre una certa lunghezza (i token sono nel messaggio) i prompt si leggono più lentamente: nella scheda non resta posto per la copia della K/V che velocizza la lettura."],
    [["no_drafter"],
      "Accanto al modello non c'è il file dflash2.safetensors: Strata Inkling parte senza bozzatore, cioè senza anticipare i token."],
    [["experts_in_ram"],
      "Una parte dei pesi non entra nella VRAM e resta nella RAM: più lento della stima, che vale per un modello tutto nella VRAM."],
    [["ssd_streaming"], "La RAM non basta per tutti gli esperti: una parte verrà letta dal disco, più lentamente."],
    [["disk_backed"],
      "I pesi lasciati sull'host superano la RAM disponibile: llama.cpp li mappa dal file e il sistema li rilegge dal disco quando servono, molto più lentamente."],
    [["expert_cache"],
      "Cache degli esperti di llama.cpp: tiene nella VRAM gli esperti più usati e lascia gli altri nella RAM. Il messaggio dà i conti della VRAM e dice come si caricano i pesi e perché. Misurato in esplorazione, non un verdetto."],
    [["expert_cache_tight"],
      "La cache chiesta lascia meno VRAM libera del margine: con HIP un avvio che non entra si ferma, con Vulkan il motore rallenta."],
    [["expert_cache_early"],
      "La cache degli esperti di questa compilazione di llama.cpp è una versione precedente: c'è solo se l'avvio la chiede, e con lei i prompt si leggono più lentamente quando gli esperti stanno sul disco."],
    [["expert_cache_not_measured"],
      "Su Vulkan nessuna serie ha ancora giudicato la cache degli esperti: i conti vengono dalle misure di llama-next-hip."],
    [["lazy_table"],
      "La tabella di embedding per strato è enorme: llama.cpp ne legge dal disco una riga alla volta e non la tiene in RAM."],
    [["architecture_unchecked"],
      "Questa compilazione di llama.cpp non elenca le architetture che legge (manca architectures.txt, scritto dal suo script di compilazione): se legge questo modello si scopre solo avviandolo."],
    [["ram_budget_floor"],
      "Anche con il minimo per Strata, al sistema resterebbe meno RAM di quella prevista: il computer potrebbe rallentare."],
    [["media_offload"],
      "Il file più grande e la memoria di lavoro non entrano insieme nella VRAM: una parte dei pesi viene letta dalla RAM a ogni passo, più lentamente."],
    [["tunableop_table"],
      "PyTorch TunableOp è acceso per questa famiglia, ma i suoi avvii girano senza: la tabella manca, ha il nome vecchio, è di un altro PyTorch o di un'altra GPU, oppure la GPU o il PyTorch non si leggono (il dettaglio dice quale). I calcoli usano i kernel predefiniti, più lenti."],
    [["tunableop_tuning"],
      "scripts/tune-comfyui.py sta sintonizzando PyTorch TunableOp per questa famiglia: finché gira, i suoi avvii sintonizzano anche con l'interruttore spento, i lavori aspettano a ogni forma nuova e i risultati non sono quelli della tabella congelata."],
    [["media_file_pages"],
      "I file GGUF non entrano tutti nella RAM accanto al motore: i pesi che escono dalla scheda vengono riletti dal disco e i clip sono più lenti (LTX-2.5: 155 s con i file nella cache, 183-246 s senza)."],
    [["context_extended"],
      "Contesto più lungo di quello di addestramento: Strata lo estende con YaRN (sperimentale), che cambia un poco il modello anche sui testi corti."],
  ];

  const REASON_TEXT = [
    [["measured_faster", "measured"], "Scelto perché è il più veloce nei benchmark eseguiti su questo computer."],
    [["estimate_faster", "estimate"], "Scelto perché è il più veloce secondo la stima (manca ancora una prova Rapida di ogni motore)."],
    [["only_eligible"], "È l'unico motore in grado di eseguire questo modello su questo computer."],
    [["no_eligible_engine"], "Nessun motore può eseguire questo modello: guarda i controlli non superati qui sotto."],
  ];

  const ERROR_TEXT = [
    // the file chosen in Modelli
    [["path_not_found"], "Il percorso non esiste. Controlla di averlo scritto bene (maiuscole comprese)."],
    [["unreadable"], "Non riesco a leggere il file: controlla i permessi."],
    [["unknown_format", "not_gguf"], "Formato non riconosciuto: serve un file GGUF."],
    [["strata_pack_directory"],
      "Questa è una cartella pack di Strata, non un modello: scegli il primo pezzo del file GGUF (il pack viene trovato accanto)."],
    [["no_model_in_directory"], "In questa cartella non c'è un file GGUF."],
    [["ambiguous_directory"], "In questa cartella ci sono più modelli: scegli direttamente il file."],
    [["hf_checkpoint"],
      "Checkpoint Hugging Face (safetensors): nessun motore lo legge così. Scarica la versione GGUF dello stesso modello."],
    [["vision_projector"], "È un modulo per le immagini, non un modello di linguaggio: scegli il pezzo -00001-of-N del modello."],
    [["missing_architecture"], "Il file non dice di che architettura è: scegli il primo pezzo (-00001-of-N)."],
    [["auxiliary_gguf"], "È un file ausiliario (vettore di controllo, tabella o bozzatore DFlash), non un modello."],
    [["gguf_version"], "Versione GGUF non supportata: Strata legge solo GGUF v3."],
    [["gguf_truncated"], "Il file è più corto del previsto: il download è completo?"],
    [["gguf_corrupt", "duplicate_tensor"], "Il file sembra danneggiato: l'intestazione non ha senso."],
    [["missing_shard"], "Manca uno dei pezzi del modello: il download è completo?"],
    [["split_mismatch"], "I pezzi del modello non corrispondono tra loro: forse vengono da download diversi."],
    [["already_registered"], "Questo modello è già nell'elenco."],
    // engine and models
    [["unknown_model"], "Modello non trovato: forse è stato rimosso. Aggiorna l'elenco."],
    [["model_running"], "Ferma il motore prima di rimuovere il modello che sta usando."],
    [["no_eligible_engine"], "Nessun motore può eseguire questo modello su questo computer."],
    [["engine_not_runnable"], "Il motore scelto non è pronto per questo modello: guarda i controlli nella scheda Modelli."],
    [["unknown_engine"], "Motore sconosciuto."],
    [["bad_options"], "Opzioni di avvio non valide."],
    [["engine_busy"], "C'è già un motore acceso (o in avvio). Fermalo prima di avviarne un altro."],
    [["launch_failed"], "Non sono riuscito ad avviare il motore. Guarda il Log."],
    [["card_stuck"], "La scheda video non risponde: riavvia il PC."],
    [["not_a_folder"], "Quella cartella non esiste o non si può leggere."],
    [["opencode_missing"], "opencode non è installato. Installalo con «npm install -g @opencode/cli»."],
    [["claude_code_missing"], "Claude Code non è installato. Installalo con «npm install -g @anthropic-ai/claude-code»."],
    [["opencode_too_old"], "opencode è troppo vecchio: serve la versione 2.0.17 o successiva. Su questo computer: «npm uninstall -g opencode-ai && npm install -g @opencode/cli»; su un altro computer: «Installa opencode sull'altro computer»."],
    [["no_terminal"], "Non trovo un programma terminale in cui aprire opencode."],
    [["terminal_failed"], "Il terminale non si è aperto."],
    [["ssh_missing"], "Non trovo il programma ssh su questo computer."],
    [["ssh_not_connected"], "Non c'è un collegamento aperto con l'altro computer: premi «Sfoglia» e scrivi la password nel terminale."],
    [["ssh_failed"], "L'altro computer non ha risposto come atteso."],
    [["opencode_not_there"], "Sull'altro computer opencode non è installato: premi «Installa opencode sull'altro computer»."],
    [["remote_running"], "L'interfaccia di opencode è già aperta in un'altra cartella: fermala prima."],
    [["cloudflared_missing"], "Per l'indirizzo pubblico serve il programma cloudflared, che non trovo."],
    [["password_missing"], "Imposta prima la password della pagina di Claude Code."],
    [["bad_password"], "La password deve avere almeno 8 caratteri."],
    [["remote_failed"], "L'interfaccia di opencode non è partita, o non ha risposto."],
    [["remote_not_running"], "L'interfaccia di opencode non è aperta: premi «Apri l'interfaccia grafica»."],
    [["no_engine"], "Nessun motore è pronto. Vai in Panoramica e avvia un modello."],
    [["backend_unavailable"], "Il motore non ha risposto. Guarda il Log."],
    // pictures and clips (Immagini, Video)
    [["not_a_language_model"], "È un modello di immagini o di video: si usa nelle pagine Immagini e Video."],
    [["not_a_media_model"], "È un modello di linguaggio: per immagini e video scegli un modello di diffusione."],
    [["media_running"], "Si stanno creando immagini o video, o ce ne sono in coda: aspetta che finiscano o fermali."],
    [["queue_full"], "Ci sono già 100 lavori in coda: aspetta che qualcuno finisca."],
    [["storage_failed"], "Non riesco a salvare le immagini di riferimento sul disco (forse è pieno): libera spazio e riprova."],
    [["images_lost"], "Le immagini di riferimento di questo lavoro sono andate perse con il riavvio del launcher: rimandalo."],
    [["bad_params"], "Un'impostazione non è valida."],
    [["workflow_refused"], "Il motore ha rifiutato la richiesta: guarda il Log."],
    [["generation_failed"], "La generazione si è interrotta con un errore: guarda il Log."],
    [["engine_stopped"], "Il motore si è fermato durante la generazione."],
    [["no_output"], "Il motore ha finito senza consegnare il file."],
    [["cancelled"], "Generazione fermata."],
    // benchmark
    [["bench_running"], "Un benchmark è già in corso."],
    [["gpu_reserved"], "La scheda video è riservata a un altro programma (lo dice la striscia sotto le schede): aspetta che finisca."],
    [["unknown_reservation"], "Quella riserva della scheda video è già finita."],
    [["stop_failed"], "Il motore non si è fermato in tempo: la scheda video non è libera."],
    [["unknown_suite"], "Tipo di prova sconosciuto."],
    [["no_tokens"], "Il motore non ha generato testo durante la prova."],
    // HTTP and security
    [["bad_request", "bad_json", "length_required", "method_not_allowed"], "Richiesta non valida."],
    [["too_large"], "Richiesta troppo grande."],
    [["forbidden_host", "forbidden_origin"], "Richiesta rifiutata per sicurezza (indirizzo o origine non ammessi)."],
    [["unauthorized"], "Serve la chiave API del launcher."],
    [["not_found"], "Non trovato."],
    [["network"], "Il launcher non risponde."],
    [["http_500"], "Errore interno del launcher (guarda il terminale da cui l'hai avviato)."],
  ];

  const CODE_TABLES = {
    gate: codeTable(GATE_TEXT),
    warning: codeTable(WARNING_TEXT),
    reason: codeTable(REASON_TEXT),
    error: codeTable(ERROR_TEXT),
  };
  const FALLBACK_TITLE = {
    gate: (code) => (code ? `Controllo «${code}»` : "Controllo"),
    warning: (code) => (code ? `Avviso «${code}»` : "Avviso"),
    reason: () => "Motivo della scelta",
    error: (code) => (code ? `Errore «${code}»` : "Errore"),
  };

  function codeTable(entries) {
    const map = new Map();
    for (const [codes, text] of entries) for (const code of codes) map.set(normalizeCode(code), text);
    return map;
  }

  function normalizeCode(code) {
    return String(code).trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
  }

  /** The kind's own table first, then the others ("gate.memory_fit" also matches "memory_fit"). */
  function lookupCode(kind, code) {
    const raw = String(code);
    const candidates = [normalizeCode(raw), normalizeCode(raw.split(/[.:/]/).pop())];
    for (const table of [CODE_TABLES[kind], ...Object.values(CODE_TABLES)]) {
      for (const candidate of candidates) if (table.has(candidate)) return table.get(candidate);
    }
    return null;
  }

  // Italian details made from a gate's params, for the gates whose numbers the user acts on; the English message stays beside them.
  const GATE_DETAIL = {
    // the free RAM an image or video model needs (matrix.evaluate_media)
    memory: (params, ok) => {
      const need = params.need_free_gib, free = params.free_gib;
      // the rule of every file: the VRAM and the RAM together hold them all
      if (!isNum(need) && isNum(params.files_gib) && isNum(params.vram_gib) && isNum(params.ram_gib)) {
        const beyond = params.files_gib - params.vram_gib;
        if (beyond <= 0) return `I file del modello (${fmtNum(params.files_gib, 1)} GiB) stanno nella scheda video.`;
        const head = `Servono ${fmtNum(beyond, 1)} GiB di RAM libera per i file che non stanno nella scheda video (${fmtNum(params.files_gib, 1)} in tutto, ${fmtNum(params.vram_gib, 1)} nella scheda), ce ne sono ${fmtNum(Math.max(0, params.ram_gib), 1)}`;
        return ok ? `${head}.` : `${head}: ${toFree(beyond - params.ram_gib)}`;
      }
      // ComfyUI built with ComfyUI-GGUF 0004 and 0005, for LTX-2.5: part by part
      if (!isNum(need) || !isNum(params.engine_ram_gib) || !isNum(params.cache_gib) || !isNum(params.left_gib)) return "";
      const parts = [`${fmtAmount(params.engine_ram_gib)} del motore`];
      if (isNum(params.lora_gib) && params.lora_gib > 0) parts.push(`${fmtAmount(params.lora_gib)} della LoRA`);
      parts.push(`${fmtAmount(params.cache_gib)} di cache dei file`, `${fmtAmount(params.left_gib)} da lasciare`);
      const head = `Servono ${fmtNum(need, 1)} GiB di RAM libera (${parts.join(" + ")})`;
      if (!isNum(free)) return `${head}.`;
      if (ok) return `${head}, ce ne sono ${fmtNum(free, 1)}.`;
      return `${head}, ce ne sono ${fmtNum(free, 1)}: ${toFree(need - free)}`;
    },
  };

  /** What other programs hold of the video card, for a gate or a warning that its memory is too little for (matrix._say_what_others_hold). */
  function heldByOthers(params) {
    if (!isNum(params.held_mib)) return "";
    const most = (Array.isArray(params.holders) ? params.holders : []).map((one) => `${one.name} ${fmtNum(one.vram_mib, 0)} MiB`);
    return `Altri programmi occupano ${fmtNum(params.held_mib, 0)} MiB della scheda video${most.length ? ` (i più grandi: ${most.join(", ")})` : ""}.`;
  }

  /** What the user does about the RAM that is missing. The launcher judges the memory as a start finds it, with the engine that runs now stopped. */
  function toFree(gib) {
    return `chiudi programmi per circa ${fmtNum(gib, 1)} GiB (il motore acceso è già contato come fermo)`;
  }

  /** A whole number of GiB without decimals, any other with one: "8", "2,1". */
  function fmtAmount(value) {
    return fmtNum(value, Number.isInteger(value) ? 0 : 1);
  }

  /** Italian title for a {code, message} item, plus the English message as detail, and for some gates and warnings an Italian detail from its params. */
  function explain(kind, item) {
    const obj = asObject(item) || {};
    const code = typeof obj.code === "string" ? obj.code : "";
    const message = typeof obj.message === "string" ? obj.message : "";
    const known = code ? lookupCode(kind, code) : null;
    const key = normalizeCode(code);
    const make = kind === "gate" && Object.hasOwn(GATE_DETAIL, key) ? GATE_DETAIL[key] : null;
    const params = asObject(obj.params) || {};
    const italian = [make ? make(params, obj.ok === true) : "", heldByOthers(params)].filter(Boolean).join(" ");
    return { title: known || FALLBACK_TITLE[kind](code), detail: message, italian, known: Boolean(known), code };
  }

  // the codes that say only that a value is wrong: which one, and why, is in the launcher's message
  const REASON_IN_MESSAGE = ["bad_params", "bad_options"];

  function errorText(err) {
    if (err instanceof ApiError) {
      const problem = err.code === "engine_not_runnable" && asObject(err.params.problem);
      if (problem && problem.text) return problem.text;
      const text = explain("error", { code: err.code, message: err.message });
      if (!text.known) return err.message || text.title;
      return err.message && REASON_IN_MESSAGE.includes(err.code) ? `${text.title} (${err.message})` : text.title;
    }
    return String((err && err.message) || err);
  }

  function engineLabel(name) {
    if (!name) return DASH;
    const info = ENGINE_INFO[String(name).toLowerCase()];
    return info ? info.label : String(name);
  }

  function engineOrder(name) {
    const index = ENGINE_ORDER.indexOf(String(name).toLowerCase());
    return index < 0 ? ENGINE_ORDER.length : index;
  }

  // ------------------------------------------------------------------ app state

  const state = {
    online: true,
    status: null,
    hardware: null,
    models: [],
    modelsLoaded: false,
    modelsReadAt: 0, // when the models were last asked for, on performance.now()'s clock
    matrix: null,
    selectedMatrixId: null,
    previousEngineState: null,
    buildsSignature: "",
    gpuTaken: null, // whether the last status had the GPU reserved and the launcher's engine stopped for it; null before the first one
    overgearHolds: false, // whether the last status had the GPU reserved by overgear
    overgear: null, // the last answer of GET /api/overgear
    overgearTakes: null, // whether overgear can be given a model as its engine now; null until a launcher that can says so
    pendingAction: false,
    activeTab: "overview",
  };

  function engineStatus() {
    return asObject(state.status && state.status.engine) || {};
  }

  const ACTIVE_STATES = ["starting", "ready", "stopping", "stuck"];

  function engineBusy() {
    return ACTIVE_STATES.includes(engineStatus().state) || state.calibrationRunning === true;
  }

  /** The engine of pictures and clips is on, or is loading: /v1 and the Benchmark have nothing to talk to. */
  function pictureEngineOn() {
    const engine = engineStatus();
    return ACTIVE_STATES.includes(engine.state) && PICTURE_ENGINES.includes(engine.engine);
  }

  /** An engine that answers /v1 and can be measured is ready. */
  function languageEngineReady() {
    return engineStatus().state === "ready" && !pictureEngineOn();
  }

  function findModel(id) {
    if (id === undefined || id === null) return null;
    return state.models.find((model) => String(model.id) === String(id)) || null;
  }

  function modelLabel(id) {
    if (id === undefined || id === null || id === "") return DASH;
    const model = findModel(id);
    return (model && model.name) || String(id);
  }

  /** What a start that names no engine begins for a registered model, as httpd.App.start_plan decides it: the start that overgear adopted for the model
   * (`start` of /api/models), whatever the matrix chooses, else the matrix's choice. `makesRoom` says that the adopted one has other programs' memory moved off the card first, `error` is why the launcher would refuse the adopted one now, and
   * `problem` what its engine lost, when that is why. */
  function automaticStart(model) {
    const adopted = asObject(model.start);
    if (adopted) return { adopted: true, engine: adopted.engine, context: adopted.max_context, makesRoom: adopted.makes_room === true, error: adopted.error || "", problem: asObject(adopted.problem) };
    const decision = asObject(model.decision) || {};
    const chosen = asObject((asObject(decision.engines) || {})[decision.choice]) || {};
    return { adopted: false, engine: decision.choice || null, context: (asObject(chosen.config) || {}).max_context, error: "" };
  }

  /** Why an adopted start would be refused now: the sentence for the user when its engine lost a part, else the launcher's reason, in English. */
  const refusedText = (start) => (start.problem && start.problem.text) || start.error;

  /** The sentence for an adopted start. The reason for refusing it now (`refusedText`) goes after it. */
  function adoptedText(start) {
    if (start.error) return `L'avvio adottato da overgear per questo modello, su ${engineLabel(start.engine)}, adesso non può partire.`;
    const context = isNum(start.context) ? ` con ${fmtNum(start.context)} token di contesto` : "";
    const room = start.makesRoom ? " Prima sposta nella RAM del PC la parte della scheda video che gli altri programmi non stanno usando." : "";
    return `Avvio adottato da overgear per questo modello: ${engineLabel(start.engine)}${context}.${room}`;
  }

  // ------------------------------------------------------------------ polling

  /** Runs `task` every `intervalMs` while `shouldRun()` holds and the page is visible. */
  function makePoller(task, intervalMs, shouldRun) {
    let timer = null;
    let running = false;
    let stopped = true;
    const allowed = () => !stopped && !document.hidden && (!shouldRun || shouldRun());

    async function tick() {
      timer = null;
      if (!allowed()) return;
      running = true;
      try {
        await task();
      } finally {
        running = false;
      }
      if (allowed() && timer === null) timer = window.setTimeout(tick, intervalMs);
    }

    return {
      start() {
        stopped = false;
        if (!running && timer === null) tick();
      },
      kick() {
        if (stopped) return;
        window.clearTimeout(timer);
        timer = null;
        if (!running) tick();
      },
    };
  }

  const pollers = {};
  let overgearStrip = null; // what overgear does, with its buttons, and the models that it adds (overgear.js); made by init

  // ------------------------------------------------------------------ theme

  function initTheme() {
    applyTheme(readStorage(THEME_KEY) === "light" ? "light" : "dark");
    $("#theme-toggle").addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
      applyTheme(next);
      writeStorage(THEME_KEY, next);
    });
  }

  function applyTheme(theme) {
    const light = theme === "light";
    document.documentElement.dataset.theme = light ? "light" : "dark";
    const button = $("#theme-toggle");
    button.setAttribute("aria-pressed", String(light));
    button.title = light ? "Tema chiaro attivo: passa al tema scuro" : "Passa al tema chiaro";
    $("#theme-label").textContent = "Tema chiaro";
    $("use", button).setAttribute("href", light ? "#i-moon" : "#i-sun");
  }

  // ------------------------------------------------------------------ tabs

  function initTabs() {
    const tablist = $(".tabs");
    tablist.addEventListener("click", (event) => {
      const tab = event.target.closest("[role=tab]");
      if (tab) selectTab(tab.dataset.tab);
    });
    tablist.addEventListener("keydown", onTabKeydown);
    document.addEventListener("click", (event) => {
      const link = event.target.closest("[data-goto]");
      if (link) selectTab(link.dataset.goto, { focusPanel: true });
    });
    window.addEventListener("hashchange", () => {
      const tab = tabFromHash();
      if (tab) selectTab(tab);
    });
    selectTab(tabFromHash() || "overview", { initial: true });
  }

  function tabFromHash() {
    const name = window.location.hash.replace(/^#/, "");
    return TABS.includes(name) ? name : null;
  }

  function onTabKeydown(event) {
    const tabs = $$("[role=tab]");
    const index = tabs.indexOf(document.activeElement);
    if (index < 0) return;
    const targets = {
      ArrowRight: tabs[(index + 1) % tabs.length],
      ArrowLeft: tabs[(index - 1 + tabs.length) % tabs.length],
      Home: tabs[0],
      End: tabs[tabs.length - 1],
    };
    const next = targets[event.key];
    if (!next) return;
    event.preventDefault();
    next.focus();
    selectTab(next.dataset.tab);
  }

  function selectTab(name, options) {
    const opts = options || {};
    if (!TABS.includes(name)) return;
    const changed = opts.initial || name !== state.activeTab;
    state.activeTab = name;
    for (const tab of $$("[role=tab]")) {
      const on = tab.dataset.tab === name;
      tab.setAttribute("aria-selected", String(on));
      tab.tabIndex = on ? 0 : -1;
      if (on) revealTab(tab);
    }
    document.dispatchEvent(new CustomEvent("firemine:leave")); // stayAtEnd: the last moment at which the panel on screen has a size
    for (const panel of $$("[role=tabpanel]")) {
      const on = panel.id === `panel-${name}`;
      panel.hidden = !on;
      if (on && changed && !opts.initial) restartAnimation(panel, "is-entering");
    }
    if (window.location.hash !== `#${name}`) window.history.replaceState(null, "", `#${name}`);
    if (opts.focusPanel) $(`#panel-${name}`).focus({ preventScroll: true });
    if (changed) onTabShown(name);
  }

  /** Centres the selected tab in the scrollable strip (narrow screens) without scrolling the page. */
  function revealTab(tab) {
    const strip = tab.parentElement;
    const left = tab.offsetLeft - (strip.clientWidth - tab.offsetWidth) / 2;
    strip.scrollTo({ left: Math.max(0, left), behavior: reducedMotion() ? "auto" : "smooth" });
  }

  function onTabShown(name) {
    if (name === "models") loadModels();
    if (name === "matrix") loadMatrix();
    if (name === "bench") {
      loadBench();
      pollers.bench.kick();
    }
    if (name === "log") pollers.log.kick();
    document.dispatchEvent(new CustomEvent("firemine:tab", { detail: name })); // media.js: Immagini and Video
  }

  /** Two heights for app.css: the header's, which stays on screen, and that of all there is above a panel, the strips under the tabs too: the log fills what is left of the window. */
  function trackHeights() {
    const style = document.documentElement.style;
    const update = () => {
      style.setProperty("--header-h", `${$("#chrome").offsetHeight}px`);
      // offsetTop is rounded, so one more: on a scaled screen a part of a pixel too little gives the page a scroll bar, which can make a strip one line longer, which takes the bar away, for ever
      style.setProperty("--above-h", `${$("#main").offsetTop + 1}px`);
    };
    update();
    if (!("ResizeObserver" in window)) return;
    const sizes = new ResizeObserver(update);
    for (const node of $$("#chrome, .banner")) sizes.observe(node);
    stayAtEnd($("#log-view"));
  }

  /** Keeps a view at its end when its size changes, if it was there: the log follows what is new only from its last 40 px. One that the user scrolled back does not move.
   * Once the size is another it is too late to ask where the view was: a hidden panel has no size, and a scroll bar of the page makes lines wrap for a moment. So it is looked at before, whenever the view
   * is scrolled, what it holds changes, or its tab is left. */
  function stayAtEnd(view) {
    let atEnd = false;
    let size = ""; // the view's, when that was looked at
    const sizeNow = () => `${view.clientWidth}x${view.clientHeight}`;
    const look = () => {
      if (view.clientHeight && sizeNow() === size) atEnd = nearBottom(view, 40); // a scroll that comes with a new size is the browser's, not the user's
    };
    view.addEventListener("scroll", look);
    document.addEventListener("firemine:leave", look); // the browser tells of a scroll only when it draws, and by then the view may be hidden
    new MutationObserver(look).observe(view, { childList: true }); // a filter that leaves few lines moves the end and may scroll nothing
    new ResizeObserver(() => {
      size = sizeNow();
      if (atEnd) view.scrollTop = view.scrollHeight;
      look();
    }).observe(view);
  }

  // ------------------------------------------------------------------ toasts

  function toast(message, kind) {
    const tone = kind || "info";
    const iconName = { ok: "check", bad: "warn", warn: "warn", info: "info" }[tone] || "info";
    const node = el("div", { class: "toast", dataset: { kind: tone } }, [icon(iconName), el("span", { text: message })]);
    $("#toasts").append(node);
    window.setTimeout(() => dismissToast(node), TOAST_MS);
  }

  /** Plays the 350 ms exit of app.css and removes the node when it is over. Without animation there is nothing to wait for. */
  function dismissToast(node) {
    if (reducedMotion()) {
      node.remove();
      return;
    }
    node.classList.add("is-leaving");
    window.setTimeout(() => node.remove(), TOAST_OUT_MS);
  }

  // ------------------------------------------------------------------ status + engine card

  async function refreshStatus() {
    try {
      const data = await api("/api/status");
      state.status = asObject(data) || {};
      showKeyPrompt(false);
      setOnline(true);
      renderStatus();
      judgeRefusalAgain();
      document.dispatchEvent(new CustomEvent("firemine:status"));
    } catch (err) {
      const locked = err instanceof ApiError && err.status === 401;
      showKeyPrompt(locked);
      setOnline(locked); // a launcher that asks for a key is reachable
      if (locked) {
        setChip($("#top-chip"), "offline", "Serve la chiave API");
        updateStartControls();
      }
    }
  }

  function showKeyPrompt(show) {
    const form = $("#key-banner");
    if (form.hidden === !show) return;
    form.hidden = !show;
    if (show) $("#api-key").focus();
  }

  function initApiKey() {
    $("#key-banner").addEventListener("submit", (event) => {
      event.preventDefault();
      apiKey = $("#api-key").value.trim();
      $("#api-key").value = "";
      writeStorage(API_KEY_KEY, apiKey, "sessionStorage");
      pollers.live.kick();
      loadModels({ quiet: true });
      overgearStrip.refresh();
    });
  }

  function setOnline(online) {
    if (state.online === online) return;
    state.online = online;
    $("#offline-banner").hidden = online;
    if (online) {
      renderStatus();
      return;
    }
    setChip($("#top-chip"), "offline", STATE_TEXT.offline);
    updateStartControls();
  }

  function setChip(chip, stateName, text) {
    chip.dataset.state = stateName;
    $(".chip-text", chip).textContent = text;
  }

  function setFact(container, name, value) {
    const node = $(`[data-fact="${name}"]`, container);
    if (node) node.textContent = value === undefined || value === null || value === "" ? DASH : String(value);
  }

  function renderStatus() {
    const status = state.status || {};
    const engine = engineStatus();
    const stateName = typeof engine.state === "string" ? engine.state : "unknown";
    const stateText = STATE_TEXT[stateName] || stateName;
    const active = ACTIVE_STATES.includes(stateName);
    const chipText = active && engine.engine ? `${stateText} · ${engineLabel(engine.engine)}` : stateText;

    if (state.online) setChip($("#top-chip"), stateName, chipText);
    setChip($("#engine-chip"), stateName, stateText);

    const facts = $("#engine-facts");
    setFact(facts, "engine", active ? engineLabel(engine.engine) : "nessuno");
    setFact(facts, "model", active ? modelLabel(engine.model_id) : DASH);
    setFact(facts, "uptime", active ? fmtDuration(engine.uptime_s) : DASH);
    setFact(facts, "port", active ? engine.port : DASH);

    const error = typeof engine.error === "string" ? engine.error.trim() : "";
    // the error says how the engine ended (exit code, signal); an OOM kill also in Italian
    const end = asObject(engine.exit);
    const oom = end && end.oom_kill > 0
      ? `Memoria finita: il kernel ha chiuso ${end.oom_kill === 1 ? "un processo" : `${end.oom_kill} processi`} del motore per liberare la RAM.\n` : "";
    $("#engine-error").hidden = !(error && ["failed", "stuck"].includes(stateName));
    $("#engine-error-text").textContent = stateName === "stuck" ? error : oom + error;
    renderLaunchFacts(engine);
    renderCalibration(asObject(status.calibration));
    renderGpuReservation(asObject(status.gpu_reservation));

    renderBuilds(asObject(status.builds) || {}, asArray(status.broken), status.version);
    renderOrigin(status.origin);
    updateStartControls();
    updateModelButtons();
    updateBenchControls();
    noticeEngineTransition(stateName, engine);
  }

  /** The GPU reservation of /api/status (httpd.App.reserve_gpu): a program holds the card and stopped the engine.
   * It shows in a strip under the tabs, so every page tells why the engine is not there: overgear's in the one that tells its work
   * (overgear.js), which is asked for when that hold begins or ends. What can run each model was judged on
   * the machine of the moment it was read, so it is read again when the card is taken (the engine that had it has stopped: while
   * it stops, the memory it gives back is not there yet) and when it is given back. */
  function renderGpuReservation(held) {
    const overgearHolds = Boolean(held) && held.by === "overgear";
    $("#gpu-banner").hidden = !held || overgearHolds;
    $("#gpu-banner-text").textContent = held && !overgearHolds ? `GPU riservata da ${held.by}: ${held.reason}` : "";
    if (state.overgearHolds !== overgearHolds) overgearStrip.refresh();
    state.overgearHolds = overgearHolds;
    const taken = Boolean(held) && !ACTIVE_STATES.includes(engineStatus().state);
    if (state.gpuTaken !== null && state.gpuTaken !== taken) loadModels({ quiet: true });
    state.gpuTaken = taken;
  }

  /** The calibration job of /api/status (firemine/calibrate.py): one line per engine being measured. */
  function renderCalibration(job) {
    const running = Boolean(job) && job.state === "running";
    const box = $("#calibration");
    box.hidden = !job || (!running && state.calibrationSeen !== job.id);
    if (state.calibrationRunning && !running) loadModels({ quiet: true }); // measured speeds now decide
    state.calibrationRunning = running;
    if (!job) return;
    if (running) state.calibrationSeen = job.id;
    const start = automaticStart(findModel(job.model_id) || {});
    const title = running
      ? `${modelLabel(job.model_id)}: misuro ogni motore${job.then_start === false ? "" : `, poi avvio ${start.adopted ? engineLabel(start.engine) : "il più veloce"}`}`
      : job.state === "done" && job.choice
        ? `Misura finita: il più veloce è ${engineLabel(job.choice)}`
        : `Misura interrotta${job.error ? `: ${job.error}` : ""}`;
    $("#calibration-title").textContent = title;
    const lines = asArray(job.engines).map((step) => {
      const speed = isNum(step.decode_tok_s) ? ` · ${fmtTokS(step.decode_tok_s, false)}` : "";
      const error = typeof step.error === "string" && step.error ? ` · ${step.error}` : "";
      return el("li", { text: `${engineLabel(step.engine)}: ${CALIBRATION_STEP_TEXT[step.state] || step.state}${speed}${error}` });
    });
    $("#calibration-steps").replaceChildren(...lines);
  }

  /** The supervisor's argv and log file (firemine/supervisor.py status), for whoever wants details. */
  function renderLaunchFacts(engine) {
    const argv = asArray(engine.argv).map(String);
    $("#engine-argv").hidden = !argv.length;
    const command = argv.map((arg) => (/[\s"']/.test(arg) ? JSON.stringify(arg) : arg)).join(" ");
    if ($("#engine-argv-text").textContent !== command) $("#engine-argv-text").textContent = command;
    const logFile = typeof engine.log_file === "string" ? engine.log_file : "";
    $("#log-file").hidden = !logFile;
    $("#log-file").textContent = logFile ? `Il log completo è salvato in: ${logFile}` : "";
  }

  /** Which engines are there, and which of them lost a part (`broken` of /api/status). When either changes the models are read again, and so are the alarms: a card changes by itself when its engine
   * breaks and when it is mended. */
  function renderBuilds(builds, broken, version) {
    const facts = $("#system-facts");
    const built = (name) => (builds[name] === true ? (broken.includes(name) ? "sì, ma non parte" : "sì") : builds[name] === false ? "no, ancora da compilare" : DASH);
    for (const name of ["strata", "strata-inkling", "strata-q4", "strata-nemochonk", "llama-vulkan", "llama-hip", "llama-next-vulkan", "llama-next-hip", "llama-fm-vulkan", "llama-fm-hip", "comfyui", "sdcpp"]) setFact(facts, `build-${name}`, built(name));
    setFact(facts, "version", version);
    const signature = JSON.stringify([builds, broken]);
    if (state.buildsSignature && signature !== state.buildsSignature) {
      loadModels({ quiet: true });
      overgearStrip.refresh();
    }
    state.buildsSignature = signature;
  }

  /** Where the original project is, as the file NOTICE says it: a link when it is the address of a page. */
  function renderOrigin(address) {
    const link = $("#origin");
    link.textContent = typeof address === "string" && address ? address : DASH;
    if (/^https:\/\//.test(link.textContent)) link.setAttribute("href", link.textContent);
    else link.removeAttribute("href");
  }

  function noticeEngineTransition(stateName, engine) {
    const previous = state.previousEngineState;
    state.previousEngineState = stateName;
    // "unknown" is the placeholder before the first status: what the page finds on load is no news.
    if (!previous || previous === "unknown" || previous === stateName) return;
    if (stateName === "stuck" || previous === "stuck") overgearStrip.refresh(); // its alarm
    if (languageEngineReady()) toast(`${engineLabel(engine.engine)} è pronto: il modello può rispondere.`, "ok");
    if (stateName === "failed") toast("Il motore si è fermato con un errore. Dettagli nel Log.", "bad");
    if (stateName === "stopped" && previous === "stopping") toast("Motore fermato.", "info");
  }

  function selectedStartModel() {
    return findModel($("#start-model").value);
  }

  /** Whether the start button can be used, and the sentence that explains why (not). */
  function startPlan() {
    if (engineStatus().state === "stuck") return { ok: false, hint: lookupCode("error", "card_stuck") };
    if (engineBusy()) {
      return { ok: false, hint: "Per cambiare modello, prima ferma il motore acceso." };
    }
    if (!state.models.length) {
      return { ok: false, hint: state.modelsLoaded ? "Nessun modello registrato: aggiungine uno nella scheda Modelli." : "" };
    }
    const model = selectedStartModel();
    if (!model) return { ok: false, hint: "Scegli un modello." };
    if (model.error) return { ok: false, hint: "Il file di questo modello è cambiato e non è più utilizzabile: vedi Modelli." };
    const decision = asObject(model.decision);
    if (!decision) return { ok: true, hint: "firemine sceglierà il motore all'avvio." };
    const engines = asObject(decision.engines) || {};
    const forced = $("#start-engine").value;
    const start = automaticStart(model);
    if (start.adopted && (!forced || forced === start.engine)) { // its engine named by hand is the same start
      return { ok: !start.error, hint: start.error ? `${adoptedText(start)} (${refusedText(start)})` : adoptedText(start) };
    }
    if (forced) {
      const info = asObject(engines[forced]) || {};
      return info.runnable === true
        ? { ok: true, hint: `Avvierai ${engineLabel(forced)}, scelto da te.` }
        : { ok: false, hint: `${engineLabel(forced)} non può eseguire questo modello adesso: vedi i controlli in Modelli.` };
    }
    const reason = explain("reason", decision.reason).title;
    if (!decision.choice) return { ok: false, hint: `Questo modello non può partire. ${reason}` };
    const chosen = asObject(engines[decision.choice]);
    if (chosen && chosen.runnable === false) {
      return { ok: false, hint: `firemine sceglierebbe ${engineLabel(decision.choice)}, ma non è ancora pronto: vedi gli avvisi in Modelli.` };
    }
    return { ok: true, hint: `firemine userà ${engineLabel(decision.choice)}. ${reason}` };
  }

  /** Whether a model can start was judged on the RAM and the VRAM that were free when /api/models was read, and a program that gives them back tells nobody. So while the
   * form refuses the model chosen in it the models are read again every REFUSAL_POLL_MS, and "Avvia" comes back by itself. Only with the form on screen (each reading draws
   * the model cards again), and not while an engine is on (no other model can start) or the GPU is reserved (renderGpuReservation reads them at its end). */
  function judgeRefusalAgain() {
    const waiting = state.activeTab === "overview" && !engineBusy() && !asObject(state.status.gpu_reservation);
    if (!waiting || !selectedStartModel() || startPlan().ok) return;
    if (performance.now() - state.modelsReadAt >= REFUSAL_POLL_MS) loadModels({ quiet: true });
  }

  function updateStartControls() {
    const engineState = engineStatus().state;
    const busy = engineBusy();
    const plan = startPlan();
    const usable = state.online && Boolean(state.status) && !state.pendingAction; // nothing to act on before a status
    $("#start-btn").disabled = !usable || !plan.ok;
    const stoppable = engineState === "starting" || engineState === "ready" || state.calibrationRunning === true;
    $("#stop-btn").disabled = !usable || !stoppable;
    $("#start-model").disabled = busy || !state.models.length;
    $("#start-engine").disabled = busy || !state.models.length;
    $("#start-hint").textContent = plan.hint;
  }

  function populateStartModels() {
    const select = $("#start-model");
    const previous = select.value || String(firstDefined(engineStatus().model_id, ""));
    const options = state.models.map((model) => {
      const start = automaticStart(model);
      const choice = model.error ? "file non valido" : start.engine ? engineLabel(start.engine) : "non eseguibile";
      return el("option", { value: String(model.id), text: `${model.name || model.id} — ${choice}` });
    });
    if (!options.length) options.push(el("option", { value: "", text: "Nessun modello registrato" }));
    select.replaceChildren(...options);
    const ids = state.models.map((model) => String(model.id));
    const firstRunnable = state.models.find((model) => automaticStart(model).engine && !automaticStart(model).error);
    select.value = ids.includes(previous) ? previous : String(firstRunnable ? firstRunnable.id : ids[0] || "");
    populateStartEngines();
  }

  function populateStartEngines() {
    const select = $("#start-engine");
    const previous = select.value;
    const model = selectedStartModel();
    const decision = asObject(model && model.decision) || {};
    const start = automaticStart(model || {});
    const options = [el("option", { value: "", text: "Automatico (consigliato)" })];
    for (const [name, info] of engineEntries(decision)) {
      // the adopted engine starts with the adopted options, which its row of the matrix does not have
      const ready = start.adopted && name === start.engine ? !start.error : info.runnable === true;
      const suffix = ready ? "" : info.eligible === true ? " — non pronto" : " — non idoneo";
      options.push(el("option", { value: name, text: engineLabel(name) + suffix, disabled: !ready }));
    }
    select.replaceChildren(...options);
    const usable = options.some((option) => option.value === previous && !option.disabled);
    select.value = usable ? previous : "";
    updateStartControls();
  }

  async function startEngine(modelId, engine) {
    state.pendingAction = true;
    updateStartControls();
    try {
      const body = { model_id: modelId };
      if (engine) body.engine = engine;
      const model = findModel(modelId) || {};
      const calibration = asObject((asObject(model.decision) || {}).calibration);
      // an adopted start begins whatever a calibration would measure: there is nothing to measure first
      if (!engine && !automaticStart(model).adopted && calibration && calibration.needed === true) {
        // first start: the launcher measures every engine once and then starts the fastest
        await api("/api/calibrate", { method: "POST", body: { model_id: modelId } });
        toast("Prima volta con questo modello: misuro ogni motore e poi avvio il più veloce. Ci vuole qualche minuto.", "info");
        return true;
      }
      applyStatusResponse(await api("/api/engine/start", { method: "POST", body }));
      toast("Avvio del motore in corso: caricare un modello grande può richiedere qualche minuto.", "info");
      return true;
    } catch (err) {
      toast(errorText(err), "bad");
      return false;
    } finally {
      state.pendingAction = false;
      updateStartControls();
      pollers.live.kick();
    }
  }

  async function stopEngine() {
    state.pendingAction = true;
    updateStartControls();
    try {
      // a person wants the card: the queue of pictures and clips waits until it is resumed (a stop without this, a program's, lets it go on by itself)
      const stopped = await api("/api/engine/stop", { method: "POST", body: { hold_queue: true } });
      applyStatusResponse(stopped);
      if (stopped && stopped.queue_held) toast("Ho fermato il motore e la coda di immagini e video: riparte con «Riprendi» nella pagina Immagini o Video.", "info");
    } catch (err) {
      toast(errorText(err), "bad");
    } finally {
      state.pendingAction = false;
      updateStartControls();
      pollers.live.kick();
    }
  }

  /** The start/stop endpoints answer with a status; accept the full or the engine-only shape. */
  function applyStatusResponse(data) {
    const obj = asObject(data);
    if (!obj) return;
    if (asObject(obj.engine)) state.status = Object.assign({}, state.status, obj);
    else if (typeof obj.state === "string") state.status = Object.assign({}, state.status, { engine: obj });
    else return;
    renderStatus();
  }

  /** GET/POST /api/opencode (firemine/opencode.py): whether opencode lists the registered models, and what
      "Apri opencode qui" needs: the opencode program, a terminal, the folders used before. */
  async function refreshOpencode(write) {
    try {
      const data = asObject(await api("/api/opencode", write ? { method: "POST", body: {} } : undefined)) || {};
      const count = Object.keys(asObject(asObject(data.entry) && data.entry.models) || {}).length;
      const listed = data.installed === true
        ? `opencode elenca ${count} modelli (${data.path}).`
        : "L'elenco dei modelli di opencode non è aggiornato: lo aggiorno quando lo apri.";
      const missing = !data.program
        ? " opencode non è installato: «npm install -g @opencode/cli»."
        : !data.terminal ? " Non trovo un programma terminale: indicane uno in opencode.terminal nella configurazione." : "";
      $("#opencode-state").textContent = listed + missing;
      $("#opencode-open").disabled = Boolean(missing);
      $("#opencode-web").disabled = !data.program;
      const recent = asArray(data.recent).map(String);
      $("#opencode-recent").replaceChildren(...recent.map((folder) => el("option", { value: folder })));
      if (!$("#opencode-folder").value && recent.length) $("#opencode-folder").value = recent[0];
      // the other computers opencode was opened on: the last one fills the form, all of them are offered
      sshRecent = asArray(data.ssh_recent).map(asObject).filter(Boolean);
      $("#ssh-recent").replaceChildren(...Array.from(new Set(sshRecent.map((project) => String(project.target))))
        .map((target) => el("option", { value: target })));
      if (!$("#ssh-target").value && sshRecent.length) fillSsh(sshRecent[0]);
      if (write) toast("Elenco dei modelli scritto: riavvia opencode per vederlo.", "ok");
    } catch (err) {
      if (write) toast(errorText(err), "bad");
    }
  }

  /** The models opencode can be opened on: the ones an engine can run. No choice: pick it inside opencode. */
  function populateOpencodeModels() {
    const select = $("#opencode-model");
    const previous = select.value;
    const runnable = state.models.filter((model) => asObject(model.decision) && model.decision.choice);
    select.replaceChildren(el("option", { value: "", text: "Lo scelgo dentro opencode" }),
      ...runnable.map((model) => el("option", { value: String(model.id), text: model.name || String(model.id) })));
    if (runnable.some((model) => String(model.id) === previous)) select.value = previous;
  }

  /** A folder chooser inside `root`. `load(path)` resolves to {path, parent, home, folders} (the launcher's listing
      of a folder here, or on another computer); `pick(path)` gets the folder chosen. `show` rejects as `load` does. */
  function folderBrowser(root, load, pick) {
    const up = el("button", { class: "btn ghost", type: "button", text: "Su" });
    const home = el("button", { class: "btn ghost", type: "button", text: "Casa" });
    const here = el("code", { class: "folder-path" });
    const list = el("ul", { class: "folder-list", "aria-label": "Cartelle contenute" });
    const choose = el("button", { class: "btn primary", type: "button" }, el("span", { text: "Scegli questa cartella" }));
    root.replaceChildren(el("div", { class: "folder-bar" }, [up, home, here]), list, el("div", { class: "actions" }, choose));
    async function show(path) {
      const data = asObject(await load(path)) || {};
      const current = String(data.path || "");
      here.textContent = current;
      up.disabled = !data.parent;
      up.dataset.path = data.parent || "";
      home.dataset.path = data.home || "";
      const rows = asArray(data.folders).map(String).map((name) => {
        const button = el("button", { type: "button", text: name });
        button.addEventListener("click", () => go(current.endsWith("/") ? current + name : `${current}/${name}`));
        return el("li", null, button);
      });
      list.replaceChildren(...(rows.length ? rows : [el("li", { class: "folder-empty", text: "Nessuna cartella qui dentro." })]));
    }
    const go = (path) => show(path).catch((err) => toast(errorText(err), "bad"));
    up.addEventListener("click", () => go(up.dataset.path));
    home.addEventListener("click", () => go(home.dataset.path));
    choose.addEventListener("click", () => pick(here.textContent));
    return { show, go };
  }

  let localBrowser = null;
  let sshBrowser = null;

  function toggleFolderBrowser(open) {
    $("#opencode-browser").hidden = !open;
    $("#opencode-browse").setAttribute("aria-expanded", String(open));
    if (open) localBrowser.go($("#opencode-folder").value.trim());
  }

  function showSshBrowser(open) {
    $("#ssh-browser").hidden = !open;
    $("#ssh-browse").setAttribute("aria-expanded", String(open));
  }

  /** The other computer's folders (POST /api/opencode/ssh/folders). A folder that is not there falls back to its home. */
  async function loadSshFolders(path) {
    const port = $("#ssh-port").value.trim();
    const ask = (folder) => api("/api/opencode/ssh/folders", { method: "POST", body: {
      target: $("#ssh-target").value.trim(), port: port ? Number(port) : null, path: folder } });
    try {
      return await ask(path || "");
    } catch (err) {
      if (path && err instanceof ApiError && err.code === "not_a_folder") return ask("");
      throw err;
    }
  }

  const sshNotConnected = (err) => err instanceof ApiError && err.code === "ssh_not_connected";

  /** The other computer of the SSH form, or null (said in a toast) when it is not written. */
  function sshComputer() {
    const target = $("#ssh-target").value.trim();
    const port = $("#ssh-port").value.trim();
    if (!target) {
      toast("Scrivi prima il computer (utente@indirizzo).", "warn");
      return null;
    }
    return { target, port: port ? Number(port) : null };
  }

  /** Runs `action`, a request that needs an open login to `computer`. Without one the launcher opens a terminal where
      ssh asks for the password (POST /api/opencode/ssh/login), and `action` is tried again until the login is there. */
  async function withSshLogin(computer, action) {
    try {
      return await action();
    } catch (err) {
      if (!sshNotConnected(err)) throw err;
    }
    await api("/api/opencode/ssh/login", { method: "POST", body: computer });
    toast("Scrivi la password SSH nel terminale che si è aperto.", "info");
    for (let attempt = 0; attempt < 60; attempt += 1) {
      await new Promise((resolve) => window.setTimeout(resolve, 2000));
      try {
        return await action();
      } catch (err) {
        if (!sshNotConnected(err)) throw err;
      }
    }
    throw new ApiError(409, "ssh_not_connected", "");
  }

  function sshErrorText(err) {
    return err instanceof ApiError && err.code === "bad_request"
      ? "Controlla il computer (utente@indirizzo, senza spazi), la porta e la cartella." : errorText(err);
  }

  /** "Sfoglia" for another computer: its folders, once there is a login. */
  async function browseSsh() {
    if (!$("#ssh-browser").hidden) {
      showSshBrowser(false);
      return;
    }
    const computer = sshComputer();
    if (!computer) return;
    const button = $("#ssh-browse");
    button.disabled = true;
    try {
      await withSshLogin(computer, () => sshBrowser.show($("#ssh-path").value.trim()));
      showSshBrowser(true);
    } catch (err) {
      toast(sshErrorText(err), "bad");
    }
    button.disabled = false;
  }

  /** POST /api/opencode/ssh/install: opencode's own installer, run on the other computer after the user says so. */
  async function installOpencodeThere() {
    const computer = sshComputer();
    if (!computer) return;
    if (!window.confirm(`Installare opencode su ${computer.target}? Su quel computer viene scaricato ed eseguito il programma di installazione ufficiale di opencode.`)) return;
    const button = $("#ssh-install");
    button.disabled = true;
    toast("Installazione in corso sull'altro computer: può volerci un minuto.", "info");
    try {
      const done = asObject(await withSshLogin(computer, () => api("/api/opencode/ssh/install", { method: "POST", body: computer }))) || {};
      const last = String(done.output || "").trim().split("\n").pop();
      toast(done.ok === true ? "opencode installato sull'altro computer." : `Installazione non riuscita: ${last}`, done.ok === true ? "ok" : "bad");
    } catch (err) {
      toast(sshErrorText(err), "bad");
    }
    button.disabled = false;
  }

  const REMOTE_HEADING = {
    local: "Interfaccia grafica aperta su questo computer",
    lan: "Link per il telefono (Wi-Fi di casa)",
    public: "Link per il telefono (da qualsiasi rete)",
  };
  const REMOTE_NOTE = {
    local: "Si apre solo da questo computer. Per usarla dal telefono scegli qui sopra «Anche il telefono, ovunque» e premi di nuovo «Apri l'interfaccia grafica».",
    lan: "Sul telefono, collegato allo stesso Wi-Fi: premi «Copia il link» e aprilo sul telefono entro 5 minuti (vale una volta sola). Oppure apri l'indirizzo, scegli «Use password» e incolla la password. Se non si collega, il firewall di questo computer blocca la porta: usa il link pubblico. Chi entra può eseguire comandi su questo computer: ferma l'interfaccia quando hai finito.",
    public: "Sul telefono: premi «Copia il link» e aprilo sul telefono entro 5 minuti (vale una volta sola; l'anteprima di una chat può consumarlo). Oppure apri l'indirizzo, scegli «Use password» e incolla la password. Funziona da qualsiasi rete. Chi entra può eseguire comandi su questo computer: non condividere link e password e ferma l'interfaccia quando hai finito. L'indirizzo cambia a ogni avvio.",
  };

  const REMOTE_LATE = "Il link per il telefono non funziona ancora: oggi la rete ci mette qualche minuto a pubblicarlo. Qui la pagina è già aperta. Tra qualche minuto ricarica questa pagina.";

  /** POST /api/opencode/remote/link: a link that signs a browser in to opencode's page, once, within 5 minutes; for this
      computer with `here`, else for the address the phone uses. */
  async function remoteLink(here) {
    const data = asObject(await api("/api/opencode/remote/link", { method: "POST", body: { here } })) || {};
    if (typeof data.link !== "string") throw new Error("opencode non ha restituito un link");
    return data.link;
  }

  /** opencode's page in a new tab, signed in by a new link. The tab is opened at once, while the click still counts as
      the user's, and pointed at the link after. */
  async function openRemotePage() {
    const tab = window.open("", "_blank");
    try {
      const link = await remoteLink(true);
      if (tab) tab.location.replace(link);
      else toast("Il browser ha bloccato la nuova scheda: consenti i popup di questa pagina.", "warn");
    } catch (err) {
      if (tab) tab.close();
      toast(errorText(err), "bad");
    }
  }

  /** GET /api/opencode/remote: opencode's own server and web page, when the launcher started one. */
  async function refreshRemote() {
    let remote = {};
    try {
      remote = asObject(await api("/api/opencode/remote")) || {};
    } catch (err) {
      return null; // connectivity is reported by the status poll
    }
    const running = remote.running === true;
    $("#opencode-remote").hidden = !running;
    $("#remote-empty").hidden = running;
    $("#opencode-remote-stop").hidden = !running;
    if (running) {
      $("#opencode-remote").dataset.access = remote.access || "";
      if (remote.access && document.activeElement !== $("#opencode-access")) $("#opencode-access").value = remote.access;
      $("#remote-heading").textContent = REMOTE_HEADING[remote.access] || "";
      $("#remote-title").textContent = `Cartella: ${remote.target ? `${remote.target}, ` : ""}${remote.path}`;
      const address = remote.address || remote.local_address;
      $("#remote-address").textContent = address;
      $("#remote-address").href = address;
      $("#remote-password").textContent = remote.password;
      $("#remote-warning").textContent = remote.name_late === true ? REMOTE_LATE : REMOTE_NOTE[remote.access] || "";
    }
    return remote;
  }

  /** POST /api/opencode/remote: opencode's graphical interface on a project, opened in a new tab here. `overSsh`: the
      project of the SSH form, on another computer; else the folder of this one. The tab is opened before the request,
      while the click still counts as the user's, and pointed at the page after. */
  async function openOpencodeWeb(overSsh) {
    const computer = overSsh ? sshComputer() : {};
    if (!computer) return;
    const folder = $(overSsh ? "#ssh-path" : "#opencode-folder").value.trim();
    if (!folder) {
      toast("Scegli prima la cartella del progetto.", "warn");
      if (!overSsh) toggleFolderBrowser(true);
      return;
    }
    const access = $("#opencode-access").value;
    const tab = window.open("", "_blank");
    if (tab && overSsh) {
      tab.document.title = "opencode";
      tab.document.body.textContent = `Collegamento a ${computer.target} in corso. Se si è aperto un terminale, scrivi lì la password SSH.`;
    }
    const button = $(overSsh ? "#ssh-web" : "#opencode-web");
    button.disabled = true;
    try {
      let remote = await refreshRemote();
      const same = remote && remote.running === true && remote.access === access &&
        (remote.target || null) === (computer.target || null) &&
        String(remote.path).replace(/\/+$/, "") === folder.replace(/\/+$/, "");
      if (!same) {
        if (remote && remote.running === true) await api("/api/opencode/remote", { method: "DELETE" });
        if (access === "public") toast("Creo il link pubblico: qualche secondo…", "info");
        const start = () => api("/api/opencode/remote", { method: "POST", body: { path: folder, access, ...computer } });
        remote = asObject(overSsh ? await withSshLogin(computer, start) : await start()) || {};
      }
      if (tab) tab.location.replace(await remoteLink(true));
      else toast("Il browser ha bloccato la nuova scheda: premi l'indirizzo nel riquadro.", "warn");
      if (!overSsh) toggleFolderBrowser(false);
    } catch (err) {
      if (tab) tab.close();
      toast(sshErrorText(err), "bad");
    }
    button.disabled = false;
    await refreshRemote();
    await refreshOpencode(false);
  }

  async function stopOpencodeWeb() {
    try {
      await api("/api/opencode/remote", { method: "DELETE" });
      toast("Interfaccia di opencode fermata.", "ok");
    } catch (err) {
      toast(errorText(err), "bad");
    }
    await refreshRemote();
  }

  let sshRecent = [];

  function fillSsh(project) {
    $("#ssh-target").value = String(project.target || "");
    $("#ssh-port").value = isNum(project.port) ? String(project.port) : "";
    $("#ssh-path").value = String(project.path || "");
  }

  /** POST /api/opencode/ssh: opencode on another computer, over ssh in a terminal window. */
  async function openOpencodeSsh() {
    const target = $("#ssh-target").value.trim();
    const path = $("#ssh-path").value.trim();
    const port = $("#ssh-port").value.trim();
    if (!target || !path) {
      toast("Scrivi il computer (utente@indirizzo) e la cartella del progetto.", "warn");
      return;
    }
    $("#ssh-open").disabled = true;
    try {
      const body = { target, path, port: port ? Number(port) : null, model: $("#opencode-model").value || null };
      const data = asObject(await api("/api/opencode/ssh", { method: "POST", body })) || {};
      toast(`Terminale aperto su ${data.target}: scrivi lì la password SSH.`, "ok");
    } catch (err) {
      toast(err instanceof ApiError && err.code === "bad_request"
        ? "Controlla il computer (utente@indirizzo, senza spazi), la porta e la cartella." : errorText(err), "bad");
    }
    $("#ssh-open").disabled = false;
    await refreshOpencode(false);
  }

  /** POST /api/opencode/open: opencode in a terminal window, in the chosen folder. */
  async function openOpencode() {
    const folder = $("#opencode-folder").value.trim();
    if (!folder) {
      toast("Scegli prima la cartella del progetto.", "warn");
      toggleFolderBrowser(true);
      return;
    }
    $("#opencode-open").disabled = true;
    try {
      const data = asObject(await api("/api/opencode/open", { method: "POST", body: { path: folder, model: $("#opencode-model").value || null } })) || {};
      toast(`opencode aperto in ${data.path} (${data.terminal}).`, "ok");
      toggleFolderBrowser(false);
    } catch (err) {
      toast(errorText(err), "bad");
    }
    await refreshOpencode(false);
  }

  /** POST /api/claude-code/open: Claude Code in a terminal window, in the chosen folder, on the chosen model. */
  async function openClaudeCode() {
    const folder = $("#opencode-folder").value.trim();
    if (!folder) {
      toast("Scegli prima la cartella del progetto.", "warn");
      toggleFolderBrowser(true);
      return;
    }
    $("#claude-code-open").disabled = true;
    try {
      const data = asObject(await api("/api/claude-code/open", { method: "POST", body: { path: folder, model: $("#opencode-model").value || null } })) || {};
      toast(`Claude Code aperto in ${data.path} (${data.terminal}) con ${data.model}.`, "ok");
      toggleFolderBrowser(false);
    } catch (err) {
      toast(errorText(err), "bad");
    }
    $("#claude-code-open").disabled = false;
    await refreshOpencode(false);
  }

  /** GET /api/claude-web: the page with Claude Code in a terminal that the launcher keeps open (claudeterm). */
  async function refreshClaudeWeb() {
    let view = {};
    try {
      view = asObject(await api("/api/claude-web")) || {};
    } catch (err) {
      return;
    }
    if (document.activeElement !== $("#claude-web-access") && view.access) $("#claude-web-access").value = view.access;
    const open = view.running ? (view.address || view.local_address) : null;
    let text;
    if (!view.installed) text = "Claude Code non è installato: «npm install -g @anthropic-ai/claude-code».";
    else if (!view.enabled) text = "Disattivata nelle impostazioni (claude_code.web).";
    else if (!view.password_set) text = "Imposta una password: senza, la pagina si apre solo da questo computer.";
    else if (view.error) text = `Non si apre: ${view.error}`;
    else if (!view.running) text = "Si sta avviando…";
    else if (view.access === "public" && !view.address) text = "Sto creando il link pubblico: di solito pochi secondi, qualche volta alcuni minuti. Compare qui da solo.";
    else if (view.access === "public") text = "Apri questo link dal telefono e scrivi la password. Cambia a ogni avvio del Control Center.";
    else if (view.access === "lan") text = "Aprilo da un dispositivo sul Wi-Fi di casa e scrivi la password.";
    else text = "Si apre solo su questo computer.";
    $("#claude-web-status").textContent = text;
    const link = $("#claude-web-address");
    link.hidden = !open;
    if (open) {
      link.textContent = open;
      link.href = open;
    }
    $("#claude-web-copy").hidden = !(view.running && view.address);
  }

  async function setClaudeWeb(body) {
    $("#claude-web-status").textContent = body.access === "public" ? "Sto creando il link pubblico…" : "Un attimo…";
    try {
      await api("/api/claude-web", { method: "POST", body });
      if (body.password) toast("Password impostata.", "ok");
    } catch (err) {
      toast(errorText(err), "bad");
    }
    await refreshClaudeWeb();
  }

  function initOverview() {
    $("#claude-web-access").addEventListener("change", () => setClaudeWeb({ access: $("#claude-web-access").value }));
    $("#claude-web-password-form").addEventListener("submit", async (event) => {
      event.preventDefault();
      const password = $("#claude-web-password").value;
      if (!password) return;
      await setClaudeWeb({ password });
      $("#claude-web-password").value = "";
    });
    $("#claude-web-copy").addEventListener("click", async () => {
      const text = $("#claude-web-address").href;
      try {
        await navigator.clipboard.writeText(text);
        toast("Link copiato.", "ok");
      } catch (err) {
        toast(text, "ok");
      }
    });
    refreshClaudeWeb();
    window.setInterval(refreshClaudeWeb, 5000);
    $("#opencode-btn").addEventListener("click", () => refreshOpencode(true));
    $("#opencode-form").addEventListener("submit", (event) => {
      event.preventDefault();
      openOpencodeWeb(false);
    });
    $("#opencode-open").addEventListener("click", openOpencode);
    $("#claude-code-open").addEventListener("click", openClaudeCode);
    $("#ssh-form").addEventListener("submit", (event) => {
      event.preventDefault();
      openOpencodeWeb(true);
    });
    $("#ssh-open").addEventListener("click", openOpencodeSsh);
    $("#ssh-install").addEventListener("click", installOpencodeThere);
    $("#ssh-target").addEventListener("change", () => {  // a computer used before brings its folder back
      const known = sshRecent.find((project) => String(project.target) === $("#ssh-target").value.trim());
      if (known) fillSsh(known);
    });
    $("#opencode-remote-stop").addEventListener("click", stopOpencodeWeb);
    const copyFrom = (button, source, done) => $(button).addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText($(source).textContent);
        toast(done, "ok");
      } catch (err) {
        toast("Non riesco a copiare: seleziona il testo a mano.", "warn");
      }
    });
    copyFrom("#remote-copy", "#remote-password", "Password copiata.");
    $("#remote-copy-link").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(await remoteLink(false));
        toast("Link copiato: aprilo entro 5 minuti, vale una volta sola.", "ok");
      } catch (err) {
        toast(err instanceof ApiError ? errorText(err) : "Non riesco a copiare il link: riprova.", "warn");
      }
    });
    $("#remote-address").addEventListener("click", (event) => {
      event.preventDefault();
      openRemotePage();
    });
    refreshRemote();
    window.setInterval(refreshRemote, 10000);
    localBrowser = folderBrowser($("#opencode-browser"),
      (path) => api("/api/folders" + (path ? `?path=${encodeURIComponent(path)}` : "")),
      (path) => {
        $("#opencode-folder").value = path;
        toggleFolderBrowser(false);
      });
    sshBrowser = folderBrowser($("#ssh-browser"), loadSshFolders, (path) => {
      $("#ssh-path").value = path;
      showSshBrowser(false);
    });
    $("#opencode-browse").addEventListener("click", () => toggleFolderBrowser($("#opencode-browser").hidden));
    $("#ssh-browse").addEventListener("click", browseSsh);
    refreshOpencode(false);
    $("#start-model").addEventListener("change", populateStartEngines);
    $("#start-engine").addEventListener("change", updateStartControls);
    $("#start-form").addEventListener("submit", (event) => {
      event.preventDefault();
      const model = selectedStartModel();
      if (model && startPlan().ok) startEngine(model.id, $("#start-engine").value || null);
    });
    $("#stop-btn").addEventListener("click", stopEngine);
  }

  // ------------------------------------------------------------------ hardware

  async function refreshHardware() {
    try {
      state.hardware = asObject(await api("/api/hardware")) || {};
      renderHardware();
    } catch (err) {
      // connectivity is reported by the status poll
    }
  }

  function renderHardware() {
    const hw = state.hardware || {};
    // firemine runs its engines on one GPU: the others (an integrated one, usually) are named, not metered
    const gpus = asArray(hw.gpus).map(asObject).filter(Boolean);
    const used = gpus.filter((gpu) => gpu.index === hw.gpu);
    const others = used.length ? gpus.filter((gpu) => gpu.index !== hw.gpu) : [];
    renderGpus(used.length ? used : gpus);
    const note = $("#gpu-others");
    note.hidden = !others.length;
    note.textContent = others.length
      ? `firemine non usa ${others.length === 1 ? "l'altra scheda video" : "le altre schede video"} di questo computer (${others.map((gpu) => gpu.gfx || gpu.name || "GPU").join(", ")}).`
      : "";
    renderRam(hw);
    const cpu = asObject(hw.cpu) || {};
    const facts = $("#system-facts");
    setFact(facts, "cpu", cpu.model);
    setFact(facts, "threads", cpu.threads);
    setFact(facts, "rocm", hw.rocm_version || "non rilevato");
  }

  const gpuViews = new Map();
  const gpuHistory = new Map();

  function renderGpus(gpus) {
    const list = $("#gpu-list");
    if (!gpus.length) {
      gpuViews.clear();
      list.replaceChildren(el("p", {
        class: "empty",
        text: "Nessuna GPU AMD rilevata. Se la scheda c'è, controlla che il driver amdgpu sia caricato.",
      }));
      return;
    }
    const keys = gpus.map((gpu, index) => String(firstDefined(gpu.pci, gpu.index, index)));
    if (keys.join("|") !== Array.from(gpuViews.keys()).join("|")) {
      gpuViews.clear();
      list.replaceChildren(...keys.map((key) => {
        const view = createGpuView();
        gpuViews.set(key, view);
        return view.root;
      }));
    }
    gpus.forEach((gpu, index) => updateGpuView(gpuViews.get(keys[index]), gpu, keys[index]));
  }

  function createGpuView() {
    const gauges = {
      vram: createGauge("VRAM usata"),
      busy: createGauge("Utilizzo GPU"),
      temp: createGauge("Temperatura"),
      power: createGauge("Consumo"),
    };
    const name = el("span", { text: "GPU" });
    const sub = el("span", { class: "sub" });
    const screen = badge("neutral", "schermo collegato");
    screen.title = "Il desktop usa questa scheda: una parte della VRAM resta al sistema.";
    const sclk = el("b", { text: DASH });
    const mclk = el("b", { text: DASH });
    const spark = createSpark("GPU %", "VRAM %", "Andamento degli ultimi due minuti: utilizzo GPU e VRAM");
    const root = el("div", { class: "gpu-block" }, [
      el("div", { class: "gpu-name" }, [name, sub, screen]),
      el("div", { class: "gauges" }, Object.values(gauges).map((gauge) => gauge.root)),
      el("div", { class: "gpu-extra" }, [
        el("span", {}, ["Frequenza GPU ", sclk]),
        el("span", {}, ["Frequenza memoria ", mclk]),
      ]),
      spark.root,
    ]);
    return { root, name, sub, screen, sclk, mclk, gauges, spark };
  }

  function updateGpuView(view, gpu, key) {
    view.name.textContent = gpu.name || "GPU AMD";
    view.sub.textContent = [gpu.gfx, gpu.pci ? `PCI ${gpu.pci}` : null].filter(Boolean).join(" · ");
    view.screen.hidden = gpu.display_connected !== true;

    const total = gpu.vram_total_mib;
    const used = gpu.vram_used_mib;
    const vramFrac = isNum(total) && total > 0 && isNum(used) ? used / total : null;
    view.gauges.vram.set({
      value: used, max: total, text: fmtGiB(used), unit: "GiB",
      sub: isNum(total) ? `su ${fmtGiB(total)} GiB` : "totale sconosciuto",
      level: levelFor(vramFrac, 0.85, 0.95, false),
      valueText: isNum(used) ? `${fmtGiB(used)} GiB usati su ${fmtGiB(total)} GiB` : "non disponibile",
    });
    view.gauges.busy.set({
      value: gpu.busy_pct, max: 100, text: fmtNum(gpu.busy_pct), unit: "%", sub: "quanto sta lavorando",
      valueText: isNum(gpu.busy_pct) ? `${fmtNum(gpu.busy_pct)} per cento` : "non disponibile",
    });
    view.gauges.temp.set({
      value: gpu.temp_c, max: TEMP_SCALE_C, text: fmtNum(gpu.temp_c), unit: "°C", sub: tempNote(gpu.temp_c),
      level: levelFor(gpu.temp_c, TEMP_WARN_C, TEMP_BAD_C, true),
      valueText: isNum(gpu.temp_c) ? `${fmtNum(gpu.temp_c)} gradi` : "non disponibile",
    });
    const cap = isNum(gpu.power_cap_w) && gpu.power_cap_w > 0 ? gpu.power_cap_w : POWER_SCALE_W;
    view.gauges.power.set({
      value: gpu.power_w, max: cap, text: fmtNum(gpu.power_w), unit: "W",
      sub: isNum(gpu.power_cap_w) ? `limite ${fmtNum(cap)} W` : "potenza elettrica",
      valueText: isNum(gpu.power_w) ? `${fmtNum(gpu.power_w)} watt` : "non disponibile",
    });
    view.sclk.textContent = isNum(gpu.sclk_mhz) ? `${fmtNum(gpu.sclk_mhz)} MHz` : DASH;
    view.mclk.textContent = isNum(gpu.mclk_mhz) ? `${fmtNum(gpu.mclk_mhz)} MHz` : DASH;

    const history = gpuHistory.get(key) || { busy: [], vram: [] };
    gpuHistory.set(key, history);
    pushSample(history.busy, isNum(gpu.busy_pct) ? clamp(gpu.busy_pct, 0, 100) : null);
    pushSample(history.vram, vramFrac === null ? null : clamp(vramFrac * 100, 0, 100));
    view.spark.draw(history);
  }

  function levelFor(value, warn, bad, calmIsOk) {
    if (!isNum(value)) return "";
    if (value >= bad) return "bad";
    if (value >= warn) return "warn";
    return calmIsOk ? "ok" : "";
  }

  function tempNote(celsius) {
    if (!isNum(celsius)) return "sensore non letto";
    if (celsius >= TEMP_BAD_C) return "molto calda";
    if (celsius >= TEMP_WARN_C) return "calda";
    return "nella norma";
  }

  // A 270-degree dial: the circle is rotated by CSS so the gap sits at the bottom.
  const GAUGE_R = 50;
  const GAUGE_CIRC = 2 * Math.PI * GAUGE_R;
  const GAUGE_ARC = GAUGE_CIRC * 0.75;

  function createGauge(label) {
    const dash = `${GAUGE_ARC} ${GAUGE_CIRC}`;
    const dial = svgEl("svg", { viewBox: "0 0 120 120", "aria-hidden": "true", focusable: "false" });
    const arc = svgEl("circle", { class: "gauge-arc", cx: 60, cy: 60, r: GAUGE_R, "stroke-dasharray": dash });
    arc.style.strokeDashoffset = String(GAUGE_ARC);
    arc.style.opacity = "0";
    dial.append(svgEl("circle", { class: "gauge-track", cx: 60, cy: 60, r: GAUGE_R, "stroke-dasharray": dash }), arc);
    const value = el("span", { class: "gauge-value", text: DASH });
    const unit = el("span", { class: "gauge-unit" });
    const sub = el("div", { class: "gauge-sub", text: " " });
    const root = el("div", {
      class: "gauge", role: "meter", "aria-label": label,
      "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": "0",
    }, [
      el("div", { class: "gauge-dial" }, [dial, el("div", { class: "gauge-center" }, [value, unit])]),
      el("div", { class: "gauge-label", text: label }),
      sub,
    ]);

    function set(reading) {
      const known = isNum(reading.value) && isNum(reading.max) && reading.max > 0;
      const frac = known ? clamp(reading.value / reading.max, 0, 1) : 0;
      arc.style.strokeDashoffset = String(GAUGE_ARC * (1 - frac));
      arc.style.opacity = frac > 0.002 ? "1" : "0";
      value.textContent = reading.text;
      unit.textContent = known ? reading.unit : "";
      sub.textContent = reading.sub || " ";
      root.dataset.level = reading.level || "";
      root.setAttribute("aria-valuenow", String(Math.round(frac * 100)));
      root.setAttribute("aria-valuetext", reading.valueText || reading.text);
    }

    return { root, set };
  }

  function pushSample(series, value) {
    series.push(value);
    if (series.length > SPARK_POINTS) series.shift();
  }

  /** Two percentages over the last two minutes: `history.busy` (filled) under `firstLabel`, `history.vram` under `secondLabel`. */
  function createSpark(firstLabel, secondLabel, description) {
    const chart = svgEl("svg", {
      viewBox: `0 0 ${SPARK_POINTS - 1} 100`, preserveAspectRatio: "none", role: "img",
      "aria-label": description,
    });
    const area = svgEl("path", { class: "area-gpu" });
    const busy = svgEl("polyline", { class: "line-gpu" });
    const vram = svgEl("polyline", { class: "line-vram" });
    chart.append(area, vram, busy);
    const legend = el("span", { class: "spark-legend" }, [
      el("span", {}, [el("i", { class: "legend-gpu" }), firstLabel]),
      el("span", {}, [el("i", { class: "legend-vram" }), secondLabel]),
    ]);
    const root = el("div", { class: "spark" }, [
      el("div", { class: "spark-head" }, [el("span", { text: "Ultimi 2 minuti" }), legend]),
      chart,
    ]);

    // Newest sample at the right edge; y = 100 - percent. Missing samples leave gaps.
    function draw(history) {
      const offset = SPARK_POINTS - history.busy.length;
      const toPoints = (series) => series
        .map((value, index) => (value === null ? null : `${offset + index},${(100 - value).toFixed(1)}`))
        .filter(Boolean);
      const busyPoints = toPoints(history.busy);
      busy.setAttribute("points", busyPoints.join(" "));
      vram.setAttribute("points", toPoints(history.vram).join(" "));
      if (!busyPoints.length) {
        area.setAttribute("d", "");
        return;
      }
      const firstX = busyPoints[0].split(",")[0];
      const lastX = busyPoints[busyPoints.length - 1].split(",")[0];
      area.setAttribute("d", `M${firstX},100 ${busyPoints.map((point) => `L${point}`).join(" ")} L${lastX},100 Z`);
    }

    return { root, draw };
  }

  let ramView = null;
  const ramHistory = { busy: [], vram: [] };

  function createRamView() {
    const gauges = {
      used: createGauge("RAM usata"),
      engine: createGauge("Usata dal motore"),
      cache: createGauge("Cache dei file"),
      swap: createGauge("Swap"),
    };
    const spark = createSpark("RAM %", "motore %", "Andamento degli ultimi due minuti: RAM usata e RAM del motore");
    const root = el("div", { class: "gpu-block" }, [
      el("div", { class: "gauges" }, Object.values(gauges).map((gauge) => gauge.root)),
      spark.root,
    ]);
    return { root, gauges, spark };
  }

  /** The RAM card: the same dials as a GPU. "Usata" leaves out the file cache, which the OS gives back on demand. */
  function renderRam(hw) {
    if (!ramView) {
      ramView = createRamView();
      $("#ram-view").replaceChildren(ramView.root);
    }
    const total = hw.ram_total_mib;
    const available = hw.ram_available_mib;
    const used = isNum(total) && isNum(available) ? Math.max(0, total - available) : null;
    const frac = used !== null && total > 0 ? used / total : null;
    const missing = "non disponibile";
    ramView.gauges.used.set({
      value: used, max: total, text: fmtGiB(used), unit: "GiB",
      sub: isNum(total) ? `su ${fmtGiB(total)} GiB` : "totale sconosciuto",
      level: levelFor(frac, 0.85, 0.95, false),
      valueText: used === null ? missing : `${fmtGiB(used)} GiB usati su ${fmtGiB(total)} GiB`,
    });
    const engine = hw.engine_ram_mib;
    ramView.gauges.engine.set({
      value: engine, max: total, text: fmtGiB(engine), unit: "GiB",
      sub: isNum(engine) ? "modello e programma" : "nessun motore acceso",
      valueText: isNum(engine) ? `${fmtGiB(engine)} GiB` : "nessun motore acceso",
    });
    const cache = hw.ram_cached_mib;
    ramView.gauges.cache.set({
      value: cache, max: total, text: fmtGiB(cache), unit: "GiB", sub: "si libera da sola",
      valueText: isNum(cache) ? `${fmtGiB(cache)} GiB` : missing,
    });
    const swapTotal = hw.swap_total_mib;
    const swap = hw.swap_used_mib;
    const swapFrac = isNum(swap) && isNum(swapTotal) && swapTotal > 0 ? swap / swapTotal : null;
    ramView.gauges.swap.set({
      value: swap, max: swapTotal, text: fmtGiB(swap), unit: "GiB",
      sub: isNum(swapTotal) && swapTotal > 0 ? `su ${fmtGiB(swapTotal)} GiB` : "swap non in uso",
      level: levelFor(swapFrac, 0.25, 0.6, false),
      valueText: isNum(swap) ? `${fmtGiB(swap)} GiB usati su ${fmtGiB(swapTotal)} GiB` : missing,
    });
    pushSample(ramHistory.busy, frac === null ? null : clamp(frac * 100, 0, 100));
    pushSample(ramHistory.vram, isNum(engine) && isNum(total) && total > 0 ? clamp((engine / total) * 100, 0, 100) : null);
    ramView.spark.draw(ramHistory);
    const elsewhere = hw.engine_vram_elsewhere_mib;
    const slower = isNum(elsewhere) && elsewhere > VRAM_ELSEWHERE_MIB
      ? ` ${fmtGiB(elsewhere)} GiB della memoria video del modello sono finiti nella RAM, e così va più piano: per riprovare, riavvialo.` : "";
    $("#ram-caption").textContent = (used === null
      ? "Dati sulla RAM non disponibili."
      : `Disponibile per un modello: ${fmtGiB(available)} GiB su ${fmtGiB(total)} GiB.`) + slower;
  }

  // ------------------------------------------------------------------ decision (shared by Modelli and Matrice)

  /** True when the decision names an engine that can start now (or there is no decision to say otherwise). */
  function decisionStartable(decision) {
    if (!decision) return true;
    if (!decision.choice) return false;
    const info = asObject((asObject(decision.engines) || {})[decision.choice]);
    return !(info && info.runnable === false);
  }

  function engineEntries(decision) {
    const engines = asObject(decision && decision.engines) || {};
    const choice = decision && decision.choice;
    return Object.keys(engines)
      .sort((a, b) => Number(b === choice) - Number(a === choice) || engineOrder(a) - engineOrder(b) || a.localeCompare(b))
      .map((name) => [name, asObject(engines[name]) || {}]);
  }

  /** The verdict, then every engine's checks; `collapsed` tucks the per-engine detail into a disclosure. With `start`, the adopted start of the model
   * (automaticStart), the verdict is that one: it is what begins, whatever the matrix chooses. */
  function renderDecision(decision, collapsed, start) {
    if (!asObject(decision)) {
      return el("p", { class: "help", text: "Valutazione dei motori non disponibile per questo modello." });
    }
    const entries = engineEntries(decision);
    const chosen = start ? start.engine : decision.choice;
    const verdict = start ? renderAdoptedVerdict(start) : renderVerdict(decision);
    const grid = el("div", { class: "engine-grid" },
      entries.map(([name, info]) => renderEngineEval(name, info, name === chosen)));
    if (!collapsed) return el("div", { class: "decision" }, [verdict, grid]);
    return el("div", { class: "decision" }, [
      verdict,
      engineSummary(entries),
      el("details", { class: "disclosure" }, [el("summary", { text: "Perché? Controlli, avvisi e stime di ogni motore" }), grid]),
    ]);
  }

  function engineSummary(entries) {
    const items = [];
    for (const [name, info] of entries) {
      const runnable = info.runnable === true;
      const eligible = info.eligible === true;
      const text = runnable ? "pronto" : eligible ? "idoneo, non pronto" : "non idoneo";
      items.push(badge(runnable ? "ok" : eligible ? "warn" : "neutral", `${engineLabel(name)}: ${text}`), speedBadge(info));
    }
    return el("div", { class: "engine-summary" }, items);
  }

  /** Decode speed for a summary line: a measurement wins over the estimate, and both say which they are. */
  function speedBadge(info) {
    const measured = metricStats(asObject(info.measured), "decode");
    if (measured) return badge("measured", `${fmtTokS(measured.median)} · misurato`);
    const estimate = asObject(info.estimate);
    if (info.eligible === true && estimate && isNum(estimate.decode_tok_s)) {
      return badge("estimate", `${fmtTokS(estimate.decode_tok_s, true)} · stima`);
    }
    return null;
  }

  function renderVerdict(decision) {
    const choice = decision.choice;
    const ready = decisionStartable(decision);
    const basis = BASIS_TEXT[decision.basis];
    const reason = explain("reason", decision.reason);

    const line = choice
      ? [el("span", { text: "Motore scelto:" }), el("span", { class: "engine-name", text: engineLabel(choice) }),
        basis ? badge(basis[0], basis[1]) : null,
        ready ? null : badge("warn", "non ancora pronto")]
      : [icon("x"), el("span", { class: "verdict-text", text: "Non eseguibile su questo computer" })];

    return el("div", { class: "verdict", dataset: { tone: !choice ? "bad" : ready ? "ok" : "warn" } }, [
      el("div", { class: "verdict-line" }, line),
      el("p", { class: "verdict-reason", text: reason.title }),
      reason.detail ? el("p", { class: "detail-en", text: reason.detail }) : null,
    ]);
  }

  function renderAdoptedVerdict(start) {
    return el("div", { class: "verdict", dataset: { tone: start.error ? "warn" : "ok" } }, [
      el("div", { class: "verdict-line" }, [
        el("span", { text: "Motore scelto:" }), el("span", { class: "engine-name", text: engineLabel(start.engine) }),
        start.error ? badge("warn", "non pronto") : badge("neutral", "adottato"),
      ]),
      el("p", { class: "verdict-reason", text: adoptedText(start) }),
      start.error ? el("p", { class: start.problem ? "verdict-reason" : "detail-en", text: refusedText(start) }) : null,
      start.problem ? el("div", { class: "model-mend", dataset: { engine: start.engine }, hidden: true }) : null,
    ]);
  }

  function renderEngineEval(name, info, chosen) {
    const eligible = info.eligible === true;
    const runnable = info.runnable === true;
    const description = ENGINE_INFO[String(name).toLowerCase()];
    const warnings = asArray(info.warnings).map(asObject).filter(Boolean);
    const config = asObject(info.config);
    return el("section", {
      class: "engine-eval", dataset: { chosen: String(chosen) }, "aria-label": `Valutazione di ${engineLabel(name)}`,
    }, [
      el("div", { class: "engine-eval-head" }, [
        el("h4", { text: engineLabel(name) }),
        chosen ? badge("chosen", "scelto") : null,
        badge(eligible ? "ok" : "bad", eligible ? "idoneo" : "non idoneo"),
        eligible ? badge(runnable ? "ok" : "warn", runnable ? "pronto" : "non pronto") : null,
      ]),
      description ? el("p", { class: "engine-desc", text: description.desc }) : null,
      eligibilityNote(info),
      ...gateSections(asArray(info.gates).map(asObject).filter(Boolean)),
      warnings.length ? evalSection("Avvisi", checkList("warning", warnings)) : null,
      info.estimate || info.measured ? evalSection("Velocità e memoria", renderNumbers(info)) : null,
      config ? renderConfig(config, name) : null,
    ]);
  }

  /** One sentence for the in-between cases: a known model that does not fit, or fits but is not ready. */
  function eligibilityNote(info) {
    if (info.eligible === true && info.runnable !== true) {
      return callout("warn", "Idoneo ma non pronto",
        "Questo motore può eseguire il modello su questo computer, ma manca ancora qualcosa (di solito la compilazione del motore o la preparazione dei file): leggi gli avvisi.");
    }
    if (info.eligible !== true && info.supported === true) {
      return callout("warn", "Modello conosciuto, memoria insufficiente",
        "Il motore sa leggere questo modello, ma su questo computer non c'è abbastanza memoria: guarda i controlli su VRAM e RAM.");
    }
    return null;
  }

  // matrix.py marks each gate as a fact about the file ("model") or about this machine ("resource").
  function gateSections(gates) {
    if (!gates.length) return [];
    const machine = gates.filter((gate) => gate.kind === "resource");
    const file = gates.filter((gate) => gate.kind !== "resource");
    if (!machine.length) return [evalSection("Controlli", checkList("gate", file))];
    return [
      file.length ? evalSection("Controlli sul file", checkList("gate", file)) : null,
      evalSection("Controlli su questo computer", checkList("gate", machine)),
    ];
  }

  function evalSection(title, content) {
    return el("div", { class: "eval-section" }, [el("p", { class: "eval-section-title", text: title }), content]);
  }

  function checkList(kind, items) {
    return el("ul", { class: "checks" }, items.map((item) => renderCheck(kind, item)));
  }

  function renderCheck(kind, item) {
    const text = explain(kind, item);
    const isGate = kind === "gate";
    const ok = isGate && item.ok === true;
    const hard = isGate && item.hard !== false;
    const iconName = !isGate ? "warn" : ok ? "check" : hard ? "x" : "warn";
    const srText = !isGate ? "Avviso:" : ok ? "Superato:" : "Non superato:";
    let flag = null;
    if (isGate && !ok) flag = hard ? badge("bad", "bloccante") : badge("warn", "da sistemare prima di avviare");
    return el("li", { class: "check", dataset: { ok: String(ok), hard: String(hard), type: kind } }, [
      el("span", { class: "check-icon" }, [icon(iconName)]),
      el("div", { class: "check-body" }, [
        el("div", { class: "check-title" }, [el("span", { class: "sr-only", text: srText }), el("span", { text: text.title }), flag]),
        text.italian ? el("span", { class: "detail-it", text: text.italian }) : null,
        text.detail ? el("span", { class: "detail-en", text: text.detail }) : null,
      ]),
    ]);
  }

  // Bench summaries (firemine/bench.py `distribution`) hold {n, median, p10, p90, ...} per metric,
  // and a Decision's `measured` block carries the same objects. A bare number is accepted too.
  const METRIC_KEYS = { decode: "decode_tok_s", ttft: "ttft_ms", prefill: "prefill_tok_s" };

  function metricStats(record, which) {
    const obj = asObject(record);
    if (!obj) return null;
    for (const source of [obj, asObject(obj.summary)].filter(Boolean)) {
      const value = source[METRIC_KEYS[which]];
      if (isNum(value)) return { median: value, p10: null, p90: null, n: null };
      const dist = asObject(value);
      if (dist && isNum(dist.median)) {
        return { median: dist.median, p10: firstNum(dist.p10), p90: firstNum(dist.p90), n: firstNum(dist.n) };
      }
    }
    return null;
  }

  function rangeText(stats, digits) {
    if (!stats || !isNum(stats.p10) || !isNum(stats.p90)) return "";
    return `p10–p90: ${fmtNum(stats.p10, digits)}–${fmtNum(stats.p90, digits)}`;
  }

  function rangeNote(stats, digits) {
    const text = rangeText(stats, digits);
    return text ? el("p", { class: "nb-note", text }) : null;
  }

  function numberRow(label, value) {
    return el("div", { class: "nb-row" }, [el("span", { text: label }), el("span", { text: value })]);
  }

  function renderNumbers(info) {
    const estimate = asObject(info.estimate);
    const boxes = el("div", { class: "numbers" }, [estimateBox(estimate), measuredBox(asObject(info.measured))]);
    const assumptions = asArray(estimate && estimate.assumptions).filter((item) => typeof item === "string");
    if (!assumptions.length) return boxes;
    return el("div", { class: "eval-numbers" }, [
      boxes,
      el("details", { class: "disclosure" }, [
        el("summary", { text: "Su cosa si basa la stima (in inglese)" }),
        el("ul", { class: "plain-list" }, assumptions.map((text) => el("li", { class: "help mono wrap", text }))),
      ]),
    ]);
  }

  function boxHead(title, badgeNode) {
    return el("div", { class: "nb-head" }, [el("span", { class: "nb-title", text: title }), badgeNode]);
  }

  function fmtGiBValue(value) {
    return isNum(value) ? `${fmtNum(value, 1)} GiB` : DASH;
  }

  function estimateBox(estimate) {
    const head = boxHead("Stima", badge("estimate", "stima"));
    if (!estimate) {
      return el("div", { class: "number-box", dataset: { basis: "estimate" } }, [
        head, el("p", { class: "nb-note", text: "Nessuna stima: serve un modello che questo motore sa leggere." }),
      ]);
    }
    const memory = asObject(estimate.memory) || {};
    return el("div", { class: "number-box", dataset: { basis: "estimate" } }, [
      head,
      numberRow("Generazione", fmtTokS(estimate.decode_tok_s, true)),
      numberRow("Lettura del prompt", fmtTokS(estimate.prefill_tok_s, true)),
      numberRow("VRAM usata", fmtGiBValue(memory.vram_gib)),
      numberRow("RAM usata", fmtGiBValue(memory.ram_gib)),
      residencyRow(asObject(estimate.residency)),
      el("p", { class: "nb-note", text: "Calcolo approssimativo, non una misura." }),
    ]);
  }

  /** Strata only: where the experts are expected to live (fractions of their bytes). */
  function residencyRow(residency) {
    if (!residency) return null;
    const pct = (value) => (isNum(value) ? `${fmtNum(value * 100)}%` : DASH);
    return numberRow("Esperti in VRAM / RAM / disco", `${pct(residency.vram)} / ${pct(residency.ram)} / ${pct(residency.ssd)}`);
  }

  function measuredBox(measured) {
    if (!measured) {
      return el("div", { class: "number-box", dataset: { basis: "none" } }, [
        boxHead("Misura", null),
        el("p", { class: "nb-note", text: "Nessuna misura ancora: accendi questo motore e avvia una prova Rapida nel Benchmark. Con «Automatico» firemine misura da solo i motori la prima volta, se il modello non ha un avvio adottato da overgear." }),
      ]);
    }
    const decode = metricStats(measured, "decode");
    const ttft = metricStats(measured, "ttft");
    return el("div", { class: "number-box", dataset: { basis: "measured" } }, [
      boxHead("Misura", badge("measured", "misurato")),
      numberRow("Generazione", decode ? fmtTokS(decode.median) : DASH),
      rangeNote(decode, 1),
      numberRow("Attesa del primo token", ttft ? `${fmtNum(ttft.median)} ms` : DASH),
      rangeNote(ttft, 0),
      el("p", { class: "nb-note", text: measuredNote(measured) }),
    ]);
  }

  function measuredNote(measured) {
    const when = fmtDate(measured.created_at);
    const suite = SUITE_TEXT[measured.suite] || measured.suite;
    const parts = ["Misurato con un benchmark su questo computer"];
    if (suite) parts.push(`prova ${String(suite).toLowerCase()}`);
    if (when !== DASH) parts.push(when);
    return parts.join(" · ");
  }

  function renderConfig(config, engine) {
    const llama = String(engine).startsWith("llama-");
    const q4 = engine === "strata-q4";
    const nemochonk = engine === "strata-nemochonk";
    const pairs = Object.entries(config)
      .filter(([, value]) => value !== null && value !== undefined)
      .map(([key, value]) => llama && LLAMA_CONFIG_TEXT[key]
        ? [LLAMA_CONFIG_TEXT[key], key === "drafter" ? LLAMA_DRAFTER_TEXT[value] || display(value) : display(value)]
        : q4 && Q4_CONFIG_TEXT[key]
          ? [Q4_CONFIG_TEXT[key], key === "drafter" ? Q4_DRAFTER_TEXT[value] || display(value) : display(value)]
          : nemochonk && NEMOCHONK_CONFIG_TEXT[key]
            ? [NEMOCHONK_CONFIG_TEXT[key], display(value)]
            : [CONFIG_TEXT[key] || key, display(value)]);
    if (!pairs.length) return null;
    return el("details", { class: "disclosure" }, [
      el("summary", { text: "Opzioni di avvio suggerite" }),
      el("p", { class: "help", text: "Calcolate per questo computer: firemine le passa al motore quando lo avvia." }),
      kvList(pairs),
    ]);
  }

  function kvList(pairs) {
    const list = el("dl", { class: "kv-list" });
    for (const [key, value] of pairs) list.append(el("dt", { text: key }), el("dd", { text: value }));
    return list;
  }

  // ------------------------------------------------------------------ models

  async function loadModels(options) {
    const quiet = Boolean(options && options.quiet);
    state.modelsReadAt = performance.now();
    try {
      const data = await api("/api/models");
      state.models = asArray(data && data.models).map(asObject).filter((model) => model && model.id !== undefined);
      state.modelsLoaded = true;
      renderModels();
      renderSpeedTable();
      populateStartModels();
      populateOpencodeModels();
      renderStatus();
      document.dispatchEvent(new CustomEvent("firemine:models"));
    } catch (err) {
      if (!quiet) $("#models-list").replaceChildren(callout("bad", "Non riesco a leggere l'elenco dei modelli", errorText(err)));
    }
  }

  /** Overview: measured decode speed of every model on every engine (the Decision rows of /api/models). */
  function renderSpeedTable() {
    const table = $("#speed-table");
    const head = [el("th", { scope: "col", text: "Modello" }), ...ENGINE_ORDER.map((name) => el("th", { scope: "col", text: engineLabel(name) })),
      el("th", { scope: "col", text: "Contesto" })];
    table.querySelector("thead").replaceChildren(el("tr", null, head));
    const rows = state.models.filter((model) => asObject(model.decision) && !model.media).map((model) => {
      const engines = asObject(model.decision.engines) || {};
      const start = automaticStart(model);
      const cells = ENGINE_ORDER.map((name) => speedCell(asObject(engines[name]), start.engine === name));
      const contextText = isNum(start.context) ? `${fmtNum(start.context)} token` : DASH;
      return el("tr", null, [el("th", { scope: "row", text: modelLabel(model.id) }), ...cells,
        el("td", { class: "num", text: contextText })]);
    });
    const empty = el("tr", null, el("td", { colspan: ENGINE_ORDER.length + 2, text: "Nessun modello registrato." }));
    table.querySelector("tbody").replaceChildren(...(rows.length ? rows : [empty]));
  }

  /** One engine of one model: the measured median, or why there is none. */
  function speedCell(info, chosen) {
    const measured = asObject(info && info.measured);
    const speed = measured && asObject(measured.decode_tok_s) ? measured.decode_tok_s.median : null;
    if (isNum(speed)) return el("td", { class: "num", text: fmtTokS(speed, false), dataset: { chosen: String(chosen) } });
    const failed = asArray(info && info.gates).some((gate) => asObject(gate) && gate.code === "calibration" && gate.ok === false);
    const text = !info || info.eligible !== true ? (failed ? "non partito" : DASH)
      : info.runnable === true ? "da misurare" : "non pronto";
    return el("td", { class: "num", text, dataset: { state: "none" } });
  }

  function renderModels() {
    const list = $("#models-list");
    if (!state.models.length) {
      list.replaceChildren(el("div", { class: "card empty" }, [
        el("p", { text: "Nessun modello registrato." }),
        el("p", { class: "help", text: "Scrivi qui sopra il nome di un modello oppure, se hai già il file, il percorso di un GGUF (il primo pezzo, se è diviso), e premi «Aggiungi»." }),
      ]));
      return;
    }
    list.replaceChildren(...state.models.map(renderModelCard));
    updateModelButtons();
    updateBrainButtons();
    updateMendButtons();
  }

  /** Model cards are rebuilt only on reload; their start buttons follow the engine state here. */
  function updateModelButtons() {
    const busy = engineBusy();
    const stuck = engineStatus().state === "stuck";
    for (const button of $$(".model-start")) {
      const startable = button.dataset.startable === "true";
      button.disabled = busy || state.pendingAction || !startable;
      button.title = stuck ? lookupCode("error", "card_stuck") : busy ? "Ferma prima il motore acceso" : startable ? "Avvia con il motore scelto" : "Nessun motore pronto per questo modello";
    }
  }

  /** The buttons that give overgear a model as its engine: there when the launcher has an address for it, off while another press of overgear's runs. */
  function updateBrainButtons() {
    for (const button of $$(".model-brain")) {
      button.hidden = state.overgearTakes === null;
      button.disabled = !state.overgearTakes;
    }
  }

  /** Under the sentence of an engine that lost a part: the button that mends it, or what its repair says (overgear.js). It is made again only when that changes. */
  function updateMendButtons() {
    const answer = state.overgear || {};
    for (const place of $$(".model-mend")) {
      const mending = window.overgear.repair(answer, place.dataset.engine);
      const sign = JSON.stringify(mending);
      place.hidden = !mending;
      if (place.dataset.sign !== sign) {
        place.dataset.sign = sign;
        const button = mending && mending.button ? el("button", { class: "btn small", type: "button", text: "Sistema adesso" }) : null;
        if (button) button.addEventListener("click", () => mendEngine(place.dataset.engine));
        place.replaceChildren(...[button, mending && mending.says ? el("p", { text: mending.says }) : null, mending && mending.why ? el("p", { class: "og-trouble", text: mending.why }) : null].filter(Boolean));
      }
      const button = $("button", place);
      if (button) button.disabled = Boolean(answer.press && answer.press.running);
    }
  }

  async function mendEngine(engine) {
    const refused = await overgearStrip.mend(engine);
    if (refused) toast(refused, "bad");
  }

  async function makeBrain(model) {
    const name = model.name || String(model.id);
    if (!window.confirm(`Usare «${name}» come motore di overgear?\nPrima overgear lo prova: se non supera la prova resta quello di adesso.`)) return;
    const refused = await overgearStrip.press("brain", { model: model.id });
    toast(refused || `overgear prova «${name}».`, refused ? "bad" : "ok");
  }

  /** Short facts for a registered model or a classify descriptor (both carry these fields). */
  function modelTags(model) {
    const params = asObject(model.params) || {};
    const quant = asObject(model.quant) || {};
    const bytes = firstNum(model.total_bytes, (asObject(model.bytes) || {}).files);
    const experts = firstNum(params.num_experts);
    const media = asObject(model.media);
    return [
      media ? `${media.kind === "video" ? "video" : "immagini"} · ${media.label}` : null,
      model.arch ? String(model.arch) : null,
      quant.label ? String(quant.label) : null,
      isNum(experts) && experts > 0 ? `MoE · ${fmtNum(experts)} esperti` : null,
      bytes !== null ? fmtBytes(bytes) : null,
    ].filter(Boolean);
  }

  function renderModelCard(model) {
    const decision = asObject(model.decision);
    const start = automaticStart(model);
    const startable = start.adopted ? !start.error : decisionStartable(decision);
    const name = model.name || String(model.id);
    const startButton = el("button", {
      class: "btn primary small model-start", type: "button",
      "aria-label": `Avvia ${name}`,
      dataset: { startable: String(!model.error && startable) },
    }, [icon("play"), el("span", { text: "Avvia" })]);
    startButton.addEventListener("click", async () => {
      if (await startEngine(model.id, null)) selectTab("overview");
    });
    const removeButton = el("button", { class: "btn ghost small", type: "button", "aria-label": `Rimuovi ${name}` },
      [icon("trash"), el("span", { text: "Rimuovi" })]);
    removeButton.addEventListener("click", () => removeModel(model));
    const brainButton = model.media ? null : el("button", { class: "btn ghost small model-brain", type: "button", "aria-label": `Usa ${name} come motore di overgear` },
      [el("span", { text: "Usa come motore di overgear" })]);
    if (brainButton) brainButton.addEventListener("click", () => makeBrain(model));

    return el("article", { class: "card model-card", dataset: { modelId: String(model.id) } }, [
      el("div", { class: "model-head" }, [
        el("div", { class: "model-title" }, [el("h3", { text: name }), el("p", { class: "model-path", text: model.path || DASH })]),
        el("div", { class: "model-actions" }, [startButton, brainButton, removeButton]),
      ]),
      el("div", { class: "model-tags" }, modelTags(model).map((tag) => badge("neutral", tag))),
      model.error ? fileProblem(model.error) : renderDecision(decision, true, start.adopted ? start : null),
      renderParams(model.params),
    ]);
  }

  /** registry.py re-reads a file that changed on disk; a model that no longer classifies carries `error`. */
  function fileProblem(error) {
    const text = explain("error", asObject(error) || { message: String(error) });
    return callout("bad", "Il file è cambiato e ora non è più utilizzabile", text.title,
      text.detail ? el("p", { class: "detail-en", text: text.detail }) : null);
  }

  function renderParams(params) {
    const obj = asObject(params);
    if (!obj) return null;
    const pairs = Object.entries(obj)
      .filter(([key, value]) => !HIDDEN_PARAMS.has(key) && value !== null && value !== undefined)
      .map(([key, value]) => [PARAM_TEXT[key] ? `${PARAM_TEXT[key]} (${key})` : key, display(value)]);
    if (!pairs.length) return null;
    return el("details", { class: "disclosure" }, [el("summary", { text: "Dettagli tecnici del file" }), kvList(pairs)]);
  }

  async function removeModel(model) {
    const name = model.name || String(model.id);
    if (!window.confirm(`Rimuovere «${name}» dall'elenco?\nIl file sul disco NON viene cancellato.`)) return;
    try {
      await api(`/api/models/${encodeURIComponent(model.id)}`, { method: "DELETE" });
      toast(`«${name}» rimosso dall'elenco.`, "ok");
    } catch (err) {
      toast(errorText(err), "bad");
    }
    await loadModels();
  }

  function addPath() {
    return $("#add-path").value.trim();
  }

  function setAddBusy(busy) {
    $("#add-btn").disabled = busy;
    $("#classify-btn").disabled = busy;
  }

  function rejectionCallout(err, path) {
    const text = err instanceof ApiError ? explain("error", { code: err.code, message: err.message }) : { title: errorText(err), detail: "" };
    const extra = el("div", {}, [
      text.detail ? el("p", { class: "detail-en", text: text.detail }) : null,
      el("p", { class: "model-path", text: path }),
    ]);
    return callout("bad", "Questo file non può essere usato", text.title, extra);
  }

  async function onAddSubmit(event) {
    event.preventDefault();
    const path = addPath();
    const result = $("#add-result");
    if (!path) {
      result.replaceChildren(callout("warn", null, "Scrivi prima il percorso del modello."));
      $("#add-path").focus();
      return;
    }
    setAddBusy(true);
    result.replaceChildren(el("p", { class: "help", text: "Controllo il file…" }));
    try {
      const data = await api("/api/models", { method: "POST", body: { path } });
      const model = asObject(data && data.model) || {};
      result.replaceChildren(callout("ok", "Modello aggiunto", `«${model.name || model.id || path}» è ora nell'elenco qui sotto.`));
      $("#add-path").value = "";
      await loadModels();
    } catch (err) {
      result.replaceChildren(rejectionCallout(err, path));
    } finally {
      setAddBusy(false);
    }
  }

  async function onClassify() {
    const path = addPath();
    const result = $("#add-result");
    if (!path) {
      result.replaceChildren(callout("warn", null, "Scrivi prima il percorso del modello."));
      $("#add-path").focus();
      return;
    }
    setAddBusy(true);
    result.replaceChildren(el("p", { class: "help", text: "Analizzo il file…" }));
    try {
      const data = asObject(await api("/api/classify", { method: "POST", body: { path } })) || {};
      result.replaceChildren(renderClassification(asObject(data.descriptor) || {}, asObject(data.decision), path));
    } catch (err) {
      result.replaceChildren(rejectionCallout(err, path));
    } finally {
      setAddBusy(false);
    }
  }

  function renderClassification(descriptor, decision, path) {
    return el("div", { class: "card model-card preview" }, [
      el("div", { class: "model-head" }, [
        el("div", { class: "model-title" }, [
          el("p", { class: "eval-section-title", text: "Anteprima: non ancora aggiunto" }),
          el("h3", { text: String(descriptor.name || path) }),
          el("p", { class: "model-path", text: descriptor.path || path }),
        ]),
      ]),
      el("div", { class: "model-tags" }, modelTags(descriptor).map((tag) => badge("neutral", tag))),
      renderDecision(decision),
      renderParams(descriptor.params),
    ]);
  }

  function initModels() {
    $("#add-form").addEventListener("submit", onAddSubmit);
    $("#classify-btn").addEventListener("click", onClassify);
    $("#models-refresh").addEventListener("click", () => loadModels());
  }

  // ------------------------------------------------------------------ matrix

  async function loadMatrix() {
    try {
      const pending = state.modelsLoaded ? null : loadModels({ quiet: true });
      const data = await api("/api/matrix");
      await pending;
      state.matrix = asObject(data) || {};
      renderMatrix();
    } catch (err) {
      $("#matrix-detail").replaceChildren(callout("bad", "Non riesco a calcolare la matrice", errorText(err)));
    }
  }

  function matrixRows() {
    return asArray(state.matrix && state.matrix.rows).map(asObject).filter(Boolean);
  }

  function renderMatrix() {
    const rows = matrixRows();
    renderMatrixHardware(asObject(state.matrix && state.matrix.hardware));
    const engineNames = new Set(ENGINE_ORDER);
    for (const row of rows) for (const name of Object.keys(asObject(row.engines) || {})) engineNames.add(name);
    const engines = Array.from(engineNames).sort((a, b) => engineOrder(a) - engineOrder(b) || a.localeCompare(b));

    const head = el("tr", {}, [
      el("th", { scope: "col", text: "Modello" }),
      ...engines.map((name) => el("th", { scope: "col", text: engineLabel(name) })),
      el("th", { scope: "col", text: "Scelta" }),
    ]);
    $("#matrix-table thead").replaceChildren(head);

    const ids = rows.map((row) => String(row.model_id));
    if (!ids.includes(String(state.selectedMatrixId))) state.selectedMatrixId = ids[0] || null;

    const body = rows.length
      ? rows.map((row) => matrixRow(row, engines))
      : [el("tr", {}, el("td", { colspan: String(engines.length + 2), class: "empty", text: "Nessun modello registrato: aggiungine uno nella scheda Modelli." }))];
    $("#matrix-table tbody").replaceChildren(...body);
    renderMatrixDetail();
    renderConstants(asArray(state.matrix && state.matrix.constants));
  }

  // matrix.py constants_table(): every number the estimate uses, its unit and where it comes from.
  function renderConstants(rows) {
    const target = $("#matrix-constants");
    const items = rows.map(asObject).filter((row) => row && row.name);
    const wasOpen = Boolean($("details", target) && $("details", target).open);
    if (!items.length) {
      target.replaceChildren();
      return;
    }
    const head = el("tr", {}, ["Costante", "Valore", "Unità", "Da dove viene (in inglese)"]
      .map((text) => el("th", { scope: "col", text })));
    const body = items.map((row) => el("tr", {}, [
      el("td", { class: "mono", text: row.name }),
      el("td", { class: "num", text: display(row.value) }),
      el("td", { text: display(row.unit) }),
      el("td", { class: "wrap", text: display(row.basis) }),
    ]));
    target.replaceChildren(el("details", { class: "card explain", open: wasOpen }, [
      el("summary", { text: "Come viene calcolata la stima" }),
      el("p", { text: "La stima divide i byte da leggere per ogni token per la velocità della memoria in cui si trovano, corretta da un fattore di efficienza. I valori segnati «assumed» sono ipotesi, non misure: una prova Rapida su questo computer li sostituisce." }),
      el("div", { class: "table-wrap" }, el("table", { class: "data-table" }, [el("thead", {}, head), el("tbody", {}, body)])),
    ]));
  }

  function renderMatrixHardware(hw) {
    const target = $("#matrix-hw");
    if (!hw) {
      target.textContent = "";
      return;
    }
    const gpu = asObject(asArray(hw.gpus)[0]) || {};
    const parts = [
      gpu.name ? String(gpu.name) : null,
      isNum(gpu.vram_total_mib) ? `${fmtGiB(gpu.vram_total_mib)} GiB di VRAM` : null,
      isNum(hw.ram_total_mib) ? `${fmtGiB(hw.ram_total_mib)} GiB di RAM` : null,
    ].filter(Boolean);
    target.textContent = parts.length ? `Valutata per questo computer: ${parts.join(" · ")}.` : "";
  }

  function matrixRow(row, engines) {
    const id = String(row.model_id);
    const selected = id === String(state.selectedMatrixId);
    const model = findModel(row.model_id);
    const select = el("button", { class: "row-select", type: "button", "aria-pressed": String(selected) }, [
      el("span", { text: modelLabel(row.model_id) }),
      model && model.arch ? el("span", { class: "row-sub", text: String(model.arch) }) : null,
    ]);
    select.addEventListener("click", () => selectMatrixRow(id));
    const cells = engines.map((name) => matrixCell(asObject((asObject(row.engines) || {})[name]), name === row.choice));
    const choice = row.choice
      ? el("td", {}, [badge("chosen", engineLabel(row.choice)), BASIS_TEXT[row.basis] ? el("div", { class: "cell-perf" }, badge(...BASIS_TEXT[row.basis])) : null])
      : el("td", {}, badge("bad", "nessuno"));
    const tr = el("tr", { dataset: { selected: String(selected), modelId: id } }, [el("th", { scope: "row" }, select), ...cells, choice]);
    tr.addEventListener("click", (event) => {
      if (!event.target.closest("button")) selectMatrixRow(id);
    });
    return tr;
  }

  function matrixCell(info, chosen) {
    if (!info) return el("td", {}, el("span", { class: "muted", text: DASH }));
    const cellState = info.runnable === true ? "runnable" : info.eligible === true ? "eligible" : "no";
    const label = { runnable: "Pronto", eligible: "Idoneo, non pronto", no: "Non idoneo" }[cellState];
    const lines = [el("div", { class: "cell-line" }, [el("span", { class: "cell-state", dataset: { state: cellState } }), el("span", { text: label })])];

    const measured = metricStats(asObject(info.measured), "decode");
    const estimate = asObject(info.estimate);
    if (measured) {
      lines.push(el("div", { class: "cell-perf" }, [el("span", { text: fmtTokS(measured.median) }), badge("measured", "misurato")]));
    } else if (estimate && isNum(estimate.decode_tok_s)) {
      lines.push(el("div", { class: "cell-perf" }, [el("span", { text: fmtTokS(estimate.decode_tok_s, true) }), badge("estimate", "stima")]));
    }
    if (cellState === "no") {
      const failed = asArray(info.gates).map(asObject).find((gate) => gate && gate.ok === false);
      if (failed) lines.push(el("div", { class: "cell-perf" }, `✗ ${explain("gate", failed).title}`));
    }
    return el("td", { dataset: { chosen: String(chosen) } }, el("div", { class: "cell" }, lines));
  }

  function selectMatrixRow(id) {
    state.selectedMatrixId = id;
    for (const tr of $$("#matrix-table tbody tr")) {
      const on = tr.dataset.modelId === id;
      tr.dataset.selected = String(on);
      const button = $(".row-select", tr);
      if (button) button.setAttribute("aria-pressed", String(on));
    }
    renderMatrixDetail();
  }

  function renderMatrixDetail() {
    const target = $("#matrix-detail");
    const row = matrixRows().find((item) => String(item.model_id) === String(state.selectedMatrixId));
    if (!row) {
      target.replaceChildren();
      return;
    }
    const start = automaticStart(findModel(row.model_id) || {});
    target.replaceChildren(el("article", { class: "card" }, [
      el("h3", { text: `Perché questa scelta per «${modelLabel(row.model_id)}»` }),
      start.adopted ? callout("info", null, `firemine avvia questo modello su ${engineLabel(start.engine)}, l'avvio adottato da overgear. Qui sotto c'è la scelta che la matrice fa da sola.`) : null,
      renderDecision(row),
    ]));
  }

  function initMatrix() {
    $("#matrix-refresh").addEventListener("click", loadMatrix);
  }

  // ------------------------------------------------------------------ benchmark

  const bench = { job: null };

  const JOB_STATES = { running: "running", queued: "running", done: "done", finished: "done", failed: "failed", error: "failed" };

  /** {job: {...}|null} from GET /api/bench/job and POST /api/bench (firemine/bench.py BenchRunner). */
  function normalizeJob(data) {
    const root = asObject(data);
    const job = root && ("job" in root ? asObject(root.job) : root);
    if (!job) return null;
    const raw = String(firstDefined(job.state, job.status) || "").toLowerCase();
    const progress = asObject(job.progress) || {};
    const done = firstNum(progress.done);
    const total = firstNum(progress.total);
    const error = asObject(job.error);
    return {
      state: JOB_STATES[raw] || (raw ? "other" : "idle"),
      rawState: raw,
      pct: done !== null && total ? clamp((done / total) * 100, 0, 100) : null,
      message: jobStep(progress.workload, done, total),
      error: error ? firstDefined(error.message, error.code) : firstDefined(job.error),
    };
  }

  function jobStep(workload, done, total) {
    if (!workload) return null;
    const step = done !== null && total ? `passo ${done} di ${total} · ` : "";
    return workload === "warm-up"
      ? `${step}riscaldamento: le prime richieste non vengono contate`
      : `${step}prova ${workload}`;
  }

  async function refreshBenchJob() {
    try {
      const job = normalizeJob(await api("/api/bench/job"));
      const finished = bench.job && bench.job.state === "running" && job && job.state !== "running";
      bench.job = job;
      renderBenchJob();
      if (finished) onBenchFinished(job);
    } catch (err) {
      if (err instanceof ApiError && err.status === 404) {
        bench.job = null;
        renderBenchJob();
      }
    }
  }

  function onBenchFinished(job) {
    if (job.state === "done") toast("Benchmark completato: i risultati sono nella tabella.", "ok");
    else toast("Il benchmark non è andato a buon fine.", "bad");
    loadBench();
    loadModels({ quiet: true });
  }

  function benchRunning() {
    return Boolean(bench.job && bench.job.state === "running");
  }

  function renderBenchJob() {
    const job = bench.job;
    const box = $("#bench-job");
    box.hidden = !job || job.state === "idle";
    if (job && job.state !== "idle") {
      const labels = { running: "Benchmark in corso…", done: "Ultimo benchmark completato", failed: "Ultimo benchmark non riuscito" };
      $("#bench-job-label").textContent = labels[job.state] || `Stato: ${job.rawState}`;
      const progress = $("#bench-progress");
      const pct = job.state === "done" ? 100 : job.pct;
      if (pct === null) progress.removeAttribute("value");
      else progress.value = pct;
      $("#bench-job-pct").textContent = pct === null ? "" : `${fmtNum(pct)}%`;
      const message = job.state === "failed" && job.error ? job.error : job.message;
      $("#bench-job-msg").textContent = message ? String(message) : "";
    }
    updateBenchControls();
  }

  function updateBenchControls() {
    const ready = languageEngineReady();
    const running = benchRunning();
    $("#bench-start").disabled = !ready || running;
    let hint = "La prova usa il motore acceso e il suo modello.";
    if (running) hint = "Attendi la fine della prova in corso.";
    else if (pictureEngineOn()) hint = `${engineLabel(engineStatus().engine)} crea immagini e video e non si misura qui: accendi un modello di linguaggio dalla Panoramica.`;
    else if (!ready) hint = "Accendi prima un motore dalla Panoramica: il benchmark misura quello attivo.";
    $("#bench-hint").textContent = hint;
  }

  async function startBench(event) {
    event.preventDefault();
    if ($("#bench-start").disabled) return;
    const suite = ($("input[name=suite]:checked") || {}).value || "quick";
    $("#bench-start").disabled = true;
    try {
      const data = asObject(await api("/api/bench", { method: "POST", body: { suite } }));
      bench.job = normalizeJob(data) || { state: "running", pct: null, message: null, rawState: "running" };
      if (bench.job.state === "idle" || bench.job.state === "other") bench.job.state = "running";
      renderBenchJob();
      toast("Benchmark avviato. Non usare il modello finché non finisce, per non falsare le misure.", "info");
    } catch (err) {
      toast(errorText(err), "bad");
    } finally {
      updateBenchControls();
      pollers.bench.kick();
    }
  }

  async function loadBench() {
    try {
      const data = await api("/api/bench");
      renderBenchRecords(asArray(data && data.records).map(asObject).filter(Boolean));
    } catch (err) {
      $("#bench-table tbody").replaceChildren();
      $("#bench-empty").hidden = false;
      $("#bench-empty").textContent = `Non riesco a leggere i risultati: ${errorText(err)}`;
    }
  }

  function recordTime(record) {
    const date = toDate(firstDefined(record.created_at, record.finished_at));
    return date ? date.getTime() : 0;
  }

  function hardwareText(record) {
    const hw = asObject(record.hardware);
    if (hw) {
      const gpu = asObject(asArray(hw.gpus)[0]);
      return gpu ? [gpu.name, gpu.gfx].filter(Boolean).join(" · ") || "GPU AMD" : "nessuna GPU AMD rilevata";
    }
    if (typeof record.hardware_key !== "string") return DASH;
    // matrix.hardware_key: "name|gfx|VRAM MiB|RAM GiB"; unknown parts read "None"
    return record.hardware_key.split("|").filter((part) => !/^None\b/.test(part)).join(" · ") || DASH;
  }

  // Strata is built from this repository, so its version is the firemine commit (httpd.py toolchain).
  function engineCommit(record) {
    const toolchain = asObject(record.toolchain) || {};
    const engine = String(record.engine || "").toLowerCase();
    const commit = firstDefined(record.engine_commit, engine === "strata" ? toolchain.firemine_commit : null);
    if (!commit) return DASH;
    const text = String(commit);
    return /^[0-9a-f]{13,}$/i.test(text) ? text.slice(0, 10) : text;
  }

  function metricCell(stats, digits) {
    if (!stats) return el("td", { class: "num", text: DASH });
    return el("td", { class: "num" }, el("div", { class: "metric" }, [
      el("b", { text: fmtNum(stats.median, digits) }),
      rangeText(stats, digits) ? el("span", { text: rangeText(stats, digits) }) : null,
    ]));
  }

  function suiteCell(record) {
    const summary = asObject(record.summary) || {};
    const problems = asArray(record.exceptions).filter((item) => typeof item === "string");
    const failed = problems.length === 1 ? "1 richiesta fallita" : `${problems.length} richieste fallite`;
    const warning = problems.length ? badge("warn", failed) : null;
    if (warning) warning.title = problems.slice(0, 5).join("\n");
    return el("td", {}, el("div", { class: "metric" }, [
      el("b", { text: SUITE_TEXT[record.suite] || display(record.suite) }),
      summary.workload ? el("span", { text: String(summary.workload) }) : null,
      warning,
    ]));
  }

  function renderBenchRecords(records) {
    const sorted = records.slice().sort((a, b) => recordTime(b) - recordTime(a));
    const rows = sorted.map((record) => el("tr", {}, [
      el("td", { text: fmtDate(firstDefined(record.created_at, record.finished_at)) }),
      el("td", { class: "wrap", text: modelLabel(firstDefined(record.model_id, record.served_model)) }),
      el("td", { text: engineLabel(record.engine) }),
      suiteCell(record),
      metricCell(metricStats(record, "decode"), 1),
      metricCell(metricStats(record, "ttft"), 0),
      el("td", { class: "wrap", text: hardwareText(record) }),
      el("td", { class: "mono", text: engineCommit(record) }),
    ]));
    $("#bench-table tbody").replaceChildren(...rows);
    $("#bench-empty").hidden = rows.length > 0;
    $("#bench-empty").textContent = "Ancora nessun risultato. Accendi un motore e avvia una prova.";
  }

  function initBench() {
    $("#bench-form").addEventListener("submit", startBench);
    $("#bench-refresh").addEventListener("click", () => {
      loadBench();
      pollers.bench.kick();
    });
  }

  // ------------------------------------------------------------------ log

  const logState = { lines: [], signature: "" };

  async function refreshLogs() {
    const tail = Number.parseInt($("#log-tail").value, 10) || 500;
    try {
      const data = await api(`/api/engine/logs?tail=${tail}`);
      const lines = asArray(data && data.lines).map((line) => (typeof line === "string" ? line : JSON.stringify(line)));
      const signature = `${lines.length}|${lines[0] || ""}|${lines[lines.length - 1] || ""}`;
      if (signature !== logState.signature) {
        logState.lines = lines;
        logState.signature = signature;
        renderLogs();
      }
      $("#log-meta").textContent = `${fmtNum(lines.length)} righe · aggiornato alle ${timeFormat.format(new Date())}`;
    } catch (err) {
      $("#log-meta").textContent = `Non riesco a leggere il log: ${errorText(err)}`;
    }
  }

  function logLineClass(line) {
    if (/\b(error|fatal|failed|failure|panic|traceback|exception|errore)\b/i.test(line)) return "log-line err";
    if (/\bwarn(ing)?\b|\battenzione\b/i.test(line)) return "log-line warn";
    return "log-line";
  }

  function renderLogs() {
    const view = $("#log-view");
    const stick = nearBottom(view, 40);
    const filter = $("#log-filter").value.trim().toLowerCase();
    const lines = filter ? logState.lines.filter((line) => line.toLowerCase().includes(filter)) : logState.lines;
    if (!lines.length) {
      const text = logState.lines.length ? "Nessuna riga contiene il testo del filtro." : "Ancora nessun messaggio: il log si riempie quando avvii un motore.";
      view.replaceChildren(el("p", { class: "log-empty", text }));
      return;
    }
    const fragment = document.createDocumentFragment();
    for (const line of lines) fragment.append(el("div", { class: logLineClass(line), text: line }));
    view.replaceChildren(fragment);
    if (stick) view.scrollTop = view.scrollHeight;
  }

  function initLog() {
    $("#log-auto").addEventListener("change", () => pollers.log.kick());
    $("#log-tail").addEventListener("change", () => {
      logState.signature = "";
      refreshLogs();
    });
    $("#log-filter").addEventListener("input", renderLogs);
    $("#log-refresh").addEventListener("click", refreshLogs);
  }

  // ------------------------------------------------------------------ shared with media.js

  // The Immagini and Video pages (media.js) use the same helpers and state; they listen to the events
  // firemine:tab (a tab is shown), firemine:models (the models were read) and firemine:status (the status was read).
  window.firemine = {
    api, ApiError, el, icon, callout, badge, toast, errorText, fmtNum, fmtBytes, fmtDuration, fmtDate,
    asObject, asArray, isNum, makePoller, readStorage, writeStorage, authHeaders, selectTab, loadModels, reducedMotion,
    engineLabel, modelLabel, explain, state, DASH, REFUSAL_POLL_MS,
  };

  // ------------------------------------------------------------------ start

  function init() {
    pollers.live = makePoller(() => Promise.all([refreshStatus(), refreshHardware()]), POLL_MS);
    pollers.log = makePoller(refreshLogs, LOG_POLL_MS, () => state.activeTab === "log" && $("#log-auto").checked);
    pollers.bench = makePoller(refreshBenchJob, BENCH_POLL_MS, () => state.activeTab === "bench" || benchRunning());

    overgearStrip = window.overgear.mount({
      call: (method, path, body) => api(path, { method, body }),
      strip: $("#og-strip"),
      night: $("#og-night"),
      box: $("#og-box"),
      seen: (answer) => {
        state.overgearTakes = answer.upgrades ? !(answer.press && answer.press.running) : null;
        state.overgear = answer;
        updateBrainButtons();
        updateMendButtons();
      },
    });

    initTheme();
    initApiKey();
    trackHeights();
    initOverview();
    initModels();
    initMatrix();
    initBench();
    initLog();
    initTabs();

    updateStartControls();
    updateBenchControls();
    for (const poller of Object.values(pollers)) poller.start();
    loadModels({ quiet: true });
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) for (const poller of Object.values(pollers)) poller.kick();
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
