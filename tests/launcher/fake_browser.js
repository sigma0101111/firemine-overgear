/* A small browser for test_gui_pages.py, started under node by fake_browser.py: enough of the DOM, the timers, fetch and WebSocket to run the pages of
 * firemine/gui with their own HTML and scripts. There is no layout (every size is 0 until a test gives it another, and says so with `resized`) and no CSS,
 * only the parts the pages use exist, and the clock moves when a test moves it.
 *
 * stdin, JSON: `tree`, the page's HTML as fake_browser.py parsed it ([tag, attributes, children], a string for text); `scripts`, [{name, code}]; `api`, the
 * launcher's answers (see `fetch` and `WebSocket` below); `steps`, the test's JavaScript, the body of an async function that runs in the page with the names
 * of `tools`; `given`, values for it.
 * stdout, JSON: {result}, what that function returned, or {error}, the stack of what the page or the steps threw.
 */
"use strict";

const fs = require("node:fs");
const vm = require("node:vm");

const input = JSON.parse(fs.readFileSync(0, "utf8"));

function finish(output) {
  fs.writeSync(1, JSON.stringify(output));
  process.exit(0);
}
const fail = (error) => finish({ error: String((error && error.stack) || error) });
process.on("uncaughtException", fail);
process.on("unhandledRejection", fail);

// ---------------------------------------------------------------- time

const clock = { now: 0, next: 1, timers: new Map() };

function setTimer(run, wait, every) {
  const id = clock.next;
  clock.next += 1;
  clock.timers.set(id, { id, run, at: clock.now + (Number(wait) || 0), every });
  return id;
}

/** Lets what was set in motion (answers, promises) come to rest, without moving the page's clock. */
async function settle() {
  for (let turn = 0; turn < 25; turn += 1) await new Promise((resolve) => { setImmediate(resolve); });
}

/** Moves the page's clock on by `ms`: the timers that fall due run in order, each once the one before it has settled. */
async function advance(ms) {
  const end = clock.now + ms;
  for (;;) {
    await settle();
    const due = [...clock.timers.values()].filter((timer) => timer.at <= end).sort((a, b) => a.at - b.at || a.id - b.id)[0];
    if (!due) break;
    clock.now = Math.max(clock.now, due.at);
    if (due.every) due.at += due.every;
    else clock.timers.delete(due.id);
    due.run();
  }
  clock.now = end;
}

// ---------------------------------------------------------------- events

class Event {
  constructor(type, init = {}) {
    Object.assign(this, { type, bubbles: Boolean(init.bubbles), detail: init.detail, key: init.key, defaultPrevented: false, stopped: false });
  }
  preventDefault() { this.defaultPrevented = true; }
  stopPropagation() { this.stopped = true; }
}

class Target {
  constructor() { this.listeners = {}; }
  addEventListener(type, listener) { (this.listeners[type] = this.listeners[type] || []).push(listener); }
  removeEventListener(type, listener) { this.listeners[type] = (this.listeners[type] || []).filter((other) => other !== listener); }

  /** False when a listener prevented the default. What a listener throws is thrown here: a page error fails the test. */
  dispatchEvent(event) {
    event.target = this;
    for (let at = this; at && !event.stopped; at = event.bubbles ? at.parentNode || (at === document ? window : null) : null) {
      event.currentTarget = at;
      for (const listener of [...(at.listeners[event.type] || [])]) listener.call(at, event);
    }
    return !event.defaultPrevented;
  }
}

// ---------------------------------------------------------------- selectors: tag, #id, .class, [attribute], [attribute=value], :checked, descendants, lists

const PART = /[#.][\w-]+|\[[^\]]*\]|:checked/g;
const COMPOUND = new RegExp(`^([a-z][\\w-]*)?((?:${PART.source})*)$`, "i");
const compiled = new Map();

function compound(text) {
  const parts = COMPOUND.exec(text);
  if (!parts) throw new Error(`fake_browser.js does not read the selector "${text}"`);
  const tests = (parts[2].match(PART) || []).map((part) => {
    if (part[0] === "#") return (node) => node.id === part.slice(1);
    if (part[0] === ".") return (node) => node.classList.contains(part.slice(1));
    if (part[0] === ":") return (node) => (node.localName === "option" ? node.closest("select").chosen === node : node.checked);
    const [, name, value] = /^\[([\w-]+)(?:="?([^"]*)"?)?\]$/.exec(part);
    return (node) => node.hasAttribute(name) && (value === undefined || node.getAttribute(name) === value);
  });
  if (parts[1]) tests.unshift((node) => node.localName === parts[1].toLowerCase());
  return (node) => tests.every((test) => test(node));
}

function matches(node, selector) {
  if (!compiled.has(selector)) compiled.set(selector, selector.split(",").map((one) => one.trim().split(/\s+/).map(compound)));
  return compiled.get(selector).some((chain) => {
    if (!chain[chain.length - 1](node)) return false;
    let above = node.parentElement;
    for (let left = chain.length - 2; left >= 0; left -= 1) {
      while (above && !chain[left](above)) above = above.parentElement;
      if (!above) return false;
      above = above.parentElement;
    }
    return true;
  });
}

// ---------------------------------------------------------------- the DOM

class Node extends Target {
  constructor() {
    super();
    this.parentNode = null;
    this.childNodes = [];
  }
  get parentElement() { return this.parentNode instanceof Element ? this.parentNode : null; }
  get children() { return this.childNodes.filter((node) => node instanceof Element); }
  get textContent() { return this.childNodes.map((node) => node.textContent).join(""); }
  set textContent(text) { this.replaceChildren(...(text === null || text === "" ? [] : [String(text)])); }

  insert(given, before) {
    const node = given instanceof Node ? given : new Text(given);
    if (node instanceof DocumentFragment) {
      for (const child of [...node.childNodes]) this.insert(child, before);
      return;
    }
    node.remove();
    this.childNodes.splice(before ? this.childNodes.indexOf(before) : this.childNodes.length, 0, node);
    node.parentNode = this;
    if (this.localName === "select" && this.picked === null) this.picked = undefined; // new options: a select shows one again
    changed(this, "childList");
  }
  append(...nodes) { for (const node of nodes) this.insert(node, null); }
  replaceChildren(...nodes) {
    for (const node of [...this.childNodes]) node.remove();
    this.append(...nodes);
  }
  after(...nodes) {
    const next = this.parentNode.childNodes[this.parentNode.childNodes.indexOf(this) + 1] || null;
    for (const node of nodes) this.parentNode.insert(node, next);
  }
  replaceWith(...nodes) {
    this.after(...nodes);
    this.remove();
  }
  remove() {
    if (!this.parentNode) return;
    this.parentNode.childNodes.splice(this.parentNode.childNodes.indexOf(this), 1);
    changed(this.parentNode, "childList");
    this.parentNode = null;
  }

  querySelector(selector) {
    for (const child of this.children) {
      const found = matches(child, selector) ? child : child.querySelector(selector);
      if (found) return found;
    }
    return null;
  }
  querySelectorAll(selector) {
    return this.children.flatMap((child) => [...(matches(child, selector) ? [child] : []), ...child.querySelectorAll(selector)]);
  }
}

class Text extends Node {
  constructor(text) {
    super();
    this.data = String(text);
  }
  get textContent() { return this.data; }
  set textContent(text) { this.data = String(text); }
}

class DocumentFragment extends Node {}

class Element extends Node {
  constructor(tag) {
    super();
    this.localName = tag.toLowerCase();
    this.attributes = new Map();
    this.style = { setProperty(name, value) { this[name] = value; } };
    // no layout
    Object.assign(this, { offsetWidth: 0, offsetHeight: 0, offsetLeft: 0, offsetTop: 0, clientWidth: 0, clientHeight: 0, scrollHeight: 0, scrollTop: 0 });
  }
  hasAttribute(name) { return this.attributes.has(name); }
  getAttribute(name) { return this.attributes.has(name) ? this.attributes.get(name) : null; }
  setAttribute(name, value) {
    this.attributes.set(name, String(value));
    changed(this, "attributes");
  }
  removeAttribute(name) { if (this.attributes.delete(name)) changed(this, "attributes"); }

  get className() { return this.getAttribute("class") || ""; }
  set className(names) { this.setAttribute("class", names); }
  get classList() {
    const names = () => this.className.split(/\s+/).filter(Boolean);
    const list = {
      contains: (name) => names().includes(name),
      add: (name) => { if (!list.contains(name)) this.className = [...names(), name].join(" "); },
      remove: (name) => { this.className = names().filter((other) => other !== name).join(" "); },
      toggle: (name, on = !list.contains(name)) => { if (on) list.add(name); else list.remove(name); },
    };
    return list;
  }
  get dataset() {
    const attribute = (key) => `data-${String(key).replace(/[A-Z]/g, (letter) => `-${letter.toLowerCase()}`)}`;
    return new Proxy({}, {
      get: (_, key) => (this.hasAttribute(attribute(key)) ? this.getAttribute(attribute(key)) : undefined),
      set: (_, key, value) => { this.setAttribute(attribute(key), value); return true; },
    });
  }

  matches(selector) { return matches(this, selector); }
  closest(selector) {
    let node = this;
    while (node && !matches(node, selector)) node = node.parentElement;
    return node;
  }

  // -- controls
  get type() { return this.getAttribute("type") || (this.localName === "button" ? "submit" : "text"); }
  get options() { return this.querySelectorAll("option"); }
  /** The option a select shows: the one picked, else the first that can be; none (null) after a value that no option has, until the options change. */
  get chosen() {
    const options = this.options;
    if (this.picked === null) return null;
    return options.includes(this.picked) ? this.picked : options.find((option) => option.hasAttribute("selected")) || options.find((option) => !option.disabled) || null;
  }
  get value() {
    if (this.localName === "select") return this.chosen ? this.chosen.value : "";
    if (this.localName === "option") return this.hasAttribute("value") ? this.getAttribute("value") : this.textContent;
    if (this.typed !== undefined) return this.typed;
    return this.localName === "textarea" ? this.textContent : this.getAttribute("value") || "";
  }
  set value(value) {
    const text = value === null ? "" : String(value);
    if (this.localName === "select") this.picked = this.options.find((option) => option.value === text) || null;
    else if (["input", "textarea"].includes(this.localName)) this.typed = this.type === "number" && !Number.isFinite(Number.parseFloat(text)) ? "" : text;
    else this.setAttribute("value", text);
  }
  get checked() { return this.ticked === undefined ? this.hasAttribute("checked") : this.ticked; }
  set checked(on) {
    this.ticked = Boolean(on);
    if (!on || this.type !== "radio") return;
    let top = this;
    while (top.parentNode) top = top.parentNode;
    for (const other of top.querySelectorAll(`input[name="${this.name}"]`)) if (other !== this) other.ticked = false;
  }
  click() {
    if (this.disabled) return;
    if (this.localName === "input" && this.type === "radio") this.checked = true;
    if (this.localName === "input" && this.type === "checkbox") this.checked = !this.checked;
    if (!this.dispatchEvent(new Event("click", { bubbles: true }))) return;
    if (this.localName === "input" && ["radio", "checkbox"].includes(this.type)) this.dispatchEvent(new Event("change", { bubbles: true }));
    const form = this.localName === "button" && this.type === "submit" ? this.closest("form") : null;
    if (form) form.requestSubmit();
  }
  requestSubmit() { this.dispatchEvent(new Event("submit", { bubbles: true })); }
  focus() { document.activeElement = this; }
  scrollTo() {}
  scrollIntoView() {}

  // -- a canvas gives a (very small) JPEG, whatever was drawn on it
  getContext() { return { drawImage() {} }; }
  toDataURL() { return `data:image/jpeg;base64,${Buffer.from([0xff, 0xd8, 0xff, 0xe0]).toString("base64")}`; }
}

for (const name of ["hidden", "disabled", "open", "muted"]) {
  Object.defineProperty(Element.prototype, name, {
    get() { return this.hasAttribute(name); },
    set(on) { if (on) this.setAttribute(name, ""); else this.removeAttribute(name); },
  });
}
for (const name of ["id", "name", "title", "href", "src", "min", "max", "step", "placeholder"]) {
  Object.defineProperty(Element.prototype, name, {
    get() { return this.getAttribute(name) || ""; },
    set(value) { this.setAttribute(name, value); },
  });
}

class Document extends Node {
  constructor() {
    super();
    Object.assign(this, { readyState: "complete", hidden: false, title: "", activeElement: null });
  }
  get documentElement() { return this.children[0]; }
  get body() { return this.querySelector("body"); }
  getElementById(id) { return this.querySelector(`#${id}`); }
  createElement(tag) { return new Element(tag); }
  createElementNS(space, tag) { return new Element(tag); }
  createTextNode(text) { return new Text(text); }
  createDocumentFragment() { return new DocumentFragment(); }
}

function grow(parent, children) {
  for (const child of children) {
    if (typeof child === "string") {
      parent.append(child);
      continue;
    }
    const [tag, attributes, inside] = child;
    const node = new Element(tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    grow(node, inside);
    parent.append(node);
  }
}

// ---------------------------------------------------------------- the launcher

const calls = []; // every request the page made: {method, path, body}

/** The launcher's answer is api["METHOD /path"] (the query left out), which the steps may change: a JSON body, with `$status` for one that is not 200.
 * null is a launcher that is down. */
async function fetch(path, init = {}) {
  const method = init.method || "GET";
  calls.push({ method, path: String(path), body: init.body === undefined ? null : JSON.parse(init.body) });
  const answer = input.api[`${method} ${String(path).split("?")[0]}`];
  if (answer === undefined) throw new Error(`the test gives no answer to ${method} ${path}`);
  if (answer === null) throw new TypeError("Failed to fetch");
  const { $status: status = 200, ...body } = answer;
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

const sockets = []; // every WebSocket the page opened, in order

/** The launcher takes the upgrade when api["WS /path"] is true, and refuses it otherwise (no such session, no launcher): 10 ms later in both cases. The
 * steps play the rest of its side: `say` sends a message, `end` closes the connection. */
class WebSocket {
  constructor(url) {
    Object.assign(this, { url, readyState: 0, sent: [] });
    sockets.push(this);
    setTimer(() => {
      if (this.readyState !== 0) return;
      if (input.api[`WS ${new URL(url).pathname}`] !== true) {
        this.end();
        return;
      }
      this.readyState = 1;
      if (this.onopen) this.onopen();
    }, 10, 0);
  }
  send(data) { this.sent.push(JSON.parse(data)); }
  close() { this.readyState = 3; }
  say(data) { if (this.onmessage) this.onmessage({ data }); }
  end() {
    this.readyState = 3;
    if (this.onclose) this.onclose();
  }
}
WebSocket.OPEN = 1;

const terminals = [];

/** xterm.js's Terminal: `screen` is what was written since the last reset. */
class Terminal {
  constructor() {
    Object.assign(this, { rows: 30, cols: 100, screen: "", focused: 0 });
    terminals.push(this);
  }
  loadAddon() {}
  open() {}
  onData() {}
  write(data) { this.screen += typeof data === "string" ? data : new TextDecoder().decode(data); }
  reset() { this.screen = ""; }
  focus() { this.focused += 1; }
}

// ---------------------------------------------------------------- the window

function storage() {
  const kept = new Map();
  return { getItem: (key) => (kept.has(key) ? kept.get(key) : null), setItem: (key, value) => { kept.set(key, String(value)); } };
}

/** A picture that loads at once. */
class Image {
  constructor() { Object.assign(this, { naturalWidth: 640, naturalHeight: 480 }); }
  get src() { return this.address; }
  set src(address) {
    this.address = address;
    queueMicrotask(() => { if (this.onload) this.onload(); });
  }
}

const observers = []; // every ResizeObserver the page made

class ResizeObserver {
  constructor(told) {
    Object.assign(this, { told, nodes: [] });
    observers.push(this);
  }
  observe(node) { this.nodes.push(node); }
}

const watchers = []; // every MutationObserver the page made

class MutationObserver {
  constructor(told) {
    Object.assign(this, { told, due: false, places: [] });
    watchers.push(this);
  }
  observe(node, kinds) { this.places.push({ node, kinds }); }
}

/** The attributes ("attributes") or the children ("childList") of `node` changed: the MutationObservers that look at it hear of it once, when the script that changes it has ended. */
function changed(node, kind) {
  for (const watcher of watchers) {
    const seen = ({ node: top, kinds }) => {
      let at = node;
      while (kinds.subtree && at && at !== top) at = at.parentNode;
      return kinds[kind] && at === top;
    };
    if (watcher.due || !watcher.places.some(seen)) continue;
    watcher.due = true;
    queueMicrotask(() => {
      watcher.due = false;
      watcher.told();
    });
  }
}

class PageURL extends URL {
  static createObjectURL() { return "blob:fake"; }
  static revokeObjectURL() {}
}

const location = {
  protocol: "http:",
  host: "127.0.0.1:8080",
  at: "",
  get hash() { return this.at; },
  set hash(hash) {
    if (hash === this.at) return;
    this.at = hash;
    queueMicrotask(() => window.dispatchEvent(new Event("hashchange")));
  },
};

const document = new Document();
const window = Object.assign(new Target(), {
  document, location, fetch, WebSocket, Terminal, Image, ResizeObserver, MutationObserver, Event, CustomEvent: Event, Node, URLSearchParams,
  URL: PageURL,
  console: new console.Console(process.stderr), // stdout is the result's
  FitAddon: { FitAddon: class { fit() {} } },
  Option: function Option(text, value) {
    const option = new Element("option");
    option.textContent = text;
    if (value !== undefined) option.setAttribute("value", value);
    return option;
  },
  navigator: { clipboard: { writeText: async () => {}, readText: async () => "" } },
  history: {
    entries: [null],
    get state() { return this.entries[this.entries.length - 1]; },
    replaceState(state, title, address) {
      this.entries[this.entries.length - 1] = state;
      if (address !== undefined) location.at = address;
    },
    pushState(state) { this.entries.push(state); },
    back() { // it is done later, as a browser does it
      setTimer(() => {
        if (this.entries.length > 1) this.entries.pop();
        window.dispatchEvent(Object.assign(new Event("popstate"), { state: this.state }));
      }, 0, 0);
    },
  },
  localStorage: storage(),
  sessionStorage: storage(),
  innerWidth: 1200,
  performance: { now: () => clock.now },
  matchMedia: () => ({ matches: true }), // reduced motion
  confirm: () => true,
  alert: () => {},
  setTimeout: (run, wait) => setTimer(run, wait, 0),
  setInterval: (run, wait) => setTimer(run, wait, wait),
  clearTimeout: (id) => { clock.timers.delete(id); },
  clearInterval: (id) => { clock.timers.delete(id); },
});
window.window = window;

// ---------------------------------------------------------------- what a test's steps are given

const $ = (selector, root) => (root || document).querySelector(selector);
const words = (node) => node.textContent.replace(/\s+/g, " ").trim();
const at = (place) => {
  const node = typeof place === "string" ? $(place) : place;
  if (!node) throw new Error(`nothing on the page matches ${place}`);
  return node;
};

const tools = {
  $, sockets, terminals, calls, settle, advance,
  api: input.api,
  given: input.given,
  bytes: (text) => new TextEncoder().encode(text).buffer,
  all: (selector) => document.querySelectorAll(selector),
  text: (place) => words(at(place)),
  toasts: () => document.querySelectorAll("#toasts .toast").map(words),
  /** The bodies the page sent with POST to `path`. */
  posted: (path) => calls.filter((call) => call.method === "POST" && call.path === path).map((call) => call.body),
  /** The button (or link) that says `label`, in `root`. */
  button: (label, root) => at((root ? at(root) : document).querySelectorAll("button").find((node) => words(node).includes(label)) || `button "${label}"`),
  async click(place) {
    at(place).click();
    await settle();
  },
  async submit(place) {
    at(place).requestSubmit();
    await settle();
  },
  async type(place, text) {
    at(place).value = text;
    at(place).dispatchEvent(new Event("input", { bubbles: true }));
    await settle();
  },
  /** Chooses, in a select, the option with this value, or else the one whose words hold it. */
  async choose(place, wanted) {
    const select = at(place);
    const option = select.options.find((one) => one.value === wanted) || select.options.find((one) => words(one).includes(wanted));
    if (!option) throw new Error(`${place} has no option "${wanted}": ${select.options.map(words).join(" | ")}`);
    select.value = option.value;
    select.dispatchEvent(new Event("change", { bubbles: true }));
    await settle();
  },
  /** Tells the page that the size of this element is another one. */
  resized(place) {
    for (const observer of observers) if (observer.nodes.includes(at(place))) observer.told();
  },
  /** Picks files in a file input, by their names. */
  async pickFiles(place, ...names) {
    at(place).files = names.map((name) => ({ name }));
    at(place).dispatchEvent(new Event("change", { bubbles: true }));
    await settle();
  },
};

async function main() {
  grow(document, input.tree);
  vm.createContext(window);
  for (const { name, code } of input.scripts) vm.runInContext(code, window, { filename: name });
  await settle();
  const steps = vm.runInContext(`(async ({ ${Object.keys(tools).join(", ")} }) => {${input.steps}\n})`, window, { filename: "steps" });
  finish({ result: await steps(tools) });
}

main().catch(fail);
