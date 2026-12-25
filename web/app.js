"use strict";

const DAY = {kcal: 2000, fat: 78, carbs: 275, fiber: 28, protein: 50, sodium: 2300};
const ROWS = [["fat", "g"], ["carbs", "g"], ["fiber", "g", true], ["protein", "g"], ["sodium", "mg"]];
const SAMPLES = ["sample1.jpg", "sample2.jpg", "sample3.jpg", "sample4.jpg"];
const SURE = 0.6;          // below this the app also offers its next guesses
const MAX_SIDE = 1600;     // photos are made smaller before they are sent

const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};

let foods = new Map();     // id -> food
let known = [];            // the foods that the app can recognise
let others = [];           // the rest of the nutrition tables, only for the search
let items = [];            // what is on the plate: {id, g, box, guesses, typed}
let usual = 1;             // how much of a weight comes from the usual serving (1 = all) and not from the photo
let bitmap = null;         // the photo as shown
let lang = "en";
let request = 0;           // number of the newest photo, older answers are ignored
let editing = null;        // item that the picker changes, null = add a new one

const t = key => TEXT[lang][key];
const nameOf = food => lang === "id" ? food.nama : food.name;
const otherName = food => lang === "id" ? food.name : food.nama;
const number = (n, digits = 0) => n.toLocaleString(lang === "id" ? "id-ID" : "en-US", {maximumFractionDigits: digits});


// --- language ---------------------------------------------------------------------------

function setLanguage(next) {
  lang = next;
  document.documentElement.lang = lang;
  try { localStorage.setItem("lang", lang); } catch { /* private window */ }
  for (const node of document.querySelectorAll("[data-t]")) node.textContent = t(node.dataset.t);
  for (const b of document.querySelectorAll("[data-lang]")) b.setAttribute("aria-pressed", b.dataset.lang === lang);
  $("search").placeholder = t("search");
  if (!$("result").hidden) draw();
}

function firstLanguage() {
  const asked = new URLSearchParams(location.search).get("lang");
  let saved = null;
  try { saved = localStorage.getItem("lang"); } catch { /* private window */ }
  const own = (navigator.languages || [navigator.language]).some(l => /^id\b/i.test(l)) ? "id" : "en";
  return [asked, saved, own].find(l => l in TEXT) || "en";
}


// --- photo ------------------------------------------------------------------------------

async function open(file) {
  const mine = ++request;
  let picture;
  try {
    picture = await createImageBitmap(file, {imageOrientation: "from-image"});
  } catch {
    return say(t("notPhoto"));
  }
  if (mine !== request) return;
  bitmap = picture;
  items = [];
  show("busy");
  const scale = Math.min(1, MAX_SIDE / Math.max(picture.width, picture.height));
  const canvas = $("canvas");
  canvas.width = Math.round(picture.width * scale);
  canvas.height = Math.round(picture.height * scale);
  $("photo").style.setProperty("--ratio", canvas.width / canvas.height);
  canvas.getContext("2d").drawImage(picture, 0, 0, canvas.width, canvas.height);
  window.scrollTo({top: 0});

  const body = new FormData();
  body.append("photo", await new Promise(done => canvas.toBlob(done, "image/jpeg", 0.92)), "photo.jpg");
  try {
    const answer = await fetch("api/analyze", {method: "POST", body});
    if (mine !== request) return;
    if (!answer.ok) throw new Error(answer.status);
    const found = await answer.json();
    if (mine !== request) return;
    items = found.items.map(i => ({id: i.guesses[0].id, g: i.g, box: i.box, guesses: i.guesses}));
    usual = found.usual;
    show("done");
    draw();
  } catch (error) {
    if (mine !== request) return;
    show("start");
    say(error instanceof TypeError ? t("offline") : t("failed"));
  }
}

function show(view) {
  document.body.dataset.view = view;
  $("start").hidden = view !== "start";
  $("result").hidden = view === "start";
  if (view !== "done") {
    $("boxes").replaceChildren();
    $("items").replaceChildren();
  }
}


// --- the label --------------------------------------------------------------------------

function amount(food, grams) {
  // "1 plate" and 1.5 x the usual weight -> "1½ plates"
  const [, count, rest] = /^([\d/.]+)\s+(.*)$/.exec(food.serving) || [0, "1", "portion"];
  if (rest === "g") return "";      // the source does not say how large a serving is
  const [a, b] = count.split("/");
  let unit = rest.replace(/\s*\(.*$/, "").replace(/ (with|sliced).*$/, "");
  const usual = b ? a / b : +a;
  const n = usual * grams / food.g;
  const step = usual >= 3 || n >= 5 ? 1 : 0.25;
  const near = Math.max(step, Math.round(n / step) * step);
  const whole = Math.floor(near);
  const shown = `${whole || ""}${{0.25: "¼", 0.5: "½", 0.75: "¾"}[near - whole] || ""}`;
  const one = /ss$/.test(unit) ? unit : unit.replace(/(ch|x|ss)es$/, "$1").replace(/s$/, "");
  if (lang === "id") unit = t("unit")[one] || t("otherUnit");
  else if (near <= 1 || one === "tbsp" || one === "fish") unit = one;
  else unit = /y$/.test(one) ? one.replace(/y$/, "ies") : /(ch|x|ss|sh|ato)$/.test(one) ? `${one}es` : `${one}s`;
  return `${shown} ${unit}`;
}

function total(key) {
  let sum = 0, missing = false;
  for (const {id, g} of items) {
    const v = foods.get(id).n[key];
    if (v === null) missing = true;
    else sum += v * g / 100;
  }
  return {sum, missing};
}

function draw() {
  drawBoxes();
  $("items").replaceChildren(...items.map(row));
  drawTotals();
}

function drawTotals() {
  const kcal = total("kcal").sum;
  $("count").textContent = t("items")(items.length);
  $("weight").textContent = `${number(items.reduce((s, i) => s + i.g, 0))} g`;
  $("kcal").textContent = number(kcal >= 50 ? Math.round(kcal / 10) * 10 : Math.round(kcal));
  $("empty").hidden = items.length > 0;
  let partly = false;
  $("facts").replaceChildren(...ROWS.map(([key, unit, sub]) => {
    const {sum, missing} = total(key);
    partly ||= missing;
    const value = unit === "mg" ? Math.round(sum / 10) * 10 : sum;
    const share = Math.round(sum / DAY[key] * 100);
    const tr = el("tr", {className: sub ? "sub" : ""},
      el("th", {scope: "row", textContent: t(key)}),
      el("td", {textContent: `${missing && sum ? "≥ " : ""}${missing && !sum ? "?" : `${number(value)} ${unit}`}`}),
      el("td", {}, el("b", {textContent: missing && !sum ? "" : `${share}%`})));
    tr.style.setProperty("--share", `${missing && !sum ? 0 : Math.min(100, share)}%`);
    return tr;
  }));
  $("foot").textContent = t("foot")(number(DAY.kcal)) + (partly ? ` ${t("partly")}` : "");
}

function row(item, index) {
  const food = foods.get(item.id);
  const kcal = el("span", {className: "kcal"});
  const measure = el("span", {className: "measure"});
  const field = el("input", {type: "number", min: 1, max: 5000, inputMode: "numeric", ariaLabel: `${t("grams")}, ${nameOf(food)}`});
  const update = typed => {
    if (!typed) field.value = Math.round(item.g);
    kcal.replaceChildren(number(food.n.kcal * item.g / 100), el("small", {textContent: ` ${t("kcal")}`}));
    measure.textContent = amount(food, item.g);
  };
  const step = way => {
    // about a tenth of a serving, in round numbers
    const size = food.g >= 150 ? 25 : food.g >= 40 ? 10 : food.g >= 15 ? 5 : 1;
    item.g = Math.max(size, Math.round(item.g / size + way) * size);
    item.typed = true;
    update();
    drawTotals();
  };
  field.addEventListener("input", () => {
    const g = Number(field.value);
    if (!(g > 0)) return;
    item.g = Math.min(5000, g);
    item.typed = true;
    update(true);
    drawTotals();
  });
  field.addEventListener("change", () => update());
  update();

  const li = el("li", {className: "item"},
    el("span", {className: "tag", textContent: index + 1}),
    el("button", {type: "button", className: "name", ariaLabel: t("change")(nameOf(food)), onclick: () => pick(item)}, nameOf(food)),
    kcal,
    el("div", {className: "size"},
      el("button", {type: "button", textContent: "−", ariaLabel: `${t("less")}, ${nameOf(food)}`, onclick: () => step(-1)}),
      el("label", {}, field, " g"),
      el("button", {type: "button", textContent: "+", ariaLabel: `${t("more")}, ${nameOf(food)}`, onclick: () => step(1)}),
      measure),
    el("button", {type: "button", className: "remove", textContent: "×", ariaLabel: t("remove")(nameOf(food)), onclick: () => { items.splice(items.indexOf(item), 1); draw(); }}));
  const guesses = item.guesses || [];
  if (guesses.length > 1 && guesses[0].id === item.id && guesses[0].p < SURE) {
    li.append(el("p", {className: "maybe"}, `${t("maybe")} `, ...guesses.slice(1, 3).map(g =>
      el("button", {type: "button", textContent: nameOf(foods.get(g.id)), onclick: () => change(item, g.id)}))));
  }
  const light = on => $("boxes").querySelector(`[data-i="${index}"]`)?.classList.toggle("on", on);
  li.addEventListener("pointerenter", () => light(true));
  li.addEventListener("pointerleave", () => light(false));
  return li;
}

function drawBoxes() {
  $("boxes").replaceChildren(...items.flatMap((item, i) => {
    if (!item.box) return [];
    const [x0, y0, x1, y1] = item.box;
    const b = el("button", {type: "button", ariaLabel: `${i + 1}. ${nameOf(foods.get(item.id))}`, onclick: () => pick(item)},
      el("span", {className: "tag", textContent: i + 1}));
    b.dataset.i = i;
    Object.assign(b.style, {left: `${x0 * 100}%`, top: `${y0 * 100}%`, width: `${(x1 - x0) * 100}%`, height: `${(y1 - y0) * 100}%`});
    // the smallest box lies on top, so that every box can be tapped
    b.style.zIndex = Math.round(1000 * (1 - (x1 - x0) * (y1 - y0)));
    const light = on => $("items").children[i]?.classList.toggle("on", on);
    b.addEventListener("pointerenter", () => light(true));
    b.addEventListener("pointerleave", () => light(false));
    return [b];
  }));
}

function change(item, id) {
  // the part of the weight that comes from the photo stays, the usual serving changes; a weight set by hand is kept
  const before = foods.get(item.id), after = foods.get(id);
  if (!item.typed) {
    const g = item.guesses ? item.g * (after.g / before.g) ** usual : after.g;
    item.g = g >= 20 ? 5 * Math.round(g / 5) : Math.max(1, Math.round(g));
  }
  item.id = id;
  draw();
}


// --- choosing a food ----------------------------------------------------------------------

const plain = s => s.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");

function find(query) {
  const words = plain(query).split(/[^a-z0-9]+/).filter(Boolean), q = words.join(" ");
  const having = (list, before) => list.filter(food => words.every(w => food.words.includes(before + w)));
  const place = food => {
    const own = plain(nameOf(food)), other = plain(otherName(food));
    return [own === q || other === q, own.startsWith(q), other.startsWith(q), ` ${own}`.includes(` ${q}`), ` ${other}`.includes(` ${q}`), true].indexOf(true);
  };
  const sorted = hits => hits.map(food => [place(food), nameOf(food).length, food]).sort((x, y) => x[0] - y[0] || x[1] - y[1]).map(h => h[2]);
  // words that begin with the typed letters, first on the short list and then in the full tables
  const hits = [...sorted(having(known, " ")), ...sorted(having(others, " "))];
  return (hits.length ? hits : sorted(having([...known, ...others], ""))).slice(0, 60);
}

function pick(item) {
  editing = item;
  $("pickerTitle").textContent = item ? t("whatIsThis") : t("whatElse");
  $("search").value = "";
  const thumb = $("thumb");
  thumb.hidden = !item || !bitmap || (!item.box && !item.guesses);
  if (!thumb.hidden) {
    const [x0, y0, x1, y1] = item.box || [0, 0, 1, 1];
    const w = (x1 - x0) * bitmap.width, h = (y1 - y0) * bitmap.height, s = Math.min(w, h);
    thumb.getContext("2d").drawImage(bitmap, x0 * bitmap.width + (w - s) / 2, y0 * bitmap.height + (h - s) / 2, s, s, 0, 0, thumb.width, thumb.height);
  }
  list();
  $("picker").showModal();
  if (matchMedia("(hover: hover)").matches || !item) $("search").focus();
}

function list() {
  const query = $("search").value.trim();
  let rows;
  if (query) rows = find(query).map(f => [f]);
  else if (editing?.guesses) rows = editing.guesses.map(g => [foods.get(g.id), g.p]);
  else rows = known.filter(f => f.kind === "extra").map(f => [f]);
  $("choices").replaceChildren(...rows.map(([food, p], i) => {
    const li = el("li", {role: "option", id: `choice${i}`, onclick: () => choose(food.id)},
      el("span", {className: "own", textContent: nameOf(food)}),
      el("span", {className: "other", textContent: plain(otherName(food)) === plain(nameOf(food)) ? "" : otherName(food)}),
      el("span", {className: "info", textContent: p === undefined ? `${amount(food, food.g) || food.serving}, ${number(food.n.kcal * food.g / 100)} ${t("kcal")}` : `${p > 0.99 ? ">99" : p < 0.01 ? "<1" : Math.round(p * 100)}%`}));
    if (p !== undefined) li.style.setProperty("--share", `${p * 100}%`);
    return li;
  }));
  if (!rows.length) $("choices").append(el("li", {className: "none", textContent: t("none")}));
  mark(rows.length ? 0 : -1);
}

let marked = -1;
function mark(i) {
  const options = [...$("choices").querySelectorAll("[role=option]")];
  marked = options.length ? (i + options.length) % options.length : -1;
  options.forEach((o, k) => o.setAttribute("aria-selected", k === marked));
  options[marked]?.scrollIntoView({block: "nearest"});
  $("search").setAttribute("aria-activedescendant", marked >= 0 ? `choice${marked}` : "");
}

function choose(id) {
  if (editing) change(editing, id);
  else {
    items.push({id, g: foods.get(id).g, box: null});
    draw();
    $("items").lastElementChild?.scrollIntoView({block: "nearest", behavior: "smooth"});
  }
  $("picker").close();
}


// --- messages, files, drag and drop, paste --------------------------------------------------

let timer;
function say(message) {
  $("toast").textContent = message;
  $("toast").classList.add("on");
  clearTimeout(timer);
  timer = setTimeout(() => $("toast").classList.remove("on"), 5000);
}

function imageIn(data) {
  for (const file of data?.files || []) if (file.type.startsWith("image/") || /\.(jpe?g|png|webp|heic)$/i.test(file.name)) return file;
  for (const item of data?.items || []) if (item.kind === "file" && item.type.startsWith("image/")) return item.getAsFile();
  return null;
}

for (const [button, input] of [["choose", "file"], ["again", "file"], ["camera", "shot"]]) $(button).addEventListener("click", () => $(input).click());
for (const id of ["file", "shot"]) $(id).addEventListener("change", event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) open(file);
});
$("home").addEventListener("click", () => { request++; show("start"); });
$("add").addEventListener("click", () => pick(null));
for (const b of document.querySelectorAll("[data-lang]")) b.addEventListener("click", () => setLanguage(b.dataset.lang));

$("search").addEventListener("input", list);
$("search").addEventListener("keydown", event => {
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    mark(marked + (event.key === "ArrowDown" ? 1 : -1));
  } else if (event.key === "Enter") {
    event.preventDefault();
    $("choices").querySelector("[aria-selected=true]")?.click();
  }
});
$("picker").addEventListener("click", event => { if (event.target === $("picker")) $("picker").close(); });

window.addEventListener("paste", event => {
  const file = imageIn(event.clipboardData);
  if (file) { event.preventDefault(); open(file); }
});
let depth = 0;
const hasFile = event => [...(event.dataTransfer?.types || [])].includes("Files");
window.addEventListener("dragenter", event => { if (hasFile(event)) { depth++; $("drop").classList.add("on"); } });
window.addEventListener("dragleave", event => { if (hasFile(event) && --depth <= 0) { depth = 0; $("drop").classList.remove("on"); } });
window.addEventListener("dragover", event => { if (hasFile(event)) event.preventDefault(); });
window.addEventListener("drop", event => {
  depth = 0;
  $("drop").classList.remove("on");
  if (!hasFile(event)) return;
  event.preventDefault();
  const file = imageIn(event.dataTransfer);
  file ? open(file) : say(t("notPhoto"));
});


// --- start ----------------------------------------------------------------------------------

async function table(url) {
  const list = (await (await fetch(url)).json()).map(f => ({...f, words: ` ${plain(`${f.name} ${f.nama} ${f.synonyms}`).replace(/[^a-z0-9]+/g, " ")}`}));
  for (const food of list) foods.set(food.id, food);
  return list;
}

async function start() {
  setLanguage(firstLanguage());
  $("samples").replaceChildren(...SAMPLES.map((name, i) => {
    const img = el("img", {src: `samples/${name}`, alt: "", onerror: () => li.remove()});
    const li = el("li", {}, el("button", {type: "button", ariaLabel: `${t("samples")} ${i + 1}`, onclick: async () => open(await (await fetch(img.src)).blob())}, img));
    return li;
  }));
  try {
    known = await table("api/foods");
    others = await table("api/foods/more");
  } catch {
    say(t("offline"));
  }
}
start();
