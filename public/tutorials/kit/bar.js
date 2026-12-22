/* The bar that follows the reader on every tutorial page: a menu of the sections, the math refresher, a
   go-up arrow and a line showing how far down the page you are. It appears once the title is out of sight.
   A page with a contents list (.toc or .chapter-toc) gets it automatically; kit.js loads this file. */
(function () {
"use strict";
if (window.TutorialBar) return;
const base = document.currentScript.src;

/* Refresher topics (kit/refresher.js) and links of each tutorial. A tutorial without topics has no refresher:
   either it uses little math or it teaches what it needs. */
const settings = {
  "bayesian-statistics": { topics: ["logs", "derivatives", "integrals", "vectors", "matrices"] },
  "dqn-cartpole": { topics: ["probability", "derivatives", "vectors", "logs"] },
  "few-shot-dynamical-systems": { topics: ["vectors", "matrices", "eigen", "derivatives", "probability", "normal"] },
  "finding-the-source": { topics: ["vectors", "matrices", "eigen", "derivatives", "integrals", "fields", "probability", "normal", "logs"] },
  "jobshop-digital-twin": { topics: ["probability", "logs"], links: [["Notation", "notation.html"]] },
  "kalman-jax": { topics: ["vectors", "matrices", "derivatives", "probability", "normal", "logs"] },
  "ml-tour": { topics: ["vectors", "matrices", "derivatives", "probability", "logs"] },
  "mpc-lmpc-lab": { topics: ["vectors", "matrices", "eigen", "derivatives"], links: [["Notation", "notation.html"]] },
  "satellite-pass-planning": { topics: ["vectors", "matrices"] },
  "trustdrive": { topics: ["vectors", "matrices", "eigen", "derivatives", "probability", "normal", "logs"] },
};
const { topics = [], links = [] } = settings[(location.pathname.match(/\/tutorials\/([^/]+)/) || [])[1]] || {};

const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const icon = d => '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="' + d + '"/></svg>';
const book = "M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14", list = "M4 4h16v16H4zM8 9h8M8 13h8M8 17h4", up = "M12 20V4m-7 7 7-7 7 7";

/* ---------------- moving around the page ---------------- */
function go(id) {
  const target = id ? document.getElementById(id) : document.querySelector("h1");
  if (!target) return;
  for (let d = target.closest("details"); d; d = d.parentElement.closest("details")) d.open = true;
  if (!target.hasAttribute("tabindex")) target.tabIndex = -1;
  target.focus({ preventScroll: true });
  if (id) target.scrollIntoView({ block: "start", behavior: "instant" });
  else window.scrollTo({ top: 0, behavior: "instant" });
}

let bar = null, menu, line, targets = [], pending = false;
function update() {
  if (!bar || pending) return;
  pending = true;
  requestAnimationFrame(() => {
    pending = false;
    if (!bar) return;
    const title = document.querySelector("h1"), end = document.documentElement.scrollHeight - innerHeight;
    bar.classList.toggle("on", !!title && title.getBoundingClientRect().bottom < 0);
    line.style.transform = "scaleX(" + Math.min(1, scrollY / Math.max(1, end)) + ")";
    if (document.activeElement === menu) return;             /* the reader is choosing a section */
    const passed = targets.filter(t => t.getBoundingClientRect().top <= bar.offsetHeight + 40);
    menu.value = (passed[passed.length - 1] || {}).id || "";
  });
}
addEventListener("scroll", update, { passive: true });
addEventListener("resize", update);

/* sections: [id, label] in page order. actions: [label, function], for a page's own buttons. */
function mount({ sections, actions = [] }) {
  unmount();
  bar = document.createElement("div");
  bar.className = "follow-bar";
  bar.setAttribute("role", "navigation");
  bar.setAttribute("aria-label", "On this page");
  const extra = (label, tag, attr) => "<" + tag + ' class="extra" ' + attr + ' title="' + esc(label) + '" aria-label="' + esc(label) + '">' + icon(list) + "<span>" + esc(label) + "</span></" + tag + ">";
  bar.innerHTML = '<div class="inner"><select aria-label="Jump to a section"><option value="">Top of the page</option>' +
    sections.map(([id, label]) => '<option value="' + esc(id) + '">' + esc(label) + "</option>").join("") + "</select>" +
    (topics.length ? '<button type="button" class="refresh" aria-haspopup="dialog">' + icon(book) + "Math refresher</button>" : "") +
    links.map(([label, href]) => extra(label, "a", 'href="' + esc(href) + '"')).join("") +
    actions.map(([label]) => extra(label, "button", 'type="button"')).join("") +
    '<button type="button" class="up" aria-label="Back to the top" title="Back to the top">' + icon(up) + "</button></div><i></i>";
  menu = bar.querySelector("select");
  line = bar.querySelector("i");
  targets = sections.map(([id]) => document.getElementById(id)).filter(Boolean);
  menu.onchange = () => go(menu.value);
  menu.onblur = update;
  bar.querySelector(".up").onclick = () => go("");
  if (topics.length) bar.querySelector(".refresh").onclick = openRefresher;
  bar.querySelectorAll("button.extra").forEach((b, i) => { b.onclick = actions[i][1]; });
  document.body.append(bar);
  update();
}
function unmount() { if (bar) bar.remove(); bar = null; targets = []; }

/* ---------------- math refresher ---------------- */
let dialog = null;
/* A page without KaTeX's stylesheet (the CartPole tutorial) shows its math as MathML; so does its refresher.
   Browsers ignore the bold and blackboard styles there, so those letters are replaced by their own characters. */
const bold = c => String.fromCodePoint(c.charCodeAt(0) + (c < "a" ? 0x1D400 - 65 : 0x1D41A - 97));
const styled = !!document.querySelector('link[href*="katex"]');
const tex = (s, displayMode) => !window.katex ? esc(s) : styled ? katex.renderToString(s, { displayMode, throwOnError: false, strict: false }) :
  katex.renderToString(s.replace(/\\mathbb E/g, "𝔼").replace(/\\mathbf ([A-Za-z])/g, (m, c) => bold(c)), { displayMode, throwOnError: false, strict: false, output: "mathml" });
const inline = s => s.split("$").map((part, i) => i % 2 ? tex(part, false) : esc(part)).join("");
const blocks = text => text.trim().split("\n").map(l => l[0] === ">" ? '<div class="eq">' + tex(l.slice(1).trim(), true) + "</div>" : "<p>" + inline(l) + "</p>").join("");
function openRefresher() {
  if (dialog) return dialog.showModal();
  const show = () => {
    if (dialog) return;
    dialog = document.createElement("dialog");
    dialog.className = "bar-dialog";
    dialog.setAttribute("aria-label", "Math refresher");
    dialog.innerHTML = '<form method="dialog"><strong>Math refresher</strong><button aria-label="Close the refresher">×</button></form>' +
      "<p>The math this tutorial relies on, in short. Open what you need.</p>" +
      topics.map(name => "<details><summary>" + esc(TutorialRefresher[name].title) + "</summary><div>" + blocks(TutorialRefresher[name].text) + "</div></details>").join("");
    dialog.onclick = e => { if (e.target === dialog) dialog.close(); };
    document.body.append(dialog);
    dialog.showModal();
  };
  if (window.TutorialRefresher) return show();
  const script = document.createElement("script");
  script.src = new URL("refresher.js", base);
  script.onload = show;
  document.head.append(script);
}

window.TutorialBar = { mount, unmount, go, openRefresher };

/* ---------------- start ---------------- */
const style = document.createElement("link");
style.rel = "stylesheet";
style.href = new URL("bar.css", base);
style.onload = () => {
  document.documentElement.classList.add("has-bar");
  update();
  /* A link to a section scrolled there before the bar existed: move it out from under the bar. */
  const target = location.hash.length > 1 && document.getElementById(decodeURIComponent(location.hash.slice(1)));
  if (target && Math.abs(target.getBoundingClientRect().top) < 60) target.scrollIntoView({ block: "start", behavior: "instant" });
};
document.head.append(style);

function start() {
  const label = a => { const n = a.querySelector(".n"), t = a.querySelector(".t"); return t ? (n ? n.textContent.trim() + " · " : "") + t.textContent.trim() : a.textContent.trim(); };
  const sections = [...document.querySelectorAll('.toc a[href^="#"], .chapter-toc a[href^="#"]')].map(a => [decodeURIComponent(a.hash.slice(1)), label(a)]);
  if (sections.length) mount({ sections });
}
if (document.readyState === "loading") addEventListener("DOMContentLoaded", start); else start();
})();
