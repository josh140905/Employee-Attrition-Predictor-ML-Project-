// src/shared.ts
function el(tag, className = "", text, ...children) {
  let node = document.createElement(tag);
  return className && (node.className = className), text !== void 0 && (node.textContent = text), node.append(...children), node;
}
function rootOf(parent) {
  let root = parent.querySelector(".riq");
  return root || (root = el("div", "riq"), parent.append(root)), root;
}
var pct = (p, digits = 0) => `${(p * 100).toFixed(digits)}%`, signed = (v) => `${v >= 0 ? "+" : "\u2212"}${Math.abs(v).toFixed(1)}`;
function badge(level) {
  return el("span", `badge ${level.toLowerCase()}`, `${level} risk`);
}

// src/profile.ts
function driverRow(d, max, other = !1) {
  let up = d.impact >= 0, bar = el("span", `bar ${up ? "up" : "down"}${other ? " other" : ""}`);
  return bar.style.width = `${Math.abs(d.impact) / max * 50}%`, el(
    "li",
    "driver",
    void 0,
    el("span", "name", void 0, el("span", "", d.name), el("span", "sub", d.value)),
    el("span", "track", void 0, bar),
    el("span", "impact", signed(d.impact))
  );
}
function profile(args) {
  let d = args.data, root = rootOf(args.parentElement), head = el(
    "header",
    "head",
    void 0,
    el("div", "", void 0, el("h2", "", d.id), el("p", "sub", `${d.role} \xB7 ${d.dept}`)),
    el("div", "scorebox", void 0, el("span", "big", pct(d.score, 1)), badge(d.level))
  ), marker = el("span", "marker");
  marker.style.left = pct(Math.min(d.score, 1), 1);
  let scale = el("div", "scale", void 0, el("span", "z low"), el("span", "z medium"), el("span", "z high"), marker);
  scale.setAttribute("aria-hidden", "true");
  let ticks = el("div", "ticks");
  for (let [at, text] of [[0, "0%"], [16, "16%"], [25, "25%"], [100, "100%"]]) {
    let t = el("span", "", text);
    t.style.left = `${at}%`, ticks.append(t);
  }
  let facts = el("dl", "facts");
  for (let f of d.facts) facts.append(el("div", "", void 0, el("dt", "", f.label), el("dd", "", f.value)));
  let max = Math.max(...d.drivers.map((x) => Math.abs(x.impact)), Math.abs(d.rest), 0.1), list = el("ul", "drivers");
  for (let x of d.drivers) list.append(driverRow(x, max));
  list.append(driverRow({ name: "All other factors", value: "", impact: d.rest }, max, !0));
  let legend = el(
    "div",
    "legend",
    void 0,
    el("span", "key down", "Lowers risk"),
    el("span", "key up", "Raises risk")
  ), differs = Math.abs(d.score - d.modelProb) >= 5e-3, note = `Average risk ${pct(d.base, 1)} plus these effects gives ${pct(d.modelProb, 1)}, the ${d.engine} estimate.` + (differs ? ` The headline ${pct(d.score, 1)} is different because it comes from a copy of the model that never saw this employee. The bars explain the ${d.engine} model itself.` : ""), actions = el("ol", "actions");
  for (let a of d.actions) actions.append(el("li", "", a));
  root.replaceChildren(
    head,
    scale,
    ticks,
    facts,
    el(
      "section",
      "",
      void 0,
      el("div", "section-head", void 0, el("h3", "", "Why this score"), legend),
      el("p", "sub", "SHAP effect on risk, in percentage points"),
      list,
      el("p", "note", note)
    ),
    el(
      "section",
      "",
      void 0,
      el("h3", "", "Suggested next steps"),
      el("p", "sub", "Supportive and voluntary. Based on HR rules, not on the model."),
      actions
    )
  );
}
export {
  profile as default
};
