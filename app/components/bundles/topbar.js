// src/icons.ts
var PATHS = {
  search: "M11 4a7 7 0 1 0 0 14a7 7 0 0 0 0-14M16 16l4.5 4.5",
  plus: "M12 5v14M5 12h14",
  chart: "M4 20V11M10 20V6M16 20v-7M21 20H3M4 6l5-3 6 4 5-4",
  bell: "M6 17V11a6 6 0 0 1 12 0v6l1.5 1.5h-15zM10 21h4",
  down: "M6 9.5l6 6 6-6",
  up: "M6 14.5l6-6 6 6",
  people: "M9 5a3.5 3.5 0 1 0 0 7a3.5 3.5 0 0 0 0-7M3 20c0-4 2.5-5.5 6-5.5s6 1.5 6 5.5M16 5.5a3.2 3.2 0 0 1 0 6M18 14.8c2 .6 3 2.2 3 5.2",
  alert: "M12 3l8 3v6c0 5-3.5 7.800-8 9c-4.500-1.200-8-4-8-9V6zM12 8v5M12 16v.2",
  exit: "M13 4H5v16h8M10 12h11M17 8l4 4-4 4",
  gauge: "M4 18a9 9 0 1 1 16 0M12 15l4-5",
  spark: "M11 3l2 6 6 2-6 2-2 6-2-6-6-2 6-2zM19 16v5M16.500 18.500h5",
  send: "M20 4L3.500 10.500l7 3 3 7zM20 4l-9.500 9.500",
  coin: "M12 3a9 9 0 1 0 0 18a9 9 0 0 0 0-18M14.500 9c-.5-1-4.500-1.500-4.500.8s4.700 1.200 4.700 3.500-4.300 2-5 .7M12 6.500v11",
  user: "M12 4a4 4 0 1 0 0 8a4 4 0 0 0 0-8M4.500 20.500c0-4 3-6 7.500-6s7.500 2 7.500 6"
}, NS = "http://www.w3.org/2000/svg";
function svg(tag, attrs, ...children) {
  let n = document.createElementNS(NS, tag);
  for (let [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  return n.append(...children), n;
}
function icon(name, size = 20) {
  return svg(
    "svg",
    {
      viewBox: "0 0 24 24",
      width: size,
      height: size,
      fill: "none",
      stroke: "currentColor",
      "stroke-width": 1.8,
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
      "aria-hidden": "true"
    },
    svg("path", { d: PATHS[name] })
  );
}

// src/shared.ts
function el(tag, className = "", text, ...children) {
  let node = document.createElement(tag);
  return className && (node.className = className), text !== void 0 && (node.textContent = text), node.append(...children), node;
}
function rootOf(parent) {
  let root = parent.querySelector(".riq");
  return root || (root = el("div", "riq"), parent.append(root)), root;
}
var pct = (p, digits = 0) => `${(p * 100).toFixed(digits)}%`;
function badge(level) {
  return el("span", `badge ${level.toLowerCase()}`, `${level} risk`);
}
function button(className, onclick, label = "", ...children) {
  let b = el("button", className, void 0, ...children);
  return b.type = "button", b.onclick = onclick, label && b.setAttribute("aria-label", label), b;
}

// src/topbar.ts
var queries = /* @__PURE__ */ new WeakMap();
function topbar(args) {
  let { data, setTriggerValue } = args, root = rootOf(args.parentElement);
  root.className = "riq topbar";
  let act = (a) => {
    queries.delete(root), input.value = "", closeAll(), setTriggerValue("act", a);
  }, input = el("input", "");
  input.type = "search", input.placeholder = "Search employees, roles, pages\u2026", input.setAttribute("aria-label", "Search employees, roles and pages"), input.value = queries.get(root) ?? "";
  let results = el("div", "menu results");
  results.hidden = !0;
  let person = (p) => button(
    "item",
    () => act({ type: "open", value: p.id }),
    "",
    el("span", "who", void 0, el("strong", "", p.id), el("span", "sub", `${p.role} \xB7 ${p.dept}`)),
    el("span", "score", pct(p.risk)),
    badge(p.level)
  ), find = () => {
    queries.set(root, input.value);
    let q = input.value.trim().toLowerCase();
    if (results.hidden = !q, !q) return;
    let pages = data.pages.filter((p) => p.toLowerCase().includes(q)).map((p) => button("item", () => act({ type: "page", value: p }), "", el("strong", "", p), el("span", "sub", "Page"))), people = data.people.filter((p) => `${p.id} ${p.role} ${p.dept}`.toLowerCase().includes(q)).slice(0, 6).map(person);
    results.replaceChildren(...pages, ...people), !pages.length && !people.length && results.append(el("p", "empty", "Nothing matches."));
  };
  input.oninput = find, input.onfocus = find, input.onkeydown = (e) => {
    e.key === "Enter" && results.querySelector("button")?.click();
  };
  let mac = /Mac|iPhone|iPad/.test(navigator.platform), search = el("div", "find", void 0, icon("search"), input, el("kbd", "", mac ? "\u2318K" : "Ctrl K"), results), menu = (cls, trigger, ...items) => {
    let box = el("div", "menu right", void 0, ...items);
    return box.hidden = !0, trigger.setAttribute("aria-expanded", "false"), trigger.onclick = () => {
      let open = box.hidden;
      closeAll(), box.hidden = !open, trigger.setAttribute("aria-expanded", String(open));
    }, el("div", `holder ${cls}`, void 0, trigger, box);
  }, closeAll = () => {
    root.querySelectorAll(".menu").forEach((m) => {
      m.hidden = !0;
    }), root.querySelectorAll("[aria-expanded]").forEach((b) => b.setAttribute("aria-expanded", "false"));
  }, alerts = menu(
    "",
    button("icon", () => {
    }, "Highest scores", icon("bell", 22)),
    el("p", "menu-title", "Highest scores now"),
    ...data.people.slice(0, 4).map(person)
  ), current = data.engines.find((e) => e.id === data.engine), engines = menu(
    "account",
    button(
      "avatar-button",
      () => {
      },
      `Model in use: ${current?.name ?? ""}. Change model`,
      el("span", "avatar", void 0, icon("user", 22)),
      icon("down", 16)
    ),
    el("p", "menu-title", "Model in use"),
    ...data.engines.map((e) => {
      let b = button(
        "item",
        () => act({ type: "engine", value: e.id }),
        "",
        el("strong", "", e.name),
        el("span", "sub", e.id === data.engine ? "\u2713 In use" : "")
      );
      return b.setAttribute("aria-pressed", String(e.id === data.engine)), b;
    })
  );
  root.replaceChildren(search, el(
    "div",
    "tools",
    void 0,
    button("primary", () => act({ type: "estimate" }), "New estimate", icon("plus", 18), el("span", "", "New Estimate")),
    button("icon", () => act({ type: "page", value: "Model" }), "Model performance", icon("chart", 22)),
    alerts,
    engines
  ));
  let keys = (e) => {
    (e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k" && (e.preventDefault(), input.focus(), input.select()), e.key === "Escape" && closeAll();
  }, outside = (e) => {
    e.composedPath().includes(root) || closeAll();
  };
  return document.addEventListener("keydown", keys), document.addEventListener("pointerdown", outside), () => {
    document.removeEventListener("keydown", keys), document.removeEventListener("pointerdown", outside);
  };
}
export {
  topbar as default
};
