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
function button(className, onclick, label = "", ...children) {
  let b = el("button", className, void 0, ...children);
  return b.type = "button", b.onclick = onclick, label && b.setAttribute("aria-label", label), b;
}

// src/assistant.ts
var collapsed = /* @__PURE__ */ new WeakMap(), EXAMPLES = ["Who has the lowest risk?", "Which department has the highest attrition?", "How many people work overtime?"], LINKS = [
  { icon: "chart", title: "Performance Insights", text: "How well the scores work", action: { type: "page", value: "Model" } },
  { icon: "people", title: "Explore Employees", text: "See why each person scored", action: { type: "page", value: "Employees" } },
  { icon: "spark", title: "Create New Estimate", text: "Score a planned role", action: { type: "estimate" } },
  { icon: "coin", title: "View Recommendations", text: "Actions and cost planner", action: { type: "page", value: "Insights" } }
];
function assistant(args) {
  let { data } = args, act = (a) => args.setTriggerValue("act", a), root = rootOf(args.parentElement);
  root.className = "riq assistant glass";
  let body = el("div", "assist-body"), toggle = button("icon", () => {
    collapsed.set(root, !collapsed.get(root)), sync();
  }, "Show or hide the assistant"), sync = () => {
    let shut = collapsed.get(root) ?? !1;
    body.hidden = shut, toggle.replaceChildren(icon(shut ? "down" : "up", 18)), toggle.setAttribute("aria-expanded", String(!shut));
  }, log = el("div", "log");
  log.setAttribute("aria-live", "polite"), log.append(el(
    "div",
    "bubble",
    void 0,
    el("p", "", "\u{1F44B} Hi! I\u2019m your retention assistant."),
    el("p", "", "Ask about people, departments, pay, overtime or the model.")
  ));
  for (let m of data.chat) log.append(el("div", "bubble mine", m.q), el("div", "bubble", m.a));
  data.chat.length || log.append(el("div", "examples", void 0, ...EXAMPLES.map((q) => button("example", () => act({ type: "ask", value: q }), "", el("span", "", q)))));
  let input = el("input", "");
  input.placeholder = "Ask about your data\u2026", input.setAttribute("aria-label", "Ask the assistant"), input.maxLength = 200;
  let send = el("button", "send", void 0, icon("send", 18));
  send.type = "submit", send.setAttribute("aria-label", "Send");
  let form = el("form", "ask", void 0, input, send);
  form.onsubmit = (e) => {
    e.preventDefault();
    let q = input.value.trim();
    q && (input.value = "", act({ type: "ask", value: q }));
  }, body.append(
    log,
    ...LINKS.map((l) => button(
      "card link",
      () => act(l.action),
      "",
      el("span", "link-icon", void 0, icon(l.icon, 22)),
      el("span", "who", void 0, el("strong", "", l.title), el("span", "sub", l.text))
    )),
    el(
      "div",
      "insight",
      void 0,
      el("div", "insight-head", void 0, icon("spark", 18), el("span", "", "Smart Insight")),
      el("p", "", data.insight),
      button("ghost", () => act({ type: "page", value: "Insights" }), "", el("span", "", "View Details"))
    ),
    form,
    el("p", "sub fine", "Answers are calculated from this dataset. Not a generative AI.")
  ), root.replaceChildren(el("header", "assist-head", void 0, el("span", "spark-icon", void 0, icon("spark", 24)), el("h2", "", "Retention Assistant"), toggle), body), sync();
  let newest = [...log.querySelectorAll(".mine")].pop(), show = () => {
    newest && (log.scrollTop += newest.getBoundingClientRect().top - log.getBoundingClientRect().top);
  };
  show(), requestAnimationFrame(show);
}
export {
  assistant as default
};
