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

// src/home.ts
var SERIES = [{ key: "actual", name: "Actually left", cls: "s1" }, { key: "model", name: "Average score", cls: "s2" }], chosen = /* @__PURE__ */ new WeakMap(), curve = (p) => p.map(([x, y], i) => {
  if (!i) return `M${x},${y}`;
  let [px, py] = p[i - 1], m = (px + x) / 2;
  return `C${m},${py} ${m},${y} ${x},${y}`;
}).join("");
function sparkline(v, tone) {
  let top = Math.max(...v, 1e-9), pts = v.map((y, i) => [2 + i / Math.max(v.length - 1, 1) * 92, 30 - y / top * 25]), line = curve(pts);
  return svg(
    "svg",
    { class: `spark ${tone}`, viewBox: "0 0 96 34", "aria-hidden": "true" },
    svg("path", { class: "area", d: `${line}L94,34L2,34Z` }),
    svg("path", { class: "line", d: line })
  );
}
function select(options, value, label, change) {
  let s = el("select", "");
  s.setAttribute("aria-label", label);
  for (let o of options) {
    let n = el("option", "", o);
    n.value = o, n.selected = o === value, s.append(n);
  }
  return s.onchange = () => change(s.value), el("label", "select", void 0, s, icon("down", 14));
}
function drawTrend(box, points) {
  let W = Math.max(box.clientWidth, 240), H = 220, L = 38, R = 14, T = 10, B = 28, max = Math.ceil(Math.max(0.1, ...points.flatMap((p) => [p.actual, p.model])) * 10) / 10, x = (i) => L + 14 + i / Math.max(points.length - 1, 1) * (W - L - R - 28), y = (v) => T + (1 - v / max) * (H - T - B), chart = svg("svg", { width: W, height: H, role: "img", "aria-label": points.map((p) => `${p.x}: ${pct(p.actual)} left, average score ${pct(p.model)}`).join(". ") }), step = max > 0.5 ? 0.2 : max > 0.2 ? 0.1 : 0.05;
  for (let v = 0; v <= max + 1e-9; v += step)
    chart.append(
      svg("line", { class: "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) }),
      svg("text", { class: "tick", x: L - 8, y: y(v) + 4, "text-anchor": "end" }, pct(v))
    );
  points.forEach((p, i) => chart.append(svg("text", { class: "tick", x: x(i), y: H - 6, "text-anchor": "middle" }, p.x)));
  for (let s of [...SERIES].reverse()) {
    let pts = points.map((p, i) => [x(i), y(p[s.key])]), line = "M" + pts.map((q) => q.join(",")).join("L");
    chart.append(
      svg("path", { class: `area ${s.cls}`, d: `${line}L${x(points.length - 1)},${y(0)}L${x(0)},${y(0)}Z` }),
      svg("path", { class: `line ${s.cls}`, d: line }),
      ...pts.map(([cx, cy]) => svg("circle", { class: `dot ${s.cls}`, cx, cy, r: 4 }))
    );
  }
  let cross = svg("line", { class: "cross", y1: T, y2: H - B, x1: 0, x2: 0, visibility: "hidden" });
  chart.append(cross);
  let tip = el("div", "tip");
  tip.hidden = !0, chart.onpointermove = (e) => {
    let at = e.clientX - chart.getBoundingClientRect().left, i = points.reduce((b, _, k) => Math.abs(x(k) - at) < Math.abs(x(b) - at) ? k : b, 0), p = points[i];
    cross.setAttribute("x1", String(x(i))), cross.setAttribute("x2", String(x(i))), cross.setAttribute("visibility", "visible"), tip.replaceChildren(
      el("strong", "", p.x),
      ...SERIES.map((s) => el("span", `key ${s.cls}`, `${s.name}: ${pct(p[s.key], 1)}`)),
      el("span", "sub", `${p.n.toLocaleString()} employees`)
    ), tip.hidden = !1, tip.style.top = "8px", tip.style.left = `${x(i) > W / 2 ? x(i) - tip.offsetWidth - 12 : x(i) + 12}px`;
  }, chart.onpointerleave = () => {
    tip.hidden = !0, cross.setAttribute("visibility", "hidden");
  }, box.replaceChildren(chart, tip);
}
function donut(slices) {
  let total = slices.reduce((a, s) => a + s.count, 0);
  if (!total) return el("p", "empty", "No high-risk employees here.");
  let R = 80, C = 2 * Math.PI * R, ring = svg("svg", { viewBox: "0 0 200 200", role: "img", "aria-label": slices.map((s) => `${s.name}: ${s.count}`).join(", ") }), start = 0;
  slices.forEach((s) => {
    let len = s.count / total * C;
    ring.append(svg(
      "circle",
      {
        class: `arc c${s.color}`,
        cx: 100,
        cy: 100,
        r: R,
        transform: "rotate(-90 100 100)",
        "stroke-dasharray": `${Math.max(len - (slices.length > 1 ? 2 : 0), 1)} ${C}`,
        "stroke-dashoffset": -start
      },
      svg("title", {}, `${s.name}: ${s.count} (${pct(s.count / total)})`)
    )), start += len;
  }), ring.append(
    svg("text", { class: "total", x: 100, y: 102, "text-anchor": "middle" }, total.toLocaleString()),
    svg("text", { class: "tick", x: 100, y: 122, "text-anchor": "middle" }, "High risk")
  );
  let list = el("ul", "slices");
  return slices.forEach((s) => list.append(el("li", "", void 0, el("span", `key round c${s.color}`, s.name), el("strong", "", pct(s.count / total))))), el("div", "donut", void 0, ring, list);
}
function home(args) {
  let { data } = args, act = (a) => args.setTriggerValue("act", a), root = rootOf(args.parentElement);
  root.className = "riq home glass";
  let head = el(
    "header",
    "welcome",
    void 0,
    el("div", "", void 0, el("h1", "", "Welcome back \u{1F44B}"), el("p", "sub", "Here\u2019s who may need support, and where to start.")),
    select(data.departments, data.department, "Department", (v) => act({ type: "department", value: v }))
  ), kpis = el("div", "kpis");
  for (let k of data.kpis) kpis.append(el(
    "div",
    "card kpi",
    void 0,
    el("div", "kpi-head", void 0, el("span", `tile ${k.tone}`, void 0, icon(k.icon)), el("span", "", k.label)),
    el("div", "num", k.value),
    el(
      "div",
      "kpi-foot",
      void 0,
      el("div", "", void 0, el("div", `delta ${k.mood}`, k.delta), el("div", "sub", k.note)),
      el("div", "spark-box", void 0, sparkline(k.spark, k.tone), el("span", "sub", "by tenure"))
    )
  ));
  let names = Object.keys(data.trends), now = () => {
    let c = chosen.get(root);
    return c && names.includes(c) ? c : names[0];
  }, plot = el("div", "plot"), draw = () => drawTrend(plot, data.trends[now()]), trend = el(
    "div",
    "card",
    void 0,
    el(
      "div",
      "card-head",
      void 0,
      el("h2", "", "Attrition Overview"),
      select(names, now(), "Group by", (v) => {
        chosen.set(root, v), draw();
      })
    ),
    el("div", "legend", void 0, ...SERIES.map((s) => el("span", `key round ${s.cls}`, s.name))),
    plot
  ), split = el("div", "card", void 0, el("div", "card-head", void 0, el("h2", "", "High Risk by Role")), donut(data.slices)), rows = el("div", "activity"), tones = ["blue", "green", "purple", "amber"];
  data.people.forEach((p, i) => rows.append(button(
    "line-item",
    () => act({ type: "open", value: p.id }),
    `Open ${p.id}, ${p.role}, ${pct(p.risk)} risk`,
    el("span", `tile ${tones[i % 4]}`, void 0, icon("user")),
    el("span", "who", void 0, el("strong", "", p.id), el("span", "sub", `${p.role} \xB7 ${p.dept}`)),
    badge(p.level),
    el("span", "score", pct(p.risk, 1)),
    el("span", "sub tenure", `${p.years} yr here`),
    el("span", "dots", "\xB7\xB7\xB7")
  )));
  let people = el("div", "card", void 0, el(
    "div",
    "card-head",
    void 0,
    el("h2", "", "Start With These People"),
    button("ghost", () => act({ type: "page", value: "Employees" }), "View all employees", el("span", "", "View All"))
  ), rows);
  root.replaceChildren(head, kpis, el("div", "pair", void 0, trend, split), people);
  let width = 0, watch = new ResizeObserver(() => {
    plot.clientWidth !== width && (width = plot.clientWidth, draw());
  });
  return watch.observe(plot), () => watch.disconnect();
}
export {
  home as default
};
