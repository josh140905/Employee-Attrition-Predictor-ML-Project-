import { icon, svg, type IconName } from "./icons";
import { badge, button, el, pct, rootOf, type Action, type Level, type RenderArgs } from "./shared";

interface Kpi { label: string; value: string; icon: IconName; tone: string; delta: string; mood: string; note: string; spark: number[]; }
interface Point { x: string; actual: number; model: number; n: number; }
interface Slice { name: string; count: number; color: number; }
interface HomeData {
  departments: string[]; department: string; kpis: Kpi[]; trends: Record<string, Point[]>;
  slices: Slice[]; people: { id: string; role: string; dept: string; years: number; risk: number; level: Level }[];
}
const SERIES = [{ key: "actual", name: "Actually left", cls: "s1" }, { key: "model", name: "Average score", cls: "s2" }] as const;
const chosen = new WeakMap<HTMLElement, string>();

/** Smooth curve that never overshoots its points (horizontal control handles). */
const curve = (p: [number, number][]): string => p.map(([x, y], i) => {
  if (!i) return `M${x},${y}`;
  const [px, py] = p[i - 1];
  const m = (px + x) / 2;
  return `C${m},${py} ${m},${y} ${x},${y}`;
}).join("");

function sparkline(v: number[], tone: string): SVGElement {
  const top = Math.max(...v, 1e-9);
  const pts = v.map((y, i): [number, number] => [2 + (i / Math.max(v.length - 1, 1)) * 92, 30 - (y / top) * 25]);
  const line = curve(pts);
  return svg("svg", { class: `spark ${tone}`, viewBox: "0 0 96 34", "aria-hidden": "true" },
    svg("path", { class: "area", d: `${line}L94,34L2,34Z` }), svg("path", { class: "line", d: line }));
}

function select(options: string[], value: string, label: string, change: (v: string) => void): HTMLElement {
  const s = el("select", "");
  s.setAttribute("aria-label", label);
  for (const o of options) { const n = el("option", "", o); n.value = o; n.selected = o === value; s.append(n); }
  s.onchange = () => change(s.value);
  return el("label", "select", undefined, s, icon("down", 14));
}

function drawTrend(box: HTMLElement, points: Point[]): void {
  const W = Math.max(box.clientWidth, 240), H = 220, L = 38, R = 14, T = 10, B = 28;
  const max = Math.ceil(Math.max(0.1, ...points.flatMap((p) => [p.actual, p.model])) * 10) / 10;
  const x = (i: number): number => L + 14 + (i / Math.max(points.length - 1, 1)) * (W - L - R - 28);
  const y = (v: number): number => T + (1 - v / max) * (H - T - B);
  const chart = svg("svg", { width: W, height: H, role: "img", "aria-label": points.map((p) =>
    `${p.x}: ${pct(p.actual)} left, average score ${pct(p.model)}`).join(". ") });
  const step = max > 0.5 ? 0.2 : max > 0.2 ? 0.1 : 0.05;
  for (let v = 0; v <= max + 1e-9; v += step) {
    chart.append(svg("line", { class: "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) }),
      svg("text", { class: "tick", x: L - 8, y: y(v) + 4, "text-anchor": "end" }, pct(v)));
  }
  points.forEach((p, i) => chart.append(svg("text", { class: "tick", x: x(i), y: H - 6, "text-anchor": "middle" }, p.x)));
  for (const s of [...SERIES].reverse()) {
    const pts = points.map((p, i): [number, number] => [x(i), y(p[s.key])]);
    const line = "M" + pts.map((q) => q.join(",")).join("L");
    chart.append(svg("path", { class: `area ${s.cls}`, d: `${line}L${x(points.length - 1)},${y(0)}L${x(0)},${y(0)}Z` }),
      svg("path", { class: `line ${s.cls}`, d: line }),
      ...pts.map(([cx, cy]) => svg("circle", { class: `dot ${s.cls}`, cx, cy, r: 4 })));
  }
  const cross = svg("line", { class: "cross", y1: T, y2: H - B, x1: 0, x2: 0, visibility: "hidden" });
  chart.append(cross);
  const tip = el("div", "tip");
  tip.hidden = true;
  chart.onpointermove = (e: PointerEvent) => {
    const at = e.clientX - chart.getBoundingClientRect().left;
    const i = points.reduce((b, _, k) => (Math.abs(x(k) - at) < Math.abs(x(b) - at) ? k : b), 0);
    const p = points[i];
    cross.setAttribute("x1", String(x(i))); cross.setAttribute("x2", String(x(i))); cross.setAttribute("visibility", "visible");
    tip.replaceChildren(el("strong", "", p.x), ...SERIES.map((s) => el("span", `key ${s.cls}`, `${s.name}: ${pct(p[s.key], 1)}`)),
      el("span", "sub", `${p.n.toLocaleString()} employees`));
    tip.hidden = false;
    tip.style.top = "8px";
    tip.style.left = `${x(i) > W / 2 ? x(i) - tip.offsetWidth - 12 : x(i) + 12}px`;
  };
  chart.onpointerleave = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
  box.replaceChildren(chart, tip);
}

function donut(slices: Slice[]): HTMLElement {
  const total = slices.reduce((a, s) => a + s.count, 0);
  if (!total) return el("p", "empty", "No high-risk employees here.");
  const R = 80, C = 2 * Math.PI * R;
  const ring = svg("svg", { viewBox: "0 0 200 200", role: "img", "aria-label": slices.map((s) => `${s.name}: ${s.count}`).join(", ") });
  let start = 0;
  slices.forEach((s) => {
    const len = (s.count / total) * C;
    ring.append(svg("circle", { class: `arc c${s.color}`, cx: 100, cy: 100, r: R, transform: "rotate(-90 100 100)",
      "stroke-dasharray": `${Math.max(len - (slices.length > 1 ? 2 : 0), 1)} ${C}`, "stroke-dashoffset": -start },
      svg("title", {}, `${s.name}: ${s.count} (${pct(s.count / total)})`)));
    start += len;
  });
  ring.append(svg("text", { class: "total", x: 100, y: 102, "text-anchor": "middle" }, total.toLocaleString()),
    svg("text", { class: "tick", x: 100, y: 122, "text-anchor": "middle" }, "High risk"));
  const list = el("ul", "slices");
  slices.forEach((s) => list.append(el("li", "", undefined, el("span", `key round c${s.color}`, s.name), el("strong", "", pct(s.count / total)))));
  return el("div", "donut", undefined, ring, list);
}

export default function home(args: RenderArgs<HomeData>): () => void {
  const { data } = args;
  const act = (a: Action): void => args.setTriggerValue("act", a);
  const root = rootOf(args.parentElement);
  root.className = "riq home glass";

  const head = el("header", "welcome", undefined,
    el("div", "", undefined, el("h1", "", "Welcome back 👋"), el("p", "sub", "Here’s who may need support, and where to start.")),
    select(data.departments, data.department, "Department", (v) => act({ type: "department", value: v })));

  const kpis = el("div", "kpis");
  for (const k of data.kpis) kpis.append(el("div", "card kpi", undefined,
    el("div", "kpi-head", undefined, el("span", `tile ${k.tone}`, undefined, icon(k.icon)), el("span", "", k.label)),
    el("div", "num", k.value),
    el("div", "kpi-foot", undefined, el("div", "", undefined, el("div", `delta ${k.mood}`, k.delta), el("div", "sub", k.note)),
      el("div", "spark-box", undefined, sparkline(k.spark, k.tone), el("span", "sub", "by tenure")))));

  const names = Object.keys(data.trends);
  const now = (): string => { const c = chosen.get(root); return c && names.includes(c) ? c : names[0]; };
  const plot = el("div", "plot");
  const draw = (): void => drawTrend(plot, data.trends[now()]);
  const trend = el("div", "card", undefined,
    el("div", "card-head", undefined, el("h2", "", "Attrition Overview"),
      select(names, now(), "Group by", (v) => { chosen.set(root, v); draw(); })),
    el("div", "legend", undefined, ...SERIES.map((s) => el("span", `key round ${s.cls}`, s.name))), plot);
  const split = el("div", "card", undefined, el("div", "card-head", undefined, el("h2", "", "High Risk by Role")), donut(data.slices));

  const rows = el("div", "activity");
  const tones = ["blue", "green", "purple", "amber"];
  data.people.forEach((p, i) => rows.append(button("line-item", () => act({ type: "open", value: p.id }), `Open ${p.id}, ${p.role}, ${pct(p.risk)} risk`,
    el("span", `tile ${tones[i % 4]}`, undefined, icon("user")),
    el("span", "who", undefined, el("strong", "", p.id), el("span", "sub", `${p.role} · ${p.dept}`)),
    badge(p.level), el("span", "score", pct(p.risk, 1)), el("span", "sub tenure", `${p.years} yr here`), el("span", "dots", "···"))));
  const people = el("div", "card", undefined, el("div", "card-head", undefined, el("h2", "", "Start With These People"),
    button("ghost", () => act({ type: "page", value: "Employees" }), "View all employees", el("span", "", "View All"))), rows);

  root.replaceChildren(head, kpis, el("div", "pair", undefined, trend, split), people);
  let width = 0;
  const watch = new ResizeObserver(() => { if (plot.clientWidth !== width) { width = plot.clientWidth; draw(); } });
  watch.observe(plot);
  return () => watch.disconnect();
}
