import { badge, el, pct, rootOf, signed, type Level, type RenderArgs } from "./shared";

interface Driver { name: string; value: string; impact: number; }
interface ProfileData {
  id: string; role: string; dept: string; score: number; level: Level;
  facts: { label: string; value: string }[];
  base: number; modelProb: number; engine: string;
  drivers: Driver[]; rest: number;
  actions: string[];
}

/** Diverging bar: raises risk to the right (red), lowers risk to the left (blue). */
function driverRow(d: Driver, max: number, other = false): HTMLElement {
  const up = d.impact >= 0;
  const bar = el("span", `bar ${up ? "up" : "down"}${other ? " other" : ""}`);
  bar.style.width = `${(Math.abs(d.impact) / max) * 50}%`;
  return el("li", "driver", undefined,
    el("span", "name", undefined, el("span", "", d.name), el("span", "sub", d.value)),
    el("span", "track", undefined, bar),
    el("span", "impact", signed(d.impact)));
}

export default function profile(args: RenderArgs<ProfileData>): void {
  const d = args.data;
  const root = rootOf(args.parentElement);

  const head = el("header", "head", undefined,
    el("div", "", undefined, el("h2", "", d.id), el("p", "sub", `${d.role} · ${d.dept}`)),
    el("div", "scorebox", undefined, el("span", "big", pct(d.score, 1)), badge(d.level)));

  const marker = el("span", "marker");
  marker.style.left = pct(Math.min(d.score, 1), 1);
  const scale = el("div", "scale", undefined, el("span", "z low"), el("span", "z medium"), el("span", "z high"), marker);
  scale.setAttribute("aria-hidden", "true");
  const ticks = el("div", "ticks");
  for (const [at, text] of [[0, "0%"], [16, "16%"], [25, "25%"], [100, "100%"]] as [number, string][]) {
    const t = el("span", "", text);
    t.style.left = `${at}%`;
    ticks.append(t);
  }

  const facts = el("dl", "facts");
  for (const f of d.facts) facts.append(el("div", "", undefined, el("dt", "", f.label), el("dd", "", f.value)));

  const max = Math.max(...d.drivers.map((x) => Math.abs(x.impact)), Math.abs(d.rest), 0.1);
  const list = el("ul", "drivers");
  for (const x of d.drivers) list.append(driverRow(x, max));
  list.append(driverRow({ name: "All other factors", value: "", impact: d.rest }, max, true));

  const legend = el("div", "legend", undefined,
    el("span", "key down", "Lowers risk"), el("span", "key up", "Raises risk"));

  const differs = Math.abs(d.score - d.modelProb) >= 0.005;
  const note = `Average risk ${pct(d.base, 1)} plus these effects gives ${pct(d.modelProb, 1)}, the ${d.engine} estimate.`
    + (differs ? ` The headline ${pct(d.score, 1)} is different because it comes from a copy of the model that never saw this employee. The bars explain the ${d.engine} model itself.` : "");

  const actions = el("ol", "actions");
  for (const a of d.actions) actions.append(el("li", "", a));

  root.replaceChildren(head, scale, ticks, facts,
    el("section", "", undefined,
      el("div", "section-head", undefined, el("h3", "", "Why this score"), legend),
      el("p", "sub", "SHAP effect on risk, in percentage points"), list, el("p", "note", note)),
    el("section", "", undefined, el("h3", "", "Suggested next steps"),
      el("p", "sub", "Supportive and voluntary. Based on HR rules, not on the model."), actions));
}
