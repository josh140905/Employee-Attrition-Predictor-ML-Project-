import { el, rootOf, type RenderArgs } from "./shared";

interface Segment { name: string; value: number; tone: string; }
interface BarRow { label: string; display: string; segments: Segment[]; hint?: string; }
interface BarsData { rows: BarRow[]; legend: { name: string; tone: string }[]; max: number; }

export default function bars(args: RenderArgs<BarsData>): void {
  const { data } = args;
  const root = rootOf(args.parentElement);
  const tip = el("div", "tip");
  tip.hidden = true;

  const list = el("ul", "chart");
  for (const r of data.rows) {
    const track = el("span", "track");
    for (const s of r.segments.filter((x) => x.value > 0)) {
      const seg = el("span", `seg ${s.tone}`);
      seg.style.width = `${(s.value / data.max) * 100}%`;
      track.append(seg);
    }
    const detail = r.hint ?? r.segments.map((s) => `${s.name}: ${s.value.toLocaleString()}`).join("\n");
    const li = el("li", "", undefined, el("span", "label", r.label), track, el("span", "value", r.display));
    li.tabIndex = 0;
    li.setAttribute("aria-label", `${r.label}: ${r.display}. ${detail.replaceAll("\n", ", ")}`);
    const show = (): void => {
      tip.replaceChildren(el("strong", "", r.label), el("span", "", detail));
      tip.hidden = false;
      tip.style.top = `${li.offsetTop + li.offsetHeight}px`;
      tip.style.left = `${track.offsetLeft}px`;
    };
    const hide = (): void => { tip.hidden = true; };
    li.onmouseenter = show; li.onfocus = show;
    li.onmouseleave = hide; li.onblur = hide;
    list.append(li);
  }

  const legend = el("div", "legend");
  if (data.legend.length > 1) for (const k of data.legend) legend.append(el("span", `key ${k.tone}`, k.name));
  root.replaceChildren(...(data.legend.length > 1 ? [legend] : []), list, tip);
}
