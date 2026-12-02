/** Small outline icons (24×24 grid). Paths are constants, never data. */
const PATHS = {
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
  user: "M12 4a4 4 0 1 0 0 8a4 4 0 0 0 0-8M4.500 20.500c0-4 3-6 7.500-6s7.500 2 7.500 6",
} as const;
export type IconName = keyof typeof PATHS;
const NS = "http://www.w3.org/2000/svg";

export function svg(tag: string, attrs: Record<string, string | number>, ...children: (Node | string)[]): SVGElement {
  const n = document.createElementNS(NS, tag) as SVGElement;
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  n.append(...children);
  return n;
}
export function icon(name: IconName, size = 20): SVGElement {
  return svg("svg", { viewBox: "0 0 24 24", width: size, height: size, fill: "none", stroke: "currentColor",
    "stroke-width": 1.8, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" },
    svg("path", { d: PATHS[name] }));
}
