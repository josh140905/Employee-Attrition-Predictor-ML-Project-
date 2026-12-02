/** Arguments Streamlit (components v2) passes to a component on mount and on every data change. */
export interface RenderArgs<D> {
  data: D;
  parentElement: ShadowRoot | HTMLElement;
  setStateValue: (name: string, value: unknown) => void;
  setTriggerValue: (name: string, value: unknown) => void;
}

export type Level = "High" | "Medium" | "Low";

/** Create an element. Text always goes through textContent, so data is never parsed as HTML. */
export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K, className = "", text?: string, ...children: Node[]
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  node.append(...children);
  return node;
}

/** One persistent root per mounted component, so re-renders replace content instead of stacking it. */
export function rootOf(parent: ShadowRoot | HTMLElement): HTMLElement {
  let root = parent.querySelector<HTMLElement>(".riq");
  if (!root) {
    root = el("div", "riq");
    parent.append(root);
  }
  return root;
}

export const pct = (p: number, digits = 0): string => `${(p * 100).toFixed(digits)}%`;
export const signed = (v: number): string => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)}`;

export function badge(level: Level): HTMLElement {
  return el("span", `badge ${level.toLowerCase()}`, `${level} risk`);
}

/** A button with type="button", a click handler and optional accessible label. */
export function button(className: string, onclick: () => void, label = "", ...children: Node[]): HTMLButtonElement {
  const b = el("button", className, undefined, ...children);
  b.type = "button";
  b.onclick = onclick;
  if (label) b.setAttribute("aria-label", label);
  return b;
}

/** Everything the page can be asked to do. Handled in one place: app/actions.py */
export interface Action { type: "open" | "page" | "engine" | "department" | "estimate" | "ask"; value?: string; }
