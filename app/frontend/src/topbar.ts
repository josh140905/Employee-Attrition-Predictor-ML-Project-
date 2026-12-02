import { icon } from "./icons";
import { badge, button, el, pct, rootOf, type Action, type Level, type RenderArgs } from "./shared";

interface Hit { id: string; role: string; dept: string; risk: number; level: Level; }
interface TopbarData { people: Hit[]; pages: string[]; engine: string; engines: { id: string; name: string }[]; }

const queries = new WeakMap<HTMLElement, string>();

export default function topbar(args: RenderArgs<TopbarData>): () => void {
  const { data, setTriggerValue } = args;
  const root = rootOf(args.parentElement);
  root.className = "riq topbar";
  const act = (a: Action): void => { queries.delete(root); input.value = ""; closeAll(); setTriggerValue("act", a); };

  // search
  const input = el("input", "");
  input.type = "search";
  input.placeholder = "Search employees, roles, pages…";
  input.setAttribute("aria-label", "Search employees, roles and pages");
  input.value = queries.get(root) ?? "";
  const results = el("div", "menu results");
  results.hidden = true;
  const person = (p: Hit): HTMLElement => button("item", () => act({ type: "open", value: p.id }), "",
    el("span", "who", undefined, el("strong", "", p.id), el("span", "sub", `${p.role} · ${p.dept}`)),
    el("span", "score", pct(p.risk)), badge(p.level));
  const find = (): void => {
    queries.set(root, input.value);
    const q = input.value.trim().toLowerCase();
    results.hidden = !q;
    if (!q) return;
    const pages = data.pages.filter((p) => p.toLowerCase().includes(q))
      .map((p) => button("item", () => act({ type: "page", value: p }), "", el("strong", "", p), el("span", "sub", "Page")));
    const people = data.people.filter((p) => `${p.id} ${p.role} ${p.dept}`.toLowerCase().includes(q)).slice(0, 6).map(person);
    results.replaceChildren(...pages, ...people);
    if (!pages.length && !people.length) results.append(el("p", "empty", "Nothing matches."));
  };
  input.oninput = find;
  input.onfocus = find;
  input.onkeydown = (e) => { if (e.key === "Enter") results.querySelector<HTMLButtonElement>("button")?.click(); };
  const mac = /Mac|iPhone|iPad/.test(navigator.platform);
  const search = el("div", "find", undefined, icon("search"), input, el("kbd", "", mac ? "⌘K" : "Ctrl K"), results);

  // menus
  const menu = (cls: string, trigger: HTMLButtonElement, ...items: Node[]): HTMLElement => {
    const box = el("div", "menu right", undefined, ...items);
    box.hidden = true;
    trigger.setAttribute("aria-expanded", "false");
    trigger.onclick = () => {
      const open = box.hidden;
      closeAll();
      box.hidden = !open;
      trigger.setAttribute("aria-expanded", String(open));
    };
    return el("div", `holder ${cls}`, undefined, trigger, box);
  };
  const closeAll = (): void => {
    root.querySelectorAll<HTMLElement>(".menu").forEach((m) => { m.hidden = true; });
    root.querySelectorAll("[aria-expanded]").forEach((b) => b.setAttribute("aria-expanded", "false"));
  };
  const alerts = menu("", button("icon", () => {}, "Highest scores", icon("bell", 22)),
    el("p", "menu-title", "Highest scores now"), ...data.people.slice(0, 4).map(person));
  const current = data.engines.find((e) => e.id === data.engine);
  const engines = menu("account", button("avatar-button", () => {}, `Model in use: ${current?.name ?? ""}. Change model`,
    el("span", "avatar", undefined, icon("user", 22)), icon("down", 16)),
    el("p", "menu-title", "Model in use"), ...data.engines.map((e) => {
      const b = button("item", () => act({ type: "engine", value: e.id }), "", el("strong", "", e.name),
        el("span", "sub", e.id === data.engine ? "✓ In use" : ""));
      b.setAttribute("aria-pressed", String(e.id === data.engine));
      return b;
    }));

  root.replaceChildren(search, el("div", "tools", undefined,
    button("primary", () => act({ type: "estimate" }), "New estimate", icon("plus", 18), el("span", "", "New Estimate")),
    button("icon", () => act({ type: "page", value: "Model" }), "Model performance", icon("chart", 22)), alerts, engines));

  const keys = (e: KeyboardEvent): void => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); input.focus(); input.select(); }
    if (e.key === "Escape") closeAll();
  };
  const outside = (e: Event): void => { if (!e.composedPath().includes(root)) closeAll(); };
  document.addEventListener("keydown", keys);
  document.addEventListener("pointerdown", outside);
  return () => { document.removeEventListener("keydown", keys); document.removeEventListener("pointerdown", outside); };
}
