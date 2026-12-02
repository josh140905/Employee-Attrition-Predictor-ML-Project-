import { badge, el, pct, rootOf, type Level, type RenderArgs } from "./shared";

interface Person {
  id: string; role: string; dept: string; years: number; risk: number; level: Level;
}
interface ListData { people: Person[]; selected: string | null; }

type Filter = "All" | Level;
type Sort = "risk" | "name";
interface ViewState { query: string; filter: Filter; sort: Sort; limit: number; }

const PAGE = 50;
const states = new WeakMap<HTMLElement, ViewState>();

export default function peopleList(args: RenderArgs<ListData>): void {
  const { data, parentElement, setStateValue } = args;
  const root = rootOf(parentElement);
  const view: ViewState = states.get(root) ?? { query: "", filter: "All", sort: "risk", limit: PAGE };
  states.set(root, view);

  const previousScroll = root.querySelector(".rows")?.scrollTop ?? 0;
  const rows = el("div", "rows");
  rows.setAttribute("role", "list");
  const count = el("span", "count");
  count.setAttribute("aria-live", "polite");

  const choose = (id: string): void => {
    setStateValue("selected", id);
    rows.querySelectorAll<HTMLElement>(".row").forEach((r) => {
      if (r.dataset.id === id) r.setAttribute("aria-current", "true");
      else r.removeAttribute("aria-current");
    });
  };

  const draw = (): void => {
    const q = view.query.trim().toLowerCase();
    const matches = data.people
      .filter((p) => view.filter === "All" || p.level === view.filter)
      .filter((p) => !q || `${p.id} ${p.role} ${p.dept}`.toLowerCase().includes(q))
      .sort((a, b) => (view.sort === "risk" ? b.risk - a.risk : a.id.localeCompare(b.id)));
    count.textContent = `${matches.length.toLocaleString()} ${matches.length === 1 ? "employee" : "employees"}`;
    rows.replaceChildren();

    if (!matches.length) {
      rows.append(el("p", "empty", "No employees match. Clear the search or choose another risk level."));
      return;
    }
    for (const p of matches.slice(0, view.limit)) {
      const fill = el("span", `fill ${p.level.toLowerCase()}`);
      fill.style.width = pct(Math.min(p.risk, 1), 1);
      const row = el("button", "row", undefined,
        el("span", "who", undefined, el("strong", "", p.id), el("span", "sub", `${p.role} · ${p.years} yr`)),
        el("span", "meter", undefined, fill),
        el("span", "score", pct(p.risk)),
        badge(p.level));
      row.type = "button";
      row.dataset.id = p.id;
      row.setAttribute("aria-label", `${p.id}, ${p.role}, ${pct(p.risk)} risk, ${p.level}`);
      if (p.id === data.selected) row.setAttribute("aria-current", "true");
      row.onclick = () => choose(p.id);
      rows.append(row);
    }
    if (matches.length > view.limit) {
      const more = el("button", "more", `Show ${Math.min(PAGE, matches.length - view.limit)} more`);
      more.type = "button";
      more.onclick = () => {
        const top = rows.scrollTop;
        view.limit += PAGE;
        draw();
        rows.scrollTop = top;
      };
      rows.append(more);
    }
  };

  const search = el("input", "search");
  search.type = "search";
  search.placeholder = "Search ID, role or department";
  search.setAttribute("aria-label", "Search employees");
  search.value = view.query;
  search.oninput = () => { view.query = search.value; view.limit = PAGE; draw(); };

  const filters = el("div", "filters");
  filters.setAttribute("role", "group");
  filters.setAttribute("aria-label", "Risk level");
  for (const f of ["All", "High", "Medium", "Low"] as Filter[]) {
    const b = el("button", "chip", f);
    b.type = "button";
    b.setAttribute("aria-pressed", String(view.filter === f));
    b.onclick = () => {
      view.filter = f;
      view.limit = PAGE;
      filters.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      draw();
    };
    filters.append(b);
  }

  const sort = el("button", "sort");
  sort.type = "button";
  const label = (): void => { sort.textContent = view.sort === "risk" ? "Highest risk first" : "Sorted by ID"; };
  sort.onclick = () => { view.sort = view.sort === "risk" ? "name" : "risk"; label(); draw(); };
  label();

  root.replaceChildren(search, filters, el("div", "bar", undefined, count, sort), rows);
  draw();
  rows.scrollTop = previousScroll;
}
