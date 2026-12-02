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

// src/people_list.ts
var PAGE = 50, states = /* @__PURE__ */ new WeakMap();
function peopleList(args) {
  let { data, parentElement, setStateValue } = args, root = rootOf(parentElement), view = states.get(root) ?? { query: "", filter: "All", sort: "risk", limit: PAGE };
  states.set(root, view);
  let previousScroll = root.querySelector(".rows")?.scrollTop ?? 0, rows = el("div", "rows");
  rows.setAttribute("role", "list");
  let count = el("span", "count");
  count.setAttribute("aria-live", "polite");
  let choose = (id) => {
    setStateValue("selected", id), rows.querySelectorAll(".row").forEach((r) => {
      r.dataset.id === id ? r.setAttribute("aria-current", "true") : r.removeAttribute("aria-current");
    });
  }, draw = () => {
    let q = view.query.trim().toLowerCase(), matches = data.people.filter((p) => view.filter === "All" || p.level === view.filter).filter((p) => !q || `${p.id} ${p.role} ${p.dept}`.toLowerCase().includes(q)).sort((a, b) => view.sort === "risk" ? b.risk - a.risk : a.id.localeCompare(b.id));
    if (count.textContent = `${matches.length.toLocaleString()} ${matches.length === 1 ? "employee" : "employees"}`, rows.replaceChildren(), !matches.length) {
      rows.append(el("p", "empty", "No employees match. Clear the search or choose another risk level."));
      return;
    }
    for (let p of matches.slice(0, view.limit)) {
      let fill = el("span", `fill ${p.level.toLowerCase()}`);
      fill.style.width = pct(Math.min(p.risk, 1), 1);
      let row = el(
        "button",
        "row",
        void 0,
        el("span", "who", void 0, el("strong", "", p.id), el("span", "sub", `${p.role} \xB7 ${p.years} yr`)),
        el("span", "meter", void 0, fill),
        el("span", "score", pct(p.risk)),
        badge(p.level)
      );
      row.type = "button", row.dataset.id = p.id, row.setAttribute("aria-label", `${p.id}, ${p.role}, ${pct(p.risk)} risk, ${p.level}`), p.id === data.selected && row.setAttribute("aria-current", "true"), row.onclick = () => choose(p.id), rows.append(row);
    }
    if (matches.length > view.limit) {
      let more = el("button", "more", `Show ${Math.min(PAGE, matches.length - view.limit)} more`);
      more.type = "button", more.onclick = () => {
        let top = rows.scrollTop;
        view.limit += PAGE, draw(), rows.scrollTop = top;
      }, rows.append(more);
    }
  }, search = el("input", "search");
  search.type = "search", search.placeholder = "Search ID, role or department", search.setAttribute("aria-label", "Search employees"), search.value = view.query, search.oninput = () => {
    view.query = search.value, view.limit = PAGE, draw();
  };
  let filters = el("div", "filters");
  filters.setAttribute("role", "group"), filters.setAttribute("aria-label", "Risk level");
  for (let f of ["All", "High", "Medium", "Low"]) {
    let b = el("button", "chip", f);
    b.type = "button", b.setAttribute("aria-pressed", String(view.filter === f)), b.onclick = () => {
      view.filter = f, view.limit = PAGE, filters.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b))), draw();
    }, filters.append(b);
  }
  let sort = el("button", "sort");
  sort.type = "button";
  let label = () => {
    sort.textContent = view.sort === "risk" ? "Highest risk first" : "Sorted by ID";
  };
  sort.onclick = () => {
    view.sort = view.sort === "risk" ? "name" : "risk", label(), draw();
  }, label(), root.replaceChildren(search, filters, el("div", "bar", void 0, count, sort), rows), draw(), rows.scrollTop = previousScroll;
}
export {
  peopleList as default
};
