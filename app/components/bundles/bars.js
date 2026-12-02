// src/shared.ts
function el(tag, className = "", text, ...children) {
  let node = document.createElement(tag);
  return className && (node.className = className), text !== void 0 && (node.textContent = text), node.append(...children), node;
}
function rootOf(parent) {
  let root = parent.querySelector(".riq");
  return root || (root = el("div", "riq"), parent.append(root)), root;
}

// src/bars.ts
function bars(args) {
  let { data } = args, root = rootOf(args.parentElement), tip = el("div", "tip");
  tip.hidden = !0;
  let list = el("ul", "chart");
  for (let r of data.rows) {
    let track = el("span", "track");
    for (let s of r.segments.filter((x) => x.value > 0)) {
      let seg = el("span", `seg ${s.tone}`);
      seg.style.width = `${s.value / data.max * 100}%`, track.append(seg);
    }
    let detail = r.hint ?? r.segments.map((s) => `${s.name}: ${s.value.toLocaleString()}`).join(`
`), li = el("li", "", void 0, el("span", "label", r.label), track, el("span", "value", r.display));
    li.tabIndex = 0, li.setAttribute("aria-label", `${r.label}: ${r.display}. ${detail.replaceAll(`
`, ", ")}`);
    let show = () => {
      tip.replaceChildren(el("strong", "", r.label), el("span", "", detail)), tip.hidden = !1, tip.style.top = `${li.offsetTop + li.offsetHeight}px`, tip.style.left = `${track.offsetLeft}px`;
    }, hide = () => {
      tip.hidden = !0;
    };
    li.onmouseenter = show, li.onfocus = show, li.onmouseleave = hide, li.onblur = hide, list.append(li);
  }
  let legend = el("div", "legend");
  if (data.legend.length > 1) for (let k of data.legend) legend.append(el("span", `key ${k.tone}`, k.name));
  root.replaceChildren(...data.legend.length > 1 ? [legend] : [], list, tip);
}
export {
  bars as default
};
