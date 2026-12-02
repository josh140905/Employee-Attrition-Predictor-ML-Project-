import { icon, type IconName } from "./icons";
import { button, el, rootOf, type Action, type RenderArgs } from "./shared";

interface AssistantData { chat: { q: string; a: string }[]; insight: string; }
const collapsed = new WeakMap<HTMLElement, boolean>();

const EXAMPLES = ["Who has the lowest risk?", "Which department has the highest attrition?", "How many people work overtime?"];
const LINKS: { icon: IconName; title: string; text: string; action: Action }[] = [
  { icon: "chart", title: "Performance Insights", text: "How well the scores work", action: { type: "page", value: "Model" } },
  { icon: "people", title: "Explore Employees", text: "See why each person scored", action: { type: "page", value: "Employees" } },
  { icon: "spark", title: "Create New Estimate", text: "Score a planned role", action: { type: "estimate" } },
  { icon: "coin", title: "View Recommendations", text: "Actions and cost planner", action: { type: "page", value: "Insights" } },
];

export default function assistant(args: RenderArgs<AssistantData>): void {
  const { data } = args;
  const act = (a: Action): void => args.setTriggerValue("act", a);
  const root = rootOf(args.parentElement);
  root.className = "riq assistant glass";

  const body = el("div", "assist-body");
  const toggle = button("icon", () => { collapsed.set(root, !collapsed.get(root)); sync(); }, "Show or hide the assistant");
  const sync = (): void => {
    const shut = collapsed.get(root) ?? false;
    body.hidden = shut;
    toggle.replaceChildren(icon(shut ? "down" : "up", 18));
    toggle.setAttribute("aria-expanded", String(!shut));
  };

  const log = el("div", "log");
  log.setAttribute("aria-live", "polite");
  log.append(el("div", "bubble", undefined, el("p", "", "👋 Hi! I’m your retention assistant."),
    el("p", "", "Ask about people, departments, pay, overtime or the model.")));
  for (const m of data.chat) log.append(el("div", "bubble mine", m.q), el("div", "bubble", m.a));

  if (!data.chat.length) {
    log.append(el("div", "examples", undefined, ...EXAMPLES.map((q) => button("example", () => act({ type: "ask", value: q }), "", el("span", "", q)))));
  }

  const input = el("input", "");
  input.placeholder = "Ask about your data…";
  input.setAttribute("aria-label", "Ask the assistant");
  input.maxLength = 200;
  const send = el("button", "send", undefined, icon("send", 18));
  send.type = "submit";
  send.setAttribute("aria-label", "Send");
  const form = el("form", "ask", undefined, input, send);
  form.onsubmit = (e) => { e.preventDefault(); const q = input.value.trim(); if (q) { input.value = ""; act({ type: "ask", value: q }); } };

  body.append(log, ...LINKS.map((l) => button("card link", () => act(l.action), "", el("span", "link-icon", undefined, icon(l.icon, 22)),
    el("span", "who", undefined, el("strong", "", l.title), el("span", "sub", l.text)))),
    el("div", "insight", undefined, el("div", "insight-head", undefined, icon("spark", 18), el("span", "", "Smart Insight")),
      el("p", "", data.insight), button("ghost", () => act({ type: "page", value: "Insights" }), "", el("span", "", "View Details"))),
    form, el("p", "sub fine", "Answers are calculated from this dataset. Not a generative AI."));
  root.replaceChildren(el("header", "assist-head", undefined, el("span", "spark-icon", undefined, icon("spark", 24)), el("h2", "", "Retention Assistant"), toggle), body);
  sync();
  // Show the newest question at the top of the box, so a long answer is read from its start.
  const newest = [...log.querySelectorAll<HTMLElement>(".mine")].pop();
  const show = (): void => { if (newest) log.scrollTop += newest.getBoundingClientRect().top - log.getBoundingClientRect().top; };
  show();
  requestAnimationFrame(show);
}
