import pandas as pd
import streamlit as st

from app import common
from app.actions import listen
from app.assistant import overtime_insight
from app.components import register

everyone, staff = common.scope()
company = common.scored_employees(common.engine())
department = st.session_state.get("department", common.ALL)
whole = department == common.ALL
high = staff[staff["Risk_Level"] == "High"]
left = everyone["Attrition"] == "Yes"


def spark(values: pd.Series, years: pd.Series, how: str) -> list[float]:
    band = pd.cut(years, [-1, 1, 3, 5, 7, 10, 15, 100])
    return [float(v) for v in values.groupby(band, observed=False).agg(how).fillna(0)]


def against_company(here: float, overall: float) -> dict:
    """The real comparison available: this department against the whole company (the data has no dates)."""
    gap = (here - overall) * 100
    if abs(gap) < 0.05:
        return {"delta": "Same", "mood": "", "note": "as the company"}
    return {"delta": f"{'↑' if gap > 0 else '↓'} {abs(gap):.1f} pts", "mood": "bad" if gap > 0 else "good", "note": "vs company"}


c_staff = company[company["Attrition"] == "No"]
high_share, avg = len(high) / max(len(staff), 1), float(staff["Calibrated_Probability"].mean())
past = float(left.mean())
kpis = [
    {"label": "Current Employees", "value": f"{len(staff):,}", "icon": "people", "tone": "blue", "mood": "",
     "delta": f"{staff['YearsAtCompany'].median():.0f} years" if whole else f"{len(staff) / len(c_staff):.0%}",
     "note": "median tenure" if whole else "of all current staff", "spark": spark(staff["Calibrated_Probability"], staff["YearsAtCompany"], "size")},
    {"label": "High Risk", "value": f"{len(high):,}", "icon": "alert", "tone": "green",
     "spark": spark(staff["Risk_Level"] == "High", staff["YearsAtCompany"], "mean"),
     **({"delta": f"{high_share:.1%}", "mood": "", "note": "of current staff"} if whole
        else against_company(high_share, float((c_staff["Risk_Level"] == "High").mean())))},
    {"label": "Past Attrition", "value": f"{past:.1%}", "icon": "exit", "tone": "purple",
     "spark": spark(left, everyone["YearsAtCompany"], "mean"),
     **({"delta": f"{int(left.sum()):,} left", "mood": "", "note": f"of {len(everyone):,} on record"} if whole
        else against_company(past, float((company["Attrition"] == "Yes").mean())))},
    {"label": "Average Score", "value": f"{avg:.1%}", "icon": "gauge", "tone": "amber",
     "spark": spark(staff["Calibrated_Probability"], staff["YearsAtCompany"], "mean"),
     **({"delta": f"{staff['Calibrated_Probability'].median():.1%}", "mood": "", "note": "median score"} if whole
        else against_company(avg, float(c_staff["Calibrated_Probability"].mean())))},
]

# Everyone on record, so the two lines compare like with like: who left against what the model scored.
groupings = {
    "Tenure": pd.cut(everyone["YearsAtCompany"], [-1, 1, 3, 5, 7, 10, 15, 100], labels=["0–1y", "2–3", "4–5", "6–7", "8–10", "11–15", "16+"]),
    "Salary": pd.cut(everyone["MonthlyIncome"], [0, 2500, 4000, 6000, 9000, 14000, 1e9], labels=["<$2.5K", "2.5–4K", "4–6K", "6–9K", "9–14K", "14K+"]),
    "Commute": pd.cut(everyone["DistanceFromHome"], [0, 2, 5, 10, 15, 20, 100], labels=["1–2mi", "3–5", "6–10", "11–15", "16–20", "21+"]),
    "Satisfaction": everyone["JobSatisfaction"].map({1: "1 Low", 2: "2", 3: "3", 4: "4 High"}),
}
trends = {}
for name, g in groupings.items():
    t = pd.DataFrame({"g": g, "left": left, "p": everyone["Calibrated_Probability"]}).groupby("g", observed=True).agg(
        actual=("left", "mean"), model=("p", "mean"), n=("left", "size"))
    trends[name] = [{"x": str(i), "actual": float(r.actual), "model": float(r.model), "n": int(r.n)} for i, r in t.iterrows()]

roles = high["JobRole"].value_counts()
# A role keeps its colour when the model or department changes; other roles take whatever is free.
fixed = {"Laboratory Technician": 0, "Sales Executive": 1, "Sales Representative": 2, "Research Scientist": 3}
free = [c for c in range(4) if c not in [fixed.get(r) for r in roles.head(4).index]]
slices = [{"name": str(k), "count": int(v), "color": fixed[k] if k in fixed else free.pop(0)} for k, v in roles.head(4).items()]
if len(roles) > 4:
    slices.append({"name": f"Other ({len(roles) - 4} roles)", "count": int(roles.iloc[4:].sum()), "color": 4})

centre, side = st.columns([3, 1], gap="small")
with centre:
    register("home")(key="home", on_act_change=listen("home"), data={
        "departments": common.departments(), "department": department, "kpis": kpis, "trends": trends, "slices": slices,
        "people": common.people_records(staff.nlargest(5, "Calibrated_Probability")),
    })
with side:
    register("assistant")(key="assistant", on_act_change=listen("assistant"), data={
        "chat": st.session_state.get("chat", []), "insight": overtime_insight(everyone)})
