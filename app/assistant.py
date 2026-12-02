"""Keyword answers for the assistant panel. Every answer is computed from the dataset and the model in use;
there is no language model and nothing leaves this machine."""
from __future__ import annotations

import re

import pandas as pd

from app import common
from src.model import ENGINES

HELP = ("I can answer about: an employee ID (like EMP-2021), a department or job role, overtime, "
        "who is most at risk, what drives risk, past attrition, or how accurate the model is.")


def _group(name: str, df: pd.DataFrame) -> str:
    staff = df[df["Attrition"] == "No"]
    high = int((staff["Risk_Level"] == "High").sum())
    return (f"{name}: {len(staff):,} current employees, {high} at high risk ({high / max(len(staff), 1):.0%}). "
            f"Past attrition was {(df['Attrition'] == 'Yes').mean():.0%}.")


def overtime_insight(df: pd.DataFrame) -> str:
    left = (df["Attrition"] == "Yes").groupby(df["OverTime"]).mean()
    yes, no = float(left.get("Yes", 0)), float(left.get("No", 0))
    return (f"{yes:.0%} of employees working overtime left, compared with {no:.0%} of those who did not. "
            + ("Workload is a good first conversation." if yes > no else "Overtime does not stand out here."))


def answer(question: str) -> str:
    q = question.lower()
    df = common.scored_employees(common.engine())
    staff = df[df["Attrition"] == "No"]
    words = lambda *ws: any(re.search(rf"\b{w}", q) for w in ws)

    m = re.search(r"\bemp[-\s]?(\d{1,4})\b", q)
    if m:
        row = df[df["Employee_Display_ID"] == f"EMP-{int(m[1]):04d}"]
        if row.empty:
            return f"I can't find EMP-{int(m[1]):04d} in the data."
        r = row.iloc[0]
        if r["Attrition"] == "Yes":
            return f"{r['Employee_Display_ID']} ({r['JobRole']}) has already left, so there is no current risk to act on."
        exp = common.explanation(r["Employee_Display_ID"], common.engine())
        up = sorted(exp["all_attributions"], key=lambda a: -a["impact_pct_points"])[:3]
        up = [a["feature"] for a in up if a["impact_pct_points"] > 0]
        return (f"{r['Employee_Display_ID']} ({r['JobRole']}) scores {r['Calibrated_Probability']:.1%}, {r['Risk_Level'].lower()} risk."
                + (f" Main factors raising it: {', '.join(up)}." if up else ""))
    for col in ("JobRole", "Department"):
        for name in df[col].unique():
            if re.search(rf"\b{re.escape(name.lower())}s?\b", q) or (name == "Human Resources" and words(r"hr\b")):
                return _group(name, df[df[col] == name])
    if words("sales"):
        return _group("Sales", df[df["Department"] == "Sales"])
    if words("overtime", "workload"):
        return overtime_insight(df)
    if words("accura", "recall", "precision", "f1", "model", "perform", "trust", "reliab"):
        ev = common.evaluation(common.engine())
        op = ev["at_operating_threshold"]
        return (f"{ENGINES[common.engine()]['short']} caught {op['tp']} of {ev['n_leavers']} leavers in the test group "
                f"({op['recall']:.0%} recall), and {op['precision']:.0%} of its alerts were right. F1 is {op['f1']:.2f}.")
    if words("driv", "why", "factor", "cause", "reason", "shap"):
        top = common.global_drivers(common.engine()).head(4)["display_feature"]
        return f"What moves scores most: {', '.join(map(str, top))}. These are associations, not proven causes."
    if words("attrition", "turnover", "left", "leavers"):
        left = int((df["Attrition"] == "Yes").sum())
        return f"{left:,} of {len(df):,} employees on record left ({left / len(df):.1%})."
    if words("who", "risk", "highest", "top", "worst"):
        top = staff.nlargest(3, "Calibrated_Probability")
        return "Highest scores: " + ", ".join(f"{r.Employee_Display_ID} ({r.Calibrated_Probability:.0%})" for r in top.itertuples()) + \
            f". In all, {int((staff['Risk_Level'] == 'High').sum())} current employees are at high risk."
    return HELP
