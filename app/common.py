"""Shared state, cached model access and small UI helpers for the dashboard pages."""
from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from app.components import register
from src.data import load_hr_data
from src.explainability import CalibratedAgeExcludedExplainer
from src.model import (DEFAULT_ENGINE, ENGINES, explain_employee_risk,
                       generate_employee_risk_scores, get_engine_model, prepare_calibrated_features)
from src.performance import evaluate_engine
from src.rf_engine import RandomForestTreeShapExplainer

ROOT = Path(__file__).resolve().parents[1]
ALL = "All departments"
TIERS = ["High", "Medium", "Low"]
HIGH_CUT, MEDIUM_CUT = 0.25, 0.16   # same tiers as src.model.generate_employee_risk_scores


# ---------------------------------------------------------------- model access
@st.cache_data(show_spinner="Scoring employees…")
def scored_employees(engine: str) -> pd.DataFrame:
    return generate_employee_risk_scores(load_hr_data(), engine=engine)


@st.cache_resource(show_spinner=False)
def explainer_for(engine: str):
    X, _ = prepare_calibrated_features(load_hr_data())
    if engine == "rf":
        return RandomForestTreeShapExplainer(model=get_engine_model("rf"), background_data=X.sample(300, random_state=42))
    return CalibratedAgeExcludedExplainer(model=get_engine_model("lr"), background_data=X)


@st.cache_data(show_spinner="Explaining this score…", max_entries=500)
def explanation(employee_id: str, engine: str) -> Dict[str, Any]:
    df = scored_employees(engine)
    X, _ = prepare_calibrated_features(df[df["Employee_Display_ID"] == employee_id])
    np.random.seed(42)   # Kernel SHAP samples at random; a fixed seed keeps the bars the same every time
    return explainer_for(engine).explain_instance(X.iloc[[0]], top_k=32)


@st.cache_data(show_spinner="Finding the main drivers…")
def global_drivers(engine: str, top_n: int = 10) -> pd.DataFrame:
    np.random.seed(42)
    return explainer_for(engine).get_global_importance(top_n=top_n)


@st.cache_data(show_spinner="Evaluating on the holdout…")
def evaluation(engine: str) -> Dict[str, Any]:
    return evaluate_engine(engine)


def predict(engine: str, record: Dict[str, Any]) -> float:
    X, _ = prepare_calibrated_features(pd.DataFrame([record]))
    return float(get_engine_model(engine).predict_proba(X)[0, 1])


def tier(p: float) -> str:
    return "High" if p >= HIGH_CUT else "Medium" if p >= MEDIUM_CUT else "Low"


# ---------------------------------------------------------------- shared state
def engine() -> str:
    return st.session_state.get("engine", DEFAULT_ENGINE)


def departments() -> List[str]:
    return [ALL, *sorted(load_hr_data()["Department"].unique())]


def scope() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(every record, current staff) for the chosen department. Past rates use the first,
    anything about risk uses the second, so people who already left are never listed as at risk."""
    df = scored_employees(engine())
    dept = st.session_state.get("department", ALL)
    if dept != ALL:
        df = df[df["Department"] == dept]
    return df, df[df["Attrition"] == "No"]


# ---------------------------------------------------------------- UI helpers
def _set_department() -> None:
    st.session_state["department"] = st.session_state["department_pick"]


def page_header(title: str, lede: str, filterable: bool = True) -> None:
    text, picker = st.columns([3, 1], vertical_alignment="center")
    with text:
        st.title(title, anchor=False)
        st.html(f'<p class="lede">{escape(lede)}</p>')
    if filterable:
        # "department" outlives page changes; the widget's own key does not, so it is refilled each run.
        st.session_state["department_pick"] = st.session_state.get("department", ALL)
        picker.selectbox("Department", departments(), key="department_pick", on_change=_set_department,
                         label_visibility="collapsed")


def stats(items: List[tuple[str, str, str]]) -> None:
    st.html('<div class="stats">' + "".join(
        f'<div><div class="k">{escape(k)}</div><div class="v">{escape(v)}</div><div class="n">{escape(n)}</div></div>'
        for k, v, n in items) + "</div>")


def people_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    return [{"id": r.Employee_Display_ID, "role": r.JobRole, "dept": r.Department, "years": int(r.YearsAtCompany),
             "risk": float(r.Calibrated_Probability), "level": r.Risk_Level} for r in df.itertuples()]


def people_list(df: pd.DataFrame, key: str, selected: Optional[str], on_pick) -> None:
    register("people_list")(key=key, data={"people": people_records(df), "selected": selected},
                            on_selected_change=on_pick)


def bars(rows: List[Dict[str, Any]], key: str, maximum: float, legend: Optional[List[Dict[str, str]]] = None) -> None:
    register("bars")(key=key, data={"rows": rows, "legend": legend or [], "max": float(maximum) or 1.0})


def driver_bars(n: int, key: str) -> None:
    top = global_drivers(engine()).head(n)
    pts = top["mean_abs_prob_impact"] * 100
    simple_bars(top["display_feature"], pts, [f"{v:.1f}" for v in pts], key=key,
                hints=[f"Moves a score by {v:.1f} points on average" for v in pts])


def simple_bars(labels, values, displays, key: str, hints=None, maximum: Optional[float] = None) -> None:
    rows = [{"label": str(l), "display": d, "segments": [{"name": str(l), "value": float(v), "tone": "accent"}],
             **({"hint": h} if h else {})}
            for l, v, d, h in zip(labels, values, displays, hints or [None] * len(list(labels)))]
    bars(rows, key, maximum or max([r["segments"][0]["value"] for r in rows], default=1.0))


_OUT_OF_4 = {"EnvironmentSatisfaction", "JobInvolvement", "JobSatisfaction", "RelationshipSatisfaction",
             "WorkLifeBalance", "PerformanceRating"}


def _value_text(feature: str, value: Any) -> str:
    if feature == "MonthlyIncome":
        return f"${float(value):,.0f}"
    if feature in _OUT_OF_4:
        return f"{int(value)} of 4"
    if feature == "Overtime_LowWLB":
        return "Yes" if int(value) else "No"
    if isinstance(value, str):
        return value.replace("Travel_", "Travels ").replace("Non-Travel", "No travel").lower().capitalize() \
            if feature == "BusinessTravel" else value
    return f"{float(value):,.2f}".rstrip("0").rstrip(".")


def _years(n: Any) -> str:
    return f"{int(n)} year{'' if int(n) == 1 else 's'}"


def profile(row: pd.Series, all_staff: pd.DataFrame, key: str) -> None:
    """Employee profile: score, SHAP drivers that add up to the model's estimate, and next steps."""
    eng = engine()
    exp = explanation(row["Employee_Display_ID"], eng)
    # Strongest six raising and four lowering; the rest is summed so the bars add up to the estimate.
    ranked = sorted(exp["all_attributions"], key=lambda a: a["impact_pct_points"], reverse=True)
    shown = [a for a in ranked[:6] if a["impact_pct_points"] > 0] + [a for a in ranked[-4:] if a["impact_pct_points"] < 0]
    drivers = [{"name": a["feature"], "value": _value_text(a["raw_feature"], a["feature_value"]),
                "impact": float(a["impact_pct_points"])} for a in shown]
    model_prob, base = float(exp["predicted_probability"]), float(exp["base_value_probability"])
    register("profile")(key=key, data={
        "id": row["Employee_Display_ID"], "role": row["JobRole"], "dept": row["Department"],
        "score": float(row["Calibrated_Probability"]), "level": row["Risk_Level"],
        "facts": [{"label": "Monthly salary", "value": f"${int(row['MonthlyIncome']):,}"},
                  {"label": "Tenure", "value": _years(row["YearsAtCompany"])},
                  {"label": "Overtime", "value": str(row["OverTime"])},
                  {"label": "Job satisfaction", "value": f"{int(row['JobSatisfaction'])} of 4"},
                  {"label": "Last promotion", "value": _years(row["YearsSinceLastPromotion"]) + " ago"}],
        "base": base, "modelProb": model_prob, "engine": ENGINES[eng]["short"],
        "drivers": drivers, "rest": (model_prob - base) * 100 - sum(d["impact"] for d in drivers),
        "actions": [str(a) for a in explain_employee_risk(row, all_staff)["recommended_actions"]],
    })

