"""One place that carries out what the TypeScript components ask for (open a person, change model, ask…)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app import common
from app.assistant import respond
from src.model import ENGINES

PAGES = ["Overview", "Employees", "Insights", "Model"]


def listen(key: str):
    """Callback for a component's `act` trigger. It only stores the request; `run_pending` acts on it once."""
    def store() -> None:
        act = st.session_state[key].act
        if act:
            st.session_state["todo"] = act
    return store


def run_pending() -> None:
    todo = st.session_state.pop("todo", None)
    if not todo:
        return
    kind, value = todo.get("type"), str(todo.get("value") or "")
    staff = common.scored_employees(common.engine())
    if kind == "open" and value in set(staff["Employee_Display_ID"]):
        dept = staff.loc[staff["Employee_Display_ID"] == value, "Department"].iloc[0]
        if st.session_state.get("department", common.ALL) not in (common.ALL, dept):
            st.session_state["department"] = common.ALL   # otherwise the person would be filtered out
        st.session_state["employee_id"] = value
        st.switch_page("views/employees.py")
    elif kind == "page" and value in PAGES:
        st.switch_page(f"views/{value.lower()}.py")
    elif kind == "engine" and value in ENGINES:
        st.session_state["engine"] = value
    elif kind == "department" and value in common.departments():
        st.session_state["department"] = value
    elif kind == "ask" and value.strip():
        chat = st.session_state.setdefault("chat", [])
        text, st.session_state["chat_context"] = respond(value[:200], st.session_state.get("chat_context"))
        chat.append({"q": value.strip()[:200], "a": text})
        del chat[:-10]
    elif kind == "estimate":
        estimate_dialog()


@st.dialog("New estimate", width="large")
def estimate_dialog() -> None:
    estimate_form()


def estimate_form() -> None:
    st.caption("Scores a hypothetical employee profile, for planning roles and workloads. Do not use it to screen job "
               "applicants. Anything not listed here uses the typical value in the data.")
    eng = common.engine()
    data = common.scored_employees(eng)
    with st.form("custom", border=False):
        c1, c2, c3 = st.columns(3, gap="medium")
        pairs = data[["Department", "JobRole"]].drop_duplicates().sort_values(["Department", "JobRole"])
        role_pick = c1.selectbox("Role", [f"{r.JobRole} · {r.Department}" for r in pairs.itertuples()])
        salary = c1.number_input("Monthly salary ($)", 1000, 25000, 5500, 250)
        travel = c1.selectbox("Business travel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"],
                              format_func={"Travel_Rarely": "Rarely", "Travel_Frequently": "Often", "Non-Travel": "None"}.get)
        tenure = c2.slider("Years at company", 0, 30, 2)
        promo = c2.slider("Years since last promotion", 0, 15, 0)
        miles = c2.slider("Commute (miles)", 1, 35, 8, key="custom_miles")
        sat = c3.slider("Job satisfaction (1–4)", 1, 4, 3)
        wlb = c3.slider("Work-life balance (1–4)", 1, 4, 3)
        ot = c3.toggle("Works overtime")
        submitted = st.form_submit_button("Estimate risk", type="primary")
    if submitted:
        record = {c: (int(round(data[c].median())) if pd.api.types.is_integer_dtype(data[c]) else data[c].median())
                  if pd.api.types.is_numeric_dtype(data[c]) else data[c].mode().iloc[0] for c in data.columns}
        role, dept = role_pick.split(" · ")
        record.update(JobRole=role, Department=dept, MonthlyIncome=salary, BusinessTravel=travel,
                      OverTime="Yes" if ot else "No", DistanceFromHome=miles, YearsAtCompany=tenure,
                      YearsSinceLastPromotion=min(promo, tenure), JobSatisfaction=sat, WorkLifeBalance=wlb,
                      YearsInCurrentRole=min(record["YearsInCurrentRole"], tenure),
                      YearsWithCurrManager=min(record["YearsWithCurrManager"], tenure),
                      TotalWorkingYears=max(record["TotalWorkingYears"], tenure))
        p = common.predict(eng, record)
        r1, r2, _ = st.columns([1, 1, 2])
        r1.metric("Estimated risk", f"{p:.1%}")
        r2.metric("Risk level", common.tier(p))
