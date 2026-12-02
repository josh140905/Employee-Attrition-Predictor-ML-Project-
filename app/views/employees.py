import numpy as np
import streamlit as st

from app import common

everyone, staff = common.scope()
eng = common.engine()
common.page_header("Employees", "Find someone, see why they scored as they did, and test what might help.")


def remember_pick() -> None:
    picked = st.session_state["people"].selected
    if picked:
        st.session_state["employee_id"] = picked


ids = set(staff["Employee_Display_ID"])
if st.session_state.get("employee_id") not in ids:   # first visit, or a department change
    st.session_state["employee_id"] = staff.loc[staff["Calibrated_Probability"].idxmax(), "Employee_Display_ID"]
chosen = st.session_state["employee_id"]

roster, detail = st.columns([1, 1.25], gap="large")
with roster:
    common.people_list(staff, key="people", selected=chosen, on_pick=remember_pick)
    export = staff[["Employee_Display_ID", "Department", "JobRole", "YearsAtCompany", "Calibrated_Probability", "Risk_Level"]]
    st.download_button("Download list (CSV)", export.to_csv(index=False), "employees_by_risk.csv", "text/csv",
                       icon=":material/download:")

row = staff.loc[staff["Employee_Display_ID"] == chosen].iloc[0]
with detail:
    why, what_if = st.tabs(["Profile", "What if"])
    with why:
        common.profile(row, common.scored_employees(eng), key="profile")

    with what_if:
        st.header(f"What if for {chosen}", anchor=False)
        st.caption("The model's estimate after a change. It shows association, not a guaranteed effect.")
        a, b = st.columns(2, gap="medium")
        overtime = a.toggle("Works overtime", value=row["OverTime"] == "Yes", key=f"ot_{chosen}")
        promote = b.toggle("Promote one level", key=f"promo_{chosen}",
                           help="Raises job level by one and resets years since last promotion.")
        raise_pct = a.slider("Salary increase", 0, 40, 0, 5, format="%d%%", key=f"pay_{chosen}")
        distance = b.slider("Commute (miles)", 1, 35, int(row["DistanceFromHome"]), key=f"dist_{chosen}")
        satisfaction = a.slider("Job satisfaction (1–4)", 1, 4, int(row["JobSatisfaction"]), key=f"js_{chosen}")
        balance = b.slider("Work-life balance (1–4)", 1, 4, int(row["WorkLifeBalance"]), key=f"wlb_{chosen}")

        base = row.to_dict()
        changed = {**base, "OverTime": "Yes" if overtime else "No", "DistanceFromHome": distance,
                   "JobSatisfaction": satisfaction, "WorkLifeBalance": balance}
        if raise_pct:
            changed["MonthlyIncome"] = int(base["MonthlyIncome"] * (1 + raise_pct / 100))
            changed["PercentSalaryHike"] = min(30, int(base["PercentSalaryHike"]) + raise_pct)
        if promote:
            changed.update(YearsSinceLastPromotion=0, JobLevel=min(5, int(base["JobLevel"]) + 1))
        # Move the out-of-sample score by the change the model predicts.
        before = float(row["Calibrated_Probability"])
        after = float(np.clip(before + common.predict(eng, changed) - common.predict(eng, base), 0, 1))
        m1, m2, m3 = st.columns(3)
        m1.metric("Now", f"{before:.1%}")
        m2.metric("After", f"{after:.1%}", f"{(after - before) * 100:+.1f} pts" if abs(after - before) >= 0.0005 else None,
                  delta_color="inverse")
        m3.metric("Risk level", common.tier(after))
