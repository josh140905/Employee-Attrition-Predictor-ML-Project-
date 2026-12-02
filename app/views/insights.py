import pandas as pd
import streamlit as st

from app import common

everyone, staff = common.scope()
common.page_header("Insights", "What drives risk across the company, and where it has shown up before.")

a, b = st.columns(2, gap="large")
with a:
    st.header("What moves the scores most", anchor=False)
    st.caption("Average SHAP effect on risk, up or down, in percentage points. Company-wide.")
    common.driver_bars(10, key="drivers")
with b:
    st.header("High-risk share by role", anchor=False)
    st.caption("Current employees at 25% risk or more. Small roles swing easily, so check the count.")
    roles = staff.groupby("JobRole")["Risk_Level"].agg(n="size", high=lambda s: int((s == "High").sum()))
    roles["share"] = roles["high"] / roles["n"]
    roles = roles.sort_values("share", ascending=False)
    common.simple_bars(roles.index, roles["share"], [f"{v:.0%}" for v in roles["share"]], key="roles",
                       hints=[f"{r.high} of {r.n} employees" for r in roles.itertuples()])

st.divider()
st.header("Where people have left before", anchor=False)
st.caption("Recorded attrition rate, including everyone who has left. These are facts from the data, not predictions.")


groupings = {
    "Overtime": everyone["OverTime"].map({"Yes": "Overtime", "No": "No overtime"}),
    "Years at company": pd.cut(everyone["YearsAtCompany"], [-1, 2, 5, 10, 100], labels=["0–2", "3–5", "6–10", "11+"]),
    "Job satisfaction": everyone["JobSatisfaction"].map({1: "1 Low", 2: "2 Medium", 3: "3 High", 4: "4 Very high"}),
}
tables = {name: (everyone["Attrition"] == "Yes").groupby(g, observed=True).agg(["mean", "sum", "size"])
          for name, g in groupings.items()}
longest = max(t["mean"].max() for t in tables.values())   # one scale, so the three charts compare fairly
for col, (name, t) in zip(st.columns(3, gap="large"), tables.items()):
    with col:
        st.subheader(name, anchor=False)
        common.simple_bars(t.index, t["mean"], [f"{v:.0%}" for v in t["mean"]], key=f"past_{name}", maximum=longest,
                           hints=[f"{int(r['sum'])} of {int(r['size'])} left" for _, r in t.iterrows()])

st.divider()
p1, p2 = st.columns(2, gap="large")
with p1:
    st.header("What managers can do", anchor=False)
    st.markdown("- **Overtime:** cap long stretches and rebalance work early.\n"
                "- **First two years:** pair new hires with a mentor and check in at 90 days.\n"
                "- **Pay:** review roles with a high share of risk against market rates.\n"
                "- **Growth:** hold a career conversation after four years without a promotion.")
with p2:
    st.header("Replacement cost planner", anchor=False)
    high = staff[staff["Risk_Level"] == "High"]
    if high.empty:
        st.info("No high-risk employees in this department.")
    else:
        most = min(40, len(high))
        kept = st.slider("High-risk employees who stay", 0, most, min(10, most))
        unit = high["MonthlyIncome"].mean() * 18
        st.metric("Replacement cost avoided", f"${kept * unit:,.0f}")
        st.caption(f"Illustrative: assumes replacing someone costs 1.5 times annual salary (${unit:,.0f} on average here) "
                   "and that they would otherwise have left.")
