"""RetainIQ dashboard entry point:  streamlit run app/main.py --server.address localhost

Pages live in app/views, TypeScript components in app/frontend (compiled to app/components/bundles),
styles in app/theme.css and .streamlit/config.toml.
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import actions, common  # noqa: E402
from app.components import register  # noqa: E402
from src.model import ENGINES  # noqa: E402

st.set_page_config(page_title="RetainIQ", page_icon=":material/groups:", layout="wide", initial_sidebar_state="auto")
st.logo(Path(__file__).with_name("logo.svg"), size="large")
st.html(Path(__file__).with_name("theme.css"))

page = st.navigation([
    st.Page("views/overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page("views/employees.py", title="Employees", icon=":material/group:"),
    st.Page("views/insights.py", title="Insights", icon=":material/monitoring:"),
    st.Page("views/model.py", title="Model", icon=":material/verified_user:"),
])
actions.run_pending()

eng = common.engine()
staff = common.scored_employees(eng)
staff = staff[staff["Attrition"] == "No"].sort_values("Calibrated_Probability", ascending=False)
with st.container(key="topbar"):
    register("topbar")(key="top", on_act_change=actions.listen("top"), data={
        "people": common.people_records(staff), "pages": actions.PAGES, "engine": eng,
        "engines": [{"id": k, "name": v["short"]} for k, v in ENGINES.items()]})

with st.sidebar:
    recall = common.evaluation(eng)["at_operating_threshold"]["recall"]
    st.html(f'<div class="side-card"><strong>{ENGINES[eng]["short"]}</strong><span>Model in use</span>'
            f'<div class="side-meter"><i style="width:{recall:.0%}"></i></div><b>{recall:.0%} of leavers caught in testing</b></div>'
            '<div class="side-user"><span class="side-avatar">HR</span><div><strong>HR Workspace</strong>'
            '<span>For support only. Never for discipline, pay cuts, hiring or dismissal.</span></div></div>')

with st.container(key="home_page" if page.title == "Overview" else "panel"):
    page.run()
