"""Every dashboard page renders under both engines, and the compiled components are present."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"


def open_page(page: str, **state) -> AppTest:
    at = AppTest.from_file(str(APP / "main.py"), default_timeout=180)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    return at.switch_page(f"views/{page}.py").run()


@pytest.mark.parametrize("engine", ["lr", "rf"])
@pytest.mark.parametrize("page", ["overview", "employees", "insights", "model"])
def test_page_renders(page, engine):
    at = open_page(page, engine=engine)
    assert not at.exception
    if page != "overview":   # the Overview heading is drawn by its TypeScript component
        assert at.title[0].value.lower() == page


@pytest.mark.parametrize("page", ["overview", "employees", "insights", "model"])
def test_smallest_department_renders(page):
    assert not open_page(page, department="Human Resources").exception


def test_what_if_changes_the_estimate():
    at = open_page("employees", employee_id="EMP-2021")   # works overtime, satisfaction 1 of 4
    now = {m.label: m.value for m in at.metric}
    assert now["Now"] == now["After"]
    at.toggle(key="ot_EMP-2021").set_value(False)
    at.slider(key="js_EMP-2021").set_value(4).run()
    after = {m.label: m.value for m in at.metric}
    assert float(after["After"].rstrip("%")) < float(after["Now"].rstrip("%"))


def test_hypothetical_profile_is_scored():
    at = AppTest.from_string("from app.actions import estimate_form\nestimate_form()", default_timeout=180).run()
    at.button[0].click().run()
    assert not at.exception
    assert "Estimated risk" in [m.label for m in at.metric]


def test_component_requests_are_carried_out():
    at = open_page("insights", department="Sales")
    at.session_state["todo"] = {"type": "engine", "value": "rf"}
    assert not at.run().exception
    assert at.session_state["engine"] == "rf"
    at.session_state["todo"] = {"type": "open", "value": "EMP-2021"}
    assert not at.run().exception
    assert at.title[0].value == "Employees" and at.session_state["employee_id"] == "EMP-2021"
    at.session_state["todo"] = {"type": "page", "value": "../secrets"}   # unknown requests are ignored
    assert not at.run().exception


@pytest.fixture(scope="module")
def staff():
    from app import common
    df = common.scored_employees("lr")
    return df[df["Attrition"] == "No"]


def test_assistant_ranks_in_the_direction_asked(staff):
    from app.assistant import answer, respond
    safest = staff.loc[staff["Calibrated_Probability"].idxmin(), "Employee_Display_ID"]
    riskiest = staff.loc[staff["Calibrated_Probability"].idxmax(), "Employee_Display_ID"]
    first, ctx = respond("which employee has the lowest risk out of all departments")
    assert safest in first and riskiest not in first
    second, ctx = respond("i ask low risk", ctx)
    assert safest in second and riskiest not in second
    third, _ = respond("and in HR?", ctx)
    assert "Human Resources" in third and "low risk" in third
    assert riskiest in answer("who is most at risk") and safest in answer("who is least likely to leave")
    assert "balance 1 of 4" in answer("who has the worst work life balance")


def test_assistant_numbers_match_the_data(staff):
    from app.assistant import answer
    n = ((staff["OverTime"] == "Yes") & (staff["MonthlyIncome"] < 3000)).sum()
    assert answer("how many employees work overtime and earn under 3000").endswith(f": {n}.")
    n = ((staff["DistanceFromHome"] > 20) & (staff["Risk_Level"] == "High")).sum()
    assert f"{n} in all" in answer("employees with commute over 20 miles and high risk")
    pay = staff.loc[staff["JobRole"] == "Sales Executive", "MonthlyIncome"].mean()
    assert f"${pay:,.0f}" in answer("average salary of sales executives")
    assert f": {(staff['YearsAtCompany'] == 5).sum()}." in answer("count of employees with tenure 5 years")
    assert f"{(staff['YearsSinceLastPromotion'] >= 5).sum()} in all" in answer("which employees have not been promoted in 5 years")
    share = (staff["OverTime"] == "Yes").groupby(staff["Department"]).mean().idxmax()
    assert answer("which department has the most overtime").startswith(share)
    assert answer("which department has the highest attrition").startswith("Sales is highest")


def test_assistant_counts_and_averages_respect_lowest_and_highest(staff):
    from app.assistant import answer, respond
    low, high = staff[staff["Risk_Level"] == "Low"], staff[staff["Risk_Level"] == "High"]
    assert f": {len(low):,}." in answer("how many employees with the lowest risk ?")
    assert f": {len(high):,}." in answer("how many employees have the highest risk")
    assert f": {(high['Department'] == 'Sales').sum()}." in answer("number of people most likely to leave in sales")
    assert f"${high['MonthlyIncome'].mean():,.0f}" in answer("average salary of the highest risk employees")
    assert f"{len(low):,} of {len(staff):,}" in answer("what percentage of employees have the lowest risk")
    assert f": {(staff['JobSatisfaction'] == 1).sum()}." in answer("how many employees have the lowest job satisfaction")
    _, ctx = respond("how many employees with the lowest risk ?")
    assert f"{len(low):,} in all" in respond("who are they?", ctx)[0]
    assert "can't combine" in answer("average salary of the top 10 riskiest employees")


@pytest.mark.parametrize("question, expected", [
    ("Tell me about EMP-2021", "EMP-2021"), ("EMP-9999?", "can't find"), ("what if EMP-2021 stops overtime", "no overtime"),
    ("how is research & development doing", "Research & Development"), ("sales representatives", "Sales Representative"),
    ("does overtime matter?", "overtime"), ("does salary affect attrition", "by monthly salary"),
    ("how accurate is the model", "recall"), ("random forest vs logistic regression", "Random Forest:"),
    ("why are people leaving", "moves scores most"), ("averge salery by departmant", "Average monthly salary"),
    ("highest risk person in each department", "in each department"), ("how many women are high risk", "not model inputs"),
    ("who should we fire", "can't help"), ("how many people left in 2020", "no dates"), ("who has the most children", "didn't understand"), ("top 5 employees in sales", "Ranked by what"), ("how many job level 3 employees in sales", "job level exactly 3"), ("employees with risk 50%", "at least 50"), ("what is recall", "share of people who really left"),
    ("how many employees have children", "didn't understand"), ("who is the president", "didn't understand"), ("", "didn't understand"),
])
def test_assistant_answers_or_says_it_cannot(question, expected):
    from app.assistant import answer
    assert expected.lower() in answer(question).lower()


def test_shap_bars_add_up_to_the_model_estimate():
    from app import common
    for engine in ("lr", "rf"):
        e = common.explanation("EMP-2021", engine)
        total = e["base_value_probability"] + sum(a["impact_pct_points"] for a in e["all_attributions"]) / 100
        assert total == pytest.approx(e["predicted_probability"], abs=0.005)


def test_component_bundles_are_committed_with_the_app():
    for name in ("people_list", "profile", "bars", "topbar", "home", "assistant"):
        assert "export" in (APP / "components" / "bundles" / f"{name}.js").read_text()


def test_explanations_are_repeatable():
    from app import common
    first = common.explanation("EMP-0792", "lr")["all_attributions"]
    common.explanation.clear()
    assert common.explanation("EMP-0792", "lr")["all_attributions"] == first
