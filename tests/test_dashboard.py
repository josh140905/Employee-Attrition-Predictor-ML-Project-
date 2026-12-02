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


@pytest.mark.parametrize("question, expected", [
    ("Tell me about EMP-2021", "EMP-2021"), ("EMP-9999?", "can't find"), ("how is research & development doing", "Research & Development:"),
    ("sales representatives", "Sales Representative:"), ("does overtime matter?", "overtime"), ("how accurate is the model", "recall"),
    ("who is most at risk", "Highest scores"), ("what drives risk", "moves scores most"), ("hello", "I can answer about"),
])
def test_assistant_answers_from_the_data(question, expected):
    from app.assistant import answer
    assert expected in answer(question)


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
