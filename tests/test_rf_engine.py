"""Random Forest engine (spec: RF + SHAP) and the holdout evaluation behind the Model Performance page."""
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from src.data import load_hr_data
from src.explainability import CalibratedAgeExcludedExplainer
from src.model import (HOLDOUT_TEST_SIZE, SPLIT_RANDOM_STATE, generate_employee_risk_scores,
                       get_engine_model, load_primary_calibrated_model, prepare_calibrated_features)
from src.performance import evaluate_engine
from src.rf_engine import RF_ENGINE_FILENAME, RandomForestTreeShapExplainer

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def X_all():
    X, _ = prepare_calibrated_features(load_hr_data())
    return X


def test_rf_engine_uses_same_32_inputs_without_protected_attributes(X_all):
    rf = get_engine_model("rf")
    cols = list(rf.feature_names_in_)
    assert cols == list(X_all.columns) and len(cols) == 32
    assert not {"Age", "Gender", "MaritalStatus"} & set(cols)
    assert rf.steps[-1][1].get_params()["class_weight"] is None


def test_rf_is_never_the_primary_model():
    with pytest.raises(PermissionError):
        load_primary_calibrated_model(RF_ENGINE_FILENAME)


def test_treeshap_explanations_are_exact_and_match_lr_format(X_all):
    rf_exp = RandomForestTreeShapExplainer(get_engine_model("rf"), X_all.sample(100, random_state=0))
    lr_exp = CalibratedAgeExcludedExplainer(model=get_engine_model("lr"), background_data=X_all)
    for i in (0, 42, 900):
        r = rf_exp.explain_instance(X_all.iloc[[i]], top_k=4)
        assert r["approximation_error"] < 1e-6
        assert len(r["all_attributions"]) == 32
    lr_keys = set(lr_exp.explain_instance(X_all.iloc[[0]], top_k=4, nsamples=50))
    assert lr_keys == set(r)
    g = rf_exp.get_global_importance(top_n=5)
    assert list(g.columns) == ["raw_feature", "display_feature", "mean_abs_prob_impact", "relative_importance_%"]


def test_rf_dashboard_scores_are_out_of_sample(X_all):
    df = load_hr_data()
    y = (df["Attrition"] == "Yes").astype(int).to_numpy()
    _, ite = train_test_split(np.arange(len(df)), test_size=HOLDOUT_TEST_SIZE,
                              random_state=SPLIT_RANDOM_STATE, stratify=y)
    scored = generate_employee_risk_scores(df, engine="rf")
    direct = get_engine_model("rf").predict_proba(X_all.iloc[ite])[:, 1].round(4)
    assert np.allclose(scored["Calibrated_Probability"].to_numpy()[ite], direct)
    assert (scored["Score_Source"] != "Production model").all()


def test_lr_holdout_evaluation_reproduces_frozen_results():
    ev = evaluate_engine("lr", with_curves=False)
    ref = json.loads((ROOT / "reports" / "experiments" / "final_holdout_metrics.json").read_text())["baseline_model"]
    op, ref_op = ev["at_operating_threshold"], ref["at_day2_threshold_0_16"]
    assert ev["n_holdout"] == 294 and ev["n_leavers"] == 47
    assert [op[k] for k in ("tp", "fp", "fn", "tn")] == [ref_op[k] for k in ("tp", "fp", "fn", "tn")]
    assert ev["roc_auc"] == pytest.approx(ref_op["roc_auc"], abs=1e-4)
    assert ev["pr_auc"] == pytest.approx(ref_op["pr_auc"], abs=1e-4)
    for g, v in ref["subgroups_at_day2_threshold"].items():
        assert ev["subgroups"][g]["fnr"] == pytest.approx(v["fnr"], abs=1e-4)


def test_rf_holdout_evaluation_is_complete():
    ev = evaluate_engine("rf")
    assert ev["at_operating_threshold"]["threshold"] < 0.5   # chosen on training OOF, not the 0.5 default
    assert len(ev["probabilities"]) == 294 and sum(ev["y_true"]) == 47
    for k in ("recall", "f1", "roc_auc", "pr_auc"):
        lo, hi = ev["ci_95"][k]
        assert 0 <= lo <= hi <= 1
