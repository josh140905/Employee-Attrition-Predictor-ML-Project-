"""Second-dataset experiment runs end to end on data with the Kaggle aug_train.csv schema.

The real file needs a Kaggle login, so this uses a small synthetic stand-in with the same
columns, value formats and missing values. It checks the pipeline, not the real results.
"""
import json

import numpy as np
import pandas as pd
import pytest

from src.job_change_experiment import EXCLUDED, build_features, main, run_experiment


def fake_aug_train(n=600, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cdi = rng.uniform(0.45, 0.95, n).round(3)
    exp = rng.choice(["<1"] + [str(i) for i in range(1, 21)] + [">20", "nan"], n)
    size = rng.choice(["<10", "10/49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+", "nan"], n)
    logit = -1.2 + 4 * (0.7 - cdi) + 0.6 * (size == "nan")
    target = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    nan = "nan"   # replaced by real NaN below, as pandas reads blank cells in the Kaggle CSV
    df = pd.DataFrame({
        "enrollee_id": np.arange(n),
        "city": rng.choice([f"city_{i}" for i in range(20)], n),
        "city_development_index": cdi,
        "gender": rng.choice(["Male", "Female", "Other", nan], n),
        "relevent_experience": rng.choice(["Has relevent experience", "No relevent experience"], n),
        "enrolled_university": rng.choice(["no_enrollment", "Full time course", "Part time course", nan], n),
        "education_level": rng.choice(["Primary School", "High School", "Graduate", "Masters", "Phd", nan], n),
        "major_discipline": rng.choice(["STEM", "Business Degree", "Arts", "Humanities", "No Major", "Other", nan], n),
        "experience": exp,
        "company_size": size,
        "company_type": rng.choice(["Pvt Ltd", "Funded Startup", "Public Sector", "NGO", nan], n),
        "last_new_job": rng.choice(["never", "1", "2", "3", "4", ">4", nan], n),
        "training_hours": rng.integers(1, 337, n),
        "target": target,
    })
    return df.replace("nan", np.nan)


def test_features_exclude_identifiers_and_gender_and_keep_rows():
    df = fake_aug_train(200)
    X = build_features(df)
    assert len(X) == len(df)
    assert not set(EXCLUDED) & set(X.columns)
    assert X["experience_years"].dropna().between(0, 21).all()
    assert X["company_size_missing"].sum() == df["company_size"].isna().sum()


def test_experiment_runs_end_to_end(tmp_path):
    res = run_experiment(fake_aug_train(), out_dir=tmp_path, quick=True)
    assert set(res["models"]) == {"Logistic Regression", "Random Forest"}
    for m in res["models"].values():
        h = m["holdout"]
        assert 0 <= h["recall"] <= 1 and 0 <= h["f1"] <= 1
        assert h["roc_auc"] > 0.55   # the synthetic signal is learnable
    assert res["rf_shap_global_importance_pts"], res.get("shap_error")
    assert "gender" not in res["rf_shap_global_importance_pts"]
    for f in ["metrics.json", "report.md", "shap_global_importance.png"]:
        assert (tmp_path / f).exists()
    assert json.loads((tmp_path / "metrics.json").read_text())["n_rows"] == 600


def test_rejects_wrong_schema(tmp_path):
    with pytest.raises(ValueError):
        run_experiment(pd.DataFrame({"a": [1, 2]}), out_dir=tmp_path, quick=True)


def test_cli_explains_missing_file(tmp_path, capsys):
    assert main(["--data", str(tmp_path / "nope.csv")]) == 1
    assert "kaggle.com/datasets/arashnic" in capsys.readouterr().out
