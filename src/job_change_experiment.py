"""
Second experiment: "HR Analytics: Job Change of Data Scientists" (Kaggle, arashnic).

Question: does the IBM finding (Logistic Regression matches or beats Random Forest) hold on a
second, larger and messier HR dataset? Same method as the main project:
  - 80/20 stratified split (random_state=42); the 20% holdout is used once, at the end,
  - Logistic Regression baseline vs Random Forest (no class weights), tuned with 5-fold CV
    on the training split only,
  - alert threshold = F1-optimal threshold on training out-of-fold predictions,
  - recall / F1 first, plus ROC-AUC, PR-AUC, Brier,
  - SHAP (exact TreeSHAP) global drivers for the Random Forest.

Data (Kaggle login needed, so it is not bundled):
  https://www.kaggle.com/datasets/arashnic/hr-analytics-job-change-of-data-scientists
  Download and put `aug_train.csv` in data/ (or data/job_change/). Only aug_train.csv has the
  target; aug_test.csv is unlabeled and not used.

    python -m src.job_change_experiment [--data path/to/aug_train.csv] [--quick]

Writes reports/job_change/{metrics.json, report.md, shap_global_importance.png}.
Target: `target` = 1 if the candidate is looking for a job change (about 25% of rows).
`gender` is excluded from the model inputs (same responsible-AI policy as the IBM model);
`city` is replaced by `city_development_index` (123 city codes would mostly add noise);
`enrollee_id` is an identifier.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATHS = [PROJECT_ROOT / "data" / "aug_train.csv", PROJECT_ROOT / "data" / "job_change" / "aug_train.csv"]
OUT_DIR = PROJECT_ROOT / "reports" / "job_change"
SEED = 42
TARGET = "target"
EXCLUDED = ["enrollee_id", "gender", "city"]
EXPECTED_COLUMNS = {
    "enrollee_id", "city", "city_development_index", "gender", "relevent_experience",
    "enrolled_university", "education_level", "major_discipline", "experience",
    "company_size", "company_type", "last_new_job", "training_hours", "target",
}

# Ordered categories -> numbers (missing stays NaN and is imputed inside the pipeline)
EXPERIENCE_MAP = {"<1": 0, ">20": 21, **{str(i): i for i in range(1, 21)}}
LAST_NEW_JOB_MAP = {"never": 0, "1": 1, "2": 2, "3": 3, "4": 4, ">4": 5}
COMPANY_SIZE_MAP = {"<10": 1, "10/49": 2, "50-99": 3, "100-500": 4, "100-499": 4, "500-999": 5,
                    "1000-4999": 6, "5000-9999": 7, "10000+": 8}
EDUCATION_MAP = {"Primary School": 1, "High School": 2, "Graduate": 3, "Masters": 4, "Phd": 5}

NUMERIC = ["city_development_index", "training_hours", "experience_years",
           "years_since_last_job_change", "company_size_rank", "education_rank"]
CATEGORICAL = ["relevent_experience", "enrolled_university", "major_discipline", "company_type"]
MISSING_FLAGS = ["company_size", "company_type", "major_discipline", "experience", "last_new_job"]


def find_data(path: Optional[Path] = None) -> Optional[Path]:
    """--data path, else data/aug_train.csv, data/job_change/, or any data/<folder>/aug_train.csv
    (e.g. the unzipped Kaggle download, 'data/archive (1)/')."""
    if path:
        return Path(path) if Path(path).exists() else None
    for p in DEFAULT_PATHS + sorted((PROJECT_ROOT / "data").glob("*/aug_train.csv")):
        if p.exists():
            return p
    return None


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Kaggle columns into model-ready features (no target, no excluded columns)."""
    d = df.copy()
    for c in d.select_dtypes(include="object"):
        d[c] = d[c].astype(str).str.strip().replace({"nan": np.nan, "": np.nan})
    X = pd.DataFrame(index=d.index)
    X["city_development_index"] = pd.to_numeric(d["city_development_index"], errors="coerce")
    X["training_hours"] = pd.to_numeric(d["training_hours"], errors="coerce")
    X["experience_years"] = d["experience"].map(EXPERIENCE_MAP)
    X["years_since_last_job_change"] = d["last_new_job"].map(LAST_NEW_JOB_MAP)
    X["company_size_rank"] = d["company_size"].map(COMPANY_SIZE_MAP)
    X["education_rank"] = d["education_level"].map(EDUCATION_MAP)
    for c in CATEGORICAL:
        X[c] = d[c]
    for c in MISSING_FLAGS:            # missingness itself can carry signal (e.g. no employer listed)
        X[f"{c}_missing"] = d[c].isna().astype(float)
    return X


def preprocessor() -> ColumnTransformer:
    flags = [f"{c}_missing" for c in MISSING_FLAGS]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL),
        ("flag", "passthrough", flags),
    ])


def f1_optimal_threshold(y, p) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.85, 161):
        pred = p >= t
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return round(best_t, 3)


def holdout_metrics(y, p, thr) -> Dict[str, Any]:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": thr,
        "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp else 0.0,
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def run_experiment(df: pd.DataFrame, out_dir: Path = OUT_DIR, quick: bool = False,
                   source: str = "aug_train.csv") -> Dict[str, Any]:
    missing_cols = EXPECTED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Not the Kaggle aug_train.csv schema; missing columns: {sorted(missing_cols)}")
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    y = df[TARGET].astype(float).astype(int).to_numpy()
    X = build_features(df)
    assert not set(EXCLUDED) & set(X.columns), "excluded columns leaked into features"

    itr, ite = train_test_split(np.arange(len(df)), test_size=0.20, random_state=SEED, stratify=y)
    Xtr, Xte, ytr, yte = X.iloc[itr], X.iloc[ite], y[itr], y[ite]
    cv = StratifiedKFold(3 if quick else 5, shuffle=True, random_state=SEED)

    lr_search = GridSearchCV(
        Pipeline([("prep", preprocessor()), ("clf", LogisticRegression(max_iter=3000))]),
        {"clf__C": [0.01, 0.1, 1.0] if quick else [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]},
        scoring="average_precision", cv=cv, n_jobs=-1).fit(Xtr, ytr)
    rf_search = RandomizedSearchCV(
        Pipeline([("prep", preprocessor()), ("clf", RandomForestClassifier(random_state=SEED, n_jobs=1))]),
        {"clf__n_estimators": [100] if quick else [300, 500],
         "clf__max_depth": [6, 10, 14, None], "clf__min_samples_leaf": [1, 5, 10, 25, 50],
         "clf__max_features": ["sqrt", 0.3, 0.5]},
        n_iter=3 if quick else 20, scoring="average_precision", cv=cv,
        random_state=SEED, n_jobs=-1).fit(Xtr, ytr)

    results: Dict[str, Any] = {
        "dataset": "HR Analytics: Job Change of Data Scientists (Kaggle, arashnic)",
        "source_file": source, "n_rows": int(len(df)), "positive_rate": round(float(y.mean()), 4),
        "n_train": int(len(itr)), "n_holdout": int(len(ite)), "quick_mode": quick,
        "excluded_inputs": EXCLUDED,
        "missing_values_per_column": {c: int(v) for c, v in df.isna().sum().items() if v},
        "models": {},
    }
    fitted = {}
    for name, search in [("Logistic Regression", lr_search), ("Random Forest", rf_search)]:
        model = search.best_estimator_
        oof = cross_val_predict(model, Xtr, ytr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        thr = f1_optimal_threshold(ytr, oof)
        p_te = model.predict_proba(Xte)[:, 1]
        results["models"][name] = {
            "best_params": {k.replace("clf__", ""): (v if isinstance(v, (str, type(None))) else float(v))
                            for k, v in search.best_params_.items()},
            "cv_pr_auc": round(float(search.best_score_), 4),
            "oof_roc_auc": round(float(roc_auc_score(ytr, oof)), 4),
            "holdout": holdout_metrics(yte, p_te, thr),
        }
        fitted[name] = model

    # SHAP global drivers for the Random Forest (exact TreeSHAP, probability space)
    try:
        import shap

        rf = fitted["Random Forest"]
        prep, clf = rf.named_steps["prep"], rf.named_steps["clf"]
        sample = Xte.sample(min(500, len(Xte)), random_state=SEED)
        sv = shap.TreeExplainer(clf).shap_values(prep.transform(sample), check_additivity=False)
        sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
        sv = sv[:, :, 1] if sv.ndim == 3 else sv
        names = prep.get_feature_names_out()
        # sum one-hot columns back to their source feature
        parents = []
        for n in names:
            raw = n.split("__", 1)[1]
            parents.append(next((c for c in CATEGORICAL if raw.startswith(c + "_")), raw))
        imp = (pd.DataFrame(np.abs(sv), columns=parents).T.groupby(level=0).sum().T.mean()
               .sort_values(ascending=False))
        results["rf_shap_global_importance_pts"] = {k: round(float(v) * 100, 3) for k, v in imp.head(12).items()}
    except Exception as e:  # SHAP is optional for the metrics themselves
        results["rf_shap_global_importance_pts"] = {}
        results["shap_error"] = str(e)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    _write_figure(results, out_dir)
    _write_report(results, out_dir)
    return results


def _write_figure(results, out_dir: Path):
    imp = results.get("rf_shap_global_importance_pts") or {}
    if not imp:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = list(imp.items())[:10][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.barh([k.replace("_", " ") for k, _ in items], [v for _, v in items], color="#ea580c")
    ax.set(title="Job Change of Data Scientists: Random Forest SHAP drivers",
           xlabel="Mean |SHAP| (probability points, holdout sample)")
    fig.tight_layout()
    fig.savefig(out_dir / "shap_global_importance.png", dpi=130)
    plt.close(fig)


def _write_report(results, out_dir: Path):
    lr, rf = results["models"]["Logistic Regression"], results["models"]["Random Forest"]
    lines = [
        "# Second experiment: Job Change of Data Scientists",
        "",
        f"Rows: {results['n_rows']:,} ({results['positive_rate']:.1%} looking for a job change). "
        f"Holdout: {results['n_holdout']:,} rows, used once. Inputs exclude {', '.join(results['excluded_inputs'])}."
        + (" **Quick smoke run: not final numbers.**" if results["quick_mode"] else ""),
        "",
        "| Model | Threshold | Recall | Precision | F1 | ROC-AUC | PR-AUC | Brier |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, m in results["models"].items():
        h = m["holdout"]
        lines.append(f"| {name} | {h['threshold']:.2f} | {h['recall']:.3f} | {h['precision']:.3f} | {h['f1']:.3f} | "
                     f"{h['roc_auc']:.3f} | {h['pr_auc']:.3f} | {h['brier']:.4f} |")
    winner = "Random Forest" if rf["holdout"]["pr_auc"] > lr["holdout"]["pr_auc"] else "Logistic Regression"
    gap = abs(rf["holdout"]["pr_auc"] - lr["holdout"]["pr_auc"])
    lines += [
        "",
        f"{winner} has the higher holdout PR-AUC (by {gap:.3f}). Thresholds were chosen on training "
        "out-of-fold predictions, never on the holdout.",
    ]
    imp = results.get("rf_shap_global_importance_pts") or {}
    if imp:
        lines += ["", "Top Random Forest SHAP drivers (mean |SHAP|, probability points):", ""]
        lines += [f"{i}. {k} ({v:.2f})" for i, (k, v) in enumerate(list(imp.items())[:8], 1)]
        lines += ["", "![SHAP drivers](shap_global_importance.png)"]
    miss = results.get("missing_values_per_column") or {}
    if miss:
        lines += ["", "Missing values handled (median / 'Missing' imputation plus missing-indicator flags): "
                  + ", ".join(f"{k} {v:,}" for k, v in sorted(miss.items(), key=lambda kv: -kv[1]))]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data", type=Path, default=None, help="path to Kaggle aug_train.csv")
    ap.add_argument("--quick", action="store_true", help="small searches, for a fast smoke run")
    a = ap.parse_args(argv)
    path = find_data(a.data)
    if path is None:
        print("Kaggle file not found. Download aug_train.csv from\n"
              "  https://www.kaggle.com/datasets/arashnic/hr-analytics-job-change-of-data-scientists\n"
              "and save it as data/aug_train.csv, then re-run: python -m src.job_change_experiment")
        return 1
    res = run_experiment(pd.read_csv(path), quick=a.quick, source=path.name)
    print((OUT_DIR / "report.md").read_text())
    print(f"Saved results to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
