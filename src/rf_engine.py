"""
RetainIQ: Random Forest engine + exact TreeSHAP explanations.

The project specification asks for a Random Forest predictive engine explained with SHAP.
The calibrated Logistic Regression stays the default dashboard engine (see README, model
selection); this module makes the Random Forest a selectable alternative.

Model: models/tuned_random_forest.pkl, produced by src/experiments.py:
  - fitted on the frozen 1,176-row training split only (the 294-row holdout is untouched),
  - same 32 inputs as the production model (Age, Gender, MaritalStatus excluded),
  - no class weights, so its probabilities stay close to the real base rate.
Operating threshold: the F1-optimal threshold chosen on training out-of-fold predictions
(reports/experiments/cv_metrics_summary.csv, row "Tuned Random Forest").

Explanations use shap.TreeExplainer, which is exact for tree ensembles and works directly in
probability space for a RandomForestClassifier. One-hot columns are summed back into their
original feature (e.g. all JobRole_* -> JobRole) so the dashboard shows the same 32 factors
as for the Logistic Regression.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from src.explainability import clean_feature_name

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RF_ENGINE_FILENAME = "tuned_random_forest.pkl"
RF_DEFAULT_THRESHOLD = 0.26
CV_SUMMARY_PATH = PROJECT_ROOT / "reports" / "experiments" / "cv_metrics_summary.csv"


def load_rf_engine(models_dir: Optional[Path] = None):
    path = (models_dir or PROJECT_ROOT / "models") / RF_ENGINE_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"Random Forest engine not found at {path}. Run `python -m src.experiments`.")
    model = joblib.load(path)
    clf = model.steps[-1][1]
    if getattr(clf, "n_jobs", None) not in (None, 1):
        clf.set_params(n_jobs=1)   # 1-row dashboard predictions are fastest single-threaded
    return model


def rf_operating_threshold() -> float:
    """F1-optimal threshold on training out-of-fold predictions (never the holdout)."""
    try:
        df = pd.read_csv(CV_SUMMARY_PATH)
        row = df.loc[df["Model"] == "Tuned Random Forest", "Optimal_Threshold"]
        if not row.empty:
            return float(row.iloc[0])
    except Exception:
        pass
    return RF_DEFAULT_THRESHOLD


def _parent_map(preprocessor, raw_columns: List[str]) -> Dict[str, str]:
    """Map every transformed column name (e.g. 'cat__JobRole_Sales Executive') to its raw column."""
    out_names = list(preprocessor.get_feature_names_out())
    mapping: Dict[str, str] = {}
    for name, trans, cols in preprocessor.transformers_:
        if name == "remainder" or trans == "drop":
            continue
        cols = list(cols)
        if hasattr(trans, "categories_"):          # OneHotEncoder
            for col in cols:
                for out in out_names:
                    if out.startswith(f"{name}__{col}_"):
                        mapping[out] = col
        else:
            for col in cols:
                mapping[f"{name}__{col}"] = col
    for out in out_names:                          # passthrough remainder, if any
        if out not in mapping:
            raw = out.split("__", 1)[-1]
            mapping[out] = raw if raw in raw_columns else out
    return mapping


class RandomForestTreeShapExplainer:
    """Same interface as CalibratedAgeExcludedExplainer, for the Random Forest engine."""

    def __init__(self, model=None, background_data: Optional[pd.DataFrame] = None):
        import shap

        self.model = model if model is not None else load_rf_engine()
        self.preprocessor = self.model.named_steps["preprocessor"]
        self.classifier = self.model.steps[-1][1]
        self.feature_names = list(self.model.feature_names_in_)
        self.background_full = background_data
        self.explainer = shap.TreeExplainer(self.classifier)
        ev = np.atleast_1d(self.explainer.expected_value)
        self.base_value = float(ev[1] if len(ev) > 1 else ev[0])
        self._out_names = list(self.preprocessor.get_feature_names_out())
        parent = _parent_map(self.preprocessor, self.feature_names)
        groups = [parent[o] for o in self._out_names]
        # aggregation matrix: transformed columns -> raw columns (in model input order)
        self._agg = np.zeros((len(self._out_names), len(self.feature_names)))
        pos = {c: i for i, c in enumerate(self.feature_names)}
        for j, g in enumerate(groups):
            if g in pos:
                self._agg[j, pos[g]] = 1.0

    def shap_values_raw(self, X: pd.DataFrame) -> np.ndarray:
        """SHAP values in probability points, one column per raw (32) feature."""
        Xt = self.preprocessor.transform(X[self.feature_names])
        sv = self.explainer.shap_values(Xt, check_additivity=False)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        return sv @ self._agg

    def explain_instance(self, single_row_df: pd.DataFrame, top_k: int = 5, **_ignored) -> Dict[str, Any]:
        if isinstance(single_row_df, pd.Series):
            single_row_df = single_row_df.to_frame().T
        row = single_row_df[self.feature_names].copy()
        t0 = time.time()
        emp = self.shap_values_raw(row)[0]
        runtime = time.time() - t0
        prob = float(self.model.predict_proba(row)[0, 1])
        recon = self.base_value + float(emp.sum())
        items = []
        for i, col in enumerate(self.feature_names):
            impact = float(emp[i])
            items.append({
                "feature": clean_feature_name(col),
                "raw_feature": col,
                "feature_value": row[col].iloc[0],
                "shap_impact_probability": round(impact, 4),
                "impact_pct_points": round(impact * 100, 2),
                "direction": "Risk Amplifier" if impact > 0 else "Protective Anchor",
            })
        df_items = pd.DataFrame(items)
        amp = df_items[df_items["shap_impact_probability"] > 0].sort_values(
            "shap_impact_probability", ascending=False).head(top_k).to_dict(orient="records")
        anc = df_items[df_items["shap_impact_probability"] < 0].sort_values(
            "shap_impact_probability", ascending=True).head(top_k).to_dict(orient="records")
        return {
            "model_name": "Random Forest (tuned, Age/Gender/MaritalStatus excluded)",
            "explanation_space": "probability P(Attrition='Yes'|X), exact TreeSHAP",
            "predicted_probability": round(prob, 4),
            "base_value_probability": round(self.base_value, 4),
            "additive_reconstructed_prob": round(recon, 4),
            "approximation_error": round(abs(prob - recon), 6),
            "runtime_seconds": round(runtime, 3),
            "top_risk_amplifiers": amp,
            "top_protective_anchors": anc,
            "all_attributions": items,
        }

    def get_global_importance(self, X_sample: Optional[pd.DataFrame] = None, top_n: int = 12, **_ignored) -> pd.DataFrame:
        if X_sample is None:
            if self.background_full is None:
                raise ValueError("background_data or X_sample required for global importance")
            X_sample = self.background_full
        mean_abs = np.abs(self.shap_values_raw(X_sample)).mean(axis=0)
        df_imp = pd.DataFrame({
            "raw_feature": self.feature_names,
            "display_feature": [clean_feature_name(f) for f in self.feature_names],
            "mean_abs_prob_impact": mean_abs,
        }).sort_values("mean_abs_prob_impact", ascending=False)
        df_imp["relative_importance_%"] = (df_imp["mean_abs_prob_impact"] / df_imp["mean_abs_prob_impact"].sum() * 100).round(2)
        return df_imp.head(top_n).reset_index(drop=True)
