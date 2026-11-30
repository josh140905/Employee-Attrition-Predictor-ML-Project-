"""
RetainIQ: holdout evaluation of the scoring engines (Logistic Regression vs Random Forest).

Every number here comes from the frozen 294-row holdout (20%, stratified, random_state=42),
which neither engine was trained or tuned on. Each engine is judged at its own operating
threshold, chosen on training data only (LR 0.16, RF from training out-of-fold F1).
Recall and F1 are reported first because the goal is to catch leavers without flooding HR
with false alarms.

    python -m src.performance        # prints the comparison and writes reports/experiments/engine_comparison.json
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

from src.features import load_raw_data
from src.model import (ENGINES, HOLDOUT_TEST_SIZE, SPLIT_RANDOM_STATE, engine_threshold,
                       get_engine_model, prepare_calibrated_features)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = PROJECT_ROOT / "reports" / "experiments" / "engine_comparison.json"


def holdout_frame():
    """(X_test, y_test, S_test) for the frozen holdout, identical to src/final_evaluation.py."""
    raw = load_raw_data()
    X, S = prepare_calibrated_features(raw)
    y = (raw["Attrition"] == "Yes").astype(int).to_numpy()
    _, ite = train_test_split(np.arange(len(raw)), test_size=HOLDOUT_TEST_SIZE,
                              random_state=SPLIT_RANDOM_STATE, stratify=y)
    return X.iloc[ite], y[ite], S.iloc[ite].reset_index(drop=True)


def metrics_at(y: np.ndarray, p: np.ndarray, thr: float) -> Dict[str, Any]:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "threshold": round(float(thr), 4),
        "recall": round(rec, 4), "precision": round(prec, 4),
        "f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp else 0.0,
        "accuracy": round((tp + tn) / len(y), 4),
        "specificity": round(tn / (tn + fp), 4) if tn + fp else 0.0,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "flagged": int(tp + fp),
    }


def bootstrap_ci(y, p, thr, n=1000, seed=42) -> Dict[str, list]:
    """95% percentile CIs over holdout resamples (vectorised)."""
    from scipy.stats import rankdata

    rng = np.random.default_rng(seed)
    yb_all, pb_all = y.astype(bool), np.asarray(p, float)
    I = rng.integers(0, len(y), (n, len(y)))
    yb, pb = yb_all[I], pb_all[I]
    keep = yb.any(1) & ~yb.all(1)
    yb, pb = yb[keep], pb[keep]
    pred = pb >= thr
    tp = (yb & pred).sum(1); fp = (~yb & pred).sum(1); fn = (yb & ~pred).sum(1)
    n1 = yb.sum(1); n0 = yb.shape[1] - n1
    auc = ((rankdata(pb, axis=1) * yb).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    # average precision per resample
    order = np.argsort(-pb, axis=1, kind="stable")
    ys = np.take_along_axis(yb, order, 1)
    ctp = np.cumsum(ys, 1)
    ap = (ys * ctp / np.arange(1, ys.shape[1] + 1)).sum(1) / n1
    vals = {"recall": tp / n1, "f1": np.where(tp > 0, 2 * tp / (2 * tp + fp + fn), 0.0),
            "roc_auc": auc, "pr_auc": ap}
    return {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
            for k, v in vals.items()}


def subgroup_metrics(y, p, thr, S: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    groups = {
        "Female": S["Gender"] == "Female", "Male": S["Gender"] == "Male",
        "Under 40": S["Age"] < 40, "40 and Over": S["Age"] >= 40,
    }
    out = {}
    for name, mask in groups.items():
        m = mask.to_numpy()
        r = metrics_at(y[m], p[m], thr)
        neg, pos = r["tn"] + r["fp"], r["tp"] + r["fn"]
        out[name] = {"n_total": int(m.sum()), "n_pos": int(pos),
                     "fpr": round(r["fp"] / neg, 4) if neg else 0.0,
                     "fnr": round(r["fn"] / pos, 4) if pos else 0.0,
                     "recall": r["recall"], "precision": r["precision"]}
    return out


def evaluate_engine(engine: str, with_curves: bool = True) -> Dict[str, Any]:
    X, y, S = holdout_frame()
    p = get_engine_model(engine).predict_proba(X)[:, 1]
    thr = engine_threshold(engine)
    res = {
        "engine": engine, "label": ENGINES[engine]["label"],
        "n_holdout": int(len(y)), "n_leavers": int(y.sum()),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "at_operating_threshold": metrics_at(y, p, thr),
        "at_0_50": metrics_at(y, p, 0.5),
        "ci_95": bootstrap_ci(y, p, thr),
        "subgroups": subgroup_metrics(y, p, thr, S),
    }
    if with_curves:
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        res["roc_curve"] = {"fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist()}
        res["pr_curve"] = {"recall": rec.round(4).tolist(), "precision": prec.round(4).tolist()}
        res["probabilities"] = p.round(4).tolist()
        res["y_true"] = y.tolist()
    return res


def main():
    results = {e: evaluate_engine(e, with_curves=False) for e in ENGINES}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"{'engine':32s} {'recall':>7s} {'prec':>6s} {'F1':>6s} {'ROC':>6s} {'PR-AUC':>7s} {'thr':>5s}")
    for r in results.values():
        o = r["at_operating_threshold"]
        print(f"{r['label']:32s} {o['recall']:7.3f} {o['precision']:6.3f} {o['f1']:6.3f} "
              f"{r['roc_auc']:6.3f} {r['pr_auc']:7.3f} {o['threshold']:5.2f}")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
