import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import common
from src.model import ENGINES, engine_threshold

COLORS = {"lr": "#4a63e7", "rf": "#34a573"}
common.page_header("Model", "How well the scores work, who they miss, and which model is in use.", filterable=False)


def set_engine() -> None:
    if st.session_state["engine_pick"]:
        st.session_state["engine"] = st.session_state["engine_pick"]


st.session_state["engine_pick"] = common.engine()   # also changed from the top bar
st.segmented_control("Model used across the dashboard", list(ENGINES), key="engine_pick",
                     format_func=lambda e: ENGINES[e]["short"], on_change=set_engine, required=True)
eng = common.engine()
ev = {e: common.evaluation(e) for e in ENGINES}
now, op = ev[eng], ev[eng]["at_operating_threshold"]
leavers, holdout = now["n_leavers"], now["n_holdout"]

common.stats([
    ("Leavers caught (recall)", f"{op['recall']:.0%}", f"{op['tp']} of {leavers} in the test group"),
    ("Alerts that were right (precision)", f"{op['precision']:.0%}", f"{op['tp']} of {op['flagged']} people flagged"),
    ("F1 score", f"{op['f1']:.2f}", f"At the {op['threshold']:.0%} alert threshold"),
])
young, older = now["subgroups"]["Under 40"], now["subgroups"]["40 and Over"]
st.html(f'<div class="notice"><strong>The model misses more older leavers.</strong> It caught {older["recall"]:.0%} of leavers '
        f'aged 40 and over, against {young["recall"]:.0%} of those under 40 ({older["n_pos"]} and {young["n_pos"]} leavers). '
        'A low score does not mean someone is settled.</div>')

t_perf, t_fair, t_dev, t_second = st.tabs(["Performance", "Fairness", "Development", "Second dataset"])


def curve(kind: str) -> go.Figure:
    x, y = ("fpr", "tpr") if kind == "roc" else ("recall", "precision")
    fig = go.Figure()
    for e, r in ev.items():
        c = r[f"{kind}_curve"]
        fig.add_scatter(x=c[x], y=c[y], mode="lines", line=dict(color=COLORS[e], width=2),
                        name=f"{ENGINES[e]['short']} ({r[f'{kind}_auc']:.2f})")
    fig.add_scatter(x=[0, 1], y=[0, 1] if kind == "roc" else [leavers / holdout] * 2, mode="lines", name="Random guess",
                    line=dict(color="#b8c0c7", width=1), hoverinfo="skip")
    names = ("False alarm rate", "Recall") if kind == "roc" else ("Recall", "Precision")
    axis = dict(range=[0, 1.02], tickformat=".0%", gridcolor="#eef0f2", zeroline=False)
    fig.update_layout(height=330, margin=dict(l=8, r=8, t=8, b=8), font=dict(family="Inter", color="#5b6472", size=12),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.25, x=0),
                      xaxis=dict(title=names[0], **axis), yaxis=dict(title=names[1], **axis))
    return fig


with t_perf:
    st.caption(f"Measured on {holdout} employees ({leavers} leavers) held out of training. Ranges are 95% bootstrap intervals; "
               "with this few leavers they overlap, so small gaps may be chance.")
    st.dataframe(pd.DataFrame([{
        "Model": ENGINES[e]["short"], "Threshold": f"{o['threshold']:.0%}",
        "Recall": f"{o['recall']:.0%} ({ci['recall'][0]:.0%}–{ci['recall'][1]:.0%})", "Precision": f"{o['precision']:.0%}",
        "F1": f"{o['f1']:.2f} ({ci['f1'][0]:.2f}–{ci['f1'][1]:.2f})", "ROC-AUC": f"{r['roc_auc']:.3f}",
        "PR-AUC": f"{r['pr_auc']:.3f}", "Caught": o["tp"], "Missed": o["fn"], "False alarms": o["fp"],
    } for e, r in ev.items() for o, ci in [(r["at_operating_threshold"], r["ci_95"])]]), hide_index=True, width="stretch")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("ROC curve", anchor=False)
        st.plotly_chart(curve("roc"), width="stretch", config={"displayModeBar": False})
    with c2:
        st.subheader("Precision and recall", anchor=False)
        st.plotly_chart(curve("pr"), width="stretch", config={"displayModeBar": False})
    st.subheader("Try another alert threshold", anchor=False)
    st.caption("For illustration. The threshold in use was chosen on training data.")
    cut = st.slider("Alert threshold", 0.05, 0.60, round(float(engine_threshold(eng)), 2), 0.01, key=f"cut_{eng}")
    y, flag = np.array(now["y_true"]), np.array(now["probabilities"]) >= cut
    tp, fp, fn = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum()), int((~flag & (y == 1)).sum())
    m = st.columns(4)
    m[0].metric("Recall", f"{tp / (tp + fn):.0%}")
    m[1].metric("Precision", f"{tp / max(tp + fp, 1):.0%}")
    m[2].metric("F1", f"{2 * tp / (2 * tp + fp + fn):.2f}")
    m[3].metric("People flagged", tp + fp)

with t_fair:
    st.caption("Age, gender and marital status are not model inputs. Age and gender are used here only to check for uneven errors. "
               "Groups are small, so treat the rates as rough.")
    st.dataframe(pd.DataFrame([{
        "Group": g, "Employees": v["n_total"], "Leavers": v["n_pos"], "Leavers caught": f"{v['recall']:.0%}",
        "Leavers missed": f"{v['fnr']:.0%}", "False alarm rate": f"{v['fpr']:.0%}",
    } for g, v in now["subgroups"].items()]), hide_index=True, width="stretch")

with t_dev:
    st.caption("Five-fold cross-validation on the 1,176 training employees, used to compare candidates and choose thresholds.")
    cv = pd.read_csv(common.ROOT / "reports" / "experiments" / "cv_metrics_summary.csv")
    st.dataframe(pd.DataFrame({
        "Model": cv["Model"], "PR-AUC": cv["CV_PR_AUC_Mean"].map("{:.3f}".format) + " ± " + cv["CV_PR_AUC_Std"].map("{:.3f}".format),
        "ROC-AUC": cv["CV_ROC_AUC_Mean"].map("{:.3f}".format), "Best-F1 threshold": cv["Optimal_Threshold"].map("{:.2f}".format),
        "Recall": cv["Recall_at_Optimal"].map("{:.0%}".format), "F1": cv["F1_at_Optimal"].map("{:.3f}".format),
    }), hide_index=True, width="stretch")

with t_second:
    path = common.ROOT / "reports" / "job_change" / "metrics.json"
    if not path.exists():
        st.info("Run `python -m src.job_change_experiment` to create these results.")
    else:
        r = json.loads(path.read_text())
        st.caption(f"Job Change of Data Scientists (Kaggle): {r['n_rows']:,} people, {r['positive_rate']:.0%} looking to move, "
                   f"{r['n_holdout']:,} held out. Same method as the main project.")
        st.dataframe(pd.DataFrame([{"Model": n, **{k: f"{h[j]:.3f}" for k, j in [
            ("Recall", "recall"), ("Precision", "precision"), ("F1", "f1"), ("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc")]}}
            for n, h in ((n, m["holdout"]) for n, m in r["models"].items())]), hide_index=True, width="stretch")
        imp = r.get("rf_shap_global_importance_pts") or {}
        if imp:
            st.subheader("Random Forest drivers", anchor=False)
            st.caption("Average SHAP effect, in percentage points.")
            names = [k.replace("_", " ").replace("relevent", "relevant").capitalize() for k in list(imp)[:8]]
            common.simple_bars(names, list(imp.values())[:8], [f"{v:.1f}" for v in list(imp.values())[:8]], key="jc")
