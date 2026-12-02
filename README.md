# RetainIQ – Responsible Employee Attrition & Retention Intelligence Platform

> **Status:** Educational Prototype | **Version:** 1.0.0 (Day 6 Final Release)  
> **Primary Model:** Calibrated Age-Excluded Logistic Regression (`models/calibrated_model_day2_age_excluded.pkl`)  
> **Evaluation Holdout:** IBM HR Employee Attrition Benchmark ($N=294$, 47 positive attrition events)

RetainIQ is an AI-powered workforce retention intelligence dashboard designed for **HR business partners, department heads, and people managers**. It bridges the gap between predictive machine learning and ethical HR decision-making by converting historical workforce data into calibrated flight-risk probabilities, transparent feature attribution, and voluntary, supportive retention interventions.

---

## Table of Contents

- [0. Project Brief Coverage (Project 104)](#0-project-brief-coverage-project-104)
- [1. Project Overview & Problem Statement](#1-project-overview--problem-statement)
- [2. Dashboard Features & Core Pages](#2-dashboard-features--core-pages)
- [3. System Architecture & Prediction Workflow](#3-system-architecture--prediction-workflow)
- [4. Dataset Description & Limitations](#4-dataset-description--limitations)
- [5. Model Selection & Governance Rationale](#5-model-selection--governance-rationale)
- [6. Evaluation Metrics & Fairness Audit](#6-evaluation-metrics--fairness-audit)
- [7. Responsible AI & Operational Restrictions](#7-responsible-ai--operational-restrictions)
- [8. Installation & Launch Instructions](#8-installation--launch-instructions)
- [9. Automated Testing & Verification](#9-automated-testing--verification)
- [10. Project Directory Structure](#10-project-directory-structure)

---

## 0. Project Brief Coverage (Project 104)

Where each part of the Project 104 brief is implemented:

| Brief item | Implementation |
| :--- | :--- |
| Data collection (IBM HR Analytics) | `data/WA_Fn-UseC_-HR-Employee-Attrition.csv`, loaded by `src/data.py` / `src/features.py` |
| Second dataset (Job Change of Data Scientists) | `src/job_change_experiment.py`: LR vs RF + SHAP on Kaggle `aug_train.csv`. Kaggle download unzipped into `data/` (found automatically in any subfolder, e.g. `data/archive (1)/aug_train.csv`); run `python -m src.job_change_experiment` (results in `reports/job_change/`) |
| Preprocessing, missing values, encoding, engineered features | `src/features.py` (career-trajectory and satisfaction features such as `TenureToPromoRatio`, `YearsWithManagerRatio`, `SatisfactionIndex`, `Overtime_LowWLB`); imputation + one-hot encoding in the model pipelines; heavy missing-value handling in the second experiment |
| Baseline Logistic Regression + Random Forest | `src/experiments.py` (5-fold CV on the training split, tuned RF); calibrated LR = default dashboard engine, tuned RF = selectable engine |
| Random Forest predictive engine explained with SHAP | **Model** page → *Random Forest* (`src/rf_engine.py`, exact `shap.TreeExplainer`, probability points). LR stays the default because it scores better on the holdout (Section 5, Model page) |
| Evaluation focused on Recall and F1 | **Model** page and `python -m src.performance` (`src/performance.py`): recall, precision, F1 with 95% CIs, ROC-AUC, PR-AUC, Brier, confusion matrices, ROC/PR curves, threshold explorer, subgroup error rates |
| Per-employee SHAP explanations | Employees page profile: factors that raise and lower risk, in probability points (Kernel SHAP for LR, TreeSHAP for RF); global SHAP drivers on Insights |
| Streamlit dashboard: employee list, probabilities, workforce health | `app/main.py` (`streamlit run app/main.py`), runs locally; Streamlit Community Cloud can point at `app/main.py` with `requirements.txt` |
| pandas, numpy, scikit-learn, shap, matplotlib/seaborn | `requirements.txt`; matplotlib/seaborn figures in `notebooks/eda.py` → `reports/eda/` and the second experiment's SHAP chart |

---

## 1. Project Overview & Problem Statement

Unplanned employee turnover creates substantial organizational disruption, including institutional knowledge loss, lowered team morale, and significant replacement expenses (historically modeled around 1.5× base salary). Traditional HR reporting relies almost entirely on lagging exit interviews after resignation letters are tendered.

RetainIQ provides a **proactive, human-centered early alert system**:
- Estimates flight probabilities using a calibrated, demographic-blind linear model.
- Dissects risk drivers into plain-English organizational factors (e.g., overtime hours, promotion stagnation, stock options).
- Suggests **exclusively voluntary, supportive interventions** to retain talent while strictly forbidding punitive or automated adverse actions.

---

## 2. Dashboard Features & Core Pages

A Streamlit app with frosted white panels on a soft blue gradient and one blue accent. The sidebar can be hidden and reopened with the arrow button at the top left. A top bar on every page has search (⌘K / Ctrl K), **New Estimate** (scores a hypothetical profile for planning, not for hiring), the highest current scores, and the model switch.

| Page | What it shows |
| :--- | :--- |
| **Overview** | Four key numbers with their pattern by tenure, recorded attrition against the average score (by tenure, salary, commute or satisfaction), high-risk staff by role, the five people to start with, and a retention assistant that reads questions about people, groups, pay, risk and the model (filters, rankings, comparisons, follow-ups, simple what-ifs) and calculates the answer from the dataset (rule-based, no language model, nothing sent to an outside AI service) |
| **Employees** | Searchable list with risk levels and CSV download; each profile shows the score, SHAP reasons that add up to the model's estimate, and supportive next steps; **What if** tests overtime, pay, promotion, commute, satisfaction and balance |
| **Insights** | Company-wide SHAP drivers, high-risk share by role, recorded attrition by overtime, tenure and satisfaction, manager actions, replacement cost planner |
| **Model** | Switch between Logistic Regression (default) and Random Forest for the whole dashboard; recall, precision, F1 with intervals, ROC and precision-recall curves, threshold explorer, fairness by age and gender, cross-validation, and the second dataset |

Risk levels: **High** 25% or more, **Medium** 16–25%, **Low** under 16% (`src/model.py`). Risk figures cover current employees only; past attrition uses all 1,470 records.

**How the interface is built.** Streamlit runs the pages (`app/views/`) and the models. The top bar, Overview, assistant, employee list, profile with SHAP chart, and bar charts are custom components written in TypeScript (`app/frontend/src/`) and CSS, mounted with `st.components.v2`. The compiled files in `app/components/bundles/` are committed, so running or deploying needs no Node. After editing the TypeScript:
```bash
cd app/frontend && npm ci && npm run build
```

---

## 3. System Architecture & Prediction Workflow

```mermaid
flowchart TD
    A["Raw Dataset<br/>(1,470 records, 35 columns)"] --> B["Data Ingestion & Hygiene<br/>(src/data.py)"]
    B --> C["Feature Extraction & Cleansing<br/>(src/model.py: prepare_calibrated_features)"]
    
    subgraph Governance ["Feature Governance Boundary"]
        C -->|Strips Identifiers| D["Exclude: EmployeeNumber, EmployeeCount, StandardHours, Over18"]
        C -->|Strips Demographics| E["Exclude: Age, Gender, MaritalStatus"]
    end
    
    D & E --> F["32 Predictive Features Matrix"]
    F --> G["Calibrated Logistic Regression<br/>(5-Fold Platt Scaling)"]
    G --> H["Calibrated Probability P(Attrition)"]
    
    H --> I{"Risk Tiering & Thresholding"}
    I -->|P >= 0.25| J["High Risk Tier"]
    I -->|0.16 <= P < 0.25| K["Medium Risk Tier"]
    I -->|P < 0.16| L["Low Risk Tier"]
    I -->|P >= 0.16| M["Alert Flag (High + Medium)"]
    
    F & G --> N["SHAP Explainability Engine<br/>(src/explainability.py)"]
    N --> O["SHAP Risk Drivers<br/>(plain names, sum to the estimate)"]
    
    J & K & L & O --> P["Streamlit Dashboard UI<br/>(app/main.py)"]
    P --> Q["Voluntary Supportive Action Plans"]
```

### Data Pipeline Details
1. **Feature Preparation**: `src/model.py::prepare_calibrated_features` enforces strict dimensional consistency (32 features), one-hot encoding for categorical variables, and alignment with the serialized preprocessor.
2. **Probability Generation**: `models/calibrated_model_day2_age_excluded.pkl` utilizes a scikit-learn `CalibratedClassifierCV` wrapper (5-fold cross-validation with Platt sigmoid scaling) around a balanced `LogisticRegression` core.
3. **Local Explanations**: `src/explainability.py::CalibratedAgeExcludedExplainer` computes exact linear attribution ($\beta_i \cdot x_i$), ranking individual drivers without heuristic approximations.
4. **Honest scoring**: no employee is scored by a model that trained on them. The 294 holdout employees get the production model's prediction; the 1,176 training-split employees get 5-fold out-of-fold predictions from clones of the same pipeline (`src/model.py::honest_probabilities`). Scoring training rows in-sample would overstate certainty (ROC-AUC 0.87 in-sample vs 0.83 out-of-fold on those rows). Each employee's profile shows its score source; driver attributions explain the final production model.
5. **Current employees only**: risk counts, rosters and cost exposure exclude the 237 employees who already left (always); historical turnover rates always use all 1,470 records.
6. **Caching Layer**: Employee predictions and explanations are cached in memory via `st.cache_data` for sub-second UI responsiveness.

---

## 4. Dataset Description & Limitations

RetainIQ is evaluated on the standard **IBM HR Analytics Employee Attrition & Performance** dataset:
- **Total Headcount**: 1,470 records.
- **Target Variable**: `Attrition` (`Yes` / `No`).
- **Class Balance**: 237 attritions (16.12%), 1,233 retentions (83.88%).
- **Holdout Partition**: 20% stratified test set ($N=294$, 47 positive attrition events, 247 retentions), strictly frozen since Day 1.

### Dataset Limitations
1. **Synthetic Nature**: The dataset was synthetically engineered by IBM data scientists for illustrative benchmarking. Patterns may not generalize to real-world corporate dynamics.
2. **Cross-Sectional Snapshot**: Records represent a single point in time, lacking longitudinal trajectories (e.g., changes in performance ratings over multiple quarters).
3. **Omitted External Variables**: The dataset excludes macroeconomic factors, regional unemployment rates, industry wage shifts, and family status changes that heavily influence real-world turnover.
4. **Potential Proxies**: While protected attributes like `Age` are explicitly excluded from model inputs, correlated features (e.g., `TotalWorkingYears`, `YearsAtCompany`, `JobLevel`) remain in the feature set and can act as partial proxies.

---

## 5. Model Selection & Governance Rationale

During development, multiple candidate architectures were evaluated against strict enterprise governance criteria:

| Evaluation Dimension | Candidate 1: Baseline Random Forest | Candidate 2: 50/50 Calibrated Ensemble | **Primary Production Model: Calibrated Age-Excluded Logistic Regression** |
| :--- | :--- | :--- | :--- |
| **Model Artifact** | `models/attrition_model.pkl` | `models/calibrated_ensemble_50_50.pkl` | `models/calibrated_model_day2_age_excluded.pkl` |
| **Protected Demographic Status** | Included `Age`, `Gender`, `MaritalStatus` | Excluded `Age`, `Gender`, `MaritalStatus` (same 32 inputs as production) | **Strictly Excluded `Age`, `Gender`, `MaritalStatus`** |
| **Calibration Method** | Uncalibrated probabilities | 5-Fold Platt Sigmoid Scaling | **5-Fold Platt Sigmoid Scaling** |
| **Expected Calibration Error (ECE)** | 0.1420 (Poor calibration) | 0.0402 | **0.0546** |
| **Brier Score** | 0.1284 | 0.1004 | **0.1034** |
| **Holdout ROC-AUC** | 0.7640 | 0.8163 | **0.7865** |
| **Holdout PR-AUC** | 0.4820 | 0.5663 | **0.5558** |

Ensemble and production figures are from `reports/experiments/final_holdout_metrics.json` (recomputed from the saved models and matching). With 47 leavers in the holdout, the two models' 95% intervals overlap heavily (PR-AUC 0.43-0.70 vs 0.42-0.69), so the ensemble's higher scores are not a reliable difference.
| **Interpretability** | Non-linear tree heuristics | Black-box weighted ensemble | **Exact linear coefficients ($\beta_i \cdot x_i$)** |
| **Production Decision** | Deprecated / Excluded | Research-Only Benchmark | **Sole Primary Production Model** |

### Logistic Regression vs the Random Forest engine (holdout, operating thresholds)

The brief names a Random Forest as the engine; it is available in the dashboard, but the calibrated LR stays the default because it catches more leavers on the same holdout. Source: `python -m src.performance` → `reports/experiments/engine_comparison.json`.

| Engine | Alert threshold | Recall | Precision | F1 | ROC-AUC | PR-AUC | Caught / missed / false alarms | Recall, age 40+ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Calibrated Logistic Regression (default)** | 16% | **68.1%** | 34.8% | **0.460** | 0.786 | **0.556** | 32 / 15 / 60 | **50%** |
| Random Forest + TreeSHAP | 26% | 46.8% | 38.6% | 0.423 | 0.798 | 0.425 | 22 / 25 / 35 | 25% |

Both thresholds were chosen on training data only (LR: Day 2 CV; RF: F1-optimal on training out-of-fold predictions). With 47 leavers the intervals overlap (e.g. F1 95% CI: LR 0.36–0.56, RF 0.30–0.54), but the RF misses more leavers overall and 3 of 4 leavers aged 40+.

### Second dataset: Job Change of Data Scientists (Kaggle)

Same method on a larger, messier HR dataset (19,158 candidates, 24.9% looking for a job change; 3,832-row holdout used once; Gender, city and ID excluded). Source: `python -m src.job_change_experiment` → `reports/job_change/` (report, metrics, SHAP chart).

| Model | Alert threshold | Recall | Precision | F1 | ROC-AUC | PR-AUC | Brier | Training CV PR-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | 28% | 75.1% | 50.1% | 0.601 | 0.789 | 0.521 | 0.150 | 0.514 |
| **Random Forest** | 34% | 75.1% | **56.5%** | **0.644** | **0.812** | **0.545** | **0.137** | **0.547** |

Here the Random Forest wins: at the same recall (717 of 955 leavers caught) it raises 553 false alarms instead of 714. Training cross-validation pointed the same way before the holdout was opened. The contrast with IBM is the finding: on 1,470 rows with mostly linear signal, the simpler calibrated LR is as good or better; on 19,158 rows with interactions and heavy missing data (company type and size missing for about a third of rows), the forest's extra flexibility pays off. Top Random Forest SHAP drivers: city development index, company type, company size missing, major discipline, years of experience.

### Why Calibrated Age-Excluded Logistic Regression Was Chosen
1. **Demographic Exclusion Compliance**: Removing `Age` (along with `Gender` and `MaritalStatus`) directly eliminates direct age-based scoring in compliance with Age Discrimination in Employment Act (ADEA) principles.
2. **Probability Reliability**: Achieving an ECE of **0.0546** ensures that when RetainIQ outputs a 40% probability, approximately 4 out of 10 employees in that bucket historically resigned.
3. **Deterministic Interpretability**: Unlike tree ensembles whose explanations require perturbation-based approximations, logistic regression allows exact mathematical feature attribution.
4. **Ensemble Status**: `models/calibrated_ensemble_50_50.pkl` is preserved strictly for offline research comparisons and is **never** invoked by the dashboard or production APIs.

---

## 6. Evaluation Metrics & Fairness Audit

### Holdout Performance Summary ($N=294$)

Evaluated on the frozen holdout partition at the decision threshold $p = 0.16$ (tuned to optimize $F_1$ score on cross-validation). Source: `reports/experiments/final_holdout_metrics.json` (`baseline_model.at_day2_threshold_0_16`):

| Metric | Holdout Value | Definition & Significance |
| :--- | :--- | :--- |
| **ROC-AUC** | **0.7865** | Discrimination capability across all potential decision thresholds. |
| **PR-AUC** | **0.5558** | Area under the Precision-Recall curve (base rate = 0.1599). |
| **Brier Score** | **0.1034** | Mean squared difference between predicted probability and actual binary outcome. |
| **ECE (10 bins)** | **0.0546** | Expected Calibration Error; measures probability reliability. |
| **Sensitivity / Recall** | **68.09%** | Correctly identifies 32 out of 47 attriting employees at threshold 0.16. |
| **Precision** | **34.78%** | 32 out of 92 flagged employees actually resigned. |
| **$F_1$ Score** | **0.4604** | Harmonic mean of precision and recall at threshold 0.16. |
| **Specificity** | **75.71%** | Correctly clears 187 out of 247 retained employees as non-attriting. |

### Demographic Subgroup Fairness Audit ($p = 0.16$)

To maintain full transparency, RetainIQ underwent a rigorous demographic error rate audit on the frozen holdout test set:

| Demographic Slice | Subgroup Size ($N$) | Positives (Attrition) | False Negative Rate (FNR) | False Positive Rate (FPR) | Subgroup Recall |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Age 40 and Older** | 101 | 16 | **50.00%** | 14.12% | 50.00% |
| **Under 40** | 193 | 31 | **22.58%** | 29.63% | 77.42% |
| **Female** | 116 | 16 | **31.25%** | 31.00% | 68.75% |
| **Male** | 178 | 31 | **32.26%** | 19.73% | 67.74% |

### Critical Disparity Disclosure
> ⚠️ **Important Disparity Warning**: Even though the variable `Age` is completely excluded from the model's feature set, the model exhibits a **substantial performance disparity across age groups**. At threshold $p = 0.16$, the model misses **50.00%** of attriting employees aged 40 and older (FNR = 50.0%), compared to only **22.58%** for employees under 40. Older attriting workers are missed more than twice as often, because senior workers' attrition correlates with different tenure and compensation variables.
>
> **Notice**: RetainIQ is **not certified as universally fair or bias-free**. Model outputs must never be used as the sole basis for resource allocation or talent reviews.

---

## 7. Responsible AI & Operational Restrictions

RetainIQ is governed by strict ethical and operational boundaries:

### Permitted Use Cases (Supportive Only)
- Proactive, voluntary check-ins and empathetic stay-interviews conducted by HR partners.
- Reviewing workload distribution and mitigating chronic, uncompensated overtime.
- Assessing internal compensation equity for employees in high-turnover, low-salary quartiles.
- Expanding mentorship, learning stipends, and clear promotion pathway discussions.

### Prohibited Use Cases (Zero Tolerance)
- ❌ **No Punitive Action**: Prohibited from using risk scores to justify termination, demotion, salary reduction, or performance improvement plans (PIPs).
- ❌ **No Opportunity Denial**: Prohibited from withholding promotions, critical assignments, bonuses, or training budgets from high-risk staff.
- ❌ **No Hiring Decisions**: Prohibited from utilizing this model to screen, filter, or reject job applicants.
- ❌ **No Automated Execution**: Risk scores are statistical estimates, not verified facts; automated HR workflow triggers without human review are forbidden.

---

## 8. Installation & Launch Instructions

### Prerequisites
- Python **3.12 to 3.14** (the pinned packages have prebuilt wheels for these; verified on 3.14).
- Git.

### Step 1: Clone the Repository
```bash
git clone https://github.com/josh140905/Employee-Attrition-Predictor-ML-Project-.git
cd Employee-Attrition-Predictor-ML-Project-
```

### Step 2: Set Up Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```
`requirements.txt` lists only the direct dependencies (works on Windows, macOS and Linux). `scikit-learn` is pinned exactly because the saved models are pickles made with it.
The full research benchmark in `src/evaluate.py` also needs LightGBM and XGBoost: `pip install -r requirements-research.txt` (on macOS run `brew install libomp` first).

### Step 4: Run Locally
```bash
streamlit run app/main.py --server.address localhost
```
Opens at `http://localhost:8501`. `--server.address localhost` keeps the app private to your machine (without it Streamlit also listens on your network).

> After pulling or editing files in `src/`, stop the server (Ctrl+C) and start it again. Streamlit only reloads `app/main.py` automatically; a server left running keeps the old `src/` code and can fail with an `ImportError` for anything added since it started.

### Step 5: Deploy (pick one)

Everything the dashboard needs is in the repository: `app/`, `src/`, `models/` (pickles, largest 23 MB, under GitHub's 100 MB limit), `data/WA_Fn-UseC_-HR-Employee-Attrition.csv`, `reports/experiments/` and `.streamlit/config.toml` (theme). No secrets or environment variables are required. The Kaggle download in `data/archive*/` is git-ignored and not needed at runtime.

**Option A: Streamlit Community Cloud (free, recommended for the demo)**
1. Commit and push to GitHub (`main` branch).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click **Create app** → *Deploy a public app from GitHub*.
3. Repository: `josh140905/Employee-Attrition-Predictor-ML-Project-`, branch `main`, **Main file path: `app/main.py`**.
4. **Advanced settings → Python version: 3.14** (3.12 or 3.13 also work). Keep it fixed: the models are pickles made with scikit-learn 1.9.1, which `requirements.txt` pins.
5. Deploy. The first build takes a few minutes; the first page load takes about 10 seconds while both engines score the roster, then it is cached.
6. Apps are public by default. To limit access, open the app's **Settings → Sharing** and invite specific viewers.

Every push to `main` redeploys automatically.

**Option B: Docker (Render, Railway, Fly.io, Hugging Face Spaces, any VM)**
```bash
docker build -t retainiq .
docker run --rm -p 8501:8501 retainiq      # http://localhost:8501
```
The image listens on `$PORT` when the host sets it (Render, Railway, Spaces) and on 8501 otherwise, runs as a non-root user and has a health check on `/_stcore/health`.
- *Render*: New → Web Service → connect the repo → Runtime **Docker** → deploy.
- *Hugging Face Spaces*: create a Space with SDK **Docker**, push this repo to it, and add `app_port: 8501` to the Space README header.

**Before you deploy:** run `python -m pytest -q` (86 tests) and click through all four pages locally once.

---

## 9. Automated Testing & Verification

RetainIQ includes a test suite of **86 automated tests** validating data pipelines, model calibration, feature exclusions, SHAP calculations (including exact TreeSHAP additivity for the Random Forest engine), missing value handling, out-of-sample (honest) dashboard scoring for both engines, the holdout evaluation (it must reproduce `final_holdout_metrics.json`), the second-dataset experiment (on a synthetic stand-in with the Kaggle schema), and dashboard page structures.

### Execute All Tests
Run from the repository root (`pytest` is in `requirements.txt`; it also runs the `unittest`-style test classes):
```bash
python -m pytest -q
```

### Expected Output
```text
................................                                         [100%]
86 passed
```

### Other entry points
```bash
python -m src.performance             # LR vs RF holdout comparison -> reports/experiments/engine_comparison.json
python -m src.job_change_experiment   # second dataset (needs data/aug_train.csv from Kaggle) -> reports/job_change/
```

### Automated Headless Inspection Check
To verify Streamlit page components and headless server responses:
```bash
python scripts/manual_inspection_qa.py
```

---

## 10. Project Directory Structure

```text
RetainIQ/
├── .streamlit/
│   └── config.toml                            # Dashboard theme and headless server configuration
├── app/
│   ├── main.py                                # Entry point: navigation, sidebar, theme
│   ├── common.py                              # Shared state, cached model access, UI helpers
│   ├── actions.py                             # Carries out component requests; New Estimate form
│   ├── assistant.py                           # Turns assistant questions into dataset queries
│   ├── views/                                 # Overview, Employees, Insights, Model
│   ├── frontend/                              # TypeScript source of the custom components
│   ├── components/                            # Component CSS and compiled bundles
│   └── theme.css, logo.svg                    # Page styling and brand mark
├── data/
│   ├── WA_Fn-UseC_-HR-Employee-Attrition.csv  # IBM HR Analytics benchmark dataset (1,470 records)
│   └── archive (1)/                           # Kaggle Job Change of Data Scientists download (aug_train.csv = second experiment)
├── docs/
│   ├── README.md                              # Comprehensive Documentation Index
│   ├── day1_data_audit.md                     # Day 1: Exploratory data audit and hygiene report
│   ├── day2_governance_final.md               # Day 2: Model training, calibration, and governance
│   ├── day2_model_report.md                   # Day 2: Initial model exploration benchmarks
│   ├── day2_quality_review.md                 # Day 2: Quality review and validation
│   ├── day3_dashboard_integration.md          # Day 3: UI design and SHAP integration report
│   ├── final_model_selection_decision.md      # Model selection record (Age-Excluded vs Ensemble)
│   ├── day4_dashboard_audit.md                # Day 4: UI refinement and end-to-end audit report
│   ├── day5_qa_report.md                      # Day 5: QA validation and fairness audit report
│   └── day6_documentation_report.md           # Day 6: Reproducibility and deployment readiness
├── models/
│   ├── calibrated_model_day2_age_excluded.pkl # Sole Primary Production Model (Calibrated LogReg)
│   ├── calibrated_ensemble_50_50.pkl          # Research-Only Benchmark Model (Not in prod)
│   └── model_metadata.json                    # Feature lists, thresholds, and performance metrics
├── notebooks/
│   └── eda.py                                 # Exploratory analysis that writes reports/eda/ figures
├── reports/
│   ├── eda/                                   # EDA and SHAP figures
│   ├── experiments/                           # CV, nested-CV, calibration, final holdout and LR-vs-RF engine results
│   └── job_change/                            # Second-experiment results (created when you run it)
├── scripts/
│   └── manual_inspection_qa.py                # Automated Streamlit AppTest and live port probe
├── src/
│   ├── __init__.py
│   ├── data.py                                # Data loader, KPI aggregations, and formatting
│   ├── features.py                            # Feature engineering and transformation utilities
│   ├── model.py                               # Risk scoring (honest out-of-sample), engine registry (LR / RF), inference API
│   ├── rf_engine.py                           # Random Forest engine + exact TreeSHAP explainer
│   ├── performance.py                         # Holdout evaluation of both engines (Model page)
│   ├── job_change_experiment.py               # Second dataset: Job Change of Data Scientists, LR vs RF + SHAP
│   ├── explainability.py                      # SHAP attribution engine and plain-English translation
│   ├── evaluate.py                            # Model benchmark incl. LightGBM / XGBoost (needs requirements-research.txt)
│   ├── experiments.py                         # Cross-validated model experiments
│   ├── audit_analysis.py                      # Pre-holdout nested-CV audit
│   └── final_evaluation.py                    # One-time frozen holdout evaluation
├── tests/
│   ├── test_validation.py                     # Data and feature validation tests
│   ├── test_model_experiments.py              # Experiment pipeline tests
│   ├── test_day3_integration.py               # Dashboard integration tests
│   ├── test_day4_e2e_validation.py            # End-to-end tests for primary model and fairness
│   ├── test_dashboard.py                      # Every page under both models, what-if, SHAP sums
│   ├── test_honest_scoring.py                 # Dashboard scores are out-of-sample for every employee
│   ├── test_rf_engine.py                      # RF engine, TreeSHAP exactness, holdout evaluation
│   └── test_job_change_experiment.py          # Second-dataset pipeline on a schema-identical stand-in
├── .gitignore                                 # Git ignore rules for venv, secrets, cache, and exports
├── requirements.txt                           # Direct dependencies (cross-platform)
├── requirements-research.txt                  # Extra LightGBM / XGBoost for src/evaluate.py
└── README.md                                  # Main project documentation
```

---

## License & Provenance
- **Dataset**: IBM HR Analytics Employee Attrition & Performance dataset (Public Domain / Community Data License).
- **Application Code**: Developed under standard educational and open research terms.
- **Ethics Notice**: Intended solely for academic, educational, and prototype evaluation.
