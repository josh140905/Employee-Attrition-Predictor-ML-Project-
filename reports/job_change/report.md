# Second experiment: Job Change of Data Scientists

Rows: 19,158 (24.9% looking for a job change). Holdout: 3,832 rows, used once. Inputs exclude enrollee_id, gender, city.

| Model | Threshold | Recall | Precision | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.28 | 0.751 | 0.501 | 0.601 | 0.789 | 0.521 | 0.1496 |
| Random Forest | 0.34 | 0.751 | 0.565 | 0.644 | 0.812 | 0.545 | 0.1372 |

Random Forest has the higher holdout PR-AUC (by 0.024). Thresholds were chosen on training out-of-fold predictions, never on the holdout.

Top Random Forest SHAP drivers (mean |SHAP|, probability points):

1. city_development_index (9.75)
2. company_type (5.40)
3. company_size_missing (4.35)
4. major_discipline (2.84)
5. experience_years (2.19)
6. enrolled_university (1.96)
7. relevent_experience (1.67)
8. education_rank (0.99)

![SHAP drivers](shap_global_importance.png)

Missing values handled (median / 'Missing' imputation plus missing-indicator flags): company_type 6,140, company_size 5,938, gender 4,508, major_discipline 2,813, education_level 460, last_new_job 423, enrolled_university 386, experience 65
