# In-Hospital Mortality Risk Prediction — Streamlit App

Interactive deployment of the optimal **ANN (MLPClassifier)** model from the pneumonia
in-hospital-mortality modelling pipeline (MIMIC-IV). Enter 13 routine predictors and the
app returns an individual risk of in-hospital death, a risk band, the patient's position
in the development cohort, and a SHAP explanation of the prediction.

---

## Files in this repository

| File | Purpose |
|---|---|
| `app.py` | Streamlit application (single page, three tabs) |
| `ann_model.pkl` | Trained `sklearn.neural_network.MLPClassifier` (pickled) |
| `app_assets.pkl` | Feature order, training-set scaler parameters, SHAP background (k-means centroids, synthetic), ROC curve, cohort statistics |
| `requirements.txt` | Pinned dependencies — `scikit-learn==1.7.1` must match the training environment |
| `README.md` | This file |
| `.gitignore` | Excludes patient-level data and local artefacts |
| `.streamlit/config.toml` | Theme and server settings |

No patient-level data is included. The SHAP background consists of 25 k-means centroids
of the training set, not real records.

---

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501>.

## Deploy on Streamlit Community Cloud

1. Push this folder to a **public** GitHub repository (see the file list above — the two
   `.pkl` files are mandatory, without them the app fails at start-up).
2. Sign in at <https://share.streamlit.io> with GitHub.
3. **New app** → pick the repository → Branch `main` → Main file path `app.py` → **Deploy**.
4. The first build takes 2–4 minutes; later pushes to `main` redeploy automatically.

---

## Model summary

| Item | Value |
|---|---|
| Algorithm | `MLPClassifier`, one hidden layer of 25 neurons, ReLU, Adam |
| Predictors | 13 (LASSO + Boruta selection) |
| Development set | 6,599 admissions · 1,505 deaths (22.8%) |
| Held-out test set | 2,829 admissions · 645 deaths (22.8%) |
| Train AUC | 0.777 (95% CI 0.767–0.787) |
| Test AUC | 0.681 (95% CI 0.663–0.698) |
| Test accuracy | 78.3% (threshold 0.50) |

### Predictors

Continuous (standardized with training-set mean and **population** SD, `ddof=0`):
`age`, `hosp_los_days`, `heart_rate`, `sofa`, `spo2`, `resp_rate`, `bun`, `platelet`,
`temperature`, `hemoglobin`, `wbc`, `sbp_ni`.

Binary (kept as 0/1, **not** standardized): `malignant_cancer`.

### Preprocessing contract

`app.py` reproduces the training pipeline exactly:

1. Continuous inputs are winsorized to the training range (identical to the 1st/99th
   percentile bounds, because the modelling data had already been winsorized).
2. They are then standardized with the training-set mean and population SD. This
   reproduces `train_data_scaled.csv` to **1e-16** (verified at build time).
3. `malignant_cancer` is passed through unchanged.

Note on the test metrics: the original script standardized the test set with a scaler
fitted on the test set itself, which cannot be reproduced at serving time. The AUC
reported here applies the **training** mean/SD to the raw test set; the difference is
negligible (0.6806 vs 0.6800).

---

## How to use the app

1. Set the 13 predictors in the sidebar, or load one of the built-in example cases
   (typical / low-risk / high-risk, all synthetic).
2. Press **Predict risk**.
3. Read the probability, the risk band (`< 20%` low, `20–50%` intermediate, `≥ 50%` high)
   and the cohort percentile.
4. Inspect the SHAP waterfall: bars are in **percentage points** and sum exactly to the
   predicted probability minus the cohort baseline.

If an input changes, the previous result is discarded automatically — the app never shows
a stale prediction.

---

## Limitations

- **`hosp_los_days` is a retrospective variable.** For patients who die it effectively
  encodes time to death, so the score is a *retrospective risk-stratification tool*, not
  an admission-time early-warning score. It was retained because the published model
  includes it.
- Retrospective, single-database cohort (MIMIC-IV, one tertiary centre); external
  validity is untested.
- No external calibration analysis. Discrimination is moderate (test AUC ≈ 0.68), so
  probabilities are best read as relative risk.
- Missing values were imputed during model development; the app requires complete inputs.
- **Not a medical device.** Research and educational use only.
