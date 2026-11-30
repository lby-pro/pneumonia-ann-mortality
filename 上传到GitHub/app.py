# -*- coding: utf-8 -*-
"""In-hospital mortality risk prediction for pneumonia patients.

Streamlit front-end for a trained scikit-learn MLPClassifier (ANN).
The preprocessing pipeline mirrors the training script exactly:
  * 12 continuous predictors are standardized with TRAINING-set mean / SD (ddof=0),
    which reproduces data/train_data_scaled.csv to 1e-16;
  * malignant_cancer is a 0/1 indicator and is NOT standardized;
  * values outside the training range are winsorized to that range before scaling.

Explainability uses SHAP KernelExplainer over 25 k-means centroids of the training
set (synthetic background -> no patient records are shipped with the app).
"""

import warnings
warnings.filterwarnings("ignore")

import io
import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ================================================================
# CONFIG
# ================================================================
MODEL_FILE = "ann_model.pkl"
ASSETS_FILE = "app_assets.pkl"

APP_TITLE = "In-Hospital Mortality Risk Prediction"
APP_SUBTITLE = ("Pneumonia admissions · MIMIC-IV · Artificial neural network "
                "(13 predictors)")
OUTCOME_LABEL = "In-hospital mortality"

SHAP_IMG_WIDTH = 700
ROC_IMG_WIDTH = 520

# risk strata
HIGH_THRESHOLD = 0.50
MID_THRESHOLD = 0.20

st.set_page_config(page_title=APP_TITLE, page_icon="🫀", layout="wide",
                   initial_sidebar_state="expanded")

APP_DIR = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def load_model():
    with open(os.path.join(APP_DIR, MODEL_FILE), "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_assets():
    with open(os.path.join(APP_DIR, ASSETS_FILE), "rb") as f:
        return pickle.load(f)


MODEL = load_model()
ASSETS = load_assets()

FEATURE_ORDER = ASSETS["feature_order"]
CONTINUOUS_VARS = ASSETS["continuous_vars"]
SCALER_PARAMS = ASSETS["scaler_params"]
DEFAULTS = ASSETS["defaults"]
RANGES = ASSETS["ranges"]
PRESETS = ASSETS["presets"]
INFO = ASSETS["train_info"]
ROC = ASSETS["roc_test"]
PRED_DIST = np.asarray(ASSETS["pred_dist"], dtype=float)

# ---- static description of every continuous predictor ----
SPEC = {
    "age": {"label": "Age", "unit": "years", "step": 1.0,
            "help": "Age at hospital admission."},
    "hosp_los_days": {"label": "Hospital length of stay", "unit": "days", "step": 0.5,
                      "help": "Total days from admission to discharge or death. "
                              "This is a retrospective variable — see the note on the About tab."},
    "heart_rate": {"label": "Heart rate", "unit": "bpm", "step": 1.0,
                   "help": "Heart rate on the first ICU day."},
    "sofa": {"label": "SOFA score", "unit": "points", "step": 1.0,
             "help": "Sequential Organ Failure Assessment score (0-24)."},
    "spo2": {"label": "SpO2", "unit": "%", "step": 1.0,
             "help": "Peripheral oxygen saturation on the first ICU day."},
    "resp_rate": {"label": "Respiratory rate", "unit": "breaths/min", "step": 1.0,
                  "help": "Respiratory rate on the first ICU day."},
    "bun": {"label": "Blood urea nitrogen", "unit": "mg/dL", "step": 0.5,
            "help": "Serum BUN on the first ICU day."},
    "platelet": {"label": "Platelet count", "unit": "×10³/µL", "step": 1.0,
                 "help": "Platelet count on the first ICU day."},
    "temperature": {"label": "Body temperature", "unit": "°C", "step": 0.1,
                    "help": "Temperature on the first ICU day."},
    "hemoglobin": {"label": "Hemoglobin", "unit": "g/dL", "step": 0.1,
                   "help": "Hemoglobin on the first ICU day."},
    "wbc": {"label": "White blood cell count", "unit": "×10³/µL", "step": 0.1,
            "help": "WBC count on the first ICU day."},
    "sbp_ni": {"label": "Systolic blood pressure (non-invasive)", "unit": "mmHg", "step": 1.0,
               "help": "Non-invasive systolic blood pressure on the first ICU day."},
}

CATEGORICAL_META = {
    "malignant_cancer": {"label": "Malignant cancer",
                         "options": {0: "No", 1: "Yes"},
                         "help": "History of malignant cancer (Charlson comorbidity)."},
}

# ---- continuous meta: snap the slider bounds inside the observed training range ----
FEATURE_META = {}
for _v in CONTINUOUS_VARS:
    _lo_raw, _hi_raw = RANGES[_v]
    _lo = float(np.ceil(_lo_raw * 100) / 100)
    _hi = float(np.floor(_hi_raw * 100) / 100)
    _default = float(np.clip(round(DEFAULTS[_v], 2), _lo, _hi))
    FEATURE_META[_v] = dict(SPEC[_v], lo=_lo, hi=_hi, default=_default)

LABELS = {**{k: m["label"] for k, m in FEATURE_META.items()},
          **{k: m["label"] for k, m in CATEGORICAL_META.items()}}

# short labels used inside the SHAP figure only (long names collide with the bars)
SHORT_LABELS = {
    "age": "Age", "hosp_los_days": "LOS", "heart_rate": "Heart rate", "sofa": "SOFA",
    "spo2": "SpO2", "resp_rate": "Respiratory rate", "bun": "BUN",
    "platelet": "Platelet", "temperature": "Temperature", "hemoglobin": "Hemoglobin",
    "wbc": "WBC", "sbp_ni": "SBP (non-invasive)", "malignant_cancer": "Malignant cancer",
}


def fmt_num(x: float) -> str:
    """Compact number for tables: up to 2 decimals, no trailing zeros."""
    return f"{float(x):,.2f}".rstrip("0").rstrip(".")


# ================================================================
# Preprocessing — mirrors the training pipeline
# ================================================================
def preprocess(raw: dict):
    """raw clinical input -> (model-ready frame, display frame, winsorized notes).

    The display frame keeps the clinical units after winsorization, so the SHAP plot
    can label each row with a value a clinician recognises (e.g. 145 bpm) instead of
    the standardized z-score.
    """
    row, disp, clamped = {}, {}, []
    for v in FEATURE_ORDER:
        if v in CONTINUOUS_VARS:
            val = float(raw[v])
            lo, hi = SCALER_PARAMS[v]["min"], SCALER_PARAMS[v]["max"]
            if val < lo:
                clamped.append(f"{LABELS[v]}: {val:g} → {lo:.2f} (below the training range)")
                val = lo
            elif val > hi:
                clamped.append(f"{LABELS[v]}: {val:g} → {hi:.2f} (above the training range)")
                val = hi
            disp[v] = val
            row[v] = (val - SCALER_PARAMS[v]["mean"]) / SCALER_PARAMS[v]["std"]
        else:
            disp[v] = float(raw[v])
            row[v] = float(raw[v])
    return (pd.DataFrame([row], columns=FEATURE_ORDER),
            pd.DataFrame([disp], columns=FEATURE_ORDER),
            clamped)


# ================================================================
# SHAP
# ================================================================
@st.cache_resource
def get_shap_explainer():
    import shap
    return shap.KernelExplainer(
        lambda X: MODEL.predict_proba(pd.DataFrame(X, columns=FEATURE_ORDER))[:, 1],
        ASSETS["shap_background"],
    )


def compute_shap(X_model_input: pd.DataFrame):
    """Return (explanation, {feature: contribution}) — names and values always paired."""
    explainer = get_shap_explainer()
    try:                                    # shap >= 0.45
        sv = explainer(X_model_input, silent=True)
    except TypeError:                       # older shap
        import shap
        vals = explainer.shap_values(X_model_input, nsamples=300, silent=True)
        if isinstance(vals, list):
            vals = vals[-1] if len(vals) > 1 else vals[0]
        sv = shap.Explanation(values=np.asarray(vals),
                              base_values=explainer.expected_value,
                              data=X_model_input.iloc[0].values,
                              feature_names=list(X_model_input.columns))
    # pair name <-> value in the SAME zip so later sorting can never misalign them
    contrib = {n: float(v) for n, v in zip(list(sv.feature_names), np.ravel(sv.values[0]))}
    return sv, contrib


def shap_figure(sv, X_display: pd.DataFrame, prob: float):
    """Waterfall in clinical units (display data) while keeping SHAP attributions."""
    import shap
    disp = shap.Explanation(
        values=np.asarray(sv.values),
        base_values=np.asarray(sv.base_values),
        data=X_display.values,          # keep (1, n_features) shape to match values
        feature_names=[SHORT_LABELS.get(c, c) for c in X_display.columns],
    )
    fig = plt.figure(figsize=(9.2, 5.6), dpi=110)
    shap.plots.waterfall(disp[0], max_display=len(FEATURE_ORDER), show=False)
    fig.suptitle(f"Feature contributions — predicted risk {prob * 100:.1f}%",
                 fontsize=11, fontweight="bold", y=1.03)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    buf.seek(0)          # CRITICAL: savefig leaves the pointer at EOF
    return buf


# ================================================================
# Figures
# ================================================================
def risk_gauge(prob: float):
    """Doughnut-style gauge rendered to a fixed-width PNG (no needle/text overlap)."""
    fig, ax = plt.subplots(figsize=(3.9, 3.0), dpi=130)
    left, theta, n_seg = np.pi * 0.75, np.pi * 1.5, 140
    step = theta / (n_seg - 1)
    for i in range(n_seg):
        t = left + i * step
        frac = i / (n_seg - 1)
        color = "#2e9e5b" if frac < MID_THRESHOLD else ("#f2b134" if frac < HIGH_THRESHOLD else "#d64545")
        ax.plot([np.cos(t), np.cos(t + step * 1.25)],
                [np.sin(t), np.sin(t + step * 1.25)],
                lw=11, color=color, solid_capstyle="butt")

    band_color = ("#d64545" if prob >= HIGH_THRESHOLD
                  else ("#c98a12" if prob >= MID_THRESHOLD else "#2e9e5b"))
    ang = left + theta * min(max(prob, 0.0), 1.0)
    ax.plot([0.85 * np.cos(ang)], [0.85 * np.sin(ang)], marker="o", ms=15,
            mfc="white", mec=band_color, mew=4.5, zorder=5)

    ax.text(0, -0.02, f"{prob * 100:.1f}%", ha="center", va="center",
            fontsize=31, fontweight="bold", color=band_color)
    ax.text(0, -0.36, OUTCOME_LABEL, ha="center", va="center", fontsize=9.5, color="#555555")
    ax.text(-0.80, -0.80, "0%", ha="center", va="center", fontsize=8.5, color="#888888")
    ax.text(0.80, -0.80, "100%", ha="center", va="center", fontsize=8.5, color="#888888")

    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-0.95, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    buf.seek(0)
    return buf


def roc_figure():
    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=120)
    ax.plot(ROC["fpr"], ROC["tpr"], color="#1f4e79", lw=2.2,
            label=f"ANN: AUC {ROC['auc']:.3f} "
                  f"(95% CI {ROC['auc_lo']:.3f}–{ROC['auc_hi']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#999999", lw=1.2, label="Chance")
    ax.set_xlabel("1 − Specificity (false positive rate)")
    ax.set_ylabel("Sensitivity (true positive rate)")
    ax.set_title(f"ROC curve — held-out test set (n = {ROC['n_test']:,})", fontsize=11)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    ax.grid(alpha=0.25)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


# ================================================================
# Sidebar
# ================================================================
def _apply_preset():
    name = st.session_state.get("preset_select")
    if name in PRESETS:
        for v, val in PRESETS[name].items():
            st.session_state[f"in_{v}"] = int(val) if v in CATEGORICAL_META else float(val)


def _reset_inputs():
    for v, m in FEATURE_META.items():
        st.session_state[f"in_{v}"] = m["default"]
    for v, m in CATEGORICAL_META.items():
        st.session_state[f"in_{v}"] = int(DEFAULTS[v])


def sidebar_inputs():
    # seed the widgets once; afterwards Session State is the single source of truth
    for v, m in FEATURE_META.items():
        st.session_state.setdefault(f"in_{v}", m["default"])
    for v, m in CATEGORICAL_META.items():
        st.session_state.setdefault(f"in_{v}", int(DEFAULTS[v]))

    with st.sidebar:
        st.markdown("### Patient inputs")

        st.selectbox("Load an example case", ["— manual entry —"] + list(PRESETS),
                     key="preset_select", on_change=_apply_preset)
        st.button("↺ Reset to cohort medians", on_click=_reset_inputs, width="stretch")
        st.divider()

        st.markdown("#### Continuous variables")
        for v, m in FEATURE_META.items():
            st.slider(f"{m['label']} ({m['unit']})", m["lo"], m["hi"],
                      step=float(m["step"]), key=f"in_{v}", help=m["help"])

        st.markdown("#### Comorbidity")
        for v, m in CATEGORICAL_META.items():
            opts = list(m["options"].keys())
            st.selectbox(m["label"], opts, key=f"in_{v}",
                         format_func=lambda x, o=m["options"]: o[x], help=m["help"])

        st.divider()
        clicked = st.button("🔮 Predict risk", type="primary", width="stretch")

    raw = {v: st.session_state[f"in_{v}"] for v in FEATURE_ORDER}
    return raw, clicked


# ================================================================
# Tabs
# ================================================================
def tab_prediction(raw, clicked, sig, result):
    if not clicked and result is None:
        st.info("Set the patient characteristics in the sidebar, then press "
                "**🔮 Predict risk**. The model returns a probability, a risk band and "
                "a SHAP explanation for this individual.")
        if st.button("▶ Run with the current inputs", type="primary"):
            st.session_state["force_predict"] = True
            st.rerun()
        return

    if result is None:
        return

    prob, clamped = result["prob"], result["clamped"]

    col_in, col_out = st.columns([1.05, 1], gap="large")

    with col_in:
        st.markdown("#### Entered patient profile")
        rows = []
        for v in FEATURE_ORDER:
            if v in CATEGORICAL_META:
                val = CATEGORICAL_META[v]["options"][int(raw[v])]
                med = "—"
            else:
                val = f"{float(raw[v]):g} {FEATURE_META[v]['unit']}"
                med = fmt_num(DEFAULTS[v])
            rows.append({"Predictor": LABELS[v], "Value": val, "Cohort median": med})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption("Continuous predictors are winsorized to the training range and then "
                   "standardized with training-set mean ± SD. Malignant cancer enters as a "
                   "0/1 indicator without standardization.")

    with col_out:
        st.markdown("#### Predicted risk")
        c1, c2 = st.columns([1, 1.05])
        with c1:
            st.image(risk_gauge(prob), width=360)
        with c2:
            pct = float((PRED_DIST < prob).mean() * 100)
            band = "High" if prob >= HIGH_THRESHOLD else ("Intermediate" if prob >= MID_THRESHOLD else "Low")
            st.metric("Probability of in-hospital death", f"{prob * 100:.1f}%",
                      delta=f"{band} risk band", delta_color="off")
            st.progress(min(max(prob, 0.0), 1.0))
            st.caption(f"Higher than **{pct:.0f}%** of the development cohort "
                       f"(median predicted risk {np.median(PRED_DIST) * 100:.1f}%).")

        if prob >= HIGH_THRESHOLD:
            st.error("**High risk.** Escalate monitoring, reassess organ function and "
                     "consider goals-of-care discussion.", icon="🚨")
        elif prob >= MID_THRESHOLD:
            st.warning("**Intermediate risk.** Close monitoring and early treatment "
                       "escalation if the trajectory worsens.", icon="⚠️")
        else:
            st.success("**Low risk.** Standard management with routine reassessment.", icon="✅")

        if clamped:
            with st.expander("⚠️ Inputs outside the training range were winsorized"):
                for c in clamped:
                    st.write(f"- {c}")

    st.divider()
    st.markdown("#### Why this prediction? (SHAP)")
    try:
        X_model, X_display, _ = preprocess(raw)
        sv, contrib = compute_shap(X_model)
        base = float(np.ravel(sv.base_values)[0])

        mid_l, mid_c, mid_r = st.columns([0.02, 0.96, 0.02])
        with mid_c:
            st.image(shap_figure(sv, X_display, prob), width=SHAP_IMG_WIDTH)

        ups = sorted([(k, v) for k, v in contrib.items() if v > 0], key=lambda kv: -kv[1])[:3]
        downs = sorted([(k, v) for k, v in contrib.items() if v < 0], key=lambda kv: kv[1])[:3]

        st.markdown(
            f"Bars show how each predictor moves this patient away from the average "
            f"patient in the development cohort (baseline risk **{base * 100:.1f}%**); "
            f"they add up exactly to the predicted **{prob * 100:.1f}%**."
        )
        lines = []
        if ups:
            lines.append("**Raising the risk:** " + "; ".join(
                f"{LABELS[k]} (+{v * 100:.1f} pp)" for k, v in ups))
        if downs:
            lines.append("**Lowering the risk:** " + "; ".join(
                f"{LABELS[k]} ({v * 100:.1f} pp)" for k, v in downs))
        for ln in lines:
            st.markdown("- " + ln)

        with st.expander("Full contribution table"):
            tbl = pd.DataFrame(
                [{"Predictor": LABELS[k], "Contribution (percentage points)": round(v * 100, 2)}
                 for k, v in sorted(contrib.items(), key=lambda kv: -abs(kv[1]))]
            )
            st.dataframe(tbl, width="stretch", hide_index=True)
    except Exception as e:  # noqa: BLE001
        st.warning(f"The SHAP explanation could not be computed ({e}). "
                   f"The predicted probability above is unaffected.")


def tab_performance():
    st.markdown("#### Model performance")
    lo_t, hi_t = INFO["auc_train_lo"], INFO["auc_train_hi"]
    lo_e, hi_e = INFO["auc_test_lo"], INFO["auc_test_hi"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test AUC", f"{INFO['auc_test']:.3f}", f"95% CI {lo_e:.3f}–{hi_e:.3f}",
              delta_color="off")
    c2.metric("Train AUC", f"{INFO['auc_train']:.3f}", f"95% CI {lo_t:.3f}–{hi_t:.3f}",
              delta_color="off")
    c3.metric("Test accuracy", f"{INFO['acc_test'] * 100:.1f}%",
              f"threshold = {HIGH_THRESHOLD:.2f}", delta_color="off")
    c4.metric("Test set size", f"{INFO['n_test']:,}",
              f"{INFO['events_test']:,} deaths", delta_color="off")

    col_roc, col_txt = st.columns([1, 1], gap="large")
    with col_roc:
        st.image(roc_figure(), width=ROC_IMG_WIDTH)
    with col_txt:
        st.markdown(
            f"""
**Development set** · {INFO['n_train']:,} admissions, {INFO['events_train']:,} in-hospital
deaths (event rate {INFO['event_rate_train'] * 100:.1f}%).

**Held-out test set** · {INFO['n_test']:,} admissions, {INFO['events_test']:,} deaths
(event rate {INFO['event_rate_test'] * 100:.1f}%).

**Algorithm** · {INFO['model']} with one hidden layer of {INFO['hidden_layers'][0]} neurons
({INFO['activation']} activation), trained on 13 predictors selected by LASSO and
Boruta.

**Preprocessing** · 12 continuous predictors standardized with training-set mean and
SD (population SD, matching scikit-learn's `StandardScaler`); the malignant-cancer
indicator kept as 0/1. The pipeline reproduces the training matrices to machine
precision.
            """
        )

    st.divider()
    st.markdown("#### Predictors in the final model")
    tbl = pd.DataFrame({
        "#": range(1, len(FEATURE_ORDER) + 1),
        "Predictor": [LABELS[v] for v in FEATURE_ORDER],
        "Unit": [FEATURE_META[v]["unit"] if v in FEATURE_META else "0 / 1" for v in FEATURE_ORDER],
        "Type": ["Continuous (standardized)" if v in CONTINUOUS_VARS else "Binary indicator"
                 for v in FEATURE_ORDER],
        "Training range": [
            f"{fmt_num(RANGES[v][0])} – {fmt_num(RANGES[v][1])}" if v in RANGES else "0 / 1"
            for v in FEATURE_ORDER],
    })
    st.dataframe(tbl, width="stretch", hide_index=True)

    st.caption("Discrimination is moderate: the test AUC is ~0.68, so the model is a "
               "risk-stratification aid rather than a stand-alone decision rule. "
               "Calibration on an external cohort has not been assessed.")


def tab_about():
    st.markdown("#### About this application")
    st.markdown(
        """
This app turns the ANN model from the pneumonia in-hospital-mortality pipeline into an
interactive risk calculator. It is meant for **teaching, method demonstration and
retrospective research**, and it is the deployment companion of the modelling notebook
in this repository.

**How to use it**

1. Enter the 13 predictors in the sidebar, or load one of the built-in example cases.
2. Press **Predict risk** to obtain the probability, the risk band and the percentile
   within the development cohort.
3. Read the SHAP panel to see which predictors push this patient's risk up or down.

**What the model predicts**

The probability that a patient admitted with pneumonia dies during the same hospital
admission. The outcome is `hosp_expire_flag` (1 = in-hospital death).
        """
    )

    st.warning(
        "**Important limitation — hospital length of stay.** `hosp_los_days` is measured "
        "over the whole admission, so for patients who die it effectively encodes "
        "time-to-death. It was retained because the published model includes it, which "
        "means the score is a **retrospective risk-stratification tool, not an "
        "admission-time early-warning score**. Do not use it to decide treatment before "
        "the length of stay is known.",
        icon="⚠️",
    )

    with st.expander("Other limitations"):
        st.markdown(
            """
- **Retrospective, single-database cohort.** Trained and tested on MIMIC-IV pneumonia
  admissions from one tertiary centre; external validity is unknown.
- **No calibration analysis on an external cohort.** Discrimination (AUC ≈ 0.68 on the
  held-out set) is moderate; predicted probabilities should be interpreted as relative
  risk rather than exact absolute risk.
- **Missing data were imputed during model development** (MissForest / KNN). The app
  requires complete inputs and does not reproduce the imputation step.
- **Not a medical device.** Output must never replace clinical judgement.
            """
        )

    st.divider()
    st.caption("For research and education only. Not intended for clinical decision-making.")


# ================================================================
# Main
# ================================================================
def main():
    st.markdown(
        f"""
        <div style='background:linear-gradient(90deg,#1f4e79,#2d6da3);padding:20px 26px;
                    border-radius:14px;color:white;'>
            <h1 style='margin:0;font-size:24px;'>{APP_TITLE}</h1>
            <p style='margin:8px 0 0;font-size:13.5px;opacity:0.92;'>{APP_SUBTITLE}</p>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("")

    raw, clicked = sidebar_inputs()
    sig = tuple(float(raw[v]) for v in FEATURE_ORDER)

    forced = st.session_state.pop("force_predict", False)
    if clicked or forced:
        X_model, _, clamped = preprocess(raw)
        prob = float(MODEL.predict_proba(X_model)[0, 1])
        st.session_state["result"] = {"prob": prob, "clamped": clamped, "sig": sig}
    elif st.session_state.get("result", {}).get("sig") != sig:
        # inputs changed since the last prediction -> never show a stale number
        st.session_state.pop("result", None)

    result = st.session_state.get("result")

    t1, t2, t3 = st.tabs(["🩺 Risk prediction", "📊 Model performance", "ℹ️ About & limitations"])
    with t1:
        tab_prediction(raw, clicked, sig, result)
    with t2:
        tab_performance()
    with t3:
        tab_about()

    st.divider()
    st.caption("⚠️ Research and educational use only — not a substitute for clinical judgement.")


if __name__ == "__main__":
    main()
