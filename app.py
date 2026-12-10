"""FraudGuard: Streamlit interface.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import streamlit as st  # noqa: E402

from fraudguard.data import DatasetError, load_table, make_synthetic_transactions, validate_dataset  # noqa: E402
from fraudguard.pipeline import TrainingConfig, predict_one, train_and_evaluate  # noqa: E402

MAX_UPLOAD_ROWS = 300_000  # the full Kaggle dataset is 284,807 rows

st.set_page_config(page_title="FraudGuard: Credit Card Fraud Detection", page_icon="💳", layout="wide")

for key, default in {"raw": None, "source": None, "clean": None, "summary": None, "run": None}.items():
    st.session_state.setdefault(key, default)


def reset_downstream():
    st.session_state.clean = None
    st.session_state.summary = None
    st.session_state.run = None


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_data():
    st.header("1. Data")
    st.write(
        "Upload a transactions table with a 0/1 fraud column, such as the "
        "[Kaggle credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) "
        "(`creditcard.csv`, target column `Class`), or start with synthetic data."
    )
    col_upload, col_demo = st.columns([3, 2])
    with col_upload:
        uploaded = st.file_uploader("CSV or Excel file", type=["csv", "xls", "xlsx"])
        if uploaded is not None and st.session_state.source != uploaded.name:
            try:
                df = load_table(uploaded, uploaded.name)
            except DatasetError as exc:
                st.error(str(exc))
                return
            if len(df) > MAX_UPLOAD_ROWS:
                st.warning(f"Using the first {MAX_UPLOAD_ROWS:,} of {len(df):,} rows.")
                df = df.head(MAX_UPLOAD_ROWS)
            st.session_state.raw, st.session_state.source = df, uploaded.name
            reset_downstream()
    with col_demo:
        st.write("No dataset at hand?")
        if st.button("Use synthetic demo data (20,000 rows, 0.5% fraud)", use_container_width=True):
            st.session_state.raw = make_synthetic_transactions()
            st.session_state.source = "synthetic"
            reset_downstream()
        st.caption("Synthetic rows share the Kaggle schema (Time, V1 to V28, Amount, Class) but are generated, not real transactions.")

    df = st.session_state.raw
    if df is None:
        st.info("Load data to continue.")
        return

    st.subheader(f"Preview: {st.session_state.source}")
    st.write(f"{len(df):,} rows × {df.shape[1]} columns")
    st.dataframe(df.head(), use_container_width=True)

    default_target = list(df.columns).index("Class") if "Class" in df.columns else len(df.columns) - 1
    target = st.selectbox("Target column (1 = fraud, 0 = legitimate)", df.columns, index=default_target)
    try:
        clean, summary = validate_dataset(df, target)
    except DatasetError as exc:
        st.error(str(exc))
        reset_downstream()
        return
    if st.session_state.summary is None or st.session_state.summary.target != target:
        st.session_state.run = None
    st.session_state.clean, st.session_state.summary = clean, summary

    c1, c2, c3 = st.columns(3)
    c1.metric("Usable rows", f"{summary.rows:,}", help=f"{summary.dropped_rows:,} rows with missing values or duplicates removed")
    c2.metric("Fraud cases", f"{summary.fraud_count:,}")
    c3.metric("Fraud rate", f"{summary.fraud_rate:.3%}")
    if summary.dropped_columns:
        st.caption("Non-numeric columns ignored: " + ", ".join(summary.dropped_columns))
    st.success("Data is ready. Continue to Exploration or Training.")


def page_explore():
    st.header("2. Exploration")
    if st.session_state.clean is None:
        st.warning("Load a dataset on the Data page first.")
        return
    df, summary = st.session_state.clean, st.session_state.summary

    st.subheader("Class balance")
    st.bar_chart(df[summary.target].map({0: "Legitimate", 1: "Fraud"}).value_counts())
    st.write(
        f"Only **{summary.fraud_rate:.3%}** of rows are fraud. A model that always says "
        f"\"legitimate\" would score **{1 - summary.fraud_rate:.2%} accuracy** while catching nothing, "
        "which is why this app ranks models by precision-recall AUC, not accuracy."
    )

    st.subheader("Summary statistics")
    st.dataframe(df.describe().T, use_container_width=True)

    st.subheader("Correlation with the target")
    corr = df.corr(numeric_only=True)[summary.target].drop(summary.target).sort_values()
    fig, ax = plt.subplots(figsize=(8, max(3, len(corr) * 0.22)))
    corr.plot.barh(ax=ax, color=np.where(corr > 0, "#d9534f", "#4a7bd0"))
    ax.set_xlabel("Pearson correlation with fraud")
    st.pyplot(fig)
    plt.close(fig)


def page_train():
    st.header("3. Training")
    if st.session_state.clean is None:
        st.warning("Load a dataset on the Data page first.")
        return
    summary = st.session_state.summary

    c1, c2 = st.columns(2)
    test_pct = c1.slider("Test set size (%)", 10, 40, 20)
    balancing = c2.radio(
        "Class balancing (training data only)",
        ["undersample", "smote", "none"],
        format_func={"undersample": "Random undersampling", "smote": "SMOTE oversampling", "none": "None"}.get,
        horizontal=True,
    )
    models = st.multiselect(
        "Models",
        ["Logistic Regression", "Random Forest", "K-Nearest Neighbors"],
        default=["Logistic Regression", "Random Forest", "K-Nearest Neighbors"],
    )
    st.caption(
        "The test set is split off first and keeps the real fraud rate. Scaling and balancing are fitted on the "
        "training split only, so the scores below are what you would see on new, imbalanced data."
    )

    if st.button("Train models", type="primary", disabled=not models):
        config = TrainingConfig(test_size=test_pct / 100, balancing=balancing, models=tuple(models))
        with st.spinner("Training models..."):
            try:
                st.session_state.run = train_and_evaluate(st.session_state.clean, summary.target, config)
            except Exception as exc:  # surface sklearn errors to the user instead of crashing
                st.error(f"Training failed: {exc}")
                return

    run = st.session_state.run
    if run is not None:
        st.subheader("Results on the held-out test set")
        st.write(f"{run.test_rows:,} test rows, {run.test_fraud:,} of them fraud.")
        st.dataframe(
            run.summary().style.format({c: "{:.3f}" for c in ["Precision", "Recall", "F1", "PR AUC", "ROC AUC"]}),
            use_container_width=True,
        )
        st.caption("Precision: share of flagged transactions that were fraud. Recall: share of fraud that was caught.")


def page_evaluate():
    st.header("4. Evaluation")
    run = st.session_state.run
    if run is None:
        st.warning("Train models on the Training page first.")
        return

    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(12, 4.5))
    base_rate = run.test_fraud / run.test_rows
    for res in run.results.values():
        recall, precision = res.pr
        ax_pr.plot(recall, precision, label=f"{res.name} (AP {res.metrics['PR AUC']:.3f})")
        fpr, tpr = res.roc
        ax_roc.plot(fpr, tpr, label=f"{res.name} (AUC {res.metrics['ROC AUC']:.3f})")
    ax_pr.axhline(base_rate, ls="--", c="grey", label=f"No-skill ({base_rate:.3%})")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
    ax_roc.plot([0, 1], [0, 1], "k--", lw=1)
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    for ax in (ax_pr, ax_roc):
        ax.legend(fontsize=8)
    st.pyplot(fig)
    plt.close(fig)

    name = st.selectbox("Model details", list(run.results), index=list(run.results).index(run.best().name))
    res = run.results[name]
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Confusion matrix** (threshold 0.5)")
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        sns.heatmap(res.confusion, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"])
        ax.set(xlabel="Predicted", ylabel="Actual")
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        st.write("**Classification report**")
        st.dataframe(pd.DataFrame(res.report).T.round(3), use_container_width=True)

    if res.feature_importance is not None:
        st.write("**Top 10 features** (Random Forest impurity importance)")
        st.bar_chart(res.feature_importance.head(10))


def page_predict():
    st.header("5. Predict")
    run = st.session_state.run
    if run is None:
        st.warning("Train models on the Training page first.")
        return
    df, summary = st.session_state.clean, st.session_state.summary
    name = st.selectbox("Model", list(run.results), index=list(run.results).index(run.best().name))

    st.write("Start from a real row of the dataset, then edit any value.")
    pick = st.radio("Start from", ["Median transaction", "Random fraud case", "Random legitimate case"], horizontal=True)
    if pick == "Median transaction":
        base = df[run.features].median()
    else:
        label = 1 if pick == "Random fraud case" else 0
        key = f"example_{label}"
        if key not in st.session_state or st.button("Pick another example"):
            st.session_state[key] = df[df[summary.target] == label][run.features].sample(1).iloc[0]
        base = st.session_state[key]

    with st.form("predict"):
        cols = st.columns(4)
        values = {f: cols[i % 4].number_input(f, value=float(base[f]), format="%.4f") for i, f in enumerate(run.features)}
        submitted = st.form_submit_button("Predict fraud risk", type="primary")
    if submitted:
        prob = predict_one(run.results[name], values, run.features)
        (st.error if prob >= 0.5 else st.success)(
            f"{'Likely fraud' if prob >= 0.5 else 'Likely legitimate'}: fraud probability {prob:.1%}"
        )
        st.progress(min(max(prob, 0.0), 1.0))


PAGES = {
    "1. Data": page_data,
    "2. Exploration": page_explore,
    "3. Training": page_train,
    "4. Evaluation": page_evaluate,
    "5. Predict": page_predict,
}

st.title("💳 FraudGuard")
st.caption("Credit card fraud detection with imbalance-aware training and honest evaluation.")
choice = st.sidebar.radio("Navigate", list(PAGES))
st.sidebar.markdown(
    "---\n[Source on GitHub](https://github.com/youssefmoharm/Credit-card-fraud-detector-)"
)
PAGES[choice]()
