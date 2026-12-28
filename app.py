"""Streamlit app: Credit Card Fraud Detection.
Run:  streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st
from train_model import FEATURES, THRESHOLD, add_features

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳")


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


def predict(df):
    X = add_features(df)[FEATURES]
    proba = load_model().predict_proba(X)[:, 1]
    out = df.copy()
    out["fraud_probability"] = proba
    out["prediction"] = ["FRAUD" if p >= THRESHOLD else "Genuine" for p in proba]
    return out


st.title("💳 Credit Card Fraud Detection")
st.write(
    "This app flags fraudulent card transactions. Model: **Random Forest** "
    "(200 trees) — in the project it beat the deep-learning MLP "
    "(test PR-AUC 0.810 vs 0.664). A transaction is flagged when its fraud "
    f"probability reaches the chosen threshold of **{THRESHOLD}**. "
    "V1–V28 are anonymised PCA features from the dataset, so the easiest "
    "way to try the app is the sample data or a CSV upload below."
)

with st.sidebar:
    st.header("Model performance (from MDD report)")
    st.metric("Test PR-AUC", "0.810")
    st.metric("Test precision", "0.927")
    st.metric("Test recall", "0.800")
    st.metric("Test F1-score", "0.859")
    st.info("On the test set the model caught 76 of 95 frauds with only "
            "6 false alarms (threshold 0.230, chosen on validation data). "
            "Fraud is only 0.173% of transactions, so accuracy alone "
            "(99.83% for a dummy model that catches nothing) is misleading.")

tab_sample, tab_upload, tab_manual = st.tabs(
    ["▶ Try sample transactions", "📁 Upload CSV (batch)", "✏️ Manual entry"])

with tab_sample:
    st.write("10 sample transactions from the dataset (5 genuine, 5 fraud) "
             "are included in `sample_transactions.csv`.")
    if st.button("Predict on sample transactions", type="primary"):
        sample = pd.read_csv("sample_transactions.csv")
        result = predict(sample)
        cols = ["Time", "Amount"] + (["Class"] if "Class" in result else []) + \
               ["fraud_probability", "prediction"]
        st.dataframe(result[cols].style.format(
            {"fraud_probability": "{:.1%}", "Amount": "{:.2f}"}), hide_index=True)
        st.caption("Class = actual label (1 = fraud). Compare it with the prediction.")

with tab_upload:
    st.write("Upload a CSV with columns `Time, V1, V2, …, V28, Amount` "
             "(the same format as creditcard.csv). A `Class` column is optional.")
    uploaded = st.file_uploader("Choose a CSV file", type="csv")
    if uploaded is not None:
        data = pd.read_csv(uploaded)
        needed = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
        missing = [c for c in needed if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            result = predict(data)
            flagged = int((result["prediction"] == "FRAUD").sum())
            st.success(f"Predicted {len(result)} transactions: "
                       f"{flagged} flagged as FRAUD, {len(result) - flagged} genuine.")
            st.dataframe(result[["Time", "Amount", "fraud_probability",
                                 "prediction"]].style.format(
                {"fraud_probability": "{:.1%}", "Amount": "{:.2f}"}),
                hide_index=True)
            st.download_button("Download predictions as CSV",
                               result.to_csv(index=False),
                               "fraud_predictions.csv", "text/csv")

with tab_manual:
    st.write("Enter one transaction manually. V1–V28 default to 0 "
             "(an average transaction); change them to test other cases.")
    time_val = st.number_input("Time (seconds from first transaction)",
                               min_value=0.0, value=50000.0, step=100.0)
    amount = st.number_input("Amount", min_value=0.0, value=100.0, step=1.0)
    values = {}
    with st.expander("V1 – V28 (PCA features)"):
        cols = st.columns(4)
        for i in range(1, 29):
            values[f"V{i}"] = cols[(i - 1) % 4].number_input(
                f"V{i}", value=0.0, step=0.1, format="%.4f")
    if st.button("Predict this transaction", type="primary"):
        row = pd.DataFrame([{"Time": time_val, "Amount": amount, **values}])
        result = predict(row)
        proba = float(result.loc[0, "fraud_probability"])
        st.metric("Fraud probability", f"{proba:.1%}")
        st.progress(min(proba, 1.0))
        if proba >= THRESHOLD:
            st.error(f"⚠️ FRAUD flagged — probability {proba:.1%} ≥ {THRESHOLD}.")
        else:
            st.success(f"✅ Genuine — probability {proba:.1%} < {THRESHOLD}.")

st.divider()
st.caption("Capstone project by Mahima J. Patel. Full details: "
           "Credit_Card_Fraud_Detection_MDD_Report.pdf in this folder. "
           "The 99 MB creditcard.csv is not included (too big for GitHub); "
           "model.pkl is ready to use. To retrain, download the dataset from "
           "Kaggle, rename it creditcard.csv, keep it beside train_model.py "
           "and run: python train_model.py")
