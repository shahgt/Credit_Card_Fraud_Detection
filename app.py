import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def artifact_path(filename):
    return os.path.join(BASE_DIR, filename)


@st.cache_resource
def load_artifacts():
    filenames = [
        "fraud_detection_model.pkl",
        "fraud_threshold.pkl",
        "scaler.pkl",
        "amount_scaler.pkl",
        "feature_names.pkl",
    ]
    missing = [name for name in filenames if not os.path.exists(artifact_path(name))]
    if missing:
        raise FileNotFoundError("Missing model file(s): " + ", ".join(missing))

    model = joblib.load(artifact_path("fraud_detection_model.pkl"))
    threshold = float(joblib.load(artifact_path("fraud_threshold.pkl")))
    scaler = joblib.load(artifact_path("scaler.pkl"))
    amount_scaler = joblib.load(artifact_path("amount_scaler.pkl"))
    features = list(joblib.load(artifact_path("feature_names.pkl")))
    return model, threshold, scaler, amount_scaler, features


try:
    model, threshold, scaler, amount_scaler, features = load_artifacts()
except Exception as error:
    st.error(f"Could not load model files: {error}")
    st.stop()


def preprocess(input_data):
    """Prepare raw transaction rows using the same scalers as model training."""
    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    data = input_data.copy()
    data.columns = data.columns.astype(str).str.strip()

    # Normalize column capitalization and whitespace.
    expected = {str(name).lower(): name for name in features}
    expected.update({"time": "Time", "amount": "Amount", "amount_log": "Amount_log"})
    rename_map = {
        col: expected[col.lower()]
        for col in data.columns
        if col.lower() in expected and col != expected[col.lower()]
    }
    data.rename(columns=rename_map, inplace=True)

    # Time and Amount are needed to reproduce the training transformations.
    missing_base = [col for col in ["Time", "Amount"] if col not in data.columns]
    if missing_base:
        raise ValueError(
            f"Missing required column(s): {missing_base}. "
            f"CSV columns found: {list(data.columns)}"
        )

    for col in ["Time", "Amount"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    if data[["Time", "Amount"]].isnull().any().any():
        raise ValueError("Time and Amount must contain valid numeric values.")

    # Recalculate Amount_log from the original, unscaled Amount.
    data["Amount_log"] = np.log1p(data["Amount"].clip(lower=0))

    missing_features = [col for col in features if col not in data.columns]
    if missing_features:
        raise ValueError(
            f"Missing model feature(s): {missing_features}. "
            "Include Time, Amount, and all V1-V28 columns in the CSV."
        )

    prepared = data[features].copy()
    for col in features:
        prepared[col] = pd.to_numeric(prepared[col], errors="coerce")

    if prepared.isnull().any().any():
        bad_cols = prepared.columns[prepared.isnull().any()].tolist()
        raise ValueError(f"Blank or non-numeric values in: {bad_cols}")

    # Apply the exact fitted scalers from training.
    prepared[["Time", "Amount"]] = scaler.transform(prepared[["Time", "Amount"]])
    prepared[["Amount_log"]] = amount_scaler.transform(prepared[["Amount_log"]])

    return prepared[features]


def predict_transactions(data):
    processed = preprocess(data)
    probabilities = model.predict_proba(processed)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    return probabilities, predictions


# Header and navigation
st.title("💳 Credit Card Fraud Detection System")
st.write("Machine Learning Based Fraud Detection Using Optimized Random Forest")
st.divider()

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "Fraud Prediction", "Batch Prediction", "Model Information"],
)

# Dashboard
if page == "Dashboard":
    st.subheader("Fraud Detection Dashboard")
    st.info("Use Fraud Prediction for one transaction or Batch Prediction to upload a CSV.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Model", "Random Forest")
    c2.metric("Features", len(features))
    c3.metric("Fraud Threshold", f"{threshold:.4f}")

    st.subheader("Model Performance")
    st.write("Validation precision: 90.14%")
    st.write("Validation recall: 84.21%")
    st.caption("Previously recorded validation results, not live performance measurements.")

# Single transaction
elif page == "Fraud Prediction":
    st.subheader("Single Transaction Prediction")
    st.write("Enter the transaction details below.")

    with st.form("single_transaction_form"):
        amount = st.number_input("Transaction Amount", min_value=0.0, value=100.0, step=1.0)
        time_value = st.number_input("Transaction Time", min_value=0.0, value=10000.0, step=1.0)
        st.markdown("#### Transaction Features")

        extra_features = [f for f in features if f not in ["Time", "Amount", "Amount_log"]]
        values = {}
        cols = st.columns(2)
        for i, feature in enumerate(extra_features):
            with cols[i % 2]:
                values[feature] = st.number_input(
                    feature, value=0.0, format="%.6f", key=f"single_{feature}"
                )

        submitted = st.form_submit_button("Predict Transaction", type="primary")

    if submitted:
        row = {"Time": time_value, "Amount": amount}
        row.update(values)
        try:
            probabilities, predictions = predict_transactions(pd.DataFrame([row]))
            probability = float(probabilities[0])

            st.divider()
            if predictions[0] == 1:
                st.error("⚠️ FRAUDULENT TRANSACTION DETECTED")
            else:
                st.success("✅ GENUINE TRANSACTION")

            a, b = st.columns(2)
            a.metric("Fraud Probability", f"{probability * 100:.2f}%")
            b.metric("Decision Threshold", f"{threshold:.4f}")
        except Exception as error:
            st.error(f"Prediction error: {error}")

# Batch prediction
elif page == "Batch Prediction":
    st.subheader("Bulk Transaction Analysis")
    st.write("Upload a CSV containing Time, Amount, and all required transaction features (V1-V28).")

    uploaded_file = st.file_uploader("Upload Transaction CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            uploaded_data = pd.read_csv(uploaded_file)
            st.subheader("Uploaded Dataset Preview")
            st.dataframe(uploaded_data.head(), use_container_width=True)
            st.write(f"Rows: {uploaded_data.shape[0]} | Columns: {uploaded_data.shape[1]}")

            if st.button("Analyze Transactions", type="primary"):
                probabilities, predictions = predict_transactions(uploaded_data)

                results = uploaded_data.copy()
                results["Fraud_Probability"] = probabilities
                results["Predicted_Class"] = np.where(predictions == 1, "Fraud", "Genuine")

                fraud_count = int((predictions == 1).sum())
                genuine_count = int((predictions == 0).sum())

                st.success("Transaction analysis completed!")
                c1, c2, c3 = st.columns(3)
                c1.metric("Total Transactions", len(results))
                c2.metric("Fraud Transactions", fraud_count)
                c3.metric("Genuine Transactions", genuine_count)

                st.subheader("Prediction Results")
                st.dataframe(results, use_container_width=True)
                st.download_button(
                    "Download Prediction Report",
                    results.to_csv(index=False).encode("utf-8"),
                    "fraud_predictions.csv",
                    "text/csv",
                )
        except Exception as error:
            st.error(f"Could not process the uploaded CSV: {error}")

# Model information
elif page == "Model Information":
    st.subheader("Model Information")
    st.write("**Algorithm:** Optimized Random Forest")
    st.write("**Total Features:**", len(features))
    st.write("**Decision Threshold:**", threshold)
    st.write("**Model Type:**", type(model).__name__)
    st.markdown("#### Required Feature Names")
    st.write(features)
    st.success("All model artifacts loaded successfully.")
