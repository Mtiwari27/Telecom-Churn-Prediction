"""Streamlit application for individual and batch telecom churn prediction.

Run:
    streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocessing import (
    CATEGORICAL_COLUMNS,
    NUMERICAL_COLUMNS,
    FEATURE_COLUMNS,
    get_data_paths,
    prepare_features,
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

st.set_page_config(
    page_title="Telecom Churn Prediction",
    page_icon="📡",
    layout="wide",
)


@st.cache_resource
def load_selected_model():
    metadata_path = MODEL_DIR / "model_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            "Trained model not found. Run `python train.py` first."
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model_path = MODEL_DIR / metadata["best_model_file"]
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Run `python train.py` again."
        )

    return joblib.load(model_path), metadata


def predict_dataframe(model, raw_data):
    """Prepare raw customer rows and return predictions and churn probabilities."""
    X = prepare_features(raw_data)
    predictions = model.predict(X)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)[:, 1]
    else:
        probabilities = [None] * len(X)

    result = raw_data.copy()
    result["Predicted Churn"] = [
        "Churn" if int(value) == 1 else "Stay" for value in predictions
    ]
    result["Churn Probability"] = probabilities
    return result


def main():
    st.title("📡 Telecom Customer Churn Prediction")
    st.caption(
        "Predict customer churn using a machine-learning pipeline trained "
        "on the Orange Telecom dataset."
    )

    try:
        model, metadata = load_selected_model()
    except (FileNotFoundError, KeyError, ValueError) as error:
        st.error(str(error))
        st.info("From the project directory, run: `python train.py`")
        st.stop()

    st.sidebar.header("Model information")
    st.sidebar.success(metadata["best_model"])
    st.sidebar.caption("Selected using internal validation F1-score.")

    individual_tab, batch_tab = st.tabs(
        ["Individual prediction", "Batch CSV prediction"]
    )

    with individual_tab:
        st.subheader("Enter customer information")
        st.write(
            "Provide the customer's account, plan and usage details. "
            "The application applies the same preprocessing used during training."
        )

        with st.form("customer_input_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                state = st.selectbox(
                    "State",
                    options=[
                        "AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE",
                        "FL", "GA", "HI", "IA", "ID", "IL", "IN", "KS", "KY",
                        "LA", "MA", "MD", "ME", "MI", "MN", "MO", "MS", "MT",
                        "NC", "ND", "NE", "NH", "NJ", "NM", "NV", "NY", "OH",
                        "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT",
                        "VA", "VT", "WA", "WI", "WV", "WY",
                    ],
                )
                account_length = st.number_input(
                    "Account length (days)", min_value=1, max_value=500, value=100
                )
                area_code = st.selectbox("Area code", [408, 415, 510])
                international_plan = st.selectbox(
                    "International plan", ["No", "Yes"]
                )

            with col2:
                voice_mail_plan = st.selectbox("Voice mail plan", ["No", "Yes"])
                number_vmail_messages = st.number_input(
                    "Voicemail messages", min_value=0, max_value=100, value=0
                )
                total_day_minutes = st.number_input(
                    "Total day minutes", min_value=0.0, value=180.0
                )
                total_day_calls = st.number_input(
                    "Total day calls", min_value=0, value=100
                )
                total_eve_minutes = st.number_input(
                    "Total evening minutes", min_value=0.0, value=200.0
                )
                total_eve_calls = st.number_input(
                    "Total evening calls", min_value=0, value=100
                )

            with col3:
                total_night_minutes = st.number_input(
                    "Total night minutes", min_value=0.0, value=200.0
                )
                total_night_calls = st.number_input(
                    "Total night calls", min_value=0, value=100
                )
                total_intl_minutes = st.number_input(
                    "Total international minutes", min_value=0.0, value=10.0
                )
                total_intl_calls = st.number_input(
                    "Total international calls", min_value=0, value=4
                )
                customer_service_calls = st.number_input(
                    "Customer service calls", min_value=0, value=1
                )

            submitted = st.form_submit_button(
                "Predict churn", type="primary", use_container_width=True
            )

        if submitted:
            customer = pd.DataFrame([{
                "State": state,
                "Account length": account_length,
                "Area code": area_code,
                "International plan": international_plan,
                "Voice mail plan": voice_mail_plan,
                "Number vmail messages": number_vmail_messages,
                "Total day minutes": total_day_minutes,
                "Total day calls": total_day_calls,
                "Total eve minutes": total_eve_minutes,
                "Total eve calls": total_eve_calls,
                "Total night minutes": total_night_minutes,
                "Total night calls": total_night_calls,
                "Total intl minutes": total_intl_minutes,
                "Total intl calls": total_intl_calls,
                "Customer service calls": customer_service_calls,
            }])

            prediction_result = predict_dataframe(model, customer)
            predicted_status = prediction_result.iloc[0]["Predicted Churn"]
            probability = prediction_result.iloc[0]["Churn Probability"]

            if predicted_status == "Churn":
                st.error("Prediction: Customer is likely to churn.")
            else:
                st.success("Prediction: Customer is likely to stay.")

            if probability is not None:
                st.metric("Estimated churn probability", f"{probability:.1%}")
                st.progress(float(probability))

            st.caption(
                "This is a model prediction, not a certainty or a causal explanation."
            )

    with batch_tab:
        st.subheader("Upload customer records")
        st.write(
            "Upload a CSV containing the original customer feature columns. "
            "The file may also contain the target column; it will not be used "
            "for prediction."
        )
        uploaded_file = st.file_uploader(
            "Choose a customer CSV file", type=["csv"]
        )

        if uploaded_file is not None:
            try:
                batch_data = pd.read_csv(uploaded_file)
                # Ignore any supplied target; predictions must not use it.
                batch_features = batch_data.drop(
                    columns=["Churn"], errors="ignore"
                )
                batch_result = predict_dataframe(model, batch_features)

                churn_count = (
                    batch_result["Predicted Churn"] == "Churn"
                ).sum()
                metric1, metric2 = st.columns(2)
                metric1.metric("Customers processed", len(batch_result))
                metric2.metric("Predicted churn cases", int(churn_count))

                st.dataframe(batch_result, use_container_width=True)
                csv_bytes = batch_result.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download predictions",
                    data=csv_bytes,
                    file_name="telecom_churn_predictions.csv",
                    mime="text/csv",
                )
            except Exception as error:
                st.error(f"Could not process this CSV: {error}")


if __name__ == "__main__":
    main()
