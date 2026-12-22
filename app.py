from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import shap
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

base_dir = Path(__file__).parent

model = joblib.load(base_dir / "churn_model_compressed.pkl")
data = pd.read_csv(base_dir / "telcochurn.csv")

st.title("📊 Customer Churn Prediction with SHAP")
st.write("Predict customer churn and understand the factors behind the prediction.")

st.sidebar.header("Customer Details")

inputs = {}

for column in data.columns:
    if column in ["customerID", "Churn"]:
        continue

    if column == "SeniorCitizen":
        inputs[column] = st.sidebar.selectbox(column, [0, 1])

    elif column in ["tenure", "MonthlyCharges", "TotalCharges"]:
        inputs[column] = st.sidebar.number_input(
            column, min_value=0.0, value=0.0
        )

    else:
        inputs[column] = st.sidebar.selectbox(
            column, data[column].dropna().unique().tolist()
        )

if st.button("Predict Churn"):
    customer = pd.DataFrame([inputs])

    probability = model.predict_proba(customer)[0, 1]

    st.subheader("Prediction Result")
    st.metric("Estimated Churn Probability", f"{probability:.1%}")

    if probability >= 0.5:
        st.warning("Higher churn risk")
    else:
        st.success("Lower churn risk")

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    encoded = preprocessor.transform(customer)

    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()

    explainer = shap.TreeExplainer(classifier)
    values = explainer(encoded)

    values.feature_names = preprocessor.get_feature_names_out().tolist()

    st.subheader("Why this prediction?")
    shap.plots.waterfall(values[0, :, 1], show=False, max_display=10)
    st.pyplot(plt.gcf())
    plt.close()
