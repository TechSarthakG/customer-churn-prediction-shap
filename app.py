from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="Churn Analytics", page_icon="📊", layout="wide")
base_dir = Path(__file__).parent


@st.cache_resource
def load_model(data):
    cleaned = data.copy()
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned.loc[cleaned["tenure"] == 0, "TotalCharges"] = (
        cleaned.loc[cleaned["tenure"] == 0, "TotalCharges"].fillna(0)
    )
    X = cleaned.drop(columns=["customerID", "Churn"])
    y = cleaned["Churn"].map({"No": 0, "Yes": 1})
    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    category_cols = X.select_dtypes(exclude="number").columns.tolist()
    preprocessing = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore"), category_cols),
        ("numeric", "passthrough", numeric_cols),
    ])
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline = Pipeline([
        ("preprocessor", preprocessing),
        ("classifier", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
    ])
    return pipeline.fit(X_train, y_train)


@st.cache_data
def load_data():
    return pd.read_csv(base_dir / "telcochurn.csv")


data = load_data()
with st.spinner("Preparing the prediction model..."):
    model = load_model(data)
features = [c for c in data.columns if c not in ("customerID", "Churn")]

st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2rem;}
.hero {background: linear-gradient(115deg,#14283f,#125767); color:white;
  padding: 2rem 2.2rem; border-radius: 18px; margin-bottom: 1.3rem;}
.eyebrow {color:#7de1d0; font-size:.78rem; letter-spacing:.17em; font-weight:700;}
.hero h1 {font-size:2.35rem; color:white; margin:.35rem 0;}
.hero p {color:#d4e8ef; margin:0; font-size:1.05rem;}
.result {border:1px solid #ccdbe3; border-radius:14px; padding:1rem 1.3rem;
  margin: .5rem 0 1rem;}
.result strong {font-size:1.15rem;}
</style>
<div class="hero"><div class="eyebrow">CUSTOMER ANALYTICS / MODEL WORKSPACE</div>
<h1>Customer Churn Prediction</h1>
<p>Assess a customer profile and explore the factors behind the model's prediction.</p></div>
""", unsafe_allow_html=True)

predict_tab, about_tab = st.tabs(["Prediction workspace", "Model information"])

with predict_tab:
    st.subheader("01  ·  Customer profile")
    st.caption("Start with an example profile, adjust the details, then run a prediction.")
    example = st.selectbox("Example profile", range(20),
                           format_func=lambda i: f"Sample {i + 1:02d}")
    row = data.iloc[example]
    inputs = {}
    groups = [
        ("Customer and billing", ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
                                  "Contract", "PaperlessBilling", "PaymentMethod",
                                  "MonthlyCharges", "TotalCharges"]),
        ("Services and support", ["PhoneService", "MultipleLines", "InternetService",
                                  "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                                  "TechSupport", "StreamingTV", "StreamingMovies"]),
    ]
    with st.form("profile"):
        for title, columns in groups:
            st.markdown(f"**{title}**")
            slots = st.columns(3)
            for i, column in enumerate(columns):
                if column not in features:
                    continue
                label = {"SeniorCitizen": "Senior citizen", "tenure": "Tenure (months)",
                         "MonthlyCharges": "Monthly charges", "TotalCharges": "Total charges"}.get(column, column)
                slot = slots[i % 3]
                if column == "SeniorCitizen":
                    inputs[column] = slot.selectbox(label, [0, 1], index=int(row[column]),
                                                    format_func=lambda n: "Yes" if n else "No")
                elif column == "tenure":
                    inputs[column] = slot.number_input(label, min_value=0, value=int(row[column]))
                elif column in ("MonthlyCharges", "TotalCharges"):
                    value = pd.to_numeric(row[column], errors="coerce")
                    inputs[column] = slot.number_input(label, min_value=0.0,
                        value=0.0 if pd.isna(value) else float(value), step=0.01)
                else:
                    options = data[column].dropna().unique().tolist()
                    inputs[column] = slot.selectbox(label, options, index=options.index(row[column]))
        submitted = st.form_submit_button("Predict churn", type="primary", use_container_width=True)

    if submitted:
        customer = pd.DataFrame([inputs], columns=features)
        probability = float(model.predict_proba(customer)[0, 1])
        st.subheader("02  ·  Prediction result")
        risk = "Higher risk" if probability >= 0.5 else "Lower risk"
        left, right = st.columns(2)
        left.metric("Estimated churn probability", f"{probability:.1%}")
        right.metric("Risk band", risk)
        st.progress(probability)
        st.caption("Risk band uses a 50% threshold. The score is a model estimate.")

        preprocessor = model.named_steps["preprocessor"]
        encoded = preprocessor.transform(customer)
        if hasattr(encoded, "toarray"):
            encoded = encoded.toarray()
        explanation = shap.TreeExplainer(model.named_steps["classifier"])(encoded)
        names = preprocessor.get_feature_names_out()
        effects = pd.Series(explanation.values[0, :, 1], index=names)
        effects = effects.loc[effects.abs().nlargest(10).index].sort_values()
        labels = [str(n).replace("category__", "").replace("numeric__", "") for n in effects.index]
        st.subheader("03  ·  Prediction explanation")
        st.caption("SHAP contributions for the churn class. Orange pushes the score up; teal pushes it down.")
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.barh(labels, effects.values, color=["#e88744" if v > 0 else "#168c87" for v in effects.values])
        ax.axvline(0, color="#758797", linewidth=1)
        ax.set_xlabel("Contribution to model output")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with about_tab:
    st.subheader("Model information")
    st.write("Random Forest classifier trained on the IBM Telco Customer Churn sample dataset.")
    a, b, c = st.columns(3)
    a.metric("Test accuracy", "79%")
    b.metric("Churn recall", "49%")
    c.metric("ROC AUC", "0.818")
    st.caption("Scores from the held-out 20% test split in the training notebook.")
    st.write("SHAP explains how input features contribute to the model output. These contributions do not establish causation.")
