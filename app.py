import streamlit as st
import pandas as pd
import joblib

# -------------------
# Load saved artifacts
# -------------------
MODEL_PATH = "artifacts/kmeans_pipeline.joblib"
SUMMARY_PATH = "artifacts/cluster_summary.joblib"

model = joblib.load(MODEL_PATH)
cluster_summary = joblib.load(SUMMARY_PATH)

# -------------------
# App UI
# -------------------
st.set_page_config(page_title="Footwear Measurement Predictor", layout="centered")

st.title("👣 Footwear Measurement Prediction")
st.write("Predict footwear measurements based on patient profile using clustering.")

# -------------------
# User Inputs
# -------------------
age = st.number_input("Patient Age", min_value=1, max_value=120, value=35)

gender = st.selectbox(
    "Patient Gender",
    options=["Male", "Female"]
)

diabeties = st.selectbox(
    "Diabeties",
    options=["Yes", "No"]
)

grade = st.selectbox(
    "Grade",
    options=["I", "II", "III"]
)

# -------------------
# Prediction
# -------------------
if st.button("Predict Footwear Measurements"):
    input_df = pd.DataFrame([{
        "Patient Age": age,
        "Patient Gender": gender,
        "Diabeties": diabeties,
        "Grade": grade
    }])

    cluster = int(model.predict(input_df)[0])
    measurements = cluster_summary.loc[cluster]

    st.success(f"Assigned Cluster: {cluster}")

    st.subheader("Predicted Footwear Measurements")
    st.dataframe(
        measurements.reset_index()
        .rename(columns={"index": "Measurement", cluster: "Value"})
    )
