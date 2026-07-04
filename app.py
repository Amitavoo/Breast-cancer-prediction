import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow import keras

# ----------------------------------------------------
# Page Configuration
# ----------------------------------------------------
st.set_page_config(
    page_title="Breast Cancer Detection",
    page_icon="🩺",
    layout="wide"
)

# ----------------------------------------------------
# Load Model & Scaler
# ----------------------------------------------------
@st.cache_resource
def load_resources():
    model = keras.models.load_model("breast_cancer_model.keras")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_resources()

# ----------------------------------------------------
# Feature Order (MUST match training)
# ----------------------------------------------------
feature_order = [
    'mean radius',
    'mean texture',
    'mean perimeter',
    'mean area',
    'mean smoothness',
    'mean compactness',
    'mean concavity',
    'mean concave points',
    'mean symmetry',
    'mean fractal dimension',
    'radius error',
    'texture error',
    'perimeter error',
    'area error',
    'smoothness error',
    'compactness error',
    'concavity error',
    'concave points error',
    'symmetry error',
    'fractal dimension error',
    'worst radius',
    'worst texture',
    'worst perimeter',
    'worst area',
    'worst smoothness',
    'worst compactness',
    'worst concavity',
    'worst concave points',
    'worst symmetry',
    'worst fractal dimension'
]

# ----------------------------------------------------
# UI
# ----------------------------------------------------
st.title("🩺 Breast Cancer Detection using Deep Learning")

st.write("""
Upload a CSV file containing patient records.

The application will:
- Remove unnecessary columns automatically
- Standardize the data
- Predict whether each tumor is **Benign** or **Malignant**
""")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

# ----------------------------------------------------
# Prediction
# ----------------------------------------------------
if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Dataset")
    st.dataframe(df.head())

    data = df.copy()

    # Remove unnecessary columns
    for col in ["id", "diagnosis", "label", "Unnamed: 32"]:
        if col in data.columns:
            data.drop(columns=col, inplace=True)

    # Check for missing features
    missing_features = [
        col for col in feature_order
        if col not in data.columns
    ]

    if len(missing_features) > 0:
        st.error("Missing feature columns:")
        st.write(missing_features)
        st.stop()

    # Arrange columns in correct order
    data = data[feature_order]

    st.success(f"Loaded {len(data)} patient records.")

    if st.button("Predict"):

        # Standardize
        X = scaler.transform(data)

        # Prediction
        predictions = model.predict(X)

        predicted_class = np.argmax(predictions, axis=1)

        confidence = np.max(predictions, axis=1) * 100

        diagnosis = [
            "Malignant" if x == 0 else "Benign"
            for x in predicted_class
        ]

        results = df.copy()

        results["Prediction"] = diagnosis
        results["Confidence (%)"] = np.round(confidence, 2)

        st.success("Prediction Completed Successfully!")

        st.subheader("Prediction Results")
        st.dataframe(results)

        # -----------------------
        # Statistics
        # -----------------------
        st.subheader("Prediction Summary")

        benign = diagnosis.count("Benign")
        malignant = diagnosis.count("Malignant")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Benign", benign)

        with col2:
            st.metric("Malignant", malignant)

        chart = pd.DataFrame({
            "Diagnosis": ["Benign", "Malignant"],
            "Count": [benign, malignant]
        })

        st.bar_chart(
            chart.set_index("Diagnosis")
        )

        # -----------------------
        # Download Results
        # -----------------------
        csv = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Download Prediction Results",
            csv,
            "breast_cancer_predictions.csv",
            "text/csv"
        )

else:
    st.info("Please upload a CSV file to begin.")