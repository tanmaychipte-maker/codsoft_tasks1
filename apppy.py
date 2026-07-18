import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")

st.title("💳 Credit Card Fraud Detection")

st.write("Upload a CSV file to predict fraudulent transactions.")

uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:

    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    encoder = joblib.load("models/encoder.pkl")
    feature_columns = joblib.load("models/feature_columns.pkl")

    data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data")
    st.dataframe(data.head())

    st.info(
        "This is a starter Streamlit app. "
        "The uploaded data must be preprocessed in the same way as your training data "
        "before making predictions."
    )

    st.success("Models loaded successfully.")