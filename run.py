import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import MinMaxScaler

# Load Model
@st.cache_resource
def load_model():
    return joblib.load("linear_regression_model.joblib")  # Make sure this model is saved

model = load_model()

# Load Scaler (MinMax)
@st.cache_resource
def load_scaler():
    dummy_data = np.array([[0, 0], [5000, 10000]])  # Adjust this range based on dataset
    scaler = MinMaxScaler()
    scaler.fit(dummy_data)  # Fit on two columns
    return scaler # Dummy range, replace with your actual fit

scaler = load_scaler()

# Set Background CSS
page_bg = """
<style>
body {
    background-color: #f5f7fa;
}
.stApp {
    background: url("https://source.unsplash.com/1600x900/?technology,devices") no-repeat center center fixed;
    background-size: cover;
}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)

# UI Setup
st.title("📱 Mobile User Behavior Prediction")
st.markdown("### Predict how users behave based on their mobile usage statistics.")

st.sidebar.header("📊 Enter Device Usage Details")

# Input Fields
app_usage = st.sidebar.number_input("App Usage Time (min/day)", min_value=0, max_value=1000, value=200, step=10)
screen_time = st.sidebar.number_input("Screen On Time (hours/day)", min_value=0.0, max_value=24.0, value=6.0, step=0.1)
battery_drain = st.sidebar.number_input("Battery Drain (mAh/day)", min_value=0.0, max_value=5000.0, value=800.0, step=10.0)
num_apps = st.sidebar.number_input("Number of Apps Installed", min_value=1, max_value=300, value=50, step=1)
data_usage = st.sidebar.number_input("Data Usage (MB/day)", min_value=0.0, max_value=10000.0, value=500.0, step=10.0)

# Predict Button
if st.sidebar.button("Predict Behavior"):
    # Preprocess Input Data
    input_data = np.array([[app_usage, screen_time, battery_drain, num_apps, data_usage]])
    input_data[:, [2, 4]] = scaler.transform(input_data[:, [2, 4]])  # Scale battery drain & data usage

    # Make Prediction
    prediction = model.predict(input_data)[0]

    # Display Results
    st.markdown(f"## 📊 Predicted User Behavior Class: **{round(prediction, 2)}**")
    st.success("Prediction Successful! The model analyzed the input and estimated the user addiction")

    # Visualization
    st.subheader("🔍 Input Data Summary")
    summary_data = pd.DataFrame(input_data, columns=[
        "App Usage Time (min/day)", "Screen On Time (hours/day)", 
        "Battery Drain (mAh/day)", "Number of Apps Installed", "Data Usage (MB/day)"
    ])
    st.dataframe(summary_data)

    # Bar Chart
    st.subheader("📉 Feature Impact on Prediction")
    st.bar_chart(summary_data.T)

# Footer
st.markdown("<br><hr><center>💡 Developed with Streamlit | AI-Powered Mobile Analytics</center>", unsafe_allow_html=True)
