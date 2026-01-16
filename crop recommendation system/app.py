import streamlit as st
import joblib
import numpy as np

# ==========================================
# 1. Load the Trained Model
# ==========================================
# We load the 'brain' we trained earlier
try:
    model = joblib.load('crop_app.pkl')
except FileNotFoundError:
    st.error("Error: 'crop_app.pkl' not found. Please run your training script first!")
    st.stop()

# ==========================================
# 2. Set Page Configuration
# ==========================================
st.set_page_config(
    page_title="Smart Crop Advisor",
    page_icon="🌾",
    layout="centered"
)

# ==========================================
# 3. Define the UI (User Interface)
# ==========================================
st.title("🌱 Smart Crop Recommendation System")
st.markdown("### Find the perfect crop for your soil conditions")
st.write("Enter the environmental factors below to get a recommendation.")

# Create two columns for a cleaner layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("Soil Nutrients")
    nitrogen = st.number_input("Nitrogen (N)", min_value=0, max_value=140, value=50)
    phosphorus = st.number_input("Phosphorus (P)", min_value=0, max_value=145, value=50)
    potassium = st.number_input("Potassium (K)", min_value=0, max_value=205, value=50)
    ph = st.number_input("Soil pH Level", min_value=0.0, max_value=14.0, value=6.5, step=0.1)

with col2:
    st.subheader("Weather Conditions")
    temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=25.0, step=0.1)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=70.0, step=0.1)
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=300.0, value=100.0, step=0.1)

# ==========================================
# 4. Prediction Logic
# ==========================================
st.markdown("---")
if st.button("🔍 Recommend Crop"):
    # Create a numpy array with the input values
    # The order MUST match the training data: [N, P, K, Temp, Humidity, pH, Rainfall]
    user_input = np.array([[nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall]])
    
    # Make prediction
    prediction = model.predict(user_input)
    result = prediction[0]

    # Display Result with custom styling
    st.success(f"✅ The Best Crop to Plant is: **{result}**")
    
    # Optional: Add simple images based on result (Demo purpose)
    st.balloons()