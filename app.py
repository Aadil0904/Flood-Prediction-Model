import streamlit as st
import joblib
import numpy as np

# Load trained model
model = joblib.load("flood_prediction_model.pkl")

st.title("🌧 Flood Prediction System (Monthly Rainfall Model)")
st.write("Enter monthly rainfall data (in mm) to predict flood risk.")

# --- Monthly Inputs ---
jan = st.number_input("January Rainfall (mm)", min_value=0.0, step=0.1)
feb = st.number_input("February Rainfall (mm)", min_value=0.0, step=0.1)
mar = st.number_input("March Rainfall (mm)", min_value=0.0, step=0.1)
apr = st.number_input("April Rainfall (mm)", min_value=0.0, step=0.1)
may = st.number_input("May Rainfall (mm)", min_value=0.0, step=0.1)
jun = st.number_input("June Rainfall (mm)", min_value=0.0, step=0.1)
jul = st.number_input("July Rainfall (mm)", min_value=0.0, step=0.1)
aug = st.number_input("August Rainfall (mm)", min_value=0.0, step=0.1)
sep = st.number_input("September Rainfall (mm)", min_value=0.0, step=0.1)
octo = st.number_input("October Rainfall (mm)", min_value=0.0, step=0.1)
nov = st.number_input("November Rainfall (mm)", min_value=0.0, step=0.1)
dec = st.number_input("December Rainfall (mm)", min_value=0.0, step=0.1)

# Automatically calculate annual rainfall
annual_rainfall = jan + feb + mar + apr + may + jun + jul + aug + sep + octo + nov + dec

st.info(f"🌦 *Calculated Annual Rainfall:* {annual_rainfall:.2f} mm")

# Button for prediction
if st.button("Predict Flood Risk"):
    # The model expects 13 features (12 months + calculated annual rainfall)
    features = np.array([[jan, feb, mar, apr, may, jun, jul, aug, sep, octo, nov, dec, annual_rainfall]])
    
    prediction = model.predict(features)[0]
    prob = model.predict_proba(features)[0][1] if hasattr(model, "predict_proba") else None
    
    if prediction == 1:
        st.error(f"⚠ High Risk of Flood! (Confidence: {prob:.2f})" if prob is not None else "⚠ High Risk of Flood!")
    else:
        st.success(f"✅ Low Risk of Flood. (Confidence: {1 - prob:.2f})" if prob is not None else "✅ Low Risk of Flood.")