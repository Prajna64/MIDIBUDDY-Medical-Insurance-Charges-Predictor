# midibuddy_app.py
import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load('tuned_rf_model.pkl')

st.title("MIDIBUDDY Insurance Charges Predictor 💰")
st.write("Enter patient details to predict insurance charges.")


# ---------------------------
# Step 1: Input form
# ---------------------------
with st.form(key='patient_form'):
    age = st.number_input("Age", min_value=0, max_value=120, value=30)
    sex = st.selectbox("Sex", ["male", "female"])
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
    children = st.number_input("Number of children", min_value=0, max_value=10, value=0)
    smoker = st.selectbox("Smoker", ["yes", "no"])
    region = st.selectbox("Region", ["southeast", "southwest", "northeast", "northwest"])
    
    submit_button = st.form_submit_button(label='Predict Charges')

# ---------------------------
# Step 2: Predict
# ---------------------------
if submit_button:
    # Prepare input as DataFrame
    new_patient = pd.DataFrame({
        'age': [age],
        'sex': [sex],
        'bmi': [bmi],
        'children': [children],
        'smoker': [smoker],
        'region': [region]
    })
    
    # Handle categorical variables (one-hot encoding)
    new_patient_encoded = pd.get_dummies(new_patient, drop_first=True)
    
    # Align with training data columns
    # X is assumed to be your training features DataFrame
    missing_cols = set(model.feature_names_in_) - set(new_patient_encoded.columns)
    for c in missing_cols:
        new_patient_encoded[c] = 0
    new_patient_encoded = new_patient_encoded[model.feature_names_in_]
    
    # Predict
    predicted_charge = model.predict(new_patient_encoded)[0]
    
    st.success(f"Predicted Charges (INR): ₹{predicted_charge:.2f}")
