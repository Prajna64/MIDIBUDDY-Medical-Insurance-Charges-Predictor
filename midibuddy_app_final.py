# midibuddy_app_final.py
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load the trained Random Forest model
model = joblib.load('tuned_rf_model.pkl')

st.title("MEDIBUDDY Insurance Charges Predictor 💰")
st.write("Predict insurance charges for a single patient or multiple patients via CSV upload.")

# ---------------------------
# Single Patient Prediction
# ---------------------------
st.header("Single Patient Prediction")
with st.form(key='single_patient_form'):
    age = st.number_input("Age", min_value=0, max_value=120, value=30)
    sex = st.selectbox("Sex", ["male", "female"])
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
    children = st.number_input("Number of children", min_value=0, max_value=10, value=0)
    smoker = st.selectbox("Smoker", ["yes", "no"])
    region = st.selectbox("Region", ["southeast", "southwest", "northeast", "northwest"])
    
    submit_button = st.form_submit_button(label='Predict Single Patient Charges')

if submit_button:
    new_patient = pd.DataFrame({
        'age': [age],
        'sex': [sex],
        'bmi': [bmi],
        'children': [children],
        'smoker': [smoker],
        'region': [region]
    })
    
    # One-hot encode
    new_patient_encoded = pd.get_dummies(new_patient, drop_first=True)
    
    # Align with model columns
    missing_cols = set(model.feature_names_in_) - set(new_patient_encoded.columns)
    for c in missing_cols:
        new_patient_encoded[c] = 0
    new_patient_encoded = new_patient_encoded[model.feature_names_in_]
    
    predicted_charge = model.predict(new_patient_encoded)[0]
    st.success(f"Predicted Charges (INR): ₹{predicted_charge:.2f}")

# ---------------------------
# Batch Prediction via CSV
# ---------------------------
st.header("Batch Prediction via CSV Upload")
st.write("Upload a CSV file with columns: age, sex, bmi, children, smoker, region")

uploaded_file = st.file_uploader("Choose CSV file", type=['csv'])

if uploaded_file is not None:
    try:
        batch_data = pd.read_csv(uploaded_file)
        st.write("Preview of uploaded data:")
        st.dataframe(batch_data.head())

        # One-hot encode
        batch_encoded = pd.get_dummies(batch_data, drop_first=True)
        
        # Align with model columns
        missing_cols = set(model.feature_names_in_) - set(batch_encoded.columns)
        for c in missing_cols:
            batch_encoded[c] = 0
        batch_encoded = batch_encoded[model.feature_names_in_]
        
        # Predict
        predictions = model.predict(batch_encoded)
        batch_data['predicted_charges_in_inr'] = predictions
        
        st.success("Predictions completed!")
        st.dataframe(batch_data)
        
        # Download CSV
        csv = batch_data.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Predictions as CSV",
            data=csv,
            file_name='predicted_charges.csv',
            mime='text/csv'
        )

        # ---------------------------
        # Visualizations
        # ---------------------------
        st.header("Predicted Charges Distribution")
        plt.figure(figsize=(8,5))
        plt.hist(predictions, bins=20, color='skyblue', edgecolor='black')
        plt.xlabel("Predicted Charges (INR)")
        plt.ylabel("Number of Patients")
        plt.title("Distribution of Predicted Charges")
        st.pyplot(plt)

        # Predicted vs Actual chart if actual charges exist
        if 'charges_in_inr' in batch_data.columns:
            st.header("Predicted vs Actual Charges")
            plt.figure(figsize=(8,5))
            plt.scatter(batch_data['charges_in_inr'], batch_data['predicted_charges_in_inr'], color='green')
            plt.plot([batch_data['charges_in_inr'].min(), batch_data['charges_in_inr'].max()],
                     [batch_data['charges_in_inr'].min(), batch_data['charges_in_inr'].max()],
                     'r--')  # Perfect prediction line
            plt.xlabel("Actual Charges (INR)")
            plt.ylabel("Predicted Charges (INR)")
            plt.title("Predicted vs Actual Charges")
            st.pyplot(plt)

    except Exception as e:
        st.error(f"Error processing file: {e}")
