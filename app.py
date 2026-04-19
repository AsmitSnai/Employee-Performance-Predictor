import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load saved models and preprocessors
model = joblib.load('models/xgboost_model.pkl')
scaler = joblib.load('models/scaler.pkl')
le = joblib.load('models/label_encoder.pkl')

# FIX: Switch XGBoost back to CPU for web predictions to prevent device mismatch warnings
model.set_params(device='cpu')

st.title("🚀 Employee Performance Predictor")
st.write("Enter employee details below to predict their performance tier.")

# UI Inputs split into two columns for a better look
col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age", 22, 60, 30)
    exp = st.slider("Experience (Years)", 0, 30, 5)
    training = st.slider("Training Hours", 10, 100, 40)
with col2:
    projects = st.slider("Projects Completed", 1, 20, 5)
    dept = st.selectbox("Department", ['IT', 'Sales', 'HR', 'Engineering', 'Marketing'])
    salary = st.number_input("Salary ($)", 40000, 150000, 60000)

if st.button("Predict Performance"):
    # Preprocess the categorical input
    dept_encoded = le.transform([dept])[0]
    
    # FIX: Create a DataFrame with the exact column names used during training 
    # This prevents the StandardScaler "missing feature names" warning
    feature_names = ['Age', 'Experience_Years', 'Training_Hours', 'Projects_Completed', 'Department', 'Salary']
    
    input_df = pd.DataFrame([[age, exp, training, projects, dept_encoded, salary]], columns=feature_names)
    
    # Scale the input data
    input_scaled = scaler.transform(input_df)
    
    # Make the prediction
    prediction = model.predict(input_scaled)[0]
    
    # Output formatting based on prediction
    if prediction == 0:
        st.error("Prediction: Low Performance (Requires Intervention)")
    elif prediction == 1:
        st.warning("Prediction: Average Performance (Meets Expectations)")
    else:
        st.success("Prediction: High Performance (Top Talent)")