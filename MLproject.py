import streamlit as st
import joblib
import numpy as np

# 1. Load the saved model
model = joblib.load('best_model.pkl')

st.title("Student Exam Performance Predictor")
st.write("Enter the details below to predict if a student will Pass or Fail.")

# 2. Create input fields for your features
study_hours = st.number_input("Study Hours", min_value=0.0, max_value=24.0, value=5.0)
prev_score = st.number_input("Previous Exam Score", min_value=0.0, max_value=100.0, value=70.0)

# 3. Make the prediction
if st.button("Predict"):
   
    input_data = np.array([[study_hours, prev_score]])
    prediction = model.predict(input_data)
    
    # model returns 1 for Pass and 0 for Fail
    result = "Pass" if prediction[0] >= 0.5 else "Fail"
    
    st.success(f"The predicted outcome is: **{result}**")
