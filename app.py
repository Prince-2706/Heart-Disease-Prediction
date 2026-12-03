import streamlit as st
import pandas as pd
import joblib

model = joblib.load("KNN_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")

st.title("❤️ Heart Disease Prediction by Prince")
st.markdown("Provide the following detail")

age = st.slider("Age", 18, 100, 40)
sex = st.selectbox("Gender", ["M", "F"])
chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
resting_bp = st.number_input("Resting Blood Pressure (mm Hg)",80, 200, 120)
Cholesterol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
FastingBS = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0,1])
RestingECG = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
Max_Hr = st.slider("Max Heart Rate", 60, 220, 150)
ExerciseAngina = st.selectbox("Excercise Induced Angina",["Y", "N"])
oldpeak = st.slider("old peak (ST Depression)", 0.0, 6.0, 1.0)
st_slope = st.selectbox("ST slope", ["Up", "Flat", "Down"])

if st.button("Predict"):
    raw_input = {
        'Age': age,
        'Sex_' + sex:1,
        'RestingBP':resting_bp,
        'Cholesterol':Cholesterol,
        'FastingBS':FastingBS,
        'RestingECG':RestingECG,
        'MaxHR':Max_Hr,
        'ExerciseAngina_' + ExerciseAngina:1,
        'Oldpeak': oldpeak,
        'ChestPainType_' +chest_pain:1,
        'ST_Slope_'+ st_slope:1
    }

    input_df = pd.DataFrame([raw_input])
   
    for col in expected_columns:
        if col not in input_df.columns:
              input_df[col] = 0
    input_df = input_df[expected_columns]

    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    if prediction==1 :
         st.error("High Risk of Heart Disease")
    else: 
         st.success("Low Risk of Heart Disease")     
