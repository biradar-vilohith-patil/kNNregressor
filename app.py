import streamlit as st
from src.predict import run_inference

st.set_page_config(page_title="Actuarial AI Predictor", page_icon="🏥", layout="centered")

with open('style.css') as f:
    st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

st.title("🏥 Actuarial Cost Predictor")
st.markdown("Input patient demographics to forecast annual medical insurance charges using spatial regression.")
st.markdown("---")

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("### 👤 Demographics")
    age = st.slider("Age", 18, 65, 30)
    bmi = st.slider("Body Mass Index (BMI)", 15.0, 55.0, 28.0, 0.1)
    children = st.slider("Number of Dependents", 0, 5, 0)

with col2:
    st.markdown("### 📋 Status Profile")
    sex = st.selectbox("Biological Sex", ["male", "female"])
    smoker = st.selectbox("Smoking Status", ["yes", "no"])
    region = st.selectbox("Geographic Region", ["southwest", "southeast", "northwest", "northeast"])

st.markdown("<br>", unsafe_allow_html=True)

if st.button("Calculate Risk Premium"):
    # Create the exact dictionary format expected by predict.py
    user_data = {
        'age': age,
        'sex': sex,
        'bmi': bmi,
        'children': children,
        'smoker': smoker,
        'region': region
    }
    
    predicted_cost = run_inference(user_data)
    
    st.success(f"### 💳 Estimated Annual Charge\n# **${predicted_cost:,.2f}**")