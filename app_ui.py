import streamlit as st
import pickle
import pandas as pd

# Load model
model = pickle.load(open("pipeline.pkl", "rb"))

st.title("🎓 Student Placement Prediction System")

st.write("Fill all details:")

# ✅ Get exact feature names from trained model
features = model.feature_names_in_

inputs = {}

# 🔁 Automatically create input fields
for feature in features:
    
    # If feature is numeric
    inputs[feature] = st.number_input(f"{feature}", value=0.0)

# Convert to DataFrame
input_df = pd.DataFrame([inputs])

st.write("Input sent to model:")
st.write(input_df)

# Predict
if st.button("Predict"):
    try:
        prediction = model.predict(input_df)[0]

        if prediction == 1:
            st.success("✅ Student will be Placed")
        else:
            st.error("❌ Student will NOT be Placed")

    except Exception as e:
        st.error(f"Error: {e}")