import streamlit as st
import requests
import json 

# --- CONFIGURATION (Existing code remains the same) ---
fast_api_url = "http://127.0.0.1:8000"
CUSTOM_THRESHOLD = 0.4 

# Mapping for the categorical age groups (standard for many health datasets)
AGE_GROUP_MAP = {
    1: "18-24 years old",
    2: "25-29 years old",
    3: "30-34 years old",
    4: "35-39 years old",
    5: "40-44 years old",
    6: "45-49 years old",
    7: "50-54 years old",
    8: "55-59 years old",
    9: "60-64 years old",
    10: "65-69 years old",
    11: "70-74 years old",
    12: "75-79 years old",
    13: "80 years or older"
}
# Create a reverse map to get the code (1-13) from the display name for the backend
AGE_REVERSE_MAP = {v: k for k, v in AGE_GROUP_MAP.items()}


# --- UI SETUP (Existing code remains the same) ---
st.title("🩺 Diabetes Risk Predictor")
st.markdown("Use this model to predict the likelihood of a person having diabetes.")
user_input = {}
col1, col2 = st.columns(2)

# --- Column 1: Health Factors (No change) ---
with col1:
    st.subheader("Medical Factors (Binary: 1=Yes, 0=No)")
    user_input['HighBP'] = st.selectbox("High Blood Pressure?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    user_input['HighChol'] = st.selectbox("High Cholesterol?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    user_input['HeartDiseaseorAttack'] = st.selectbox("Heart Disease or Attack?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    user_input['Stroke'] = st.selectbox("Had a Stroke?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    user_input['Smoker'] = st.selectbox("Smoker?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    user_input['PhysActivity'] = st.selectbox("Physical Activity?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    user_input['HvyAlcoholConsump'] = st.selectbox("Heavy Alcohol Consumption?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

# --- Column 2: Socioeconomic & General Health (Age Change Here) ---
with col2:
    st.subheader("Demographics & Status (Numerical)")
    
    # --- REPLACED st.slider with st.selectbox for Age Groups ---
    # The displayed value is the age range, but the variable stores the group code (1-13)
    age_display = st.selectbox(
        "Age Group", 
        options=list(AGE_GROUP_MAP.values()),
        index=6 # Default to 50-54 years old (code 7)
    )
    # Store the integer code (1-13) for the backend model
    user_input['Age'] = AGE_REVERSE_MAP[age_display]
    
    # --- Other C2 inputs remain the same ---
    # GenHlth: 1=Excellent, 5=Poor
    user_input['GenHlth'] = st.slider("General Health (1=Excellent to 5=Poor)", 1, 5, 3)
    # MentHlth: Days of poor mental health (0 to 30)
    user_input['MentHlth'] = st.slider("Days of Poor Mental Health (past 30 days)", 0, 30, 5)
    # Income: Often scaled 1 to 8 (1=< $10k, 8=$75k+)
    user_input['Income'] = st.slider("Income Level (1=Low to 8=High)", 1, 8, 4)
    user_input['Sex'] = st.selectbox("Sex", [0, 1], format_func=lambda x: "Male" if x == 1 else "Female")
    user_input['NoDocbcCost'] = st.selectbox("Couldn't see doctor due to cost?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")


# --- EXECUTION AND DISPLAY (Existing code remains the same) ---
if st.button("Calculate Risk"):
    try:
        response = requests.post(f"{fast_api_url}/predict", json=user_input)
        response.raise_for_status()

        data = response.json()
        
        final_prediction = data['prediction']
        risk_percentage = data['probability'] * 100
        threshold = data['threshold']

        st.subheader("Prediction Result")
        st.markdown(f"**Predicted Probability of Diabetes:** **{risk_percentage:.1f}%**")
        
        if final_prediction == 1:
            st.error(f"**Based on the threshold of {threshold}, the model predicts POSITIVE for Diabetes.**")
            st.warning("Immediate medical consultation is strongly recommended.")
        else:
            st.success(f"**Based on the threshold of {threshold}, the model predicts NEGATIVE for Diabetes.**")
            st.info("Continue healthy lifestyle and regular checkups.")

    except requests.exceptions.ConnectionError:
        st.error("Connection Error: Ensure the FastAPI server is running at http://127.0.0.1:8000.")
    except requests.exceptions.HTTPError as e:
        st.error(f"HTTP Error: Could not get a valid response from the API. ({e})")
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")