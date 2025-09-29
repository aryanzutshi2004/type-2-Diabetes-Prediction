import joblib
import pandas as pd
import numpy as np

# --- 1. CONFIGURATION (Define Feature Order) ---

# --- 2. LOAD ASSETS ---
try:
    # Assuming final_dict.joblib contains the model and scaler
    dict_assets = joblib.load("../artifacts/final_dict.joblib")
    model = dict_assets["model"]
    scaler = dict_assets["scaler"]
    # This list must match the order of features used in training the mod
    FEATURE_ORDER = dict_assets["features_to_scale"]
except FileNotFoundError:
    raise RuntimeError("Model files not found. Check path to final_dict.joblib.")


def get_prediction(dataframe):
    # CRITICAL: Reorder the dataframe columns before scaling
    dataframe = dataframe[FEATURE_ORDER] 
    
    # Threshold used in the analysis (e.g., to maximize Recall)
    CUSTOM_THRESHOLD = 0.4 
    
    df_scaled = scaler.transform(dataframe)
    y_predict_probab = model.predict_proba(df_scaled)[:, 1]
    
    prediction = (y_predict_probab >= CUSTOM_THRESHOLD).astype(int)
    
    # Return both the prediction (0 or 1) and the probability for display
    return prediction[0], y_predict_probab[0]