from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from model_helper import get_prediction
from typing import Literal

app = FastAPI()

# --- Pydantic Model to Define Expected Input Structure ---
# All features must be defined here with their correct type
class UserInput(BaseModel):
    GenHlth: int  # 1 to 5
    Age: int      # 18 to 100
    HighBP: Literal[0, 1]
    HighChol: Literal[0, 1]
    Sex: Literal[0, 1]
    HeartDiseaseorAttack: Literal[0, 1]
    Stroke: Literal[0, 1]
    NoDocbcCost: Literal[0, 1]
    Smoker: Literal[0, 1]
    PhysActivity: Literal[0, 1]
    MentHlth: int # 0 to 30
    Income: int   # 1 to 8
    HvyAlcoholConsump: Literal[0, 1]


@app.post("/predict")
def give_prediction(user_inputs: UserInput):
    # Convert Pydantic object to dictionary, then to a Pandas DataFrame
    input_dict = user_inputs.model_dump()
    dataframe = pd.DataFrame([input_dict])
    
    # Get prediction and probability from model_helper
    prediction, probability = get_prediction(dataframe)
    
    # Define the threshold used in the helper for the response
    CUSTOM_THRESHOLD = 0.4 
    
    return {
        "prediction": int(prediction),
        "probability": float(probability),
        "threshold": CUSTOM_THRESHOLD
    }

@app.get("/")
def say_hello():
    return {"message": "Diabetes Prediction API is running!"}