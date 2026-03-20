from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import pandas as pd

# Create app FIRST
app = FastAPI()

# Load model and features
model = pickle.load(open("football_model.pkl", "rb"))
features = pickle.load(open("features.pkl", "rb"))

# Input schema
class TeamData(BaseModel):
    GF: float
    GA: float
    Goals_Per_Game: float
    Conceded_Per_Game: float

# Home route
@app.get("/")
def home():
    return {"message": "Football API Running"}

# Prediction route
@app.post("/predict")
def predict(data: TeamData):

    input_dict = dict.fromkeys(features, 0)

    input_dict['GF'] = data.GF
    input_dict['GA'] = data.GA
    input_dict['Goals_Per_Game'] = data.Goals_Per_Game
    input_dict['Conceded_Per_Game'] = data.Conceded_Per_Game

    df = pd.DataFrame([input_dict])

    print("INPUT DF:", df)   # 🔥 DEBUG
    print("FEATURES:", features)

    prediction = model.predict(df)[0]

    return {"Predicted_Points": float(prediction)}