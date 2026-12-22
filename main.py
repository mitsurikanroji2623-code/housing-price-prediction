import pickle
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Get the project folder location
BASE_DIR = Path(__file__).resolve().parent

# Create FastAPI application
app = FastAPI(title="Housing Price Prediction API")

# Load trained ML model
with open(BASE_DIR / "model" / "model.pkl", "rb") as file:
    model = pickle.load(file)


# Define the input data
class HouseData(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float


# Home page
@app.get("/")
def home():
    return FileResponse(BASE_DIR / "templates" / "index.html")


# Prediction API
@app.post("/predict")
def predict_price(data: HouseData):

    input_data = [[
        data.MedInc,
        data.HouseAge,
        data.AveRooms,
        data.AveBedrms,
        data.Population,
        data.AveOccup,
        data.Latitude,
        data.Longitude
    ]]

    prediction = model.predict(input_data)[0]

    # Dataset target is measured in units of $100,000
    price = prediction * 100000

    return {
        "predicted_price_usd": round(float(price), 2)
    }