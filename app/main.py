from fastapi import FastAPI, HTTPException
import numpy as np

from .schemas import ClinicalInput, PredictionResponse
from .model_loader import model, preprocess_input  # import helper

app = FastAPI(
    title="Clinical FastAPI Service",
    version="1.0"
)

@app.get("/")
def root():
    return {"message": "Clinical FastAPI service running successfully"}

@app.post("/predict", response_model=PredictionResponse)
def predict_clinical(data: ClinicalInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    # Preprocess input (type conversion + NaN handling)
    input_array = preprocess_input(data)

    # Prediction
    prediction = model.predict(input_array)[0]

    # Confidence (max probability)
    probabilities = model.predict_proba(input_array)[0]
    confidence = float(np.max(probabilities))

    return {
        "predicted_class": int(prediction),
        "confidence": confidence
    }
