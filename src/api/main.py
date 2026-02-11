from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, create_model
from typing import List, Dict, Any
import joblib
import json
import pandas as pd
import numpy as np
import logging
from pathlib import Path
import sys
import time

# Add project root path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))

from src.config import MODELS_DIR

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Aircraft Predictive Maintenance API", version="1.0.0")

# Global variables for model and features
model = None
features = []
model_metadata = {}

class PredictionOutput(BaseModel):
    failure_probability: float
    risk_level: str
    top_features: Dict[str, float]
    threshold_used: float
    inference_ms: float
    model_version: str

@app.on_event("startup")
def load_artifacts():
    global model, features, model_metadata
    try:
        model_path = MODELS_DIR / "xgb_model.joblib"
        features_path = MODELS_DIR / "features.json"
        metadata_path = MODELS_DIR / "metadata.json"
        
        logger.info(f"Loading model from {model_path}")
        model = joblib.load(model_path)
        
        with open(features_path, "r") as f:
            features = json.load(f)
            
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                 model_metadata = json.load(f)
        
        logger.info(f"Loaded {len(features)} features for model.")
    except Exception as e:
        logger.error(f"Error loading artifacts: {e}")
        # Don't crash, just log

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None, "version": model_metadata.get("timestamp", "unknown")}

class PredictRequest(BaseModel):
    # Allow arbitrary fields since we have many features
    class Config:
        extra = "allow" 

@app.post("/predict", response_model=PredictionOutput)
def predict(request: Dict[str, Any]):
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert input to DataFrame
        # We need to ensure all 'features' are present.
        input_data = request
        
        # Simple feature engineering for single-row raw input (fallback)
        # If input has 'sensor_1' but missing 'sensor_1_mean_5', assuming steady state:
        # mean_5 = sensor_1, std_5 = 0, lag_1 = sensor_1...
        # This is a HACK for specific demo constraints.
        
        # Check if we have raw sensors but missing derived
        if "sensor_1" in input_data and "sensor_1_mean_5" not in input_data:
            logger.warning("Received raw data. Auto-generating derived features (Steady State Assumption).")
            for col in [f"sensor_{i}" for i in range(22)]: # 1-21
                if col in input_data:
                    val = input_data[col]
                    # Fill rolling mean with current value
                    input_data[f"{col}_mean_5"] = val
                    # Fill rolling std with 0 (steady)
                    input_data[f"{col}_std_5"] = 0.0
                    # Fill lags with current value
                    input_data[f"{col}_lag_1"] = val
                    input_data[f"{col}_lag_2"] = val
                    
        # Create DF ensuring order
        df = pd.DataFrame([input_data])
        
        # Fill missing with 0
        for f in features:
            if f not in df.columns:
                 df[f] = 0.0
                 
        X = df[features]
        
        X = df[features]
        
        # Predict
        start_time = time.perf_counter()
        prob = float(model.predict_proba(X)[:, 1][0])
        end_time = time.perf_counter()
        
        inference_ms = (end_time - start_time) * 1000
        
        # Threshold and Risk
        # Default to 0.5 if not known, but 0.28 is our optimized default
        threshold = model_metadata.get("threshold", 0.5)
        
        # Refined Risk Levels based on Threshold proximity
        # If prob > threshold, it's a "Failure" prediction (High Risk)
        # If prob is close to threshold, Medium.
        # Else Low.
        
        if prob > threshold:
            risk = "HIGH"
        elif prob > (threshold * 0.5):
            risk = "MEDIUM"
        else:
            risk = "LOW"
            
        # Feature Importance (Top 3)
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        top_indices = indices[:3]
        
        top_features = {
            features[i]: float(importances[i])
            for i in top_indices
        }
        
        return {
            "failure_probability": prob,
            "risk_level": risk,
            "top_features": top_features,
            "threshold_used": threshold,
            "inference_ms": round(inference_ms, 3),
            "model_version": model_metadata.get("timestamp", "v1.0")
        }
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
