import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
from fastapi import FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
import joblib
import numpy as np
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Global Forest Fire Prediction System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "fire_model.pkl")
WEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"

model = None
try:
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded successfully from: {MODEL_PATH}")
except Exception as e:
    print(f"Error loading model: {e}")

class PredictionInput(BaseModel):
    # strict: "35" or true are rejected instead of being silently converted to numbers
    model_config = ConfigDict(strict=True)

    temp: float = Field(ge=-60, le=60, description="Air temperature, degrees Celsius")
    wind: float = Field(ge=0, le=250, description="Wind speed, km/h (the unit used in training)")
    humidity: float = Field(ge=0, le=100, description="Relative humidity, %")
    # The current model ignores these two: they were constant in its training data.
    vegetation: float = Field(default=0.5, ge=-1, le=1, description="NDVI; no effect on the current model")
    soil_moisture: float = Field(default=0.3, ge=0, le=1, description="Fraction 0-1; no effect on the current model")

@app.exception_handler(RequestValidationError)
def validation_error(request, exc):
    # The default handler echoes the received value; NaN/Infinity cannot be
    # written as JSON, so it would answer 500 instead of 422.
    errors = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})

@app.get("/")
def read_root():
    return {
        "status": "online",
        "message": "Wildfire Prediction API is running",
        "version": "2.0.0"
    }

@app.get("/weather")
def weather(city: str = Query(min_length=1, max_length=100)):
    """Current weather for a city. Keeps the OpenWeather key on the server."""
    if not city.strip():
        raise HTTPException(status_code=422, detail="City is empty")
    key = os.environ.get("OPENWEATHER_API_KEY", "").strip()
    if not key:
        raise HTTPException(status_code=503, detail="Weather service is not configured")

    # metric: temperature in degrees Celsius, wind in m/s
    query = urlencode({"q": city.strip(), "units": "metric", "appid": key})
    try:
        with urlopen(f"{WEATHER_URL}?{query}", timeout=10) as response:
            data = json.load(response)
        return {
            "temp": round(data["main"]["temp"], 1),
            "wind": round(data["wind"]["speed"], 1),
            "humidity": data["main"]["humidity"],
            "city": data["name"],
            "lat": data["coord"]["lat"],
            "lon": data["coord"]["lon"],
            "description": data["weather"][0]["description"],
            "icon": data["weather"][0]["icon"],
        }
    except HTTPError as e:
        if e.code == 404:
            raise HTTPException(status_code=404, detail="City not found") from None
        # Report only the status: the URL contains the key.
        if e.code == 401:
            reason = "OpenWeather rejected the API key"
        else:
            reason = f"OpenWeather answered with status {e.code}"
    except URLError as e:
        reason = f"Could not connect to OpenWeather ({type(e.reason).__name__})"
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        reason = f"OpenWeather request failed ({type(e).__name__})"
    print(reason, flush=True)
    raise HTTPException(status_code=502, detail=reason)

@app.post("/predict")
def predict(data: PredictionInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    features = np.array([[data.temp, data.wind, data.humidity, data.vegetation, data.soil_moisture]])

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]

    risk_score = float(probability[1] * 100)

    if risk_score < 30:
        status = "Low Risk"
    elif risk_score < 70:
        status = "Moderate Risk"
    else:
        status = "High Risk"

    return {
        "fire_detected": bool(prediction),
        "risk_percentage": f"{risk_score:.2f}%",
        "status": status,
        "recommendation": "Monitor local weather alerts" if prediction else "Conditions are stable"
    }