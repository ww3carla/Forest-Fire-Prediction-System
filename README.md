# 🧠 Wildfire Risk AI Backend

The AI engine and API layer for the **Wildfire Risk Intelligence** system. This repository hosts the Machine Learning model logic and provides the prediction service for the frontend dashboard.

### 🌍 Live System
The complete end-to-end application can be accessed here:
👉 **[https://ww3carla.github.io/Forest-Fire-Prediction-Frontend/](https://ww3carla.github.io/Forest-Fire-Prediction-Frontend/)**


## 🛰️ Overview
Wildfire Risk AI Backend is a Python-based service that transforms meteorological data into actionable wildfire risk intelligence. 

It handles:
* **Inference**: Running the pre-trained Machine Learning model.
* **API Service**: Providing a fast and reliable endpoint for the React frontend.
* **Logic**: Calculating risk classifications and safety recommendations.


## 🚀 Backend Features
* **FastAPI Framework**: High-performance, asynchronous Python API.
* **AI Prediction Engine**: Powered by a custom-trained Scikit-learn model.
* **Deployment**: Hosted on Hugging Face Spaces for seamless AI integration.
* **Real-time Processing**: Fast response times for instant dashboard updates.


## 🛠 Tech Stack
* **Language:** Python
* **Framework:** FastAPI
* **ML Libraries:** Scikit-learn, Pandas, NumPy
* **Server:** Uvicorn
* **Deployment:** Hugging Face Spaces / Docker

## 📊 How It Works (AI Logic)
Request: The backend receives temperature (°C), wind speed (km/h) and relative humidity (%).

Validation: Missing, non-numeric or out-of-range values are rejected with status 422 before they reach the model.

Prediction: The Random Forest model (50 trees) returns a score between 0 and 100%.

Classification: Below 30% is Low Risk, 30-70% is Moderate Risk, 70% and above is High Risk.

Response: Results are sent back to the React dashboard for visualization.

## ✅ Input Validation for `/predict`

| Field | Accepted range | Required |
|---|---|---|
| `temp` | -60 to 60 °C | yes |
| `wind` | 0 to 250 km/h | yes |
| `humidity` | 0 to 100 % | yes |
| `vegetation` | -1 to 1 (NDVI) | no, default 0.5 |
| `soil_moisture` | 0 to 1 | no, default 0.3 |

Text such as `"30"`, booleans, `NaN` and `Infinity` are rejected. If the model file is missing, the API answers 503.

## 🌦️ `GET /weather?city=...`

Returns the current weather from OpenWeather: `temp` (°C), `wind` (m/s), `humidity`, `city`, `lat`, `lon`, `description` and `icon`. The OpenWeather key stays on the server, so it is never sent to the browser.

The key is read from the `OPENWEATHER_API_KEY` environment variable (a secret on Hugging Face Spaces). Never commit it.

| Status | Meaning |
|---|---|
| 404 | City not found |
| 422 | City missing, empty or longer than 100 characters |
| 502 | OpenWeather is unavailable or refused the request; `detail` gives the reason |
| 503 | `OPENWEATHER_API_KEY` is not set |

`wind` is in m/s, while `/predict` expects km/h: multiply it by 3.6.

## 📈 Model Evaluation

**The model is only slightly better than chance and must not be used for real safety decisions.**

The original split was rebuilt (`test_size=0.2`, `random_state=42`), so the 23,875 test rows below were never seen by the model.

| | Accuracy | Precision (fire) | Recall (fire) | F1 (fire) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Random Forest, training rows | 0.991 | 0.991 | 0.992 | 0.991 | 1.000 | 1.000 |
| **Random Forest, test rows** | **0.544** | **0.536** | **0.536** | **0.536** | **0.565** | **0.560** |
| Logistic Regression, test rows | 0.558 | 0.545 | 0.615 | 0.578 | 0.581 | 0.564 |
| Always predict fire, test rows | 0.492 | 0.492 | 1.000 | 0.659 | 0.500 | 0.492 |
| Random Forest, unseen map cells * | 0.521 | 0.522 | 0.484 | 0.502 | 0.529 | 0.523 |

\* Copies retrained on the global data with 5-fold cross-validation, keeping each 5° x 5° cell in a single fold.

Confusion matrix on the test rows:

| | Predicted 0 | Predicted 1 |
|---|---|---|
| **Actual 0** | 6,691 | 5,439 |
| **Actual 1** | 5,451 | 6,294 |

The gap between training and test results shows strong overfitting: the trees are not limited in depth.

### Class balance

The data is balanced by construction (50.2% fire in training, 49.2% in test), so class weights or resampling would change very little. The real problem is the opposite: fires are rare in reality. With the same recall (0.536) and false positive rate (0.448), precision would be:

| Real share of fires | Precision |
|---|---|
| 50% | 0.544 |
| 10% | 0.117 |
| 1% | 0.012 |
| 0.1% | 0.001 |

For the same reason `risk_percentage` is a model score, not the real probability of a fire. On the test rows, the share labelled 1 was 43% for Low Risk, 47% for Moderate Risk and 58% for High Risk.

### Effect of `vegetation` and `soil_moisture`

The frontend always sends 0.5 and 0.3, the same as the API defaults. **They have no effect on the prediction**: none of the 50 trees splits on them, and replacing them with random values leaves the score unchanged.

Cause: the Morocco rows were the only ones with real values, but `clean_morocco_data.py` does not map a humidity column for them. `dropna()` in the training script then removed all 934,586 Morocco rows. The model was trained on 95,500 rows in which both features were constant.

## ⚠️ Known Limitations

* **Labels:** 59,398 of the 59,406 global rows labelled 0 also have a fire radiative power above 0. Class 0 therefore seems to be another satellite detection, not a confirmed absence of fire.
* **Wind unit:** the global training data has a median daily maximum wind of 15.6 (maximum 62.7), which fits km/h, not m/s. The frontend converts the m/s value from OpenWeather to km/h before calling the API; other clients must do the same. Simulated on the test rows, sending m/s moves the score by 22 points on average and changes the status in 52.5% of cases.
* **Different measurements:** the global training data uses the daily mean temperature, daily maximum wind and daily minimum humidity, while the frontend sends current values.
* **Mixed sources:** Portugal is only 517 of 119,375 rows, and its label means "burned area above 0".
* **Morocco data cannot simply be added back:** it appears to use °F and NDVI multiplied by 10,000, so it needs unit conversion and a humidity column first.

## 🧪 Tests and Reproducing the Results

```
pip install -r requirements-dev.txt
python -m pytest
python scripts/evaluate_model.py
```

The evaluation needs the `data/` folder, which is not in the repository. Sources: [Global Wildfire Dataset](https://www.kaggle.com/datasets/vijayaragulvr/wildfire-prediction) (`data/global_fireforest/final_dataset.csv`) and [UCI Forest Fires](https://archive.ics.uci.edu/dataset/162/forest+fires) (`data/forest_fire_area_dataset/forestfires.csv`).

## 📁 Project Structure
app/main.py - FastAPI application, input validation and routing.

models/fire_model.pkl - The trained model (Git LFS).

scripts/ - Data preparation, training and evaluation.

tests/ - Tests for `/predict` and `/weather`.

requirements.txt - Python dependencies (FastAPI, Scikit-learn, etc.).

👩‍💻 Author
Carla Bozintan
