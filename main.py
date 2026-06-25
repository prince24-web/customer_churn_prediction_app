from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np
import os

app = FastAPI(title="Monarch Churn Predictor", version="1.0.0")
templates = Jinja2Templates(directory="templates")

# Load model
MODEL_PATH = "logistic_regression_top6_features_model.joblib"
model = None

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print(f" Model loaded from {MODEL_PATH}")
    else:
        print(f" Model file not found at {MODEL_PATH}. Place it in the same directory.")

load_model()

FEATURES = [
    "Contract_Two year",
    "InternetService_Fiber optic",
    "OnlineSecurity_Yes",
    "Contract_One year",
    "TechSupport_Yes",
    "PhoneService_Yes",
]

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request,
        "model_loaded": model is not None,
        "result": None
    })


@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    contract_two_year: int = Form(0),
    internet_fiber: int = Form(0),
    online_security: int = Form(0),
    contract_one_year: int = Form(0),
    tech_support: int = Form(0),
    phone_service: int = Form(0),
):
    if model is None:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "model_loaded": False,
            "result": None,
            "error": "Model not loaded. Place the .joblib file in the app directory."
        })

    features = np.array([[
        contract_two_year,
        internet_fiber,
        online_security,
        contract_one_year,
        tech_support,
        phone_service
    ]])

    prediction = model.predict(features)[0]
    proba = model.predict_proba(features)[0]
    churn_prob = round(float(proba[1]) * 100, 1)
    stay_prob = round(float(proba[0]) * 100, 1)

    form_values = {
        "contract_two_year": contract_two_year,
        "internet_fiber": internet_fiber,
        "online_security": online_security,
        "contract_one_year": contract_one_year,
        "tech_support": tech_support,
        "phone_service": phone_service,
    }

    return templates.TemplateResponse("index.html", {
        "request": request,
        "model_loaded": True,
        "result": {
            "prediction": int(prediction),
            "churn_prob": churn_prob,
            "stay_prob": stay_prob,
            "will_churn": bool(prediction == 1),
        },
        "form_values": form_values
    })


@app.get("/api/predict")
async def api_predict(
    contract_two_year: int = 0,
    internet_fiber: int = 0,
    online_security: int = 0,
    contract_one_year: int = 0,
    tech_support: int = 0,
    phone_service: int = 0,
):
    """JSON API endpoint for programmatic access."""
    if model is None:
        return {"error": "Model not loaded"}

    features = np.array([[
        contract_two_year, internet_fiber, online_security,
        contract_one_year, tech_support, phone_service
    ]])

    prediction = model.predict(features)[0]
    proba = model.predict_proba(features)[0]

    return {
        "prediction": int(prediction),
        "label": "Churn" if prediction == 1 else "Stay",
        "churn_probability": round(float(proba[1]), 4),
        "stay_probability": round(float(proba[0]), 4),
        "features_used": {
            "Contract_Two year": contract_two_year,
            "InternetService_Fiber optic": internet_fiber,
            "OnlineSecurity_Yes": online_security,
            "Contract_One year": contract_one_year,
            "TechSupport_Yes": tech_support,
            "PhoneService_Yes": phone_service,
        }
    }
