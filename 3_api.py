"""MacroPulse AI — Step 3: FastAPI Inference Backend.

Loads the trained classifier, fitted ColumnTransformer preprocessor, and
LabelEncoder from models/ at startup, exposes POST /predict with full Pydantic
validation, and serves the interactive web dashboard at GET /.
"""

from contextlib import asynccontextmanager
import os
from typing import Dict, List, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

MODELS_DIR = "models"
FRONTEND_PATH = os.path.join("frontend", "index.html")

FEATURE_ORDER = [
    "Age",
    "Height",
    "Weight",
    "FCVC",
    "NCP",
    "CH2O",
    "FAF",
    "TUE",
    "Gender",
    "family_history_with_overweight",
    "FAVC",
    "CAEC",
    "SMOKE",
    "SCC",
    "CALC",
    "MTRANS",
]

RISK_METADATA = {
    "Insufficient_Weight": ("Insufficient Weight", "Moderate (Underweight)"),
    "Normal_Weight": ("Normal Weight", "Optimal / Low Risk"),
    "Overweight_Level_I": ("Overweight Level I", "Mildly Elevated"),
    "Overweight_Level_II": ("Overweight Level II", "Moderate Risk"),
    "Obesity_Type_I": ("Obesity Type I", "High Risk"),
    "Obesity_Type_II": ("Obesity Type II", "Very High Risk"),
    "Obesity_Type_III": ("Obesity Type III", "Critical Risk"),
}

ml_artifacts: Dict[str, object] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = os.path.join(MODELS_DIR, "macropulse_model.pkl")
    prep_path = os.path.join(MODELS_DIR, "preprocessor.pkl")
    le_path = os.path.join(MODELS_DIR, "label_encoder.pkl")

    if not (os.path.exists(model_path) and os.path.exists(prep_path) and os.path.exists(le_path)):
        raise RuntimeError(
            "Model artifacts not found in models/. Run `python 2_train.py` first."
        )

    ml_artifacts["model"] = joblib.load(model_path)
    ml_artifacts["preprocessor"] = joblib.load(prep_path)
    ml_artifacts["label_encoder"] = joblib.load(le_path)
    yield
    ml_artifacts.clear()


app = FastAPI(
    title="MacroPulse AI — Lifestyle & Body-Composition Risk Classifier",
    description="End-to-end ML inference API for the MacroPulse nutrition & fitness platform.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class UserLifestyleInput(BaseModel):
    Gender: Literal["Female", "Male"] = Field(..., description="Biological gender")
    Age: float = Field(..., ge=10, le=100, description="Age in years")
    Height: float = Field(..., ge=1.0, le=2.5, description="Height in meters")
    Weight: float = Field(..., ge=25.0, le=250.0, description="Weight in kilograms")
    family_history_with_overweight: Literal["yes", "no"] = Field(
        ..., description="Family history of overweight"
    )
    FAVC: Literal["yes", "no"] = Field(
        ..., description="Frequent consumption of high-caloric food"
    )
    FCVC: float = Field(
        ..., ge=1.0, le=3.0, description="Frequency of vegetable consumption (1=Never, 3=Always)"
    )
    NCP: float = Field(..., ge=1.0, le=4.0, description="Number of main meals per day")
    CAEC: Literal["no", "Sometimes", "Frequently", "Always"] = Field(
        ..., description="Consumption of food between meals"
    )
    SMOKE: Literal["yes", "no"] = Field(..., description="Smoking status")
    CH2O: float = Field(
        ..., ge=1.0, le=3.0, description="Daily water intake scale (1=<1L, 2=1-2L, 3=>2L)"
    )
    SCC: Literal["yes", "no"] = Field(..., description="Calorie consumption monitoring")
    FAF: float = Field(
        ..., ge=0.0, le=3.0, description="Physical activity frequency (0=None, 3=4-5+ days/wk)"
    )
    TUE: float = Field(
        ..., ge=0.0, le=2.0, description="Daily technology/screen time (0=0-2h, 2=>5h)"
    )
    CALC: Literal["no", "Sometimes", "Frequently", "Always"] = Field(
        ..., description="Alcohol consumption frequency"
    )
    MTRANS: Literal[
        "Automobile", "Bike", "Motorbike", "Public_Transportation", "Walking"
    ] = Field(..., description="Primary mode of transportation")


class PredictionResponse(BaseModel):
    predicted_class: str
    predicted_label: str
    risk_level: str
    confidence_pct: float
    bmi_reference: float
    probabilities: Dict[str, float]
    coaching_advice: List[str]


def build_coaching_advice(payload: UserLifestyleInput, predicted_class: str) -> List[str]:
    advice: List[str] = []

    if predicted_class == "Insufficient_Weight":
        advice.append(
            "Target a gentle 250-400 kcal/day caloric surplus with nutrient-dense protein and complex carbs."
        )
    elif predicted_class == "Normal_Weight":
        advice.append(
            "Maintain your current energy balance and focus on progressive resistance training to preserve lean mass."
        )
    elif predicted_class in ("Overweight_Level_I", "Overweight_Level_II"):
        advice.append(
            "Aim for a sustainable 300-500 kcal/day deficit paired with 1.6-2.0 g/kg protein to protect muscle."
        )
    else:
        advice.append(
            "Prioritize a structured, coach-monitored 500 kcal/day deficit with low-impact cardio and strength work."
        )

    if payload.FAF < 1.5:
        advice.append(
            "Increase structured physical activity toward 150-210 minutes/week (e.g., 3-4 brisk 45-min sessions)."
        )
    if payload.FCVC < 2.2:
        advice.append(
            "Add at least 2 servings of high-fiber vegetables to main meals to boost satiety and micronutrient density."
        )
    if payload.CH2O < 2.0:
        advice.append(
            "Raise daily hydration to 2.0-2.5 L of water; pre-meal hydration helps regulate appetite."
        )
    if payload.FAVC == "yes":
        advice.append(
            "Swap frequent high-caloric convenience foods for whole-food macro-balanced alternatives 4-5 days/week."
        )
    if payload.SCC == "no":
        advice.append(
            "Enable daily macro & calorie logging in MacroPulse to build awareness of portion sizes."
        )
    if payload.TUE >= 1.5 and payload.MTRANS in ("Automobile", "Motorbike"):
        advice.append(
            "Break up sedentary screen hours with 10-minute post-meal walks or active commuting."
        )

    return advice[:5]


@app.get("/", include_in_schema=False)
def serve_frontend():
    if os.path.exists(FRONTEND_PATH):
        return FileResponse(FRONTEND_PATH)
    return {"message": "MacroPulse AI API is running. Visit /docs for Swagger UI."}


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": "model" in ml_artifacts,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(user_input: UserLifestyleInput):
    if "model" not in ml_artifacts:
        raise HTTPException(status_code=503, detail="ML artifacts are not loaded.")

    model = ml_artifacts["model"]
    preprocessor = ml_artifacts["preprocessor"]
    label_encoder = ml_artifacts["label_encoder"]

    input_dict = user_input.model_dump()
    df_input = pd.DataFrame([input_dict])[FEATURE_ORDER]

    X_proc = preprocessor.transform(df_input)
    pred_idx = int(model.predict(X_proc)[0])
    proba = model.predict_proba(X_proc)[0]

    predicted_class = str(label_encoder.inverse_transform([pred_idx])[0])
    predicted_label, risk_level = RISK_METADATA.get(
        predicted_class, (predicted_class.replace("_", " "), "Assessed")
    )

    class_probs = {
        str(cls): round(float(p) * 100.0, 2)
        for cls, p in zip(label_encoder.classes_, proba)
    }
    confidence_pct = round(float(proba[pred_idx]) * 100.0, 2)
    bmi_ref = round(user_input.Weight / (user_input.Height ** 2), 2)
    advice = build_coaching_advice(user_input, predicted_class)

    return PredictionResponse(
        predicted_class=predicted_class,
        predicted_label=predicted_label,
        risk_level=risk_level,
        confidence_pct=confidence_pct,
        bmi_reference=bmi_ref,
        probabilities=class_probs,
        coaching_advice=advice,
    )
