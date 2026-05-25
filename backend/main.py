"""
Loan Prediction API — FastAPI Backend
Serves a trained CatBoost model with MinMaxScaler preprocessing.
"""

import os
import time
from contextlib import asynccontextmanager
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "cat_model.cbm")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")

# ---------------------------------------------------------------------------
# Global model / scaler holders
# ---------------------------------------------------------------------------
model: CatBoostClassifier = None  # type: ignore
scaler = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model & scaler once at startup."""
    global model, scaler
    try:
        model = CatBoostClassifier()
        model.load_model(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        print("[OK] Model and scaler loaded successfully.")
        print(f"   Feature names : {list(scaler.feature_names_in_)}")
        print(f"   Feature count : {scaler.n_features_in_}")
    except Exception as exc:
        raise RuntimeError(f"Failed to load model artifacts: {exc}") from exc
    yield  # app runs
    print("[STOP] Shutting down...")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Loan Prediction API",
    description="Predict loan approval probability using a CatBoost model.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow Streamlit and any local frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class LoanInput(BaseModel):
    """User-facing loan application input."""
    gender: str = Field(..., description="Male or Female")
    married: str = Field(..., description="Yes or No")
    dependents: str = Field(..., description="0, 1, 2 or 3+")
    education: str = Field(..., description="Graduate or Not Graduate")
    self_employed: str = Field(..., description="Yes or No")
    applicant_income: float = Field(..., gt=0, description="Monthly income of the applicant")
    coapplicant_income: float = Field(..., ge=0, description="Monthly income of the co-applicant")
    loan_amount: float = Field(..., gt=0, description="Loan amount in thousands")
    loan_amount_term: float = Field(..., gt=0, description="Term of loan in months")
    credit_history: int = Field(..., ge=0, le=1, description="Credit history (1 = good, 0 = bad)")
    property_area: str = Field(..., description="Rural, Semiurban or Urban")

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, v: str) -> str:
        if v.strip().capitalize() not in ("Male", "Female"):
            raise ValueError("Gender must be Male or Female")
        return v.strip().capitalize()

    @field_validator("married", "self_employed")
    @classmethod
    def validate_yes_no(cls, v: str) -> str:
        if v.strip().capitalize() not in ("Yes", "No"):
            raise ValueError("Must be Yes or No")
        return v.strip().capitalize()

    @field_validator("dependents")
    @classmethod
    def validate_dependents(cls, v: str) -> str:
        if v.strip() not in ("0", "1", "2", "3+"):
            raise ValueError("Dependents must be 0, 1, 2 or 3+")
        return v.strip()

    @field_validator("education")
    @classmethod
    def validate_education(cls, v: str) -> str:
        val = v.strip().title()
        if val not in ("Graduate", "Not Graduate"):
            raise ValueError("Education must be Graduate or Not Graduate")
        return val

    @field_validator("property_area")
    @classmethod
    def validate_property_area(cls, v: str) -> str:
        val = v.strip().capitalize()
        if val not in ("Rural", "Semiurban", "Urban"):
            raise ValueError("Property area must be Rural, Semiurban or Urban")
        return val


class PredictionResult(BaseModel):
    """Single prediction response."""
    loan_status: str
    approval_probability: float
    rejection_probability: float
    confidence: float
    risk_level: str
    risk_score: float
    summary: str


class BatchInput(BaseModel):
    """Batch prediction request."""
    applications: List[LoanInput]


class BatchResult(BaseModel):
    """Batch prediction response."""
    results: List[PredictionResult]
    total: int
    approved: int
    rejected: int


class ModelInfo(BaseModel):
    """Model metadata."""
    model_type: str
    feature_count: int
    feature_names: List[str]
    scaler_type: str
    version: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _encode_input(data: LoanInput) -> pd.DataFrame:
    """Convert user-facing input → 16-feature DataFrame matching scaler."""
    row = {
        "ApplicantIncome": data.applicant_income,
        "CoapplicantIncome": data.coapplicant_income,
        "LoanAmount": data.loan_amount,
        "Loan_Amount_Term": data.loan_amount_term,
        "Credit_History": float(data.credit_history),
        # Binary-encoded
        "Gender_Male": 1.0 if data.gender == "Male" else 0.0,
        "Married": 1.0 if data.married == "Yes" else 0.0,
        "Education_Graduate": 1.0 if data.education == "Graduate" else 0.0,
        "Self_Employed": 1.0 if data.self_employed == "Yes" else 0.0,
        # One-hot dependents
        "Dependents_0": 1.0 if data.dependents == "0" else 0.0,
        "Dependents_1": 1.0 if data.dependents == "1" else 0.0,
        "Dependents_2": 1.0 if data.dependents == "2" else 0.0,
        "Dependents_3+": 1.0 if data.dependents == "3+" else 0.0,
        # One-hot property area
        "Property_Area_Rural": 1.0 if data.property_area == "Rural" else 0.0,
        "Property_Area_Semiurban": 1.0 if data.property_area == "Semiurban" else 0.0,
        "Property_Area_Urban": 1.0 if data.property_area == "Urban" else 0.0,
    }
    return pd.DataFrame([row], columns=list(scaler.feature_names_in_))


def _predict_single(data: LoanInput) -> PredictionResult:
    """Run prediction pipeline for one application."""
    df = _encode_input(data)
    scaled = scaler.transform(df)
    probabilities = model.predict_proba(scaled)[0]

    # CatBoost classes are typically [0, 1] → [Rejected, Approved]
    # but they can also be ['N', 'Y'] depending on training
    classes = list(model.classes_)
    if len(classes) == 2:
        # Determine which index is the "approved" class
        if 1 in classes or "Y" in classes or "1" in classes:
            approved_idx = classes.index(1) if 1 in classes else (
                classes.index("Y") if "Y" in classes else classes.index("1")
            )
        else:
            approved_idx = 1  # fallback
        rejected_idx = 1 - approved_idx
    else:
        approved_idx, rejected_idx = 1, 0

    approval_prob = float(probabilities[approved_idx])
    rejection_prob = float(probabilities[rejected_idx])
    loan_status = "Approved" if approval_prob >= 0.5 else "Rejected"
    confidence = max(approval_prob, rejection_prob)

    # Risk scoring (0 = lowest risk, 100 = highest risk)
    risk_score = round((1 - approval_prob) * 100, 1)
    if risk_score <= 25:
        risk_level = "Low"
    elif risk_score <= 50:
        risk_level = "Moderate"
    elif risk_score <= 75:
        risk_level = "High"
    else:
        risk_level = "Very High"

    # Human-readable summary
    if loan_status == "Approved":
        summary = (
            f"The loan application is likely to be APPROVED with "
            f"{approval_prob:.1%} confidence. Risk level: {risk_level}."
        )
    else:
        summary = (
            f"The loan application is likely to be REJECTED with "
            f"{rejection_prob:.1%} confidence. Risk level: {risk_level}."
        )

    return PredictionResult(
        loan_status=loan_status,
        approval_probability=round(approval_prob, 4),
        rejection_probability=round(rejection_prob, 4),
        confidence=round(confidence, 4),
        risk_level=risk_level,
        risk_score=risk_score,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", tags=["General"])
async def root():
    """Welcome route."""
    return {
        "message": "Loan Prediction API is running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["General"])
async def health_check():
    """Service health & readiness."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "timestamp": time.time(),
    }


@app.get("/model-info", response_model=ModelInfo, tags=["Model"])
async def model_info():
    """Return model metadata."""
    return ModelInfo(
        model_type="CatBoostClassifier",
        feature_count=int(scaler.n_features_in_),
        feature_names=list(scaler.feature_names_in_),
        scaler_type=type(scaler).__name__,
        version="1.0.0",
    )


@app.post("/predict", response_model=PredictionResult, tags=["Prediction"])
async def predict(data: LoanInput):
    """Predict loan approval for a single application."""
    try:
        return _predict_single(data)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(exc)}",
        ) from exc


@app.post("/predict/batch", response_model=BatchResult, tags=["Prediction"])
async def predict_batch(data: BatchInput):
    """Predict loan approval for multiple applications."""
    if len(data.applications) > 100:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 100 applications per batch.",
        )
    try:
        results = [_predict_single(app) for app in data.applications]
        approved_count = sum(1 for r in results if r.loan_status == "Approved")
        return BatchResult(
            results=results,
            total=len(results),
            approved=approved_count,
            rejected=len(results) - approved_count,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(exc)}",
        ) from exc


# ---------------------------------------------------------------------------
# Run with: uvicorn main:app --reload --port 8000
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)