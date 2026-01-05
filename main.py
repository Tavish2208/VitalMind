from fastapi import FastAPI
import pandas as pd
import joblib
import numpy as np
from typing import List

app = FastAPI(title="VitalMind Stress Analysis API")

model = joblib.load("stress_model.pkl")

STRESS_MAP = {
    0: "Low",
    1: "Medium",
    2: "High"
}

# ---------------------------
# STRESS SCORE (0–100)
# ---------------------------
def compute_stress_score(data: dict) -> float:
    hr_score = min((data["avg_heart_rate"] / 120) * 40, 40)
    sleep_score = min(((480 - data["sleep_minutes"]) / 480) * 30, 30)
    sedentary_score = 15 if data["is_sedentary"] == 1 else 0
    load_score = min((data["heart_points_total"] / 50) * 15, 15)

    return round(hr_score + sleep_score + sedentary_score + load_score, 1)

# ---------------------------
# STRESS STATUS (NEW)
# ---------------------------
def compute_stress_status(stress_score: float) -> str:
    if stress_score <= 30:
        return "Safe"
    elif stress_score <= 60:
        return "Monitor"
    elif stress_score <= 80:
        return "Action Needed"
    else:
        return "Warning"

# ---------------------------
# STRESS STABILITY
# ---------------------------
def compute_stress_stability(scores: List[float]) -> str:
    if len(scores) < 3:
        return "Insufficient data"

    std = np.std(scores)

    if std < 8:
        return "Stable"
    elif std < 15:
        return "Fluctuating"
    else:
        return "Highly Variable"

# ---------------------------
# MOOD INFERENCE
# ---------------------------
def infer_mood(stress_score: float) -> str:
    if stress_score < 30:
        return "Positive"
    elif stress_score < 60:
        return "Neutral"
    else:
        return "Negative"

# ---------------------------
# MAIN ENDPOINT
# ---------------------------
@app.post("/stress_analysis")
def stress_analysis(body: dict):
    """
    Expected JSON:
    {
      "avg_heart_rate": float,
      "max_heart_rate": float,
      "steps_total": int,
      "calories_total": float,
      "distance_total": float,
      "heart_points_total": int,
      "sleep_minutes": int,
      "activity_encoded": int,
      "hour_of_day": int,
      "is_sedentary": int,
      "recent_stress_scores": [optional list]
    }
    """

    # Extract optional weekly history
    recent_scores = body.pop("recent_stress_scores", None)

    # ML prediction
    df = pd.DataFrame([body])
    stress_idx = model.predict(df)[0]
    stress_level = STRESS_MAP[stress_idx]

    # Derived metrics
    stress_score = compute_stress_score(body)
    stress_status = compute_stress_status(stress_score)
    mood = infer_mood(stress_score)

    stability = (
        compute_stress_stability(recent_scores)
        if recent_scores
        else "Not available"
    )

    return {
        "stress_level": stress_level,
        "stress_score": stress_score,
        "stress_status": stress_status,
        "stress_stability": stability,
        "mood": mood
    }
