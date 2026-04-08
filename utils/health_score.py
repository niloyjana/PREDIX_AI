"""
health_score.py
Calculates machine Health Score (0–100) from sensor readings + model probability.
"""

import numpy as np
import pandas as pd


# Thresholds for each sensor (based on domain knowledge)
THRESHOLDS = {
    "Temperature":  {"warning": 80,  "critical": 100},
    "Vibration":    {"warning": 0.65, "critical": 0.90},
    "Pressure":     {"warning": 6.0,  "critical": 8.5},
    "RPM":          {"warning": 2800, "critical": 3200},
    "Current":      {"warning": 18,   "critical": 22},
}

WEIGHTS = {
    "fail_prob":   0.45,  # Model prediction (most important)
    "temperature": 0.20,
    "vibration":   0.20,
    "pressure":    0.10,
    "anomaly":     0.05,
}


def sensor_penalty(value: float, warning: float, critical: float) -> float:
    """Returns a penalty 0–1 based on how close value is to critical threshold."""
    if value <= warning:
        return 0.0
    if value >= critical:
        return 1.0
    return (value - warning) / (critical - warning)


def calculate_health_score(
    temperature: float,
    vibration:   float,
    pressure:    float,
    rpm:         float,
    current:     float,
    fail_prob:   float,
    anomaly_score: float = 0.0
) -> dict:
    """
    Returns a dict with:
      health_score  : 0–100 (higher = healthier)
      status        : 'Healthy' | 'Warning' | 'Critical'
      component_scores : breakdown per sensor
    """
    t_pen  = sensor_penalty(temperature, **THRESHOLDS["Temperature"])
    v_pen  = sensor_penalty(vibration,   **THRESHOLDS["Vibration"])
    p_pen  = sensor_penalty(pressure,    **THRESHOLDS["Pressure"])
    a_pen  = anomaly_score  # already 0–1

    # Weighted degradation score (0 = perfect, 1 = failed)
    degradation = (
        WEIGHTS["fail_prob"]   * fail_prob +
        WEIGHTS["temperature"] * t_pen     +
        WEIGHTS["vibration"]   * v_pen     +
        WEIGHTS["pressure"]    * p_pen     +
        WEIGHTS["anomaly"]     * a_pen
    )

    health_score = round(max(0, 100 - degradation * 100), 1)

    if health_score >= 70:
        status = "Healthy"
        colour = "green"
    elif health_score >= 40:
        status = "Warning"
        colour = "orange"
    else:
        status = "Critical"
        colour = "red"

    return {
        "health_score":  health_score,
        "status":        status,
        "colour":        colour,
        "fail_prob":     round(fail_prob * 100, 1),
        "degradation":   round(degradation, 4),
        "component_scores": {
            "Temperature": round((1 - t_pen) * 100, 1),
            "Vibration":   round((1 - v_pen) * 100, 1),
            "Pressure":    round((1 - p_pen) * 100, 1),
        }
    }


def batch_health_scores(
    df: pd.DataFrame,
    fail_probs: np.ndarray,
    anomaly_scores: np.ndarray
) -> pd.DataFrame:
    results = []
    for i, row in df.iterrows():
        hs = calculate_health_score(
            temperature=row["Temperature"],
            vibration=row["Vibration"],
            pressure=row["Pressure"],
            rpm=row.get("RPM", 1500),
            current=row.get("Current", 12),
            fail_prob=fail_probs[i] if i < len(fail_probs) else 0.1,
            anomaly_score=anomaly_scores[i] if i < len(anomaly_scores) else 0.0
        )
        results.append(hs["health_score"])
    df = df.copy()
    df["Health_Score"] = results
    return df


if __name__ == "__main__":
    # Demo
    result = calculate_health_score(
        temperature=94, vibration=0.78, pressure=6.5,
        rpm=1450, current=16, fail_prob=0.83, anomaly_score=0.7
    )
    print("=== Health Score Demo ===")
    for k, v in result.items():
        print(f"  {k}: {v}")
