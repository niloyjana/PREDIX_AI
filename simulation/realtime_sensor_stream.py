"""
realtime_sensor_stream.py
Simulates real-time sensor data streaming every 2 seconds.
Runs anomaly detection + failure prediction + health score for each reading.
"""

import time, sys, os, random
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── Try to load trained models; fall back to mock predictions ──
try:
    import joblib
    MODEL     = joblib.load("models/best_model.pkl")
    SCALER    = joblib.load("models/scaler.pkl")
    from models.anomaly_detection import AnomalyDetector
    ANOMALY   = AnomalyDetector.load("models/anomaly_detector.pkl")
    MODELS_OK = True
except Exception:
    MODELS_OK = False
    print("[WARN] Trained models not found — using simulated predictions.")

from utils.health_score import calculate_health_score
from utils.recommendation_engine import get_recommendations, format_recommendations

FEATURES = [
    "Temperature", "Vibration", "Pressure", "RPM",
    "Voltage", "Current", "Operating_Hours", "Load", "Humidity",
    "Machine_Age_Index", "Stress_Index", "Temperature_Vibration_Ratio"
]

# Simulate machines with different base states
MACHINE_PROFILES = {
    1:  {"base_temp": 65,  "base_vib": 0.30, "risk": "low"},
    2:  {"base_temp": 72,  "base_vib": 0.45, "risk": "medium"},
    3:  {"base_temp": 88,  "base_vib": 0.68, "risk": "high"},
    7:  {"base_temp": 95,  "base_vib": 0.82, "risk": "critical"},
    12: {"base_temp": 55,  "base_vib": 0.22, "risk": "low"},
}

def generate_reading(machine_id: int, tick: int) -> dict:
    p = MACHINE_PROFILES.get(machine_id, {"base_temp": 65, "base_vib": 0.35, "risk": "medium"})
    drift  = np.sin(tick * 0.1) * 2
    spike  = random.random() > 0.95  # 5% chance of spike

    temp    = p["base_temp"]  + drift + np.random.normal(0, 1.5) + (random.uniform(10, 25) if spike else 0)
    vib     = p["base_vib"]   + np.random.normal(0, 0.02)        + (random.uniform(0.1, 0.3) if spike else 0)
    pres    = np.random.normal(4.5, 0.4) + (2.5 if p["risk"] in ["high", "critical"] else 0)
    rpm     = np.random.normal(1500, 80)
    voltage = np.random.normal(220, 3)
    current = np.random.normal(12, 1) + (3 if p["risk"] == "critical" else 0)
    op_h    = 4000 + machine_id * 200 + tick * 0.001
    load    = np.random.uniform(0.4, 0.85)
    humid   = np.random.normal(55, 5)

    age_idx = op_h / 8000
    stress  = (temp/130)*0.4 + (vib/2.0)*0.35 + load*0.25
    tv_ratio= temp / (vib + 1e-6)

    return {
        "Machine_ID": machine_id,
        "Temperature": round(float(np.clip(temp, 20, 130)), 2),
        "Vibration":   round(float(np.clip(vib, 0.01, 2.0)), 4),
        "Pressure":    round(float(np.clip(pres, 0.5, 12)), 3),
        "RPM":         round(float(np.clip(rpm, 200, 3500)), 1),
        "Voltage":     round(float(np.clip(voltage, 200, 240)), 2),
        "Current":     round(float(np.clip(current, 5, 25)), 3),
        "Operating_Hours":            round(op_h, 1),
        "Load":                       round(float(load), 3),
        "Humidity":                   round(float(np.clip(humid, 10, 100)), 2),
        "Machine_Age_Index":          round(age_idx, 4),
        "Stress_Index":               round(float(stress), 4),
        "Temperature_Vibration_Ratio": round(float(tv_ratio), 2),
    }


def predict(reading: dict):
    """Returns (fail_prob, anomaly_score)."""
    if MODELS_OK:
        row_df = pd.DataFrame([reading])
        X_scaled = SCALER.transform(row_df[FEATURES])
        fail_prob    = float(MODEL.predict_proba(X_scaled)[0, 1])
        anomaly_score = float(ANOMALY.predict(row_df)[0])
    else:
        # Mock predictions based on sensor thresholds
        fail_prob = (
            max(0, (reading["Temperature"] - 70) / 60) * 0.4 +
            max(0, (reading["Vibration"] - 0.5) / 1.5)  * 0.4 +
            max(0, (reading["Pressure"] - 5) / 7)        * 0.2
        )
        fail_prob     = float(np.clip(fail_prob, 0, 1))
        anomaly_score = float(np.clip(fail_prob * 1.1 + random.uniform(-0.1, 0.1), 0, 1))
    return fail_prob, anomaly_score


COLOUR = {
    "CRITICAL":  "\033[91m",  # red
    "HIGH RISK": "\033[93m",  # yellow
    "WARNING":   "\033[94m",  # blue
    "OK":        "\033[92m",  # green
    "RESET":     "\033[0m",
}

def stream(machines=(1, 2, 3, 7, 12), interval=2, max_ticks=None):
    print(f"\n{'='*65}")
    print("  PREDIX-AI  |  Real-Time Predictive Maintenance Monitor")
    print(f"{'='*65}\n")

    tick = 0
    while True:
        if max_ticks and tick >= max_ticks:
            break
        machine_id = machines[tick % len(machines)]
        reading    = generate_reading(machine_id, tick)
        fail_prob, anomaly_score = predict(reading)

        hs = calculate_health_score(
            temperature=reading["Temperature"],
            vibration=reading["Vibration"],
            pressure=reading["Pressure"],
            rpm=reading["RPM"],
            current=reading["Current"],
            fail_prob=fail_prob,
            anomaly_score=anomaly_score
        )

        status_str  = hs["status"].upper()
        col         = COLOUR.get(status_str, COLOUR["OK"])
        icon        = {"CRITICAL": "⛔", "WARNING": "⚠️ ", "HEALTHY": "✅"}.get(status_str, "✅")

        print(f"┌─── Machine ID: {machine_id:>2}  ───────────────────────────────────────")
        print(f"│  Temperature   : {reading['Temperature']:>7.2f}°C     Vibration : {reading['Vibration']:.4f}")
        print(f"│  Pressure      : {reading['Pressure']:>7.3f} bar    RPM       : {reading['RPM']:.0f}")
        print(f"│  Current       : {reading['Current']:>7.3f} A      Voltage   : {reading['Voltage']:.1f}V")
        print(f"│  Anomaly Score : {anomaly_score:.3f}")
        print(f"│  Fail Prob     : {fail_prob*100:.1f}%")
        print(f"│  Health Score  : {col}{hs['health_score']:.1f}%   {icon} {status_str}{COLOUR['RESET']}")

        recs = get_recommendations(
            temperature=reading["Temperature"],
            vibration=reading["Vibration"],
            pressure=reading["Pressure"],
            rpm=reading["RPM"],
            current=reading["Current"],
            voltage=reading["Voltage"],
            operating_hours=reading["Operating_Hours"],
            fail_prob=fail_prob,
            anomaly_score=anomaly_score,
            health_score=hs["health_score"]
        )
        top = recs[0]
        print(f"│  Recommendation: [{top.priority}] {top.action}")
        print(f"└{'─'*63}\n")

        tick += 1
        time.sleep(interval)


if __name__ == "__main__":
    stream()
