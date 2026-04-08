"""
anomaly_detection.py
Isolation Forest-based unsupervised anomaly detection.
Outputs Anomaly Score (0–1) for each reading.
"""

import numpy as np
import pandas as pd
import joblib, os
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler


SENSOR_COLS = [
    "Temperature", "Vibration", "Pressure", "RPM",
    "Voltage", "Current", "Load"
]


class AnomalyDetector:
    def __init__(self, contamination=0.05):
        self.model = IsolationForest(
            n_estimators=100,
            contamination=contamination,
            random_state=42,
            n_jobs=-1
        )
        self.score_scaler = MinMaxScaler()
        self.fitted = False

    def fit(self, X: pd.DataFrame):
        X_sensor = X[SENSOR_COLS].values
        self.model.fit(X_sensor)
        # Calibrate score scaler on training set
        raw_scores = -self.model.score_samples(X_sensor)  # positive = more anomalous
        self.score_scaler.fit(raw_scores.reshape(-1, 1))
        self.fitted = True
        print("Anomaly detector fitted.")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Returns anomaly score 0–1 (1 = most anomalous)."""
        assert self.fitted, "Call fit() first."
        if isinstance(X, pd.Series):
            X = X.to_frame().T
        X_sensor = X[SENSOR_COLS].values
        raw_scores = -self.model.score_samples(X_sensor)
        scores = self.score_scaler.transform(raw_scores.reshape(-1, 1)).ravel()
        return np.clip(scores, 0, 1)

    def is_anomaly(self, X: pd.DataFrame, threshold=0.6) -> np.ndarray:
        return self.predict(X) >= threshold

    def save(self, path="models/anomaly_detector.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        print(f"Anomaly detector saved to {path}")

    @staticmethod
    def load(path="models/anomaly_detector.pkl"):
        return joblib.load(path)


def train_anomaly_detector(df: pd.DataFrame) -> AnomalyDetector:
    # Train only on rows labelled as normal
    normal_df = df[df["Failure_Label"] == 0]
    detector  = AnomalyDetector(contamination=0.05)
    detector.fit(normal_df)
    detector.save()

    # Quick evaluation
    scores = detector.predict(df)
    flagged_normal  = (scores[df["Failure_Label"] == 0] >= 0.6).mean()
    flagged_failure = (scores[df["Failure_Label"] == 1] >= 0.6).mean()
    print(f"  False positive rate : {flagged_normal*100:.1f}%")
    print(f"  True positive rate  : {flagged_failure*100:.1f}%")

    return detector


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "models")
    from preprocess import preprocess
    _, _, _, _, _, df = preprocess()
    train_anomaly_detector(df)
