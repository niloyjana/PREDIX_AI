"""
preprocess.py
Cleans, normalizes, feature-engineers and splits the sensor dataset.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib, os

FEATURES = [
    "Temperature", "Vibration", "Pressure", "RPM",
    "Voltage", "Current", "Operating_Hours", "Load", "Humidity",
    "Machine_Age_Index", "Stress_Index", "Temperature_Vibration_Ratio"
]
TARGET = "Failure_Label"


def load_and_clean(path="machine_sensor_data.csv"):
    df = pd.read_csv(path, parse_dates=["Timestamp"])

    # --- Missing values ---
    numeric_cols = df.select_dtypes(include=np.number).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    print(f"Shape after cleaning: {df.shape}")

    # --- Outlier removal (IQR method on sensor cols) ---
    sensor_cols = ["Temperature", "Vibration", "Pressure", "RPM", "Current"]
    before = len(df)
    for col in sensor_cols:
        Q1, Q3 = df[col].quantile(0.01), df[col].quantile(0.99)
        df = df[(df[col] >= Q1) & (df[col] <= Q3)]
    print(f"Removed {before - len(df)} outlier rows.")

    return df


def engineer_features(df):
    df = df.copy()

    # Machine age index (normalised operating hours)
    df["Machine_Age_Index"] = df["Operating_Hours"] / df["Operating_Hours"].max()

    # Stress index: combined thermal + mechanical load
    df["Stress_Index"] = (
        (df["Temperature"] / 130) * 0.4 +
        (df["Vibration"]   / 2.0) * 0.35 +
        (df["Load"])               * 0.25
    )

    # Temperature-to-vibration interaction
    df["Temperature_Vibration_Ratio"] = df["Temperature"] / (df["Vibration"] + 1e-6)

    return df


def preprocess(path="machine_sensor_data.csv"):
    df = load_and_clean(path)
    df = engineer_features(df)

    X = df[FEATURES]
    y = df[TARGET]

    # Train/test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Normalise
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")

    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")
    print(f"Failure rate — Train: {y_train.mean()*100:.1f}%, Test: {y_test.mean()*100:.1f}%")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, df


if __name__ == "__main__":
    preprocess()
