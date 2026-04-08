"""
generate_dataset.py
Generates synthetic industrial sensor dataset (10,000+ rows)
Simulates: normal operation, gradual degradation, sudden anomalies, failure
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)
N = 10000

def generate_dataset():
    machine_ids = np.random.randint(1, 21, N)  # 20 machines
    timestamps  = [datetime(2024, 1, 1) + timedelta(hours=i*0.5) for i in range(N)]

    # --- Base sensor values (normal operation) ---
    temperature = np.random.normal(65, 8, N)
    vibration   = np.random.normal(0.35, 0.08, N)
    pressure    = np.random.normal(4.5, 0.6, N)
    rpm         = np.random.normal(1500, 150, N)
    voltage     = np.random.normal(220, 5, N)
    current     = np.random.normal(12, 1.5, N)
    operating_h = np.random.uniform(100, 8000, N)
    load        = np.random.uniform(0.3, 0.9, N)
    humidity    = np.random.normal(55, 10, N)

    # --- Gradual degradation zone (rows 3000-6000) ---
    deg = np.zeros(N)
    deg[3000:6000] = np.linspace(0, 1, 3000)
    temperature += deg * 25
    vibration   += deg * 0.4
    pressure    += deg * 1.5
    current     += deg * 3

    # --- Sudden anomaly spikes (random 300 rows) ---
    spike_idx = np.random.choice(range(6000, 9000), 300, replace=False)
    temperature[spike_idx] += np.random.uniform(20, 45, 300)
    vibration[spike_idx]   += np.random.uniform(0.3, 0.9, 300)
    pressure[spike_idx]    += np.random.uniform(1.0, 3.5, 300)

    # --- Failure zone (last 500 rows) ---
    temperature[9500:] = np.random.normal(102, 6, 500)
    vibration[9500:]   = np.random.normal(1.1, 0.15, 500)
    pressure[9500:]    = np.random.normal(8.2, 0.8, 500)
    rpm[9500:]         = np.random.normal(900, 120, 500)

    # --- Failure label ---
    failure_label = np.zeros(N, dtype=int)
    failure_label[9500:] = 1
    failure_label[spike_idx[:100]] = 1

    # --- Clip to realistic ranges ---
    temperature = np.clip(temperature, 20, 130)
    vibration   = np.clip(vibration, 0.01, 2.0)
    pressure    = np.clip(pressure, 0.5, 12.0)
    rpm         = np.clip(rpm, 200, 3500)
    voltage     = np.clip(voltage, 200, 240)
    current     = np.clip(current, 5, 25)
    humidity    = np.clip(humidity, 10, 100)

    df = pd.DataFrame({
        "Timestamp":        timestamps,
        "Machine_ID":       machine_ids,
        "Temperature":      np.round(temperature, 2),
        "Vibration":        np.round(vibration, 4),
        "Pressure":         np.round(pressure, 3),
        "RPM":              np.round(rpm, 1),
        "Voltage":          np.round(voltage, 2),
        "Current":          np.round(current, 3),
        "Operating_Hours":  np.round(operating_h, 1),
        "Load":             np.round(load, 3),
        "Humidity":         np.round(humidity, 2),
        "Failure_Label":    failure_label
    })

    df.to_csv("machine_sensor_data.csv", index=False)
    print(f"Dataset saved: {len(df)} rows")
    print(f"Failure rate: {df['Failure_Label'].mean()*100:.1f}%")
    print(df.describe())
    return df

if __name__ == "__main__":
    generate_dataset()
