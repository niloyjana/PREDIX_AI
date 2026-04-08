# ⚙️ PREDIX-AI — Predictive Maintenance Platform

> AI/ML project for Pratinik Infotech  
> **Minimize industrial downtime using Machine Learning + Real-Time Monitoring**

---

## Project Overview

An end-to-end AI-based predictive maintenance system that:
- Monitors industrial equipment sensor data in real time.
- Predicts equipment failure using **Random Forest** and **Gradient Boosting**.
- Detects anomalies with **Isolation Forest** (unsupervised learning).
- Calculates a dynamic **Machine Health Score (0–100)**.
- Generates actionable maintenance recommendations via a rule-based engine.
- Provides two interactive visual interfaces:
  - **Premium Web Dashboard** (HTML/JS/CSS) for a sleek, industrial-grade experience.
  - **Streamlit Data Dashboard** for rapid data exploration and simulation.

---

## Architecture

```mermaid
graph TD
    A[Sensor Data: CSV / Real-time stream] --> B[Data Preprocessing: clean, normalize, feature engineer]
    B --> C[Failure Prediction: Random Forest / Grad Boosting]
    B --> D[Anomaly Detection: Isolation Forest]
    C --> E[Health Score Engine: 0–100 composite score]
    D --> E
    E --> F[Recommendation Engine: rule-based action suggestions]
    F --> G[Dual Dashboards: Premium Web & Streamlit]
```

---

## ML Models

| Model | Type | Use Case |
|---|---|---|
| **Random Forest** | Supervised classification | High-accuracy failure prediction |
| **Gradient Boosting** | Supervised classification | Robust performance on sensor trends |
| **Isolation Forest** | Unsupervised anomaly detection | Identifying "unseen" hardware irregularities |

**Evaluation Metrics:** Accuracy, Precision, Recall, F1 Score, ROC-AUC, Confusion Matrix.

---

## Project Structure

```
predictive_maintenance_ai/
├── data/
│   └── generate_dataset.py       # Script to generate synthetic machine data
├── dashboard/
│   ├── index.html                # Premium Web Dashboard (HTML5)
│   ├── style.css                 # Industrial-themed CSS (Glassmorphism)
│   ├── app.js                    # CSV parsing (PapaParse) & Chart.js logic
│   └── app.py                    # Streamlit Dashboard (Python)
├── models/
│   ├── preprocess.py             # Data cleaning, normalization & feature engineering
│   ├── train_model.py            # Model training & persistence (.pkl)
│   ├── anomaly_detection.py      # Isolation Forest implementation
│   └── *.pkl                     # Pre-trained models (RF, GB, etc.)
├── simulation/
│   └── realtime_sensor_stream.py # Live sensor simulation (logs to console)
├── utils/
│   ├── health_score.py           # Multi-factor Health Score logic
│   └── recommendation_engine.py  # Rule-based priority action system
├── machine_sensor_data.csv       # Main dataset for analysis
├── requirements.txt              # Project dependencies
└── README.md                     # Documentation
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Dataset (Optional)
If you need fresh data, run:
```bash
python data/generate_dataset.py
```

### 3. Train ML Models
Train the predictors and anomaly detector:
```bash
python models/train_model.py
python models/anomaly_detection.py
```

### 4. Launch Dashboards

#### **Option A: Premium Web Dashboard (Recommended)**
Simply open `dashboard/index.html` in any modern browser. 
- You can upload `machine_sensor_data.csv` or click **"Use Sample Data"** to see it in action.
- Features real-time charts (Chart.js), health gauges, and risk ranking.

#### **Option B: Streamlit Dashboard**
Run the Streamlit app for a python-integrated experience:
```bash
streamlit run dashboard/app.py
```

### 5. Run Real-Time Simulation
To see the sensor stream updates in the console:
```bash
python simulation/realtime_sensor_stream.py
```

---

## Key Features

### Dataset Specification
- **Size:** 10,000 rows across 11 sensor parameters.
- **Sensors:** Temperature, Vibration, Pressure, RPM, Voltage, Current, Operating Hours, Load, Humidity.
- **Feature Engineering:** Calculated rolling averages, standard deviations, and failure lag indicators.

### Machine Health Formula
```
Health Score = 100 − (
    0.45 × Failure Probability +
    0.20 × Temperature Penalty +
    0.20 × Vibration Penalty +
    0.10 × Pressure Penalty +
    0.05 × Anomaly Score
) × 100
```

### Recommendation Logic
| Condition | Priority | Required Action |
|---|---|---|
| Temperature > 100°C | **CRITICAL** | Inspect cooling system immediately |
| Vibration > 0.90 | **HIGH** | Replace motor bearings within 48h |
| Pressure > 8.5 bar | **MEDIUM** | Inspect pressure relief valve |
| Fail Prob > 80% | **URGENT** | Initiate shutdown for detailed inspection |
| Operating Hours > 7500 | **PLAN** | Schedule full overhaul in next downtime |

---

## Premium UI Elements
The Web Dashboard uses a custom **Industry 4.0** aesthetic featuring:
- **Glassmorphic panels** with backdrop-blur filters.
- **Neon-accented gauges** for Machine Health.
- **Animated Chart.js visualizations** for trend analysis.
- **Priority-coded alerts** (Green/Amber/Red) for quick situational awareness.

---

*Built for Pratinik Infotech AI Internship Project — Industry 4.0 Predictive Maintenance*
