"""
app.py  —  Streamlit Dashboard for Predictive Maintenance AI
Run:  streamlit run dashboard/app.py
"""

import sys, os, time, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

from utils.health_score import calculate_health_score
from utils.recommendation_engine import get_recommendations

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="PREDIX-AI | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
  .metric-card {
    background: #0E1117; border: 1px solid #262730;
    border-radius: 10px; padding: 14px; text-align: center;
  }
  .status-critical { color: #FF5252; font-weight: 700; }
  .status-warning  { color: #FFAB00; font-weight: 700; }
  .status-healthy  { color: #00E676; font-weight: 700; }
  h1 { color: #00D4FF; }
</style>
""", unsafe_allow_html=True)

# ── Try loading trained models ────────────────────────────────
@st.cache_resource
def load_models():
    try:
        import joblib
        model  = joblib.load("models/best_model.pkl")
        scaler = joblib.load("models/scaler.pkl")
        from models.anomaly_detection import AnomalyDetector
        anomaly = AnomalyDetector.load("models/anomaly_detector.pkl")
        return model, scaler, anomaly, True
    except Exception:
        return None, None, None, False

model, scaler, anomaly_detector, models_loaded = load_models()
FEATURES = [
    "Temperature", "Vibration", "Pressure", "RPM", "Voltage", "Current",
    "Operating_Hours", "Load", "Humidity",
    "Machine_Age_Index", "Stress_Index", "Temperature_Vibration_Ratio"
]

# ── Simulated readings ────────────────────────────────────────
def generate_reading(machine_id, tick=0):
    profiles = {
        **{i: {"t": 60+i*2, "v": 0.25+i*0.03, "risk": "low"} for i in range(1, 7)},
        **{i: {"t": 75+i,   "v": 0.55+i*0.03, "risk": "med"}  for i in range(7, 13)},
        **{i: {"t": 88+i,   "v": 0.72+i*0.02, "risk": "high"} for i in range(13, 21)},
    }
    p = profiles.get(machine_id, {"t": 68, "v": 0.35, "risk": "med"})
    spike = random.random() > 0.93
    temp  = p["t"]  + np.random.normal(0, 2)  + (random.uniform(12, 30) if spike else 0)
    vib   = p["v"]  + np.random.normal(0, 0.02) + (random.uniform(0.1, 0.4) if spike else 0)
    pres  = 4.5 + np.random.normal(0, 0.5)    + (2.0 if p["risk"] == "high" else 0)
    rpm   = np.random.normal(1500, 100)
    volt  = np.random.normal(220, 4)
    curr  = np.random.normal(12, 1.2)          + (3 if p["risk"] == "high" else 0)
    op_h  = 3000 + machine_id * 150
    load  = np.random.uniform(0.4, 0.85)
    humid = np.random.normal(55, 8)
    age   = op_h / 8000
    stress= (np.clip(temp,20,130)/130)*0.4 + (np.clip(vib,0.01,2)/2)*0.35 + load*0.25
    return {
        "Temperature": float(np.clip(temp, 20, 130)),
        "Vibration":   float(np.clip(vib, 0.01, 2)),
        "Pressure":    float(np.clip(pres, 0.5, 12)),
        "RPM":         float(np.clip(rpm, 200, 3500)),
        "Voltage":     float(np.clip(volt, 200, 240)),
        "Current":     float(np.clip(curr, 5, 25)),
        "Operating_Hours": float(op_h),
        "Load":        float(load),
        "Humidity":    float(np.clip(humid, 10, 100)),
        "Machine_Age_Index":           float(age),
        "Stress_Index":                float(stress),
        "Temperature_Vibration_Ratio": float(np.clip(temp,20,130) / (np.clip(vib,0.01,2) + 1e-6)),
    }

def predict(reading):
    if models_loaded:
        df = pd.DataFrame([reading])
        Xs = scaler.transform(df[FEATURES])
        fp = float(model.predict_proba(Xs)[0, 1])
        an = float(anomaly_detector.predict(df)[0])
    else:
        fp = float(np.clip(
            max(0, (reading["Temperature"]-70)/60)*0.4 +
            max(0, (reading["Vibration"]-0.5)/1.5)*0.4 +
            max(0, (reading["Pressure"]-5)/7)*0.2 + random.uniform(-0.05, 0.05), 0, 1))
        an = float(np.clip(fp * 1.1 + random.uniform(-0.1, 0.1), 0, 1))
    return fp, an

# ── Sidebar ───────────────────────────────────────────────────
st.sidebar.title("⚙️ PREDIX-AI")
st.sidebar.markdown("---")
machine_id = st.sidebar.selectbox("Select Machine", list(range(1, 21)), format_func=lambda x: f"Machine {x:02d}")
live_mode  = st.sidebar.toggle("Live Simulation", value=True)
interval   = st.sidebar.slider("Refresh interval (s)", 1, 10, 2)

st.sidebar.markdown("---")
st.sidebar.markdown("**Model Status**")
st.sidebar.success("Models loaded ✓") if models_loaded else st.sidebar.warning("Using simulated predictions")

# ── Generate data ─────────────────────────────────────────────
reading = generate_reading(machine_id, tick=int(time.time()))
fail_prob, anomaly_score = predict(reading)
hs = calculate_health_score(
    temperature=reading["Temperature"], vibration=reading["Vibration"],
    pressure=reading["Pressure"],     rpm=reading["RPM"],
    current=reading["Current"],       fail_prob=fail_prob,
    anomaly_score=anomaly_score
)
recs = get_recommendations(
    temperature=reading["Temperature"], vibration=reading["Vibration"],
    pressure=reading["Pressure"],       rpm=reading["RPM"],
    current=reading["Current"],         voltage=reading["Voltage"],
    operating_hours=reading["Operating_Hours"], fail_prob=fail_prob,
    anomaly_score=anomaly_score, health_score=hs["health_score"]
)

# ── Header ────────────────────────────────────────────────────
st.title("⚙️ AI Predictive Maintenance Platform")
st.caption(f"Machine {machine_id:02d}  •  Updated: {datetime.now().strftime('%H:%M:%S')}  •  {'🟢 Live' if live_mode else '⏸ Paused'}")

# ── Row 1: KPI cards ──────────────────────────────────────────
c1, c2, c3, c4, c5, c6 = st.columns(6)
h = hs["health_score"]
c1.metric("Health Score",      f"{h:.0f}%",      delta=f"{hs['status']}")
c2.metric("Fail Probability",  f"{fail_prob*100:.1f}%")
c3.metric("Anomaly Score",     f"{anomaly_score:.2f}")
c4.metric("Temperature",       f"{reading['Temperature']:.1f}°C")
c5.metric("Vibration",         f"{reading['Vibration']:.3f}")
c6.metric("Pressure",          f"{reading['Pressure']:.2f} bar")

st.divider()

# ── Row 2: Gauge + Charts ─────────────────────────────────────
col_gauge, col_trends = st.columns([1, 2])

with col_gauge:
    st.subheader("Machine Health Gauge")
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=h,
        title={"text": hs["status"], "font": {"size": 18}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar":  {"color": "#00E676" if h > 70 else "#FFAB00" if h > 40 else "#FF5252"},
            "steps": [
                {"range": [0, 40],   "color": "rgba(255,82,82,0.15)"},
                {"range": [40, 70],  "color": "rgba(255,171,0,0.15)"},
                {"range": [70, 100], "color": "rgba(0,230,118,0.15)"},
            ],
            "threshold": {"line": {"color": "white", "width": 2}, "thickness": 0.75, "value": 40},
        },
        delta={"reference": 70}
    ))
    fig_gauge.update_layout(height=260, margin=dict(t=30, b=10, l=20, r=20),
                             paper_bgcolor="rgba(0,0,0,0)", font_color="white")
    st.plotly_chart(fig_gauge, use_container_width=True)

    # Risk badge
    risk_map = {0.8: ("CRITICAL", "#FF5252"), 0.5: ("HIGH RISK", "#FFAB00"),
                0.3: ("WARNING", "#FFDD00"), 0.0: ("HEALTHY", "#00E676")}
    risk_label, risk_color = next((v for k, v in risk_map.items() if fail_prob >= k), ("HEALTHY", "#00E676"))
    st.markdown(f"<div style='text-align:center;font-size:20px;font-weight:700;color:{risk_color};padding:8px;border:2px solid {risk_color};border-radius:8px'>{risk_label}</div>", unsafe_allow_html=True)

with col_trends:
    st.subheader("Sensor Trend (Last 30 Readings)")

    # Simulate 30-point history
    hist_temp  = [generate_reading(machine_id, t)["Temperature"]  for t in range(30)]
    hist_vib   = [generate_reading(machine_id, t)["Vibration"]*100 for t in range(30)]
    hist_prob  = [predict(generate_reading(machine_id, t))[0]*100   for t in range(30)]

    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(y=hist_temp, name="Temperature (°C)", line=dict(color="#00D4FF", width=2)))
    fig_trend.add_trace(go.Scatter(y=hist_vib,  name="Vibration ×100",   line=dict(color="#A855F7", width=2)))
    fig_trend.add_trace(go.Scatter(y=hist_prob, name="Fail Prob %",       line=dict(color="#FF5252", width=2, dash="dot")))
    fig_trend.update_layout(height=300, template="plotly_dark", margin=dict(t=20, b=10),
                             legend=dict(orientation="h", y=1.1),
                             paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig_trend.update_xaxes(showgrid=True, gridcolor="#262730")
    fig_trend.update_yaxes(showgrid=True, gridcolor="#262730")
    st.plotly_chart(fig_trend, use_container_width=True)

st.divider()

# ── Row 3: Recommendations + Ranking ─────────────────────────
col_rec, col_rank = st.columns([1, 1])

with col_rec:
    st.subheader("🔧 Maintenance Recommendations")
    icons = {"URGENT": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢"}
    for r in recs[:5]:
        with st.expander(f"{icons[r.priority]} [{r.priority}] {r.component} — {r.timeframe}"):
            st.markdown(f"**Action:** {r.action}")
            st.caption(f"Reason: {r.reason}")

with col_rank:
    st.subheader("📊 Machine Risk Ranking")
    rank_data = []
    for mid in range(1, 21):
        rd = generate_reading(mid)
        fp, _ = predict(rd)
        rank_data.append({"Machine": f"M{mid:02d}", "Fail %": round(fp*100, 1)})
    rank_df = pd.DataFrame(rank_data).sort_values("Fail %", ascending=False).head(10)
    fig_rank = px.bar(rank_df, x="Fail %", y="Machine", orientation="h",
                      color="Fail %", color_continuous_scale=["#00E676","#FFAB00","#FF5252"],
                      template="plotly_dark")
    fig_rank.update_layout(height=320, margin=dict(t=20, b=10),
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            coloraxis_showscale=False)
    st.plotly_chart(fig_rank, use_container_width=True)

st.divider()

# ── Row 4: Alerts ─────────────────────────────────────────────
st.subheader("⚠️ Active Alerts")
alerts = []
for mid in range(1, 21):
    rd = generate_reading(mid)
    fp, an = predict(rd)
    _hs = calculate_health_score(rd["Temperature"], rd["Vibration"], rd["Pressure"],
                                  rd["RPM"], rd["Current"], fp, an)
    if _hs["health_score"] < 50:
        alerts.append({"Machine": f"Machine {mid:02d}", "Health": f"{_hs['health_score']:.0f}%",
                        "Fail Risk": f"{fp*100:.0f}%", "Status": _hs["status"],
                        "Temp (°C)": f"{rd['Temperature']:.1f}", "Vibration": f"{rd['Vibration']:.3f}"})

if alerts:
    alert_df = pd.DataFrame(alerts)
    st.dataframe(alert_df, use_container_width=True, hide_index=True)
else:
    st.success("No active alerts — all machines operating within normal parameters.")

# ── Auto-refresh ──────────────────────────────────────────────
if live_mode:
    time.sleep(interval)
    st.rerun()
