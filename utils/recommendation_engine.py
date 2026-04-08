"""
recommendation_engine.py
Rule-based maintenance recommendation system.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class Recommendation:
    priority: str          # 'URGENT' | 'HIGH' | 'MEDIUM' | 'LOW'
    component: str
    action: str
    timeframe: str
    reason: str


def get_recommendations(
    temperature:   float,
    vibration:     float,
    pressure:      float,
    rpm:           float,
    current:       float,
    voltage:       float,
    operating_hours: float,
    fail_prob:     float,
    anomaly_score: float,
    health_score:  float
) -> List[Recommendation]:
    """
    Applies rule-based logic to generate prioritised maintenance actions.
    Returns a list of Recommendation objects sorted by priority.
    """
    recs: List[Recommendation] = []

    # ── Failure probability ──────────────────────────────
    if fail_prob >= 0.80:
        recs.append(Recommendation(
            priority="URGENT", component="System",
            action="Initiate immediate shutdown and full inspection",
            timeframe="Within 2 hours",
            reason=f"Failure probability is critically high ({fail_prob*100:.0f}%)"
        ))
    elif fail_prob >= 0.55:
        recs.append(Recommendation(
            priority="HIGH", component="System",
            action="Schedule preventive maintenance",
            timeframe="Within 24 hours",
            reason=f"Elevated failure risk ({fail_prob*100:.0f}%)"
        ))

    # ── Temperature ─────────────────────────────────────
    if temperature >= 100:
        recs.append(Recommendation(
            priority="URGENT", component="Cooling System",
            action="Inspect and flush coolant circuit; check heat exchanger",
            timeframe="Immediately",
            reason=f"Critical temperature {temperature:.1f}°C (limit: 100°C)"
        ))
    elif temperature >= 80:
        recs.append(Recommendation(
            priority="HIGH", component="Cooling System",
            action="Check coolant levels and clean air filters",
            timeframe="Within 8 hours",
            reason=f"High temperature {temperature:.1f}°C"
        ))

    # ── Vibration ────────────────────────────────────────
    if vibration >= 0.90:
        recs.append(Recommendation(
            priority="URGENT", component="Bearings / Shaft",
            action="Replace motor bearings and check shaft alignment",
            timeframe="Within 48 hours",
            reason=f"Severe vibration {vibration:.3f} (limit: 0.90)"
        ))
    elif vibration >= 0.65:
        recs.append(Recommendation(
            priority="HIGH", component="Bearings",
            action="Lubricate bearings and inspect for wear",
            timeframe="Within 72 hours",
            reason=f"Elevated vibration {vibration:.3f}"
        ))

    # ── Pressure ─────────────────────────────────────────
    if pressure >= 8.5:
        recs.append(Recommendation(
            priority="URGENT", component="Pressure System",
            action="Inspect pressure relief valve and hydraulic seals",
            timeframe="Immediately",
            reason=f"Critical pressure {pressure:.2f} bar (limit: 8.5)"
        ))
    elif pressure >= 6.0:
        recs.append(Recommendation(
            priority="MEDIUM", component="Valve System",
            action="Check control valves and pressure regulators",
            timeframe="Within 1 week",
            reason=f"Above-normal pressure {pressure:.2f} bar"
        ))

    # ── Electrical ───────────────────────────────────────
    if current >= 22:
        recs.append(Recommendation(
            priority="HIGH", component="Electrical / Motor",
            action="Inspect motor windings for overload or short circuit",
            timeframe="Within 24 hours",
            reason=f"High current draw {current:.1f}A"
        ))
    if voltage < 210 or voltage > 235:
        recs.append(Recommendation(
            priority="MEDIUM", component="Power Supply",
            action="Check power supply stability and connections",
            timeframe="Within 48 hours",
            reason=f"Voltage out of range {voltage:.1f}V (200–235V)"
        ))

    # ── Age / Hours ──────────────────────────────────────
    if operating_hours >= 7500:
        recs.append(Recommendation(
            priority="MEDIUM", component="General Overhaul",
            action="Schedule full preventive overhaul (7500-hr service)",
            timeframe="Within 2 weeks",
            reason=f"Operating hours: {operating_hours:.0f}h"
        ))

    # ── Anomaly ──────────────────────────────────────────
    if anomaly_score >= 0.75:
        recs.append(Recommendation(
            priority="HIGH", component="Sensors / System",
            action="Run full diagnostics — unusual sensor pattern detected",
            timeframe="Within 12 hours",
            reason=f"High anomaly score: {anomaly_score:.2f}"
        ))

    # ── All OK ───────────────────────────────────────────
    if not recs or (len(recs) == 1 and recs[0].priority == "LOW"):
        recs.append(Recommendation(
            priority="LOW", component="General",
            action="Continue routine monitoring. Next scheduled check in 7 days.",
            timeframe="7 days",
            reason=f"Health score {health_score:.0f}% — operating normally"
        ))

    # Sort: URGENT > HIGH > MEDIUM > LOW
    order = {"URGENT": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    recs.sort(key=lambda r: order[r.priority])
    return recs


def format_recommendations(recs: List[Recommendation]) -> str:
    lines = ["=== MAINTENANCE RECOMMENDATIONS ===\n"]
    icons = {"URGENT": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢"}
    for i, r in enumerate(recs, 1):
        lines.append(f"{icons[r.priority]} [{r.priority}] {r.component}")
        lines.append(f"   Action    : {r.action}")
        lines.append(f"   Timeframe : {r.timeframe}")
        lines.append(f"   Reason    : {r.reason}\n")
    return "\n".join(lines)


if __name__ == "__main__":
    recs = get_recommendations(
        temperature=94, vibration=0.78, pressure=6.5,
        rpm=1450, current=16, voltage=218,
        operating_hours=7200, fail_prob=0.83,
        anomaly_score=0.7, health_score=42
    )
    print(format_recommendations(recs))
