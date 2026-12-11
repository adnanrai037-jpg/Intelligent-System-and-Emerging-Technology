"""Shared clinical constants, rule engine and feature engineering.

Used identically by the training pipeline, the edge gateway and the cloud API so
that the model sees exactly the same features in training and in production
(avoids training/serving skew).

ALL DATA IN THIS PROJECT IS SYNTHETIC. No real patient data is used anywhere.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Vitals and physiological plausibility
# --------------------------------------------------------------------------- #
VITALS: List[str] = ["hr", "spo2", "sbp", "dbp", "temp", "glucose"]

VITAL_LABELS = {
    "hr": "Heart rate (bpm)",
    "spo2": "SpO2 (%)",
    "sbp": "Systolic BP (mmHg)",
    "dbp": "Diastolic BP (mmHg)",
    "temp": "Temperature (°C)",
    "glucose": "Glucose (mg/dL)",
}

# Values outside these ranges are physiologically impossible for a living patient
# wearing a working sensor -> treated as sensor faults, never as clinical data.
PLAUSIBLE_RANGE: Dict[str, Tuple[float, float]] = {
    "hr": (20, 250),
    "spo2": (50, 100),
    "sbp": (50, 300),
    "dbp": (20, 200),
    "temp": (30.0, 43.0),
    "glucose": (20, 800),
}

# Largest believable change between two consecutive readings 5 minutes apart.
# A bigger jump is held as "suspect" until a second reading confirms it.
MAX_STEP_5MIN: Dict[str, float] = {
    "hr": 45,
    "spo2": 8,
    "sbp": 50,
    "dbp": 35,
    "temp": 1.2,
    "glucose": 120,
}

CLASSES = ["Normal", "Warning", "Critical"]
CLASS_TO_INT = {c: i for i, c in enumerate(CLASSES)}

# --------------------------------------------------------------------------- #
# Alert thresholds (default, population level; loosely based on NEWS2 bands)
# (crit_low, warn_low, warn_high, crit_high). None = no bound on that side.
# --------------------------------------------------------------------------- #
THRESHOLD_FIELDS = ("crit_low", "warn_low", "warn_high", "crit_high")

DEFAULT_THRESHOLDS: Dict[str, Dict[str, Optional[float]]] = {
    "hr": dict(crit_low=40, warn_low=50, warn_high=110, crit_high=130),
    "spo2": dict(crit_low=90, warn_low=94, warn_high=None, crit_high=None),
    "sbp": dict(crit_low=90, warn_low=100, warn_high=160, crit_high=180),
    "dbp": dict(crit_low=50, warn_low=60, warn_high=100, crit_high=120),
    "temp": dict(crit_low=35.0, warn_low=36.0, warn_high=38.0, crit_high=39.5),
    "glucose": dict(crit_low=54, warn_low=70, warn_high=180, crit_high=300),
}

# Safety envelope: clinicians may personalise thresholds only inside these limits
# ("where clinically appropriate"). Prevents e.g. disabling the SpO2 alarm.
THRESHOLD_ENVELOPE: Dict[str, Tuple[float, float]] = {
    "hr": (30, 200),
    "spo2": (80, 99),
    "sbp": (70, 230),
    "dbp": (40, 140),
    "temp": (33.0, 41.0),
    "glucose": (40, 400),
}

# Bounds that must always exist (cannot be removed) for patient safety.
REQUIRED_BOUNDS = {
    "hr": ("crit_low", "crit_high"),
    "spo2": ("crit_low",),
    "sbp": ("crit_low", "crit_high"),
    "dbp": (),
    "temp": ("crit_low", "crit_high"),
    "glucose": ("crit_low", "crit_high"),
}


def validate_thresholds(vital: str, t: Dict[str, Optional[float]]) -> List[str]:
    """Return a list of human-readable problems (empty list = valid)."""
    problems: List[str] = []
    if vital not in DEFAULT_THRESHOLDS:
        return [f"Unknown vital '{vital}'"]
    lo, hi = THRESHOLD_ENVELOPE[vital]
    for f in REQUIRED_BOUNDS[vital]:
        if t.get(f) is None:
            problems.append(f"{vital}.{f} is required and cannot be removed")
    present = [(f, t.get(f)) for f in THRESHOLD_FIELDS if t.get(f) is not None]
    for f, v in present:
        if not isinstance(v, (int, float)) or isinstance(v, bool) or math.isnan(v):
            problems.append(f"{vital}.{f} must be a number")
        elif not (lo <= v <= hi):
            problems.append(f"{vital}.{f}={v} is outside the safe envelope [{lo}, {hi}]")
    vals = [v for _, v in present if isinstance(v, (int, float))]
    if vals != sorted(vals) or len(set(vals)) != len(vals):
        problems.append(f"{vital}: bounds must be strictly ordered crit_low < warn_low < warn_high < crit_high")
    return problems


# --------------------------------------------------------------------------- #
# Rule engine (also used as the safety net and as an evaluation baseline)
# --------------------------------------------------------------------------- #
def rule_status(values: Dict[str, Optional[float]],
                thresholds: Optional[Dict[str, Dict[str, Optional[float]]]] = None
                ) -> Tuple[int, List[str]]:
    """Return (0|1|2, reasons) from absolute threshold crossings. Missing values are ignored."""
    th = thresholds or DEFAULT_THRESHOLDS
    worst = 0
    reasons: List[str] = []
    for v in VITALS:
        x = values.get(v)
        if x is None or (isinstance(x, float) and math.isnan(x)):
            continue
        t = th.get(v) or DEFAULT_THRESHOLDS[v]
        level, text = 0, None
        if t.get("crit_low") is not None and x <= t["crit_low"]:
            level, text = 2, f"{VITAL_LABELS[v]} {x:g} at/below critical limit {t['crit_low']:g}"
        elif t.get("crit_high") is not None and x >= t["crit_high"]:
            level, text = 2, f"{VITAL_LABELS[v]} {x:g} at/above critical limit {t['crit_high']:g}"
        elif t.get("warn_low") is not None and x <= t["warn_low"]:
            level, text = 1, f"{VITAL_LABELS[v]} {x:g} at/below warning limit {t['warn_low']:g}"
        elif t.get("warn_high") is not None and x >= t["warn_high"]:
            level, text = 1, f"{VITAL_LABELS[v]} {x:g} at/above warning limit {t['warn_high']:g}"
        if level:
            reasons.append(text)
            worst = max(worst, level)
    return worst, reasons


# --------------------------------------------------------------------------- #
# Risk category (assumption A3 in the report)
# --------------------------------------------------------------------------- #
def risk_category(conditions: Iterable[str], age: int, prior_admissions: int) -> int:
    """0=Low, 1=Medium, 2=High from chronic conditions and clinical history."""
    pts = 0.0
    c = set(conditions)
    pts += 1.0 if "hypertension" in c else 0
    pts += 1.0 if "diabetes" in c else 0
    pts += 2.0 if "arrhythmia" in c else 0
    pts += 1.0 if age >= 75 else (0.5 if age >= 65 else 0)
    pts += 2.0 if prior_admissions >= 2 else (1.0 if prior_admissions == 1 else 0)
    if pts >= 4:
        return 2
    if pts >= 2:
        return 1
    return 0


RISK_NAMES = ["Low", "Medium", "High"]

# --------------------------------------------------------------------------- #
# Feature engineering (identical for training and live inference)
# --------------------------------------------------------------------------- #
FEATURES: List[str] = (
    VITALS
    + ["pulse_pressure"]
    + [f"{v}_dev" for v in ("hr", "spo2", "sbp", "temp", "glucose")]
    + [f"{v}_roll3" for v in ("hr", "spo2", "sbp", "temp")]
    + ["risk", "diabetic"]
)

WINDOW = 5  # number of previous readings used for the trend features


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    """Build model features from a time-ordered readings frame.

    Required columns: patient_id, the VITALS (NaN for missing), risk, diabetic.
    Rows must be sorted by (patient_id, time). Returns a frame aligned with df.
    """
    out = pd.DataFrame(index=df.index)
    for v in VITALS:
        out[v] = df[v].astype(float)
    out["pulse_pressure"] = out["sbp"] - out["dbp"]
    g = df.groupby("patient_id", sort=False)
    for v in ("hr", "spo2", "sbp", "temp", "glucose"):
        prev_mean = g[v].transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).mean())
        dev = df[v] - prev_mean
        dev = dev.where(~(prev_mean.isna() & df[v].notna()), 0.0)  # first reading: no trend yet
        out[f"{v}_dev"] = dev
    for v in ("hr", "spo2", "sbp", "temp"):
        out[f"{v}_roll3"] = g[v].transform(lambda s: s.rolling(3, min_periods=1).mean())
    out["risk"] = df["risk"].astype(float)
    out["diabetic"] = df["diabetic"].astype(float)
    return out[FEATURES]


def explain(values: Dict[str, Optional[float]],
            devs: Dict[str, float],
            thresholds: Optional[Dict[str, Dict[str, Optional[float]]]] = None) -> List[str]:
    """Short, clinician-readable reasons: threshold crossings + notable trends."""
    _, reasons = rule_status(values, thresholds)
    trend_limits = {"hr": 20, "spo2": 3, "sbp": 25, "temp": 0.8, "glucose": 50}
    for v, lim in trend_limits.items():
        d = devs.get(v)
        if d is None or (isinstance(d, float) and math.isnan(d)):
            continue
        if abs(d) >= lim:
            arrow = "rising" if d > 0 else "falling"
            reasons.append(f"{VITAL_LABELS[v]} {arrow} ({d:+.1f} vs recent average)")
    return reasons
