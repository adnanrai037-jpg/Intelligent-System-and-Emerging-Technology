"""Core monitoring pipeline: validate -> quality-filter -> store -> classify -> alert.

Handles (requirement 9) missing, delayed, duplicate, out-of-order, implausible and
spiking sensor data WITHOUT creating false alerts and WITHOUT silently losing real ones.
"""
from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..common import (CLASSES, DEFAULT_THRESHOLDS, MAX_STEP_5MIN, PLAUSIBLE_RANGE, THRESHOLD_FIELDS, VITALS,
                      WINDOW, explain, featurize, rule_status)
from . import db
from .inference import Predictor

log = logging.getLogger("ipms.alerts")

STEP_MS = 5 * 60 * 1000
CRITICAL_COOLDOWN_MS = 30 * 60 * 1000   # repeated criticals within 30 min update ONE alert (alert-fatigue control)
WARNING_COOLDOWN_MS = 60 * 60 * 1000
WARNING_PERSISTENCE = 3                 # consecutive Warning readings before a WARNING notice
FAULT_CONSECUTIVE = 4                   # consecutive missing/invalid readings (20 min) => SENSOR_FAULT notice
FAULT_COOLDOWN_MS = 60 * 60 * 1000
LATE_AFTER_MS = int(float(os.environ.get("IPMS_LATE_AFTER_SECONDS", 120)) * 1000)  # delivered this long after measurement => "delayed"
MIN_CORE_VITALS = 2                     # fewer valid core vitals => "Insufficient data" (never "Normal")
CORE = ("hr", "spo2", "sbp", "temp")

_STATUS_NAMES = CLASSES + ["Insufficient data"]


def _isnan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


# --------------------------------------------------------------------------- #
# Thresholds
# --------------------------------------------------------------------------- #
def get_thresholds(conn, patient_id: str) -> Dict[str, Dict[str, Optional[float]]]:
    th = {v: dict(t) for v, t in DEFAULT_THRESHOLDS.items()}
    for r in conn.execute("SELECT * FROM thresholds WHERE patient_id=?", (patient_id,)):
        th[r["vital"]] = {f: r[f] for f in THRESHOLD_FIELDS}
    return th


def has_custom_thresholds(conn, patient_id: str) -> bool:
    return conn.execute("SELECT 1 FROM thresholds WHERE patient_id=? LIMIT 1", (patient_id,)).fetchone() is not None


# --------------------------------------------------------------------------- #
# Data-quality filter
# --------------------------------------------------------------------------- #
def _quality_filter(conn, patient, ts: int, raw: Dict[str, Any]):
    """Return (stored_values, usable_values, flags).

    stored_values: raw value if physiologically plausible (shown on charts), else None
    usable_values: value allowed to drive classification (None if missing/invalid/suspect)
    flags: vital -> 'missing' | 'invalid' | 'suspect' | 'confirmed' | 'late'
    """
    pid = patient["patient_id"]
    stored: Dict[str, Optional[float]] = {}
    usable: Dict[str, Optional[float]] = {}
    flags: Dict[str, str] = {}
    for v in VITALS:
        if v == "glucose" and not patient["diabetic"]:
            stored[v] = usable[v] = None          # not monitored for this patient (data minimisation)
            continue
        x = raw.get(v)
        if _isnan(x) or not isinstance(x, (int, float)) or isinstance(x, bool):
            stored[v] = usable[v] = None
            flags[v] = "missing"
            continue
        x = float(x)
        lo, hi = PLAUSIBLE_RANGE[v]
        if not (lo <= x <= hi) or math.isinf(x):
            stored[v] = usable[v] = None
            flags[v] = "invalid"
            continue
        st = conn.execute("SELECT * FROM quality_state WHERE patient_id=? AND vital=?", (pid, v)).fetchone()
        stored[v] = x
        if st is None or st["last_ts"] is None:
            usable[v] = x
            conn.execute("INSERT OR REPLACE INTO quality_state(patient_id,vital,last_value,last_ts) VALUES(?,?,?,?)",
                         (pid, v, x, ts))
            continue
        if ts <= st["last_ts"]:
            # late / out-of-order: accept plausible value; do not move the state backwards
            usable[v] = x
            flags[v] = "late"
            continue
        steps = min(max((ts - st["last_ts"]) / STEP_MS, 1.0), 6.0)
        limit = MAX_STEP_5MIN[v] * steps
        if abs(x - st["last_value"]) <= limit:
            usable[v] = x
            conn.execute("UPDATE quality_state SET last_value=?,last_ts=?,pending_value=NULL,pending_ts=NULL "
                         "WHERE patient_id=? AND vital=?", (x, ts, pid, v))
        elif st["pending_value"] is not None and abs(x - st["pending_value"]) <= MAX_STEP_5MIN[v] * 2:
            # two consecutive readings agree on the new level -> real change, not an artefact
            usable[v] = x
            flags[v] = "confirmed"
            conn.execute("UPDATE quality_state SET last_value=?,last_ts=?,pending_value=NULL,pending_ts=NULL "
                         "WHERE patient_id=? AND vital=?", (x, ts, pid, v))
        else:
            usable[v] = None                      # held until a second reading confirms it
            flags[v] = "suspect"
            conn.execute("UPDATE quality_state SET pending_value=?,pending_ts=? WHERE patient_id=? AND vital=?",
                         (x, ts, pid, v))
    return stored, usable, flags


# --------------------------------------------------------------------------- #
# Feature window from history
# --------------------------------------------------------------------------- #
def _feature_frame(conn, patient, ts: int, usable: Dict[str, Optional[float]]) -> pd.DataFrame:
    rows = conn.execute("SELECT ts,hr,spo2,sbp,dbp,temp,glucose,flags FROM readings "
                        "WHERE patient_id=? AND ts<? ORDER BY ts DESC LIMIT ?",
                        (patient["patient_id"], ts, WINDOW), ).fetchall()
    hist = []
    for r in reversed(rows):
        f = json.loads(r["flags"] or "{}")
        d = {"patient_id": patient["patient_id"], "ts": r["ts"]}
        for v in VITALS:
            bad = f.get(v) in ("suspect", "invalid", "missing")
            d[v] = np.nan if (r[v] is None or bad) else r[v]
        hist.append(d)
    cur = {"patient_id": patient["patient_id"], "ts": ts}
    for v in VITALS:
        cur[v] = np.nan if usable.get(v) is None else usable[v]
    hist.append(cur)
    df = pd.DataFrame(hist)
    df["risk"] = patient["risk"]
    df["diabetic"] = patient["diabetic"]
    return featurize(df)


# --------------------------------------------------------------------------- #
# Alert helpers
# --------------------------------------------------------------------------- #
def assigned_clinicians(conn, patient_id: str):
    return conn.execute("SELECT u.id,u.username,a.is_primary FROM assignments a JOIN users u ON u.id=a.clinician_id "
                        "WHERE a.patient_id=? AND u.active=1 ORDER BY a.is_primary DESC", (patient_id,)).fetchall()


def _dispatch(conn, alert_id: int, patient_id: str, severity: str, message: str) -> Optional[str]:
    """Notify assigned clinician(s). Prototype channels: in-app + log (stand-ins for SMS/pager/e-mail)."""
    cl = assigned_clinicians(conn, patient_id)
    now = db.now_ms()
    names = []
    for c in cl:
        conn.execute("INSERT INTO notifications(alert_id,clinician_id,channel,created_at,delivered_at) VALUES(?,?,?,?,?)",
                     (alert_id, c["id"], "in-app", now, now))
        names.append(c["username"])
    if severity == "critical":
        log.warning("ALERT #%s -> %s | %s", alert_id, ",".join(names) or "UNASSIGNED (escalate to admin)", message)
    return names[0] if names else None


def _create_alert(conn, *, patient_id, ts, kind, severity, message, vitals=None, reasons=None,
                  reading_id=None, delayed=False) -> int:
    cur = conn.execute(
        "INSERT INTO alerts(patient_id,ts,created_at,kind,severity,message,vitals,reasons,reading_id,last_ts,delayed) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (patient_id, ts, db.now_ms(), kind, severity, message, json.dumps(vitals or {}),
         json.dumps(reasons or []), reading_id, ts, int(delayed)))
    aid = cur.lastrowid
    who = _dispatch(conn, aid, patient_id, severity, message)
    conn.execute("UPDATE alerts SET notified_clinician=? WHERE id=?", (who, aid))
    return aid


def _recent_alert(conn, patient_id: str, kind: str, ts: int, cooldown_ms: int):
    return conn.execute("SELECT * FROM alerts WHERE patient_id=? AND kind=? AND status!='resolved' "
                        "AND last_ts>=? ORDER BY last_ts DESC LIMIT 1",
                        (patient_id, kind, ts - cooldown_ms)).fetchone()


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def ingest_reading(conn, predictor: Predictor, rec: Dict[str, Any]) -> Dict[str, Any]:
    pid = rec["patient_id"]
    ts: int = rec["ts"]
    patient = conn.execute("SELECT * FROM patients WHERE patient_id=?", (pid,)).fetchone()
    if patient is None:
        return {"patient_id": pid, "result": "rejected", "reason": "unknown_patient"}
    if conn.execute("SELECT 1 FROM readings WHERE patient_id=? AND ts=?", (pid, ts)).fetchone():
        return {"patient_id": pid, "result": "duplicate"}          # idempotent: safe for store-and-forward retries

    received = rec.get("received_at") or db.now_ms()
    latest = conn.execute("SELECT MAX(ts) m FROM readings WHERE patient_id=?", (pid,)).fetchone()["m"]
    is_late = bool(latest is not None and ts < latest) or (received - ts > LATE_AFTER_MS and rec.get("live", True))

    stored, usable, flags = _quality_filter(conn, patient, ts, rec["values"])
    thresholds = get_thresholds(conn, pid)
    custom = has_custom_thresholds(conn, pid)

    # ---- classify -------------------------------------------------------------------------------
    core_valid = sum(1 for v in CORE if usable.get(v) is not None)
    feats = _feature_frame(conn, patient, ts, usable)
    cls_ml, proba = (None, None)
    if core_valid >= MIN_CORE_VITALS:
        cls_ml, proba = predictor.predict(feats)
    cls_rule, rule_reasons = rule_status(usable, thresholds)
    ml_capped = False
    if cls_ml is not None and custom and cls_ml == 2 and cls_rule < 1:
        cls_ml, ml_capped = 1, True            # personalised limits: ML alone may not raise a Critical

    if core_valid < MIN_CORE_VITALS and cls_rule == 0:
        final, status = None, "Insufficient data"      # absence of data is NEVER reported as Normal
    else:
        final = max(cls_rule, cls_ml if cls_ml is not None else 0)
        status = CLASSES[final]

    # An extreme value held back as "suspect" (possible artefact) must not vanish silently:
    # show at least a Warning ("unconfirmed") so a real sudden event is only delayed by one reading.
    suspect_vals = {v: stored[v] for v, f in flags.items() if f == "suspect" and stored.get(v) is not None}
    unconfirmed: List[str] = []
    if suspect_vals:
        s_level, s_reasons = rule_status(suspect_vals, thresholds)
        if s_level == 2:
            unconfirmed = [f"UNCONFIRMED extreme value held for confirmation by next reading: {r}" for r in s_reasons]
            if final is None or final < 1:
                final, status = 1, "Warning"

    devs = {v: float(feats[f"{v}_dev"].iloc[-1]) for v in ("hr", "spo2", "sbp", "temp", "glucose")
            if f"{v}_dev" in feats and not _isnan(feats[f"{v}_dev"].iloc[-1])}
    reasons = explain(usable, devs, thresholds) if (final or 0) >= 1 else []
    reasons += unconfirmed
    if cls_ml is not None and cls_ml > cls_rule and not reasons:
        reasons.append("Combined pattern across vitals matches deterioration (ML early warning)")
    if ml_capped:
        reasons.append("ML Critical capped to Warning because this patient has personalised thresholds")
    bad = [f"{v}: {f}" for v, f in flags.items() if f in ("suspect", "invalid", "missing")]
    if bad:
        reasons.append("Data quality - " + ", ".join(bad))

    cur = conn.execute(
        "INSERT INTO readings(patient_id,ts,received_at,hr,spo2,sbp,dbp,temp,glucose,flags,status,ml_class,rule_class,"
        "proba,reasons,model_version,late) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (pid, ts, received, stored["hr"], stored["spo2"], stored["sbp"], stored["dbp"], stored["temp"],
         stored["glucose"], json.dumps(flags), status, cls_ml, cls_rule, json.dumps(proba) if proba else None,
         json.dumps(reasons), predictor.version, int(is_late)))
    rid = cur.lastrowid

    # ---- a fresh reading closes any "signal lost" notice -----------------------------------------
    conn.execute("UPDATE alerts SET status='resolved' WHERE patient_id=? AND kind='SIGNAL_LOST' AND status!='resolved'",
                 (pid,))

    alert_id = None
    shown = {v: stored[v] for v in VITALS if stored[v] is not None}
    # ---- CRITICAL alert (requirement 4) ------------------------------------------------------------
    if final == 2:
        existing = _recent_alert(conn, pid, "CRITICAL", ts, CRITICAL_COOLDOWN_MS)
        if existing:
            conn.execute("UPDATE alerts SET repeat_count=repeat_count+1,last_ts=MAX(last_ts,?),vitals=?,reasons=? "
                         "WHERE id=?", (ts, json.dumps(shown), json.dumps(reasons), existing["id"]))
            alert_id = existing["id"]
        else:
            vit_txt = ", ".join(f"{v.upper()} {x:g}" for v, x in shown.items())
            alert_id = _create_alert(conn, patient_id=pid, ts=ts, kind="CRITICAL", severity="critical",
                                     message=f"CRITICAL: patient {pid} - {vit_txt}", vitals=shown, reasons=reasons,
                                     reading_id=rid, delayed=is_late and (received - ts) > LATE_AFTER_MS)
    # ---- persistent WARNING notice (non-urgent) -----------------------------------------------------
    elif final == 1:
        prev = conn.execute("SELECT status FROM readings WHERE patient_id=? AND ts<? ORDER BY ts DESC LIMIT ?",
                            (pid, ts, WARNING_PERSISTENCE - 1)).fetchall()
        if len(prev) == WARNING_PERSISTENCE - 1 and all(r["status"] == "Warning" for r in prev):
            if not _recent_alert(conn, pid, "WARNING", ts, WARNING_COOLDOWN_MS):
                alert_id = _create_alert(conn, patient_id=pid, ts=ts, kind="WARNING", severity="warning",
                                         message=f"Warning persisting for {WARNING_PERSISTENCE} readings",
                                         vitals=shown, reasons=reasons, reading_id=rid)
    # ---- sensor fault notice (technical, not clinical) ---------------------------------------------
    for v in VITALS:
        if v == "glucose" and not patient["diabetic"]:
            continue
        if flags.get(v) in ("missing", "invalid"):
            last = conn.execute("SELECT flags FROM readings WHERE patient_id=? ORDER BY ts DESC LIMIT ?",
                                (pid, FAULT_CONSECUTIVE)).fetchall()
            if len(last) == FAULT_CONSECUTIVE and all(json.loads(r["flags"]).get(v) in ("missing", "invalid") for r in last):
                if not _recent_alert(conn, pid, "SENSOR_FAULT", ts, FAULT_COOLDOWN_MS):
                    _create_alert(conn, patient_id=pid, ts=ts, kind="SENSOR_FAULT", severity="info",
                                  message=f"{v.upper()} sensor not reporting for {FAULT_CONSECUTIVE} readings - "
                                          f"check device. Patient NOT assumed normal.", reading_id=rid)
    return {"patient_id": pid, "result": "stored", "reading_id": rid, "status": status, "flags": flags,
            "alert_id": alert_id, "late": is_late}


def _fmt_silence(ms: int) -> str:
    return f"{int(ms / 1000)} s" if ms < 120_000 else f"{int(ms / 60000)} min"


def check_signal_loss(conn, signal_loss_seconds: int, now_ms: Optional[int] = None) -> List[int]:
    """Watchdog: raise a (non-clinical) notice when a patient stops reporting entirely."""
    now_ms = now_ms or db.now_ms()
    created = []
    for p in conn.execute("SELECT patient_id, risk FROM patients"):
        last = conn.execute("SELECT MAX(ts) m FROM readings WHERE patient_id=?", (p["patient_id"],)).fetchone()["m"]
        if last is None or now_ms - last < signal_loss_seconds * 1000:
            continue
        if conn.execute("SELECT 1 FROM alerts WHERE patient_id=? AND kind='SIGNAL_LOST' AND status!='resolved'",
                        (p["patient_id"],)).fetchone():
            continue
        sev = "warning" if p["risk"] == 2 else "info"
        created.append(_create_alert(conn, patient_id=p["patient_id"], ts=now_ms, kind="SIGNAL_LOST", severity=sev,
                                     message=f"No data received for {_fmt_silence(now_ms - last)} - "
                                             f"patient is NOT assumed normal"))
    return created


def purge_older_than(conn, days: int) -> Dict[str, int]:
    """Storage limitation (UK GDPR Art. 5(1)(e)): delete readings and closed alerts past retention."""
    cutoff = db.now_ms() - days * 86400 * 1000
    r = conn.execute("DELETE FROM readings WHERE ts<?", (cutoff,)).rowcount
    a = conn.execute("DELETE FROM alerts WHERE ts<? AND status IN ('acknowledged','resolved')", (cutoff,)).rowcount
    return {"readings_deleted": r, "alerts_deleted": a}
