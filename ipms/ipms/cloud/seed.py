"""Create a SYNTHETIC demo deployment: users, patients, assignments, device key, 24 h of history.

DEMO CREDENTIALS ONLY - synthetic data, never use these on a real system.
Run:  python -m ipms.cloud.seed [--patients 12] [--hours 24] [--reset]
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np

from ..demo_config import DEMO_PASSWORD, DEMO_SEED, DEVICE_ID, DEVICE_KEY, demo_profiles
from ..simulator import STEP_MIN, PatientSim
from . import db, security, service
from .inference import Predictor

CLINICIANS = [("dr.khan", "Dr A. Khan"), ("dr.osei", "Dr K. Osei")]


def seed(n_patients: int = 12, history_hours: float = 24, reset: bool = False) -> dict:
    path = db.db_path()
    if reset and os.path.exists(path):
        for ext in ("", "-wal", "-shm"):
            if os.path.exists(path + ext):
                os.remove(path + ext)
    db.init_db()
    predictor = Predictor()
    profiles = demo_profiles(n_patients)
    now = datetime.now(timezone.utc).replace(microsecond=0)
    steps = int(history_hours * 60 / STEP_MIN)
    with db.session() as c:
        if c.execute("SELECT COUNT(*) n FROM users").fetchone()["n"]:
            return {"seeded": False, "reason": "database already populated"}
        pw = security.hash_password(DEMO_PASSWORD)
        c.execute("INSERT INTO users(username,pw_hash,role,display_name) VALUES('admin',?, 'admin','Site Administrator')", (pw,))
        for u, name in CLINICIANS:
            c.execute("INSERT INTO users(username,pw_hash,role,display_name) VALUES(?,?, 'clinician',?)", (u, pw, name))
        c.execute("INSERT INTO devices(device_id,key_hash) VALUES(?,?)", (DEVICE_ID, security.hash_device_key(DEVICE_KEY)))
        cl_ids = [r["id"] for r in c.execute("SELECT id FROM users WHERE role='clinician' ORDER BY id")]
        for i, p in enumerate(profiles):
            c.execute("INSERT INTO patients(patient_id,age,conditions,prior_admissions,risk,diabetic,created_at) "
                      "VALUES(?,?,?,?,?,?,?)", (p.patient_id, p.age, json.dumps(p.conditions), p.prior_admissions,
                                                  p.risk, int(p.diabetic), db.now_ms()))
            c.execute("INSERT INTO assignments(patient_id,clinician_id,is_primary) VALUES(?,?,1)",
                      (p.patient_id, cl_ids[i % len(cl_ids)]))
        # patient-portal demo accounts for the first two patients
        for p in profiles[:2]:
            c.execute("INSERT INTO users(username,pw_hash,role,display_name,patient_id) VALUES(?,?,?,?,?)",
                      (f"patient.{p.patient_id.lower()}", pw, "patient", p.patient_id, p.patient_id))
        # personalised thresholds example: chronic hypoxaemia target 88-92 % (e.g. COPD-like) for one patient
        target = next((p for p in profiles if p.risk >= 1), profiles[0])
        c.execute("INSERT INTO thresholds(patient_id,vital,crit_low,warn_low,warn_high,crit_high,updated_by,updated_at,reason) "
                  "VALUES(?,?,?,?,?,?,?,?,?)", (target.patient_id, "spo2", 86, 90, None, None, "dr.khan", db.now_ms(),
                                               "Chronic hypoxaemia - target SpO2 88-92% per respiratory plan"))
        # synthetic history through the real pipeline
        rng = np.random.default_rng(DEMO_SEED + 1)
        for p in profiles:
            sim = PatientSim(p, np.random.default_rng(rng.integers(1 << 31)))
            for k in range(steps):
                ts = now - timedelta(minutes=STEP_MIN * (steps - k))
                rec = sim.step(ts)
                vals = {v: (None if rec[v] != rec[v] else rec[v]) for v in ("hr", "spo2", "sbp", "dbp", "temp", "glucose")}
                ms = db.to_ms(ts)
                service.ingest_reading(c, predictor, {"patient_id": p.patient_id, "ts": ms, "values": vals,
                                                      "received_at": ms, "live": False})
        # history is clinically "closed": mark old alerts resolved so the live queue starts clean
        c.execute("UPDATE alerts SET status='resolved' WHERE status='open'")
        c.execute("DELETE FROM audit_log")
    return {"seeded": True, "patients": len(profiles), "hours": history_hours}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=int, default=12)
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args()
    print(seed(a.patients, a.hours, a.reset))
    print(f"Demo logins (password: {DEMO_PASSWORD}): admin | dr.khan | dr.osei | patient.p-0001")
