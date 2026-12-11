"""IPMS cloud API (FastAPI).

Run:  uvicorn ipms.cloud.main:app --port 8000
Interactive API docs: /api/docs
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..common import (DEFAULT_THRESHOLDS, RISK_NAMES, THRESHOLD_ENVELOPE, THRESHOLD_FIELDS, VITALS,
                      validate_thresholds)
from . import db, security, service
from .inference import Predictor

ROOT = Path(__file__).resolve().parents[2]
SIGNAL_LOSS_SECONDS = int(os.environ.get("IPMS_SIGNAL_LOSS_SECONDS", 15 * 60))
RETENTION_DAYS = int(os.environ.get("IPMS_RETENTION_DAYS", 365))

predictor: Predictor = Predictor()


# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    global predictor
    predictor = Predictor()

    async def watchdog():
        while True:
            await asyncio.sleep(10)
            try:
                def _run():
                    with db.session() as c:
                        return service.check_signal_loss(c, SIGNAL_LOSS_SECONDS)
                await run_in_threadpool(_run)
            except Exception:  # never let the watchdog die
                pass
    task = asyncio.create_task(watchdog())
    yield
    task.cancel()


app = FastAPI(title="IPMS - Intelligent Patient Monitoring System (prototype, synthetic data only)",
              version="1.0.0", lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json")
api = APIRouter(prefix="/api")
oauth2 = OAuth2PasswordBearer(tokenUrl="api/auth/login", auto_error=False)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/api"):
        resp.headers["Cache-Control"] = "no-store"
    if not request.url.path.startswith("/api/docs"):
        resp.headers["Content-Security-Policy"] = ("default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                                   "img-src 'self' data:; frame-ancestors 'none'")
    return resp


# --------------------------------------------------------------------------- #
# Auth helpers
# --------------------------------------------------------------------------- #
def current_user(token: Optional[str] = Depends(oauth2)) -> dict:
    claims = security.decode_token(token) if token else None
    if not claims:
        raise HTTPException(401, "Not authenticated", headers={"WWW-Authenticate": "Bearer"})
    with db.session() as c:
        u = c.execute("SELECT * FROM users WHERE username=? AND active=1", (claims["sub"],)).fetchone()
    if not u:
        raise HTTPException(401, "Account disabled or removed")
    return dict(u)


def require(*roles: str):
    def dep(user: dict = Depends(current_user)) -> dict:
        if user["role"] not in roles:
            with db.session() as c:
                db.audit(c, user["username"], user["role"], "ACCESS_DENIED", detail=f"role {user['role']} not in {roles}")
            raise HTTPException(403, "Your role cannot perform this action")
        return user
    return dep


def assert_assigned(conn, user: dict, patient_id: str, request: Optional[Request] = None) -> None:
    """Clinicians may only touch patients assigned to them. 404 (not 403) avoids revealing which IDs exist."""
    ok = conn.execute("SELECT 1 FROM assignments WHERE patient_id=? AND clinician_id=?",
                      (patient_id, user["id"])).fetchone()
    if not ok:
        db.audit(conn, user["username"], user["role"], "ACCESS_DENIED", patient_id, "patient not assigned",
                 request.client.host if request and request.client else None)
        conn.commit()
        raise HTTPException(404, "Patient not found")


def _age_band(age: int) -> str:
    lo = (age // 10) * 10
    return f"{lo}-{lo + 9}"


def _row_reading(r) -> dict:
    flags = json.loads(r["flags"] or "{}")
    return {"id": r["id"], "ts": db.to_iso(r["ts"]), "received_at": db.to_iso(r["received_at"]),
            **{v: r[v] for v in VITALS}, "flags": flags, "status": r["status"], "late": bool(r["late"]),
            "ml_class": r["ml_class"], "rule_class": r["rule_class"],
            "proba": json.loads(r["proba"]) if r["proba"] else None,
            "reasons": json.loads(r["reasons"] or "[]")}


def _row_alert(r) -> dict:
    return {"id": r["id"], "patient_id": r["patient_id"], "ts": db.to_iso(r["ts"]),
            "created_at": db.to_iso(r["created_at"]), "kind": r["kind"], "severity": r["severity"],
            "message": r["message"], "vitals": json.loads(r["vitals"] or "{}"),
            "reasons": json.loads(r["reasons"] or "[]"), "status": r["status"], "ack_by": r["ack_by"],
            "ack_at": db.to_iso(r["ack_at"]), "repeat_count": r["repeat_count"],
            "last_ts": db.to_iso(r["last_ts"]), "delayed": bool(r["delayed"]),
            "notified_clinician": r["notified_clinician"]}


# --------------------------------------------------------------------------- #
# Auth
# --------------------------------------------------------------------------- #
@api.post("/auth/login")
def login(request: Request, form: OAuth2PasswordRequestForm = Depends()):
    ip = request.client.host if request.client else None
    with db.session() as c:
        u = c.execute("SELECT * FROM users WHERE username=?", (form.username,)).fetchone()
        now = int(time.time())
        if u and u["locked_until"] > now:
            db.audit(c, form.username, None, "LOGIN_LOCKED", ip=ip)
            raise HTTPException(429, "Account temporarily locked after repeated failures. Try again later.")
        if not u or not u["active"] or not security.verify_password(form.password, u["pw_hash"]):
            if u:
                fails = u["failed_attempts"] + 1
                lock = now + security.LOCKOUT_SECONDS if fails >= security.MAX_FAILED_LOGINS else 0
                c.execute("UPDATE users SET failed_attempts=?, locked_until=? WHERE id=?",
                          (0 if lock else fails, lock, u["id"]))
            db.audit(c, form.username, None, "LOGIN_FAILED", ip=ip)
            c.commit()
            raise HTTPException(401, "Incorrect username or password")
        c.execute("UPDATE users SET failed_attempts=0, locked_until=0 WHERE id=?", (u["id"],))
        db.audit(c, u["username"], u["role"], "LOGIN", ip=ip)
        token = security.create_token(u["username"], u["role"], u["patient_id"])
    return {"access_token": token, "token_type": "bearer", "expires_in": security.TOKEN_TTL_SECONDS,
            "user": {"username": u["username"], "role": u["role"], "display_name": u["display_name"],
                     "patient_id": u["patient_id"]}}


@api.get("/me")
def me(user: dict = Depends(current_user)):
    return {k: user[k] for k in ("username", "role", "display_name", "patient_id")}


# --------------------------------------------------------------------------- #
# Device ingestion (edge -> cloud)
# --------------------------------------------------------------------------- #
class ReadingIn(BaseModel):
    patient_id: str = Field(pattern=r"^[A-Za-z0-9\-]{3,24}$")
    timestamp: datetime
    hr: Optional[float] = None
    spo2: Optional[float] = None
    sbp: Optional[float] = None
    dbp: Optional[float] = None
    temp: Optional[float] = None
    glucose: Optional[float] = None


class BatchIn(BaseModel):
    readings: List[ReadingIn] = Field(max_length=500)


def device_auth(x_device_id: str = Header(...), x_device_key: str = Header(...)) -> str:
    with db.session() as c:
        d = c.execute("SELECT * FROM devices WHERE device_id=? AND enabled=1", (x_device_id,)).fetchone()
        if not d or not security.verify_device_key(x_device_key, d["key_hash"]):
            db.audit(c, x_device_id, "device", "DEVICE_AUTH_FAILED")
            c.commit()
            raise HTTPException(401, "Invalid device credentials")
    return x_device_id


@api.post("/ingest")
def ingest(batch: BatchIn, device: str = Depends(device_auth)):
    out = []
    recs = sorted(batch.readings, key=lambda r: r.timestamp)
    with db.session() as c:
        for r in recs:
            res = service.ingest_reading(c, predictor, {
                "patient_id": r.patient_id, "ts": db.to_ms(r.timestamp),
                "values": {v: getattr(r, v) for v in VITALS}})
            out.append(res)
        counts = {k: sum(1 for o in out if o["result"] == k) for k in ("stored", "duplicate", "rejected")}
        db.audit(c, device, "device", "INGEST_BATCH", detail=counts)
    return {"device": device, "counts": counts, "results": out}


# --------------------------------------------------------------------------- #
# Clinician views
# --------------------------------------------------------------------------- #
def _patient_card(conn, p, now_ms: int) -> dict:
    last = conn.execute("SELECT * FROM readings WHERE patient_id=? ORDER BY ts DESC LIMIT 1", (p["patient_id"],)).fetchone()
    open_alerts = conn.execute("SELECT COUNT(*) n FROM alerts WHERE patient_id=? AND status='open' "
                               "AND severity IN ('critical','warning')", (p["patient_id"],)).fetchone()["n"]
    stale = last is None or (now_ms - last["ts"]) > SIGNAL_LOSS_SECONDS * 1000
    status = "No signal" if stale else last["status"]
    return {"patient_id": p["patient_id"], "age_band": _age_band(p["age"]), "risk": RISK_NAMES[p["risk"]],
            "conditions": json.loads(p["conditions"]), "diabetic": bool(p["diabetic"]), "status": status,
            "last_seen": db.to_iso(last["ts"]) if last else None,
            "latest": _row_reading(last) if last else None, "open_alerts": open_alerts,
            "custom_thresholds": service.has_custom_thresholds(conn, p["patient_id"])}


@api.get("/patients")
def list_patients(user: dict = Depends(require("clinician", "admin"))):
    now = db.now_ms()
    with db.session() as c:
        if user["role"] == "admin":   # admins see administrative metadata only - never vitals
            rows = c.execute("SELECT p.*, GROUP_CONCAT(u.username) AS clinicians FROM patients p "
                             "LEFT JOIN assignments a ON a.patient_id=p.patient_id "
                             "LEFT JOIN users u ON u.id=a.clinician_id GROUP BY p.patient_id ORDER BY p.patient_id").fetchall()
            return [{"patient_id": r["patient_id"], "risk": RISK_NAMES[r["risk"]], "age_band": _age_band(r["age"]),
                     "clinicians": (r["clinicians"] or "").split(",") if r["clinicians"] else []} for r in rows]
        rows = c.execute("SELECT p.* FROM patients p JOIN assignments a ON a.patient_id=p.patient_id "
                         "WHERE a.clinician_id=? ORDER BY p.patient_id", (user["id"],)).fetchall()
        db.audit(c, user["username"], user["role"], "VIEW_PATIENT_LIST", detail=f"{len(rows)} patients")
        return [_patient_card(c, r, now) for r in rows]


@api.get("/patients/{patient_id}/readings")
def readings(patient_id: str, request: Request, hours: float = 24, limit: int = 3000,
             user: dict = Depends(require("clinician"))):
    with db.session() as c:
        assert_assigned(c, user, patient_id, request)
        latest = c.execute("SELECT MAX(ts) m FROM readings WHERE patient_id=?", (patient_id,)).fetchone()["m"]
        if latest is None:
            return []
        since = latest - int(min(hours, 24 * 90) * 3600 * 1000)
        rows = c.execute("SELECT * FROM readings WHERE patient_id=? AND ts>=? ORDER BY ts ASC LIMIT ?",
                         (patient_id, since, min(limit, 10000))).fetchall()
        db.audit(c, user["username"], user["role"], "VIEW_READINGS", patient_id, f"hours={hours}",
                 request.client.host if request.client else None)
        return [_row_reading(r) for r in rows]


@api.get("/patients/{patient_id}/summary")
def summary(patient_id: str, request: Request, user: dict = Depends(require("clinician"))):
    with db.session() as c:
        assert_assigned(c, user, patient_id, request)
        p = c.execute("SELECT * FROM patients WHERE patient_id=?", (patient_id,)).fetchone()
        card = _patient_card(c, p, db.now_ms())
        latest = c.execute("SELECT MAX(ts) m FROM readings WHERE patient_id=?", (patient_id,)).fetchone()["m"]
        stats: Dict[str, dict] = {}
        if latest:
            rows = c.execute("SELECT ts,hr,spo2,sbp,dbp,temp,glucose,flags FROM readings WHERE patient_id=? AND ts>=? ORDER BY ts",
                             (patient_id, latest - 24 * 3600 * 1000)).fetchall()
            for v in VITALS:
                pts = [(r["ts"], r[v]) for r in rows if r[v] is not None and
                       json.loads(r["flags"] or "{}").get(v) not in ("suspect", "invalid")]
                if not pts:
                    continue
                xs = np.array([t for t, _ in pts], dtype=float); ys = np.array([y for _, y in pts], dtype=float)
                recent = xs >= latest - 6 * 3600 * 1000
                slope = None
                if recent.sum() >= 6:
                    slope = float(np.polyfit((xs[recent] - xs[recent][0]) / 3.6e6, ys[recent], 1)[0])
                stats[v] = {"min": float(ys.min()), "max": float(ys.max()), "mean": float(ys.mean()),
                            "n": int(len(ys)), "slope_per_hour_6h": slope}
            n_all = len(rows)
        alerts_24h = c.execute("SELECT kind, COUNT(*) n FROM alerts WHERE patient_id=? AND ts>=? GROUP BY kind",
                               (patient_id, (latest or 0) - 24 * 3600 * 1000)).fetchall()
        db.audit(c, user["username"], user["role"], "VIEW_SUMMARY", patient_id)
        return {**card, "stats_24h": stats, "alerts_24h": {r["kind"]: r["n"] for r in alerts_24h},
                "thresholds": service.get_thresholds(c, patient_id)}


@api.get("/patients/{patient_id}/alerts")
def patient_alerts(patient_id: str, request: Request, limit: int = 100, user: dict = Depends(require("clinician"))):
    with db.session() as c:
        assert_assigned(c, user, patient_id, request)
        rows = c.execute("SELECT * FROM alerts WHERE patient_id=? ORDER BY ts DESC LIMIT ?",
                         (patient_id, min(limit, 500))).fetchall()
        return [_row_alert(r) for r in rows]


@api.get("/alerts")
def my_alerts(status: str = "open", limit: int = 100, user: dict = Depends(require("clinician"))):
    with db.session() as c:
        q = ("SELECT al.* FROM alerts al JOIN assignments a ON a.patient_id=al.patient_id WHERE a.clinician_id=? ")
        args: list = [user["id"]]
        if status != "all":
            q += "AND al.status=? "; args.append(status)
        q += "ORDER BY CASE al.severity WHEN 'critical' THEN 0 WHEN 'warning' THEN 1 ELSE 2 END, al.ts DESC LIMIT ?"
        args.append(min(limit, 500))
        return [_row_alert(r) for r in c.execute(q, args).fetchall()]


@api.post("/alerts/{alert_id}/ack")
def ack_alert(alert_id: int, request: Request, user: dict = Depends(require("clinician"))):
    with db.session() as c:
        a = c.execute("SELECT * FROM alerts WHERE id=?", (alert_id,)).fetchone()
        if not a:
            raise HTTPException(404, "Alert not found")
        assert_assigned(c, user, a["patient_id"], request)
        c.execute("UPDATE alerts SET status='acknowledged', ack_by=?, ack_at=? WHERE id=? AND status='open'",
                  (user["username"], db.now_ms(), alert_id))
        db.audit(c, user["username"], user["role"], "ACK_ALERT", a["patient_id"], f"alert {alert_id}")
        return _row_alert(c.execute("SELECT * FROM alerts WHERE id=?", (alert_id,)).fetchone())


# --------------------------------------------------------------------------- #
# Per-patient thresholds (requirement 10)
# --------------------------------------------------------------------------- #
class ThresholdUpdate(BaseModel):
    thresholds: Dict[str, Dict[str, Optional[float]]]
    reason: str = Field(min_length=10, max_length=500)


def _threshold_view(c, patient_id: str) -> dict:
    return {"effective": service.get_thresholds(c, patient_id), "defaults": DEFAULT_THRESHOLDS,
            "envelope": THRESHOLD_ENVELOPE, "customised": service.has_custom_thresholds(c, patient_id)}


@api.get("/patients/{patient_id}/thresholds")
def get_thr(patient_id: str, request: Request, user: dict = Depends(require("clinician", "admin"))):
    with db.session() as c:
        if user["role"] == "clinician":
            assert_assigned(c, user, patient_id, request)
        elif not c.execute("SELECT 1 FROM patients WHERE patient_id=?", (patient_id,)).fetchone():
            raise HTTPException(404, "Patient not found")
        return _threshold_view(c, patient_id)


@api.put("/patients/{patient_id}/thresholds")
def set_thr(patient_id: str, body: ThresholdUpdate, request: Request,
            user: dict = Depends(require("clinician", "admin"))):
    with db.session() as c:
        if user["role"] == "clinician":
            assert_assigned(c, user, patient_id, request)
        elif not c.execute("SELECT 1 FROM patients WHERE patient_id=?", (patient_id,)).fetchone():
            raise HTTPException(404, "Patient not found")
        current = service.get_thresholds(c, patient_id)
        problems: List[str] = []
        for vital, t in body.thresholds.items():
            if set(t) - set(THRESHOLD_FIELDS):
                problems.append(f"{vital}: unknown field(s) {sorted(set(t) - set(THRESHOLD_FIELDS))}")
                continue
            merged = {**current.get(vital, {}), **t} if vital in current else t
            problems += validate_thresholds(vital, {f: merged.get(f) for f in THRESHOLD_FIELDS})
        if problems:
            raise HTTPException(422, {"message": "Thresholds rejected by clinical safety envelope", "problems": problems})
        for vital, t in body.thresholds.items():
            merged = {**current[vital], **t}
            c.execute("INSERT OR REPLACE INTO thresholds(patient_id,vital,crit_low,warn_low,warn_high,crit_high,"
                      "updated_by,updated_at,reason) VALUES(?,?,?,?,?,?,?,?,?)",
                      (patient_id, vital, *[merged.get(f) for f in THRESHOLD_FIELDS], user["username"],
                       db.now_ms(), body.reason))
        db.audit(c, user["username"], user["role"], "THRESHOLDS_CHANGED", patient_id,
                 {"before": {v: current[v] for v in body.thresholds}, "after": body.thresholds, "reason": body.reason})
        return _threshold_view(c, patient_id)


@api.delete("/patients/{patient_id}/thresholds/{vital}")
def reset_thr(patient_id: str, vital: str, request: Request, user: dict = Depends(require("clinician", "admin"))):
    with db.session() as c:
        if user["role"] == "clinician":
            assert_assigned(c, user, patient_id, request)
        c.execute("DELETE FROM thresholds WHERE patient_id=? AND vital=?", (patient_id, vital))
        db.audit(c, user["username"], user["role"], "THRESHOLD_RESET", patient_id, vital)
        return _threshold_view(c, patient_id)


# --------------------------------------------------------------------------- #
# Patient-facing view: ONLY the logged-in patient's own data
# --------------------------------------------------------------------------- #
@api.get("/me/patient")
def my_patient(user: dict = Depends(require("patient"))):
    pid = user["patient_id"]
    with db.session() as c:
        rows = c.execute("SELECT * FROM readings WHERE patient_id=? ORDER BY ts DESC LIMIT 288", (pid,)).fetchall()
        db.audit(c, user["username"], user["role"], "PATIENT_VIEW_OWN", pid)
        rd = [_row_reading(r) for r in reversed(rows)]
        for r in rd:   # patients see plain-language state, not model internals
            r.pop("proba", None); r.pop("ml_class", None); r.pop("rule_class", None); r.pop("reasons", None)
        latest = rd[-1] if rd else None
        msg = {"Normal": "Your readings look as expected.", "Warning": "Some readings are outside your usual range. "
               "Your care team can see this.", "Critical": "Your care team has been alerted. If you feel unwell, "
               "call 999 or your clinic.", "Insufficient data": "We are not receiving enough data from your sensors."}
        return {"patient_id": pid, "latest": latest, "message": msg.get(latest["status"], "") if latest else "No data yet",
                "readings": rd}


# --------------------------------------------------------------------------- #
# Admin
# --------------------------------------------------------------------------- #
class NewUser(BaseModel):
    username: str = Field(pattern=r"^[a-z0-9._\-]{3,32}$")
    password: str
    role: str = Field(pattern="^(clinician|admin|patient)$")
    display_name: Optional[str] = None
    patient_id: Optional[str] = None


@api.post("/admin/users", status_code=201)
def create_user(body: NewUser, user: dict = Depends(require("admin"))):
    probs = security.password_problems(body.password)
    if probs:
        raise HTTPException(422, {"message": "Weak password", "problems": probs})
    if body.role == "patient" and not body.patient_id:
        raise HTTPException(422, "patient accounts need a patient_id")
    with db.session() as c:
        if c.execute("SELECT 1 FROM users WHERE username=?", (body.username,)).fetchone():
            raise HTTPException(409, "Username already exists")
        c.execute("INSERT INTO users(username,pw_hash,role,display_name,patient_id) VALUES(?,?,?,?,?)",
                  (body.username, security.hash_password(body.password), body.role, body.display_name, body.patient_id))
        db.audit(c, user["username"], "admin", "USER_CREATED", body.patient_id, f"{body.username} ({body.role})")
    return {"username": body.username, "role": body.role}


@api.get("/admin/users")
def list_users(user: dict = Depends(require("admin"))):
    with db.session() as c:
        return [{k: r[k] for k in ("id", "username", "role", "display_name", "patient_id", "active")}
                for r in c.execute("SELECT * FROM users ORDER BY role, username")]


class AssignIn(BaseModel):
    patient_id: str
    clinician: str
    is_primary: bool = True


@api.post("/admin/assignments", status_code=201)
def assign(body: AssignIn, user: dict = Depends(require("admin"))):
    with db.session() as c:
        cl = c.execute("SELECT id FROM users WHERE username=? AND role='clinician'", (body.clinician,)).fetchone()
        if not cl or not c.execute("SELECT 1 FROM patients WHERE patient_id=?", (body.patient_id,)).fetchone():
            raise HTTPException(404, "Unknown clinician or patient")
        c.execute("INSERT OR REPLACE INTO assignments(patient_id,clinician_id,is_primary) VALUES(?,?,?)",
                  (body.patient_id, cl["id"], int(body.is_primary)))
        db.audit(c, user["username"], "admin", "ASSIGNMENT_ADDED", body.patient_id, body.clinician)
    return {"ok": True}


@api.delete("/admin/assignments/{patient_id}/{clinician}")
def unassign(patient_id: str, clinician: str, user: dict = Depends(require("admin"))):
    with db.session() as c:
        c.execute("DELETE FROM assignments WHERE patient_id=? AND clinician_id=(SELECT id FROM users WHERE username=?)",
                  (patient_id, clinician))
        db.audit(c, user["username"], "admin", "ASSIGNMENT_REMOVED", patient_id, clinician)
    return {"ok": True}


@api.get("/admin/audit")
def audit_log(limit: int = 200, action: Optional[str] = None, user: dict = Depends(require("admin"))):
    with db.session() as c:
        q, a = "SELECT * FROM audit_log ", []
        if action:
            q += "WHERE action=? "; a.append(action)
        q += "ORDER BY id DESC LIMIT ?"; a.append(min(limit, 1000))
        return [{**dict(r), "ts": db.to_iso(r["ts"])} for r in c.execute(q, a)]


@api.get("/admin/overview")
def overview(user: dict = Depends(require("admin"))):
    with db.session() as c:
        unassigned = [r["patient_id"] for r in c.execute(
            "SELECT patient_id FROM patients WHERE patient_id NOT IN (SELECT patient_id FROM assignments)")]
        return {"patients": c.execute("SELECT COUNT(*) n FROM patients").fetchone()["n"],
                "readings": c.execute("SELECT COUNT(*) n FROM readings").fetchone()["n"],
                "open_critical_alerts": c.execute("SELECT COUNT(*) n FROM alerts WHERE status='open' AND kind='CRITICAL'").fetchone()["n"],
                "unassigned_patients": unassigned, "retention_days": RETENTION_DAYS,
                "model": {"name": predictor.name, "version": predictor.version, "available": predictor.available}}


@api.post("/admin/purge")
def purge(days: int = RETENTION_DAYS, user: dict = Depends(require("admin"))):
    with db.session() as c:
        res = service.purge_older_than(c, days)
        db.audit(c, user["username"], "admin", "RETENTION_PURGE", detail={"days": days, **res})
    return res


@api.get("/admin/patients/{patient_id}/export")
def export_patient(patient_id: str, user: dict = Depends(require("admin"))):
    """Subject-access support (UK GDPR Art. 15): full export of one patient's stored data."""
    with db.session() as c:
        p = c.execute("SELECT * FROM patients WHERE patient_id=?", (patient_id,)).fetchone()
        if not p:
            raise HTTPException(404, "Patient not found")
        db.audit(c, user["username"], "admin", "DATA_EXPORT", patient_id)
        return {"patient": dict(p),
                "readings": [_row_reading(r) for r in c.execute("SELECT * FROM readings WHERE patient_id=? ORDER BY ts", (patient_id,))],
                "alerts": [_row_alert(r) for r in c.execute("SELECT * FROM alerts WHERE patient_id=? ORDER BY ts", (patient_id,))]}


@api.delete("/admin/patients/{patient_id}")
def erase_patient(patient_id: str, user: dict = Depends(require("admin"))):
    """Right to erasure (UK GDPR Art. 17) - removes all data held for the patient."""
    with db.session() as c:
        if not c.execute("SELECT 1 FROM patients WHERE patient_id=?", (patient_id,)).fetchone():
            raise HTTPException(404, "Patient not found")
        c.execute("DELETE FROM users WHERE patient_id=? AND role='patient'", (patient_id,))
        c.execute("DELETE FROM patients WHERE patient_id=?", (patient_id,))   # cascades to all clinical tables
        db.audit(c, user["username"], "admin", "PATIENT_ERASED", patient_id)
    return {"erased": patient_id}


# --------------------------------------------------------------------------- #
@api.get("/model/info")
def model_info(user: dict = Depends(current_user)):
    return {"name": predictor.name, "version": predictor.version, "available": predictor.available,
            "tau_c": predictor.tau_c, "tau_w": predictor.tau_w, "card": predictor.card}


@api.get("/health")
def health():
    return {"status": "ok", "model_available": predictor.available, "model_version": predictor.version}


app.include_router(api)

_static = ROOT / "dashboard" / "static"
if _static.exists():
    app.mount("/", StaticFiles(directory=str(_static), html=True), name="dashboard")
