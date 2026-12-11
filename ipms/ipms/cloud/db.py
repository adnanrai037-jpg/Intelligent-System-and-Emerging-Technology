"""SQLite persistence layer (prototype).

Production note: swap for PostgreSQL/TimescaleDB with encryption at rest; the
service layer only uses plain SQL so the change is mechanical.
Only pseudonymous patient IDs (e.g. P-0001) are stored - no names, NHS numbers,
addresses or contact details exist anywhere in the schema (data minimisation).
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

ROOT = Path(__file__).resolve().parents[2]


def db_path() -> str:
    return os.environ.get("IPMS_DB", str(ROOT / "data" / "ipms.db"))


SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT UNIQUE NOT NULL,
  pw_hash TEXT NOT NULL,
  role TEXT NOT NULL CHECK(role IN ('clinician','admin','patient')),
  display_name TEXT,
  patient_id TEXT,
  failed_attempts INTEGER NOT NULL DEFAULT 0,
  locked_until INTEGER NOT NULL DEFAULT 0,
  active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS patients(
  patient_id TEXT PRIMARY KEY,
  age INTEGER NOT NULL,
  conditions TEXT NOT NULL,
  prior_admissions INTEGER NOT NULL DEFAULT 0,
  risk INTEGER NOT NULL,
  diabetic INTEGER NOT NULL DEFAULT 0,
  created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS assignments(
  patient_id TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
  clinician_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  is_primary INTEGER NOT NULL DEFAULT 1,
  PRIMARY KEY(patient_id, clinician_id)
);
CREATE TABLE IF NOT EXISTS devices(
  device_id TEXT PRIMARY KEY,
  key_hash TEXT NOT NULL,
  enabled INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS thresholds(
  patient_id TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
  vital TEXT NOT NULL,
  crit_low REAL, warn_low REAL, warn_high REAL, crit_high REAL,
  updated_by TEXT, updated_at INTEGER, reason TEXT,
  PRIMARY KEY(patient_id, vital)
);
CREATE TABLE IF NOT EXISTS readings(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  patient_id TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
  ts INTEGER NOT NULL,                 -- measurement time, epoch ms UTC
  received_at INTEGER NOT NULL,        -- server receipt time, epoch ms UTC
  hr REAL, spo2 REAL, sbp REAL, dbp REAL, temp REAL, glucose REAL,
  flags TEXT NOT NULL DEFAULT '{}',    -- per-vital data-quality flags
  status TEXT NOT NULL,                -- Normal | Warning | Critical | Insufficient data
  ml_class INTEGER, rule_class INTEGER,
  proba TEXT,
  reasons TEXT NOT NULL DEFAULT '[]',
  model_version TEXT,
  late INTEGER NOT NULL DEFAULT 0,
  UNIQUE(patient_id, ts)
);
CREATE INDEX IF NOT EXISTS idx_readings_pt ON readings(patient_id, ts);
CREATE TABLE IF NOT EXISTS alerts(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  patient_id TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
  ts INTEGER NOT NULL,                 -- time of the triggering measurement
  created_at INTEGER NOT NULL,
  kind TEXT NOT NULL,                  -- CRITICAL | WARNING | SENSOR_FAULT | SIGNAL_LOST
  severity TEXT NOT NULL,              -- critical | warning | info
  message TEXT NOT NULL,
  vitals TEXT NOT NULL DEFAULT '{}',
  reasons TEXT NOT NULL DEFAULT '[]',
  reading_id INTEGER,
  status TEXT NOT NULL DEFAULT 'open', -- open | acknowledged | resolved
  ack_by TEXT, ack_at INTEGER,
  repeat_count INTEGER NOT NULL DEFAULT 1,
  last_ts INTEGER,
  delayed INTEGER NOT NULL DEFAULT 0,
  notified_clinician TEXT
);
CREATE INDEX IF NOT EXISTS idx_alerts_pt ON alerts(patient_id, ts);
CREATE TABLE IF NOT EXISTS notifications(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  alert_id INTEGER NOT NULL REFERENCES alerts(id) ON DELETE CASCADE,
  clinician_id INTEGER,
  channel TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  delivered_at INTEGER
);
CREATE TABLE IF NOT EXISTS quality_state(
  patient_id TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
  vital TEXT NOT NULL,
  last_value REAL, last_ts INTEGER,
  pending_value REAL, pending_ts INTEGER,
  PRIMARY KEY(patient_id, vital)
);
CREATE TABLE IF NOT EXISTS audit_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts INTEGER NOT NULL,
  actor TEXT, role TEXT, action TEXT NOT NULL,
  patient_id TEXT, detail TEXT, ip TEXT
);
"""


def now_ms() -> int:
    return int(time.time() * 1000)


def to_ms(dt: datetime) -> int:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def to_iso(ms: Optional[int]) -> Optional[str]:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def connect() -> sqlite3.Connection:
    p = db_path()
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(p, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


@contextmanager
def session() -> Iterator[sqlite3.Connection]:
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with session() as c:
        c.executescript(SCHEMA)


def audit(conn: sqlite3.Connection, actor: Optional[str], role: Optional[str], action: str,
          patient_id: Optional[str] = None, detail: Any = "", ip: Optional[str] = None) -> None:
    if not isinstance(detail, str):
        detail = json.dumps(detail, default=str)
    conn.execute("INSERT INTO audit_log(ts,actor,role,action,patient_id,detail,ip) VALUES(?,?,?,?,?,?,?)",
                 (now_ms(), actor, role, action, patient_id, detail[:2000], ip))
