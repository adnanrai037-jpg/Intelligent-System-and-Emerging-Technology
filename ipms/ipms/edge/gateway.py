"""Edge gateway: the on-site/home hub between the sensors and the cloud.

Why an edge tier (justified in the report):
  * RESILIENCE  - store-and-forward spool: readings survive network outages and are replayed
                  in order (idempotent on the cloud side, so retries never duplicate).
  * SAFETY      - cheap local plausibility checks and an *offline* emergency alarm that works
                  even when the cloud is unreachable.
  * PRIVACY     - only pseudonymous IDs + vitals leave the premises (data minimisation).
  * BANDWIDTH/ENERGY - batching: one TLS request for many readings instead of one per reading.
Heavy work (ML inference, storage, access control, dashboards) stays in the cloud tier where
the model can be versioned, audited and updated centrally.
"""
from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

from ..common import DEFAULT_THRESHOLDS, PLAUSIBLE_RANGE, VITALS, rule_status

SendFn = Callable[[List[dict]], None]   # raises on failure


class EdgeGateway:
    def __init__(self, send_fn: SendFn, spool_path: str = ":memory:", batch_size: int = 100,
                 on_local_alarm: Optional[Callable[[dict, List[str]], None]] = None):
        self.send_fn = send_fn
        self.batch_size = batch_size
        self.on_local_alarm = on_local_alarm
        self._lock = threading.Lock()
        self.db = sqlite3.connect(spool_path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS spool(id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "patient_id TEXT, ts TEXT, payload TEXT, UNIQUE(patient_id, ts))")
        self.db.commit()
        self.online = True
        self.stats = {"accepted": 0, "dropped_duplicate": 0, "sent": 0, "send_failures": 0,
                      "local_alarms": 0, "sanitised_values": 0}
        self._backoff = 0.0
        self._next_try = 0.0

    # ------------------------------------------------------------------ ingest from sensors
    def submit(self, patient_id: str, ts: datetime, values: Dict[str, Optional[float]]) -> None:
        """Accept one reading from a sensor. Never raises on bad sensor data."""
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        clean: Dict[str, Optional[float]] = {}
        for v in VITALS:
            x = values.get(v)
            if x is None or (isinstance(x, float) and math.isnan(x)):
                clean[v] = None
                continue
            lo, hi = PLAUSIBLE_RANGE[v]
            if not (lo <= float(x) <= hi):
                clean[v] = None          # physiologically impossible -> sensor fault, not a measurement
                self.stats["sanitised_values"] += 1
            else:
                clean[v] = round(float(x), 2)
        payload = {"patient_id": patient_id, "timestamp": ts.isoformat(), **clean}
        with self._lock:
            try:
                self.db.execute("INSERT INTO spool(patient_id, ts, payload) VALUES(?,?,?)",
                                (patient_id, payload["timestamp"], json.dumps(payload)))
                self.db.commit()
                self.stats["accepted"] += 1
            except sqlite3.IntegrityError:
                self.stats["dropped_duplicate"] += 1
                return
        # offline-capable safety net: obvious emergencies alarm locally even without the cloud
        if not self.online:
            level, reasons = rule_status({k: v for k, v in clean.items()})
            if level == 2 and self.on_local_alarm:
                self.stats["local_alarms"] += 1
                self.on_local_alarm(payload, reasons)

    # ------------------------------------------------------------------ forward to cloud
    def pending(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM spool").fetchone()[0]

    def flush(self, force: bool = False) -> int:
        """Try to deliver the spool (oldest first). Returns number of readings delivered."""
        if not force and time.time() < self._next_try:
            return 0
        delivered = 0
        while True:
            with self._lock:
                rows = self.db.execute("SELECT id, payload FROM spool ORDER BY id LIMIT ?", (self.batch_size,)).fetchall()
            if not rows:
                break
            batch = [json.loads(p) for _, p in rows]
            try:
                self.send_fn(batch)
            except Exception:
                self.stats["send_failures"] += 1
                self.online = False
                self._backoff = min(max(self._backoff * 2, 1.0), 30.0)   # exponential back-off, capped
                self._next_try = time.time() + self._backoff
                break
            with self._lock:
                self.db.executemany("DELETE FROM spool WHERE id=?", [(i,) for i, _ in rows])
                self.db.commit()
            delivered += len(rows)
            self.stats["sent"] += len(rows)
            self.online, self._backoff = True, 0.0
        return delivered


def http_sender(api_url: str, device_id: str, device_key: str, timeout: float = 8.0) -> SendFn:
    import requests

    def send(batch: List[dict]) -> None:
        r = requests.post(f"{api_url.rstrip('/')}/api/ingest", json={"readings": batch}, timeout=timeout,
                          headers={"X-Device-Id": device_id, "X-Device-Key": device_key})
        r.raise_for_status()
    return send
