"""Shared fixtures: an isolated SYNTHETIC database per test."""
import os
import tempfile

import pytest

os.environ.setdefault("IPMS_SECRET", "test-secret-not-for-production")
os.environ["IPMS_LATE_AFTER_SECONDS"] = "120"


@pytest.fixture()
def dbfile(monkeypatch, tmp_path):
    p = tmp_path / "test.db"
    monkeypatch.setenv("IPMS_DB", str(p))
    from ipms.cloud import db, security
    db.init_db()
    pw = security.hash_password("Correct-Horse-9")
    with db.session() as c:
        c.execute("INSERT INTO users(username,pw_hash,role,display_name) VALUES('admin',?,'admin','Admin')", (pw,))
        c.execute("INSERT INTO users(username,pw_hash,role,display_name) VALUES('dr.a',?,'clinician','Dr A')", (pw,))
        c.execute("INSERT INTO users(username,pw_hash,role,display_name) VALUES('dr.b',?,'clinician','Dr B')", (pw,))
        c.execute("INSERT INTO devices(device_id,key_hash) VALUES('gw1',?)", (security.hash_device_key("devkey"),))
        # P-0001: diabetic, Dr A | P-0002: Dr B | P-0003: non-diabetic, Dr A
        for pid, diab, risk in (("P-0001", 1, 2), ("P-0002", 0, 1), ("P-0003", 0, 0)):
            c.execute("INSERT INTO patients(patient_id,age,conditions,prior_admissions,risk,diabetic,created_at) "
                      "VALUES(?,?,?,?,?,?,?)", (pid, 70, '["hypertension"]', 1, risk, diab, db.now_ms()))
        ids = {r["username"]: r["id"] for r in c.execute("SELECT id,username FROM users")}
        c.execute("INSERT INTO assignments VALUES('P-0001',?,1)", (ids["dr.a"],))
        c.execute("INSERT INTO assignments VALUES('P-0003',?,1)", (ids["dr.a"],))
        c.execute("INSERT INTO assignments VALUES('P-0002',?,1)", (ids["dr.b"],))
        c.execute("INSERT INTO users(username,pw_hash,role,display_name,patient_id) VALUES('patient.1',?,'patient','P1','P-0001')", (pw,))
    return p


@pytest.fixture(scope="session")
def predictor():
    from ipms.cloud.inference import Predictor
    p = Predictor()
    assert p.available, "model missing - run: python -m ipms.ml.train"
    return p


NORMAL = dict(hr=72, spo2=97, sbp=125, dbp=80, temp=36.7, glucose=None)


@pytest.fixture()
def feed(dbfile, predictor):
    """feed(pid, minutes_from_start, **vitals) -> result; keeps a fixed base time."""
    from ipms.cloud import db, service
    base = db.now_ms() - 6 * 3600 * 1000

    def _feed(pid="P-0003", minute=0, received_lag_s=0, **vitals):
        vals = {**NORMAL, **vitals}
        ts = base + minute * 60_000
        with db.session() as c:
            return service.ingest_reading(c, predictor, {"patient_id": pid, "ts": ts, "values": vals,
                                                        "received_at": ts + received_lag_s * 1000})
    _feed.base = base
    return _feed


@pytest.fixture()
def client(dbfile):
    from fastapi.testclient import TestClient
    from ipms.cloud.main import app
    with TestClient(app) as c:
        yield c


def login(client, user, pw="Correct-Horse-9"):
    r = client.post("/api/auth/login", data={"username": user, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}
