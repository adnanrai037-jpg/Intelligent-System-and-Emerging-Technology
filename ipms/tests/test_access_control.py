"""Requirement 5 - secure, access-controlled data. Requirement 7 - privacy."""
from ipms.cloud import db
from tests.conftest import login, NORMAL


def _seed_readings(feed):
    for pid in ("P-0001", "P-0002", "P-0003"):
        for i in range(3):
            feed(pid, minute=i * 5)


def test_TC19_unauthenticated_requests_rejected(client):
    for path in ("/api/patients", "/api/alerts", "/api/patients/P-0001/readings", "/api/me/patient"):
        assert client.get(path).status_code == 401


def test_TC20_clinician_sees_only_assigned_patients(client, feed):
    _seed_readings(feed)
    a = client.get("/api/patients", headers=login(client, "dr.a")).json()
    b = client.get("/api/patients", headers=login(client, "dr.b")).json()
    assert {p["patient_id"] for p in a} == {"P-0001", "P-0003"}
    assert {p["patient_id"] for p in b} == {"P-0002"}


def test_TC21_clinician_cannot_read_unassigned_patient_and_is_audited(client, feed):
    _seed_readings(feed)
    h = login(client, "dr.b")
    for path in ("readings", "summary", "alerts", "thresholds"):
        assert client.get(f"/api/patients/P-0001/{path}", headers=h).status_code == 404
    with db.session() as c:
        n = c.execute("SELECT COUNT(*) n FROM audit_log WHERE action='ACCESS_DENIED' AND actor='dr.b' AND patient_id='P-0001'").fetchone()["n"]
    assert n >= 4


def test_TC22_patient_sees_only_own_data(client, feed):
    _seed_readings(feed)
    h = login(client, "patient.1")
    me = client.get("/api/me/patient", headers=h).json()
    assert me["patient_id"] == "P-0001" and len(me["readings"]) == 3
    assert "proba" not in me["readings"][0] and "reasons" not in me["readings"][0]   # no model internals
    for path in ("/api/patients", "/api/patients/P-0001/readings", "/api/alerts", "/api/admin/users"):
        assert client.get(path, headers=h).status_code == 403


def test_TC23_admin_cannot_view_clinical_data(client, feed):
    _seed_readings(feed)
    h = login(client, "admin")
    assert client.get("/api/patients/P-0001/readings", headers=h).status_code == 403
    listing = client.get("/api/patients", headers=h).json()
    assert listing and all("latest" not in p and "status" not in p for p in listing)   # metadata only


def test_TC24_device_ingest_requires_valid_key(client):
    body = {"readings": [{"patient_id": "P-0001", "timestamp": "2026-01-01T10:00:00Z", **NORMAL}]}
    assert client.post("/api/ingest", json=body).status_code == 422                      # headers missing
    bad = {"X-Device-Id": "gw1", "X-Device-Key": "wrong"}
    assert client.post("/api/ingest", json=body, headers=bad).status_code == 401
    good = {"X-Device-Id": "gw1", "X-Device-Key": "devkey"}
    r = client.post("/api/ingest", json=body, headers=good)
    assert r.status_code == 200 and r.json()["counts"]["stored"] == 1


def test_TC25_account_lockout_after_repeated_failures(client):
    for _ in range(5):
        assert client.post("/api/auth/login", data={"username": "dr.a", "password": "nope"}).status_code == 401
    r = client.post("/api/auth/login", data={"username": "dr.a", "password": "Correct-Horse-9"})
    assert r.status_code == 429


def test_TC26_tampered_or_garbage_token_rejected(client):
    assert client.get("/api/patients", headers={"Authorization": "Bearer abc.def.ghi"}).status_code == 401


def test_TC27_passwords_hashed_and_policy_enforced(client, dbfile):
    with db.session() as c:
        h = c.execute("SELECT pw_hash FROM users WHERE username='dr.a'").fetchone()["pw_hash"]
    assert h.startswith("pbkdf2_sha256$") and "Correct-Horse" not in h
    r = client.post("/api/admin/users", headers=login(client, "admin"),
                    json={"username": "dr.new", "password": "weak", "role": "clinician"})
    assert r.status_code == 422


def test_TC28_security_headers_present(client):
    r = client.get("/api/health")
    assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["X-Frame-Options"] == "DENY"
    assert r.headers["Cache-Control"] == "no-store"


def test_TC29_schema_holds_no_direct_identifiers(dbfile):
    with db.session() as c:
        cols = {r["name"] for t in ("patients", "readings", "alerts") for r in c.execute(f"PRAGMA table_info({t})")}
    banned = {"name", "first_name", "surname", "nhs_number", "address", "postcode", "phone", "email", "dob"}
    assert not (cols & banned)


def test_TC30_erasure_export_and_retention(client, feed):
    _seed_readings(feed)
    h = login(client, "admin")
    exp = client.get("/api/admin/patients/P-0001/export", headers=h).json()
    assert len(exp["readings"]) == 3
    assert client.delete("/api/admin/patients/P-0001", headers=h).status_code == 200
    with db.session() as c:
        assert c.execute("SELECT COUNT(*) n FROM readings WHERE patient_id='P-0001'").fetchone()["n"] == 0
        assert c.execute("SELECT COUNT(*) n FROM users WHERE username='patient.1'").fetchone()["n"] == 0
        assert c.execute("SELECT COUNT(*) n FROM audit_log WHERE action='PATIENT_ERASED'").fetchone()["n"] == 1
    # retention: everything older than 0 days is purged
    assert client.post("/api/admin/purge?days=0", headers=h).json()["readings_deleted"] > 0
