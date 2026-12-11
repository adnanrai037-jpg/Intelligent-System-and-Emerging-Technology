"""Requirement 10 - per-patient thresholds, bounded by a clinical safety envelope and audited."""
from ipms.cloud import db
from tests.conftest import login


def warm(feed, pid="P-0003"):
    for i in range(6):
        feed(pid, minute=i * 5, spo2=92)


def test_TC31_valid_threshold_change_is_saved_and_audited(client):
    h = login(client, "dr.a")
    body = {"thresholds": {"spo2": {"crit_low": 86, "warn_low": 90}}, "reason": "COPD target 88-92 per resp plan"}
    r = client.put("/api/patients/P-0003/thresholds", json=body, headers=h)
    assert r.status_code == 200 and r.json()["effective"]["spo2"]["crit_low"] == 86 and r.json()["customised"]
    with db.session() as c:
        a = c.execute("SELECT * FROM audit_log WHERE action='THRESHOLDS_CHANGED'").fetchone()
    assert a["actor"] == "dr.a" and "COPD" in a["detail"]


def test_TC32_unsafe_thresholds_rejected(client):
    h = login(client, "dr.a")
    cases = [
        {"spo2": {"crit_low": 60}},                       # outside envelope (alarm effectively disabled)
        {"spo2": {"crit_low": None}},                     # required bound removed
        {"hr": {"warn_high": 140, "crit_high": 120}},     # wrong ordering
        {"bogus": {"crit_low": 1}},                       # unknown vital
    ]
    for th in cases:
        r = client.put("/api/patients/P-0003/thresholds", json={"thresholds": th, "reason": "attempted unsafe change"}, headers=h)
        assert r.status_code == 422, th


def test_TC33_reason_is_mandatory(client):
    r = client.put("/api/patients/P-0003/thresholds", json={"thresholds": {"hr": {"warn_high": 105}}, "reason": "x"},
                   headers=login(client, "dr.a"))
    assert r.status_code == 422


def test_TC34_clinician_cannot_change_unassigned_patient(client):
    r = client.put("/api/patients/P-0001/thresholds", json={"thresholds": {"hr": {"warn_high": 105}}, "reason": "not my patient"},
                   headers=login(client, "dr.b"))
    assert r.status_code == 404


def test_TC35_personalised_limits_change_classification(client, feed):
    # default: SpO2 92 is Warning (<94)
    r = feed("P-0003", minute=0, spo2=92)
    assert r["status"] == "Warning"
    client.put("/api/patients/P-0003/thresholds", headers=login(client, "dr.a"),
               json={"thresholds": {"spo2": {"crit_low": 86, "warn_low": 90}}, "reason": "COPD target 88-92"})
    r = feed("P-0003", minute=5, spo2=92)
    assert r["status"] == "Normal"                   # within this patient's target range
    r = feed("P-0003", minute=10, spo2=88)
    assert r["status"] == "Warning"                  # below personal warning limit
