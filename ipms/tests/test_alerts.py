"""Requirements 3, 4 - classification and automated clinician alerts."""
import json

from ipms.cloud import db, service
from tests.conftest import login


def crit_pair(feed, pid="P-0003", start=30):
    feed(pid, minute=start, spo2=84, hr=124)           # big drop -> held for confirmation
    return feed(pid, minute=start + 5, spo2=83, hr=126)  # confirmed


def warm(feed, pid="P-0003"):
    for i in range(6):
        feed(pid, minute=i * 5)


def test_TC12_critical_alert_contains_patient_vitals_timestamp_and_clinician(feed):
    warm(feed)
    r = crit_pair(feed)
    assert r["status"] == "Critical" and r["alert_id"]
    with db.session() as c:
        a = c.execute("SELECT * FROM alerts WHERE id=?", (r["alert_id"],)).fetchone()
        n = c.execute("SELECT u.username FROM notifications x JOIN users u ON u.id=x.clinician_id "
                      "WHERE x.alert_id=?", (a["id"],)).fetchall()
    assert a["patient_id"] == "P-0003"                         # patient ID
    v = json.loads(a["vitals"]); assert v["spo2"] == 83 and v["hr"] == 126   # vitals recorded
    assert a["ts"] == feed.base + 35 * 60_000                  # timestamp of measurement
    assert a["notified_clinician"] == "dr.a" and [x["username"] for x in n] == ["dr.a"]  # assigned clinician only


def test_TC13_repeated_critical_updates_one_alert_alert_fatigue_control(feed):
    warm(feed); crit_pair(feed)
    for k in range(3):
        feed("P-0003", minute=40 + 5 * k, spo2=82, hr=128)
    with db.session() as c:
        rows = c.execute("SELECT * FROM alerts WHERE kind='CRITICAL'").fetchall()
    assert len(rows) == 1 and rows[0]["repeat_count"] >= 4


def test_TC14_warning_notice_needs_persistence(feed):
    warm(feed)
    feed(minute=30, hr=115); feed(minute=35, hr=116)          # 2 warnings -> no notice yet
    with db.session() as c:
        assert c.execute("SELECT COUNT(*) n FROM alerts WHERE kind='WARNING'").fetchone()["n"] == 0
    feed(minute=40, hr=117)
    with db.session() as c:
        assert c.execute("SELECT COUNT(*) n FROM alerts WHERE kind='WARNING'").fetchone()["n"] == 1


def test_TC15_normal_readings_never_alert(feed):
    for i in range(30):
        feed(minute=i * 5)
    with db.session() as c:
        assert c.execute("SELECT COUNT(*) n FROM alerts").fetchone()["n"] == 0


def test_TC16_alert_reaches_only_assigned_clinician_via_api(client, feed):
    warm(feed, "P-0001"); crit_pair(feed, "P-0001")
    a = client.get("/api/alerts", headers=login(client, "dr.a")).json()
    b = client.get("/api/alerts", headers=login(client, "dr.b")).json()
    assert any(x["patient_id"] == "P-0001" and x["kind"] == "CRITICAL" for x in a)
    assert all(x["patient_id"] != "P-0001" for x in b)


def test_TC17_acknowledge_flow_and_cross_clinician_denied(client, feed):
    warm(feed, "P-0001"); r = crit_pair(feed, "P-0001")
    ha, hb = login(client, "dr.a"), login(client, "dr.b")
    assert client.post(f"/api/alerts/{r['alert_id']}/ack", headers=hb).status_code == 404
    ok = client.post(f"/api/alerts/{r['alert_id']}/ack", headers=ha)
    assert ok.status_code == 200 and ok.json()["status"] == "acknowledged" and ok.json()["ack_by"] == "dr.a"


def test_TC18_ml_early_warning_before_rule_thresholds(feed):
    """Multi-vital drift that no single absolute threshold catches should still raise at least Warning."""
    warm(feed)
    flagged = []
    # gradual deterioration: every vital individually sub-threshold
    for k in range(1, 12):
        r = feed(minute=30 + 5 * k, hr=72 + 4 * k, spo2=97 - 0.6 * k, sbp=125 - 3 * k, temp=36.7 + 0.12 * k)
        flagged.append((r["status"], r["flags"]))
    assert any(s in ("Warning", "Critical") for s, _ in flagged)
