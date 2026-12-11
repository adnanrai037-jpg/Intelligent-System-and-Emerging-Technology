"""Requirement 9 - missing, delayed, duplicate and anomalous data handled without false/missing alerts."""
import json

from ipms.cloud import db, service


def alerts(kind=None, pid="P-0003"):
    with db.session() as c:
        q = "SELECT * FROM alerts WHERE patient_id=?" + (" AND kind=?" if kind else "")
        return c.execute(q, (pid, kind) if kind else (pid,)).fetchall()


def warm_up(feed, n=6, pid="P-0003"):
    for i in range(n):
        feed(pid, minute=i * 5)


def test_TC01_implausible_value_is_sensor_fault_not_clinical(feed):
    warm_up(feed)
    r = feed(minute=30, hr=400)            # impossible heart rate
    assert r["flags"]["hr"] == "invalid"
    assert not alerts("CRITICAL")


def test_TC02_all_sensors_missing_is_insufficient_data_never_normal(feed):
    r = feed(minute=0, hr=None, spo2=None, sbp=None, dbp=None, temp=None)
    assert r["status"] == "Insufficient data"
    assert not alerts("CRITICAL")


def test_TC03_single_artefact_spike_does_not_raise_critical_alert(feed):
    warm_up(feed)
    r = feed(minute=30, hr=165)            # +93 bpm in 5 min: not physiological
    assert r["flags"]["hr"] == "suspect"
    assert r["status"] == "Warning"        # shown as UNCONFIRMED, not silently dropped
    assert not alerts("CRITICAL")
    r2 = feed(minute=35, hr=72)            # back to normal -> artefact confirmed
    assert r2["status"] == "Normal"
    assert not alerts("CRITICAL")


def test_TC04_sustained_shift_is_confirmed_and_alerts(feed):
    warm_up(feed)
    r1 = feed(minute=30, hr=165)
    assert r1["flags"]["hr"] == "suspect" and not alerts("CRITICAL")
    r2 = feed(minute=35, hr=168)           # second reading agrees -> real event
    assert r2["flags"]["hr"] == "confirmed"
    assert r2["status"] == "Critical"
    assert len(alerts("CRITICAL")) == 1


def test_TC05_duplicate_reading_is_idempotent(feed):
    a = feed(minute=0)
    b = feed(minute=0)
    assert a["result"] == "stored" and b["result"] == "duplicate"
    with db.session() as c:
        assert c.execute("SELECT COUNT(*) n FROM readings").fetchone()["n"] == 1


def test_TC06_delayed_critical_still_alerts_and_is_flagged(feed):
    warm_up(feed)
    feed(minute=30, spo2=84, hr=120, received_lag_s=900)  # confirm-free: first big drop is suspect...
    r = feed(minute=35, spo2=83, hr=122, received_lag_s=900)   # ...second confirms, delivered 15 min late
    assert r["status"] == "Critical" and r["late"] is True
    a = alerts("CRITICAL")
    assert len(a) == 1 and a[0]["delayed"] == 1


def test_TC07_out_of_order_reading_is_stored_without_breaking_state(feed):
    feed(minute=10); feed(minute=20)
    r = feed(minute=15)                    # arrives after minute 20
    assert r["result"] == "stored" and r["late"] is True


def test_TC08_sensor_dropout_raises_fault_notice_not_normal(feed):
    warm_up(feed)
    for k in range(service.FAULT_CONSECUTIVE):
        feed(minute=30 + 5 * k, spo2=None)
    faults = alerts("SENSOR_FAULT")
    assert len(faults) == 1 and faults[0]["severity"] == "info"
    assert not alerts("CRITICAL")


def test_TC09_signal_loss_watchdog_and_auto_resolve(feed):
    feed(minute=0)
    with db.session() as c:
        created = service.check_signal_loss(c, 600, now_ms=feed.base + 40 * 60_000)
        assert len(created) >= 1
    assert any(a["kind"] == "SIGNAL_LOST" for a in alerts(None))
    feed(minute=45)                        # data resumes
    assert all(a["status"] == "resolved" for a in alerts("SIGNAL_LOST"))


def test_TC10_glucose_ignored_for_non_diabetic(feed):
    r = feed(minute=0, glucose=500)
    with db.session() as c:
        row = c.execute("SELECT glucose FROM readings WHERE patient_id='P-0003'").fetchone()
    assert row["glucose"] is None


def test_TC11_unknown_patient_rejected(feed):
    assert feed("P-9999", minute=0)["result"] == "rejected"
