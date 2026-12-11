"""Edge tier - store-and-forward, sanitising, offline local alarm."""
from datetime import datetime, timedelta, timezone

from ipms.edge.gateway import EdgeGateway

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
OK = dict(hr=72, spo2=97, sbp=125, dbp=80, temp=36.7)


class Link:
    def __init__(self): self.up, self.got = True, []
    def __call__(self, batch):
        if not self.up: raise ConnectionError("down")
        self.got.extend(batch)


def test_TC36_spool_survives_outage_and_replays_in_order():
    link = Link(); gw = EdgeGateway(link)
    link.up = False
    for i in range(5):
        gw.submit("P-1", T0 + timedelta(minutes=5 * i), OK)
        gw.flush(force=True)
    assert gw.pending() == 5 and not link.got and gw.online is False
    link.up = True
    assert gw.flush(force=True) == 5 and gw.pending() == 0
    assert [r["timestamp"] for r in link.got] == sorted(r["timestamp"] for r in link.got)


def test_TC37_duplicates_dropped_at_edge():
    gw = EdgeGateway(Link())
    gw.submit("P-1", T0, OK); gw.submit("P-1", T0, OK)
    assert gw.pending() == 1 and gw.stats["dropped_duplicate"] == 1


def test_TC38_implausible_values_sanitised_before_leaving_premises():
    link = Link(); gw = EdgeGateway(link)
    gw.submit("P-1", T0, {**OK, "hr": 999, "spo2": float("nan")}); gw.flush(force=True)
    assert link.got[0]["hr"] is None and link.got[0]["spo2"] is None and link.got[0]["sbp"] == 125


def test_TC39_local_alarm_when_cloud_unreachable():
    alarms = []; link = Link(); link.up = False
    gw = EdgeGateway(link, on_local_alarm=lambda p, r: alarms.append((p["patient_id"], r)))
    gw.submit("P-1", T0, OK); gw.flush(force=True)                     # discovers outage
    gw.submit("P-1", T0 + timedelta(minutes=5), {**OK, "spo2": 82})   # emergency while offline
    assert alarms and alarms[0][0] == "P-1"
