"""IoT-style sensor feed simulator + scripted demo scenario.

Streams synthetic vitals for the demo patients through an EdgeGateway to the cloud API.
Each tick represents one 5-minute sampling interval, compressed to --tick seconds of
real time so deterioration, dropouts and outages can be demonstrated live.

    python -m ipms.edge.simulate --api http://localhost:8000 --patients 12 --tick 3 --scenario demo
"""
from __future__ import annotations

import argparse
import os
import time
from datetime import datetime, timezone

import numpy as np

from ..demo_config import DEVICE_ID, DEVICE_KEY, demo_profiles
from ..simulator import PatientSim
from .gateway import EdgeGateway, http_sender

# tick -> list of scripted events (patient index, ...). Mirrors the presentation storyline.
DEMO_SCRIPT = {
    8:  [("episode", 2, "hypoxia", 8, 12, 8, 1.15)],                 # P-0003: gradual hypoxia -> Critical alert
    14: [("dropout", 6, "spo2", 8)],                                  # P-0007: SpO2 sensor dies -> sensor-fault notice, NOT "normal"
    20: [("spike", 5, "hr", 95)],                                     # P-0006: single motion artefact -> suppressed, no alert
    26: [("outage_start",), ("episode", 3, "infection", 3, 10, 6, 1.2)],  # network down; P-0004 deteriorates meanwhile
    38: [("outage_end",)],                                            # spool replays -> delayed Critical alert still raised
    44: [("silence", 8, 20)],                                         # P-0009 goes silent -> "signal lost" notice
    50: [("episode", 7, "hypertensive_crisis", 6, 10, 8, 1.2)],      # P-0008: BP crisis
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default=os.environ.get("IPMS_API", "http://localhost:8000"))
    ap.add_argument("--patients", type=int, default=12)
    ap.add_argument("--tick", type=float, default=3.0, help="real seconds per 5-minute sampling interval")
    ap.add_argument("--ticks", type=int, default=0, help="stop after N ticks (0 = run until Ctrl-C)")
    ap.add_argument("--scenario", choices=["demo", "random"], default="random")
    ap.add_argument("--faults", action="store_true", help="also inject random dropouts/artefacts")
    ap.add_argument("--spool", default=os.environ.get("IPMS_SPOOL", "data/edge_spool.db"))
    a = ap.parse_args()

    profiles = demo_profiles(a.patients)
    rng = np.random.default_rng(7)
    sims = [PatientSim(p, np.random.default_rng(rng.integers(1 << 31)), inject_faults=a.faults,
                       random_episodes=(a.scenario == "random")) for p in profiles]

    def alarm(payload, reasons):
        print(f"  [EDGE LOCAL ALARM - cloud unreachable] {payload['patient_id']}: {'; '.join(reasons)}")

    os.makedirs(os.path.dirname(a.spool) or ".", exist_ok=True)
    gw = EdgeGateway(http_sender(a.api, DEVICE_ID, DEVICE_KEY), spool_path=a.spool, on_local_alarm=alarm)

    forced_outage = False
    dropout_left = {}      # (idx, vital) -> ticks
    silent_left = {}       # idx -> ticks
    spike_next = {}        # idx -> (vital, delta)
    tick = 0
    print(f"Streaming {len(profiles)} synthetic patients to {a.api} (tick={a.tick}s, scenario={a.scenario}). Ctrl-C to stop.")
    try:
        while a.ticks == 0 or tick < a.ticks:
            t0 = time.time()
            if a.scenario == "demo":
                for ev in DEMO_SCRIPT.get(tick, []):
                    if ev[0] == "episode":
                        _, i, kind, rise, plat, fall, peak = ev
                        sims[i].schedule(kind, sims[i].t, rise, plat, fall, peak)
                        print(f"[t={tick}] scripted {kind} for {profiles[i].patient_id}")
                    elif ev[0] == "dropout":
                        dropout_left[(ev[1], ev[2])] = ev[3]; print(f"[t={tick}] {ev[2]} sensor dropout on {profiles[ev[1]].patient_id}")
                    elif ev[0] == "spike":
                        spike_next[ev[1]] = (ev[2], ev[3]); print(f"[t={tick}] motion artefact on {profiles[ev[1]].patient_id}")
                    elif ev[0] == "silence":
                        silent_left[ev[1]] = ev[2]; print(f"[t={tick}] {profiles[ev[1]].patient_id} stops reporting")
                    elif ev[0] == "outage_start":
                        forced_outage = True; print(f"[t={tick}] *** network outage ***")
                    elif ev[0] == "outage_end":
                        forced_outage = False; print(f"[t={tick}] *** network restored - replaying spool ***")
            now = datetime.now(timezone.utc)
            for i, sim in enumerate(sims):
                rec = sim.step(now)
                vals = {v: (None if rec[v] != rec[v] else rec[v]) for v in ("hr", "spo2", "sbp", "dbp", "temp", "glucose")}
                for (j, v), n in list(dropout_left.items()):
                    if j == i and n > 0:
                        vals[v] = None; dropout_left[(j, v)] = n - 1
                if i in spike_next:
                    v, d = spike_next.pop(i); vals[v] = (vals[v] or 70) + d
                if silent_left.get(i, 0) > 0:
                    silent_left[i] -= 1
                    continue
                gw.submit(profiles[i].patient_id, now, vals)
            if forced_outage:
                gw.online = False                      # sensors keep sampling; cloud link is down
                gw._next_try = time.time() + 1e9
            else:
                gw._next_try = 0
                n = gw.flush(force=True)
            tick += 1
            if tick % 10 == 0:
                print(f"[t={tick}] spool={gw.pending()} stats={gw.stats}")
            time.sleep(max(0.0, a.tick - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    gw.flush(force=True)
    print("stopped. final stats:", gw.stats)


if __name__ == "__main__":
    main()
