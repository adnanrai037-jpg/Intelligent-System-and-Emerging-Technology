"""Synthetic physiology simulator (no real patient data is used anywhere).

Each simulated patient has a personal baseline, slow diurnal rhythm, correlated
sensor noise and occasional *clinical episodes* (e.g. hypoxia, infection,
hypertensive crisis). The latent episode severity s(t) defines the ground-truth
label:

    s < 0.30  -> Normal
    0.30-0.70 -> Warning   (deterioration under way)
    s >= 0.70 -> Critical  (clinical emergency)

so the machine-learning model must infer the hidden state from *noisy*,
*multi-vital*, *time-varying* observations - it cannot simply threshold one
channel. Sensor faults (dropouts, motion artefacts) are injected on top of the
clean signal and never change the label.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .common import CLASSES, VITALS, risk_category

STEP_MIN = 5  # simulated sampling interval (minutes)

# Effect of an episode at severity s = 1 (added to baseline, scaled by s)
EPISODE_EFFECTS: Dict[str, Dict[str, float]] = {
    "tachyarrhythmia": dict(hr=85, sbp=-15, dbp=-8, spo2=-3),
    "hypertensive_crisis": dict(sbp=75, dbp=40, hr=20),
    "hypoxia": dict(spo2=-11, hr=35, temp=0.4),
    "infection": dict(temp=3.2, hr=50, sbp=-35, spo2=-4),
    "hypotension": dict(hr=-38, sbp=-55, dbp=-30),
    "hyperglycaemia": dict(glucose=260, hr=10, temp=0.2),
    "hypoglycaemia": dict(glucose=-120, hr=25),
}

NOISE_SD = dict(hr=3.0, spo2=0.7, sbp=4.0, dbp=3.0, temp=0.12, glucose=6.0)


@dataclass
class Profile:
    patient_id: str
    age: int
    conditions: List[str]
    prior_admissions: int
    risk: int
    diabetic: bool
    baseline: Dict[str, float]
    episodes_per_day: float


@dataclass
class Episode:
    kind: str
    start: int
    rise: int
    plateau: int
    fall: int
    peak: float

    @property
    def end(self) -> int:
        return self.start + self.rise + self.plateau + self.fall

    def severity(self, t: int) -> float:
        d = t - self.start
        if d < 0 or d >= self.rise + self.plateau + self.fall:
            return 0.0
        if d < self.rise:
            return self.peak * (d + 1) / self.rise
        if d < self.rise + self.plateau:
            return self.peak
        return self.peak * (1 - (d - self.rise - self.plateau + 1) / (self.fall + 1))


def label_from_severity(s: float) -> int:
    return 2 if s >= 0.70 else (1 if s >= 0.30 else 0)


def make_profiles(n: int, rng: np.random.Generator, prefix: str = "P") -> List[Profile]:
    profiles = []
    for i in range(n):
        conds = []
        if rng.random() < 0.55:
            conds.append("hypertension")
        if rng.random() < 0.35:
            conds.append("diabetes")
        if rng.random() < 0.25:
            conds.append("arrhythmia")
        if not conds:
            conds.append(str(rng.choice(["hypertension", "diabetes", "arrhythmia"], p=[0.5, 0.3, 0.2])))
        age = int(np.clip(rng.normal(66, 11), 40, 92))
        prior = int(rng.choice([0, 1, 2, 3], p=[0.45, 0.30, 0.17, 0.08]))
        risk = risk_category(conds, age, prior)
        diabetic = "diabetes" in conds
        base = dict(
            hr=rng.normal(78 if "arrhythmia" in conds else 72, 7),
            spo2=float(np.clip(rng.normal(96.3, 1.0), 93, 99)),
            sbp=rng.normal(140 if "hypertension" in conds else 123, 9),
            dbp=rng.normal(85 if "hypertension" in conds else 78, 6),
            temp=rng.normal(36.7, 0.18),
            glucose=rng.normal(140, 22) if diabetic else float("nan"),
        )
        rate = {0: 0.6, 1: 1.3, 2: 2.3}[risk]
        profiles.append(Profile(f"{prefix}-{i+1:04d}", age, conds, prior, risk, diabetic, base, rate))
    return profiles


def _episode_kind(p: Profile, rng: np.random.Generator) -> str:
    kinds = ["hypoxia", "infection", "hypotension"]
    w = [1.0, 1.0, 0.5]
    if "hypertension" in p.conditions:
        kinds.append("hypertensive_crisis"); w.append(1.8)
    if "arrhythmia" in p.conditions:
        kinds.append("tachyarrhythmia"); w.append(2.0)
    if p.diabetic:
        kinds += ["hyperglycaemia", "hypoglycaemia"]; w += [1.8, 1.4]
    w = np.array(w) / np.sum(w)
    return str(rng.choice(kinds, p=w))


class PatientSim:
    """Stateful generator: call .step() once per sampling interval."""

    def __init__(self, profile: Profile, rng: np.random.Generator, *, inject_faults: bool = True,
                 random_episodes: bool = True):
        self.p = profile
        self.rng = rng
        self.t = 0
        self.faults = inject_faults
        self.random_episodes = random_episodes
        self.episodes: List[Episode] = []
        self._noise = {v: 0.0 for v in VITALS}
        self._dropout_left = {v: 0 for v in VITALS}

    # -- scripted episodes (used by the demo scenario) ------------------------
    def schedule(self, kind: str, start: int, rise: int = 8, plateau: int = 10,
                 fall: int = 8, peak: float = 1.0) -> Episode:
        ep = Episode(kind, start, rise, plateau, fall, peak)
        self.episodes.append(ep)
        return ep

    def _maybe_new_episode(self):
        if not self.random_episodes:
            return
        if any(e.start <= self.t < e.end for e in self.episodes):
            return
        p_start = self.p.episodes_per_day / (24 * 60 / STEP_MIN)
        if self.rng.random() < p_start:
            self.episodes.append(Episode(
                _episode_kind(self.p, self.rng), self.t,
                rise=int(self.rng.integers(10, 26)), plateau=int(self.rng.integers(4, 16)),
                fall=int(self.rng.integers(8, 16)),
                peak=float(self.rng.choice([0.55, 0.85, 1.0, 1.25], p=[0.30, 0.25, 0.25, 0.20]))))

    def step(self, when: Optional[datetime] = None) -> Dict:
        self._maybe_new_episode()
        s_by_kind = {}
        for e in self.episodes:
            s = e.severity(self.t)
            if s > 0:
                s_by_kind[e.kind] = max(s_by_kind.get(e.kind, 0), s)
        severity = max(s_by_kind.values()) if s_by_kind else 0.0

        hour = ((self.t * STEP_MIN) / 60.0) % 24
        diurnal = dict(hr=-4 * np.cos(2 * np.pi * (hour - 4) / 24), sbp=-6 * np.cos(2 * np.pi * (hour - 3) / 24))
        clean, obs = {}, {}
        for v in VITALS:
            base = self.p.baseline[v]
            if np.isnan(base):
                clean[v] = obs[v] = float("nan")
                continue
            self._noise[v] = 0.6 * self._noise[v] + self.rng.normal(0, NOISE_SD[v])
            val = base + diurnal.get(v, 0.0) + self._noise[v]
            for kind, s in s_by_kind.items():
                val += EPISODE_EFFECTS[kind].get(v, 0.0) * s
            clean[v] = val
            obs[v] = val
        obs["spo2"] = min(obs["spo2"], 100.0)

        fault = ""
        if self.faults:
            # motion artefact: one implausible-but-in-range spike
            if self.rng.random() < 0.004:
                which = self.rng.choice(["hr", "spo2", "sbp"])
                obs[which] += {"hr": self.rng.uniform(60, 110), "spo2": -self.rng.uniform(12, 25),
                               "sbp": self.rng.uniform(70, 110)}[which]
                fault = f"artefact:{which}"
            # sensor dropout (a vital disappears for 1-8 readings)
            for v in VITALS:
                if self._dropout_left[v] > 0:
                    obs[v] = float("nan"); self._dropout_left[v] -= 1; fault = fault or f"dropout:{v}"
                elif not np.isnan(obs[v]) and self.rng.random() < 0.0035:
                    self._dropout_left[v] = int(self.rng.integers(1, 9)); obs[v] = float("nan")
                    fault = fault or f"dropout:{v}"
                elif not np.isnan(obs[v]) and self.rng.random() < 0.008:
                    obs[v] = float("nan"); fault = fault or f"missing:{v}"

        rec = {"patient_id": self.p.patient_id, "step": self.t, "severity": severity,
               "label": label_from_severity(severity), "fault": fault,
               "episode": ",".join(sorted(s_by_kind)) if s_by_kind else "",
               "risk": self.p.risk, "diabetic": int(self.p.diabetic)}
        for v in VITALS:
            rec[v] = round(obs[v], 2) if not np.isnan(obs[v]) else float("nan")
        if when is not None:
            rec["ts"] = when
        self.t += 1
        return rec


def simulate_dataset(n_patients: int = 240, days: float = 2.0, seed: int = 42,
                     start: Optional[datetime] = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = start or datetime(2026, 1, 1, tzinfo=timezone.utc)
    steps = int(days * 24 * 60 / STEP_MIN)
    rows = []
    for prof in make_profiles(n_patients, rng):
        sim = PatientSim(prof, np.random.default_rng(rng.integers(1 << 31)))
        for k in range(steps):
            rows.append(sim.step(start + timedelta(minutes=STEP_MIN * k)))
    df = pd.DataFrame(rows)
    return df.sort_values(["patient_id", "step"]).reset_index(drop=True)


if __name__ == "__main__":
    d = simulate_dataset(20, 1)
    print(d.label.value_counts(normalize=True).rename(dict(enumerate(CLASSES))))
    print(d.head())
