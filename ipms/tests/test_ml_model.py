"""ML model - integrity and minimum performance gates (full evaluation is in docs/ml_results.md)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ipms.common import FEATURES, featurize

CARD = json.loads((Path(__file__).resolve().parents[1] / "models" / "model_card.json").read_text())


def test_TC40_model_meets_minimum_performance_gates():
    t = CARD["results"][CARD["chosen"]]["test"]
    assert t["macro_f1"] >= 0.80
    assert t["per_class"]["Critical"]["recall"] >= 0.90
    assert t["per_class"]["Critical"]["precision"] >= 0.70


def test_TC41_model_beats_rule_baseline_on_false_alerts():
    r = CARD["results"]
    assert r[CARD["chosen"]]["alert"]["false_alerts_per_patient_day"] < r["Rule baseline (NEWS2-style)"]["alert"]["false_alerts_per_patient_day"]
    assert r[CARD["chosen"]]["alert"]["episode_sensitivity"] >= 0.95


def test_TC42_predictor_handles_missing_inputs(predictor):
    df = pd.DataFrame([{"patient_id": "x", "hr": np.nan, "spo2": 97, "sbp": np.nan, "dbp": np.nan, "temp": 36.8,
                        "glucose": np.nan, "risk": 1, "diabetic": 0}])
    cls, proba = predictor.predict(featurize(df))
    assert cls in (0, 1, 2) and abs(sum(proba) - 1) < 1e-6


def test_TC43_obvious_cases_classified_sensibly(predictor):
    def p(**v):
        row = {"patient_id": "x", "hr": 72, "spo2": 97, "sbp": 125, "dbp": 80, "temp": 36.7, "glucose": np.nan,
               "risk": 1, "diabetic": 0, **v}
        return predictor.predict(featurize(pd.DataFrame([row])))[0]
    assert p() == 0
    assert p(spo2=82, hr=130) == 2


def test_TC44_feature_schema_stable(predictor):
    df = pd.DataFrame([{"patient_id": "x", "hr": 70, "spo2": 97, "sbp": 120, "dbp": 80, "temp": 36.7,
                        "glucose": np.nan, "risk": 0, "diabetic": 0}])
    assert list(featurize(df).columns) == FEATURES
