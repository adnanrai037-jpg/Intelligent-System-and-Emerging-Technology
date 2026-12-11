"""Model serving wrapper with graceful degradation to rules-only mode."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from ..common import FEATURES

ROOT = Path(__file__).resolve().parents[2]


class Predictor:
    def __init__(self, model_path: Optional[str] = None):
        path = Path(model_path or os.environ.get("IPMS_MODEL", ROOT / "models" / "ipms_model.joblib"))
        self.available = False
        self.version = "rules-only"
        self.name = "none"
        self.tau_c, self.tau_w = 0.5, 0.5
        self.card: dict = {}
        try:
            bundle = joblib.load(path)
            self.model = bundle["model"]
            self.tau_c, self.tau_w = bundle["tau_c"], bundle["tau_w"]
            self.version, self.name = bundle["version"], bundle["name"]
            assert list(bundle["features"]) == list(FEATURES), "feature schema mismatch"
            self.available = True
            card = Path(path).with_name("model_card.json")
            if card.exists():
                self.card = json.loads(card.read_text())
        except Exception as exc:  # missing/corrupt model must never take monitoring down
            self.error = str(exc)
            self.model = None

    def predict(self, X: pd.DataFrame) -> Tuple[Optional[int], Optional[list]]:
        """Return (class 0/1/2, [p_normal, p_warning, p_critical]) for the LAST row of X."""
        if not self.available:
            return None, None
        proba = self.model.predict_proba(X[FEATURES].tail(1))[0]
        if proba[2] >= self.tau_c:
            cls = 2
        elif proba[1] + proba[2] >= self.tau_w:
            cls = 1
        else:
            cls = 0
        return cls, [float(p) for p in proba]
