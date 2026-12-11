"""Demo constants shared by the cloud seeder and the edge simulator (kept dependency-light so the
edge container does not need scikit-learn or the web stack)."""
import os

import numpy as np

from .simulator import make_profiles

DEMO_SEED = 2031
DEMO_PASSWORD = os.environ.get("IPMS_DEMO_PASSWORD", "Demo-Passw0rd!")   # DEMO ONLY - synthetic deployment
DEVICE_ID = os.environ.get("IPMS_DEVICE_ID", "edge-gw-01")
DEVICE_KEY = os.environ.get("IPMS_DEVICE_KEY", "demo-device-key-change-me")


def demo_profiles(n: int):
    return make_profiles(n, np.random.default_rng(DEMO_SEED))
