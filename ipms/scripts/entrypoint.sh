#!/bin/sh
# Seed the SYNTHETIC demo deployment on first start, then serve.
python -m ipms.cloud.seed --patients "${IPMS_PATIENTS:-12}" --hours "${IPMS_HISTORY_HOURS:-24}" 2>&1 | grep -v '^ALERT' || true
exec uvicorn ipms.cloud.main:app --host 0.0.0.0 --port 8000
