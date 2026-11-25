#!/bin/sh
# Cloud-safe deterministic suite; no models, downloads, user media or PHP needed.
set -eu
cd "$(dirname "$0")/.."
for test in lyrics_worker_test.py lyrics_automation_test.py lyrics_review_test.py lyrics_metadata_first_test.py lyrics_acceleration_test.py lyrics_cache_test.py; do
    python3 -m unittest discover -s tests -p "$test"
done
python3 -m compileall -q scripts
node --check public/assets/admin-lyrics.js
