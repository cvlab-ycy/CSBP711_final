#!/bin/bash
# Fetch the official LSNet code at the exact commit the study used (cbe737c), into vendor/lsnet/.
# It is not copied into this repository because it has no licence. upstream.json lists the expected file hashes.
set -e
cd "$(dirname "$0")"
git clone https://github.com/THU-MIG/lsnet vendor/lsnet
git -C vendor/lsnet checkout cbe737c92b7c43ecf02d08545a07f03f1010177c
python - <<'PY'
import hashlib, json
u = json.load(open('upstream.json'))
for f, h in u['files'].items():
    ok = hashlib.sha256(open('vendor/lsnet/' + f, 'rb').read()).hexdigest() == h
    print(('OK   ' if ok else 'DIFF ') + f)
PY
