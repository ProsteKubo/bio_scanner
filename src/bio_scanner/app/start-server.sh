#!/bin/bash
# Parallel copies of the unchanged inference app; collection state has one owner.
set -euo pipefail
workers=${BIO_SCANNER_INFERENCE_WORKERS:-1}
if [[ ! "$workers" =~ ^[1-9][0-9]*$ ]]; then
    echo 'BIO_SCANNER_INFERENCE_WORKERS must be a positive integer' >&2
    exit 2
fi
if (( workers == 1 )); then
    exec python -m uvicorn bio_scanner.app.web:app --host 0.0.0.0 --port 8000
fi
haproxy -c -f /app/src/bio_scanner/app/haproxy.cfg
python -m uvicorn bio_scanner.app.web:app --host 127.0.0.1 --port 8100 &
coordinator=$!
python -m uvicorn bio_scanner.app.web:app --host 127.0.0.1 --port 8101 --workers "$workers" &
inference=$!
haproxy -db -f /app/src/bio_scanner/app/haproxy.cfg &
proxy=$!
cleanup() {
    trap - EXIT
    kill -TERM "$proxy" "$coordinator" "$inference" 2>/dev/null || true
    wait || true
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
wait -n "$coordinator" "$inference" "$proxy"
