#!/usr/bin/env bash
# End-to-end smoke test against a running server: upload a small CSV, wait for
# the pipeline, check the verdict, charts and PowerPoint download.
#   bash .github/smoke_test.sh http://localhost:8000
set -euo pipefail
BASE="${1:-http://localhost:8000}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
json() { python3 -c "import sys, json; print(json.load(sys.stdin)$1)"; }

echo "Waiting for $BASE ..."
for _ in $(seq 1 60); do curl -fsS "$BASE/api/config" >/dev/null 2>&1 && break; sleep 1; done
curl -fsS "$BASE/api/config" | json "['schemas']" | grep -q sales

# 60 clean rows that match the sales schema
python3 - "$TMP/smoke.csv" <<'EOF'
import csv, sys
rows = [[1000 + i, f"2025-{1 + i % 12:02d}-15", ["north", "south", "east", "west"][i % 4],
         "widget", 1 + i % 7, round(10 + i * 0.5, 2), round((i % 5) / 20, 2)] for i in range(60)]
with open(sys.argv[1], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["order_id", "date", "region", "product", "quantity", "unit_price", "discount"])
    w.writerows(rows)
EOF

SID=$(curl -fsS -F "file=@$TMP/smoke.csv" -F schema_name=sales "$BASE/api/sessions" | json "['session_id']")
echo "Session $SID"
STATUS=queued
for _ in $(seq 1 90); do
  STATUS=$(curl -fsS "$BASE/api/sessions/$SID" | json "['status']")
  case "$STATUS" in "done"|rejected|error) break ;; esac
  sleep 1
done
curl -fsS "$BASE/api/sessions/$SID" > "$TMP/session.json"
echo "Status: $STATUS"
[ "$STATUS" = "done" ] || { cat "$TMP/session.json"; exit 1; }
[ "$(json "['verdict']['status']" < "$TMP/session.json")" = pass ]
[ "$(json "['n_charts']" < "$TMP/session.json")" -gt 0 ]

curl -fsS -o "$TMP/report.pptx" "$BASE/api/sessions/$SID/report.pptx"
[ "$(head -c 2 "$TMP/report.pptx")" = PK ]   # .pptx files are zip archives
curl -fsS -o /dev/null "$BASE/plotly.min.js"
echo "Smoke test passed: verdict pass, $(json "['n_charts']" < "$TMP/session.json") charts, report downloaded."
