#!/usr/bin/env bash
# Jenkins "Execute shell" step - PDC Assignment 2 (FA23-BCS-027)
# Bound by Jenkins credentials: KAGGLE_API_TOKEN (secret text), DOCKER_USER + DOCKER_TOKEN
set -euo pipefail

ROLL="fa23-bcs-027"
APP_URL="${APP_URL:-http://localhost:8001}"
APP_PORT=8001
CONTAINER="food101-api"
ACCELERATOR="${ACCELERATOR:-NvidiaTeslaT4}"    # T4 x2 - confirm with: kaggle kernels push --help
KERNEL_TIMEOUT=43200                             # 12 hours
export PATH="/opt/kaggle-venv/bin:$PATH"
cd "$WORKSPACE"

# ---------- Kaggle credentials (provided securely by Jenkins) ----------
: "${KAGGLE_API_TOKEN:?Missing Jenkins Kaggle API token credential}"
export KAGGLE_API_TOKEN
trap 'docker logout >/dev/null 2>&1 || true' EXIT
KUSER="faryalshariq1704"
BATCH_DS="$KUSER/$ROLL-batches"
CKPT_DS="$KUSER/$ROLL-checkpoint"
KERNEL="$KUSER/$ROLL-train"
DOCKER_REPO="$DOCKER_USER/$ROLL-food101"

jget() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }

wait_dataset() {
  sleep 20
  for i in $(seq 1 60); do
    local s; s=$(kaggle datasets status "$1" 2>&1 | tail -n 1 || true)
    echo "  $(date +%T) dataset $1: $s"
    if echo "$s" | grep -qi ready; then return 0; fi
    sleep 10
  done
  echo "ERROR: dataset $1 not ready after 10 minutes"; return 1
}

run_kernel() {
  local start; start=$(date +%s)
  kaggle kernels push -p "$STAGE/kernel" --accelerator "$ACCELERATOR" || return $?
  sleep 60
  while true; do
    local s; s=$(kaggle kernels status "$KERNEL" 2>&1 | tr 'A-Z' 'a-z' || true)
    echo "  $(date +%T) $s"
    case "$s" in
      *status*complete*) return 0 ;;
      *status*error*|*status*cancel*) return 1 ;;
    esac
    if [ $(( $(date +%s) - start )) -gt $KERNEL_TIMEOUT ]; then
      echo "ERROR: Kaggle run took longer than 12 hours"; return 2
    fi
    sleep 30
  done
}

# ---------- (1) find the new batch and upload it to Kaggle ----------
echo "=== [1/5] Looking for a batch file in the latest commit ==="
BATCH_FILE=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ 2>/dev/null | grep -E '\.csv$' | tail -n 1 || true)
if [ -z "$BATCH_FILE" ]; then
  echo "No batch file was added or changed in data/ by the latest commit - nothing to do."
  exit 0
fi
BATCH_NAME=$(basename "$BATCH_FILE" .csv)
echo "New batch: $BATCH_FILE ($(( $(wc -l < "$BATCH_FILE") - 1 )) rows)"

STAGE="$WORKSPACE/.stage"
rm -rf "$STAGE"; mkdir -p "$STAGE/batch" "$STAGE/ckpt" "$STAGE/kout" "$STAGE/kernel"
cp "$BATCH_FILE" "$STAGE/batch/"
printf '{"title": "%s-batches", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$ROLL" "$BATCH_DS" > "$STAGE/batch/dataset-metadata.json"
kaggle datasets version -p "$STAGE/batch" -m "$BATCH_NAME (commit ${GIT_COMMIT:0:7})"
wait_dataset "$BATCH_DS"

# ---------- (2)+(3) retrain on Kaggle T4 x2 and wait ----------
echo "=== [2/5] Starting the Kaggle retraining run ==="
cp kaggle/train.py kaggle/kernel-metadata.json "$STAGE/kernel/"
sed -i "s/YOUR_KAGGLE_USERNAME/$KUSER/g" "$STAGE/kernel/kernel-metadata.json"
sed -i "s/^EXPECTED_BATCH = None.*/EXPECTED_BATCH = \"$BATCH_NAME\"/" "$STAGE/kernel/train.py"

echo "=== [3/5] Waiting for Kaggle (timeout 12 hours) ==="
ok=0
for attempt in 1 2; do
  if run_kernel; then ok=1; break; else rc=$?; fi
  echo "Kaggle run failed (attempt $attempt). End of its log:"
  kaggle kernels output "$KERNEL" -p "$STAGE/kout" >/dev/null 2>&1 || true
  tail -c 3000 "$STAGE"/kout/*.log 2>/dev/null || true
  if [ "$rc" -eq 2 ] || [ "$attempt" -eq 2 ]; then break; fi
  echo "Retrying once in 60 s (the new batch may not have been mounted yet)..."; sleep 60
done
[ "$ok" -eq 1 ] || { echo "ERROR: Kaggle training failed"; exit 1; }

# ---------- (4) download model.pt + metrics.json ----------
echo "=== [4/5] Downloading the results ==="
rm -rf "$STAGE/kout"; mkdir -p "$STAGE/kout"
for i in 1 2 3; do
  kaggle kernels output "$KERNEL" -p "$STAGE/kout" && [ -s "$STAGE/kout/model.pt" ] && [ -s "$STAGE/kout/metrics.json" ] && break
  echo "outputs not ready yet, retrying in 20 s"; sleep 20
done
[ -s "$STAGE/kout/model.pt" ] && [ -s "$STAGE/kout/metrics.json" ] || { echo "ERROR: model.pt/metrics.json missing"; exit 1; }
grep -h "GPU count" "$STAGE"/kout/*.log 2>/dev/null | head -n 1 || true
cat "$STAGE/kout/metrics.json"

NEW_ACC=$(jget "$STAGE/kout/metrics.json" accuracy)
GOT_BATCH=$(jget "$STAGE/kout/metrics.json" trained_on_batch)
[ "$GOT_BATCH" = "$BATCH_NAME" ] || { echo "ERROR: Kaggle trained on '$GOT_BATCH', expected '$BATCH_NAME'"; exit 1; }

# ---------- (5) gate ----------
echo "=== [5/5] Gate ==="
CUR_ACC=$(curl -fsS --max-time 15 "$APP_URL/accuracy" 2>/dev/null \
          | python3 -c "import json,sys; print(float(json.load(sys.stdin)['accuracy']))" 2>/dev/null || true)
[ -n "$CUR_ACC" ] || { echo "App is not reachable - treating current accuracy as 0"; CUR_ACC=0; }
echo "new accuracy = $NEW_ACC    running app accuracy = $CUR_ACC"

if python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)" "$NEW_ACC" "$CUR_ACC"; then
  VERSION="build-$BUILD_NUMBER"
  python3 - "$STAGE/kout/metrics.json" "$VERSION" <<'PY'
import json, sys
p, v = sys.argv[1], sys.argv[2]
m = json.load(open(p)); m["model_version"] = v
json.dump(m, open(p, "w"), indent=2)
PY
  echo "--- uploading new checkpoint to Kaggle ($CKPT_DS)"
  cp "$STAGE/kout/model.pt" "$STAGE/kout/metrics.json" "$STAGE/ckpt/"
  printf '{"title": "%s-checkpoint", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$ROLL" "$CKPT_DS" > "$STAGE/ckpt/dataset-metadata.json"
  kaggle datasets version -p "$STAGE/ckpt" -m "$VERSION acc=$NEW_ACC batch=$BATCH_NAME"

  echo "--- docker build + push"
  rm -rf model; mkdir model
  cp "$STAGE/kout/model.pt" "$STAGE/kout/metrics.json" model/
  docker build -t "$DOCKER_REPO:latest" -t "$DOCKER_REPO:$VERSION" .
  echo "$DOCKER_TOKEN" | docker login -u "$DOCKER_USER" --password-stdin
  docker push "$DOCKER_REPO:$VERSION"
  docker push "$DOCKER_REPO:latest"

  echo "--- replacing the running container"
  docker rm -f "$CONTAINER" 2>/dev/null || true
  docker run -d --name "$CONTAINER" --restart always -p "$APP_PORT:8000" "$DOCKER_REPO:$VERSION"
  for i in $(seq 1 30); do curl -fsS "$APP_URL/accuracy" >/dev/null 2>&1 && break; sleep 4; done
  curl -fsS "$APP_URL/accuracy"; echo
  docker image prune -f >/dev/null || true
  echo "model deployed"
else
  echo "New model ($NEW_ACC) is not better than the running one ($CUR_ACC) - nothing deployed."
  echo "model rejected"
fi
