#!/usr/bin/env bash
set -euo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
root="$PWD"
: "${GREENHOUSE_ROOT:?Absolute greenhouse data directory required}"
: "${FRUIT_CHECKPOINT_DIR:?Absolute checkpoint directory required}"
export TRIAL_EPOCHS=10
for TRIAL_SEED in 42 43 44; do
    export TRIAL_SEED
    folder="$root/s$TRIAL_SEED"
    mkdir "$folder"
    (
        cd "$folder"
        python3 "$scripts/train_pair.py"
    )
    for model in baseline p2; do
        python3 "$scripts/size_policy.py" "$folder" "$model"
    done
    python3 "$scripts/greenhouse_nms.py" "$folder"
    python3 "$scripts/repeated_comparison.py" "$root" > "$root/summary.tmp"
    mv "$root/summary.tmp" "$root/summary.json"
done
