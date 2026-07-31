#!/usr/bin/env bash
# Table 2: scene / material / object recognition from smell alone.
#
#   scripts/reproduce_table2.sh [DATA_ROOT] [RUNS_DIR]
#
# Assumes reproduce_table1.sh has already produced $RUNS/<encoder>/best.pth --
# the 'ssl' arm probes those checkpoints.
#
# SPLIT defaults to `objectlevel`, the split the paper reports. Set
# SPLIT=session to hold out whole capture days instead.
set -euo pipefail

DATA_ROOT="${1:-data/new-york-smells}"
RUNS="${2:-runs}"
SPLIT="${SPLIT:-objectlevel}"

if [ ! -f "$DATA_ROOT/setting_labels.json" ]; then
  echo "label files missing from $DATA_ROOT -- re-run python -m nys.data.download" >&2
  exit 1
fi

for encoder in smellprint transformer cnn; do
  ckpt="$RUNS/$encoder/best.pth"
  for task in scene material object; do
    for arm in rand ssl scratch; do
      if [ "$arm" = "ssl" ] && [ ! -f "$ckpt" ]; then
        echo "skipping $encoder/$task/ssl: no checkpoint at $ckpt" >&2
        continue
      fi
      echo "=== $encoder / $task / $arm"
      args=(--config "configs/coip_${encoder}.yaml"
            --task "$task" --arm "$arm"
            --set "data.root=$DATA_ROOT"
            --set "data.split=$SPLIT"
            --set "data.balance_categories=true"
            --set "output_dir=$RUNS/$encoder")
      [ "$arm" = "ssl" ] && args+=(--checkpoint "$ckpt")
      python -m nys.evaluation.probe "${args[@]}"
    done
  done
done

python -m nys.evaluation.report "$RUNS" --out "$RUNS/RESULTS.md"
echo "wrote $RUNS/RESULTS.md"
