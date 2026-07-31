#!/usr/bin/env bash
# Table 1: cross-modal retrieval. Trains all four smell encoders and evaluates
# each on the N=933 object-level gallery.
#
#   scripts/reproduce_table1.sh [DATA_ROOT] [RUNS_DIR]
#
# ~4 x 240 epochs. Set EPOCHS=1 for a smoke test of the whole path.
set -euo pipefail

DATA_ROOT="${1:-data/new-york-smells}"
RUNS="${2:-runs}"
EPOCHS="${EPOCHS:-240}"

if [ ! -f "$DATA_ROOT/splits.json" ]; then
  echo "no dataset at $DATA_ROOT -- run: python -m nys.data.download --root $DATA_ROOT" >&2
  exit 1
fi

for encoder in smellprint cnn mlp transformer; do
  out="$RUNS/$encoder"
  echo "=== $encoder -> $out"

  # The CNN trains at batch size 256; the other three at 128.
  bs=128; [ "$encoder" = "cnn" ] && bs=256

  python -m nys.train \
    --config "configs/coip_${encoder}.yaml" \
    --set "data.root=$DATA_ROOT" \
    --set "output_dir=$out" \
    --set "train.epochs=$EPOCHS" \
    --set "train.batch_size=$bs"

  python -m nys.evaluation.retrieval \
    --config "configs/coip_${encoder}.yaml" \
    --set "data.root=$DATA_ROOT" \
    --checkpoint "$out/best.pth" \
    --out "$out/retrieval.json"
done

python -m nys.evaluation.report "$RUNS" --out "$RUNS/RESULTS.md"
echo "wrote $RUNS/RESULTS.md"
