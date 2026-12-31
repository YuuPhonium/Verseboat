#!/usr/bin/env bash
# Run the six transfers and two matched controls on a single pair of GPUs.
set -euo pipefail
py="${PYTHON:-python3}"
run_stage() {
  local name=$1 stage=$2 epochs=$3 rate=$4
  shift 4
  local dest="runs/transfer/$name/$stage"
  if [[ -s "$dest/metrics.json" && -s "$dest/best.npz" ]]; then
    echo "Skipping completed $name $stage"
    return
  fi
  [[ ! -e "$dest" ]] || { echo "Incomplete directory $dest, inspect before retrying"; return 1; }
  mkdir -p "$dest"
  echo "$(date -Is) starting $name $stage"
  "$py" -m torch.distributed.run --standalone --nproc_per_node=2 -m verseboat.train \
    --size "$name" --epochs "$epochs" --batch 512 --lr "$rate" --patience 3 \
    --out "$dest" "$@" > "$dest/train.log" 2>&1 || { tail -50 "$dest/train.log"; return 1; }
  sha256sum "$dest/best.npz" > "$dest/best.sha256"
  cat "$dest/metrics.json"
  echo
}
pair() {
  run_stage "$1" pretrain 4 "$2" --pretrain
  run_stage "$1" finetune 12 "$3" --init "runs/transfer/$1/pretrain/best.npz"
  if [[ "$1" == base || "$1" == large ]]; then
    run_stage "$1" scratch 12 "$3"
  fi
}
pair tiny  0.0012   0.0006
pair base  0.0012   0.0006
pair large 0.00072  0.00036
pair xl    0.0006   0.0003
pair xxl   0.000514 0.000257
pair max   0.00045  0.000225
