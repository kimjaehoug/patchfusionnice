#!/usr/bin/env bash
# usage: rev_heldout_run.sh <jobs.tsv> <line>; columns: tag split seed mode cfg. mode sel = controlled setting (30% of development patients,
# 10 epochs), full = main design (fold-0 early stopping, max 40 epochs). Skips a tag whose predictions exist.
set -euo pipefail
export PF_ROOT="${PF_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p "$PF_ROOT/logs"
cd "$PF_ROOT/src"
IFS=$'\t' read -r tag split seed mode cfg < <(sed -n "${2}p" "$PF_ROOT/scripts/$1")
if [ -f "$PF_ROOT/results/preds/$tag.npz" ]; then echo "skip $tag"; exit 0; fi
if [ "$mode" = sel ]; then A="--final_epochs 10 --sub_frac 0.3"; else A="--n_folds_run 1 --max_epochs 40"; fi
echo "start $tag split $split seed $seed $(date +%T) on $(hostname)"
PF_SPLIT="$split" python rev_heldout_train.py --tag "$tag" --model hpf_noq --seed "$seed" $A --cfg "$cfg" > "$PF_ROOT/logs/$tag.out" 2>&1
echo "end $tag $(date +%T)"
