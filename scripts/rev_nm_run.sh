#!/usr/bin/env bash
# usage: rev_nm_run.sh <jobs.tsv> <line>; tag seed cfg. Backbone / re-observation runs with m and avail channels zeroed (src/train_nm.py).
set -euo pipefail
export PF_ROOT="${PF_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p "$PF_ROOT/logs"
cd "$PF_ROOT/src"
IFS=$'\t' read -r tag seed cfg < <(sed -n "${2}p" "$PF_ROOT/scripts/$1")
if [ -f "$PF_ROOT/results/preds/$tag.npz" ]; then echo "skip $tag"; exit 0; fi
[ -f "$PF_ROOT/data/nm_hallym_site_rates.json" ] && export PF_HALLYM_RATES="$PF_ROOT/data/nm_hallym_site_rates.json"
echo "start $tag seed $seed $(date +%T) on $(hostname)"
python train_nm.py --tag "$tag" --model hpf_noq --seed "$seed" --n_folds_run 1 --max_epochs 40 --cfg "$cfg" > "$PF_ROOT/logs/$tag.out" 2>&1
echo "end $tag $(date +%T)"
