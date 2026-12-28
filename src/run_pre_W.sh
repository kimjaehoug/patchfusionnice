#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/src"
export CUDA_VISIBLE_DEVICES=1
(python reset_full_eval.py 2>&1 | grep -v -i "warn\|nanmean" > ../logs/reset_full_eval.log) &
(python formal_summary.py --enc --wide > ../logs/pre_enc_W.log 2>&1; echo ENC_DONE >> ../logs/pre_enc_W.log) &
wait
