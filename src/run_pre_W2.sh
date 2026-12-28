#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/src"
export CUDA_VISIBLE_DEVICES=1
python formal_summary.py --wide > ../logs/pre_formal_W.log 2>&1
python formal_summary.py --enc --wide > ../logs/pre_enc_W.log 2>&1
D="$ROOT/paper/ESWA_draft"
bash $D/pipeline/build_v7.sh > ../logs/pre_build_v7.log 2>&1
python $D/pipeline/docx2pdf.py $D/PatchFusion_ESWA_draft_v7.docx $D/PatchFusion_ESWA_draft_v7.pdf >> ../logs/pre_build_v7.log 2>&1
rm -f $D/PatchFusion_ESWA_draft_v7.html
echo PRE_W2_DONE >> ../logs/pre_build_v7.log
