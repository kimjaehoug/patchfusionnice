#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/src"
until grep -q "queue finished" ../logs/run_tfrac_g0.stdout && grep -q "queue finished" ../logs/run_tfrac_g1.stdout && grep -q REV3_BUILD_DONE ../logs/rev3_build.log 2>/dev/null; do sleep 60; done
CUDA_VISIBLE_DEVICES=1 python tfrac_eval.py 2>&1 | grep -v -i "warn\|nanmean\|aw = \|f = np" > ../logs/tfrac_eval.log
D="$ROOT/paper/ESWA_draft"
cd $D/pipeline && python mk_v6.py > /dev/null && python mk_v6_post.py > /dev/null && python mk_v7.py && cd $D && bash pipeline/build_v7.sh > $ROOT/logs/tfrac_build.log 2>&1
python pipeline/docx2pdf.py PatchFusion_ESWA_draft_v7.docx PatchFusion_ESWA_draft_v7.pdf >> $ROOT/logs/tfrac_build.log 2>&1
rm -f PatchFusion_ESWA_draft_v7.html
echo TFRAC_BUILD_DONE >> $ROOT/logs/tfrac_build.log
