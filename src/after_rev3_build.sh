#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
D="$ROOT/paper/ESWA_draft"
until grep -q REV3_EVAL_DONE $ROOT/logs/rev3_eval.log 2>/dev/null && [ -s $ROOT/results/time_sens_W.json ]; do sleep 60; done
cd $D/pipeline && python mk_v6.py > /dev/null && python mk_v6_post.py > /dev/null && python mk_v7.py && cd $D && bash pipeline/build_v7.sh > $ROOT/logs/rev3_build.log 2>&1
python pipeline/docx2pdf.py PatchFusion_ESWA_draft_v7.docx PatchFusion_ESWA_draft_v7.pdf >> $ROOT/logs/rev3_build.log 2>&1
rm -f PatchFusion_ESWA_draft_v7.html
echo REV3_BUILD_DONE >> $ROOT/logs/rev3_build.log
