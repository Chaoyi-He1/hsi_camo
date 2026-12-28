#!/usr/bin/env bash
# Waits until no detector of bash_files/launch_greedyk_det.sh is running any more, then runs bash_files/launch_greedyk_seg.sh (which
# refuses to start unless every detector of its recipes finished) twice: first the SAM2.1 + box segmenter, the model of the
# 10-channel point (final pipeline, IoU 0.715), up to its table; then the other two segmenters of the final pipeline.
# RECIPES (default: logs/greedyk_recipes, "aug" = the final pipeline).
#   setsid nohup bash bash_files/chain_greedyk.sh > logs/chain_greedyk.log 2>&1 < /dev/null &
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
export RECIPES=${RECIPES:-$(cat logs/greedyk_recipes 2> /dev/null || echo aug)}
alive() { local f; for f in logs/sel*g_*_A.pid; do kill -0 "$(cat "$f")" 2> /dev/null && return 0; done; return 1; }
echo "$(date) waiting for the detectors (recipes: $RECIPES)"
while alive; do sleep 60; done
echo "$(date) detectors ended"
for models in "sam2box" "sam2unet zoomnext"; do
  echo "$(date) stage 2: $models"
  GREEDYK_SEG_CHILD=1 MODELS=$models bash bash_files/launch_greedyk_seg.sh >> logs/greedyk_seg.log 2>&1 < /dev/null
  rc=$?
  echo "$(date) stage 2 ended ($models), exit $rc: $(tail -n 1 logs/greedyk_seg.log)"
  [ "$rc" = 0 ] || exit "$rc"
done
echo "$(date) chain done"
