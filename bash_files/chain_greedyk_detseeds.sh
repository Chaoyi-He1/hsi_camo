#!/usr/bin/env bash
# Detector-seed spread of the IoU-vs-channels curve (final pipeline, SAM2.1 + box). Started after
#   RECIPES=aug DET_SEEDS="1 2" bash bash_files/launch_greedyk_det.sh                                   # 12 detectors sel<K>g_aug_A_s1 / _s2
#   RECIPES=aug DET_SEED=<1|2> KS=10 MODELS=sam2box SEEDS=0 TRAIN_ONLY=1 bash bash_files/launch_greedyk_seg.sh   # 10 channels: detectors exist
# Waits for them, trains one segmenter (seed 0) per new detector (seed 1 on GPUs 1-3, seed 2 on GPUs 4-6), evaluates K = 1 ... 20,
# writes docs/paper/tables/greedyk_iou_detseeds.csv, then resumes the supplementary segmenters (SAM2-UNet, ZoomNeXt) of detector seed 42.
#   setsid nohup bash bash_files/chain_greedyk_detseeds.sh > logs/chain_greedyk_detseeds.log 2>&1 < /dev/null &
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
PY=${PY:-$HOME/envs/hsi_camo/bin/python}
export RECIPES=aug
say() { echo "$(date) $*"; }
finished() { [ -f "weights/$1/results_$1.txt" ] && grep -q '"final": true' "weights/$1/results_$1.txt"; }
alive() { local f; for f in logs/sel*g_aug_A_s[12].pid; do kill -0 "$(cat "$f")" 2> /dev/null && return 0; done; return 1; }
say "waiting for the detectors"
while alive; do sleep 30; done
say "detectors ended; waiting for the 10-channel segmenters"
while pgrep -f -- "--name seg_sam2box_ec10f_d[12]_s0 " > /dev/null; do sleep 30; done
for d in 1 2; do finished "seg_sam2box_ec10f_d${d}_s0" || { say "seg_sam2box_ec10f_d${d}_s0 did not finish"; exit 1; }; done
say "stage 2, detector seeds 1 and 2"
for d in 1 2; do
  [ "$d" = 1 ] && g="1 2 3" || g="4 5 6"
  GREEDYK_SEG_CHILD=1 DET_SEED=$d MODELS=sam2box SEEDS=0 GPUS=$g bash bash_files/launch_greedyk_seg.sh >> "logs/greedyk_seg_d$d.log" 2>&1 < /dev/null &
  pids[$d]=$!
done
bad=0; for d in 1 2; do wait "${pids[$d]}" || bad=1; say "detector seed $d: $(tail -n 1 "logs/greedyk_seg_d$d.log")"; done
[ "$bad" = 0 ] || { say "stage 2 failed"; exit 1; }
"$PY" main_greedyk_table.py --det_seeds 42 1 2 && say "DETSEED TABLE DONE" || { say "table failed"; exit 1; }
say "resuming the supplementary segmenters"
GREEDYK_SEG_CHILD=1 MODELS="sam2unet zoomnext" bash bash_files/launch_greedyk_seg.sh >> logs/greedyk_seg.log 2>&1 < /dev/null
say "supplementary segmenters: exit $?, $(tail -n 1 logs/greedyk_seg.log)"
say "chain done"
