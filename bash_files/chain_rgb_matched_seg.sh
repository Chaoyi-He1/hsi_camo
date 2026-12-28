#!/usr/bin/env bash
# Stage 2 of the RGB baseline in the final recipe, after bash_files/launch_rgb_matched_det.sh: the same steps, settings and seeds as the
# SAM2.1 + box runs of the channel-count study (bash_files/launch_greedyk_seg.sh, DET_SEED 42 / 1 / 2), with the dataset's camera JPEG
# as the input of BOTH stages (arm 'cam'). Per detector rgb_aug_A[_s<d>]: last checkpoint -> <run>_m99, ROI export (test / val / train),
# a crop cache of its own (JPEG windows, a few GB, in RAM), one segmenter (LoRA, seed 0), evaluation of all test images:
#   seg_sam2box_camf_s0, seg_sam2box_camf_d1_s0, seg_sam2box_camf_d2_s0 -> results/seg_rgb_matched/<run>/eval_*.json, per_image.pkl
#   setsid nohup bash bash_files/chain_rgb_matched_seg.sh > logs/chain_rgb_matched_seg.log 2>&1 < /dev/null &
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
PY=${PY:-$HOME/envs/hsi_camo/bin/python}
DATA_PATH=${DATA_PATH:-$(readlink -f "../Raw data")}
RAM=${RAM:-/dev/shm/${USER}_hsi_camo}
GPUS=(${GPUS:-1 2 3})
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
say() { echo "$(date) $*"; }
finished() { [ -f "weights/$1/results_$1.txt" ] && grep -q '"final": true' "weights/$1/results_$1.txt"; }
one() {   # one <detector seed> <gpu>
  local d=$1 g=$2 det=rgb_aug_A tag="" name s crops
  [ "$d" = 42 ] || { det=${det}_s$d; tag=_d$d; }
  name=seg_sam2box_camf${tag}_s0; crops=$RAM/crop_cam_aug$tag
  while [ -f "logs/$det.pid" ] && kill -0 "$(cat "logs/$det.pid")" 2> /dev/null; do sleep 20; done
  finished "$det" || { say "$det did not finish"; return 1; }
  mkdir -p "weights/${det}_m99" results/det "$RAM"; ln -sfn "../$det/model_99" "weights/${det}_m99/model_best"
  for s in test val train; do
    [ -f "results/det/rois_${det}_m99_$s.json" ] || CUDA_VISIBLE_DEVICES=$g "$PY" -u main_det_rois.py --resume "weights/${det}_m99/model_best" \
        --split "$s" --out-dir results/det --data-path "$DATA_PATH" --num_workers 4 > "logs/rois_${det}_m99_$s.log" 2>&1 < /dev/null || { say "export $det $s failed"; return 1; }
  done
  say "$det: ROIs exported"
  [ -f "$crops/index.json" ] || "$PY" -u - "$DATA_PATH" "$crops" "${det}_m99" > "logs/crop_cam$tag.log" 2>&1 <<'PYEOF' || { say "crop cache of $det failed"; return 1; }
import sys
from data_loader.roi_crops import build_crop_cache
data_path, out, det = sys.argv[1:4]
print(build_crop_cache(data_path, out, {'cam': {s: f'results/det/rois_{det}_{s}.json' for s in ('train', 'val')}}, splits=('train', 'val'),
                       grow=2.0, min_side=512, num_workers=8))
PYEOF
  if ! finished "$name"; then
    local resume=(); [ -f "weights/$name/model_last" ] && resume=(--resume "weights/$name/model_last")
    say "gpu $g start $name ${resume[*]}"; mkdir -p "weights/$name"
    CUDA_VISIBLE_DEVICES=$g "$PY" -u main_seg.py --seg_model sam2box --arm cam --det_ckpt "weights/${det}_m99/model_best" --data_path "$DATA_PATH" \
        --crop_cache "$crops" --seed 0 --num_workers 6 --name "$name" --output_dir "weights/$name" "${resume[@]}" >> "logs/$name.log" 2>&1 < /dev/null
    say "gpu $g end $name, exit $?"
  fi
  finished "$name" || { say "$name NOT finished"; return 1; }
}
i=0; pids=(); for d in 42 1 2; do one "$d" "${GPUS[$((i % ${#GPUS[@]}))]}" & pids+=($!); i=$((i + 1)); done
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done; [ "$bad" = 0 ] || { say "stopped early"; exit 1; }
CUDA_VISIBLE_DEVICES=${GPUS[0]} "$PY" -u main_seg_eval.py --runs seg_sam2box_camf_s0 seg_sam2box_camf_d1_s0 seg_sam2box_camf_d2_s0 --data_path "$DATA_PATH" \
    --out_dir results/seg_rgb_matched --num_workers 4 > logs/seg_eval_rgb_matched.log 2>&1 < /dev/null || { say "evaluation failed"; exit 1; }
say "chain done"
