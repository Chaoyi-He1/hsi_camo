#!/usr/bin/env bash
# Channel-count study (2026-12-27), Stage 2 after bash_files/launch_greedyk_det.sh. Per recipe:
#   clean  detector sel<K>g_clean_A/model_best            -> segmenters seg_<model>_ec<K>_s<seed>   (as seg_*_ec10_s*,  results/seg)
#   aug    detector sel<K>g_aug_A/model_99 (as ..._m99)   -> segmenters seg_<model>_ec<K>f_s<seed>  (as seg_*_ec10f_s*, results/seg_final)
# Steps: ROI export (train / val / test), one crop cache per recipe, the segmenters (SLOTS runs per GPU, a run is locked while it
# trains, finished runs are skipped, an interrupted one resumes), then main_seg_eval over the new runs AND the existing 10-channel
# ones -> results/seg_greedyk_<recipe>/ and docs/paper/tables/greedyk_iou.csv (the 10-channel rows must reproduce the published numbers).
#   GPUS="1 2 3 4 5 6" bash bash_files/launch_greedyk_seg.sh      # detached, log logs/greedyk_seg.log
# DET_SEED=1 (or 2; default 42) uses the detectors sel<K>g_aug_A_s<seed>: runs seg_<model>_ec<K>f_d<seed>_s<s>, results/seg_greedyk_aug_d<seed>/,
# own lock, crop cache and log, so two detector seeds can run side by side. TRAIN_ONLY=1 stops before the evaluation.
SELF=$(readlink -f "$0")
cd "$(dirname "$SELF")/.." || exit 1
PY=${PY:-$HOME/envs/hsi_camo/bin/python}
export DATA_PATH=${DATA_PATH:-$(readlink -f "../Raw data")}
RAM=${RAM:-/dev/shm/${USER}_hsi_camo}
CACHE_DIR=${CACHE_DIR:-$RAM/cache_fp16}
GPUS=(${GPUS:-1 2 3 4 5 6})
SLOTS=${SLOTS:-2}
KS=${KS:-1 3 4 7 15 20}
RECIPES=${RECIPES:-clean aug}
MODELS=${MODELS:-sam2unet sam2box zoomnext}
SEEDS=${SEEDS:-0 1 2}
DET_SEED=${DET_SEED:-42}
TAG=""; DSFX=""; [ "$DET_SEED" = 42 ] || { TAG=_d$DET_SEED; DSFX=_s$DET_SEED; }
LOG=logs/greedyk_seg$TAG.log
CTAG=$TAG; [ "$KS" = 10 ] && CTAG=${TAG}_k10          # the 10-channel detectors were there first: their crops are a cache of their own
NUM_WORKERS=${NUM_WORKERS:-6}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p logs
if [ -z "${GREEDYK_SEG_CHILD:-}" ]; then
  env GREEDYK_SEG_CHILD=1 GPUS="${GPUS[*]}" setsid nohup bash "$SELF" "$@" >> "$LOG" 2>&1 < /dev/null &
  echo "greedyk seg queue launched, pid $!, log $LOG"; exit 0
fi
exec 9> "logs/greedyk_seg$TAG.lock"; flock -w 300 9 || { echo "$(date) another greedyk seg queue is running"; exit 1; }
say() { echo "$(date) $*"; }
finished() { [ -f "weights/$1/results_$1.txt" ] && grep -q '"final": true' "weights/$1/results_$1.txt"; }
det_of() { [ "$1" = clean ] && echo "sel$2g_clean_A$DSFX" || echo "sel$2g_aug_A${DSFX}_m99"; }

# 1. every detector must be finished; the aug recipe hands over its last checkpoint under the name <run>_m99
for r in $RECIPES; do for k in $KS; do
  finished "sel${k}g_${r}_A$DSFX" || { say "sel${k}g_${r}_A$DSFX is not finished"; exit 1; }
  if [ "$r" = aug ]; then mkdir -p "weights/$(det_of aug "$k")"; ln -sfn "../sel${k}g_aug_A$DSFX/model_99" "weights/$(det_of aug "$k")/model_best"; fi
done; done

# 2. ROI exports, one job per GPU at a time
i=0
for r in $RECIPES; do for k in $KS; do
  det=$(det_of "$r" "$k"); gpu=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i + 1))
  ( for split in test val train; do
      [ -f "results/det/rois_${det}_${split}.json" ] && continue
      CUDA_VISIBLE_DEVICES=$gpu "$PY" -u main_det_rois.py --resume "weights/$det/model_best" --split "$split" --out-dir results/det \
          --data-path "$DATA_PATH" --cache-dir "$CACHE_DIR" --num_workers 4 > "logs/rois_${det}_${split}.log" 2>&1 < /dev/null
      say "export $det $split exit $?: $(tail -n 1 "logs/rois_${det}_${split}.log")"
    done ) &
  [ $((i % ${#GPUS[@]})) = 0 ] && wait
done; done; wait
for r in $RECIPES; do for k in $KS; do for s in train val test; do
  [ -f "results/det/rois_$(det_of "$r" "$k")_$s.json" ] || { say "missing ROI export $(det_of "$r" "$k") $s"; exit 1; }
done; done; done

# 3. one crop cache per recipe (arms ec<K>), in RAM
for r in $RECIPES; do
  out=$RAM/crop_greedyk_$r$CTAG
  [ -f "$out/index.json" ] && { say "crop cache $out exists"; continue; }
  dets=(); for k in $KS; do dets+=("$k:$(det_of "$r" "$k")"); done
  "$PY" -u - "$DATA_PATH" "$CACHE_DIR" "$out" "${dets[@]}" > "logs/crop_greedyk_$r$CTAG.log" 2>&1 <<'PYEOF' &
import sys
from data_loader.roi_crops import build_crop_cache
data_path, cache_dir, out, dets = sys.argv[1], sys.argv[2], sys.argv[3], [d.split(':') for d in sys.argv[4:]]
files = {f'ec{k}': {s: f'results/det/rois_{d}_{s}.json' for s in ('train', 'val')} for k, d in dets}
print(build_crop_cache(data_path, out, files, splits=('train', 'val'), grow=2.0, min_side=512, num_workers=12, cache_dir=cache_dir))
PYEOF
done; wait
for r in $RECIPES; do
  [ -f "$RAM/crop_greedyk_$r$CTAG/index.json" ] || { say "crop cache of $r failed: $(tail -n 1 "logs/crop_greedyk_$r$CTAG.log")"; exit 1; }
  say "crop cache $r: $(tail -n 1 "logs/crop_greedyk_$r$CTAG.log")"
done

# 4. segmenters
PLAN=()
for s in $SEEDS; do for r in $RECIPES; do for m in $MODELS; do for k in $KS; do
  sfx=""; [ "$r" = aug ] && sfx=f
  PLAN+=("seg_${m}_ec${k}${sfx}${TAG}_s${s} $m $k $s $r")
done; done; done; done
say "${#PLAN[@]} segmenter runs on GPUs ${GPUS[*]}, $SLOTS per GPU"
worker() {   # worker <gpu>
  local gpu=$1 p name m k s r det rc resume
  for p in "${PLAN[@]}"; do
    read -r name m k s r <<< "$p"
    finished "$name" && continue
    mkdir -p "weights/$name"; exec 7> "weights/$name/.queue.lock"
    flock -n 7 || { exec 7>&-; continue; }
    finished "$name" && { exec 7>&-; continue; }
    det=$(det_of "$r" "$k"); resume=()
    [ -f "weights/$name/model_last" ] && resume=(--resume "weights/$name/model_last")
    say "gpu $gpu start $name (detector $det) ${resume[*]}"
    CUDA_VISIBLE_DEVICES=$gpu "$PY" -u main_seg.py --seg_model "$m" --arm "ec$k" --det_ckpt "weights/$det/model_best" --data_path "$DATA_PATH" \
        --cache_dir "$CACHE_DIR" --crop_cache "$RAM/crop_greedyk_$r$CTAG" --seed "$s" --num_workers "$NUM_WORKERS" --name "$name" \
        --output_dir "weights/$name" "${resume[@]}" >> "logs/$name.log" 2>&1 < /dev/null
    rc=$?; exec 7>&-
    say "gpu $gpu end $name, exit $rc"
  done
}
for ((j = 0; j < SLOTS; j++)); do for g in "${GPUS[@]}"; do worker "$g" & sleep 2; done; done; wait
bad=0; for p in "${PLAN[@]}"; do read -r name _ <<< "$p"; finished "$name" || { say "$name NOT finished"; bad=1; }; done
[ "$bad" = 0 ] || { say "some runs failed: relaunch to retry; no evaluation"; exit 1; }

[ -n "${TRAIN_ONLY:-}" ] && { say "training done, no evaluation asked"; exit 0; }

# 5. evaluation together with the existing 10-channel (and, reference recipe, 24-channel) runs; the metrics are CPU-bound, so one
# process per (recipe, model, seed) -> results/seg_greedyk_<recipe>/<model>_s<seed>/; main_greedyk_table.py pools the seeds
i=0
for r in $RECIPES; do for m in $MODELS; do for s in $SEEDS; do
  runs=(); sfx=""; [ "$r" = aug ] && sfx=f
  for k in $KS; do runs+=("seg_${m}_ec${k}${sfx}${TAG}_s$s"); done
  runs+=("seg_${m}_ec10${sfx}${TAG}_s$s"); finished "${runs[-1]}" || { say "${runs[-1]} is not finished: no evaluation"; exit 1; }
  [ "$r" = clean ] && runs+=("seg_${m}_ec24_s$s")
  out=results/seg_greedyk_$r$TAG/${m}_s$s; mkdir -p "$out"
  [ -f "$out/compare.json" ] && continue
  CUDA_VISIBLE_DEVICES=${GPUS[$((i % ${#GPUS[@]}))]} "$PY" -u main_seg_eval.py --runs "${runs[@]}" --runs_per_pass 8 --data_path "$DATA_PATH" \
      --cache_dir "$CACHE_DIR" --out_dir "$out" --num_workers 2 > "logs/seg_eval_greedyk_${r}${TAG}_${m}_s$s.log" 2>&1 < /dev/null &
  i=$((i + 1))
done; done; done; wait
for r in $RECIPES; do say "evaluation $r: $(ls results/seg_greedyk_$r$TAG/*/compare.json 2> /dev/null | wc -l) parts"; done
[ -n "$TAG" ] && { say "queue done"; exit 0; }      # detector seeds: main_greedyk_table.py --det_seeds 42 1 2
"$PY" main_greedyk_table.py --recipes $RECIPES && say "queue done"
