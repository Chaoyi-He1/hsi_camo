#!/usr/bin/env bash
# PCA control in the final recipe: Stage-1 detectors on the 133 cube bands whitened to their top-10 principal directions
# (--raw-bands --pca-channels 10) with exactly the switches of the 10-channel EC detectors sel10g_aug_A (scale / photometric jitter +
# weight EMA), so that the two differ in the input alone. rawpca10_A (bash_files/launch_rawpca_seeds_queue.sh) is the same input in
# the reference recipe.
#   rawpca10_aug_A, rawpca10_aug_A_s1, rawpca10_aug_A_s2   (seeds 42, 1, 2), one background process per run and GPU; finished runs are skipped
#   GPUS="1 2 3" bash bash_files/launch_rawpca_matched_det.sh      # logs logs/<run>.log, pids logs/<run>.pid
# CACHE_DIR should be a RAM copy of "Raw data/cache_fp16" (181 GB), as for bash_files/launch_greedyk_det.sh.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
PY=${PY:-$HOME/envs/hsi_camo/bin/python}
DATA_PATH=${DATA_PATH:-$(readlink -f "../Raw data")}
CACHE_DIR=${CACHE_DIR:-/dev/shm/${USER}_hsi_camo/cache_fp16}
GPUS=(${GPUS:-1 2 3})
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
finished() { [ -f "weights/$1/results_$1.txt" ] && grep -q '"final": true' "weights/$1/results_$1.txt"; }
mkdir -p logs; i=0
for d in ${DET_SEEDS:-42 1 2}; do
  name=rawpca10_aug_A; [ "$d" = 42 ] || name=${name}_s$d; gpu=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i + 1))
  finished "$name" && { echo "$name done"; continue; }
  [ -f "logs/$name.pid" ] && kill -0 "$(cat "logs/$name.pid")" 2> /dev/null && { echo "$name running"; continue; }
  mkdir -p "weights/$name"
  CUDA_VISIBLE_DEVICES=$gpu setsid nohup "$PY" -u main_det.py --session A --raw-bands --pca-channels 10 --read_noise_db 0 --seed "$d" --name "$name" \
      --output-dir "weights/$name" --data-path "$DATA_PATH" --cache-dir "$CACHE_DIR" --epochs 100 --batch_size 2 --accumulate 4 \
      --num_workers "${NUM_WORKERS:-6}" --aug_scale 0.67 1.5 --aug_gain 0.2 --aug_tilt 0.1 --ema > "logs/$name.log" 2>&1 < /dev/null &
  echo $! > "logs/$name.pid"; echo "$name seed $d gpu $gpu pid $!"
done
