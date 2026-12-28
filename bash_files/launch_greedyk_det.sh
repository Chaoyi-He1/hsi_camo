#!/usr/bin/env bash
# Channel-count study (2026-12-27): Stage-1 detectors on the first K voltages of the nested greedy order, K = 1 3 4 7 15 20,
# in the two recipes the 10-channel results exist in:
#   sel<K>g_clean_A  the reference recipe (= sel10g_clean_A, bash_files/launch_sel_followup.sh): no read noise, whitening to K channels
#   sel<K>g_aug_A    the final recipe (= sel10g_aug_A, bash_files/launch_aug_queue.sh): + scale / photometric jitter + weight EMA
# DET_SEEDS="1 2" trains further detector seeds, named <run>_s<seed> as sel10g_aug_A_s1 / _s2 (default 42 = main_det's default, no suffix).
# One background process per run, PER_GPU runs on each GPU of GPUS; a run with a 'final' line is skipped.
#   GPUS="1 2 3 4 5 6" bash bash_files/launch_greedyk_det.sh      # logs logs/<run>.log, pids logs/<run>.pid; LIST_ONLY=1 prints the plan
# CACHE_DIR should be a RAM copy of "Raw data/cache_fp16" (181 GB; make it before the launch, delete it after the study): twelve jobs
# stream ~0.14 TB per epoch each.
SELF=$(readlink -f "$0")
cd "$(dirname "$SELF")/.." || exit 1
PY=${PY:-$HOME/envs/hsi_camo/bin/python}
DATA_PATH=${DATA_PATH:-$(readlink -f "../Raw data")}
CACHE_DIR=${CACHE_DIR:-/dev/shm/${USER}_hsi_camo/cache_fp16}
GPUS=(${GPUS:-1 2 3 4 5 6})
KS=${KS:-1 3 4 7 15 20}
RECIPES=${RECIPES:-clean aug}
DET_SEEDS=${DET_SEEDS:-42}
NUM_WORKERS=${NUM_WORKERS:-6}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
# greedy order of main_select_voltages.py --k 24 (docs/paper/figure_data/voltage_selection.json); its first 10 are the 10-channel set
GREEDY24=(1.75 -0.44 1.36 0.48 -0.65 -0.36 1.70 0.01 -0.86 1.45 0.37 2.34 -0.31 1.65 -1.00 -0.60 2.50 1.60 0.19 -0.91 1.80 2.29 1.31 0.53)
AUG="--aug_scale 0.67 1.5 --aug_gain 0.2 --aug_tilt 0.1 --ema"
finished() { [ -f "weights/$1/results_$1.txt" ] && grep -q '"final": true' "weights/$1/results_$1.txt"; }
mkdir -p logs
i=0
for d in $DET_SEEDS; do for r in $RECIPES; do for k in $KS; do
  name=sel${k}g_${r}_A; [ "$d" = 42 ] || name=${name}_s$d; gpu=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i + 1))
  if finished "$name"; then echo "$name done"; continue; fi
  if [ -f "logs/$name.pid" ] && kill -0 "$(cat "logs/$name.pid")" 2> /dev/null; then echo "$name running, pid $(cat "logs/$name.pid")"; continue; fi
  extra=""; [ "$r" = aug ] && extra=$AUG
  volts=("${GREEDY24[@]:0:$k}")
  echo "$name seed $d gpu $gpu: ${volts[*]} $extra"
  [ -n "${LIST_ONLY:-}" ] && continue
  mkdir -p "weights/$name"
  CUDA_VISIBLE_DEVICES=$gpu setsid nohup "$PY" -u main_det.py --session A --seed "$d" --read_noise_db 0 --name "$name" --output-dir "weights/$name" \
      --data-path "$DATA_PATH" --cache-dir "$CACHE_DIR" --epochs 100 --batch_size 2 --accumulate 4 --num_workers "$NUM_WORKERS" \
      --filter-select manual --filter-voltages "${volts[@]}" --pca-channels "$k" $extra > "logs/$name.log" 2>&1 < /dev/null &
  echo $! > "logs/$name.pid"
done; done; done
