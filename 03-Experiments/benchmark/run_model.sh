#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python="$root/runtime/python/bin/python3.9"
dataset_root="$root/../dataset"
model=${1:?model}
run=${2:?output directory}
patch="$root/compat/pufmpp_patch"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONNOUSERSITE=1
export PATH="$root/runtime/python/bin:$PATH"
export PYTHONPATH="$root/native/$model:$patch"
export CUDA_HOME="$root/runtime/cuda-12.8"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

latest() {
    local weights
    weights=$(find "$1" -type f -name "$2" | sort -V | tail -n1)
    [[ -s $weights ]] || { printf 'No checkpoint for %s\n' "$1" >&2; return 1; }
    printf '%s\n' "$weights"
}

train_small_model() {
    "$python" -u "$root/train_model.py" "$model" "$@"
}

enhanced() {
    "$python" -u "$patch/reproduce.py" --project "$root/src/pufmpp" "$@"
}

h5_for() {
    if [[ $1 == pugan ]]; then
        printf '%s\n' "$dataset_root/PUGAN_poisson_256_poisson_1024.h5"
    else
        printf '%s\n' "$dataset_root/PU1K/train/pu1k_poisson_256_poisson_1024_pc_2500_patch50_addpugan.h5"
    fi
}

train_enhanced() {
    local dataset=$1 directory=$2
    shift 2
    local h5 stage1 stage2
    h5=$(h5_for "$dataset")
    enhanced stage1 --dataset "$dataset" --h5 "$h5" --out "$directory/stage1" "$@"
    stage1=$(latest "$directory/stage1" 'ckpt-epoch-*.pth')
    enhanced stage2 --dataset "$dataset" --h5 "$h5" --out "$directory/stage2" --checkpoint "$stage1" "$@"
    stage2=$(latest "$directory/stage2" 'ckpt-epoch-*.pth')
    enhanced schedule --dataset "$dataset" --h5 "$h5" --out "$directory/schedule" --checkpoint "$stage2" "$@"
}

evaluate() {
    "$python" -u "$root/evaluate_model.py" "$model" "$@"
}

printf 'Run %s model %s on %s\n' "$run" "$model" "${CUDA_VISIBLE_DEVICES:?GPU lease required}"
start=$(date +%s)
if [[ $model == pufmpp ]]; then
    train_enhanced pugan "$run/smoke" --batch-size 32 --epochs 1 --sample-limit 32 --val-limit 1 --num-workers 0
    checkpoint=$(latest "$run/smoke/stage2" 'ckpt-epoch-*.pth')
    evaluate pugan 4 "$checkpoint" "$run/smoke/eval" --cdf "$run/smoke/schedule/s3/t_sched_cdf.pt" --limit 1
else
    train_small_model pugan "$run/smoke/train" --smoke
    flags=()
    if [[ $model == pdans ]]; then
        checkpoint=$(latest "$run/smoke/train" 'pointnet_ckpt_*.pkl')
        flags+=(--config "$run/smoke/train/config.json")
    else
        checkpoint=$(latest "$run/smoke/train" 'ckpt-epoch-*.pth')
    fi
    evaluate pugan 4 "$checkpoint" "$run/smoke/eval" "${flags[@]}" --limit 1
fi
printf 'Smoke test passed at %s\n' "$(date -Is)"

for dataset in pugan pu1k; do
    out="$run/$dataset"
    mkdir -p "$out"
    flags=()
    start=$(date +%s)
    case $model in
        pufm)
            train_small_model "$dataset" "$out/train"
            checkpoint=$(latest "$out/train" 'ckpt-epoch-*.pth')
            ;;
        pufmpp)
            train_enhanced "$dataset" "$out"
            checkpoint=$(latest "$out/stage2" 'ckpt-epoch-*.pth')
            flags+=(--cdf "$out/schedule/s3/t_sched_cdf.pt")
            ;;
        pdans)
            train_small_model "$dataset" "$out/train"
            checkpoint=$(latest "$out/train" 'pointnet_ckpt_*.pkl')
            flags+=(--config "$out/train/config.json")
            ;;
    esac
    printf 'seconds,checkpoint,bytes\n%s,%s,%s\n' "$(( $(date +%s) - start ))" "$checkpoint" "$(stat -c %s "$checkpoint")" > "$out/training_summary.csv"
    for rate in 4 16; do
        for protocol in released random; do
            evaluate "$dataset" "$rate" "$checkpoint" "$out/eval-${rate}x-$protocol" "${flags[@]}" --sampling "$protocol"
            if [[ $dataset == pugan && $rate == 4 && $protocol == released ]]; then
                directory="$out/eval-4x-released"
                nohup flock "$root/locks/surface-cpu" "$python" -u "$root/surface_uniformity.py" \
                    "$root/runtime/native-surface/evaluation" "$dataset_root/PU-GAN/test" \
                    "$directory/predictions" "$directory/surface_uniformity.csv" \
                    8>&- 9>&- > "$directory/surface_uniformity.log" 2>&1 < /dev/null &
            fi
        done
    done
    if [[ $dataset == pugan ]]; then
        for noise in gaussian uniform laplace; do
            levels=(0.05 0.1)
            if [[ $noise == gaussian ]]; then levels=(0.01 0.02 "${levels[@]}"); fi
            for level in "${levels[@]}"; do
                evaluate "$dataset" 4 "$checkpoint" "$out/eval-4x-$noise-$level" "${flags[@]}" --noise "$noise" --noise-scale "$level"
            done
        done
    fi
done
