#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' 'Usage: bash evaluate_saved.sh {pufm|pufmpp|pdans} {pugan|pu1k} {4|16} {random|released} [--author] [--cases CSV] [--limit N]'
}

if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# < 4 )); then usage >&2; exit 2; fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=$1 dataset=$2 rate=$3 sampling=$4
shift 4
case "$model" in
    pufm)   run=pufm-S0jStOrc ;;
    pufmpp) run=pufmpp-Jvt2o8So ;;
    pdans)  run=pdans-xfk1KhMY ;;
    *) usage >&2; exit 2 ;;
esac
if [[ ! $dataset =~ ^(pugan|pu1k)$ || ! $rate =~ ^(4|16)$ || ! $sampling =~ ^(random|released)$ ]]; then
    usage >&2
    exit 2
fi

source_run="$root/runs/$run/$dataset"
eval_flags=()
if [[ ${1:-} == --author ]]; then
    if [[ $model != pufm ]]; then
        printf '%s\n' 'The bundled --author checkpoint is available for PUFM only.' >&2
        exit 2
    fi
    weights="$root/src/pufm/pretrained_model/pufm_w_attn.pth"
    shift
else
    weights=$(awk -F, 'NR == 2 {print $2}' "$source_run/training_summary.csv")
fi
while (( $# > 0 )); do
    if (( $# < 2 )); then usage >&2; exit 2; fi
    case "$1" in
        --limit)
            if [[ ! $2 =~ ^[1-9][0-9]*$ ]]; then usage >&2; exit 2; fi
            eval_flags+=(--limit "$2")
            ;;
        --cases)
            if [[ ! -f $2 ]]; then printf 'Case manifest unavailable: %s\n' "$2" >&2; exit 2; fi
            eval_flags+=(--cases "$(realpath -- "$2")")
            ;;
        *) usage >&2; exit 2 ;;
    esac
    shift 2
done
case "$model" in
    pufmpp) eval_flags+=(--cdf "$source_run/schedule/s3/t_sched_cdf.pt") ;;
    pdans)  eval_flags+=(--config "$source_run/train/config.json") ;;
esac

if [[ ! -s $weights ]]; then printf 'Checkpoint unavailable: %s\n' "$weights" >&2; exit 1; fi
if [[ $model == pufmpp && ! -s $source_run/schedule/s3/t_sched_cdf.pt ||
      $model == pdans && ! -s $source_run/train/config.json ]]; then
    printf 'Eval config or schedule unavailable in %s\n' "$source_run" >&2
    exit 1
fi
mkdir -p "$root/diagnostics"
output=$(mktemp -d "$root/diagnostics/eval-$model-$dataset-${rate}x-$sampling-XXXXXX")
printf 'Checkpoint: %s\nResults: %s/metrics.csv\n' "$weights" "$output"

cuda="$root/runtime/cuda-12.8"
exec bash "$root/gpu-lease.sh" "$model" env \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 \
    "PATH=$root/runtime/python/bin:$PATH" "PYTHONPATH=$root/native/$model:$root/compat/pufmpp_patch" \
    "CUDA_HOME=$cuda" "LD_LIBRARY_PATH=$cuda/lib:$cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$root/runtime/python/bin/python3.9" -u "$root/evaluate_model.py" \
    "$model" "$dataset" "$rate" "$weights" "$output" --sampling "$sampling" --seed 21 "${eval_flags[@]}"
