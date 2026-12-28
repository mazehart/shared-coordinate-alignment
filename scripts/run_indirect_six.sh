#!/usr/bin/env bash
# Usage: run_indirect_six.sh GPU [--v1] [STAGES...]
# By default update country question 3 on the existing v1 pairs and judge caches.
# --v1 builds the archived six-attribute baseline from the three historical tasks.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SCA_DATA_ROOT:?Set SCA_DATA_ROOT to the directory containing runs/ and configs/}"
gpu_index=${1:?Specify an idle GPU index}
shift
[[ "$gpu_index" =~ ^[0-9]+$ ]]
version=v2
extra=(--country-update)
generator=experiments.indirect_country
if [[ "${1:-}" == --v1 ]]; then
  shift
  version=v1
  extra=()
  generator=experiments.indirect_six
fi
root="$SCA_DATA_ROOT/runs/explore7/indirect_six_$version"
mkdir -p "$root"
python_bin="${PYTHON_BIN:-python3}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
uuid=$(nvidia-smi -i "$gpu_index" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$uuid"
exec 9>>"$root/gpu-$gpu_index.lock"
flock -n 9
if [[ "$#" -eq 0 ]]; then
  set -- plan check llama-8b qwen3-8b glm4-9b validate qwen olmo merge report
fi
for stage in "$@"; do
  gpu=0
  case "$stage" in
    plan) if [[ "$version" == v1 ]]; then cmd=(experiments.indirect_plan)
          else cmd=("$generator" plan); fi ;;
    check) cmd=("$generator" check) ;;
    llama-8b|qwen3-8b|glm4-9b) cmd=("$generator" "$stage"); gpu=1 ;;
    validate) cmd=(experiments.judge_six check "${extra[@]}") ;;
    qwen|olmo) cmd=(experiments.judge_six "$stage" "${extra[@]}"); gpu=1 ;;
    merge) cmd=(experiments.judge_six merge "${extra[@]}") ;;
    report) cmd=(tools.indirect_six_report "${extra[@]}") ;;
    *) echo "Unknown stage: $stage" >&2; exit 1 ;;
  esac
  exec 8>>"$root/$stage.lock"
  flock -n 8
  if [[ "$gpu" == 1 && -s "$root/$stage.done" ]]; then
    echo "$(date -Is) completed earlier $stage"
    exec 8>&-
    continue
  fi
  if [[ "$gpu" == 1 ]]; then
    procs=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
    used=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)
    if [[ -n "$procs" || "$used" -ge 1000 ]]; then
      echo "$(date -Is) GPU $gpu_index occupied; paused before $stage" >&2
      exit 2
    fi
  fi
  echo "$(date -Is) start $stage GPU=$gpu_index"
  echo "$(date -Is) start $stage GPU=$gpu_index" >>"$root/$stage.log"
  if "$python_bin" -Bu -m "${cmd[@]}" >>"$root/$stage.log" 2>&1; then
    date -Is >"$root/$stage.done"
    echo "$(date -Is) done $stage"
  else
    echo "$(date -Is) failed $stage" >&2
    tail -n 20 "$root/$stage.log" >&2
    exit 1
  fi
  exec 8>&-
  if [[ "$gpu" == 1 ]]; then sleep 2; fi
done
