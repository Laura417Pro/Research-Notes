#!/usr/bin/env bash
set -euo pipefail

bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python=${PUFM_PYTHON:-"$HOME/Project/PUFM/.envs/pufm39/bin/python"}
project=${PUFM_ROOT:-"$HOME/Project/PUFM++/Enhanced_PUFM-main"}
deps="$bundle/site"
export PIP_NO_INDEX=1
export PYTHONPATH="$deps"
export PYTHONNOUSERSITE=1

if [[ ${1:-} == setup ]]; then
    (cd "$bundle" && sha256sum -c SHA256SUMS)
    "$python" -m pip install --no-index --no-deps --target "$deps" "$bundle"/wheels/*.whl
    "$python" -c 'import torch, torchvision, timm; print("torch", torch.__version__, "torchvision", torchvision.__version__, "timm", timm.__version__)'
    exit
fi

exec "$python" -u "$bundle/reproduce.py" --project "$project" "$@"
