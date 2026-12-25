set -euo pipefail
D=$(dirname "$0")
trap 'echo $? > "$D/status"' EXIT
root="$PWD"
source <(sed -n '5,15p' run_model.sh | grep -v -E '^(model|run)=' | sed 's@native/$model@native/pufm@')
ckpt=$(realpath ../PUFM/training/pu1k-4x-EmMVH1/output/*/ckpt/final-epoch-500.pth)
sha256sum "$ckpt" evaluate_model.py point_metrics.py src/pufm/eval_pufm.py src/pufm/models/diffusion.py >"$D/sha256.txt"
for ds in pugan pu1k;do
 "$python" -u evaluate_model.py pufm "$ds" 4 "$ckpt" "$D/$ds" --sampling released --seed 21 >"$D/$ds.log" 2>&1
 tail -1 "$D/$ds/metrics.csv"
done
