set -e
cd "$(dirname "$0")/src"
source "$HOME/Project/PUFM/activate-pufm.sh"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
trap 'echo $? > ../exit.status' EXIT
python -u train_pufm.py
