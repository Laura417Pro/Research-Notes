set -ex
for ds in pugan pu1k; do
python -u eval_pufm.py --model pufm_w_attn --dataset "$ds" --test_input_path "$R/$ds/input" --test_gt_path "$R/$ds/truth" --up_rate 4 --ckpt_folder "$D" --save_dir "$D/$ds" > "$D/$ds.log" 2>&1
done
