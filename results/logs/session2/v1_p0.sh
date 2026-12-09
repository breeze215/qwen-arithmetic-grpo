set -e
echo '>>> /usr/bin/python3 -u train.py --output runs/v1_p0 --prompt p0 --num_gen 8 --prompts_per_step 4 --targets attn --rank 7 --alpha 32 --lr 3e-5 --max_new 128 --temp 1.0 --beta 0 --loss_type dr_grpo --micro 8 --epochs 1 --save_every 100 --seed 42'
/usr/bin/python3 -u train.py --output runs/v1_p0 --prompt p0 --num_gen 8 --prompts_per_step 4 --targets attn --rank 7 --alpha 32 --lr 3e-5 --max_new 128 --temp 1.0 --beta 0 --loss_type dr_grpo --micro 8 --epochs 1 --save_every 100 --seed 42
echo '>>> for c in runs/v1_p0/checkpoint-*; do [ -e "$c" ] || continue; /usr/bin/python3 -u predict.py --adapter $c --prompt p0 --output evals/v1_p0_$(basename $c).csv; done'
for c in runs/v1_p0/checkpoint-*; do [ -e "$c" ] || continue; /usr/bin/python3 -u predict.py --adapter $c --prompt p0 --output evals/v1_p0_$(basename $c).csv; done
echo '>>> /usr/bin/python3 -u predict.py --adapter runs/v1_p0/adapter --prompt p0 --output evals/v1_p0_final.csv'
/usr/bin/python3 -u predict.py --adapter runs/v1_p0/adapter --prompt p0 --output evals/v1_p0_final.csv
echo JOB_DONE
