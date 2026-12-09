set -e
echo '>>> /usr/bin/python3 -u train.py --output runs/v1_attn_lr3e-5 --targets attn --rank 7 --lr 3e-5 --prompt p1 --num_gen 8 --prompts_per_step 4 --micro 8 --max_new 128 --temp 1.0 --beta 0 --loss_type dr_grpo --alpha 32 --epochs 1 --save_every 100 --seed 42'
/usr/bin/python3 -u train.py --output runs/v1_attn_lr3e-5 --targets attn --rank 7 --lr 3e-5 --prompt p1 --num_gen 8 --prompts_per_step 4 --micro 8 --max_new 128 --temp 1.0 --beta 0 --loss_type dr_grpo --alpha 32 --epochs 1 --save_every 100 --seed 42
echo '>>> for c in runs/v1_attn_lr3e-5/checkpoint-*; do [ -e "$c" ] || continue; /usr/bin/python3 -u predict.py --adapter $c --prompt p1 --output evals/v1_attn_lr3e-5_$(basename $c).csv; done'
for c in runs/v1_attn_lr3e-5/checkpoint-*; do [ -e "$c" ] || continue; /usr/bin/python3 -u predict.py --adapter $c --prompt p1 --output evals/v1_attn_lr3e-5_$(basename $c).csv; done
echo '>>> /usr/bin/python3 -u predict.py --adapter runs/v1_attn_lr3e-5/adapter --prompt p1 --output evals/v1_attn_lr3e-5_final.csv'
/usr/bin/python3 -u predict.py --adapter runs/v1_attn_lr3e-5/adapter --prompt p1 --output evals/v1_attn_lr3e-5_final.csv
echo JOB_DONE
