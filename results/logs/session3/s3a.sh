set -e
echo '>>> /usr/bin/python3 -u train.py --output runs/s3a_stage1 --prompt p2 --reward split --split_bonus 0 --copy_guard --num_gen 8 --prompts_per_step 4 --steps 100 --targets attn --rank 7 --alpha 32 --lr 3e-5 --max_new 128 --temp 1.0 --beta 0 --loss_type dr_grpo --micro 8 --save_every 100 --seed 42 || (touch logs/s3a_stage1.failed; exit 1)'
/usr/bin/python3 -u train.py --output runs/s3a_stage1 --prompt p2 --reward split --split_bonus 0 --copy_guard --num_gen 8 --prompts_per_step 4 --steps 100 --targets attn --rank 7 --alpha 32 --lr 3e-5 --max_new 128 --temp 1.0 --beta 0 --loss_type dr_grpo --micro 8 --save_every 100 --seed 42 || (touch logs/s3a_stage1.failed; exit 1)
echo '>>> /usr/bin/python3 -u predict.py --adapter runs/s3a_stage1/adapter --prompt p2 --output evals/s3a_stage1_final.csv'
/usr/bin/python3 -u predict.py --adapter runs/s3a_stage1/adapter --prompt p2 --output evals/s3a_stage1_final.csv
echo '>>> /usr/bin/python3 -u train.py --output runs/s3a --init_adapter runs/s3a_stage1/adapter --split_bonus 0.2 --num_gen 16 --prompts_per_step 2 --prompt p2 --mix mulsub=3,submul=0.5,mul1=0.5,addmul=0.25,add=0.15,sub=0.15 --reward split --format_credit 0 --copy_guard --epochs 1 --targets attn --rank 7 --alpha 32 --lr 3e-5 --max_new 128 --temp 1.0 --beta 0 --loss_type dr_grpo --micro 8 --save_every 100 --seed 42'
/usr/bin/python3 -u train.py --output runs/s3a --init_adapter runs/s3a_stage1/adapter --split_bonus 0.2 --num_gen 16 --prompts_per_step 2 --prompt p2 --mix mulsub=3,submul=0.5,mul1=0.5,addmul=0.25,add=0.15,sub=0.15 --reward split --format_credit 0 --copy_guard --epochs 1 --targets attn --rank 7 --alpha 32 --lr 3e-5 --max_new 128 --temp 1.0 --beta 0 --loss_type dr_grpo --micro 8 --save_every 100 --seed 42
echo '>>> for c in runs/s3a/checkpoint-*; do [ -e "$c" ] || continue; /usr/bin/python3 -u predict.py --adapter $c --prompt p2 --output evals/s3a_$(basename $c).csv; done'
for c in runs/s3a/checkpoint-*; do [ -e "$c" ] || continue; /usr/bin/python3 -u predict.py --adapter $c --prompt p2 --output evals/s3a_$(basename $c).csv; done
echo '>>> /usr/bin/python3 -u predict.py --adapter runs/s3a/adapter --prompt p2 --output evals/s3a_final.csv'
/usr/bin/python3 -u predict.py --adapter runs/s3a/adapter --prompt p2 --output evals/s3a_final.csv
echo JOB_DONE
