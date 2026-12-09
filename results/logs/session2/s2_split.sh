set -e
echo '>>> /usr/bin/python3 -u predict.py --prompt p2 --output evals/base_p2_128.csv'
/usr/bin/python3 -u predict.py --prompt p2 --output evals/base_p2_128.csv
echo '>>> /usr/bin/python3 -u train.py --output runs/s2_split --reward split --num_gen 16 --prompts_per_step 2 --prompt p2 --mix mulsub=3,submul=0.5,mul1=0.5,addmul=0.25,add=0.15,sub=0.15 --targets attn --rank 7 --alpha 32 --lr 3e-5 --max_new 128 --temp 1.0 --beta 0 --loss_type dr_grpo --micro 8 --epochs 1 --save_every 100 --seed 42'
/usr/bin/python3 -u train.py --output runs/s2_split --reward split --num_gen 16 --prompts_per_step 2 --prompt p2 --mix mulsub=3,submul=0.5,mul1=0.5,addmul=0.25,add=0.15,sub=0.15 --targets attn --rank 7 --alpha 32 --lr 3e-5 --max_new 128 --temp 1.0 --beta 0 --loss_type dr_grpo --micro 8 --epochs 1 --save_every 100 --seed 42
echo '>>> for c in runs/s2_split/checkpoint-*; do [ -e "$c" ] || continue; /usr/bin/python3 -u predict.py --adapter $c --prompt p2 --output evals/s2_split_$(basename $c).csv; done'
for c in runs/s2_split/checkpoint-*; do [ -e "$c" ] || continue; /usr/bin/python3 -u predict.py --adapter $c --prompt p2 --output evals/s2_split_$(basename $c).csv; done
echo '>>> /usr/bin/python3 -u predict.py --adapter runs/s2_split/adapter --prompt p2 --output evals/s2_split_final.csv'
/usr/bin/python3 -u predict.py --adapter runs/s2_split/adapter --prompt p2 --output evals/s2_split_final.csv
echo JOB_DONE
