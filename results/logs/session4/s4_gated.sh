set -e
echo '>>> /usr/bin/python3 -u probe.py --prompt p2 --output probes/base_p2'
/usr/bin/python3 -u probe.py --prompt p2 --output probes/base_p2
echo '>>> /usr/bin/python3 -u probe.py --prompt p1 --output probes/base_p1'
/usr/bin/python3 -u probe.py --prompt p1 --output probes/base_p1
echo '>>> /usr/bin/python3 -u train.py --output runs/s4_gated --split_bonus 0.2 --temp 1.0 --prompt p2 --exclude_csv holdout.csv --reward split --copy_guard --format_credit 0.1 --num_gen 8 --prompts_per_step 4 --epochs 1 --targets attn --rank 7 --alpha 32 --lr 3e-5 --max_new 128 --beta 0 --loss_type dr_grpo --micro 8 --save_every 100 --seed 42'
/usr/bin/python3 -u train.py --output runs/s4_gated --split_bonus 0.2 --temp 1.0 --prompt p2 --exclude_csv holdout.csv --reward split --copy_guard --format_credit 0.1 --num_gen 8 --prompts_per_step 4 --epochs 1 --targets attn --rank 7 --alpha 32 --lr 3e-5 --max_new 128 --beta 0 --loss_type dr_grpo --micro 8 --save_every 100 --seed 42
echo '>>> for c in runs/s4_gated/checkpoint-*; do [ -e "$c" ] || continue; /usr/bin/python3 -u predict.py --adapter $c --prompt p2 --output evals/s4_gated_$(basename $c).csv && /usr/bin/python3 -u predict.py --adapter $c --prompt p2 --data holdout.csv --output evals/s4_gated_$(basename $c)__hold.csv; done'
for c in runs/s4_gated/checkpoint-*; do [ -e "$c" ] || continue; /usr/bin/python3 -u predict.py --adapter $c --prompt p2 --output evals/s4_gated_$(basename $c).csv && /usr/bin/python3 -u predict.py --adapter $c --prompt p2 --data holdout.csv --output evals/s4_gated_$(basename $c)__hold.csv; done
echo '>>> /usr/bin/python3 -u predict.py --adapter runs/s4_gated/adapter --prompt p2 --output evals/s4_gated_final.csv && /usr/bin/python3 -u predict.py --adapter runs/s4_gated/adapter --prompt p2 --data holdout.csv --output evals/s4_gated_final__hold.csv'
/usr/bin/python3 -u predict.py --adapter runs/s4_gated/adapter --prompt p2 --output evals/s4_gated_final.csv && /usr/bin/python3 -u predict.py --adapter runs/s4_gated/adapter --prompt p2 --data holdout.csv --output evals/s4_gated_final__hold.csv
echo JOB_DONE
