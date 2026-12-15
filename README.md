# Teaching Qwen2.5-0.5B to Split Multiplications with LoRA and GRPO

NYU Tandon Deep Learning (Fall 2026), Project 2

**Team sharks:** Uvindu Salgado (uis202@nyu.edu) and Michael Wang (mzw2010@nyu.edu)
Kaggle competition: *NYU Tandon Deep Learning F26 - Project 2* (arithmetic reasoning with LoRA and GRPO)
Report: [`report/report.pdf`](report/report.pdf)

We improve Qwen2.5-0.5B-Instruct on integer arithmetic with a LoRA adapter of **946,176 trainable parameters** (rank 7 on
the query, key, value and output projections of all 24 layers), trained only with GRPO on the 1,800 training questions.
The base model's weights stay frozen. We did not use any supervised fine tuning, so there is no SFT result to report.

| Submission | Model | Parameters | Validation (300) | Held out training questions (300) | Kaggle public | Kaggle private |
|---|---|---|---|---|---|---|
| **M2** | `d6_refilt`: two rounds of filtering by pass rate | 946,176 | 98.7% | 99.3% | 98.3% | 98.3% |
| **M3** | `t7_T13` step 100: sampling temperature 1.3 | 946,176 | 99.3% | 98.7% | 97.8% | **98.8%** |
| frozen base model | starter prompt, no adapter | 0 | 46.3% | | | |
| supplied GRPO baseline | `baseline.py`, 150 steps | 540,672 | 47.0% | | | |

**Final result:** a private score of 98.81% (M3, 415 of 420), 49th of 75 teams and up 7 places from 56th on the public
leaderboard. Every submission's public and private score is in [`results/leaderboard.csv`](results/leaderboard.csv).

Both final models get 594 of the 600 questions they never trained on (validation plus `holdout.csv`). Each gets 6 wrong,
all of them `a * b - c` questions, and 11 of those 12 answers are off by exactly 10 or 100. In 10 of them the model splits
the multiplication correctly and then drops a carry or borrow in the last addition or subtraction, and in the other 2 one
of the partial products is wrong. All 39 training runs, including the ones that failed, are in
[`results/runs.csv`](results/runs.csv) and in the report.

**The two changes that mattered most:**

1. **A worked example in the prompt.** With the same GRPO settings, it raised validation accuracy from 54% to 94%.
2. **A small extra reward for splitting a two digit multiplication into tens and ones.** It raised accuracy on
   `a * b - c` from about 59% to 90% on unseen questions, but only when we gave it to every completion that split the
   multiplication. When we gave it only to completions that also ended in a valid answer line, the model never learned
   to split.

## What's in this repository

| Path | Contents |
|---|---|
| `results.ipynb` | **Start here.** Prints the parameter counts, the main comparison, every run, the controlled variations, the successes and failures and how we chose our two final submissions, and makes every figure. Section 8 runs inference again from the saved adapters and checks it against our logged predictions and submitted files. Our own Kaggle T4 run of it is saved in `results/gpu_rerun/` (every completion matched, and all 600 test answers matched both submissions), and without a GPU the notebook checks those files instead. |
| `predict.py` | **The exact inference script** we used for every submission: one greedy completion, at most 128 new tokens, a fixed prompt and the starter parser. |
| `train.py` | LoRA and GRPO training (TRL 0.18.1). Every option we used is a command line flag. |
| `reward.py`, `baseline.py` | The supplied parser, reward and baseline, unchanged. |
| `prompts.py`, `shaping.py`, `common.py` | The prompts, the check for a split and the extra rewards, and model loading with our LoRA settings. |
| `make_holdout.py`, `holdout.csv` | The 300 training questions (50 per question type) we kept out of training as a second evaluation set. |
| `passrate.py`, `make_filtered.py`, `probe.py` | Sampling each training question many times to measure how often the model gets it right (used for filtering), and how often a model splits. |
| `adapters/` | The final adapters (`m2_d6_refilt`, `m3_t7_T13_ckpt100`), the adapters they were trained from, the other submitted adapters and the supplied baseline. `adapters/adapters.csv` lists their hashes and parameter counts. |
| `kaggle_runs/` | Every Kaggle notebook with its full output, numbered by session in the order we ran them. |
| `history/` | The code exactly as each session ran it. The final versions in the root can reproduce every run. |
| `results/` | `runs.csv` (every run, its settings and scores), `evals.csv` (190 evaluations), `leaderboard.csv`, the training history of each run, job logs, every prediction, the filtering data and the submitted CSV files. |
| `figures/` | The figures made by `results.ipynb`, as PDF and PNG. |
| `report/` | The LaTeX source and PDF of the report. |

## Quick start

```bash
git clone https://github.com/breeze215/qwen-arithmetic-grpo.git
cd qwen-arithmetic-grpo
pip install -r requirements.txt

# Competition data. You need a Kaggle account that has joined the competition; the data isn't included here.
kaggle competitions download -c nyu-dl-f26-project-2
unzip nyu-dl-f26-project-2.zip -d data      # data/ should now have train.csv, validation.csv, test.csv, sample_submission.csv

# The two submissions (GPU, about a minute each on a T4)
python predict.py --adapter adapters/m2_d6_refilt      --prompt p2 --data data/test.csv --output submission_m2.csv
python predict.py --adapter adapters/m3_t7_T13_ckpt100 --prompt p2 --data data/test.csv --output submission_m3.csv

# Everything in the report
jupyter nbconvert --to notebook --execute --inplace results.ipynb
```

`predict.py` loads Qwen2.5-0.5B-Instruct in float16 on a T4 (bfloat16 on newer GPUs) and decodes greedily with the
model's default generation settings, which include a repetition penalty of 1.1. We used the same settings for every
model, including the supplied baseline. Turning the penalty off didn't change a single word of M1's output on the 600
unseen questions (`ref_c5_hard_rep1` in `results/evals.csv`). Keep the default `--batch 32` when reproducing, since
padding in float16 can occasionally change a greedy choice.

## Reproducing the training runs

Every run used one NVIDIA T4 on Kaggle (float16, TRL 0.18.1, Transformers 4.52.4, PEFT 0.15.2), usually with two runs
sharing a GPU, so the training times in `results/runs.csv` include that sharing. Start by creating the held out set
with `python make_holdout.py`, which uses seed 0 and reproduces `holdout.csv`. The saved adapters reproduce our
predictions exactly.

**M2 and M3** both come from `s4_ungated`, the first model that learned to split, by way of M1 (`c5_hard`):

```bash
# 1. s4_ungated (session 4, about 56 min): extra reward for splitting, paid to every completion that splits. Submission 4.
python train.py --output runs/s4_ungated --prompt p2 --exclude_csv holdout.csv --reward split --split_bonus 0.2 --ungated \
  --copy_guard --format_credit 0.1 --num_gen 8 --prompts_per_step 4 --epochs 1 --targets attn --rank 7 --alpha 32 \
  --lr 3e-5 --temp 1.0 --max_new 128 --beta 0 --loss_type dr_grpo --micro 8 --save_every 100 --seed 42

# 2. M1 = c5_hard (session 6, about 73 min): keep training on data weighted toward the hard question types
python train.py --output runs/c5_hard --init_adapter runs/s4_ungated/adapter --mix mulsub=3,submul=1.5,add=0.5,sub=0.5 \
  --lr 1e-5 --format_credit 0 --epochs 1 --seed 43 --prompt p2 --exclude_csv holdout.csv --reward split --split_bonus 0.2 \
  --ungated --copy_guard --temp 1.0 --max_new 128 --beta 0 --loss_type dr_grpo --num_gen 8 --prompts_per_step 4 --micro 8 --save_every 100

# 3a. M2 = d6_refilt (session 7): keep only the training questions M1 gets right in some but not all of 16 samples,
#     train on them, then do it again
python passrate.py --adapter runs/c5_hard/adapter --prompt p2 --exclude_csv holdout.csv --k 16 --output filt/r0_shard0.csv --shard 0 --num_shards 2
python passrate.py --adapter runs/c5_hard/adapter --prompt p2 --exclude_csv holdout.csv --k 16 --output filt/r0_shard1.csv --shard 1 --num_shards 2
python make_filtered.py --passrates filt/r0_shard0.csv filt/r0_shard1.csv --merged filt/r0_passrates.csv --output filt/r0_train.csv
R="--prompt p2 --reward split --split_bonus 0.2 --ungated --copy_guard --format_credit 0 --temp 1.0 --max_new 128 --beta 0 \
   --loss_type dr_grpo --num_gen 16 --prompts_per_step 2 --micro 8 --lr 1e-5 --exclude_csv holdout.csv --seed 44"
python train.py --output runs/d6_refilt_r1 --init_adapter runs/c5_hard/adapter --data filt/r0_train.csv --steps 150 --save_every 50 $R
python passrate.py --adapter runs/d6_refilt_r1/adapter --prompt p2 --exclude_csv holdout.csv --k 16 --output filt/r1_shard0.csv --shard 0 --num_shards 1
python make_filtered.py --passrates filt/r1_shard0.csv --merged filt/r1_passrates.csv --output filt/r1_train.csv
python train.py --output runs/d6_refilt --init_adapter runs/d6_refilt_r1/adapter --data filt/r1_train.csv --steps 150 --save_every 50 $R
# M2 is runs/d6_refilt/adapter

# 3b. M3 = t7_T13 step 100 (session 8): keep training M1 on all training questions, sampling at temperature 1.3
python train.py --output runs/t7_T13 --init_adapter runs/c5_hard/adapter --data train.csv --prompt p2 --steps 300 --save_every 100 \
  --reward split --split_bonus 0.2 --ungated --copy_guard --format_credit 0 --temp 1.3 --max_new 128 --beta 0 --loss_type dr_grpo \
  --num_gen 16 --prompts_per_step 2 --micro 8 --lr 1e-5 --exclude_csv holdout.csv --seed 44
# M3 is runs/t7_T13/checkpoint-100
```

In the notebooks for sessions 6 to 8, the starting adapters are in `init/` instead of `runs/`. They are the same files,
and `adapters/adapters.csv` lists their SHA-256 hashes for verification. The supplied baseline is
`python baseline.py train --steps 150 --output runs/baseline`.

**Every other run.** Each notebook in `kaggle_runs/` writes out its job scripts before running them. They are saved in
`results/logs/<session>/<job>.sh` with the exact commands, and the settings and scores of all 39 runs are in
`results/runs.csv`.

| Session | Notebook | What we tried | Result |
|---|---|---|---|
| 1 | `01_session1_baselines_first_grpo` | the base model and the supplied baseline; our first GRPO runs with a worked example in the prompt; adapter placement and learning rate | 94.3% on validation (submission 1) |
| 2 | `02_session2_split_bonus_collapse` | new prompt p2 with an extra reward for splitting, on data weighted toward `a * b - c` | every model ended up copying the example's answer (submission 2 scored 0) |
| 3 | `03_session3_two_stage` | learning the format first, then adding the extra reward | the model never split, so the reward was never paid (submission 3) |
| 4 | `04_session4_ungated_split_bonus` | the extra reward from step 0, paid to every split or only to splits with a valid answer line; the held out set | paid to every split: 94% of `a * b - c` answers split, 587 of 600 (submission 4) |
| 5 | `05_session5_continue_and_seeds` | more training on the session 4 model; seeds 1 and 2 from the base model | seed 2: 591 of 600 (submission 5); seed 1 never learned to split |
| 6 | `06_session6_hard_reweighting` | more training at learning rate 1e-5 on data weighted toward hard types; seed 7 | 592 of 600 (M1) |
| 7 | `07_session7_passrate_filtering` | training only on questions the model sometimes gets wrong; prompt p3 with smaller steps | 594 of 600 (M2) |
| 8 | `08_session8_sampling_temperature` | sampling temperatures 1.0, 1.15, 1.3 and 1.6 | 594 of 600 (M3) |
| 9 | `09_session9_small_steps_and_mulsub_only` | an extra reward for smaller addition steps; training on `a * b - c` only with groups of 16 | 594 of 600 at best, no improvement |

## Training setup

**Prompt (p2).** The question, an instruction to write one operation per line and to split a two digit multiplication
into tens and ones, and one worked example. The example is the training question `train_0005`, which we never trained on.

**Reward.** 1.0 for a correct answer and 0 for an answer the parser can't read. A wrong answer that parses gets 0.1 when
training from the base model, which teaches the format, and 0 when training an already trained model further. On top of
that, a completion gets 0.2 if it rewrites the two digit multiplication as smaller products (for example `76 * 90` and
`76 * 2`), whether or not its last line parses. A wrong answer equal to a number from the worked example gets 0, so the
model can't score by copying the example. Correctness is checked only against the training labels, and `shaping.py`
only reads the question and the completion as text, without doing any arithmetic.

**GRPO.** Dr. GRPO loss with no KL penalty, groups of 8 or 16 completions sampled at temperature 1.0 (1.3 for M3), at
most 128 completion tokens, and a constant learning rate after 10 warmup steps (3e-5 from the base model, 1e-5 when
training further). LoRA rank 7, alpha 32, no dropout.

## Use of the data

We trained only on `train.csv`, leaving out `train_0005` (the prompt's example) and, from session 4 on, the 300
questions in `holdout.csv`. We used validation only for evaluation and choosing models, and we never trained on test
questions. Every prediction is the adapted model's own greedy output. The filtering, the reweighting and the reward all
use only the training questions and their labels, as rule 5 allows.

## References and acknowledgements

- Qwen Team, *Qwen2.5 Technical Report*, 2024. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
  Shao et al., *DeepSeekMath* (GRPO), 2024. Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO), 2025.
  Yu et al., *DAPO*, 2025 (dynamic sampling, the idea behind our filtering). DeepSeek-AI, *DeepSeek-R1*, 2025.
  von Werra et al., *TRL: Transformer Reinforcement Learning*. The full list is in the report.
- `reward.py` and `baseline.py` come from the course's starter kit unchanged, and the first five lines of
  `requirements.txt` are its pinned versions. All other code is ours.

## License

MIT (see `LICENSE`). The competition data isn't included and stays under the competition's rules.
