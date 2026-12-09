# Teaching Qwen2.5-0.5B to Split Multiplications with LoRA and GRPO

NYU Tandon Deep Learning (Fall 2026), Project 2

**Team Punters:** Uvindu Salgado (uis202@nyu.edu) and Michael Wang (mzw2010@nyu.edu)
Kaggle competition: *NYU Tandon Deep Learning F26 - Project 2* (arithmetic reasoning with LoRA and GRPO)
Report: [`report/report.pdf`](report/report.pdf)

We adapt Qwen2.5-0.5B-Instruct with a LoRA adapter of **946,176 trainable parameters** (rank 7 on the query, key, value
and output projections of all 24 layers), trained only with GRPO on the 1,800 training questions. The base weights stay frozen.
We used no SFT warm start, so there is no SFT-only result to report.

| Submission | Model | Parameters | Validation (300) | Held-out training questions (300) | Kaggle public | Kaggle private |
|---|---|---|---|---|---|---|
| **M2** | `d6_refilt`: two rounds of pass-rate filtering | 946,176 | 98.7% | 99.3% | 98.3% | *after Dec 13* |
| **M3** | `t7_T13` step 100: sampling temperature 1.3 | 946,176 | 99.3% | 98.7% | 97.8% | *after Dec 13* |
| frozen base model | starter prompt, no adapter | 0 | 46.3% | | | |
| supplied GRPO baseline | `baseline.py`, 150 steps | 540,672 | 47.0% | | | |

Both final models get 594 of the 600 questions no run of theirs trained on (validation plus `holdout.csv`). Each has 6
mistakes left, all on `a * b - c` questions, and 11 of the 12 are off by exactly 10 or 100. In 10 of them the model splits
correctly and then drops a carry or borrow in the final addition or subtraction; the other 2 are wrong partial products. All 39 training runs, including the ones that failed, are in
[`results/runs.csv`](results/runs.csv) and in the report.

**What made the difference:**

1. **A worked example in the prompt:** it raises accuracy from 54% to 94% under the same GRPO settings.
2. **An *ungated* reward bonus for splitting a 2-digit × 2-digit product into tens and ones:** "ungated" means it pays even
   when the answer line doesn't parse. It took `a * b - c` from about 59% to 90% on unseen questions. The same bonus paid
   only for parseable answers never fired.

## What's in this repository

| Path | Contents |
|---|---|
| `results.ipynb` | **Start here.** Prints the parameter counts, the main comparison, every run, the controlled variations, successes and failures, and how we chose the final pair, and makes every figure. Section 8 (GPU) re-runs inference from the saved adapters and checks it against the logged predictions and the submitted files; our Kaggle T4 run of it is in `results/gpu_rerun/` (identical completions on every check, 600/600 test answers match both submissions), and without a GPU the notebook checks those files. |
| `predict.py` | **The exact inference script** used for every submission: one greedy completion, at most 128 new tokens, fixed prompt, the starter parser. |
| `train.py` | LoRA + GRPO training (TRL 0.18.1). Every option we used is a flag. |
| `reward.py`, `baseline.py` | The supplied parser, reward and baseline, unchanged. |
| `prompts.py`, `shaping.py`, `common.py` | Prompt templates, the split check and shaped rewards, model loading and LoRA presets. |
| `make_holdout.py`, `holdout.csv` | The 300 held-out training questions (50 per question type) used as a second evaluation set. |
| `passrate.py`, `make_filtered.py`, `probe.py` | Sampling-based analysis: pass rates per training question (for filtering), and how often a model splits. |
| `adapters/` | The final adapters (`m2_d6_refilt`, `m3_t7_T13_ckpt100`), their ancestors, the other submitted adapters and the supplied baseline. Hashes and parameter counts are in `adapters/adapters.csv`. |
| `kaggle_runs/` | Every Kaggle notebook with its full output, numbered in the order we ran them. |
| `history/` | The code exactly as each session ran it. The final versions in the root can reproduce every run. |
| `results/` | `runs.csv` (every run, its settings and scores), `evals.csv` (190 evaluations), `leaderboard.csv`, per-run training histories, job logs, per-question predictions, filtering data and the submitted CSV files. |
| `figures/` | Figures made by `results.ipynb`, as PDF and PNG. |
| `report/` | LaTeX source and PDF of the report. |

## Quick start

```bash
git clone https://github.com/breeze215/qwen-arithmetic-grpo.git
cd qwen-arithmetic-grpo
pip install -r requirements.txt

# Competition data. You need a Kaggle account that has joined the competition; we don't include it here.
kaggle competitions download -c nyu-dl-f26-project-2
unzip nyu-dl-f26-project-2.zip -d data      # data/ should now have train.csv, validation.csv, test.csv, sample_submission.csv

# The submissions (GPU, about 1 minute each on a T4)
python predict.py --adapter adapters/m2_d6_refilt      --prompt p2 --data data/test.csv --output submission_m2.csv
python predict.py --adapter adapters/m3_t7_T13_ckpt100 --prompt p2 --data data/test.csv --output submission_m3.csv

# Everything in the report
jupyter nbconvert --to notebook --execute --inplace results.ipynb
```

`predict.py` loads Qwen2.5-0.5B-Instruct in float16 on a T4 (bfloat16 on newer GPUs) and decodes greedily with the
model's own generation settings, which include a repetition penalty of 1.1. That applies to every model here, the supplied
baseline included. Turning it off left M1's output unchanged, word for word, on all 600 unseen questions (`ref_c5_hard_rep1`
in `results/evals.csv`). Keep the default `--batch 32` when reproducing: padded float16 batches can flip a rare greedy tie.
On Kaggle, the re-scored M2 adapter gave identical text for all 600 unseen questions, not just the same score.

## Reproducing the training runs

Every run used one NVIDIA T4 on Kaggle (float16, TRL 0.18.1, Transformers 4.52.4, PEFT 0.15.2), usually two runs per
GPU at once, so the training times in `results/runs.csv` include that sharing. First create the held-out set:
`python make_holdout.py` (deterministic, seed 0; it reproduces `holdout.csv`). GPU training is not bit-for-bit
deterministic, so a rerun lands close to our numbers but not on them. The saved adapters reproduce our predictions exactly.

**M2 and M3** both descend from `s4_ungated`, the first model that learned to split, through M1 (`c5_hard`):

```bash
# 1. s4_ungated (session 4, about 56 min): ungated split bonus from the base model. This is submission 4.
python train.py --output runs/s4_ungated --prompt p2 --exclude_csv holdout.csv --reward split --split_bonus 0.2 --ungated \
  --copy_guard --format_credit 0.1 --num_gen 8 --prompts_per_step 4 --epochs 1 --targets attn --rank 7 --alpha 32 \
  --lr 3e-5 --temp 1.0 --max_new 128 --beta 0 --loss_type dr_grpo --micro 8 --save_every 100 --seed 42

# 2. M1 = c5_hard (about 73 min): continue on data weighted toward the hard question types
python train.py --output runs/c5_hard --init_adapter runs/s4_ungated/adapter --mix mulsub=3,submul=1.5,add=0.5,sub=0.5 \
  --lr 1e-5 --format_credit 0 --epochs 1 --seed 43 --prompt p2 --exclude_csv holdout.csv --reward split --split_bonus 0.2 \
  --ungated --copy_guard --temp 1.0 --max_new 128 --beta 0 --loss_type dr_grpo --num_gen 8 --prompts_per_step 4 --micro 8 --save_every 100

# 3a. M2 = d6_refilt: keep only training questions M1 sometimes gets right and sometimes wrong (16 samples each), train, repeat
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

# 3b. M3 = t7_T13 step 100: continue M1 on all training questions with sampling temperature 1.3
python train.py --output runs/t7_T13 --init_adapter runs/c5_hard/adapter --data train.csv --prompt p2 --steps 300 --save_every 100 \
  --reward split --split_bonus 0.2 --ungated --copy_guard --format_credit 0 --temp 1.3 --max_new 128 --beta 0 --loss_type dr_grpo \
  --num_gen 16 --prompts_per_step 2 --micro 8 --lr 1e-5 --exclude_csv holdout.csv --seed 44
# M3 is runs/t7_T13/checkpoint-100
```

In Michael's notebooks the starting adapters sit in `init/` instead of `runs/`. They are the same files: we checked that
their SHA-256 hashes match (`adapters/adapters.csv` lists the hashes). The supplied baseline is `python baseline.py train --steps 150 --output runs/baseline`.

**Every other run.** Each notebook in `kaggle_runs/` writes its job scripts to `logs/` before running them, and those
scripts are in `results/logs/<session>/<job>.sh` with the exact commands. Settings and scores for all 39 runs are in
`results/runs.csv`.

| # | Notebook | What it tried | Result |
|---|---|---|---|
| 1 | `01_session1_baselines_first_grpo` | base model and supplied baseline; first GRPO runs with a worked-example prompt; adapter placement and learning rate | 94.3% val (submission 1) |
| 2 | `02_session2_split_bonus_collapse` | new prompt p2 with a split bonus, training weighted toward `a * b - c` | every model collapsed onto copying the example's answer (submission 2 scored 0) |
| 3 | `03_session3_two_stage` | learn the format first, then the split bonus | the bonus never fired: 0% splits (submission 3) |
| 4 | `04_session4_ungated_split_bonus` | bonus from step 0, gated vs ungated, held-out evaluation set | ungated: 93% splits, 587/600 (submission 4) |
| 5 | `05_session5_continue_and_seeds` | continue the session-4 model; seeds 1 and 2 from scratch | seed 2: 591/600 (submission 5); seed 1 never split |
| 6 | `06_michael_c5_hard_reweighting` | continue at lr 1e-5 on hard-weighted data; seed 7 | 592/600 (M1) |
| 7 | `07_michael_d6_passrate_filtering` | train only on questions with mixed results; small-step prompt p3 | 594/600 (M2) |
| 8 | `08_michael_t7_sampling_temperature` | sampling temperatures 1.0, 1.15, 1.3 and 1.6 | 594/600 (M3) |
| 9 | `09_final_small_steps_and_mulsub_only` | ungated small-step bonus; `a * b - c` only, group size 16 | 594/600 at best; no improvement |

## The recipe

**Prompt (p2).** The question, an instruction to work one operation per line and split 2-digit × 2-digit products into tens
and ones, and one worked example. The example is training question `train_0005`, which is never trained on. The prompt is the
same for every question.

**Reward.** 1.0 for a correct answer and 0 for an unparseable one. A parseable wrong answer gets 0.1 when training from the
base model (it teaches the format) and 0 when continuing a trained model. On top of that, 0.2 if the working rewrites the
2-digit × 2-digit product as other products (for example `76 * 90` and `76 * 2`). The bonus is paid whether or not the final
line parses. A wrong answer equal to a number in the worked example scores 0 (the copy guard). Correctness is checked only
against the provided training labels. `shaping.py` reads the question and the completion as text and computes no arithmetic.

**GRPO.** Dr. GRPO loss, no KL penalty, groups of 8 or 16 completions sampled at temperature 1.0 (1.3 for M3), at most
128 completion tokens, constant learning rate after 10 warmup steps (3e-5 from scratch, 1e-5 when continuing), LoRA rank 7,
alpha 32, no dropout.

## Use of the data

We trained only on `train.csv`, minus `train_0005` (the prompt's example) and minus the 300 questions in `holdout.csv`
from session 4 on. We used validation for evaluation and model selection only, and we never trained on test questions. No
prediction comes from anything but the adapted model's own greedy output. Pass-rate filtering, reweighting and the reward
all use only the training questions and their labels, as rule 5 allows.

## References and acknowledgements

- Qwen Team, *Qwen2.5 Technical Report*, 2024. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
  Shao et al., *DeepSeekMath* (GRPO), 2024. Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO), 2025.
  Yu et al., *DAPO*, 2025 (dynamic sampling, the idea behind pass-rate filtering). DeepSeek-AI, *DeepSeek-R1*, 2025.
  von Werra et al., *TRL: Transformer Reinforcement Learning*. The full list is in the report.
- `reward.py` and `baseline.py` are the course's starter kit, unchanged, and the first five lines of `requirements.txt` are
  its pinned versions. All other code is ours.

## License

MIT (see `LICENSE`). The competition data isn't included and stays under the competition's rules.
