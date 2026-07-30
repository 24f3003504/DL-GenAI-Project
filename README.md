# Smart MCQ Solver

**Course:** BSDA2001P — Deep Learning & Generative AI Project

**Author:** 24f3003504 SAKSHI JAYVANT DAVKHAR

**Kaggle Competition:** [smart-mcq-solver-challenge](https://www.kaggle.com/t/c6990d8779854a38ba879d694cbb0574)

**W&B Project:** `24f3003504-t22026`

## Problem

Given a prompt and five options (A–E), predict the correct answer. Evaluated by mAP@3.

## Results

All validation numbers below are on a corrected, leak-free GroupKFold split (see `reports/final_report.docx`, §3, for why the naive split leaked and how it was fixed).

| Approach | Val mAP@3 | Kaggle LB |
|---|---|---|
| TF-IDF baseline (zero-training) | 0.3532 | 0.3645 |
| MiniLM zero-shot (zero-training) | 0.4231 | not submitted |
| **Model 1:** From-scratch MLP | 0.4629 | 0.4975 |
| **Model 2:** DistilBERT (fine-tuned) | 0.4829 | **0.73108** |
| Model 2 + RAG | 0.4533 | not submitted |
| **Model 3:** DeBERTa-v3-small (open choice) | 0.3483 | 0.36076 |

Model 2 is the best submission and clears the 0.73 leaderboard cutoff.

## Repo Structure

```
.
├── notebooks/
│   ├── milestone-1.ipynb ... milestone-4.ipynb   # day-by-day snapshots
│   └── final_notebook.ipynb                      # complete, executed, final version
├── src/
│   ├── train.py          # trains any of the 3 models, logs to W&B
│   ├── inference.py       # loads a checkpoint, writes a Kaggle submission CSV
│   └── utils.py           # shared cleaning / leak-free split / mAP@3 metrics
├── reports/
│   └── final_report.docx
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

Requires a Kaggle environment (or `KAGGLE_INPUT`-style local mirror of `train.csv` / `test.csv`) and a `WANDB_API_KEY` (via Kaggle Secrets on Kaggle, or `wandb login` locally).

## Usage

```bash
# Train
python src/train.py --model 1                 # from-scratch MLP
python src/train.py --model 2 --epochs 3       # DistilBERT
python src/train.py --model 3 --epochs 3       # DeBERTa-v3-small

# Inference / submission
python src/inference.py --model 2 --checkpoint checkpoints/model2_distilbert --out submission.csv
```

## Models

1. **From-scratch MLP** (`OptionScorer`) — hand-crafted TF-IDF/lexical features, no pretrained weights.
2. **DistilBERT** (fine-tuned) — binary classification per (prompt, option) pair. Includes a RAG-augmentation experiment (Wikipedia retrieval via FAISS + MiniLM).
3. **DeBERTa-v3-small** (open choice) — same classification-head formulation as Model 2. A LoRA-fine-tuned Qwen2.5-0.5B-Instruct (generative) approach was attempted first and abandoned due to training instability; documented in `reports/final_report.docx`, §4.3.1.

## Branching

Per course policy: one branch per milestone (`milestone-1` … `milestone-4`), never deleted, merged into `main` on completion. Milestone 5 (ensembling) was scoped out for time — see `reports/final_report.docx`, §8.
