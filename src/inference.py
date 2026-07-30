"""
src/inference.py
Loads a trained checkpoint and writes a Kaggle-format submission CSV.

Usage:
    python src/inference.py --model 1 --checkpoint model1_option_scorer.pt --out submission_model1.csv
    python src/inference.py --model 2 --checkpoint checkpoints/model2_distilbert --out submission_model2.csv
    python src/inference.py --model 3 --checkpoint checkpoints/model3_deberta --out submission_model3.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from utils import OPTION_COLS, load_and_clean, build_test_long, top3_submission
from train import OptionScorer, build_features, FEATURE_COLS  # reuse Model 1's definitions


def infer_model1(checkpoint_path, test):
    model = OptionScorer(n_features=len(FEATURE_COLS))
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    test_feat = build_features(test, with_label=False).sort_values(['qid', 'option']).reset_index(drop=True)
    X_test = torch.tensor(
        np.stack(test_feat.groupby('qid')[FEATURE_COLS].apply(lambda g: g.values).values),
        dtype=torch.float32,
    )
    test_qids = test_feat.groupby('qid').first().index.values

    with torch.no_grad():
        logits = model(X_test)
    top3_idx = torch.topk(logits, k=3, dim=1).indices
    letters = np.array(OPTION_COLS)

    return pd.DataFrame({
        'ID': test_qids,
        'Prediction': [' '.join(letters[idxs]) for idxs in top3_idx.numpy()],
    })


def infer_classification_model(checkpoint_dir, test, max_length=128):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer
    from datasets import Dataset

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    trainer = Trainer(model=model, processing_class=tokenizer)

    test_long = build_test_long(test)
    test_ds = Dataset.from_pandas(test_long[['prompt', 'option_text']])
    test_ds = test_ds.map(
        lambda batch: tokenizer(batch['prompt'], batch['option_text'], truncation=True, max_length=max_length),
        batched=True, remove_columns=['prompt', 'option_text'],
    )

    preds = trainer.predict(test_ds)
    probs = F.softmax(torch.tensor(preds.predictions), dim=1)[:, 1].numpy()
    test_long = test_long.copy()
    test_long['pred_prob'] = probs
    return top3_submission(test_long)


def main():
    parser = argparse.ArgumentParser(description="Run inference and write a Kaggle submission CSV")
    parser.add_argument("--model", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--checkpoint", required=True,
                         help="Model 1: path to .pt file. Model 2/3: path to a saved HF checkpoint dir.")
    parser.add_argument("--data-dir", default="/kaggle/input/competitions/smart-mcq-solver-challenge")
    parser.add_argument("--out", default="submission.csv")
    args = parser.parse_args()

    train_path = os.path.join(args.data_dir, "train.csv")
    test_path = os.path.join(args.data_dir, "test.csv")
    _, test = load_and_clean(train_path, test_path)

    if args.model == 1:
        submission = infer_model1(args.checkpoint, test)
    else:
        submission = infer_classification_model(args.checkpoint, test)

    submission.to_csv(args.out, index=False)
    print(f"Wrote {len(submission)} rows to {args.out}")


if __name__ == "__main__":
    main()
