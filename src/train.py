"""
src/train.py
Trains one of the three Smart MCQ Solver models and logs the run to W&B.
All three are trained/evaluated on the same leak-free `dup_group` split (utils.py).

Usage:
    python src/train.py --model 1
    python src/train.py --model 2 --epochs 3
    python src/train.py --model 3 --epochs 3
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, f1_score

from utils import (
    OPTION_COLS, load_and_clean, flag_hard_rows, build_leakfree_split,
    map_at_3, mapk_at_3, build_long,
)


# ---------------------------------------------------------------------------
# Model 1: From-scratch MLP ("OptionScorer") - no pretrained weights anywhere
# ---------------------------------------------------------------------------
FEATURE_COLS = ['sim', 'jaccard', 'len_norm', 'sim_rank']


class OptionScorer(nn.Module):
    """Scores each of the 5 options independently; softmax across them per question."""
    def __init__(self, n_features, hidden1=32, hidden2=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden1), nn.ReLU(),
            nn.Linear(hidden1, hidden2), nn.ReLU(),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x):  # x: (batch, 5, n_features)
        return self.net(x).squeeze(-1)  # (batch, 5)


def build_features(df, with_label=True):
    """4 hand-crafted features per option: TF-IDF cosine similarity to the prompt,
    word-level Jaccard overlap, normalized option length, similarity rank."""
    rows = []
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    corpus = pd.concat([df['prompt_clean']] + [df[f'{c}_clean'] for c in OPTION_COLS]).tolist()
    vectorizer.fit(corpus)
    prompt_vecs = vectorizer.transform(df['prompt_clean'])

    for idx, (_, row) in enumerate(df.iterrows()):
        prompt_vec = prompt_vecs[idx]
        opt_texts = [row[f'{c}_clean'] for c in OPTION_COLS]
        opt_vecs = vectorizer.transform(opt_texts)
        sims = cosine_similarity(prompt_vec, opt_vecs)[0]

        prompt_words = set(row['prompt_clean'].split())
        jaccards = [
            len(prompt_words & set(t.split())) / max(1, len(prompt_words | set(t.split())))
            for t in opt_texts
        ]
        lengths = np.array([len(t.split()) for t in opt_texts])
        len_norm = lengths / max(1, lengths.sum())
        sim_ranks = (-sims).argsort().argsort() / 4.0

        for j, col in enumerate(OPTION_COLS):
            row_dict = {
                'qid': row['id'], 'option': col, 'sim': sims[j], 'jaccard': jaccards[j],
                'len_norm': len_norm[j], 'sim_rank': sim_ranks[j],
            }
            if with_label:
                row_dict['is_correct'] = int(row['answer'] == col)
            rows.append(row_dict)
    return pd.DataFrame(rows)


def to_tensors(feat_df):
    X = np.stack(feat_df.groupby('qid')[FEATURE_COLS].apply(lambda g: g.values).values)
    y = feat_df.groupby('qid')['is_correct'].apply(lambda g: np.argmax(g.values)).values
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def train_model1(train_df, val_df, epochs=450, lr=1e-3, use_wandb=True):
    train_feat = build_features(train_df)
    val_feat = build_features(val_df)
    X_train, y_train = to_tensors(train_feat)
    X_val, y_val = to_tensors(val_feat)

    model = OptionScorer(n_features=len(FEATURE_COLS))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_acc, best_state, best_epoch = 0, None, 0
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(X_train)
        loss = F.cross_entropy(logits, y_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_acc = (model(X_val).argmax(1) == y_val).float().mean().item()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = model(X_val)
    val_map3 = map_at_3(val_logits, y_val)
    print(f"[Model 1] best_epoch={best_epoch} val_acc={best_val_acc:.4f} val_map3={val_map3:.4f}")

    if use_wandb:
        import wandb
        wandb.init(project="dl-genai-mcq", name="model1-fromscratch-mlp", config={
            "model": "OptionScorer MLP (from scratch)", "features": FEATURE_COLS,
            "best_epoch": best_epoch, "hidden_dims": [32, 16], "lr": lr,
            "split": "GroupKFold-5 on dup_group (corrected, leak-free)",
        })
        wandb.log({"val_acc": best_val_acc, "val_map3": val_map3})
        wandb.finish()

    torch.save(model.state_dict(), "model1_option_scorer.pt")
    return model, val_map3


# ---------------------------------------------------------------------------
# Model 2 (DistilBERT) / Model 3 (DeBERTa-v3-small): shared classification-head path
# ---------------------------------------------------------------------------
def train_classification_model(train_df, val_df, model_name, output_dir, run_name,
                                 max_length=128, epochs=3, lr=None, fp16=True, use_wandb=True):
    from transformers import (
        AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments,
        Trainer, DataCollatorWithPadding,
    )
    from datasets import Dataset

    train_long = build_long(train_df)
    val_long = build_long(val_df)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_fn(batch):
        return tokenizer(batch['prompt'], batch['option_text'], truncation=True, max_length=max_length)

    train_ds = Dataset.from_pandas(train_long[['prompt', 'option_text', 'label']])
    val_ds = Dataset.from_pandas(val_long[['prompt', 'option_text', 'label']])
    train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=['prompt', 'option_text'])
    val_ds = val_ds.map(tokenize_fn, batched=True, remove_columns=['prompt', 'option_text'])

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        return {'accuracy': accuracy_score(labels, preds), 'f1': f1_score(labels, preds)}

    args_kwargs = dict(
        output_dir=output_dir,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        gradient_accumulation_steps=2,
        num_train_epochs=epochs,
        fp16=fp16,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="wandb" if use_wandb else "none",
        run_name=run_name,
    )
    if lr is not None:
        args_kwargs['learning_rate'] = lr
    training_args = TrainingArguments(**args_kwargs)

    trainer = Trainer(
        model=model, args=training_args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=collator, compute_metrics=compute_metrics, processing_class=tokenizer,
    )
    trainer.train()

    preds_output = trainer.predict(val_ds)
    probs = F.softmax(torch.tensor(preds_output.predictions), dim=1)[:, 1].numpy()
    val_long = val_long.copy()
    val_long['pred_prob'] = probs
    map3 = mapk_at_3(val_long)
    eval_metrics = trainer.evaluate(val_ds)

    print(f"[{run_name}] val_acc={eval_metrics['eval_accuracy']:.4f} "
          f"val_f1={eval_metrics['eval_f1']:.4f} val_map3={map3:.4f}")

    if use_wandb:
        import wandb
        wandb.log({
            "val_accuracy": eval_metrics["eval_accuracy"],
            "val_f1": eval_metrics["eval_f1"],
            "val_map3": map3,
        })
        wandb.finish()

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    return trainer, map3


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train a Smart MCQ Solver model")
    parser.add_argument("--model", type=int, choices=[1, 2, 3], required=True,
                         help="1=from-scratch MLP, 2=DistilBERT (pretrained), 3=DeBERTa-v3-small (open choice)")
    parser.add_argument("--data-dir", default="/kaggle/input/competitions/smart-mcq-solver-challenge")
    parser.add_argument("--output-dir", default="./checkpoints")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    train_path = os.path.join(args.data_dir, "train.csv")
    test_path = os.path.join(args.data_dir, "test.csv")
    train, test = load_and_clean(train_path, test_path)
    train = flag_hard_rows(train)
    train, train_idx, val_idx = build_leakfree_split(train)

    train_df = train.iloc[train_idx].copy()
    val_df = train.iloc[val_idx].copy()
    use_wandb = not args.no_wandb

    if args.model == 1:
        train_model1(train_df, val_df, epochs=args.epochs or 450, use_wandb=use_wandb)
    elif args.model == 2:
        train_classification_model(
            train_df, val_df, model_name="distilbert-base-uncased",
            output_dir=os.path.join(args.output_dir, "model2_distilbert"),
            run_name="model2-distilbert-finetune", epochs=args.epochs or 3, use_wandb=use_wandb,
        )
    elif args.model == 3:
        train_classification_model(
            train_df, val_df, model_name="microsoft/deberta-v3-small",
            output_dir=os.path.join(args.output_dir, "model3_deberta"),
            run_name="model3-deberta-v3-small", epochs=args.epochs or 3,
            lr=5e-6, fp16=False, use_wandb=use_wandb,
        )


if __name__ == "__main__":
    main()
