"""
src/utils.py
Shared utilities for the Smart MCQ Solver project (BSDA2001P - DL & GenAI).
Both train.py and inference.py import from here, so every model uses the
exact same cleaning / split / evaluation logic - no divergent copies.
"""
import re

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold
from scipy.sparse.csgraph import connected_components

OPTION_COLS = ['A', 'B', 'C', 'D', 'E']


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r"[^a-z0-9\s\.\,\?\-\']", '', text)
    return text.strip()


def load_and_clean(train_path, test_path):
    """Load train/test CSVs and add cleaned text columns to both."""
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    for df in [train, test]:
        df['prompt_clean'] = df['prompt'].apply(clean_text)
        for col in OPTION_COLS:
            df[f'{col}_clean'] = df[col].apply(clean_text)
    return train, test


def flag_hard_rows(train, threshold=0.7):
    """Flags questions whose 5 options are near-duplicates of each other
    (option_similarity > threshold) as 'hard' - tracked separately in eval."""
    def avg_option_similarity(row):
        opts = [row[f'{c}_clean'] for c in OPTION_COLS]
        vec = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(opts)
        sim_matrix = cosine_similarity(vec)
        n = sim_matrix.shape[0]
        return (sim_matrix.sum() - n) / (n * n - n)

    train = train.copy()
    train['option_similarity'] = train.apply(avg_option_similarity, axis=1)
    train['is_hard'] = train['option_similarity'] > threshold
    return train


def build_leakfree_split(train, n_splits=5, sim_threshold=0.85, fold=0):
    """
    THE LEAKAGE FIX. Exact-string GroupKFold missed near-duplicate/paraphrased
    questions (398/400 val questions leaked into train under that naive approach).
    This clusters prompts via connected components over the full pairwise TF-IDF
    similarity matrix, then GroupKFolds on those clusters (dup_group) instead -
    guaranteeing near-zero leakage by construction.

    Returns (train_with_dup_group_col, train_idx, val_idx). Every model must use
    this same split for a valid comparison.
    """
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(train['prompt_clean'])
    full_sim = cosine_similarity(tfidf_matrix)
    adjacency = (full_sim > sim_threshold).astype(int)
    np.fill_diagonal(adjacency, 1)
    _, dup_group_labels = connected_components(csgraph=adjacency, directed=False)

    train = train.copy()
    train['dup_group'] = dup_group_labels

    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(train, groups=train['dup_group']))
    train_idx, val_idx = splits[fold]
    return train, train_idx, val_idx


def average_precision_at_3(true_answer, predicted_top3):
    """Model 1's flavor: ranked list of 3 predicted letters vs the true letter."""
    for i, pred in enumerate(predicted_top3):
        if pred == true_answer:
            return 1.0 / (i + 1)
    return 0.0


def map_at_3(logits, y_true):
    """Model 1's flavor: raw logits tensor (n, 5) vs true index tensor (n,)."""
    top3 = torch.topk(logits, k=3, dim=1).indices
    scores = []
    for i in range(len(y_true)):
        true_idx = y_true[i].item()
        preds = top3[i].tolist()
        scores.append(1.0 / (preds.index(true_idx) + 1) if true_idx in preds else 0.0)
    return sum(scores) / len(scores)


def mapk_at_3(df, prob_col='pred_prob'):
    """Model 2/3's flavor: long-format df, one row per (qid, option), needs
    ['qid', 'option_letter', 'label', prob_col]."""
    ap_scores = []
    for qid, group in df.groupby('qid'):
        group_sorted = group.sort_values(prob_col, ascending=False)
        top3 = group_sorted['option_letter'].tolist()[:3]
        true_answer = group.loc[group['label'] == 1, 'option_letter'].iloc[0]
        ap_scores.append(1.0 / (top3.index(true_answer) + 1) if true_answer in top3 else 0.0)
    return sum(ap_scores) / len(ap_scores)


def build_long(df):
    """One row per question -> 5 rows (one per option) with a binary label.
    Shared format for Model 2 and Model 3 (both classification-head models)."""
    rows = []
    for _, r in df.iterrows():
        for opt in OPTION_COLS:
            rows.append({
                'qid': r['id'], 'prompt': r['prompt'], 'option_letter': opt,
                'option_text': r[opt], 'label': int(r['answer'] == opt),
            })
    return pd.DataFrame(rows)


def build_test_long(df):
    """Same as build_long but for the unlabeled test set (no 'answer' column)."""
    rows = []
    for _, r in df.iterrows():
        for opt in OPTION_COLS:
            rows.append({'qid': r['id'], 'prompt': r['prompt'], 'option_letter': opt, 'option_text': r[opt]})
    return pd.DataFrame(rows)


def top3_submission(long_df_with_probs, id_col_name='ID'):
    """Turns a long-format df with a pred_prob column into a Kaggle-format submission."""
    def top3_for_question(group):
        return ' '.join(group.sort_values('pred_prob', ascending=False)['option_letter'].tolist()[:3])

    sub = (
        long_df_with_probs.groupby('qid', group_keys=False)
        .apply(top3_for_question, include_groups=False)
        .reset_index()
    )
    sub.columns = [id_col_name, 'Prediction']
    return sub
