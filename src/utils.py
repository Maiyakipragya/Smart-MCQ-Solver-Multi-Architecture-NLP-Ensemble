"""
Shared helpers used by train.py and inference.py:
- MCQDataset / CollatorMC: turn each row into 5 (prompt, option) pairs and
  reshape them into the (batch, 5, seq_len) format AutoModelForMultipleChoice expects
- map_at_3: the competition's own metric (credit at rank 1/2/3)
- find_file: locates train/test/sample_submission without depending on the
  exact dataset folder name Kaggle mounts them under
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset

OPTIONS = ["A", "B", "C", "D", "E"]
label2id = {o: i for i, o in enumerate(OPTIONS)}


def find_file(name, data_dir="/kaggle/input"):
    for root, _, files in os.walk(data_dir):
        for f in files:
            if f.lower().replace(" ", "_").startswith(name):
                return os.path.join(root, f)
    return None


class MCQDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        firsts = [row["prompt"]] * 5
        seconds = [row[o] for o in OPTIONS]
        enc = self.tokenizer(firsts, seconds, truncation=True, max_length=self.max_len)
        item = {k: v for k, v in enc.items()}
        item["label"] = int(row["label"]) if "label" in row else 0
        return item


class CollatorMC:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        labels = [f.pop("label") for f in features]
        batch_size = len(features)
        flattened = [{k: v[i] for k, v in f.items()} for f in features for i in range(5)]
        batch = self.tokenizer.pad(flattened, padding=True, return_tensors="pt")
        batch = {k: v.view(batch_size, 5, -1) for k, v in batch.items()}
        batch["labels"] = torch.tensor(labels, dtype=torch.int64)
        return batch


def map_at_3(probs, labels):
    preds = np.argsort(-probs, axis=1)[:, :3]
    score = 0.0
    for p, l in zip(preds, labels):
        for rank in range(3):
            if p[rank] == l:
                score += 1.0 / (rank + 1)
                break
    return score / len(labels)


def compute_metrics(eval_pred):
    from sklearn.metrics import f1_score
    logits, labels = eval_pred
    top1 = np.argmax(logits, axis=1)
    return {
        "map@3": map_at_3(logits, labels),
        "accuracy": (top1 == labels).mean(),
        "f1": f1_score(labels, top1, average="macro"),
    }
