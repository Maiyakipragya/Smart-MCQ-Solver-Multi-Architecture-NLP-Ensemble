# install a pinned transformers version - newer releases broke DeBERTa loading for me
%pip install -q "transformers==4.51.3" "sentencepiece"


import os
# force single-GPU training, multi-GPU DataParallel caused issues with the MCQ head
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import gc, random, re, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import transformers
from transformers import (AutoTokenizer, AutoModelForMultipleChoice, TrainingArguments,
                          Trainer, EarlyStoppingCallback)
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_predict
from sklearn.linear_model import LogisticRegression
print(transformers.__version__)

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

from kaggle_secrets import UserSecretsClient
user_secrets = UserSecretsClient()
secret_value_0 = user_secrets.get_secret("WANDB_API_KEY")
os.environ["WANDB_API_KEY"] = secret_value_0
WANDB_PROJECT = "25f1000347-t22026"
os.environ["WANDB_PROJECT"] = WANDB_PROJECT

USE_WANDB = False
if os.environ.get("WANDB_API_KEY"):
    import wandb
    USE_WANDB = True


# locate train/test/sample_submission without depending on the exact dataset folder name
DATA_DIR = "/kaggle/input"
def find_file(name):
    for root, _, files in os.walk(DATA_DIR):
        for f in files:
            if f.lower().replace(" ", "_").startswith(name):
                return os.path.join(root, f)
    return None

train = pd.read_csv(find_file("train"))
test = pd.read_csv(find_file("test"))
sub = pd.read_csv(find_file("sample_submission"))
print(train.shape, test.shape)


fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
train["answer"].value_counts().sort_index().plot(kind="bar", ax=axes[0], color="#4c72b0")
axes[0].set_title("Answer distribution (train)")
axes[0].set_xlabel("correct option"); axes[0].set_ylabel("count")

train["prompt"].str.split().str.len().plot(kind="hist", bins=30, ax=axes[1], alpha=0.6, label="train", color="#4c72b0")
test["prompt"].str.split().str.len().plot(kind="hist", bins=30, ax=axes[1], alpha=0.6, label="test", color="#dd8452")
axes[1].set_title("Prompt length in words"); axes[1].set_xlabel("words"); axes[1].legend()
plt.tight_layout(); plt.show()

print("train duplicate prompts:", train["prompt"].duplicated().sum())
print("test prompts also present in train:", test["prompt"].isin(train["prompt"]).sum())
print("class counts:", train["answer"].value_counts().to_dict())


OPTIONS = ["A", "B", "C", "D", "E"]
label2id = {o: i for i, o in enumerate(OPTIONS)}

for c in OPTIONS + ["prompt"]:
    train[c] = train[c].fillna("").astype(str)
    test[c] = test[c].fillna("").astype(str)

train["label"] = train["answer"].map(label2id)

probe_tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")
def pair_len(df):
    lens = []
    for _, row in df.iterrows():
        for o in OPTIONS:
            lens.append(len(probe_tok(row["prompt"], row[o])["input_ids"]))
    return np.array(lens)

tr_lens = pair_len(train.sample(300, random_state=SEED))
te_lens = pair_len(test.sample(300, random_state=SEED))
print("train len p50/p95/p99/max:", np.percentile(tr_lens, [50, 95, 99]).round(1), tr_lens.max())
print("test  len p50/p95/p99/max:", np.percentile(te_lens, [50, 95, 99]).round(1), te_lens.max())
# cap at 384 so the large model still fits in memory
# cap at 384 so the large model still fits in memory, based on the 99th percentile token length below
MAX_LEN = int(min(384, max(np.percentile(tr_lens, 99), np.percentile(te_lens, 99)) + 8))
print("MAX_LEN:", MAX_LEN)
del probe_tok


# turns one row into 5 (prompt, option) pairs for the multiple-choice model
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

# pads a batch and reshapes it to (batch, 5, seq_len), the shape AutoModelForMultipleChoice expects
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
