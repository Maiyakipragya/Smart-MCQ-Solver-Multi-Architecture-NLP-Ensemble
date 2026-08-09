# implements the competition metric exactly: 1, 1/2, 1/3 credit for the correct answer at rank 1/2/3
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
    logits, labels = eval_pred
    top1 = np.argmax(logits, axis=1)
    return {
        "map@3": map_at_3(logits, labels),
        "accuracy": (top1 == labels).mean(),
        "f1": f1_score(labels, top1, average="macro"),
    }


# shared TrainingArguments builder so every model uses the same stable settings
# (fp32, cosine LR schedule, label smoothing, early stopping on map@3)
def make_args(run_name, bs, accum, lr, epochs, grad_ckpt):
    return TrainingArguments(
        output_dir=f"out_{run_name}",
        run_name=run_name,
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=max(bs * 2, 2),
        gradient_accumulation_steps=accum,
        learning_rate=lr,
        num_train_epochs=epochs,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        max_grad_norm=1.0,
        label_smoothing_factor=0.05,  # helps a bit with overconfidence on a small dataset
        fp16=False,
        gradient_checkpointing=grad_ckpt,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="map@3",
        greater_is_better=True,
        save_total_limit=1,
        report_to="wandb" if USE_WANDB else "none",
        seed=SEED,
        logging_steps=25,
    )

# gives earlier layers a smaller LR than later layers/head, standard trick for fine-tuning big transformers
# layer-wise LR decay: earlier transformer layers get a smaller LR than later layers/head
def build_llrd_optimizer(model, base_lr, decay=0.9, weight_decay=0.01):
    backbone = getattr(model, "deberta", None)
    if backbone is None:
        return None
    layers = [backbone.embeddings] + list(backbone.encoder.layer)
    groups = []
    lr = base_lr
    head_params = [p for n, p in model.named_parameters()
                   if not n.startswith("deberta.")]
    groups.append({"params": head_params, "lr": base_lr * 1.5, "weight_decay": weight_decay})
    for layer in reversed(layers):
        groups.append({"params": list(layer.parameters()), "lr": lr, "weight_decay": weight_decay})
        lr *= decay
    return torch.optim.AdamW(groups, lr=base_lr)

# trains one model on one fold, logs to W&B, cleans up local checkpoint/wandb folders
# afterward to avoid running out of Kaggle disk space
def run_fold(model_name, tr_fold, va_fold, test_df, max_len, bs, accum, lr, epochs,
             grad_ckpt, run_name, save_dir=None, llrd=False):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMultipleChoice.from_pretrained(model_name)
    optimizer = build_llrd_optimizer(model, lr) if llrd else None
    trainer = Trainer(
        model=model,
        args=make_args(run_name, bs, accum, lr, epochs, grad_ckpt),
        train_dataset=MCQDataset(tr_fold, tokenizer, max_len),
        eval_dataset=MCQDataset(va_fold, tokenizer, max_len),
        tokenizer=tokenizer,
        data_collator=CollatorMC(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        optimizers=(optimizer, None),
    )
    trainer.train()
    print(run_name, trainer.evaluate())
    val_logits = trainer.predict(MCQDataset(va_fold, tokenizer, max_len)).predictions
    test_logits = trainer.predict(MCQDataset(test_df, tokenizer, max_len)).predictions
    if save_dir:
        trainer.save_model(save_dir)
        tokenizer.save_pretrained(save_dir)
    if USE_WANDB:
        wandb.finish()
    out_dir = f"out_{run_name}"
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)
    if os.path.isdir("wandb"):
        shutil.rmtree("wandb", ignore_errors=True)
    del model, trainer, optimizer
    gc.collect(); torch.cuda.empty_cache()
    val_probs = F.softmax(torch.tensor(val_logits), dim=1).numpy()
    test_probs = F.softmax(torch.tensor(test_logits), dim=1).numpy()
    return val_probs, test_probs

# stratified k-fold wrapper around run_fold, returns out-of-fold predictions
# (more trustworthy than a single small holdout, especially with only 2000 rows)
def run_cv(model_name, short, max_len, bs, accum, lr, epochs, n_folds=3):
    oof = np.zeros((len(train), 5))
    test_probs = np.zeros((len(test), 5))
    # stratifying on the answer label so each fold has a similar class balance
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(train, train["label"])):
        vp, tp = run_fold(model_name, train.iloc[tr_idx], train.iloc[va_idx], test,
                          max_len, bs, accum, lr, epochs, False, f"{short}-fold{fold}")
        oof[va_idx] = vp
        test_probs += tp / n_folds
    labels = train["label"].values
    print(short, "OOF map@3:", map_at_3(oof, labels),
          "acc:", (np.argmax(oof, 1) == labels).mean(),
          "f1:", f1_score(labels, np.argmax(oof, 1), average="macro"))
    return oof, test_probs


# Model 1: DeBERTa-v3-base, pretrained model requirement
deb_oof, deb_test = run_cv("microsoft/deberta-v3-base", "deberta-v3-base", MAX_LEN, 4, 4, 1e-5, 3)


# Model 2: RoBERTa-base, model-of-choice requirement
rob_oof, rob_test = run_cv("roberta-base", "roberta-base", MAX_LEN, 4, 4, 2e-5, 3)


# Model 3 (bonus): DeBERTa-v3-large with LLRD, single split since 5-fold would be too slow
tr_idx_l, va_idx_l = train_test_split(np.arange(len(train)), test_size=0.1,
                                      random_state=SEED, stratify=train["label"])
large_val, large_test = run_fold("microsoft/deberta-v3-large",
                                 train.iloc[tr_idx_l], train.iloc[va_idx_l], test,
                                 MAX_LEN, 1, 16, 8e-6, 2, True, "deberta-v3-large-llrd",
                                 save_dir="/kaggle/working/deberta_v3_large_mcq", llrd=True)


# Model 4 (bonus): ELECTRA-large, different pretraining objective for ensemble diversity
ele_val, ele_test = run_fold("google/electra-large-discriminator",
                             train.iloc[tr_idx_l], train.iloc[va_idx_l], test,
                             MAX_LEN, 1, 16, 6e-6, 2, True, "electra-large")


# Model 5: from-scratch BiLSTM, the required from-scratch model - own tokenizer/vocab,
# embedding + BiLSTM + mean pooling, trained without the Trainer API
def simple_tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())

from collections import Counter
counter = Counter()
for df in (train, test):
    for _, row in df.iterrows():
        counter.update(simple_tokens(row["prompt"]))
        for o in OPTIONS:
            counter.update(simple_tokens(row[o]))
vocab = {w: i + 2 for i, (w, _) in enumerate(counter.most_common(30000))}
PAD, UNK = 0, 1
SCRATCH_LEN = 220

def encode_pair(prompt, option):
    ids = [vocab.get(w, UNK) for w in simple_tokens(prompt)][: SCRATCH_LEN - 60]
    ids += [vocab.get(w, UNK) for w in simple_tokens(option)][:60]
    ids = ids[:SCRATCH_LEN]
    return ids + [PAD] * (SCRATCH_LEN - len(ids))

class ScratchDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        x = torch.tensor([encode_pair(row["prompt"], row[o]) for o in OPTIONS], dtype=torch.long)
        y = int(row["label"]) if "label" in row else 0
        return x, y

class BiLSTMScorer(nn.Module):
    def __init__(self, vocab_size, emb=128, hid=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hid, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(hid * 2, 1)
    def forward(self, x):
        b, c, L = x.shape
        x = x.view(b * c, L)
        e = self.emb(x)
        out, _ = self.lstm(e)
        mask = (x != 0).unsqueeze(-1).float()
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        score = self.head(self.drop(pooled)).view(b, c)
        return score

device = "cuda" if torch.cuda.is_available() else "cpu"
scratch_model = BiLSTMScorer(len(vocab) + 2).to(device)
opt = torch.optim.Adam(scratch_model.parameters(), lr=1e-3)
tr_loader = DataLoader(ScratchDataset(train.iloc[tr_idx_l]), batch_size=32, shuffle=True)
va_loader = DataLoader(ScratchDataset(train.iloc[va_idx_l]), batch_size=64)
te_loader = DataLoader(ScratchDataset(test.assign(label=0)), batch_size=64)

if USE_WANDB:
    wandb.init(project=WANDB_PROJECT, name="bilstm-from-scratch")

def eval_scratch(loader):
    scratch_model.eval()
    all_p, all_y = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = scratch_model(x.to(device))
            all_p.append(F.softmax(logits, dim=1).cpu().numpy())
            all_y.append(y.numpy())
    return np.concatenate(all_p), np.concatenate(all_y)

for epoch in range(12):
    scratch_model.train()
    tot = 0.0
    for x, y in tr_loader:
        opt.zero_grad()
        loss = F.cross_entropy(scratch_model(x.to(device)), y.to(device))
        loss.backward()
        opt.step()
        tot += loss.item() * len(y)
    vp, vy = eval_scratch(va_loader)
    m = {"epoch": epoch, "train_loss": tot / len(tr_idx_l),
         "val_map@3": map_at_3(vp, vy),
         "val_accuracy": (np.argmax(vp, 1) == vy).mean(),
         "val_f1": f1_score(vy, np.argmax(vp, 1), average="macro")}
    print(m)
    if USE_WANDB:
        wandb.log(m)

scratch_val, _ = eval_scratch(va_loader)
scratch_test, _ = eval_scratch(te_loader)
if USE_WANDB:
    wandb.finish()
if os.path.isdir("wandb"):
    shutil.rmtree("wandb", ignore_errors=True)
