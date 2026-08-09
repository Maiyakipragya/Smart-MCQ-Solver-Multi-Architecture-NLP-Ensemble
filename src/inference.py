# compare all 5 models on the same holdout, then combine with either a weighted
# average (random weight search) or a logistic-regression stacker, whichever wins
hold_labels = train["label"].values[va_idx_l]
cands = {
    "deberta-v3-base-cv": (deb_oof[va_idx_l], deb_test),
    "roberta-base-cv": (rob_oof[va_idx_l], rob_test),
    "deberta-v3-large-llrd": (large_val, large_test),
    "electra-large": (ele_val, ele_test),
    "bilstm-scratch": (scratch_val, scratch_test),
}
for name, (vp, _) in cands.items():
    print(name, "holdout map@3:", round(map_at_3(vp, hold_labels), 5))

names = list(cands.keys())
V = np.stack([cands[n][0] for n in names])
T = np.stack([cands[n][1] for n in names])

# random search over ensemble weights, scored on the shared holdout
rng = np.random.default_rng(SEED)
best_w, best_s = None, 0.0
for _ in range(30000):
    w = rng.dirichlet(np.ones(len(names)) * 0.7)
    s = map_at_3(np.tensordot(w, V, axes=1), hold_labels)
    if s > best_s:
        best_s, best_w = s, w
print("weight-search weights:", dict(zip(names, best_w.round(3))), "holdout map@3:", round(best_s, 5))

X_hold = np.concatenate([cands[n][0] for n in names], axis=1)
X_test = np.concatenate([cands[n][1] for n in names], axis=1)
# stacking approach: let a simple logistic regression learn how to combine model probabilities
min_class_count = np.min(np.bincount(hold_labels))
stack_cv_folds = max(2, min(3, min_class_count))
stack_cv_pred = cross_val_predict(LogisticRegression(max_iter=2000, C=1.0),
                                  X_hold, hold_labels, cv=stack_cv_folds, method="predict_proba")
stack_cv_score = map_at_3(stack_cv_pred, hold_labels)
print("stacking holdout CV map@3:", round(stack_cv_score, 5))

if stack_cv_score > best_s:
    stacker = LogisticRegression(max_iter=2000, C=1.0).fit(X_hold, hold_labels)
    final_probs = stacker.predict_proba(X_test)
    print("using stacking ensemble")
else:
    final_probs = np.tensordot(best_w, T, axes=1)
    print("using weighted ensemble")


# side-by-side comparison of every model against the Milestone-1 baselines
comparison = pd.DataFrame({
    "model": ["majority baseline", "TF-IDF baseline", "roberta-base", "deberta-v3-large", "electra-large", "deberta-v3-base", "bilstm (inflated)"],
    "holdout_map@3": [0.421, 0.296, map_at_3(rob_oof[va_idx_l], hold_labels), map_at_3(large_val, hold_labels),
                       map_at_3(ele_val, hold_labels), map_at_3(deb_oof[va_idx_l], hold_labels), map_at_3(scratch_val, hold_labels)],
})
ax = comparison.set_index("model")["holdout_map@3"].plot(kind="barh", figsize=(8, 3.5), color="#4c72b0")
ax.set_xlabel("MAP@3"); ax.set_xlim(0, 1.05); ax.set_title("All models vs baselines (same holdout)")
for i, v in enumerate(comparison["holdout_map@3"]):
    ax.text(v + 0.01, i, f"{v:.3f}", va="center")
plt.tight_layout(); plt.show()
comparison


# take the top-3 options per row from the winning ensemble and write submission.csv
# in the required "ID,Prediction" format
order = np.argsort(-final_probs, axis=1)[:, :3]
preds = [" ".join(OPTIONS[i] for i in row) for row in order]

id_col = "ID" if "ID" in sub.columns else sub.columns[0]
pred_col = "Prediction" if "Prediction" in sub.columns else sub.columns[1]
submission = pd.DataFrame({id_col: test["id"].values, pred_col: preds})
submission.to_csv("submission.csv", index=False)
print(submission.shape)
submission.head()
