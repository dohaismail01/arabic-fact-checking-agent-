# %% [markdown]
# ### 5.3 Verdict model: stance cross-encoder (NLI pre-fine-tuning → claim/evidence fine-tuning)
#
# The verifier reads `[CLS] claim [SEP] evidence passage [SEP]` (segment ids 0 and 1, at most 160 WordPiece tokens) and predicts
# **Agree / Disagree / Discuss / Unrelated**. The stance probabilities serve two roles:
# - **Reranker:** relevance = 1 − P(Unrelated).
# - **Verifier:** the Agree / Disagree / Discuss mass of the relevant passages is aggregated into the claim verdict (Section 5.5).
#
# In the final pipeline these probabilities come from an ensemble of this cross-encoder and a lexical model (Section 5.3b).
#
# **Two-stage fine-tuning** (as in our plan): the MLM-pre-trained encoder is first fine-tuned on **ANS** stance pairs (headline vs paraphrase or contradiction; agree / disagree / other), which works like Arabic NLI.
# It is then fine-tuned on **AraStance** (claim, best evidence passage) pairs. We add one random passage per training claim as an extra *Unrelated* example, because at test time the reranker also sees passages from unrelated topics.
#
# **Hyper-parameters:** AdamW (lr 1e-4, weight decay 0.01), 10 % warm-up then linear decay, batch size 16, 2 epochs (ANS) + 6 epochs (AraStance).
# The loss is cross-entropy with class weights inversely proportional to class frequency, which counters the 55 % *Unrelated* imbalance. We keep the checkpoint with the best dev macro-F1.
#
# **Baselines and ablations** (all scored on the same AraStance test pairs):
# 1. TF-IDF features of claim, evidence and their element-wise product + logistic regression.
# 2. **Claim-only** cross-encoder (evidence removed). This tests whether the model really uses the evidence.
# 3. Without the ANS (NLI) stage.
# 4. Without MLM pre-training (random initialisation).
# 5. **LoRA** instead of full fine-tuning (Section 5.4).

# %%
S2I = {s: i for i, s in enumerate(STANCES)}
ANS_MAP = {"agree": 0, "disagree": 1, "other": 2}
MAXLEN = 160
rng = random.Random(SEED)
all_doc_ids = passages.doc_id.unique()

def stance_items(split, add_random=False):
    sub = pairs[pairs.split == split]
    items = [(p.claim, p.evidence, S2I[p.stance]) for p in sub.itertuples()]
    if add_random:
        for c in claims[claims.split == split].itertuples():
            d = rng.choice(all_doc_ids)
            while d in all_docs_of.get(c.claim_id, ()):
                d = rng.choice(all_doc_ids)
            items.append((c.claim, passages.text.iat[rng.choice(doc_rows[d])], S2I["Unrelated"]))
    return items

st_tr, st_dv, st_te = stance_items("train", add_random=True), stance_items("dev"), stance_items("test")
ans_tr = [(r.s2, r.s1, ANS_MAP[r.stance]) for r in ans_stance["train"].itertuples()]
ans_dv = [(r.s2, r.s1, ANS_MAP[r.stance]) for r in ans_stance["dev"].itertuples()]
y_dv, y_te = np.array([y for *_, y in st_dv]), np.array([y for *_, y in st_te])
st_w = (len(st_tr) / (4 * np.bincount([y for *_, y in st_tr], minlength=4))).tolist()
st_tr, ans_tr = q(st_tr, 200), q(ans_tr, 200)
print("AraStance stance items: train", len(st_tr), "dev", len(st_dv), "test", len(st_te), "| ANS train", len(ans_tr))
print("class weights:", dict(zip(STANCES, np.round(st_w, 2))))

def pair_batch(items, claim_only=False):
    enc = [wp.encode_pair(c, "" if claim_only else e, MAXLEN) for c, e, _ in items]
    ids, seg, mask = pad_batch([x[0] for x in enc], [x[1] for x in enc])
    return (ids, seg, mask), torch.tensor([y for *_, y in items])

def stance_report(probs, name, y=y_te):
    p = probs.argmax(1)
    f = f1_score(y, p, average=None, labels=range(4))
    return dict(model=name, accuracy=accuracy_score(y, p), macro_F1=f1_score(y, p, average="macro"),
                **{f"F1_{s}": f[i] for i, s in enumerate(STANCES)})

stance_rows, stance_probs = [], {}

# --- baseline: TF-IDF pair features (claim, evidence, element-wise product, overlap) + logistic regression
from afc.retrieval import LexicalPairModel, EnsembleReranker
lexical = LexicalPairModel(C=2).fit(st_tr)
stance_probs["TF-IDF + LR"] = lexical.predict_proba(st_te)
stance_rows.append(stance_report(stance_probs["TF-IDF + LR"], "TF-IDF pair features + LR (baseline)"))
pd.DataFrame(stance_rows).round(4)

# %%
def finetune_stance(enc, use_ans=True, claim_only=False, lora=None, epochs=4, lr=1e-4, tag=""):
    """enc -> (optional) ANS stage -> AraStance stage. lora=(r, alpha) freezes the encoder and trains LoRA adapters + head."""
    set_seed(SEED); t0 = time.time()
    model = PairClassifier(enc, 4)
    mk = (lambda it: pair_batch(it, claim_only))
    if use_ans:
        print(f"[{tag}] stage 1: ANS (NLI-style) fine-tuning")
        train_classifier(model, mk, list(ans_tr), ans_dv, np.array([y for *_, y in ans_dv]), epochs=2, bs=16, lr=lr)
    if lora:
        apply_lora(model, r=lora[0], alpha=lora[1], targets=("q", "k", "v", "o"), train_modules=("head",))
    total, trainable = count_params(model)
    print(f"[{tag}] stage 2: AraStance fine-tuning | trainable params {trainable:,} / {total:,} ({trainable / total:.1%})")
    hist = train_classifier(model, mk, list(st_tr), st_dv, y_dv, epochs=epochs, bs=16, lr=lr if not lora else 1e-3, class_weights=st_w)
    probs = predict(model, mk, st_te)
    print(f"[{tag}] done in {(time.time() - t0) / 60:.1f} min")
    return model, probs, hist, dict(trainable=trainable, total=total, minutes=(time.time() - t0) / 60)

# MAIN model: MLM pre-training -> ANS -> AraStance (full fine-tuning)
stance_model, stance_probs["AraMiniBERT (MLM→ANS→AraStance)"], main_hist, main_cost = finetune_stance(load_encoder(), epochs=6, tag="main")
stance_rows.append(stance_report(stance_probs["AraMiniBERT (MLM→ANS→AraStance)"], "AraMiniBERT: MLM → ANS → AraStance (main)"))
torch.save(stance_model.state_dict(), "artifacts/stance_cross_encoder.pt")
pd.DataFrame(stance_rows).round(4)

# %% [markdown]
# **Ablations.** Each run below removes one ingredient. To fit the CPU budget, ablations train on AraStance for 3 epochs instead of 6. Compare them with each other and with the claim-only run, which uses the same budget.

# %%
abl = {}
abl["claim-only (no evidence)"] = finetune_stance(load_encoder(), claim_only=True, epochs=3, tag="claim-only")
abl["no ANS/NLI stage"] = finetune_stance(load_encoder(), use_ans=False, epochs=3, tag="no-NLI")
abl["no MLM pre-training"] = finetune_stance(load_encoder(pretrained=False), epochs=3, tag="no-MLM")
for k, v in abl.items():
    stance_probs[k] = v[1]; stance_rows.append(stance_report(v[1], "ablation: " + k))
# equal-budget comparison: the main model ran 6 AraStance epochs, the ablations 3, so compare dev macro-F1 after 3 epochs
budget = {"full model (MLM → ANS → AraStance)": main_hist, **{k: v[2] for k, v in abl.items()}}
display(pd.DataFrame([dict(model=k, **{f"dev macro-F1 after epoch {e['epoch']}": e["dev_score"] for e in h[:3]}) for k, h in budget.items()]).round(4))

# %% [markdown]
# ### 5.4 LoRA: parameter-efficient fine-tuning (implemented from scratch)
# LoRA freezes a pre-trained weight matrix $W$ and learns a low-rank update: $h = Wx + \frac{\alpha}{r} B A x$, with $A \in \mathbb{R}^{r \times d}$ and $B \in \mathbb{R}^{d \times r}$.
# $B$ starts at zero, so training begins exactly from the pre-trained model.
# We wrap the **query, key, value and output projections of all 4 attention layers** (rank r = 8, α = 16, dropout 0.05) and train only the adapters plus the classification head.
# The higher learning rate (1e-3) is standard for LoRA. This is the same technique used to fine-tune LLMs such as Qwen. Here we measure the accuracy versus trainable-parameter trade-off on our own Transformer.

# %%
lora_model, stance_probs["LoRA r=8"], lora_hist, lora_cost = finetune_stance(load_encoder(), lora=(8, 16), epochs=6, tag="LoRA")
stance_rows.append(stance_report(stance_probs["LoRA r=8"], "LoRA (r=8, α=16 on q,k,v,o) after ANS stage"))
torch.save({k: v for k, v in lora_model.state_dict().items() if ".A" in k or ".B" in k or k.startswith("head")}, "artifacts/stance_lora_adapter.pt")
stance_table = pd.DataFrame(stance_rows).round(4)
display(stance_table)
cost = pd.DataFrame([dict(method="full fine-tuning", **main_cost), dict(method="LoRA r=8", **lora_cost)])
cost["adapter size (MB)"] = [os.path.getsize("artifacts/stance_cross_encoder.pt") / 1e6, os.path.getsize("artifacts/stance_lora_adapter.pt") / 1e6]
display(cost.round(3))

# %% [markdown]
# ### 5.3b Ensemble verifier (neural + lexical)
# The TF-IDF pair model is a strong baseline on AraStance. Stance often depends on exact lexical overlap (shared names, numbers, negation words), and a few thousand training pairs are not enough for a small from-scratch Transformer to learn all of it.
# The two models make different kinds of errors, so we combine them by **late fusion**: $P = w\,P_{\text{AraMiniBERT}} + (1-w)\,P_{\text{TF-IDF}}$.
# The weight $w$ is chosen by grid search on **dev** macro-F1. The pipeline's reranker and verifier use this ensemble, and the table keeps each model's own score so the contribution of each is visible.

# %%
ce_dv = predict(stance_model, pair_batch, st_dv); lr_dv = lexical.predict_proba(st_dv)
ws = np.round(np.linspace(0, 1, 11), 2)
dev_f1 = [f1_score(y_dv, (w * ce_dv + (1 - w) * lr_dv).argmax(1), average="macro") for w in ws]
W_ENS = float(ws[int(np.argmax(dev_f1))])
print("dev macro-F1 by neural weight w:", {float(w): round(float(f), 3) for w, f in zip(ws, dev_f1)})
print(f"chosen w = {W_ENS}")
stance_probs["Ensemble"] = W_ENS * stance_probs["AraMiniBERT (MLM→ANS→AraStance)"] + (1 - W_ENS) * stance_probs["TF-IDF + LR"]
stance_rows.append(stance_report(stance_probs["Ensemble"], f"Ensemble {W_ENS:.1f}·AraMiniBERT + {1 - W_ENS:.1f}·TF-IDF (used in pipeline)"))
stance_table = pd.DataFrame(stance_rows).round(4)
display(stance_table)

# %%
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
main_p = stance_probs["Ensemble"].argmax(1)
sns.heatmap(confusion_matrix(y_te, main_p, labels=range(4)), annot=True, fmt="d", cmap="Blues", ax=ax[0], xticklabels=STANCES, yticklabels=STANCES)
ax[0].set_title("Ensemble verifier: test confusion matrix"); ax[0].set_xlabel("predicted"); ax[0].set_ylabel("gold")
stance_table.set_index("model")["macro_F1"].sort_values().plot.barh(ax=ax[1], color="#4C72B0", title="Stance macro-F1 (test pairs)")
plt.tight_layout(); plt.savefig("figures/stance_results.png", dpi=120); plt.show()

# robustness: is any model just memorising articles? Compare test pairs whose article never appears with a training claim.
unseen = ~pairs[pairs.split == "test"].doc_id.isin(train_docs).values
display(pd.DataFrame([dict(model=k, **{f"macro-F1 unseen articles (n={unseen.sum()})": f1_score(y_te[unseen], v.argmax(1)[unseen], average="macro"),
                                       f"macro-F1 seen articles (n={(~unseen).sum()})": f1_score(y_te[~unseen], v.argmax(1)[~unseen], average="macro")})
                      for k, v in stance_probs.items()]).round(4))
