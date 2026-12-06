# %% [markdown]
# ### 5.1b AraMiniBERT claim detector
# We fine-tune the pre-trained encoder: the `[CLS]` vector goes to a linear layer.
# Settings: AdamW lr 1e-4, 10 % warm-up then linear decay, batch size 32, 3 epochs, class-weighted loss, best epoch chosen on dev macro-F1.
# This model is the check-worthiness tool the agent uses.

# %%
def single_batch(items, max_len=48):
    enc = [wp.encode_single(t, max_len) for t, _ in items]
    ids, seg, mask = pad_batch([e[0] for e in enc], [e[1] for e in enc])
    return (ids, seg, mask), torch.tensor([y for _, y in items])

set_seed(SEED); t0 = time.time()
tr_items = q(tr_items, 300)
cw_bert = PairClassifier(load_encoder(), 2)
train_classifier(cw_bert, single_batch, tr_items, dv_items, cw_dv.label.values, epochs=3, bs=32, lr=1e-4, class_weights=cls_w)
cw_models["AraMiniBERT"] = cw_bert
cw_preds["AraMiniBERT"] = predict(cw_bert, single_batch, te_items).argmax(1)
cw_results.append(clf_metrics(cw_te.label, cw_preds["AraMiniBERT"], "AraMiniBERT (MLM pre-trained, fine-tuned)"))
cw_challenge.append(clf_metrics(challenge.label, predict(cw_bert, single_batch, ch_items).argmax(1), "AraMiniBERT"))
print(f"trained in {time.time() - t0:.0f}s")
cw_table = pd.DataFrame(cw_results).round(4); cw_ch_table = pd.DataFrame(cw_challenge).round(3)
display(Markdown("**Check-worthiness, held-out test set**")); display(cw_table)
display(Markdown("**Hand-written challenge set (30 sentences: dialect claims, MSA opinions, questions)**")); display(cw_ch_table)

fig, axes = plt.subplots(1, 4, figsize=(17, 3.4))
for ax, (n, p) in zip(axes, cw_preds.items()):
    sns.heatmap(confusion_matrix(cw_te.label, p), annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False,
                xticklabels=["not CW", "CW"], yticklabels=["not CW", "CW"]); ax.set_title(n); ax.set_xlabel("predicted")
plt.tight_layout(); plt.savefig("figures/claimdet_confusion.png", dpi=120); plt.show()

@torch.no_grad()
def checkworthy_prob(text):
    cw_bert.eval()
    (ids, seg, mask), _ = single_batch([(text, 0)])
    return float(cw_bert(ids, seg, mask).softmax(-1)[0, 1])

# %% [markdown]
# **Reading the results.** On the in-distribution test set all models score about 94–97 % F1, so the task looks easy.
# The challenge set is the honest test: the TF-IDF baseline drops sharply because it partly learned *style*, while the neural models generalise better.
# We report this as a limitation. Better negatives (for example CheckThat! tweets labelled for check-worthiness) would fix it.

# %% [markdown]
# ### 5.2 Retrieval (RAG): sparse, dense, hybrid
#
# **Corpus:** 22,763 passages from 2,296 Arabic news articles.
#
# | Retriever | How it works |
# |---|---|
# | **BM25** | our own sparse-matrix implementation (k1 = 1.5, b = 0.75) over stemmed, stop-word-filtered tokens |
# | **LSA** | TF-IDF → 256-d truncated SVD, cosine similarity (classic dense baseline) |
# | **Bi-encoder** (ours) | AraMiniBERT, mean-pooled and projected to 256-d, L2-normalised; trained with an **in-batch-negatives contrastive loss** (InfoNCE, temperature 0.05) on (claim, evidence passage) pairs from *training* claims plus ANS headline pairs; indexed with **FAISS** |
# | **Hybrid** | **Reciprocal Rank Fusion**: score(p) = Σ 1/(60 + rank_i(p)) over BM25 and the bi-encoder |
# | **+ Reranker** | the verifier of Section 5.3 rescores the top 30 by relevance = 1 − P(Unrelated) |
#
# **Relevance labels:** an article is relevant to a claim if its gold stance is Agree, Disagree or Discuss. Passages are mapped to articles (duplicates removed) before computing **Recall@k, Hit@k, MRR and nDCG@10** on the **test claims** that have at least one relevant article.

# %% WRITEFILE afc/retrieval.py

# %%
from afc.retrieval import BM25, LSADense, NeuralDense, Retriever, CrossEncoderReranker, rrf, dedup_docs, ranking_metrics
t0 = time.time(); bm25 = BM25(passages.text.tolist()); print(f"BM25 index: {len(bm25.vocab)} terms, {time.time() - t0:.0f}s")
t0 = time.time(); lsa = LSADense(passages.text.tolist(), dim=256); print(f"LSA index: {time.time() - t0:.0f}s")

# evidence-passage selection: for every (claim, article) pair keep the article's passage with the highest BM25 score for the claim.
# These (claim, passage, stance) triples train the cross-encoder and the bi-encoder.
doc_rows = passages.groupby("doc_id").indices
def best_passages(claim_text, doc_id, scores, n=1):
    rows = doc_rows[doc_id]
    return [passages.text.iat[r] for r in rows[np.argsort(-scores[rows])[:n]]]

claim_scores = {c.claim_id: bm25.scores(c.claim) for c in claims.itertuples()}
pairs["evidence"] = [best_passages(None, p.doc_id, claim_scores[p.claim_id])[0] for p in pairs.itertuples()]
pairs = pairs.merge(claims[["claim_id", "claim"]], on="claim_id")
rel_docs = pairs[pairs.stance != "Unrelated"].groupby("claim_id").doc_id.agg(set).to_dict()
all_docs_of = pairs.groupby("claim_id").doc_id.agg(set).to_dict()
print("example evidence pair:"); display(pairs[pairs.stance == "Disagree"].head(2)[["claim", "stance", "evidence"]])
