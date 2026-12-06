# %% [markdown]
# ### 5.2b Training the dense bi-encoder
# Positives: (claim, best passage of each *relevant* article) for **training claims only**, plus ANS (headline, rewritten headline) pairs, which share a topic.
# The other passages in the same batch act as negatives (InfoNCE loss, temperature τ = 0.05). Both towers share one AraMiniBERT encoder (siamese).

# %%
import torch.nn.functional as F
bi_pairs = [(p.claim, p.evidence) for p in pairs[(pairs.split == "train") & (pairs.stance != "Unrelated")].itertuples()]
bi_pairs += [(r.s2, r.s1) for r in ans_stance["train"].itertuples()]
bi_pairs = q(bi_pairs, 200)
if QUICK:  # smoke test: index only the articles of dev/test claims
    keep_c = list(claims[claims.split == "dev"].claim_id[:15]) + list(claims[claims.split == "test"].claim_id[:15])
    passages = passages[passages.doc_id.isin(pairs[pairs.claim_id.isin(keep_c)].doc_id)].reset_index(drop=True)
print("bi-encoder training pairs:", len(bi_pairs))

def train_biencoder(epochs=3, bs=32, lr=1e-4, temp=0.05):
    set_seed(SEED)
    model = BiEncoder(load_encoder(), 256)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * int(np.ceil(len(bi_pairs) / bs))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / (0.1 * steps)) * max(0, 1 - s / steps))
    hist = []
    for ep in range(epochs):
        model.train(); random.shuffle(bi_pairs); tot, t0 = 0.0, time.time()
        for i in range(0, len(bi_pairs), bs):
            b = bi_pairs[i:i + bs]
            qa = [wp.encode_single(q, 48) for q, _ in b]; pa = [wp.encode_single(p, MAXLEN) for _, p in b]
            q = model(*pad_batch([x[0] for x in qa], [x[1] for x in qa])); p = model(*pad_batch([x[0] for x in pa], [x[1] for x in pa]))
            logits = q @ p.t() / temp
            target = torch.arange(len(b))
            loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target)) / 2
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item() * len(b)
        hist.append(tot / len(bi_pairs)); print(f"  epoch {ep + 1}: InfoNCE loss {hist[-1]:.4f} ({time.time() - t0:.0f}s)")
    return model

biencoder = train_biencoder()
torch.save(biencoder.state_dict(), "artifacts/biencoder.pt")
t0 = time.time()
dense = NeuralDense(biencoder, wp, passages.text.tolist(), max_len=MAXLEN)
print(f"encoded {len(passages)} passages into a FAISS index ({dense.index.ntotal} vectors) in {(time.time() - t0) / 60:.1f} min")
import faiss; faiss.write_index(dense.index, "artifacts/passages.faiss")

if QUICK:
    bm25, lsa = BM25(passages.text.tolist()), LSADense(passages.text.tolist(), dim=64)
retriever = Retriever(passages, bm25=bm25, dense=dense, lsa=lsa)
neural_reranker = CrossEncoderReranker(stance_model, wp, unrelated_idx=S2I["Unrelated"], max_len=MAXLEN)
reranker = EnsembleReranker(stance_model, wp, lexical, W_ENS, unrelated_idx=S2I["Unrelated"], max_len=MAXLEN)

# %% [markdown]
# **Tuning the hybrid on dev.** Plain RRF gives BM25 and the dense retriever equal votes. Our from-scratch bi-encoder is much weaker than BM25, so we tune the weight of the dense ranking (BM25 weight = 1) on the **dev** claims by MRR.

# %%
dev_rel = claims[(claims.split == "dev") & claims.claim_id.isin(rel_docs)]
tune = []
for wd in [0.0, 0.1, 0.25, 0.5, 1.0]:
    retriever.dense_weight = wd
    m = pd.DataFrame([ranking_metrics(dedup_docs(retriever.search(c.claim, "hybrid", k=100), retriever.doc_ids), rel_docs[c.claim_id]) for c in dev_rel.itertuples()]).mean()
    tune.append(dict(dense_weight=wd, **m[["Hit@5", "MRR", "nDCG@10"]].to_dict()))
tune = pd.DataFrame(tune).round(4); display(tune)
retriever.dense_weight = float(tune.sort_values(["MRR", "dense_weight"], ascending=[False, False]).iloc[0].dense_weight)
print("chosen dense weight:", retriever.dense_weight)

# %% [markdown]
# ### 5.2c Retrieval evaluation (test claims)
# "hybrid" uses the dense weight tuned on dev; "hybrid (equal RRF)" is the untuned version. Each method returns its top 100 passages, which are mapped to unique articles. The reranked variants rescore the hybrid top 30, either with the AraMiniBERT cross-encoder alone ("neural reranker") or with the ensemble verifier of Section 5.3b ("reranker", the one used in the pipeline).

# %%
def eval_retrieval(split="test", rerank_top=30):
    rows = []
    sub = q(claims[(claims.split == split) & claims.claim_id.isin(rel_docs)], 15)
    for c in sub.itertuples():
        rel = rel_docs[c.claim_id]
        runs = {m: retriever.search(c.claim, mode=m, k=100) for m in ["bm25", "lsa", "dense", "hybrid"]}
        wd, retriever.dense_weight = retriever.dense_weight, 1.0
        runs["hybrid (equal RRF)"] = retriever.search(c.claim, mode="hybrid", k=100)
        retriever.dense_weight = wd
        top = runs["hybrid"][:rerank_top]
        texts = [passages.text.iat[i] for i in top]
        order, _, _ = neural_reranker.rerank(c.claim, texts)
        runs["hybrid + neural reranker"] = [top[i] for i in order] + runs["hybrid"][rerank_top:]
        order, _, _ = reranker.rerank(c.claim, texts)
        runs["hybrid + reranker"] = [top[i] for i in order] + runs["hybrid"][rerank_top:]
        for m, idx in runs.items():
            rows.append(dict(claim_id=c.claim_id, method=m, **ranking_metrics(dedup_docs(idx, retriever.doc_ids), rel)))
    return pd.DataFrame(rows)

t0 = time.time()
ret_df = eval_retrieval("test")
order_m = ["bm25", "lsa", "dense", "hybrid (equal RRF)", "hybrid", "hybrid + neural reranker", "hybrid + reranker"]
ret_table = ret_df.groupby("method").mean(numeric_only=True).loc[order_m].round(4)
print(f"{ret_df.claim_id.nunique()} test claims with >=1 relevant article; {(time.time() - t0) / 60:.1f} min")
display(ret_table[["Recall@1", "Recall@5", "Recall@10", "Hit@1", "Hit@5", "MRR", "nDCG@10"]])
ax = ret_table[["Recall@5", "Hit@5", "MRR", "nDCG@10"]].plot.bar(rot=0, figsize=(10, 3.6), title="Retrieval on test claims")
plt.tight_layout(); plt.savefig("figures/retrieval_results.png", dpi=120); plt.show()
