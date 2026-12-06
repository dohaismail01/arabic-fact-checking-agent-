"""Retrieval: BM25 (sparse), LSA and trained bi-encoder (dense), hybrid fusion (RRF), cross-encoder reranking,
and ranking metrics (Recall@k, Hit@k, MRR, nDCG)."""
import math
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch

from .nn import pad_batch
from .text import sparse_tokens, tokenize


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        docs = [tokenize(t, stem=True, drop_stop=True) for t in texts]
        vocab = {}
        rows, cols, vals = [], [], []
        for i, d in enumerate(docs):
            for w, tf in Counter(d).items():
                j = vocab.setdefault(w, len(vocab))
                rows.append(i); cols.append(j); vals.append(tf)
        self.vocab = vocab
        tf = sp.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(vocab)), dtype=np.float32)
        dl = np.array([len(d) for d in docs], dtype=np.float32)
        df = np.bincount(tf.indices, minlength=len(vocab))
        self.idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5)).astype(np.float32)
        tf = tf.tocoo()
        norm = k1 * (1 - b + b * dl[tf.row] / dl.mean())
        w = tf.data * (k1 + 1) / (tf.data + norm) * self.idf[tf.col]
        self.W = sp.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape).T.tocsr()  # term x doc

    def scores(self, query):
        ids = [self.vocab[w] for w in set(tokenize(query, stem=True, drop_stop=True)) if w in self.vocab]
        if not ids:
            return np.zeros(self.W.shape[1], dtype=np.float32)
        return np.asarray(self.W[ids].sum(0)).ravel()

    def idf_of(self, word):
        j = self.vocab.get(word)
        return float(self.idf[j]) if j is not None else 0.0


class LSADense:
    """Classic dense baseline: TF-IDF -> truncated SVD (latent semantic analysis)."""

    def __init__(self, texts, dim=256, seed=42):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(tokenizer=lambda t: tokenize(t, stem=True, drop_stop=True), lowercase=False,
                                   token_pattern=None, min_df=2, sublinear_tf=True)
        X = self.vec.fit_transform(texts)
        self.svd = TruncatedSVD(dim, random_state=seed)
        self.E = self._norm(self.svd.fit_transform(X))

    @staticmethod
    def _norm(E):
        return (E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)).astype(np.float32)

    def scores(self, query):
        return self.E @ self._norm(self.svd.transform(self.vec.transform([query])))[0]


class NeuralDense:
    """Trained bi-encoder + FAISS inner-product index."""

    def __init__(self, model, tok, texts, max_len=160, bs=64):
        import faiss
        self.model, self.tok, self.max_len = model, tok, max_len
        self.E = self.encode(texts, bs)
        self.index = faiss.IndexFlatIP(self.E.shape[1])
        self.index.add(self.E)

    @torch.no_grad()
    def encode(self, texts, bs=64, max_len=None):
        self.model.eval()
        out = []
        for i in range(0, len(texts), bs):
            enc = [self.tok.encode_single(t, max_len or self.max_len) for t in texts[i:i + bs]]
            ids, seg, mask = pad_batch([e[0] for e in enc], [e[1] for e in enc])
            out.append(self.model(ids, seg, mask).numpy())
        return np.concatenate(out).astype(np.float32)

    def scores(self, query):
        return self.E @ self.encode([query], max_len=64)[0]


def rrf(score_lists, k=60, top=200, weights=None):
    """(Weighted) reciprocal-rank fusion of several score vectors over the same passages."""
    fused = {}
    weights = weights or [1.0] * len(score_lists)
    for s, w in zip(score_lists, weights):
        if w == 0:
            continue
        order = np.argsort(-s)[:top]
        for r, i in enumerate(order):
            fused[i] = fused.get(i, 0.0) + w / (k + r + 1)
    idx = np.array(sorted(fused, key=fused.get, reverse=True))
    return idx, np.array([fused[i] for i in idx])


class Retriever:
    """Unified retriever over a passage table (pid, doc_id, title, url, text)."""

    def __init__(self, passages, bm25=None, dense=None, lsa=None):
        self.P = passages.reset_index(drop=True)
        self.doc_ids = self.P.doc_id.values
        self.bm25, self.dense, self.lsa = bm25, dense, lsa
        self.dense_weight = 1.0  # weight of the dense ranking in hybrid RRF (BM25 weight = 1); tuned on dev

    def _mask(self, s, exclude_docs):
        if exclude_docs:
            s = s.copy()
            s[np.isin(self.doc_ids, list(exclude_docs))] = -1e9
        return s

    def search(self, query, mode="hybrid", k=50, exclude_docs=None):
        """Returns a list of passage row indices (best first)."""
        if mode == "bm25":
            s = self._mask(self.bm25.scores(query), exclude_docs)
            return list(np.argsort(-s)[:k])
        if mode == "dense":
            s = self._mask(self.dense.scores(query), exclude_docs)
            return list(np.argsort(-s)[:k])
        if mode == "lsa":
            s = self._mask(self.lsa.scores(query), exclude_docs)
            return list(np.argsort(-s)[:k])
        if mode == "hybrid":
            lists = [self._mask(self.bm25.scores(query), exclude_docs), self._mask(self.dense.scores(query), exclude_docs)]
            idx, _ = rrf(lists, top=max(k, 100), weights=[1.0, self.dense_weight])
            if exclude_docs:
                idx = [i for i in idx if self.doc_ids[i] not in exclude_docs]
            return list(idx[:k])
        raise ValueError(mode)


class CrossEncoderReranker:
    """Scores (claim, passage) with the stance cross-encoder; relevance = 1 - P(Unrelated)."""

    def __init__(self, model, tok, unrelated_idx=3, max_len=192):
        self.model, self.tok, self.u, self.max_len = model, tok, unrelated_idx, max_len

    @torch.no_grad()
    def stance_probs(self, claim, texts, bs=32):
        self.model.eval()
        out = []
        for i in range(0, len(texts), bs):
            enc = [self.tok.encode_pair(claim, t, self.max_len) for t in texts[i:i + bs]]
            ids, seg, mask = pad_batch([e[0] for e in enc], [e[1] for e in enc])
            out.append(self.model(ids, seg, mask).softmax(-1).numpy())
        return np.concatenate(out) if out else np.zeros((0, 4))

    def rerank(self, claim, texts):
        probs = self.stance_probs(claim, texts)
        rel = 1 - probs[:, self.u]
        order = np.argsort(-rel)
        return order, rel, probs


class LexicalPairModel:
    """Stance from lexical features: TF-IDF of claim, of evidence, their element-wise product and total overlap -> logistic regression."""

    def __init__(self, C=2.0, seed=42):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        self.vec = TfidfVectorizer(tokenizer=sparse_tokens, lowercase=False, token_pattern=None, min_df=2, sublinear_tf=True)
        self.lr = LogisticRegression(max_iter=3000, C=C, class_weight="balanced", random_state=seed)

    def feats(self, items):
        C = self.vec.transform([c for c, _, _ in items])
        E = self.vec.transform([e for _, e, _ in items])
        P = C.multiply(E)
        return sp.hstack([C, E, P, sp.csr_matrix(np.asarray(P.sum(1)))]).tocsr()

    def fit(self, items):
        self.vec.fit([c for c, _, _ in items] + [e for _, e, _ in items])
        self.lr.fit(self.feats(items), [y for *_, y in items])
        return self

    def predict_proba(self, items):
        return self.lr.predict_proba(self.feats(items))

    def __call__(self, claim, texts):
        return self.predict_proba([(claim, t, 0) for t in texts])


class EnsembleReranker(CrossEncoderReranker):
    """Late fusion of the neural cross-encoder and the lexical model: P = w * P_neural + (1 - w) * P_lexical."""

    def __init__(self, model, tok, lexical, w, unrelated_idx=3, max_len=192):
        super().__init__(model, tok, unrelated_idx, max_len)
        self.lexical, self.w = lexical, w

    def stance_probs(self, claim, texts, bs=32):
        p = super().stance_probs(claim, texts, bs)
        return self.w * p + (1 - self.w) * self.lexical(claim, texts) if len(texts) else p


# ---------------------------------------------------------------------------- metrics
def dedup_docs(passage_idx, doc_ids):
    seen, out = set(), []
    for i in passage_idx:
        d = doc_ids[i]
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def ranking_metrics(ranked_docs, relevant, ks=(1, 5, 10)):
    m = {}
    for k in ks:
        top = ranked_docs[:k]
        hits = len(set(top) & relevant)
        m[f"Recall@{k}"] = hits / len(relevant)
        m[f"Hit@{k}"] = float(hits > 0)
    rr = 0.0
    for r, d in enumerate(ranked_docs, 1):
        if d in relevant:
            rr = 1.0 / r
            break
    m["MRR"] = rr
    dcg = sum(1 / math.log2(r + 1) for r, d in enumerate(ranked_docs[:10], 1) if d in relevant)
    idcg = sum(1 / math.log2(r + 1) for r in range(1, min(len(relevant), 10) + 1))
    m["nDCG@10"] = dcg / idcg
    return m
