"""Neural building blocks implemented from scratch in PyTorch:
WordPiece tokenizer wrapper, a small BERT-style Transformer encoder ("AraMiniBERT"), LoRA, CNN and BiLSTM classifiers,
and generic training / prediction loops."""
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .text import normalize_ar


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# =============================================================================
# Tokenizer (WordPiece trained on our own Arabic corpus)
# =============================================================================
class ArabicWordPiece:
    SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]

    def __init__(self, tok=None):
        self.tok = tok

    @classmethod
    def train(cls, texts, vocab_size=16000, min_frequency=2):
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
        tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        trainer = trainers.WordPieceTrainer(vocab_size=vocab_size, min_frequency=min_frequency, special_tokens=cls.SPECIAL)
        tok.train_from_iterator((normalize_ar(t) for t in texts), trainer)
        return cls(tok)

    def save(self, path):
        self.tok.save(path)

    @classmethod
    def load(cls, path):
        from tokenizers import Tokenizer
        return cls(Tokenizer.from_file(path))

    @property
    def vocab_size(self):
        return self.tok.get_vocab_size()

    def id(self, t):
        return self.tok.token_to_id(t)

    def ids(self, text):
        return self.tok.encode(normalize_ar(text)).ids

    def encode_single(self, text, max_len=64):
        ids = self.ids(text)[: max_len - 2]
        return [self.id("[CLS]")] + ids + [self.id("[SEP]")], [0] * (len(ids) + 2)

    def encode_pair(self, a, b, max_len=192, max_a=48):
        ia = self.ids(a)[:max_a]
        ib = self.ids(b)[: max_len - len(ia) - 3]
        ids = [self.id("[CLS]")] + ia + [self.id("[SEP]")] + ib + [self.id("[SEP]")]
        seg = [0] * (len(ia) + 2) + [1] * (len(ib) + 1)
        return ids, seg


def pad_batch(seqs, segs=None, pad_id=0):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    seg = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        if segs is not None:
            seg[i, : len(s)] = torch.tensor(segs[i])
    return ids, seg, (ids != pad_id)


# =============================================================================
# LoRA: low-rank adaptation of a frozen Linear layer
# =============================================================================
class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x, with W frozen, A ~ N(0, 1/r), B = 0 at init (so training starts from W)."""

    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) / r)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + self.drop(x) @ self.A.t() @ self.B.t() * self.scale


def apply_lora(model, r=8, alpha=16, targets=("q", "k", "v", "o"), train_modules=("head",)):
    """Freeze the whole model, wrap the target Linear layers with LoRA, keep `train_modules` trainable."""
    for p in model.parameters():
        p.requires_grad = False
    for module in list(model.modules()):
        for name in targets:
            child = getattr(module, name, None)
            if isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, r, alpha))
    for name in train_modules:
        m = getattr(model, name, None)
        if m is not None:
            for p in m.parameters():
                p.requires_grad = True
    return model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, train


# =============================================================================
# AraMiniBERT: a small BERT-style encoder (pre-trained with MLM on our corpus)
# =============================================================================
class SelfAttention(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.h, self.dk = h, d // h
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):
        B, L, D = x.shape
        q = self.q(x).view(B, L, self.h, self.dk).transpose(1, 2)
        k = self.k(x).view(B, L, self.h, self.dk).transpose(1, 2)
        v = self.v(x).view(B, L, self.h, self.dk).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)
        att = att.masked_fill(~mask[:, None, None, :], -1e9)
        att = self.drop(att.softmax(-1))
        self.last_attention = att.detach()  # kept for explanation / visualisation
        out = (att @ v).transpose(1, 2).reshape(B, L, D)
        return self.o(out)


class Block(nn.Module):
    def __init__(self, d, h, ff, drop):
        super().__init__()
        self.att = SelfAttention(d, h, drop)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):
        # pre-LayerNorm residual block (more stable than post-LN when training from scratch on little data)
        x = x + self.drop(self.att(self.ln1(x), mask))
        return x + self.drop(self.ff(self.ln2(x)))


class MiniBERT(nn.Module):
    def __init__(self, vocab_size, d=256, layers=4, heads=4, ff=1024, max_len=256, drop=0.1):
        super().__init__()
        self.cfg = dict(vocab_size=vocab_size, d=d, layers=layers, heads=heads, ff=ff, max_len=max_len, drop=drop)
        self.tok = nn.Embedding(vocab_size, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        self.seg = nn.Embedding(2, d)
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList(Block(d, heads, ff, drop) for _ in range(layers))
        self.ln_out = nn.LayerNorm(d)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        # BERT initialisation: N(0, 0.02) weights, zero biases (keeps the tied MLM logits small at the start)
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, ids, seg, mask):
        pos = torch.arange(ids.size(1), device=ids.device)[None]
        x = self.drop(self.ln(self.tok(ids) + self.pos(pos) + self.seg(seg)))
        for b in self.blocks:
            x = b(x, mask)
        return self.ln_out(x)


class MLMHead(nn.Module):
    def __init__(self, enc: MiniBERT):
        super().__init__()
        d = enc.cfg["d"]
        self.transform = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d))
        self.bias = nn.Parameter(torch.zeros(enc.cfg["vocab_size"]))
        self.enc = enc

    def forward(self, h):
        return self.transform(h) @ self.enc.tok.weight.t() + self.bias  # weight tying


class PairClassifier(nn.Module):
    """[CLS] claim [SEP] evidence [SEP] -> class logits (cross-encoder; used for stance/verdict + reranking)."""

    def __init__(self, enc: MiniBERT, n_classes, drop=0.1):
        super().__init__()
        self.enc = enc
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(enc.cfg["d"], n_classes))

    def forward(self, ids, seg, mask):
        return self.head(self.enc(ids, seg, mask)[:, 0])


class BiEncoder(nn.Module):
    """Dense retriever: mean-pooled MiniBERT embeddings, L2-normalised."""

    def __init__(self, enc: MiniBERT, out_dim=256):
        super().__init__()
        self.enc = enc
        self.proj = nn.Linear(enc.cfg["d"], out_dim)

    def forward(self, ids, seg, mask):
        h = self.enc(ids, seg, mask)
        m = mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return F.normalize(self.proj(pooled), dim=-1)


# =============================================================================
# CNN and BiLSTM text classifiers (word-level, FastText-initialised embeddings)
# =============================================================================
class KimCNN(nn.Module):
    def __init__(self, emb_matrix, n_classes=2, kernels=(2, 3, 4), filters=100, drop=0.5, freeze=False):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb_matrix, dtype=torch.float), freeze=freeze, padding_idx=0)
        d = emb_matrix.shape[1]
        self.convs = nn.ModuleList(nn.Conv1d(d, filters, k) for k in kernels)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(filters * len(kernels), n_classes)

    def forward(self, ids, *_):
        x = self.emb(ids).transpose(1, 2)
        if x.size(2) < 4:
            x = F.pad(x, (0, 4 - x.size(2)))
        x = torch.cat([F.relu(c(x)).max(2).values for c in self.convs], 1)
        return self.fc(self.drop(x))


class BiLSTMAttn(nn.Module):
    def __init__(self, emb_matrix, n_classes=2, hidden=128, drop=0.3, freeze=False):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb_matrix, dtype=torch.float), freeze=freeze, padding_idx=0)
        self.lstm = nn.LSTM(emb_matrix.shape[1], hidden, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hidden, 1)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, ids, *_):
        mask = ids != 0
        h, _ = self.lstm(self.emb(ids))
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e9).softmax(-1)
        self.last_attention = a.detach()
        return self.fc(self.drop((h * a.unsqueeze(-1)).sum(1)))


class WordVocab:
    """Word-level vocabulary for the CNN / LSTM models, with an embedding matrix from a gensim FastText model."""

    def __init__(self, texts, min_count=2):
        from collections import Counter
        c = Counter(w for t in texts for w in normalize_ar(t).split())
        self.itos = ["<pad>", "<unk>"] + [w for w, n in c.most_common() if n >= min_count]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, text, max_len=64):
        return [self.stoi.get(w, 1) for w in normalize_ar(text).split()][:max_len] or [1]

    def matrix(self, ft_model):
        d = ft_model.vector_size
        M = np.zeros((len(self.itos), d), dtype=np.float32)
        for i, w in enumerate(self.itos[1:], 1):
            M[i] = ft_model.wv[w]  # FastText builds vectors for OOV words from character n-grams
        return M


# =============================================================================
# Generic training / prediction
# =============================================================================
def train_classifier(model, make_batch, train_items, dev_items, dev_labels, epochs=5, bs=32, lr=3e-4,
                     class_weights=None, eval_fn=None, log=print, weight_decay=0.01, warmup=0.1, patience=None):
    """Trains with AdamW + linear warmup/decay, keeps the best dev checkpoint (by eval_fn, default macro-F1)."""
    from sklearn.metrics import f1_score
    eval_fn = eval_fn or (lambda y, p: f1_score(y, p, average="macro"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    steps = epochs * math.ceil(len(train_items) / bs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / max(1, warmup * steps)) * max(0.0, (steps - s) / steps) if warmup else 1.0)
    w = torch.tensor(class_weights, dtype=torch.float) if class_weights is not None else None
    best, best_state, history, bad = -1, None, [], 0
    for ep in range(epochs):
        model.train()
        random.shuffle(train_items)
        t0, tot = time.time(), 0.0
        for i in range(0, len(train_items), bs):
            chunk = train_items[i:i + bs]
            x, y = make_batch(chunk)
            loss = F.cross_entropy(model(*x), y, weight=w)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(chunk)
        preds = predict(model, make_batch, dev_items, bs=64).argmax(1)
        score = eval_fn(dev_labels, preds)
        history.append(dict(epoch=ep + 1, train_loss=tot / len(train_items), dev_score=score, secs=time.time() - t0))
        log(f"  epoch {ep + 1}: loss={tot / len(train_items):.4f} dev={score:.4f} ({time.time() - t0:.0f}s)")
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if patience and bad >= patience:
                break
    model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict(model, make_batch, items, bs=64):
    model.eval()
    outs = []
    for i in range(0, len(items), bs):
        x, _ = make_batch(items[i:i + bs])
        outs.append(model(*x).softmax(-1))
    return torch.cat(outs).numpy()
