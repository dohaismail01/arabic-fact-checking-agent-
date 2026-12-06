"""Masked-language-model pre-training of AraMiniBERT on unlabeled Arabic text (news articles, tweets, headlines)."""
import math
import random
import time

import torch
import torch.nn.functional as F

from .nn import MLMHead


def build_mlm_sequences(tok, texts, seq_len=128):
    """Concatenate tokenised texts into a stream and cut it into fixed-length blocks ([CLS] ... [SEP])."""
    cls_id, sep_id = tok.id("[CLS]"), tok.id("[SEP]")
    stream, seqs = [], []
    for t in texts:
        stream.extend(tok.ids(t) + [sep_id])
        while len(stream) >= seq_len - 1:
            seqs.append([cls_id] + stream[: seq_len - 1])
            stream = stream[seq_len - 1:]
    return seqs


def mask_tokens(ids, tok, p=0.15):
    """BERT masking: 15% of tokens are targets; of those 80% -> [MASK], 10% -> random token, 10% unchanged."""
    labels = ids.clone()
    special = (ids == tok.id("[CLS]")) | (ids == tok.id("[SEP]")) | (ids == 0)
    prob = torch.full(ids.shape, p)
    prob[special] = 0
    target = torch.bernoulli(prob).bool()
    labels[~target] = -100
    inp = ids.clone()
    r = torch.rand(ids.shape)
    inp[target & (r < 0.8)] = tok.id("[MASK]")
    rnd = target & (r >= 0.8) & (r < 0.9)
    inp[rnd] = torch.randint(5, tok.vocab_size, (int(rnd.sum()),))
    return inp, labels


def pretrain_mlm(enc, tok, seqs, epochs=3, bs=32, lr=5e-4, time_budget_min=None, log=print, seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    head = MLMHead(enc)
    params = list(enc.parameters()) + [p for n, p in head.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(seqs) / bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / (0.06 * steps)) * max(0.02, 1 - s / steps))
    history, step, t_start = [], 0, time.time()
    enc.train()
    head.train()
    for ep in range(epochs):
        random.shuffle(seqs)
        tot, n = 0.0, 0
        for i in range(0, len(seqs), bs):
            ids = torch.tensor(seqs[i:i + bs])
            inp, labels = mask_tokens(ids, tok)
            seg = torch.zeros_like(ids)
            h = enc(inp, seg, ids != 0)
            sel = labels != -100
            loss = F.cross_entropy(head(h[sel]), labels[sel])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            tot += loss.item()
            n += 1
            if step % 100 == 0:
                history.append(dict(step=step, loss=tot / n, minutes=(time.time() - t_start) / 60))
                log(f"  step {step}/{steps} epoch {ep + 1} mlm_loss={tot / n:.3f} ({(time.time() - t_start) / 60:.1f} min)")
            if time_budget_min and (time.time() - t_start) / 60 > time_budget_min:
                log("  time budget reached")
                return history, head
    return history, head
