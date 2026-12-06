"""Dataset loading: AraStance (claims + news articles), ANS (stance pairs, claims), ASTD (opinion tweets)."""
import hashlib
import json
import os
import re
from collections import Counter

import pandas as pd

from .text import chunk_text, normalize_ar

LABELS = ["SUPPORTED", "REFUTED", "NOT ENOUGH INFO"]
STANCES = ["Agree", "Disagree", "Discuss", "Unrelated"]


def _veracity_from_filename(fn: str) -> str:
    base = fn.split("/")[-1]
    if base.startswith("true"):
        return "true"
    if base.startswith("false"):
        return "false"
    return "unknown"


def claim_verdict_from_stances(stances) -> str:
    """Evidence-based gold verdict (FEVER-style) from the gold article stances of one claim."""
    c = Counter(stances)
    if c["Disagree"] > 0 and c["Disagree"] >= c["Agree"]:
        return "REFUTED"
    if c["Agree"] > 0:
        return "SUPPORTED"
    return "NOT ENOUGH INFO"


def load_arastance(root):
    """Returns (claims_df, articles_df, pairs_df).

    claims_df  : one row per claim (official split kept -> no claim appears in two splits)
    articles_df: one row per unique article (deduplicated by normalised-text hash)
    pairs_df   : (claim_id, doc_id, stance)
    """
    claims, pairs, docs = [], [], {}
    for split in ["train", "dev", "test"]:
        with open(os.path.join(root, f"{split}.jsonl"), encoding="utf-8") as f:
            for i, line in enumerate(f):
                x = json.loads(line)
                cid = f"{split}_{i}"
                n = min(len(x["article"]), len(x["stance"]))
                for j in range(n):
                    body = x["article"][j]
                    key = hashlib.md5(normalize_ar(body)[:3000].encode()).hexdigest()[:12]
                    if key not in docs:
                        docs[key] = dict(doc_id=key, title=x["article_title"][j] if j < len(x["article_title"]) else "",
                                         url=x["article_url"][j] if j < len(x["article_url"]) else "", text=body)
                    pairs.append(dict(claim_id=cid, doc_id=key, stance=x["stance"][j], split=split))
                st = x["stance"][:n]
                claims.append(dict(claim_id=cid, split=split, claim=x["claim"], claim_url=x.get("claim_url", ""),
                                   veracity=_veracity_from_filename(x["filename"]), n_articles=n,
                                   verdict=claim_verdict_from_stances(st)))
    return pd.DataFrame(claims), pd.DataFrame(docs.values()), pd.DataFrame(pairs)


def build_passages(articles_df, size=120, overlap=30):
    rows = []
    for d in articles_df.itertuples():
        for k, ch in enumerate(chunk_text(d.text, size, overlap)):
            rows.append(dict(pid=f"{d.doc_id}#{k}", doc_id=d.doc_id, title=d.title, url=d.url, text=ch))
    return pd.DataFrame(rows)


def load_ans(root):
    stance = {s: pd.read_csv(os.path.join(root, "stance", f"{s}.csv")) for s in ["train", "dev", "test"]}
    claim = {s: pd.read_csv(os.path.join(root, "claim", f"{s}.csv")) for s in ["train", "dev", "test"]}
    return stance, claim


def load_astd(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 2:
                rows.append(dict(text=parts[0], sentiment=parts[1]))
    return pd.DataFrame(rows)


def build_checkworthy(claims_df, ans_claim, astd_df, seed=42):
    """Check-worthiness data.

    Positives (1): factual claims -- AraStance claims (real claims that fact-checkers checked) + ANS claim sentences.
    Negatives (0): subjective / opinion tweets from ASTD (POS, NEG, NEUTRAL classes; OBJ tweets are excluded
    because many of them are themselves factual news statements).
    Split: AraStance claims keep their official split; ANS keeps its split; ASTD is split 70/15/15 with a fixed seed.
    """
    parts = []
    for s in ["train", "dev", "test"]:
        a = claims_df[claims_df.split == s][["claim"]].rename(columns={"claim": "text"}).assign(label=1, source="AraStance", split=s)
        b = ans_claim[s][["claim_s"]].rename(columns={"claim_s": "text"}).assign(label=1, source="ANS", split=s)
        parts += [a, b]
    neg = astd_df[astd_df.sentiment.isin(["POS", "NEG", "NEUTRAL"])].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(neg)
    neg["split"] = ["train"] * int(0.7 * n) + ["dev"] * int(0.15 * n) + ["test"] * (n - int(0.7 * n) - int(0.15 * n))
    parts.append(neg[["text", "split"]].assign(label=0, source="ASTD"))
    df = pd.concat(parts, ignore_index=True)
    df["norm"] = df.text.map(normalize_ar)
    df = df[df.norm.str.len() > 3].drop_duplicates("norm").reset_index(drop=True)
    return df
