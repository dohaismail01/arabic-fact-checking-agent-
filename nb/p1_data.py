# %% [markdown]
# ## 2. Datasets
#
# | Dataset | What we use it for | Size | Licence / source |
# |---|---|---|---|
# | **AraStance** (Alhindi et al., NLP4IF @ NAACL 2021) | Main dataset. 910 claims from Arabic fact-checking sites. Each claim comes with news articles labelled **Agree / Disagree / Discuss / Unrelated**. The articles form our **evidence corpus** | 910 claims, 4,063 claim–article pairs, 2,296 unique articles | github.com/Tariq60/arastance (research data released with the paper) |
# | **ANS** (Khouja, FEVER @ ACL 2020) | (a) Stance pairs (headline vs paraphrased or contradicting headline), used for an **NLI-style pre-fine-tuning stage**; (b) claim sentences, used as check-worthy positives | 3,786 stance pairs, 4,547 claims | github.com/latynt/ans (Apache-2.0) |
# | **ASTD** (Nabil et al., EMNLP 2015) | **Non-check-worthy negatives**: subjective tweets (POS / NEG / NEUTRAL opinion classes) | 3,315 opinion tweets used | github.com/mahmoudnabil/ASTD (GPL-2.0) |
#
# The planned AraFacts corpus is hosted on GitLab, which was not reachable from our build environment. AraStance gives us the same kind of evidence: real fact-checked claims and real news articles.
#
# **Claim-level gold verdict.** AraStance labels the stance of each article towards the claim. Following FEVER, we derive an *evidence-based* verdict for each claim:
# - **REFUTED** if at least one article *Disagrees* and Disagree ≥ Agree,
# - **SUPPORTED** if at least one article *Agrees* (and it is not refuted),
# - **NOT ENOUGH INFO** if the articles only *Discuss* the claim or are *Unrelated*.
#
# This verdict measures what the evidence says, which is exactly what a retrieval-based system can be held accountable for.
# We also keep the fact-checkers' own veracity label (`true` / `false` / `unknown`, taken from the file name) for an extra analysis.

# %% [markdown]
# The preprocessing module `afc/text.py` (explained in Section 3) is written first, because the data loader uses it.

# %% WRITEFILE afc/text.py

# %% WRITEFILE afc/data.py

# %%
from afc.data import load_arastance, load_ans, load_astd, build_passages, build_checkworthy, LABELS, STANCES
claims, articles, pairs = load_arastance("data/raw/arastance")
ans_stance, ans_claim = load_ans("data/raw/ans")
astd = load_astd("data/raw/astd_tweets.txt")
print("AraStance claims:", claims.shape, "| unique articles:", len(articles), "| claim-article pairs:", len(pairs))
print("ANS stance pairs:", {k: len(v) for k, v in ans_stance.items()}, "| ANS claims:", {k: len(v) for k, v in ans_claim.items()})
print("ASTD tweets:", len(astd), astd.sentiment.value_counts().to_dict())
display(claims.sample(5, random_state=SEED)[["claim_id", "claim", "veracity", "verdict", "n_articles"]])

# %%
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
pd.crosstab(claims.split, claims.verdict).loc[["train", "dev", "test"]].plot.bar(ax=ax[0], rot=0, title="Claim verdicts per split")
pairs.groupby(["split", "stance"]).size().unstack().loc[["train", "dev", "test"], STANCES].plot.bar(ax=ax[1], rot=0, title="Article stances per split")
pd.crosstab(claims.veracity, claims.verdict).plot.bar(ax=ax[2], rot=0, title="Fact-checker veracity vs evidence verdict")
plt.tight_layout(); plt.savefig("figures/data_distribution.png", dpi=120); plt.show()
display(pd.crosstab(claims.split, claims.verdict, margins=True))

# %% [markdown]
# **Observations**
# - The splits are the **official AraStance splits by claim**, so no claim appears in two splits.
# - Classes are imbalanced: about 55 % of pairs are *Unrelated*, and *Disagree* and *Discuss* are rare. We therefore report **macro-F1** and use **class-weighted loss**.
# - Many claims that fact-checkers rated *false* are still SUPPORTED by news articles, because news outlets often repeat a rumour. This is why the system verifies *against evidence* and shows its sources.

# %% [markdown]
# ## 3. Preprocessing and text representation
#
# **Arabic normalisation** (`afc/text.py`), applied before every model:
# - remove URLs, @mentions and emojis; keep hashtag words (`#وزارة_الصحة` → `وزارة الصحة`),
# - remove diacritics (tashkeel) and tatweel; squeeze letter elongation (`كوروناااا` → `كورونا`),
# - unify alef forms (أ إ آ ٱ → ا), ى → ي, ة → ه, ؤ / ئ → ء; convert Arabic-Indic digits to ASCII.
#
# **Tokenisation and representation** (one per component):
# - *Sparse retrieval (BM25, TF-IDF baselines):* whitespace tokens, stop-word removal and a light prefix/suffix stemmer (`والمدرسة` → `مدرس`).
# - *Neural models:* a **WordPiece** vocabulary (16k sub-words) that we train on our own corpus; it handles dialect spellings and rare words.
# - *CNN / BiLSTM:* word-level vocabulary with **FastText** embeddings trained on our corpus. Character n-grams give vectors for unseen words.
# - *Dense retrieval:* the trained bi-encoder's 256-d sentence embeddings, plus LSA (TF-IDF + SVD) as a classic dense baseline.
#
# **Chunking:** articles average about 760 words, which is too long for an encoder. We split each article into **120-word windows with a 30-word overlap**.
# Each passage keeps its article id, title and URL so the explanation can cite it. The raw text is kept for display.
#
# (The code for all of this is the `afc/text.py` cell at the start of Section 2.)

# %%
from afc.text import normalize_ar, tokenize, light_stem, chunk_text, split_sentences
examples = ["عاجل!! #وزارة_الصحة تُعلن تسجيل إصاباتٍ جديدةٍ بفيروس كوروناااا 😱 https://t.co/xyz يوم ٢٠٢٠/٣/١٥",
            "والمدرسة بالقاهرة ستُغلق أبوابها بسبب الأمطار",
            "@user هل صحيح أنّ الرئيس سيزور السعودية؟؟"]
display(pd.DataFrame({"raw": examples, "normalised": [normalize_ar(e) for e in examples],
                      "BM25 tokens (stem + stop-words)": [" ".join(tokenize(e, stem=True, drop_stop=True)) for e in examples]}))

passages = build_passages(articles, size=120, overlap=30)
print(f"{len(articles)} articles -> {len(passages)} passages; words per passage: mean {passages.text.str.split().str.len().mean():.0f}")
display(passages.head(3)[["pid", "title", "text"]])

# %% [markdown]
# ### Leakage control
# - **Claim-level split:** train, dev and test claims never overlap (official split).
# - **The evidence corpus is shared**, because it plays the role of "the web". The same news article can be evidence for claims in different splits (738 articles do this). The article text is the same, but the *label is a property of the (claim, article) pair*, so a model cannot memorise it. We still measure how many test pairs reuse an article seen in training, below.
# - **No fact-check verdict articles are in the corpus.** AraStance articles are news reports, not the fact-checker's own write-up, so retrieval cannot simply find the answer.
# - **"Evidence-removed" test:** for the NEI stress test we delete *all* of a claim's articles from the index, using the retriever's `exclude_docs` option. This checks that the system says "not enough info" instead of guessing.

# %%
train_docs = set(pairs[pairs.split == "train"].doc_id)
test_pairs = pairs[pairs.split == "test"]
reuse = test_pairs.doc_id.isin(train_docs)
print(f"test pairs whose article also appears with some TRAIN claim: {reuse.mean():.1%}")
print("...of those, the article's stance for the test claim is 'Unrelated' in", f"{(test_pairs[reuse].stance == 'Unrelated').mean():.1%} of cases")
