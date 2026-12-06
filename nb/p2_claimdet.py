# %% [markdown]
# ## 4. Representation learning on our own corpus
#
# ### 4.1 FastText word embeddings (for the CNN and BiLSTM)
# We train skip-gram FastText vectors (100-d, character 3–5-grams) on all unlabeled text: news articles, tweets and the training claims and headlines.
# Character n-grams matter for Arabic: clitics (و، ب، ال…) and dialect spellings still get sensible vectors.

# %% [markdown]
# The neural building blocks are all in `afc/nn.py`: the WordPiece wrapper, the AraMiniBERT Transformer, LoRA, Kim-CNN, BiLSTM + attention and the generic training loop. Each part is explained in the section that uses it.

# %% WRITEFILE afc/nn.py

# %%
from gensim.models import FastText
from afc.nn import set_seed
set_seed(SEED)
unlabeled = (list(articles.text) + list(astd.text) + list(ans_stance["train"].s1) + list(ans_stance["train"].s2)
             + list(ans_claim["train"].claim_s) + list(claims[claims.split == "train"].claim))
ft_sents = [normalize_ar(s).split() for t in unlabeled for s in split_sentences(t) or [t]]
t0 = time.time()
ft = FastText(vector_size=100, window=5, min_count=2, sg=1, min_n=3, max_n=5, workers=os.cpu_count(), seed=SEED)
ft.build_vocab(ft_sents); ft.train(ft_sents, total_examples=len(ft_sents), epochs=5)
print(f"FastText: {len(ft_sents)} sentences, vocab {len(ft.wv)}, {time.time() - t0:.0f}s")
for w in ["كورونا", "السعوديه", "الرءيس"]:
    print(w, "->", [x for x, _ in ft.wv.most_similar(w, topn=6)])

# %% [markdown]
# ## 5. Implementation
# ### 5.1 Claim detection (check-worthiness)
#
# **Data decision (open question 1 in our plan).** Fact-checked claims only give positives, so we follow option (a) and take negatives from **subjective opinion tweets** (ASTD POS / NEG / NEUTRAL).
# - Positives: 910 AraStance claims + 4.5k ANS claim sentences, which are factual news statements.
# - Negatives: 3.3k opinion tweets.
#
# ASTD's *OBJ* class is excluded because many of those tweets are themselves factual news.
# **Known risk:** the positives are mostly formal MSA headlines and the negatives are tweets, so a model could learn *style* instead of *check-worthiness*.
# Normalisation removes hashtags, emojis and links, which reduces style cues. We also built a small **hand-written challenge set**: MSA opinions, questions, and claims written in dialect or social-media style. It shows whether the model learned the task or the style.
#
# **Models compared:** TF-IDF + logistic regression (baseline) → Kim-CNN → BiLSTM + attention → AraMiniBERT (fine-tuned after MLM pre-training, Section 5.1b).

# %%
cw = build_checkworthy(claims, ans_claim, astd, seed=SEED)
display(pd.crosstab([cw.split], [cw.source, cw.label]))
cw_tr, cw_dv, cw_te = (cw[cw.split == s].reset_index(drop=True) for s in ["train", "dev", "test"])

challenge = pd.DataFrame([
    # check-worthy claims (label 1): MSA, dialect and social-media style
    ("وزارة الصحة تعلن تسجيل 500 إصابة جديدة بفيروس كورونا", 1), ("ارتفاع أسعار البنزين في مصر بنسبة 10% اعتبارا من الغد", 1),
    ("الحكومة الأردنية تقرر تعطيل المدارس أسبوعا بسبب العاصفة", 1), ("وفاة الفنان عادل إمام عن عمر 83 عاما", 1),
    ("السعودية تفتح باب العمرة للقادمين من الخارج", 1), ("البنك المركزي يرفع سعر الفائدة نقطتين مئويتين", 1),
    ("منتخب المغرب يتأهل إلى نصف نهائي كأس العالم", 1), ("الجيش اللبناني يعلن إسقاط طائرة مسيرة في الجنوب", 1),
    ("بيقولوا إن الحكومة هتلغي الدعم على العيش من الشهر الجاي", 1), ("الحقوا المدارس هتقفل بكرة عشان الكورونا", 1),
    ("سمعت إن محمد صلاح انتقل لريال مدريد", 1), ("عاجل: زلزال بقوة 6 درجات يضرب إسطنبول", 1),
    ("شرب الماء الساخن مع الليمون يقتل فيروس كورونا", 1), ("تركيا تمنع دخول السوريين إلى أراضيها بدءا من اليوم", 1),
    ("الأمم المتحدة: 3 ملايين نازح في السودان منذ بداية الحرب", 1),
    # NOT check-worthy (label 0): opinions, wishes, questions, greetings (several in formal MSA)
    ("أعتقد أن هذا الفيلم من أجمل ما شاهدت هذا العام", 0), ("أتمنى لكم جميعا يوما سعيدا مليئا بالخير", 0),
    ("ما أجمل صباح القاهرة في فصل الشتاء", 0), ("هل يمكن أن تنصحني بكتاب جيد عن التاريخ؟", 0),
    ("لماذا يتأخر القطار دائما؟", 0), ("في رأيي أن التعليم أهم من أي شيء آخر", 0),
    ("كل عام وأنتم بخير بمناسبة العيد", 0), ("أحب القهوة في الصباح كثيرا", 0),
    ("يا رب يكون يوم حلو للجميع", 0), ("الحمد لله على كل حال", 0), ("أشعر بالملل الشديد اليوم", 0),
    ("المسلسل ده تحفة بجد", 0), ("أرجو من الجميع الدعاء لوالدتي بالشفاء", 0), ("ما رأيكم في الأغنية الجديدة؟", 0),
    ("لا شيء يضاهي جمال البحر عند الغروب", 0)], columns=["text", "label"])
print("challenge set:", challenge.label.value_counts().to_dict())

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.pipeline import make_pipeline

def clf_metrics(y, p, name):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary")
    return dict(model=name, precision=pr, recall=rc, F1=f1, macro_F1=f1_score(y, p, average="macro"), accuracy=accuracy_score(y, p))

cw_results, cw_challenge, cw_preds = [], [], {}
tfidf_lr = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, preprocessor=normalize_ar),
                         LogisticRegression(max_iter=2000, C=4, class_weight="balanced"))
tfidf_lr.fit(cw_tr.text, cw_tr.label)
cw_preds["TF-IDF + LR"] = tfidf_lr.predict(cw_te.text)
cw_results.append(clf_metrics(cw_te.label, cw_preds["TF-IDF + LR"], "TF-IDF char n-grams + LR (baseline)"))
cw_challenge.append(clf_metrics(challenge.label, tfidf_lr.predict(challenge.text), "TF-IDF + LR"))
pd.DataFrame(cw_results).round(4)

# %% [markdown]
# **Kim-CNN and BiLSTM + attention.** Both use the FastText-initialised word embeddings, which are fine-tuned during training.
# - *CNN:* parallel 1-D convolutions with widths 2, 3 and 4 (100 filters each) over the word vectors, max-pooled over time. Each filter learns an n-gram pattern.
# - *BiLSTM:* a bidirectional LSTM with 128 units per direction. An additive attention layer learns which words matter, and the weighted sum feeds a linear classifier.
#
# Training: AdamW (lr 1e-3), batch size 64, 5 epochs, class-weighted cross-entropy. We keep the epoch with the best dev macro-F1.

# %%
from afc.nn import WordVocab, KimCNN, BiLSTMAttn, train_classifier, predict, pad_batch, count_params
wv = WordVocab(list(cw_tr.text), min_count=1)
emb = wv.matrix(ft)
print("word vocab:", len(wv.itos), "| embedding matrix:", emb.shape)
cls_w = (len(cw_tr) / (2 * np.bincount(cw_tr.label))).tolist()

def word_batch(items):
    ids, _, _ = pad_batch([wv.encode(t, 48) for t, _ in items])
    return (ids,), torch.tensor([y for _, y in items])

tr_items = list(zip(cw_tr.text, cw_tr.label)); dv_items = list(zip(cw_dv.text, cw_dv.label))
te_items = list(zip(cw_te.text, cw_te.label)); ch_items = list(zip(challenge.text, challenge.label))
cw_models = {}
for name, model in [("Kim-CNN", KimCNN(emb)), ("BiLSTM + attention", BiLSTMAttn(emb))]:
    set_seed(SEED); t0 = time.time()
    print(name, "params:", count_params(model)[1])
    train_classifier(model, word_batch, tr_items, dv_items, cw_dv.label.values, epochs=5, bs=64, lr=1e-3, class_weights=cls_w, warmup=0)
    cw_models[name] = model
    cw_preds[name] = predict(model, word_batch, te_items).argmax(1)
    cw_results.append(clf_metrics(cw_te.label, cw_preds[name], name))
    cw_challenge.append(clf_metrics(challenge.label, predict(model, word_batch, ch_items).argmax(1), name))
    print(f"  trained in {time.time() - t0:.0f}s")
pd.DataFrame(cw_results).round(4)
