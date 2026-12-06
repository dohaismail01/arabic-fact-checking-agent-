# %% [markdown]
# ### 4.2 AraMiniBERT: a Transformer encoder pre-trained with masked language modelling
#
# **Architecture** (`afc/nn.py`, written from scratch): token, position and segment embeddings, then **4 Transformer blocks**.
# Each block has 4-head self-attention (separate `q, k, v, o` projections, which LoRA wraps later), **pre-LayerNorm** residual connections and a GELU feed-forward layer (256 → 1024 → 256).
# We use pre-LN rather than the original post-LN: in our first attempt, post-LN pre-training plateaued near the unigram loss, and pre-LN trains more stably from scratch.
# Hidden size is 256 and the model has about 7.3 M parameters. Weights use BERT initialisation, N(0, 0.02).
#
# **Pre-training** (`afc/pretrain.py`):
# - A **WordPiece** tokenizer (16k vocabulary) is trained on the same unlabeled text.
# - The text stream is cut into 128-token blocks, about 23k sequences.
# - **Masked language modelling:** 15 % of tokens are prediction targets. Of these, 80 % become `[MASK]`, 10 % a random token and 10 % stay unchanged.
# - The MLM output layer is tied to the input embeddings. Optimiser: AdamW, lr 1e-3, 6 % warm-up then linear decay, 5 epochs (about 3.6k steps, batch size 32).
#
# Pre-training takes about 40 minutes on 2 CPU cores. `scripts/pretrain_mlm.py` runs exactly these functions once and saves `artifacts/aramini_bert_mlm.pt`. The cell below **loads that checkpoint if it exists, otherwise it runs pre-training**, so the notebook is self-contained.

# %% WRITEFILE afc/pretrain.py

# %%
from afc.nn import ArabicWordPiece, MiniBERT, PairClassifier, BiEncoder, apply_lora, LoRALinear
from afc.pretrain import build_mlm_sequences, pretrain_mlm
if os.path.exists("artifacts/aramini_bert_mlm.pt") and os.path.exists("artifacts/wordpiece.json"):
    wp = ArabicWordPiece.load("artifacts/wordpiece.json")
    ck = torch.load("artifacts/aramini_bert_mlm.pt")
    mlm_hist = pd.DataFrame(json.load(open("artifacts/mlm_history.json")))
    print("loaded pre-trained AraMiniBERT:", ck["cfg"])
elif QUICK:  # smoke test only: untrained encoder
    wp = ArabicWordPiece.load("artifacts/wordpiece.json"); enc0 = MiniBERT(wp.vocab_size)
    ck = {"cfg": enc0.cfg, "state": enc0.state_dict()}; mlm_hist = pd.DataFrame([dict(step=0, loss=np.log(wp.vocab_size))])
else:
    set_seed(SEED)
    wp = ArabicWordPiece.train(unlabeled, vocab_size=16000); wp.save("artifacts/wordpiece.json")
    enc0 = MiniBERT(wp.vocab_size)
    _h, _head = pretrain_mlm(enc0, wp, build_mlm_sequences(wp, unlabeled, 128), epochs=5, lr=1e-3)
    mlm_hist = pd.DataFrame(_h)
    ck = {"cfg": enc0.cfg, "state": enc0.state_dict(), "mlm_head": {k: v for k, v in _head.state_dict().items() if not k.startswith("enc.")}}
    torch.save(ck, "artifacts/aramini_bert_mlm.pt"); mlm_hist.to_json("artifacts/mlm_history.json", orient="records")

def load_encoder(pretrained=True):
    enc = MiniBERT(**ck["cfg"])
    if pretrained:
        enc.load_state_dict(ck["state"])
    return enc

print("WordPiece example:", wp.tok.encode(normalize_ar("المصريون يحتفلون بافتتاح المتحف الكبير")).tokens)
ax = mlm_hist.plot(x="step", y="loss", figsize=(7, 3), title="AraMiniBERT masked-LM training loss", legend=False)
ax.set_ylabel("cross-entropy"); plt.tight_layout(); plt.savefig("figures/mlm_loss.png", dpi=120); plt.show()
print(f"final MLM loss {mlm_hist.loss.iloc[-1]:.3f} (perplexity ~ {np.exp(mlm_hist.loss.iloc[-1]):.0f}; random guessing would be {np.log(wp.vocab_size):.2f})")

# %% [markdown]
# **How good is this pre-training?** A model that only knows how often each word piece occurs (a unigram model) would reach a loss of about 8.3 on this corpus, and random guessing gives 9.7.
# Our final loss of about 7.5 means the encoder learned *some* context, but much less than AraBERT, which saw about 8 B words on TPUs.
# With about 3 M tokens and 2 CPU cores, this is the main limitation of the project, and it is why we also compare against, and ensemble with, a lexical model below.
#
# **Sanity check:** the pre-trained model fills in a masked word. If pre-training worked, its guesses should be plausible Arabic words for the context.

# %%
from afc.nn import MLMHead
_enc = load_encoder(); _head = MLMHead(_enc)
if "mlm_head" in ck:
    _head.load_state_dict({**ck["mlm_head"], **{"enc." + k: v for k, v in _enc.state_dict().items()}})
_enc.eval(); _head.eval()

@torch.no_grad()
def fill_mask(sentence, topn=6):
    left, right = sentence.split("[MASK]")
    ids = [wp.id("[CLS]")] + wp.ids(left) + [wp.id("[MASK]")] + wp.ids(right) + [wp.id("[SEP]")]
    x = torch.tensor([ids]); pos = ids.index(wp.id("[MASK]"))
    logits = _head(_enc(x, torch.zeros_like(x), x != 0)[0, pos])
    return [wp.tok.id_to_token(int(i)) for i in logits.topk(topn).indices]

for s_ in ["اعلنت وزاره [MASK] عن تسجيل اصابات جديده بفيروس كورونا", "فاز المنتخب المصري علي نظيره [MASK] في المباراه",
           "ارتفاع اسعار [MASK] في الاسواق العالميه"]:
    print(s_, "->", fill_mask(s_))
