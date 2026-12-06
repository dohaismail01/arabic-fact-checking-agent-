# %% [markdown]
# # Optional GPU upgrade: AraBERT verifier, BGE-M3 retriever and a LoRA-tuned Qwen explainer
#
# **Status: written but NOT executed.** The main notebook was built where neither a GPU nor the Hugging Face Hub was available. This notebook has therefore not been run, and it has no outputs.
# Run it on **Google Colab (T4 GPU) or Kaggle**. It reuses the `afc/` package and the `artifacts/` folder produced by the main notebook.
# The pre-trained models below replace their from-scratch counterparts. Everything else (agent, aggregation, metrics) stays the same, so the results can be compared directly.
#
# | Component | Main notebook (CPU, from scratch) | This notebook (GPU, pre-trained) |
# |---|---|---|
# | Stance / verdict cross-encoder | AraMiniBERT (7M) | `aubmindlab/bert-base-arabertv2` (136M) |
# | Dense retriever | our bi-encoder | `BAAI/bge-m3` |
# | Explainer | extractive template | `Qwen/Qwen2.5-1.5B-Instruct` + LoRA (r=16), 4-bit |

# %%
# !pip -q install transformers peft accelerate bitsandbytes sentence-transformers arabert
# Upload and unzip the project (afc/, artifacts/, data/) first, e.g.:
# !unzip -q arabic_fact_checking_agent.zip && %cd arabic_fact_checking_agent
import sys, json, numpy as np, pandas as pd, torch
sys.path.insert(0, ".")
from afc.data import load_arastance, load_ans, STANCES
from afc.retrieval import BM25, Retriever, ranking_metrics, dedup_docs
from afc.agent import FactCheckAgent
assert torch.cuda.is_available(), "switch the runtime to GPU"
claims, articles, pairs = load_arastance("data/raw/arastance")
passages = pd.read_parquet("artifacts/passages.parquet")
S2I = {s: i for i, s in enumerate(STANCES)}

# %% [markdown]
# ## 1. AraBERT stance cross-encoder (replaces AraMiniBERT)
# The evidence passage for each pair is selected exactly as in the main notebook: the article's passage with the best BM25 score for the claim.
# AraBERT v2 expects its own pre-segmentation (Farasa), which `ArabertPreprocessor` applies.

# %%
from arabert.preprocess import ArabertPreprocessor
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from datasets import Dataset
MODEL = "aubmindlab/bert-base-arabertv2"
prep = ArabertPreprocessor(model_name=MODEL)
tok = AutoTokenizer.from_pretrained(MODEL)
bm25 = BM25(passages.text.tolist())
rows = passages.groupby("doc_id").indices
def best_passage(claim, doc_id):
    s = bm25.scores(claim); r = rows[doc_id]; return passages.text.iat[r[np.argmax(s[r])]]
pairs = pairs.merge(claims[["claim_id", "claim"]], on="claim_id")
pairs["evidence"] = [best_passage(p.claim, p.doc_id) for p in pairs.itertuples()]

def to_ds(split):
    sub = pairs[pairs.split == split]
    enc = tok([prep.preprocess(c) for c in sub.claim], [prep.preprocess(e) for e in sub.evidence], truncation=True, max_length=256)
    return Dataset.from_dict({**enc, "labels": [S2I[s] for s in sub.stance]})
ds = {s: to_ds(s) for s in ["train", "dev", "test"]}
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=4)
from sklearn.metrics import f1_score
args = TrainingArguments("arabert_stance", per_device_train_batch_size=16, learning_rate=2e-5, num_train_epochs=4, warmup_ratio=0.1,
                         eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="macro_f1", fp16=True, report_to=[])
trainer = Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["dev"], processing_class=tok,
                  compute_metrics=lambda p: {"macro_f1": f1_score(p.label_ids, p.predictions.argmax(-1), average="macro")})
trainer.train()
print(trainer.evaluate(ds["test"]))

class HFReranker:
    """Same interface as afc.retrieval.CrossEncoderReranker, so the agent can use it unchanged."""
    def __init__(self, model, tok): self.m, self.t = model.eval(), tok
    @torch.no_grad()
    def rerank(self, claim, texts):
        if not texts: return np.array([], int), np.zeros(0), np.zeros((0, 4))
        b = self.t([prep.preprocess(claim)] * len(texts), [prep.preprocess(t) for t in texts], truncation=True, max_length=256, padding=True, return_tensors="pt").to(self.m.device)
        probs = self.m(**b).logits.softmax(-1).float().cpu().numpy()
        rel = 1 - probs[:, 3]; order = np.argsort(-rel)
        return order, rel, probs

# %% [markdown]
# ## 2. BGE-M3 dense retriever (replaces our bi-encoder)

# %%
from sentence_transformers import SentenceTransformer
bge = SentenceTransformer("BAAI/bge-m3", device="cuda")
class BGEDense:
    def __init__(self, texts): self.E = bge.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    def scores(self, q): return self.E @ bge.encode([q], normalize_embeddings=True)[0]
retriever = Retriever(passages, bm25=bm25, dense=BGEDense(passages.text.tolist()))
cfg = json.load(open("artifacts/config.json"))
agent = FactCheckAgent(retriever, HFReranker(trainer.model, tok), checkworthy_fn=lambda t: 1.0,  # reuse the CPU claim detector if preferred
                       **{k: cfg[k] for k in ["max_rounds", "k_retrieve", "k_rerank", "tau_suff", "min_support", "tau_rel", "tau_margin"]})
# Re-tune tau_rel / tau_margin on dev exactly as in the main notebook, then evaluate on test the same way.

# %% [markdown]
# ## 3. LoRA-tuned Qwen2.5 explainer
# **Training data (silver):** for each *training* claim we run the agent and build the prompt (claim + top-3 evidence passages + verdict).
# The target is the source-cited extractive explanation from the main notebook. There are no human-written explanations in AraStance, so the LLM learns to write the explanation in fluent Arabic while staying grounded in the cited evidence.
# Evaluate faithfulness with the same automatic checks as the main notebook, plus ROUGE against the silver targets and the team's 1–5 manual rubric.

# %%
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
LLM = "Qwen/Qwen2.5-1.5B-Instruct"
qtok = AutoTokenizer.from_pretrained(LLM)
llm = AutoModelForCausalLM.from_pretrained(LLM, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16), device_map="auto")
llm = get_peft_model(prepare_model_for_kbit_training(llm), LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
llm.print_trainable_parameters()

def prompt(r):
    ev = "\n".join(f"[{i + 1}] {e['title']}: {e['text'][:600]}" for i, e in enumerate(r["evidence"][:3]))
    return qtok.apply_chat_template([{"role": "system", "content": "أنت مدقق حقائق. اشرح الحكم باختصار مستندا فقط إلى الأدلة المرقمة واذكر رقم المصدر."},
                                     {"role": "user", "content": f"الادعاء: {r['claim']}\nالحكم: {r['verdict']}\nالأدلة:\n{ev}"}], tokenize=False, add_generation_prompt=True)

train_runs = [agent.run(c, skip_gate=True) for c in claims[claims.split == "train"].claim]
texts = [prompt(r) + r["explanation"] + qtok.eos_token for r in train_runs]
enc = qtok(texts, truncation=True, max_length=1024)
from transformers import DataCollatorForLanguageModeling
lm_ds = Dataset.from_dict(dict(enc))
Trainer(model=llm, train_dataset=lm_ds, data_collator=DataCollatorForLanguageModeling(qtok, mlm=False),
        args=TrainingArguments("qwen_lora_explainer", per_device_train_batch_size=4, gradient_accumulation_steps=4, learning_rate=2e-4,
                               num_train_epochs=2, fp16=True, logging_steps=20, report_to=[])).train()
llm.save_pretrained("artifacts/qwen_lora_explainer")  # adapter only (a few MB)

@torch.no_grad()
def llm_explain(r, max_new_tokens=200):
    ids = qtok(prompt(r), return_tensors="pt").to(llm.device)
    out = llm.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
    return qtok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True)
