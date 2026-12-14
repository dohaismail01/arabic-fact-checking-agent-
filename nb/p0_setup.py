# %% [markdown]
# # Arabic Fact-Checking Agent: Claim → Evidence → Verdict → Explanation
#
# **Course:** Natural Language Processing (Sep 2026), College of Artificial Intelligence, AASTMT
# **Lecturer:** Dr. Hany Hanafy · **TA:** Eng. Belal Sameh
# **Team:** Member A (data & classifiers) · Member B (retrieval / RAG) · Member C (agent, explainer & demo). *Fill in names and IDs.*
#
# ## 1. Objective and problem statement
# False and misleading claims spread quickly in Arabic news and social media, and manual fact-checking cannot keep up.
# Most tools only classify a sentence as "fake" or "real". They do not show **which evidence** the decision rests on, so a user cannot check it.
#
# We build an **evidence-based Arabic fact-checking system**. Given an Arabic claim, it:
# 1. decides whether the text is a **check-worthy claim** (rather than an opinion or a question),
# 2. **retrieves evidence** passages from a corpus of Arabic news articles (BM25 + a dense bi-encoder + hybrid fusion + a cross-encoder reranker; this is the RAG part),
# 3. predicts the **stance** of each evidence passage towards the claim and aggregates the stances into a verdict: **SUPPORTED / REFUTED / NOT ENOUGH INFO**,
# 4. writes a **source-cited Arabic explanation**,
# 5. runs inside an **agent loop** (bonus). A planner checks whether the evidence is sufficient and whether it actually mentions the claim's key names and terms (entity check). If it is not, the planner rewrites the query (removes noise, maps dialect to MSA, uses pseudo-relevance feedback, focuses on entities) and searches again. If evidence is still missing, it answers *not enough info* instead of guessing.
#
# ### Advanced NLP techniques used (all implemented and trained by us, no paid API)
# | Technique (from the course list) | Where it is used |
# |---|---|
# | **Transformer-based model** | *AraMiniBERT*: a BERT-style encoder written from scratch, pre-trained with masked language modelling on our Arabic corpus, then fine-tuned as a claim detector, a cross-encoder (stance/verdict + reranker) and a bi-encoder (dense retrieval) |
# | **CNN for NLP** | Kim-CNN claim detector |
# | **RNN / LSTM** | BiLSTM + attention claim detector |
# | **Fine-tuning + LoRA** | LoRA is implemented from scratch and compared with full fine-tuning of the verdict model (parameter-efficient fine-tuning) |
# | **RAG** | Hybrid retrieval (BM25 + dense FAISS index, RRF fusion) + cross-encoder reranking; the verdict and explanation use only the retrieved evidence |
# | **Agentic AI (bonus)** | Planner loop with tools (extract, check-worthiness gate, retrieve, rerank, entity check, sufficiency check, rewrite, date check, verify, explain), multi-step re-search and a full trace |
#
# ### Why from-scratch models instead of AraBERT/LLMs?
# We worked on CPU only (no GPU) and without access to the Hugging Face Hub, so pre-trained checkpoints such as AraBERT, BGE-M3 or Qwen were not available to us.
# We therefore pre-train our own small Transformer on our corpus. This also means every component is trained and evaluated by us and can be explained line by line.
# The companion notebook `colab_upgrade_arabert_qwen_lora.ipynb` shows how to swap in AraBERT and a LoRA-tuned Qwen explainer on a Colab GPU.
#
# ### Pipeline
# ```
# User text (Arabic)
#   │
#   ▼
# [1] Extractor ── strips social-media noise; picks the most check-worthy sentence
#   ▼
# [2] Check-worthiness gate ── AraMiniBERT classifier → stop early for opinions and questions
#   ▼
# [3] Retriever (RAG) ── BM25 + bi-encoder (FAISS) → RRF hybrid → top-k
#   ▼
# [4] Reranker ── cross-encoder relevance = 1 − P(Unrelated)
#   ▼
# [5] Entity check (agent) ── does the passage mention the claim's key terms? only these count as verified
#   ▼
# [6] Sufficiency check (agent) ── enough strong verified evidence? ──no──► rewrite query → back to [3] (max N rounds)
#   ▼ yes
# [7] Verifier ── stance per passage (Agree/Disagree/Discuss/Unrelated) → aggregated verdict
#   ▼
# [8] Date check + Explainer ── source-cited Arabic justification
#   ▼
# Output: verdict + confidence + explanation + sources + agent trace
# ```

# %% [markdown]
# ## 2. Environment, seeds and versions
# All randomness is seeded. Package versions are printed so the run can be reproduced.
# The code lives in the small `afc/` package. Each module is written to disk by a `%%writefile` cell, in the section that explains it, so the notebook is the single source of truth.

# %%
import os, sys, json, time, random, warnings, platform, itertools
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, sklearn, gensim, faiss, tokenizers
import matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display, Markdown
os.makedirs("afc", exist_ok=True); os.makedirs("artifacts", exist_ok=True); os.makedirs("figures", exist_ok=True)
if not os.path.exists("afc/__init__.py"): open("afc/__init__.py", "w").close()
sys.path.insert(0, ".")
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(os.cpu_count())
pd.set_option("display.max_colwidth", 120)
sns.set_theme(style="whitegrid")
print("python", platform.python_version(), "| torch", torch.__version__, "| sklearn", sklearn.__version__,
      "| gensim", gensim.__version__, "| faiss", faiss.__version__, "| tokenizers", tokenizers.__version__)
print("device: CPU x", os.cpu_count(), "| CUDA available:", torch.cuda.is_available())
T_START = time.time()
# QUICK=1 runs a fast smoke test on small subsets (to check the code end to end); the submitted run uses QUICK=0.
QUICK = os.environ.get("AFC_QUICK", "0") == "1"
def q(x, n):
    return x[:n] if QUICK else x
print("QUICK smoke-test mode" if QUICK else "full run")
