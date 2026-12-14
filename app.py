"""Interactive demo of the Arabic Fact-Checking Agent (Gradio).

Run after the notebook has produced ./artifacts:
    pip install -r requirements.txt
    python app.py            # opens http://127.0.0.1:7860
"""
import json
import sys

import faiss
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, ".")
from afc.agent import VERDICT_AR, FactCheckAgent
from afc.nn import ArabicWordPiece, BiEncoder, MiniBERT, PairClassifier, pad_batch
import joblib

from afc.retrieval import BM25, EnsembleReranker, NeuralDense, Retriever

A = "artifacts/"


def load_system():
    cfg = json.load(open(A + "config.json"))
    wp = ArabicWordPiece.load(A + "wordpiece.json")
    enc = lambda: MiniBERT(**cfg["encoder_cfg"])
    cw = PairClassifier(enc(), 2); cw.load_state_dict(torch.load(A + "checkworthy_aramini_bert.pt")); cw.eval()
    st = PairClassifier(enc(), 4); st.load_state_dict(torch.load(A + "stance_cross_encoder.pt")); st.eval()
    bi = BiEncoder(enc(), 256); bi.load_state_dict(torch.load(A + "biencoder.pt")); bi.eval()
    passages = pd.read_parquet(A + "passages.parquet")
    dense = NeuralDense.__new__(NeuralDense)  # reuse the saved FAISS index instead of re-encoding 22k passages
    dense.model, dense.tok, dense.max_len = bi, wp, cfg["MAXLEN"]
    dense.index = faiss.read_index(A + "passages.faiss")
    dense.E = dense.index.reconstruct_n(0, dense.index.ntotal)
    retriever = Retriever(passages, bm25=BM25(passages.text.tolist()), dense=dense)
    retriever.dense_weight = cfg["dense_weight"]
    reranker = EnsembleReranker(st, wp, joblib.load(A + "lexical_stance_lr.joblib"), cfg["W_ENS"], unrelated_idx=3, max_len=cfg["MAXLEN"])

    @torch.no_grad()
    def cw_prob(text):
        ids, seg = wp.encode_single(text, 48)
        x, s, m = pad_batch([ids], [seg])
        return float(cw(x, s, m).softmax(-1)[0, 1])

    agent = FactCheckAgent(retriever, reranker, cw_prob, **{k: cfg[k] for k in
                           ["max_rounds", "k_retrieve", "k_rerank", "tau_suff", "min_support", "tau_cw", "tau_rel", "tau_margin", "tau_cov"]})
    return agent


def main():
    import gradio as gr
    agent = load_system()

    def check(text, max_rounds, tau_suff, mode):
        agent.max_rounds, agent.tau_suff, agent.mode = int(max_rounds), float(tau_suff), mode
        r = agent.run(text)
        head = f"## {VERDICT_AR.get(r['verdict'], r['verdict'])}\n**{r['verdict']}** · confidence {r['confidence']:.0%} · search rounds: {r['rounds']} · {r['latency']:.1f}s"
        ev = pd.DataFrame([{k: e.get(k) for k in ["relevance", "entity_coverage", "stance", "used", "title", "text", "url"]} for e in r["evidence"]])
        trace = "\n".join(f"{i + 1}. **{t['step']}** — " + json.dumps({k: v for k, v in t.items() if k != 'step'}, ensure_ascii=False)
                          for i, t in enumerate(r["trace"]))
        return head, r["explanation"], ev, trace

    with gr.Blocks(title="Arabic Fact-Checking Agent") as demo:
        gr.Markdown("# 🔎 Arabic Fact-Checking Agent\nClaim → evidence → verdict → explanation, with an agent that re-searches when evidence is weak.")
        with gr.Row():
            with gr.Column(scale=3):
                inp = gr.Textbox(label="الادعاء (Arabic claim)", lines=3, rtl=True)
                with gr.Row():
                    rounds = gr.Slider(1, 4, value=agent.max_rounds, step=1, label="max search rounds")
                    suff = gr.Slider(0.3, 0.95, value=agent.tau_suff, step=0.05, label="sufficiency threshold τ_suff (tuned on dev)")
                    mode = gr.Radio(["hybrid", "bm25", "dense"], value="hybrid", label="retrieval")
                btn = gr.Button("Check claim", variant="primary")
                gr.Examples(["منشور متداول يزعم أن السعودية قررت إلغاء موسم الحج هذا العام بسبب كورونا",
                             "وفاة مفتي المملكة العربية السعودية", "أعتقد أن هذا الفيلم من أجمل ما شاهدت هذا العام"], inp)
            with gr.Column(scale=4):
                verdict = gr.Markdown()
                expl = gr.Textbox(label="Explanation (source-cited)", lines=8, rtl=True)
        ev = gr.Dataframe(label="Evidence (reranked)", wrap=True)
        trace = gr.Markdown(label="Agent trace")
        btn.click(check, [inp, rounds, suff, mode], [verdict, expl, ev, trace])
    demo.launch()


if __name__ == "__main__":
    main()
