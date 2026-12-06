"""Insert results-discussion Markdown cells into the executed notebook (Markdown only; no code is changed or re-run)."""
import nbformat as nbf

NB = "Arabic_Fact_Checking_Agent.ipynb"
nb = nbf.read(NB, 4)

NOTES = [
("unseen = ~pairs[pairs.split == \"test\"]", """**Reading the stance results**
- **Each ingredient helps when the training budget is equal** (dev macro-F1 after 3 epochs, table above): full model 0.557 > no MLM pre-training 0.537 > no ANS/NLI stage 0.512 > claim only 0.494. So evidence, NLI-style pre-fine-tuning and MLM pre-training each add something, but the MLM gain is small, as expected from our weak pre-training.
- **The lexical baseline is strong.** TF-IDF + LR reaches 0.720 test macro-F1 versus 0.663 for AraMiniBERT. The ensemble (0.723) mostly relies on TF-IDF: dev chose w = 0.1. We report this openly. A small Transformer trained from scratch on a few thousand pairs cannot yet beat exact word overlap. A pre-trained AraBERT (Colab notebook) is the natural fix.
- **Memorisation check:** every model is much better on test pairs whose article also appears with a training claim than on unseen articles (TF-IDF 0.857 vs 0.544). Part of the headline score therefore comes from recognising articles. On unseen articles the ensemble (0.537) and TF-IDF (0.544) are still clearly above the claim-only model (0.372).
- **LoRA** trains 0.9 % of the parameters (a 0.28 MB adapter instead of 29 MB) but scores 0.457 versus 0.663 for full fine-tuning. LoRA assumes the frozen model already has good representations. Our weakly pre-trained encoder does not, so the low-rank update cannot make up for it. With AraBERT or Qwen, the gap is typically small."""),
("ret_table[[\"Recall@1\"", """**Reading the retrieval results**
- **BM25 is the strongest first-stage retriever** (Hit@5 0.954, MRR 0.880). Fact-check claims and the news about them share names, places and numbers.
- Our from-scratch **bi-encoder** is weak (Hit@5 0.644). Equal-weight RRF therefore *hurts* (MRR 0.792). Tuning the dense weight on dev chose 0, so the "hybrid" setting falls back to BM25. We keep the dense index because the agent uses it in its "rare entities" rewrite round.
- **Reranking:** the neural cross-encoder alone makes the ranking worse (MRR 0.557). The ensemble reranker used in the pipeline gives the best result overall: Hit@5 0.966, MRR 0.886, nDCG@10 0.866."""),
("fixed_by_agent=fixed", """**Reading the agent results: a measured trade-off**
- **Missing evidence (the "never guess" behaviour).** When a claim's articles are removed from the index, the single pass still gives a SUPPORTED or REFUTED verdict for 44.5 % of claims, built on unrelated passages. The agent correctly answers NOT ENOUGH INFO for **79.6 %** of claims, against 55.5 % for the single pass.
- **Clean and noisy claims.** The agent is more cautious and loses some accuracy: 0.708 vs 0.774 on clean claims, 0.679 vs 0.708 on noisy claims. Most of its errors are "over-cautious NEI" (Section 7.3).
- **Why the trade-off:** τ_suff = 0.9 was chosen on dev to maximise macro-F1 over clean *and* evidence-removed claims together. A lower τ_suff (for example 0.6 or 0.7, see the dev grid) keeps more of the clean accuracy but abstains less often. τ_suff is the knob to turn during the discussion.
- **Averaged over clean and evidence-removed claims,** accuracy is 0.752 for the agent and 0.665 for the single pass. Re-searching also changed many individual answers (see the fixed/broken table).
- The agent costs about twice the latency (about 0.2 s vs 0.1 s per claim on CPU), because it needs 2–2.6 search rounds on average."""),
("faith, rel_c, cons_c, unl", """**Note on faithfulness.** Every quote is copied from a retrieved passage, so faithfulness is 100 % by construction. The 2.6 % "misses" are a measurement artefact: some article sentences contain their own « » quotation marks, which split our regex-based check. We confirmed this by hand on the failing cases (for example «تحويل الزيارة إلى إقامة»)."""),
("err_df = pd.DataFrame(err)", """**What the errors tell us**
- **Over-cautious NEI** is the dominant error. It is the price of the agent's high sufficiency threshold (see above).
- **Stance/aggregation errors:** relevant evidence was found but its stance was misread. These often involve negation, or articles that report a rumour without endorsing it. A stronger pre-trained verifier is the fix.
- **"Unlabelled evidence":** the cited articles were never annotated for that claim. Several are genuinely about the same event, so the true error rate is lower than the table suggests.
- **Example to discuss live:** in the demo video, the Hajj-cancellation claim is REFUTED partly because of an article about a *different* "fake decree" rumour (women driving). The verifier keyed on "denial" vocabulary rather than the topic, which is a real limitation of lexical stance features."""),
]

def insert_after(substr, text):
    for i, c in enumerate(nb.cells):
        if c.cell_type == "code" and substr in c.source:
            nb.cells.insert(i + 1, nbf.v4.new_markdown_cell(text))
            return True
    raise SystemExit(f"not found: {substr}")

for c in nb.cells:
    if c.cell_type == "markdown":
        c.source = c.source.replace("(about 1.5 h on 2 CPU cores)", "(about 50 min on 2 CPU cores)")
for s, t in NOTES:
    insert_after(s, t)
nbf.write(nb, NB)
print("inserted", len(NOTES), "cells")
