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
("fixed_by_agent=fixed", """**Reading the agent results**
- **The agent beats the single pass in all three conditions.** Clean claims: macro-F1 0.811 vs 0.755 (accuracy 0.825 vs 0.774). Noisy social-media claims: 0.773 vs 0.688. Evidence removed: the agent correctly answers NOT ENOUGH INFO for **74.5 %** of claims, against 55.5 % for the single pass.
- **Fixed vs broken:** compared with the single pass, the agent fixes 11 clean, 19 noisy and 26 evidence-removed answers, and breaks 4, 8 and 0.
- **Where the gain comes from** (ablation table below): the **entity check** is the key tool. Without it, clean macro-F1 falls to 0.746 and NEI accuracy to 53 %. On noisy input, the **extractor** also matters: it removes the "عاجل / منشور متداول يزعم أن…" noise before searching.
- **Settings tuned on dev:** τ_cov = 0.6, so a passage must mention at least 2 of the claim's 3 key terms. τ_suff and `min_support` barely change the dev score: they decide how often the agent searches again, not what it concludes.
- **Evidence Hit@5 is a little lower for the agent** (0.931 vs 0.966). This is expected: the agent shows only verified passages, so it sometimes hides a relevant article that does not repeat the claim's key terms.
- Cost: under 0.15 s per claim on CPU, with 1.7–2.3 search rounds on average."""),
("verifier_ablation = pd.DataFrame", """**The neural verifier earns its place end to end.** On single claim–passage pairs our Transformer is weaker than TF-IDF (Section 5.6). In the full system, however, adding it with weight 0.1 raises clean-claim macro-F1 from 0.799 (lexical only) to **0.811** and NEI accuracy from 72.3 % to **74.5 %**. On its own (w = 1) it is clearly worse (0.638), which is why the two models are combined."""),
("ev_changed = verdict_changed", """**Is re-searching useful?** On this test set it changes the *evidence* (90 of 191 re-searched inputs) but never the *verdict*. BM25 already finds a relevant article in the first search for about 97 % of the claims that have one. The extra rounds therefore add passages, but none strong enough to pass the relevance threshold τ_rel.
We report this as it is. In this system the agent's value comes from its **tools and decisions**: noise extraction, entity verification, the check-worthiness gate and the "never guess" fallback. The re-search loop is a safety net that should matter more with a larger corpus or live web search, where the first query often misses."""),
("faith, rel_c, cons_c, unl", """**Note on faithfulness.** Every quote is copied from a retrieved passage, so faithfulness is 100 % by construction. The 1.6 % "misses" are a measurement artefact: some article sentences contain their own « » quotation marks, which split our regex-based check."""),
("err_df = pd.DataFrame(err)", """**What the errors tell us**
- The errors are now spread over several causes instead of being dominated by one. **Over-cautious NEI** (8) is still the largest group: relevant evidence was found but its stance mass was below τ_margin.
- **Retrieval miss → NEI** (4): the claim's article was not retrieved, and the agent correctly refused to guess from unrelated passages. Against the gold label this counts as an error, but it is the intended behaviour.
- **Stance/aggregation errors** (5): relevant evidence was found but its stance was misread. These often involve negation, or articles that report a rumour without endorsing it. A stronger pre-trained verifier (AraBERT, Colab notebook) is the fix.
- **"Unlabelled evidence"** (4): the cited articles were never annotated for that claim. Several are about the same event (for example the singer Shadia's death), so the true error rate is lower than the table suggests."""),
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
