# %% [markdown]
# ## 10. Summary of results
# The cell below gathers the headline numbers from the tables above. All of them are computed in this run; none are typed by hand.

# %%
summary = {
    "Claim detection, test F1 (AraMiniBERT)": cw_table.set_index("model").loc["AraMiniBERT (MLM pre-trained, fine-tuned)", "F1"],
    "Claim detection, challenge-set macro-F1 (AraMiniBERT)": cw_ch_table.set_index("model").loc["AraMiniBERT", "macro_F1"],
    "Retrieval Hit@5, hybrid + reranker": ret_table.loc["hybrid + reranker", "Hit@5"],
    "Retrieval MRR, hybrid + reranker": ret_table.loc["hybrid + reranker", "MRR"],
    "Stance macro-F1, AraMiniBERT cross-encoder": stance_table.set_index("model").loc["AraMiniBERT: MLM → ANS → AraStance (main)", "macro_F1"],
    "Stance macro-F1, ensemble verifier (pipeline)": stance_table.macro_F1.iloc[-1],
    "Verdict macro-F1, clean claims (single pass → agent)": tuple(e2e_table.query("condition=='clean'").sort_values("system", ascending=False).macro_F1.round(4)),
    "Verdict macro-F1, noisy claims (single pass → agent)": tuple(e2e_table.query("condition=='noisy (social media)'").sort_values("system", ascending=False).macro_F1.round(4)),
    "NEI accuracy when evidence is removed (single pass → agent)": tuple(e2e_table.query("condition=='evidence removed (gold = NEI)'").sort_values("system", ascending=False).accuracy.round(4)),
    "Explanation faithfulness": expl_table.value.iloc[0],
}
pd.Series(summary, name="value").to_frame()

# %% [markdown]
# ## 11. Limitations and future work
# - **No large pre-trained models.** Our encoder was pre-trained on only about 3 M tokens on CPU, so its language knowledge is far weaker than AraBERT's (trained on about 8 B words). Stance accuracy is the bottleneck of the pipeline. The Colab notebook swaps in AraBERT and BGE-M3 without changing the rest of the system.
# - **Check-worthiness negatives** come from a different genre (tweets) than the positives (headlines and claims). The challenge set shows the remaining style bias. CheckThat! check-worthiness data would be the proper fix.
# - **Gold labels are incomplete for retrieval.** Only articles linked to a claim are labelled, so a relevant article retrieved for another claim counts as a miss. Many "unlabelled evidence" errors in Section 7.3 are likely correct retrievals.
# - **Evidence verdict ≠ truth.** News articles often repeat false claims, so SUPPORTED means "the retrieved news agrees", not "true". A production system should rank fact-check sources above ordinary news and show publication dates. Our date check is a first step.
# - **Explanations are extractive.** They are faithful by construction but not fluent. The LoRA-tuned LLM explainer (Colab notebook) is the next step and should be checked with the human-review sheet.
# - **Key terms come from IDF, not from a named-entity recogniser.** The entity check takes the claim's rarest words, which are usually names and places but are sometimes rare spellings or verbs (see the trace in Section 6.1). An Arabic NER model (for example CAMeL Tools) would give cleaner key terms.
# - **Re-searching rarely changes the verdict on this corpus** (Section 7). BM25 already finds a relevant article in the first search for about 97 % of the claims that have one, so later rounds can add passages but seldom stronger ones. Re-searching should matter more with a larger corpus or live web search, where the first query often misses.
# - **Web search** is deliberately not used, so the notebook stays reproducible offline. Adding a web-search tool to the agent would be a single extra entry in `tool_retrieve`.
#
# ## 12. How to run and file list
# See `README.md`. In short: `pip install -r requirements.txt`, then run this notebook top to bottom (about 50 min on 2 CPU cores), or set `AFC_QUICK=1` for a 10-minute smoke test. Then run `python app.py` for the web demo.
#
# | File | Content |
# |---|---|
# | `artifacts/wordpiece.json` | WordPiece tokenizer (16k) |
# | `artifacts/aramini_bert_mlm.pt` | MLM-pre-trained AraMiniBERT (encoder + MLM head) |
# | `artifacts/checkworthy_aramini_bert.pt` | check-worthiness classifier |
# | `artifacts/stance_cross_encoder.pt` | stance / verdict cross-encoder (also the reranker) |
# | `artifacts/stance_lora_adapter.pt` | LoRA adapter + head (r = 8): the parameter-efficient alternative |
# | `artifacts/biencoder.pt`, `artifacts/passages.faiss`, `artifacts/passages.parquet` | dense retriever, FAISS index, passage store |
# | `artifacts/config.json` | all thresholds the agent uses (tuned on dev) |
# | `artifacts/results_*.csv`, `artifacts/manual_review_sheet.csv` | result tables, human-review sheet |
