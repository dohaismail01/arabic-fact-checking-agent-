# %% [markdown]
# ### 7.1 Claim-level baselines and the fact-checkers' labels
# Two reference points for the end-to-end numbers:
# - a **majority-class** predictor;
# - a **claim-only TF-IDF + LR** verdict classifier trained on the training claims. It sees no evidence, so if the pipeline beats it, retrieval is adding information.
#
# We also cross-tabulate the agent's verdicts with the fact-checkers' own true/false labels.

# %%
claim_lr = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, preprocessor=normalize_ar),
                         LogisticRegression(max_iter=2000, class_weight="balanced"))
trc = claims[claims.split == "train"]
claim_lr.fit(trc.claim, trc.verdict)
agent_clean = [r["verdict"] for r in RUNS[("clean", "agent")]]
base = pd.DataFrame([
    dict(system="majority class", accuracy=accuracy_score(test_claims.verdict, [trc.verdict.mode()[0]] * len(test_claims)),
         macro_F1=f1_score(test_claims.verdict, [trc.verdict.mode()[0]] * len(test_claims), average="macro")),
    dict(system="claim-only TF-IDF + LR (no evidence)", accuracy=accuracy_score(test_claims.verdict, claim_lr.predict(test_claims.claim)),
         macro_F1=f1_score(test_claims.verdict, claim_lr.predict(test_claims.claim), average="macro")),
    dict(system="single-pass RAG pipeline", **e2e_table.query("condition=='clean' and system=='single pass'")[["accuracy", "macro_F1"]].iloc[0].to_dict()),
    dict(system="agent", **e2e_table.query("condition=='clean' and system=='agent'")[["accuracy", "macro_F1"]].iloc[0].to_dict())]).round(4)
display(base)
print(classification_report(test_claims.verdict, agent_clean, digits=3))
display(Markdown("**Agent verdict vs fact-checkers' veracity label (test claims)**"))
display(pd.crosstab(test_claims.veracity, pd.Series(agent_clean, name="agent verdict")))

# %% [markdown]
# ### 7.2 Explanation quality
# The explainer is **extractive and template-based**: it quotes the evidence sentence that overlaps most with the claim and cites the article's title and URL.
# Our plan allowed a template explainer if time was short. Here it is the main explainer, because we had no pre-trained Arabic LLM available on CPU.
# We measure:
# - **Faithfulness:** every quoted sentence must occur verbatim in a retrieved passage (checked automatically).
# - **Citation relevance:** the share of cited articles whose *gold* stance for this claim is Agree, Disagree or Discuss. Articles never annotated for this claim count as "unlabelled".
# - **Citation consistency:** for SUPPORTED or REFUTED verdicts, the share of cited, gold-labelled articles whose gold stance matches the verdict direction (Agree ↔ SUPPORTED, Disagree ↔ REFUTED).
#
# All three scores are computed automatically. For an optional human check, the cell also exports 30 sampled explanations to `artifacts/manual_review_sheet.csv`, with empty columns for a 1–5 rubric (correctness, clarity, usefulness).

# %%
import re as _re
gold_stance = {(p.claim_id, p.doc_id): p.stance for p in pairs.itertuples()}
faith, rel_c, cons_c, unl = [], [], [], 0
for r, cid in zip(RUNS[("clean", "agent")], test_claims.claim_id):
    quotes = _re.findall(r"«(.*?)»", r["explanation"])
    pool = " ".join(e["text"] for e in r["evidence"])
    pool_ws = " ".join(pool.split())  # compare modulo whitespace (line breaks inside articles)
    faith += [" ".join(q.replace(" …", "").split()) in pool_ws for q in quotes]
    for e in [e for e in r["evidence"] if e["used"]][:3]:
        g = gold_stance.get((cid, e["doc_id"]))
        if g is None: unl += 1; continue
        rel_c.append(g != "Unrelated")
        if r["verdict"] in ("SUPPORTED", "REFUTED"):
            cons_c.append(g == ("Agree" if r["verdict"] == "SUPPORTED" else "Disagree"))
expl_table = pd.DataFrame([dict(metric="faithfulness (quotes found verbatim in evidence)", value=np.mean(faith), n=len(faith)),
                           dict(metric="citation relevance (gold-labelled citations)", value=np.mean(rel_c), n=len(rel_c)),
                           dict(metric="citation consistency with verdict", value=np.mean(cons_c), n=len(cons_c)),
                           dict(metric="citations of articles never annotated for the claim", value=unl / max(1, unl + len(rel_c)), n=unl)]).round(4)
display(expl_table)
sample = test_claims.sample(min(30, len(test_claims)), random_state=SEED).index
pd.DataFrame([dict(claim=test_claims.claim[i], verdict=RUNS[("clean", "agent")][i]["verdict"], explanation=RUNS[("clean", "agent")][i]["explanation"],
                   correctness_1to5="", clarity_1to5="", usefulness_1to5="", reviewer="") for i in sample]).to_csv("artifacts/manual_review_sheet.csv", index=False)

# %% [markdown]
# ### 7.3 Error analysis
# We list 12 test claims the agent got wrong, together with an automatic diagnosis:
# - **retrieval miss:** no gold-relevant article among the 5 evidence passages;
# - **stance error:** relevant evidence was found but the stance or aggregation was wrong;
# - **over-cautious NEI:** the system abstained although the evidence settled the claim;
# - **unlabelled evidence:** the system relied on articles that were never annotated for this claim. They may well be relevant, which is a limitation of the gold labels.

# %%
err = []
for i, (r, c) in enumerate(zip(RUNS[("clean", "agent")], test_claims.itertuples())):
    if r["verdict"] == c.verdict: continue
    ev_docs = {e["doc_id"] for e in r["evidence"]}
    hit = len(ev_docs & rel_docs.get(c.claim_id, set())) > 0
    labelled = any((c.claim_id, d) in gold_stance for d in ev_docs)
    if r["verdict"] == "NOT ENOUGH INFO": cause = "over-cautious NEI" if hit else "retrieval miss → NEI"
    elif not hit: cause = "retrieval miss" if labelled else "unlabelled evidence"
    else: cause = "stance / aggregation error"
    err.append(dict(claim=c.claim, gold=c.verdict, predicted=r["verdict"], cause=cause, rounds=r["rounds"],
                    top_evidence=(r["evidence"][0]["title"] if r["evidence"] else "")[:60]))
err_df = pd.DataFrame(err)
display(err_df.cause.value_counts().rename("count").to_frame())
display(err_df.groupby("cause").head(3).head(12))

# %% [markdown]
# ## 8. Demo: example runs
# Four behaviours for the video: a **supported** claim, a **refuted** claim, a claim that **triggers re-search**, and a claim with **no evidence** that must end in NOT ENOUGH INFO.
# We also show the **check-worthiness gate** stopping an opinion and a question.
# Examples are chosen automatically from the clean and noisy test runs, so they are real outputs, not hand-picked strings.

# %%
def pick(cond, pred, gold=None, rounds_gt=0):
    for i, r in enumerate(RUNS[(cond, "agent")]):
        if r["verdict"] == pred and (gold is None or test_claims.verdict[i] == gold) and r["rounds"] > rounds_gt:
            return i
demo_cases = [("clean", "SUPPORTED", "SUPPORTED", 0), ("clean", "REFUTED", "REFUTED", 0), ("noisy (social media)", None, None, 1)]
for cond, pred, gold, rg in demo_cases:
    if pred is None:
        i = next((i for i, r in enumerate(RUNS[(cond, "agent")]) if r["rounds"] > 1 and r["verdict"] == test_claims.verdict[i]),
                 next((i for i, r in enumerate(RUNS[(cond, "agent")]) if r["rounds"] > 1), None))
    else:
        i = pick(cond, pred, gold, rg)
    if i is None: continue
    display(Markdown(f"**{cond} · gold = {test_claims.verdict[i]}**"))
    show_trace(agent.run(test_claims.noisy[i] if cond.startswith("noisy") else test_claims.claim[i]))
i = 0
display(Markdown(f"**Evidence removed from the index · gold = NOT ENOUGH INFO**"))
show_trace(agent.run(test_claims.claim[i], exclude_docs=all_docs_of.get(test_claims.claim_id[i], set())))
for t in ["أعتقد أن هذا الفيلم من أجمل ما شاهدت هذا العام", "هل يمكن أن تنصحني بكتاب جيد عن التاريخ؟"]:
    display(Markdown("**Check-worthiness gate**")); show_trace(agent.run(t))

# %% [markdown]
# ### 8.1 Try your own claim
# Change `my_claim` and re-run the cell. This is also the quickest way to modify the system live during the discussion.
# Things to try: `agent.max_rounds`, `agent.tau_suff`, `agent.min_support`, `agent.tau_cov`, `agent.mode` (`"bm25"`, `"dense"` or `"hybrid"`), `agent.k_rerank`.

# %%
my_claim = "منشور متداول يزعم أن السعودية قررت إلغاء موسم الحج هذا العام بسبب كورونا"
show_trace(agent.run(my_claim))

# %% [markdown]
# The same agent runs as an interactive web demo in `app.py` (Gradio). Start it with `python app.py`.
# It loads the saved artifacts below and shows the verdict, the cited evidence and the agent trace.

# %% [markdown]
# ## 9. Saving artifacts (model weights, indices, results)

# %%
passages.to_parquet("artifacts/passages.parquet")
import joblib; joblib.dump(lexical, "artifacts/lexical_stance_lr.joblib")
torch.save(cw_bert.state_dict(), "artifacts/checkworthy_aramini_bert.pt")
json.dump(dict(SEED=SEED, MAXLEN=MAXLEN, W_ENS=W_ENS, dense_weight=retriever.dense_weight, stance_labels=STANCES, tau_rel=agent.tau_rel, tau_margin=agent.tau_margin,
               tau_suff=agent.tau_suff, min_support=agent.min_support, tau_cov=agent.tau_cov, tau_cw=agent.tau_cw, max_rounds=agent.max_rounds,
               k_retrieve=agent.k_retrieve, k_rerank=agent.k_rerank, encoder_cfg=ck["cfg"]), open("artifacts/config.json", "w"), indent=2)
for name, df in [("claimdet_test", cw_table), ("claimdet_challenge", cw_ch_table), ("stance_test", stance_table),
                 ("retrieval_test", ret_table.reset_index()), ("end_to_end", e2e_table), ("claim_baselines", base), ("explanations", expl_table), ("errors", err_df)]:
    df.to_csv(f"artifacts/results_{name}.csv", index=False)
print("artifacts:")
for f in sorted(os.listdir("artifacts")):
    print(f"  {f:45s} {os.path.getsize('artifacts/' + f) / 1e6:8.2f} MB")
print(f"\nTotal notebook run time: {(time.time() - T_START) / 60:.1f} min")
