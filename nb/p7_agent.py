# %% [markdown]
# ### 5.11 From evidence to verdict (aggregation)
# For the top 5 reranked passages, only passages with relevance ≥ τ_rel count as evidence.
# Their stance probabilities (renormalised over Agree, Disagree and Discuss) are averaged, weighted by relevance.
# - **SUPPORTED** if the Agree mass is ≥ τ_margin and larger than the Disagree mass.
# - **REFUTED** if the Disagree mass is ≥ τ_margin and larger than the Agree mass.
# - **NOT ENOUGH INFO** otherwise, including when no passage is relevant enough.
#
# τ_rel and τ_margin are tuned by grid search on the **dev** claims (macro-F1), never on test.

# %% [markdown]
# ## 6. Agentic AI integration (bonus)
#
# The agent is a **transparent planner loop in plain Python** (`afc/agent.py`). We did not use a framework, so every team member can explain each line.
# It has tools with clear inputs and outputs, separate roles (extractor → retriever → verifier → explainer), multi-step re-search, and a complete trace.
#
# | Step / tool | Role | What it does |
# |---|---|---|
# | `tool_extract(text)` | Extractor | normalises the text and removes social-media noise ("عاجل", "شاهد بالفيديو", "منشور متداول يزعم أن", hashtags, emojis); for multi-sentence input, keeps the most check-worthy sentence |
# | `tool_checkworthy(text)` | Gate | AraMiniBERT claim detector plus rule-based reasons (question form, opinion cues). Stops early for non-claims and explains why |
# | `tool_retrieve(query, mode)` | Retriever | BM25, dense or hybrid search over 22.7k passages (`exclude_docs` supports the leakage and NEI tests) |
# | `tool_rerank(claim, passages)` | Retriever | cross-encoder relevance and stance probabilities (cached per claim–passage pair) |
# | `tool_entity_check(claim, passage)` | Verifier | share of the claim's 3 **key terms** (highest-IDF words: names, places, numbers) that the passage mentions. A passage can be on the right topic (high relevance) but about a different person or event. Only passages with coverage ≥ τ_cov count as **verified** evidence |
# | **Sufficiency check** | Planner | evidence is sufficient if ≥ `min_support` of the top-5 **verified** passages have relevance ≥ τ_suff |
# | `tool_rewrite(claim, round)` | Planner | round 1: keywords + dialect→MSA lexicon; round 2: **pseudo-relevance feedback** (salient terms from the best evidence so far, BM25); round 3: **rare entities** (highest-IDF words, dense search). A strategy that would repeat a query already searched is skipped. The evidence pool accumulates over rounds |
# | `tool_date_check(claim, evidence)` | Verifier | flags time-sensitive claims and year mismatches between the claim and its evidence |
# | Verifier + **fallback** | Verifier | the verdict is aggregated from verified passages only; if no retrieved passage mentions the claim's key terms after N rounds, it answers **NOT ENOUGH INFO**: *never guess* |
# | `explain(...)` | Explainer | Arabic, source-cited justification built only from retrieved sentences |
#
# **How we show the agent is useful:** the same components are run as a **single pass** (one hybrid search with the raw text, no rewriting, no sufficiency loop) and as the **agent**, under three conditions:
# 1. **Clean** test claims.
# 2. **Noisy** test claims. These are synthetic social-media versions: noise prefixes and suffixes, dialect fillers and emojis, as people actually share rumours.
# 3. **Evidence removed.** Every article linked to the claim is deleted from the index, so the correct answer is NOT ENOUGH INFO.

# %% WRITEFILE afc/agent.py

# %%
from afc.agent import FactCheckAgent, aggregate_verdict, make_noisy, explain, VERDICT_AR
agent = FactCheckAgent(retriever, reranker, checkworthy_prob, max_rounds=3, k_retrieve=40, k_rerank=15,
                       tau_suff=0.6, min_support=2, tau_cw=0.5, tau_cov=0.6)

# --- tune the aggregation thresholds on DEV claims (single-pass evidence, cached once)
t0 = time.time()
dev_claims = q(claims[claims.split == "dev"], 15).reset_index(drop=True)
dev_runs = [agent.run(c, use_agent=False, skip_gate=True) for c in dev_claims.claim]
def reaggregate(run, tr, tm):
    ev = run["evidence"]
    if not ev: return "NOT ENOUGH INFO"
    return aggregate_verdict(np.array([e["probs"] for e in ev]), np.array([e["relevance"] for e in ev]), tr, tm)[0]
grid = [(tr, tm, f1_score(dev_claims.verdict, [reaggregate(r, tr, tm) for r in dev_runs], average="macro"))
        for tr in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] for tm in [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]]
grid_df = pd.DataFrame(grid, columns=["tau_rel", "tau_margin", "dev_macro_F1"])
best = grid_df.sort_values("dev_macro_F1", ascending=False).iloc[0]
agent.tau_rel, agent.tau_margin = float(best.tau_rel), float(best.tau_margin)
print(f"tuned on dev in {time.time() - t0:.0f}s -> tau_rel={agent.tau_rel}, tau_margin={agent.tau_margin}, dev macro-F1={best.dev_macro_F1:.4f}")
display(grid_df.pivot(index="tau_rel", columns="tau_margin", values="dev_macro_F1").round(3))

# %% [markdown]
# **Tuning the agent on dev.** Three settings decide when the agent searches again and when it falls back to NOT ENOUGH INFO: the sufficiency threshold τ_suff (relevance needed to count as "strong" evidence), `min_support` (how many strong passages are enough to stop searching) and the entity-coverage threshold τ_cov (share of the claim's key terms a passage must mention to count as verified).
# We tune them on dev, using the dev claims both as they are and with their evidence removed from the index. This gives the agent examples of what "no evidence" looks like. The objective is macro-F1 over both sets together.

# %%
t0 = time.time()
agent_grid = []
dev_gold = list(dev_claims.verdict) + ["NOT ENOUGH INFO"] * len(dev_claims)
for ts, ms, tc in itertools.product([0.6, 0.7, 0.8, 0.9], [1, 2], [0.3, 0.6, 1.0]):
        agent.tau_suff, agent.min_support, agent.tau_cov = ts, ms, tc
        preds = [agent.run(c, skip_gate=True)["verdict"] for c in dev_claims.claim]
        preds += [agent.run(c, skip_gate=True, exclude_docs=all_docs_of.get(cid, set()))["verdict"] for c, cid in zip(dev_claims.claim, dev_claims.claim_id)]
        agent_grid.append(dict(tau_suff=ts, min_support=ms, tau_cov=tc, dev_macro_F1=f1_score(dev_gold, preds, average="macro"),
                               dev_F1_clean=f1_score(dev_gold[:len(dev_claims)], preds[:len(dev_claims)], average="macro"),
                               dev_NEI_acc_removed=np.mean([p == "NOT ENOUGH INFO" for p in preds[len(dev_claims):]])))
agent_grid = pd.DataFrame(agent_grid).round(4); display(agent_grid)
bestA = agent_grid.sort_values("dev_macro_F1", ascending=False).iloc[0]
agent.tau_suff, agent.min_support, agent.tau_cov = float(bestA.tau_suff), int(bestA.min_support), float(bestA.tau_cov)
print(f"chosen tau_suff={agent.tau_suff}, min_support={agent.min_support}, tau_cov={agent.tau_cov} ({(time.time() - t0) / 60:.1f} min)")

# %% [markdown]
# ### 6.1 A full agent trace
# Below is one noisy, dialect-style input traced step by step.

# %%
def show_trace(res):
    print(f"INPUT CLAIM (cleaned): {res['claim']}")
    for t in res["trace"]:
        step = t["step"]; info = {k: v for k, v in t.items() if k != "step"}
        print(f"  ▸ {step:16s} {json.dumps(info, ensure_ascii=False)[:260]}")
    print(f"VERDICT: {res['verdict']} | confidence {res['confidence']:.2f} | rounds {res['rounds']} | {res['latency']:.1f}s")
    print(res["explanation"]); print("-" * 110)

test_claims = q(claims[claims.split == "test"], 15).reset_index(drop=True)
rng_noise = random.Random(SEED)
test_claims["noisy"] = [make_noisy(c, rng_noise) for c in test_claims.claim]
show_trace(agent.run(test_claims.noisy[3]))

# %% [markdown]
# ## 7. End-to-end evaluation: single pass vs agent
# Verdicts are computed from *retrieved* evidence, not gold evidence. The check-worthiness gate is evaluated separately (Sections 5.2 and 5.4), because every test item is a real claim; here `skip_gate=True`.

# %%
def run_condition(texts, use_agent, exclude=None):
    out = []
    for i, t in enumerate(texts):
        ex = all_docs_of.get(test_claims.claim_id[i]) if exclude else None
        out.append(agent.run(t, use_agent=use_agent, exclude_docs=ex, skip_gate=True))
    return out

def summarize(runs, gold, cond, system, with_retrieval=True):
    pred = [r["verdict"] for r in runs]
    row = dict(condition=cond, system=system, accuracy=accuracy_score(gold, pred), macro_F1=f1_score(gold, pred, average="macro"),
               avg_rounds=np.mean([r["rounds"] for r in runs]), sec_per_claim=np.mean([r["latency"] for r in runs]))
    if with_retrieval:
        hits = [len({e["doc_id"] for e in r["evidence"]} & rel_docs[cid]) > 0 for r, cid in zip(runs, test_claims.claim_id) if cid in rel_docs]
        row["Hit@5 (evidence)"] = np.mean(hits)
    return row

e2e, RUNS = [], {}
t0 = time.time()
for cond, texts, excl in [("clean", test_claims.claim, False), ("noisy (social media)", test_claims.noisy, False),
                          ("evidence removed (gold = NEI)", test_claims.claim, True)]:
    gold = ["NOT ENOUGH INFO"] * len(texts) if excl else list(test_claims.verdict)
    for system, ua in [("single pass", False), ("agent", True)]:
        RUNS[(cond, system)] = run_condition(list(texts), ua, excl)
        e2e.append(summarize(RUNS[(cond, system)], gold, cond, system, with_retrieval=not excl))
    print(f"{cond}: done ({(time.time() - t0) / 60:.1f} min)")
e2e_table = pd.DataFrame(e2e).round(4)
display(e2e_table)

# %%
def fixed_broken(cond):
    gold = ["NOT ENOUGH INFO"] * len(test_claims) if "removed" in cond else list(test_claims.verdict)
    a = [r["verdict"] for r in RUNS[(cond, "single pass")]]; b = [r["verdict"] for r in RUNS[(cond, "agent")]]
    fixed = sum(x != g and y == g for x, y, g in zip(a, b, gold)); broken = sum(x == g and y != g for x, y, g in zip(a, b, gold))
    researched = sum(r["rounds"] > 1 for r in RUNS[(cond, "agent")])
    return dict(condition=cond, claims_re_searched=researched, fixed_by_agent=fixed, broken_by_agent=broken)
display(pd.DataFrame([fixed_broken(c) for c in ["clean", "noisy (social media)", "evidence removed (gold = NEI)"]]))

fig, ax = plt.subplots(1, 2, figsize=(14, 3.8))
e2e_table.pivot(index="condition", columns="system", values="macro_F1").plot.barh(ax=ax[0], title="Verdict macro-F1: single pass vs agent")
e2e_table.dropna().pivot(index="condition", columns="system", values="Hit@5 (evidence)").plot.barh(ax=ax[1], title="Evidence Hit@5: single pass vs agent")
plt.tight_layout(); plt.savefig("figures/agent_vs_single.png", dpi=120); plt.show()
cm_lbl = ["SUPPORTED", "REFUTED", "NOT ENOUGH INFO"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a_, sysn in zip(ax, ["single pass", "agent"]):
    sns.heatmap(confusion_matrix(test_claims.verdict, [r["verdict"] for r in RUNS[("clean", sysn)]], labels=cm_lbl), annot=True, fmt="d",
                cmap="Greens", cbar=False, xticklabels=["SUP", "REF", "NEI"], yticklabels=["SUP", "REF", "NEI"], ax=a_)
    a_.set_title(f"Clean test claims: {sysn}"); a_.set_xlabel("predicted"); a_.set_ylabel("gold")
plt.tight_layout(); plt.savefig("figures/verdict_confusion.png", dpi=120); plt.show()

# %% [markdown]
# **What does the neural verifier add end to end?** The stance table (Section 5.6) shows that our small from-scratch Transformer is weaker than TF-IDF on single claim–passage pairs.
# The question that matters for the system is different: does it improve the *final verdicts*? We rerun the agent on the test claims with three verifiers: lexical only (w = 0), the tuned ensemble (w = W_ENS) and neural only (w = 1).

# %%
w_rows = []
for w in sorted({0.0, W_ENS, 1.0}):
    reranker.w = w
    for cond, excl in [("clean", False), ("evidence removed (gold = NEI)", True)]:
        runs = run_condition(list(test_claims.claim), True, excl)
        gold = ["NOT ENOUGH INFO"] * len(test_claims) if excl else list(test_claims.verdict)
        pred = [r["verdict"] for r in runs]
        name = {0.0: "lexical only (w=0)", 1.0: "neural only (w=1)"}.get(w, f"ensemble (w={w})")
        w_rows.append(dict(verifier=name + (" ← used" if w == W_ENS else ""),
                           condition=cond, accuracy=accuracy_score(gold, pred), macro_F1=f1_score(gold, pred, average="macro")))
reranker.w = W_ENS
verifier_ablation = pd.DataFrame(w_rows).round(4)
verifier_ablation.to_csv("artifacts/results_verifier_ablation.csv", index=False)
display(verifier_ablation.pivot(index="verifier", columns="condition", values=["accuracy", "macro_F1"]))

# %% [markdown]
# **Which part of the agent helps?** We switch off one capability at a time and rerun the test claims:
# - **no re-search** (`max_rounds = 1`): the agent keeps its extractor and entity check but searches only once;
# - **no entity check** (τ_cov = 0): every passage counts as verified, so the agent keeps only its extractor and re-search loop.
#
# For the re-search loop we also count how often the extra rounds changed the evidence and how often they changed the verdict.

# %%
saved = (agent.max_rounds, agent.tau_cov)
abl_rows, changed = [], {}
for name, mr, tc in [("full agent", saved[0], saved[1]), ("no re-search (1 round)", 1, saved[1]), ("no entity check (τ_cov = 0)", saved[0], 0.0)]:
    agent.max_rounds, agent.tau_cov = mr, tc
    row = dict(agent_variant=name)
    for cond, col, excl in [("clean", "claim", False), ("noisy", "noisy", False), ("evidence removed", "claim", True)]:
        runs = run_condition(list(test_claims[col]), True, excl)
        gold = ["NOT ENOUGH INFO"] * len(test_claims) if excl else list(test_claims.verdict)
        pred = [r["verdict"] for r in runs]
        row[f"{cond}: macro-F1" if not excl else "evidence removed: NEI accuracy"] = f1_score(gold, pred, average="macro") if not excl else accuracy_score(gold, pred)
        changed[(name, cond)] = runs
    abl_rows.append(row)
agent.max_rounds, agent.tau_cov = saved
agent_ablation = pd.DataFrame(abl_rows).round(4)
agent_ablation.to_csv("artifacts/results_agent_ablation.csv", index=False)
display(agent_ablation)
ev_changed = verdict_changed = researched = 0
for cond in ["clean", "noisy", "evidence removed"]:
    for full, one in zip(changed[("full agent", cond)], changed[("no re-search (1 round)", cond)]):
        if full["rounds"] > 1:
            researched += 1
            ev_changed += [e["pid"] for e in full["evidence"]] != [e["pid"] for e in one["evidence"]]
            verdict_changed += full["verdict"] != one["verdict"]
print(f"inputs re-searched: {researched} | evidence changed by re-search: {ev_changed} | verdict changed by re-search: {verdict_changed}")
