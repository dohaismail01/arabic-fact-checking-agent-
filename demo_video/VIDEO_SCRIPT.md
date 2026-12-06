# Demo video script (about 5 minutes)

`demo_app_recording.mp4` is a **silent screen recording** of the real Gradio app (`python app.py`), made automatically.
It shows, in order: an opinion and a question stopped by the gate; a SUPPORTED claim; a REFUTED claim; a noisy social-media claim that triggers re-search; and an invented claim ("NASA discovers a city under the Moon's surface") that ends in NOT ENOUGH INFO after 3 rounds.
Use it as the B-roll and record your voice-over on top of it, or re-record the screen yourselves following this script.
Each team member should present one part. Graders mark individual understanding.

| Time | Who | On screen | What to say (suggested) |
|---|---|---|---|
| 0:00–0:20 | A | Title slide / notebook Section 1 | Arabic misinformation spreads fast. Manual fact-checking can't keep up, and most "fake news" classifiers give a label without evidence. |
| 0:20–1:00 | A | Pipeline diagram (notebook Section 1) | Walk through extractor → check-worthiness gate → hybrid retrieval → reranker → sufficiency check → verifier → explainer. Mention that every model was trained by us: AraMiniBERT pre-trained with MLM, CNN / BiLSTM, LoRA. |
| 1:00–1:40 | C | App: the opinion example | The gate stops non-claims and says why (opinion or question). |
| 1:40–2:40 | C | App: the Hajj claim (noisy, social-media style) | Point at the trace: noise removed by the extractor, retrieval rounds, sufficiency check, rewrite strategy, verdict and cited sources. |
| 2:40–3:20 | B | App: a supported or refuted claim | Explain relevance scores, stances and the quoted evidence. Every quote comes verbatim from a retrieved article. |
| 3:20–4:20 | B + A | Notebook Section 7 tables and figures | Retrieval: BM25 vs dense vs hybrid vs reranker. Stance ablations: claim-only, no NLI, no MLM, LoRA. Agent vs single pass, especially on noisy claims and the evidence-removed NEI test. |
| 4:20–5:00 | C | Notebook Section 11 | Limitations (no AraBERT here, style bias in check-worthiness negatives, incomplete gold evidence) and the Colab upgrade path. |

Tip: add a new claim live during the discussion with notebook Section 8.1 (`my_claim = ...`).
