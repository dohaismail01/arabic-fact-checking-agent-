"""Agentic fact-checking: a transparent planner loop (plain Python) over tools
extractor -> check-worthiness gate -> retrieve -> rerank -> entity check -> sufficiency check
-> (rewrite query + re-search)* -> verifier -> date check -> explainer. Every step is logged to a trace."""
import re
import time
from collections import Counter

import numpy as np

from .text import STOPWORDS, light_stem, normalize_ar, split_sentences, tokenize

VERDICT_AR = {"SUPPORTED": "صحيح (تدعمه الأدلة)", "REFUTED": "مضلل / تدحضه الأدلة", "NOT ENOUGH INFO": "لا توجد أدلة كافية"}

# social-media noise that should never be part of a search query
NOISE_PHRASES = ["عاجل", "شاهد", "بالفيديو", "بالصور", "انتشر", "منشور متداول", "متداول", "يزعم", "تداول رواد",
                 "مواقع التواصل", "خبر مهم", "انشر", "شير", "للعلم", "يا جماعه", "والله", "بجد", "الحقوا", "سمعت ان",
                 "بيقولوا ان", "بيقولو", "يقال ان", "صدق او لا تصدق", "ركزوا"]
# tiny dialect -> MSA lexicon used for query rewriting
DIALECT_MSA = {"مش": "ليس", "دلوقتي": "الان", "عايز": "يريد", "عاوز": "يريد", "ايه": "ماذا", "ليه": "لماذا",
               "فين": "اين", "امبارح": "امس", "النهارده": "اليوم", "بتاع": "", "كده": "هكذا", "اللي": "الذي",
               "هيكون": "سيكون", "هيتم": "سيتم", "بيقول": "يقول", "شنو": "ماذا", "هسا": "الان", "اكو": "يوجد",
               "مافي": "لا يوجد", "ماكو": "لا يوجد", "زي": "مثل", "اوي": "جدا", "برضه": "ايضا", "حنا": "نحن"}
TIME_PATTERNS = [r"\b(19|20)\d{2}\b", r"اليوم", r"امس", r"غدا", r"الان", r"حاليا", r"هذا الاسبوع", r"هذا العام",
                 r"الشهر الماضي", r"الاسبوع الماضي", r"قريبا", r"منذ قليل", r"يناير|فبراير|مارس|ابريل|مايو|يونيو|يوليو|اغسطس|سبتمبر|اكتوبر|نوفمبر|ديسمبر"]
OPINION_CUES = ["اعتقد", "اظن", "في رايي", "احب", "اكره", "رائع", "جميل", "سيء", "اتمني", "يا رب", "ان شاء الله"]


def aggregate_verdict(probs, rel, tau_rel=0.5, tau_margin=0.55, top=5):
    """Turn passage-level stance probabilities into a claim verdict.

    probs: (n, 4) P(Agree, Disagree, Discuss, Unrelated) for the reranked evidence; rel = 1 - P(Unrelated).
    Only evidence with rel >= tau_rel counts. Stance mass is relevance-weighted; if neither Agree nor Disagree
    dominates by tau_margin, the answer is NOT ENOUGH INFO (never guess)."""
    order = np.argsort(-rel)[:top]
    keep = [i for i in order if rel[i] >= tau_rel]
    if not keep:
        return "NOT ENOUGH INFO", 0.0, keep, dict(agree=0.0, disagree=0.0, discuss=0.0)
    cond = probs[keep, :3] / probs[keep, :3].sum(1, keepdims=True)
    w = rel[keep][:, None]
    A, D, S = (cond * w).sum(0) / w.sum()
    mass = dict(agree=float(A), disagree=float(D), discuss=float(S))
    if max(A, D) < tau_margin:
        return "NOT ENOUGH INFO", float(1 - max(A, D)), keep, mass
    return ("SUPPORTED", float(A), keep, mass) if A > D else ("REFUTED", float(D), keep, mass)


class FactCheckAgent:
    def __init__(self, retriever, reranker, checkworthy_fn, max_rounds=3, k_retrieve=40, k_rerank=20,
                 tau_suff=0.6, min_support=2, tau_cw=0.5, tau_rel=0.5, tau_margin=0.55, tau_cov=0.6, n_key=3,
                 retrieve_mode="hybrid"):
        self.R, self.rr, self.cw = retriever, reranker, checkworthy_fn
        self.tau_cov, self.n_key = tau_cov, n_key
        self.max_rounds, self.k_retrieve, self.k_rerank = max_rounds, k_retrieve, k_rerank
        self.tau_suff, self.min_support, self.tau_cw = tau_suff, min_support, tau_cw
        self.tau_rel, self.tau_margin, self.mode = tau_rel, tau_margin, retrieve_mode

    # ------------------------------------------------------------------ tools
    def tool_extract(self, text):
        """Extractor: strip social-media noise; if several sentences, keep the most check-worthy one."""
        sents = split_sentences(text) or [text]
        if len(sents) > 1:
            scores = [self.cw(s) for s in sents]
            text = sents[int(np.argmax(scores))]
        clean = normalize_ar(text)
        for ph in sorted(NOISE_PHRASES, key=len, reverse=True):
            clean = re.sub(rf"(^|\s){ph}(\s|$)", " ", clean)
        return re.sub(r"\s+", " ", clean).strip() or normalize_ar(text)

    def tool_checkworthy(self, text, clean=None):
        """Model probability on the noise-free claim + rule-based cues on the raw text.
        Returns (p, reasons, is_question)."""
        p = self.cw(clean or text)
        t = normalize_ar(text)
        reason, question = [], False
        if text.strip().endswith(("?", "؟")) or t.startswith(("هل ", "لماذا ", "كيف ", "ماذا ", "متي ", "اين ")):
            reason.append("صيغة سؤال وليست ادعاءً")
            question = True
        if any(c in t for c in OPINION_CUES):
            reason.append("تحتوي على تعبير عن رأي أو مشاعر")
        return p, reason, question

    def tool_date_check(self, claim, evidence_texts=()):
        t = normalize_ar(claim)
        hits = [m.group(0) for pat in TIME_PATTERNS for m in re.finditer(pat, t)]
        years_claim = set(re.findall(r"\b(?:19|20)\d{2}\b", t))
        years_ev = set(y for e in evidence_texts for y in re.findall(r"\b(?:19|20)\d{2}\b", normalize_ar(e)))
        note = None
        if years_claim and years_ev and not (years_claim & years_ev):
            note = f"سنوات الادعاء {sorted(years_claim)} لا تظهر في الأدلة {sorted(years_ev)[:4]}: قد تكون الأدلة قديمة أو تخص حدثا آخر"
        return dict(time_sensitive=bool(hits), expressions=hits[:5], warning=note)

    def key_terms(self, claim):
        """The n_key rarest (highest-IDF) content words of the claim, stemmed: names, places, numbers, events."""
        content = [w for w in normalize_ar(claim).split() if w not in STOPWORDS and len(w) > 1]
        return sorted({light_stem(w) for w in content}, key=lambda s: -self.R.bm25.idf_of(s))[: self.n_key]

    def tool_entity_check(self, claim, passage_text):
        """Verifier tool: share of the claim's key terms that the passage mentions.
        A passage can be on the same topic (high relevance) but about a different person or event;
        then it is not evidence for this claim."""
        keys = self.key_terms(claim)
        if not keys:
            return 1.0
        found = {light_stem(w) for w in tokenize(passage_text)}
        return float(np.mean([k in found for k in keys]))

    def tool_retrieve(self, query, mode, exclude_docs=None):
        return self.R.search(query, mode=mode, k=self.k_retrieve, exclude_docs=exclude_docs)

    def tool_rerank(self, claim, cand):
        """Cross-encoder stance probabilities for each candidate; relevance = 1 - P(Unrelated).
        Scores are cached per (claim, passage), so re-searching or tuning never scores a pair twice."""
        cache = self.__dict__.setdefault("_cache", {})
        key = lambda i: (claim, i, getattr(self.rr, "w", None))
        todo = [i for i in cand if key(i) not in cache]
        if todo:
            for i, pr in zip(todo, self.rr.stance_probs(claim, [self.R.P.text[i] for i in todo])):
                cache[key(i)] = pr
        probs = np.array([cache[key(i)] for i in cand])
        rel = 1 - probs[:, self.rr.u]
        order = np.argsort(-rel)
        return [cand[i] for i in order], rel[order], probs[order]

    def tool_rewrite(self, claim, round_no, pool, tried=()):
        """Query rewriting. Strategies are tried in order; a strategy whose query was already searched is skipped.
        1) keywords: drop stop/noise words, map dialect -> MSA (hybrid search)
        2) pseudo-relevance feedback: keywords + salient (frequent x high-IDF) terms of the best evidence so far (BM25)
        3) rare entities: the 4 highest-IDF content words only (dense search)"""
        toks = [DIALECT_MSA.get(w, w) for w in normalize_ar(claim).split()]
        noise = {w for ph in NOISE_PHRASES for w in ph.split()}
        content = [w for w in toks if w and w not in STOPWORDS and w not in noise and len(w) > 1]
        cands = [(" ".join(content), "keywords+dialect→MSA", self.mode)]
        if pool:
            c = Counter()
            for i in pool[:3]:
                for w in tokenize(self.R.P.text[i], drop_stop=True):
                    if len(w) > 2 and not w.isdigit() and w not in noise:
                        c[w] += 1
            qstems = {light_stem(w) for w in content}
            scored = sorted(((n * self.R.bm25.idf_of(light_stem(w)), w) for w, n in c.items() if n >= 2 and light_stem(w) not in qstems), reverse=True)
            cands.append((" ".join(content + [w for _, w in scored[:5]]), "pseudo-relevance feedback", "bm25"))
        rare = sorted(set(content), key=lambda w: -self.R.bm25.idf_of(light_stem(w)))[:4]
        cands.append((" ".join(rare), "rare entities (high IDF)", "dense"))
        for q, strategy, mode in cands[max(0, round_no - 1):] + cands[:max(0, round_no - 1)]:
            if q and (q, mode) not in tried:
                return q, strategy, mode
        return cands[-1]

    # ------------------------------------------------------------------ planner loop
    def run(self, text, use_agent=True, exclude_docs=None, skip_gate=False):
        t0 = time.time()
        trace = []
        log = lambda step, **kw: trace.append(dict(step=step, **kw))
        claim = self.tool_extract(text) if use_agent else normalize_ar(text)
        log("extract", query=claim)

        if use_agent and not skip_gate:
            p, reasons, question = self.tool_checkworthy(text, claim)
            log("checkworthy", p=round(float(p), 3), reasons=reasons)
            # stop for questions, for opinion cues unless the model is very confident, and for low model scores
            if question or p < self.tau_cw or (reasons and p < 0.9):
                return dict(verdict="NOT CHECK-WORTHY", confidence=float(1 - p), claim=claim, evidence=[], trace=trace,
                            rounds=0, explanation="النص لا يبدو ادعاءً قابلاً للتحقق" + (": " + "، ".join(reasons) if reasons else ""),
                            latency=time.time() - t0)

        pool_idx, pool_rel, pool_probs, pool_cov = [], {}, {}, {}
        query, mode, rounds, tried = claim, self.mode, 0, set()
        for r in range(self.max_rounds if use_agent else 1):
            rounds = r + 1
            tried.add((query, mode))
            cand = self.tool_retrieve(query, mode, exclude_docs)
            cand = [i for i in cand if i not in pool_rel][: self.k_rerank]
            ranked, rel, probs = self.tool_rerank(claim, cand) if cand else ([], np.array([]), np.zeros((0, 4)))
            for i, s, pr in zip(ranked, rel, probs):
                pool_rel[i], pool_probs[i] = float(s), pr
                if use_agent:
                    pool_cov[i] = self.tool_entity_check(claim, self.R.P.text[i])
            if use_agent:  # verified passages (they mention the claim's key terms) first, then by relevance
                pool_idx = sorted(pool_rel, key=lambda i: (pool_cov[i] >= self.tau_cov, pool_rel[i]), reverse=True)
                verified = [i for i in pool_idx if pool_cov[i] >= self.tau_cov]
            else:
                pool_idx = sorted(pool_rel, key=pool_rel.get, reverse=True)
                verified = pool_idx
            n_strong = sum(pool_rel[i] >= self.tau_suff for i in verified[:5])
            best = pool_rel[pool_idx[0]] if pool_idx else 0.0
            sufficient = n_strong >= self.min_support
            log("retrieve+rerank", round=rounds, query=query, mode=mode, new_candidates=len(cand),
                best_relevance=round(best, 3), strong_evidence=n_strong, sufficient=sufficient)
            if use_agent:
                log("entity_check", key_terms=self.key_terms(claim), verified_passages=len(verified),
                    best_coverage=round(max(pool_cov.values()), 2) if pool_cov else 0.0)
            if not use_agent or sufficient:
                break
            if r + 1 < self.max_rounds:
                query, strategy, mode = self.tool_rewrite(claim, r + 1, pool_idx, tried)
                log("rewrite", strategy=strategy, new_query=query, mode=mode)

        top = (verified if use_agent else pool_idx)[:5]
        probs = np.array([pool_probs[i] for i in top]) if top else np.zeros((0, 4))
        rel = np.array([pool_rel[i] for i in top]) if top else np.zeros(0)
        if len(top):
            verdict, conf, keep, mass = aggregate_verdict(probs, rel, self.tau_rel, self.tau_margin)
        else:
            verdict, conf, keep, mass = "NOT ENOUGH INFO", 0.0, [], {}
        if use_agent and not top:  # final fallback: no passage mentions the claim's key terms -> do not guess
            log("fallback", reason="no retrieved passage mentions the claim's key terms after all rounds")
        log("verify", verdict=verdict, confidence=round(conf, 3), stance_mass={k: round(v, 3) for k, v in mass.items()})

        evidence = []
        shown = top if top else pool_idx[:5]  # with no verified passage, still show what was found (none is used)
        for rank, i in enumerate(shown):
            row = self.R.P.iloc[i]
            pr = pool_probs[i]
            evidence.append(dict(pid=row.pid, doc_id=row.doc_id, title=row.title, url=row.url, text=row.text,
                                 relevance=round(pool_rel[i], 3), stance=["Agree", "Disagree", "Discuss", "Unrelated"][int(np.argmax(pr))],
                                 p_agree=round(float(pr[0]), 3), p_disagree=round(float(pr[1]), 3), probs=[float(v) for v in pr],
                                 entity_coverage=round(pool_cov[i], 2) if i in pool_cov else None, used=bool(top) and rank in keep))
        dc = self.tool_date_check(claim, [e["text"] for e in evidence[:3]]) if use_agent else None
        if dc:
            log("date_check", **dc)
        expl = explain(claim, verdict, conf, evidence, dc, rounds)
        log("explain", n_citations=min(3, len([e for e in evidence if e["used"]])))
        return dict(verdict=verdict, confidence=conf, claim=claim, evidence=evidence, trace=trace, rounds=rounds,
                    explanation=expl, date_check=dc, latency=time.time() - t0)


# ---------------------------------------------------------------------- explainer
def best_sentence(text, claim, prefer=None):
    """Pick the evidence sentence with the highest word overlap with the claim (extractive, so always faithful)."""
    sents = split_sentences(text) or [text]
    q = {light_stem(w) for w in tokenize(claim, drop_stop=True)}
    score = lambda s: len(q & {light_stem(w) for w in tokenize(s, drop_stop=True)})
    s = max(sents, key=score)
    words = s.split()
    return " ".join(words[:45]) + (" …" if len(words) > 45 else "")


def explain(claim, verdict, conf, evidence, date_check=None, rounds=1):
    """Source-cited Arabic explanation built only from retrieved evidence (template + extractive quotes)."""
    used = [e for e in evidence if e["used"]][:3]
    lines = [f"الحكم: {VERDICT_AR.get(verdict, verdict)} (الثقة {conf:.0%})."]
    if verdict == "NOT ENOUGH INFO":
        if not used:
            lines.append(f"بعد {rounds} جولة/جولات بحث لم يُعثر على مصدر وثيق الصلة بالادعاء، لذلك لا يمكن الحكم عليه.")
        else:
            lines.append("المصادر المسترجعة تتناول الموضوع لكنها لا تؤكد الادعاء ولا تنفيه بوضوح:")
    else:
        lines.append("الأدلة " + ("تؤيد" if verdict == "SUPPORTED" else "تتعارض مع") + " الادعاء:")
    for n, e in enumerate(used, 1):
        src = e["title"][:70] or e["doc_id"]
        lines.append(f"[{n}] «{best_sentence(e['text'], claim)}» — المصدر: {src} ({e['url'][:60]})")
    if date_check and date_check.get("warning"):
        lines.append("تنبيه زمني: " + date_check["warning"])
    elif date_check and date_check.get("time_sensitive"):
        lines.append("تنبيه: الادعاء مرتبط بزمن محدد، وقد تتغير صحته مع الوقت.")
    return "\n".join(lines)


def make_noisy(claim, rng):
    """Synthetic social-media version of a clean claim (for the robustness test of the agent)."""
    pre = rng.choice(["عاجل: ", "شاهد بالفيديو | ", "منشور متداول يزعم أن ", "يا جماعة بيقولوا ان ", "انتشر خبر أن ",
                      "سمعت ان ", "خبر مهم 🔴🔴 "])
    post = rng.choice([" انشر", " 😱😱", " #عاجل #ترند", " ركزوا يا جماعة", " صدق او لا تصدق", " والله"])
    return pre + claim + post
