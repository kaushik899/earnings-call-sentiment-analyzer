"""Deterministic, fully transparent scorer that fills the same JSON schema
as the Claude prompt in prompt/analyst_prompt.txt.

Why have both? The lexicon engine is free, reproducible and auditable (every
number can be traced to a word list or a regex). The Claude engine
(score_claude.py) reads tone the way a human analyst would. Running both on
the same calls lets you check one against the other.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from parse import Call

HEDGE_WORDS = ["challenging", "headwinds", "softness", "uncertainty", "cautious",
               "normalization", "elongated", "mixed", "choppy", "transitory"]
# 'headwinds' also counts the singular; 'uncertainty' also counts 'uncertainties'
HEDGE_RE = re.compile(r"\b(challenging|headwinds?|softness|uncertaint(?:y|ies)|cautious|"
                      r"normali[sz]ation|elongated|mixed|choppy|transitory)\b", re.I)

POSITIVE = set("""
strong stronger strongest record records growth grew growing accelerate accelerated accelerating
accelerating momentum robust excellent exceptional outstanding great pleased excited exciting
improve improved improving improvement gain gains opportunity opportunities success successful
successfully confident confidence healthy expand expanded expanding expansion leadership
outperform outperformed beat exceeded exceed upside favorable tremendous solid best
achieve achieved achievement innovative innovation progress benefit benefits benefited
delighted terrific incredible great broad-based durable resilient resilience
""".split())

NEGATIVE = set("""
decline declined declines declining decrease decreased decreasing weak weaker weakness
difficult difficulty loss losses lower lowered pressure pressures pressured headwind headwinds
challenging challenge challenges slowdown slow slower slowing soft softer softness negative
negatively adverse adversely risk risks disappoint disappointed disappointing miss missed
shortfall concern concerns concerned deteriorate deteriorated deterioration impairment
restructuring layoffs downturn contraction contracted reduction reduce reduced unfavorable
delay delayed delays constrain constrained constraints shortage shortages excess inventory
correction tough volatile volatility disruption disruptions problem problems
""".split())

UNCERTAIN = set("""
uncertain uncertainty uncertainties may might could possibly perhaps unclear unpredictable
cautious caution depends depending approximately roughly fluctuate fluctuations variable
visibility unknown unknowns assume assumption assumptions believe tentative transitory
choppy mixed elongated normalization sensitive speculate
""".split())

BOILERPLATE = re.compile(r"forward-looking statements|safe harbor|risk factors|form 10-[kq]|actual results (?:may|could) differ|"
                         r"risks and uncertainties|sec filings|"
                         r"reconciliation|non-gaap|webcast|replay|operator instructions", re.I)

DEFLECT = re.compile(
    r"(we (?:don't|do not|won't|will not) (?:guide|comment|break (?:that|it) out|disclose|provide|"
    r"give|get into|talk about|speculate|share)|not going to (?:comment|get into|speculate|provide|"
    r"give|break)|too early to|(?:can't|cannot) (?:comment|say|speculate|get into|share|give)|"
    r"(?:i'd|we'd) rather not|not something (?:we|that we)|(?:don't|do not) want to get into|"
    r"as (?:i|we) said (?:earlier|before)|i'll leave it (?:at|there)|we'll (?:update you|have more to say|"
    r"talk more about)|not prepared to|wouldn't want to (?:speculate|comment)|hard to (?:say|predict)|"
    r"we're not providing|we are not providing|won't comment)", re.I)

GUIDE_CTX = re.compile(r"\b(guidance|outlook|forecast|expect|expects|expecting|anticipate|range)\b", re.I)
RAISE = re.compile(r"\b(rais(?:e|ed|ing) (?:our |the )?(?:full[- ]year |annual )?(?:guidance|outlook|forecast)|"
                   r"(?:guidance|outlook|forecast) (?:is |was )?(?:higher|raised|increased)|above (?:our|the) (?:prior|previous) (?:guidance|outlook))", re.I)
LOWER = re.compile(r"\b(lower(?:ed|ing)? (?:our |the )?(?:full[- ]year |annual )?(?:guidance|outlook|forecast)|"
                   r"(?:guidance|outlook|forecast) (?:is |was )?(?:lower|reduced|cut)|below (?:our|the) (?:prior|previous) (?:guidance|outlook)|"
                   r"revis(?:e|ed|ing) (?:our |the )?(?:guidance|outlook) (?:down|lower))", re.I)
WITHDRAW = re.compile(r"\b(withdraw(?:n|ing)?|suspend(?:ed|ing)?|pull(?:ed|ing)?) (?:our |the |its )?(?:full[- ]year |annual |financial )?(?:guidance|outlook)|"
                      r"not (?:providing|giving|issuing) (?:any )?(?:guidance|an outlook)", re.I)
REAFFIRM = re.compile(r"\b(reaffirm(?:ed|ing)?|reiterat(?:e|ed|ing)|maintain(?:ed|ing)?|remain(?:s)? unchanged|on track (?:to|with))\b", re.I)
QUANT = re.compile(r"(\$\s?\d|\d+(?:\.\d+)?\s?(?:%|percent|billion|million|basis points))", re.I)
REFUSE = re.compile(r"(?:don't|do not|no longer) (?:provide|give) (?:annual |long[- ]term |full[- ]year )?guidance", re.I)

CAPEX = re.compile(r"\b(capex|capital expenditures?|capital spending|capital investments?|capacity expansion|fab|data ?center (?:build|investment|capacity))\b", re.I)
UP = re.compile(r"\b(increas\w*|higher|accelerat\w*|ramp\w*|grow\w*|step(?:ped)? up|expand\w*)\b", re.I)
DOWN = re.compile(r"\b(decreas\w*|lower|reduc\w*|declin\w*|moderat\w*|decelerat\w*|cut\w*)\b", re.I)
PAUSE = re.compile(r"\b(pause\w*|defer\w*|delay\w*|halt\w*|push(?:ed)? out)\b", re.I)

STOP = set("""a an the and or of to in for on with at by from as is are was were be been being this that
these those it its we our us you your they their i he she them there here have has had do does did
not no so but if then than also just very really more most much many some any all each about into
over up down out other quarter year years time think going look looking would will can could
should may might well yes okay right thank thanks question questions get got one two three see know
let like say said what which who how when where why first second last next new us. lot bit sort kind
things thing way terms really little back still around make made across continue continued""".split())

WORD = re.compile(r"[a-z][a-z\-']+")


def _words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def _mgmt_sentences(call: Call, section: str | None = None):
    for t in call.turns:
        if t.role != "management" or (section and t.section != section):
            continue
        for s, ts in t.sentences:
            if not BOILERPLATE.search(s):
                yield t.speaker, s, ts


def _window(sentence: str, match_start: int, n: int = 15) -> str:
    words = sentence.split()
    # locate word index of the match
    idx, pos = 0, 0
    for k, w in enumerate(words):
        if pos + len(w) >= match_start:
            idx = k
            break
        pos += len(w) + 1
    lo = max(0, idx - n // 2)
    hi = min(len(words), lo + n)
    lo = max(0, hi - n)
    return " ".join(words[lo:hi])


def _bigrams(text: str) -> Counter:
    w = [x for x in _words(text) if x not in STOP and len(x) > 3]
    return Counter(f"{a} {b}" for a, b in zip(w, w[1:]))


def score_call(call: Call, prior: Call | None = None) -> dict:
    sents = list(_mgmt_sentences(call))
    mgmt_text = " ".join(s for _, s, _ in sents)
    words = _words(mgmt_text)
    n = max(len(words), 1)
    c = Counter(words)
    pos = sum(c[w] for w in POSITIVE)
    neg = sum(c[w] for w in NEGATIVE)
    unc = sum(c[w] for w in UNCERTAIN)

    # full-call hedge count (everyone who speaks, as the prompt asks)
    all_text = " ".join(t.text for t in call.turns if t.role != "operator")
    hedge_hits = HEDGE_RE.findall(all_text)
    hedge_count = len(hedge_hits)
    canon = {"headwind": "headwinds", "uncertainties": "uncertainty", "normalisation": "normalization"}
    hedge_by_word = Counter(canon.get(h.lower(), h.lower()) for h in hedge_hits)
    total_words = max(len(_words(all_text)), 1)

    # conservative 0-10 sentiment: net tone per 100 words through a logistic
    net = (pos - 1.25 * neg - 0.5 * unc) / n * 100
    sentiment = round(10 / (1 + math.exp(-(net - 1.5) / 1.4)), 2)

    # sentence-level tone mix
    tone = Counter()
    for _, s, _ in sents:
        ws = _words(s)
        p = sum(w in POSITIVE for w in ws)
        q = sum(w in NEGATIVE for w in ws) + sum(w in UNCERTAIN for w in ws) + len(HEDGE_RE.findall(s))
        tone["positive" if p > q else "cautious" if q > p else "neutral"] += 1
    tot = max(sum(tone.values()), 1)
    tb = {k: round(100 * tone[k] / tot, 1) for k in ("positive", "neutral", "cautious")}
    tb["neutral"] = round(100 - tb["positive"] - tb["cautious"], 1)

    # guidance
    joined = mgmt_text
    if WITHDRAW.search(joined):
        guidance = "withdrawn"
    elif LOWER.search(joined):
        guidance = "lowered"
    elif RAISE.search(joined):
        guidance = "raised"
    elif any(GUIDE_CTX.search(s) and (REAFFIRM.search(s) or QUANT.search(s)) for _, s, _ in sents):
        guidance = "reaffirmed"
    else:
        guidance = "not_provided"

    # forward-looking specificity
    fwd = [s for _, s, _ in sents if re.search(r"\b(expect|guidance|outlook|anticipate|forecast)\w*", s, re.I)]
    if any(QUANT.search(s) for s in fwd):
        specificity = "quantitative_guidance"
    elif REFUSE.search(joined) or guidance == "withdrawn":
        specificity = "refused_to_guide"
    else:
        specificity = "qualitative_only"

    # capex tone
    cap = [s for _, s, _ in sents if CAPEX.search(s)]
    if any(PAUSE.search(s) for s in cap):
        capex = "paused"
    else:
        up = sum(bool(UP.search(s)) for s in cap)
        dn = sum(bool(DOWN.search(s)) for s in cap)
        capex = "accelerating" if up > dn + 1 else "decelerating" if dn > up else "maintained"

    # Q&A defensiveness: share of management answers that contain a non-answer marker
    answers = [t for t in call.turns if t.section == "qa" and t.role == "management"]
    deflect = [t for t in answers if DEFLECT.search(t.text)]
    share = len(deflect) / max(len(answers), 1)
    short = sum(len(t.text.split()) < 40 for t in answers) / max(len(answers), 1)
    defensive = round(min(10.0, 10 * (0.8 * share / 0.4 + 0.2 * short)), 2)

    # top cautious phrases: rank management sentences by cautious density
    ranked = []
    for spk, s, ts in sents:
        ws = _words(s)
        h = list(HEDGE_RE.finditer(s))
        negs = sum(w in NEGATIVE for w in ws) + 0.5 * sum(w in UNCERTAIN for w in ws)
        sc = 2 * len(h) + negs
        if sc >= 2 and len(ws) >= 8:
            anchor = h[0].start() if h else next((m.start() for m in WORD.finditer(s.lower()) if m.group() in NEGATIVE), 0)
            ranked.append((sc, spk, ts, _window(s, anchor)))
    ranked.sort(key=lambda r: -r[0])
    seen, top = set(), []
    for sc, spk, ts, q in ranked:
        if q in seen:
            continue
        seen.add(q)
        top.append({"quote": q, "speaker": spk, "timestamp": ts})
        if len(top) == 3:
            break

    # narrative shift vs prior quarter: biggest bigram swing in management language
    shift = "No prior quarter in the sample."
    if prior is not None:
        now_b = _bigrams(mgmt_text)
        prev_b = _bigrams(" ".join(s for _, s, _ in _mgmt_sentences(prior)))
        n_now, n_prev = max(sum(now_b.values()), 1), max(sum(prev_b.values()), 1)
        diffs = {k: now_b[k] / n_now - prev_b[k] / n_prev for k in set(now_b) | set(prev_b)}
        up_k = max(diffs, key=diffs.get)
        dn_k = min(diffs, key=diffs.get)
        shift = (f"Management talked far more about \"{up_k}\" ({now_b[up_k]} mentions vs {prev_b[up_k]} last quarter) "
                 f"and far less about \"{dn_k}\" ({now_b[dn_k]} vs {prev_b[dn_k]}).")

    return {
        "overall_sentiment_score": sentiment,
        "tone_breakdown": tb,
        "hedge_word_count": hedge_count,
        "guidance_direction": guidance,
        "capex_tone": capex,
        "q_and_a_defensiveness_score": defensive,
        "top_three_cautious_phrases": top,
        "forward_looking_specificity": specificity,
        "biggest_narrative_shift_vs_prior_quarter": shift,
        # extra diagnostics used by the regression (not part of the prompt schema)
        "_diagnostics": {
            "management_words": n,
            "total_words": total_words,
            "hedge_per_1k_words": round(1000 * hedge_count / total_words, 3),
            "hedge_by_word": dict(hedge_by_word),
            "positive_per_100": round(100 * pos / n, 3),
            "negative_per_100": round(100 * neg / n, 3),
            "uncertain_per_100": round(100 * unc / n, 3),
            "qa_answers": len(answers),
            "deflecting_answers": len(deflect),
        },
    }
