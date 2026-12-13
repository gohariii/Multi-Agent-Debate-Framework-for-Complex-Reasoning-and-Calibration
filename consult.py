"""
Consult: a blind 3-model discussion on a free-text clinical case (study aid, not clinical advice).

Three rounds, each with its own instructions, so nobody commits to a verdict on the first try:
  round 1 : every model works ALONE and lists its top 3 hypotheses with evidence for / against
            (no final answer yet), plus what its top hypothesis does not explain.
  round 2 : cross-examination. Each model sees the others' hypotheses (anonymous, no names, no confidence
            numbers), finds the facts that discriminate between them, names the single most decisive
            missing information, critiques each colleague, and may re-rank. Still no final answer.
  round 3 : commitment with reasons. Each model chooses an answer, says what changed since round 1 and what
            is still open. Anything it sets aside must be ruled out by a specific fact of the case, not by
            general statistics. If the case does not support a decision, it may say so.
  summary : a neutral note-taker lists where they agree / disagree, what was noticed but set aside, and what
            the reader should double-check. It does NOT pick a winner.

Reuses baseline.py (API call, cache, retry, rate limits).
`on_event(step)` is called after every step, so a UI can show the debate live.
"""
import json
import random
import re

import baseline as B
from retrieve import retrieve_sources
from sources import meaningful_terms, validate_source_citations

MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
SUMMARY_MODEL = "openai/gpt-oss-120b"
MAX_TOKENS = {"qwen/qwen3.8-27b": 6000}   # protect the free quota from very long reasoning
DEAD = set()                               # models that hit a long rate limit in this session

HYP_FORMAT = ('[<up to 3 objects like {"answer": "<short>", "for": "<findings in the case that support it>", '
              '"against": "<findings against it, or that it does not explain>"}, best first>]')

NO_EXAM_GUESSING = (
    "Reason from the clinical facts only. Do not argue from what a question-writer or exam probably intends, "
    "or from which answer 'fits the format' or is 'board-style'. Treat the case as a real patient, not a puzzle: "
    "never refer to 'the question', 'the prompt' or 'the question's clues', and do not treat the wording of the "
    "case or the choice of what is mentioned in it as a hint. "
)

SOURCE_COUNT = 4        # how many retrieved sources every doctor sees
SOURCE_CHARS = 3000    # most relevant passage of each source shown to the doctors (lower it if Groq says 413/429)

SOURCE_RULES = (
    "\n\nSOURCE RULES (mandatory): a block of retrieved sources, identical for every doctor, is at the end of the "
    "user message. Use only the source ids shown there and never invent one. For every statement that rests on a "
    "source, add an entry to source_citations: {\"source_id\": \"S1\", \"quote\": \"<one sentence copied word for word "
    "from that source>\"}. Do not paraphrase inside a quote. A statement that comes from your own medical knowledge "
    "goes into own_knowledge as a short string. If no source supports a statement, do not cite one. A source never "
    "overrides a specific fact of the case. Add source_citations (list) and own_knowledge (list) at the outermost "
    "level of the JSON object, never inside a hypothesis. A quote is only checked for being present in the "
    "source; that does not prove the claim is correct."
)

R1_SYS = (
    "You are a physician helping a medical student or researcher think through a clinical case. "
    "Work only from the information given and do not invent findings. " + NO_EXAM_GUESSING +
    "Answer the question asked at the end of "
    "the case, but do NOT commit to a final answer yet: list your top 3 hypotheses, ranked. For each one give "
    "the findings in the case that support it and the findings that argue against it or that it does not explain. "
    f'Reply with ONLY a JSON object: {{"hypotheses": {HYP_FORMAT}, '
    '"unexplained_by_top": "<facts in the case that your top hypothesis does not explain, or none>", '
    '"would_change_if": "<what finding or argument would change your ranking>"}'
)

R2_SYS = (
    "You are a physician in a blind peer cross-examination of a clinical case. You will see your own ranked "
    "hypotheses and anonymous colleagues' ranked hypotheses (no names). Each colleague lists up to 3 ranked "
    "hypotheses; everything under one 'Colleague k' heading belongs to the same person, so critique colleagues "
    "as people, not hypothesis by hypothesis. " + NO_EXAM_GUESSING + "Do not give a final answer yet. "
    "1) Find the facts in the case that best discriminate between the hypotheses on the table. "
    "2) Name the single piece of information that would settle the question most. "
    "3) Critique each colleague: their strongest point and their weakest point, citing specific facts of the case. "
    "4) Re-rank your own hypotheses if warranted. Change your ranking only for a specific argument, not because "
    "others agree, sound confident, or are the majority; do not cling to it out of pride either. "
    'Reply with ONLY a JSON object: {"discriminating_facts": "<...>", "decisive_information": "<...>", '
    '"critique_of_colleagues": "<...>", '
    f'"hypotheses": {HYP_FORMAT}, '
    '"what_changed": "<what changed in your ranking since round 1 and why; \'nothing\' if nothing>"}'
)

R3_SYS = (
    "You are a physician making your final commitment on a clinical case after a blind peer discussion. You will "
    "see your own earlier work and the anonymous colleagues' latest views (everything under one 'Colleague k' "
    "heading belongs to the same person). " + NO_EXAM_GUESSING + "Now choose your leading answer. "
    "Say what changed since round 1 and what is still not settled. If you set aside any point raised in the "
    "discussion, name the specific fact in THIS case that rules it out; general statistics such as 'X is more "
    "common' are not enough, and if you cannot name such a fact, say your answer is not settled. If the "
    "information in the case is not enough to decide between hypotheses, say so instead of forcing a decision. "
    "Do not change your answer because others agree, sound confident, or are the majority, and do not cling to "
    "it out of pride either. If your answer differs from your round-1 top hypothesis, state in new_argument the "
    "argument you did NOT have in round 1 that convinced you; if there is none, write 'no new argument'. If your "
    "answer did not change, write 'not applicable'. "
    'Reply with ONLY a JSON object: {"leading_answer": "<short>", '
    '"changed_since_round1": "<what changed and why, or \'nothing\'>", "not_settled": "<what is still open>", '
    '"points_set_aside": [{"point": "<...>", "why": "<the specific case fact that rules it out>"}], '
    '"answer_settled": <true|false>, "new_argument": "<...>", "reason": "<...>"}'
)

SUMMARY_SYS = (
    "You are a neutral note-taker for a discussion among three physicians about a clinical case. "
    "Do not give your own diagnosis and do not pick a winner. Report what happened, using the facts of the "
    "case: where they agree, where they disagree and why, and what the reader should double-check on their own. "
    "Agreement among the doctors is not evidence that they are right, so never call the conclusion settled or "
    "well-established just because they agree. Pay special attention to any point a doctor noticed but then set "
    "aside, and report it together with the reason given, so the reader can judge it. List each distinct point "
    "only once, merging duplicates and saying which doctors raised it. If a doctor changed its answer without "
    "a new argument, say so. For what_would_make_all_wrong, give the strongest alternative interpretation of the "
    "clues in the case (for example a clue that may be routine rather than diagnostic, or the reverse), not just "
    "a different diagnosis. "
    'Reply with ONLY a JSON object: {"agreed": ["<...>"], "disagreed": ["<...>"], '
    '"flagged_but_dismissed": ["<point a doctor noticed but set aside> - <the reason given> (raised by: ...)"], '
    '"what_would_make_all_wrong": "<the strongest alternative interpretation of the case\'s clues that would make every doctor\'s answer wrong>", '
    '"check_yourself": ["<...>"], "bottom_line": "<2-3 sentences: what the group concluded, how they reasoned, '
    'and what remains open>"}'
)

R1_KEYS = ["hypotheses", "unexplained_by_top"]
R2_KEYS = ["discriminating_facts", "hypotheses", "what_changed"]
R3_KEYS = ["leading_answer", "reason", "new_argument"]
SUMMARY_KEYS = ["agreed", "disagreed", "flagged_but_dismissed", "what_would_make_all_wrong",
                "check_yourself", "bottom_line"]


# ---------- helpers ----------
def _parse(text, keys):
    """Last JSON object in text that has all `keys`, else None."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    dec, best = json.JSONDecoder(), None
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except Exception:
            continue
        if isinstance(obj, dict) and all(k in obj for k in keys):
            best = obj
    return best


def _clean(o):
    """Models sometimes write an escaped '\\n' inside JSON strings; show it as a real line break."""
    if isinstance(o, str):
        return o.replace("\\n", "\n")
    if isinstance(o, list):
        return [_clean(x) for x in o]
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    return o


def _ask(model, system, user, keys, cache):
    if model in DEAD:
        return None
    first = MAX_TOKENS.get(model, 4096)
    cap = MAX_TOKENS.get(model, 16000)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        text = B.call_llm(model, messages, cache, max_tokens=first, max_cap=cap,
                          validate=lambda t: _parse(t, keys) is not None)
    except B.RateLimitError as e:
        DEAD.add(model)
        print(f"  [{model} rate-limited, dropped for this session] {str(e)[:100]}")
        return None
    return _clean(_parse(text, keys))


def _fmt_hyps(o):
    h, lines = o.get("hypotheses"), []
    if isinstance(h, list):
        for i, x in enumerate(h, 1):
            if isinstance(x, dict):
                lines.append(f"{i}. {x.get('answer', '')}\n   For: {x.get('for', '')}\n"
                             f"   Against / not explained: {x.get('against', '')}")
            else:
                lines.append(f"{i}. {x}")
    else:
        lines.append(str(h))
    s = "\n".join(lines)
    if "unexplained_by_top" in o:
        s += f"\nNot explained by the top hypothesis: {o['unexplained_by_top']}"
    return s


def _fmt_r2(o):
    return (f"Discriminating facts: {o.get('discriminating_facts', '')}\n"
            f"Most decisive missing information: {o.get('decisive_information', '')}\n"
            f"Critique of colleagues: {o.get('critique_of_colleagues', '')}\n"
            f"Ranking now:\n{_fmt_hyps(o)}\nWhat changed since round 1: {o.get('what_changed', '')}{_fmt_cit(o)}")


def _fmt_aside(items):
    if isinstance(items, list) and items:
        return "; ".join(f"{x.get('point', '')} (ruled out by: {x.get('why', '')})" if isinstance(x, dict) else str(x)
                         for x in items)
    return "none"


def _excerpt(text, terms, limit):
    """The passage of `text` (<= limit chars) that mentions most of the case's terms."""
    text = str(text or "")
    if len(text) <= limit:
        return text
    sents = re.split(r"(?<=[.!?])\s+", text)
    score = [sum(1 for t in terms if re.search(rf"\b{re.escape(t)}", x.lower())) for x in sents]
    best, best_i, best_j = -1, 0, 1
    for i in range(len(sents)):
        j, size, sc = i, 0, 0
        while j < len(sents) and size + len(sents[j]) + 1 <= limit:
            size += len(sents[j]) + 1
            sc += score[j]
            j += 1
        if j > i and sc > best:
            best, best_i, best_j = sc, i, j
    out = " ".join(sents[best_i:best_j])
    return out[:limit] if out else text[:limit]


def _sources_block(shown):
    if shown is None:
        return ""
    if not shown:
        return ("\n\n--- Retrieved sources ---\nNo relevant sources were retrieved for this case. "
                "Do not invent source ids; put everything in own_knowledge.\n")
    parts = [f"[{x['id']}] {x['title']}\nReference: {x.get('reference', '')}\nPassage:\n{x['excerpt']}" for x in shown]
    return "\n\n--- Retrieved sources (identical for every doctor) ---\n" + "\n\n".join(parts) + "\n"


def _fmt_cit(o):
    cites = [f"{c.get('source_id', '')}: \"{c.get('quote', '')}\"" for c in (o.get("source_citations") or [])
             if isinstance(c, dict)]
    own = [str(x) for x in (o.get("own_knowledge") or [])]
    if not cites and not own:
        return ""
    s = "\nBased on sources: " + ("; ".join(cites) if cites else "none")
    if own:
        s += "\nFrom own knowledge: " + "; ".join(own)
    return s


def _r2_prompt(case, own, others, shown=None):
    s = (f"{case}\n\n--- Your round-1 hypotheses ---\n{_fmt_hyps(own)}{_fmt_cit(own)}\n\n"
         f"--- Anonymous colleagues' round-1 hypotheses ({len(others)} colleagues) ---")
    for k, o in enumerate(others, 1):
        s += f"\n\nColleague {k}:\n{_fmt_hyps(o)}{_fmt_cit(o)}"
    return s + _sources_block(shown)


def _r3_prompt(case, st, others, shown=None):
    s = f"{case}\n\n--- Your round-1 hypotheses ---\n{_fmt_hyps(st['r1'])}{_fmt_cit(st['r1'])}\n"
    if st["r2"]:
        s += f"\n--- Your round-2 cross-examination ---\n{_fmt_r2(st['r2'])}\n"
    s += f"\n--- Anonymous colleagues' latest views ({len(others)} colleagues) ---"
    for k, o in enumerate(others, 1):
        s += f"\n\nColleague {k}:\n{_fmt_r2(o) if 'discriminating_facts' in o else _fmt_hyps(o) + _fmt_cit(o)}"
    return s + _sources_block(shown)


def _summary_prompt(case, steps):
    s = f"{case}\n"
    for st in steps:
        d, who = st["data"], st["doctor"]
        if st["stage"] == "round1":
            s += f"\n--- {who}, round 1 (hypotheses, no verdict yet) ---\n{_fmt_hyps(d)}\n"
        elif st["stage"] == "round2":
            s += f"\n--- {who}, round 2 (cross-examination) ---\n{_fmt_r2(d)}\n"
        elif st["stage"] == "round3":
            s += (f"\n--- {who}, round 3 (commitment) ---\nLeading answer: {d['leading_answer']}\n"
                  f"Changed since round 1: {d.get('changed_since_round1', '')}\n"
                  f"New argument since round 1: {d.get('new_argument', '')}\nNot settled: {d.get('not_settled', '')}\n"
                  f"Points set aside: {_fmt_aside(d.get('points_set_aside'))}\n"
                  f"Says the answer is settled: {d.get('answer_settled')}\nReason: {d['reason']}\n")
    return s


# ---------- the consultation ----------
def consult(case, cache, on_event=None, use_sources=True):
    names = {m: f"Doctor {i + 1}" for i, m in enumerate(MODELS)}
    result = {"case": case, "models": list(MODELS), "config": {"stages": 3}, "steps": [], "summary": None}

    # sources: ONE retrieval per case; every doctor gets the identical passages
    shown, used = None, []
    if use_sources:
        found = retrieve_sources(case)
        used = found[:SOURCE_COUNT]
        terms = meaningful_terms(case)
        shown = [{"id": x["id"], "title": x["title"], "reference": x.get("reference", ""),
                  "excerpt": _excerpt(x["text"], terms, SOURCE_CHARS)} for x in used]
        result["sources"] = found
        result["config"]["sources_shown_to_models"] = [x["id"] for x in used]
        if on_event:   # light-weight event so the viewer can list the sources right away
            on_event({"stage": "sources", "doctor": "Sources", "model": "retrieval",
                      "data": {"sources": [{k: x.get(k) for k in ("id", "title", "reference", "url", "content_type", "relevance")}
                                           for x in found]}})
    sysp = (lambda base: base + SOURCE_RULES) if use_sources else (lambda base: base)

    def _check(o):
        return validate_source_citations(o, used) if use_sources else o

    def emit(stage, m, data, label=None):
        step = {"stage": stage, "doctor": label or names[m], "model": m, "data": data}
        result["steps"].append(step)
        if on_event:
            on_event(step)

    # round 1: alone, hypotheses only
    state = {}
    for m in MODELS:
        o = _ask(m, sysp(R1_SYS), case + _sources_block(shown), R1_KEYS, cache)
        if o:
            o = _check(o)
            state[m] = {"r1": o, "r2": None, "r3": None}
            emit("round1", m, o)
    if len(state) < 2:
        result["error"] = "fewer than 2 models answered"
        return result

    # round 2: cross-examination (everyone sees the others' ROUND-1 work)
    for m in list(state):
        others = [state[k]["r1"] for k in state if k != m]
        random.Random(f"2-{m}-{len(case)}").shuffle(others)             # no fixed order, no names
        o = _ask(m, sysp(R2_SYS), _r2_prompt(case, state[m]["r1"], others, shown), R2_KEYS, cache)
        if o:
            o = _check(o)
            state[m]["r2"] = o
            emit("round2", m, o)

    # round 3: commitment with reasons (everyone sees the others' latest views)
    for m in list(state):
        others = [state[k]["r2"] or state[k]["r1"] for k in state if k != m]
        random.Random(f"3-{m}-{len(case)}").shuffle(others)
        o = _ask(m, sysp(R3_SYS), _r3_prompt(case, state[m], others, shown), R3_KEYS, cache)
        if o:
            o = _check(o)
            state[m]["r3"] = o
            emit("round3", m, o)

    s = _ask(SUMMARY_MODEL, SUMMARY_SYS, _summary_prompt(case, result["steps"]), SUMMARY_KEYS, cache)
    result["summary"] = s
    if s:
        emit("summary", SUMMARY_MODEL, s, label="Note-taker")
    return result


# ---------- display ----------
def _show(d, indent="  "):
    for k, v in d.items():
        if isinstance(v, list):
            print(f"{indent}{k}:")
            for x in v:
                if isinstance(x, dict):
                    print(f"{indent}  - " + " | ".join(f"{a}: {b}" for a, b in x.items()))
                else:
                    print(f"{indent}  - {x}")
        else:
            print(f"{indent}{k}: {v}")


def print_consult(res):
    for st in res["steps"]:
        print(f"\n[{st['stage']} \u00b7 {st['doctor']}] ({st['model']})")
        _show(st["data"])
    if res.get("error"):
        print("\nERROR:", res["error"])
