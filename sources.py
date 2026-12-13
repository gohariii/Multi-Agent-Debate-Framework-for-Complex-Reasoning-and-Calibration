"""Helpers for retrieved sources: term extraction and quote checking."""
import re

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "for", "from", "had", "has",
    "have", "he", "her", "his", "how", "i", "in", "into", "is", "it", "its", "of", "on", "or", "our", "she",
    "that", "the", "their", "them", "there", "these", "they", "this", "those", "to", "was", "we", "were",
    "what", "when", "where", "which", "who", "why", "with", "you", "your", "patient", "case", "present",
    "presents", "presented", "history", "year", "years", "old", "male", "female", "man", "woman", "show",
    "shows", "reported",
}


def meaningful_terms(text):
    """Unique useful words; common words such as 'the' and 'and' are ignored."""
    words = re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", (text or "").lower())
    out, seen = [], set()
    for w in words:
        if w in STOPWORDS or w in seen:
            continue
        seen.add(w)
        out.append(w)
    return out


def _norm(t):
    t = str(t or "")
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = re.sub(r"[‐-―−]", "-", t)
    return re.sub(r"\s+", " ", t).strip()


def validate_source_citations(data, sources):
    """Keep only citations whose source id exists and whose quote appears in that source's full text.

    'valid' means the quote is really there (whitespace, quote marks and dashes ignored).
    It does NOT mean the claim built on it is medically correct.
    Adds data['source_citations'] (valid) and data['rejected_source_citations'].
    """
    by_id = {str(s.get("id")): _norm(s.get("text", "")) for s in sources or []}
    valid, rejected = [], []
    cites = data.get("source_citations", [])
    for c in cites if isinstance(cites, list) else []:
        if not isinstance(c, dict):
            rejected.append({"source_id": "?", "quote": str(c)})
            continue
        sid = str(c.get("source_id", "")).strip().strip("[]")
        quote = _norm(c.get("quote", ""))
        if sid in by_id and quote and quote in by_id[sid]:
            valid.append({"source_id": sid, "quote": str(c.get("quote", "")).strip()})
        else:
            rejected.append({"source_id": sid, "quote": str(c.get("quote", "")).strip()})
    own = data.get("own_knowledge", [])
    data["own_knowledge"] = own if isinstance(own, list) else [str(own)]
    data["source_citations"] = valid
    data["rejected_source_citations"] = rejected
    return data
