"""Retrieve a stable set of free biomedical sources for ANY clinical case, from four trusted places:
Europe PMC (research articles), StatPearls (NCBI Bookshelf), MedlinePlus and Wikipedia.
Each extra source is best-effort: if one is down or returns nothing, the others still work.

Public API: retrieve_sources(case_text) -> list[dict].
Results are cached by SHA-256 of the exact case text, so repeat runs use the same set.

How the search query is built (no hard-coded disease lists):
  1. One cached Groq call turns the case into 3-6 short medical search concepts
     (findings, tests, and the topic the question asks about). Without a Groq key it falls
     back to simple term extraction from the case text.
  2. The concepts are combined with AND (never a loose OR), first with a review filter, then
     relaxed. Every hit is scored by how many of the concepts' words it actually contains and
     weak hits are dropped. If nothing is relevant the result is [] (the debate then runs
     without sources instead of with random papers).

Command line check (shows the query and what came back):  python retrieve.py case.txt
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from typing import Any

import requests

from sources import meaningful_terms

API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources_cache.json")
CACHE_VERSION = "v3"           # bump to ignore old cached (bad) results
TIMEOUT = 25
QUERY_MODEL = "openai/gpt-oss-20b"
MIN_RELEVANCE = 0.5            # share of concept words a record must contain
WANT = 3                       # stop widening the search once this many relevant records exist
LIMIT = 6

# generic words that carry no search value in any case (not a disease list)
GENERIC = {"examination", "presents", "presented", "weeks", "weeks.", "days", "months", "sudden", "began",
           "reports", "reported", "shows", "most", "likely", "next", "step", "management", "following",
           "appropriate", "diagnosis", "question", "year-old", "yearold"}

QUERY_PROMPT = (
    "You turn a clinical case into a literature search. Reply with ONLY a JSON object "
    '{"concepts": ["...", "..."]}: 3 to 6 short medical search phrases (1-3 words each, English, standard '
    "medical terms), most important first. Cover the key clinical findings or tests in the case and the "
    "topic the final question asks about. Do not include age, sex, or filler words, and do not guess a "
    "final answer that the case does not state."
)


def _cache_key(case_text: str) -> str:
    return hashlib.sha256((CACHE_VERSION + "|" + case_text.strip()).encode("utf-8")).hexdigest()


def _load_cache() -> dict[str, Any]:
    try:
        with open(CACHE_PATH, encoding="utf-8") as f:
            value = json.load(f)
            return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_cache(cache: dict[str, Any]) -> None:
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    os.replace(tmp, CACHE_PATH)


def _parse_concepts(text: str) -> list[str] | None:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except ValueError:
            continue
        c = obj.get("concepts") if isinstance(obj, dict) else None
        if isinstance(c, list):
            out = [re.sub(r"[^\w\s-]", " ", str(x)).strip().lower() for x in c]
            out = [" ".join(x.split()) for x in out if x.strip()]
            if out:
                return list(dict.fromkeys(out))[:6]
    return None


def _llm_concepts(case_text: str) -> list[str] | None:
    if not os.environ.get("GROQ_API_KEY"):
        return None
    try:
        import baseline as B
        messages = [{"role": "system", "content": QUERY_PROMPT}, {"role": "user", "content": case_text}]
        text = B.call_llm(QUERY_MODEL, messages, B.load_cache(), max_tokens=1500, max_cap=3000,
                          validate=lambda t: _parse_concepts(t) is not None)
        return _parse_concepts(text)
    except Exception as e:  # any API problem: fall back to plain term extraction
        print(f"  [retrieve] concept extraction failed ({type(e).__name__}); using plain terms")
        return None


def _fallback_concepts(case_text: str) -> list[str]:
    terms = [t for t in meaningful_terms(case_text)
             if len(t) >= 5 and t not in GENERIC and not re.search(r"\d", t) and "-" not in t]
    return terms[:5]


def _concept_words(concepts: list[str]) -> list[str]:
    words = []
    for c in concepts:
        words.extend(w for w in meaningful_terms(c) if w not in GENERIC)
    return list(dict.fromkeys(words))


def _relevance(record_text: str, words: list[str]) -> float:
    if not words:
        return 0.0
    low = record_text.lower()
    hit = sum(1 for w in words if re.search(rf"\b{re.escape(w)}", low))
    return hit / len(words)


def _build_query(concepts: list[str], review_only: bool) -> str:
    q = " AND ".join(f'TITLE_ABS:"{c}"' for c in concepts)
    if review_only:
        q = f'({q}) AND (PUB_TYPE:"Review" OR PUB_TYPE:"Systematic Review" OR PUB_TYPE:"Guideline")'
    return q


def _normalise_record(record: dict) -> dict | None:
    title = str(record.get("title") or "").strip()
    abstract = str(record.get("abstractText") or "").strip()
    if not title or not abstract or "replace" in (title + " " + abstract).lower():
        return None
    pmid = str(record.get("pmid") or "").strip()
    pmcid = str(record.get("pmcid") or "").strip()
    doi = str(record.get("doi") or "").strip()
    authors = str(record.get("authorString") or "").strip()
    year = str(record.get("firstPublicationDate") or record.get("pubYear") or "").strip()
    ref = f"{authors}. {title}. {record.get('journalTitle', '')}. {year}."
    if pmid:
        ref += f" PMID: {pmid}."
    if doi:
        ref += f" DOI: {doi}."
    url = f"https://europepmc.org/article/MED/{pmid}" if pmid else (
        f"https://doi.org/{doi}" if doi else "https://europepmc.org/")
    return {"id": "", "title": title, "reference": ref, "text": abstract, "url": url,
            "source": "Europe PMC", "content_type": "abstract",
            "pmid": pmid or None, "pmcid": pmcid or None, "doi": doi or None}


def _search(query: str) -> list[dict] | None:
    """One Europe PMC search with retries. None = failed (not cached), [] = no hits."""
    params = {"query": query, "format": "json", "pageSize": 30, "resultType": "core"}
    for attempt in range(3):
        try:
            response = requests.get(API, params=params, timeout=TIMEOUT,
                                    headers={"User-Agent": "MultiAgentDebateResearch/1.0"})
        except requests.RequestException:
            response = None
        if response is not None and response.status_code not in {429, 500, 502, 503, 504}:
            try:
                response.raise_for_status()
                return response.json().get("resultList", {}).get("result", [])
            except (requests.RequestException, ValueError, TypeError):
                return None
        if attempt < 2:
            time.sleep(0.5 * (2 ** attempt))
    return None


def _full_text(source: dict) -> None:
    pmcid = source.get("pmcid")
    if not pmcid:
        return
    try:
        r = requests.get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
                         timeout=TIMEOUT)
        if r.ok:
            root = ET.fromstring(r.text)
            paras = [" ".join(n.itertext()).strip() for n in root.findall(".//p")]
            full = "\n\n".join(p for p in paras if p)
            if len(full) > len(source["text"]):
                source["text"] = full
                source["content_type"] = "open_access_full_text"
    except (requests.RequestException, ET.ParseError):
        pass  # keep the abstract


# ---------- extra trusted sources (each returns [] on any problem) ----------
def _strip(html_text: str) -> str:
    import html as _h
    t = re.sub(r"<[^>]+>", " ", html_text or "")
    return " ".join(_h.unescape(t).split())


def _get(url: str, params: dict | None = None):
    try:
        r = requests.get(url, params=params, timeout=TIMEOUT,
                         headers={"User-Agent": "MultiAgentDebateResearch/1.0"})
        return r if r.ok else None
    except requests.RequestException:
        return None


def _item(title, text, url, source, ref_extra=""):
    return {"id": "", "title": title, "reference": f"{source}. {title}. {ref_extra}{url}".replace("  ", " "),
            "text": text, "url": url, "source": source, "content_type": "reference_text",
            "pmid": None, "pmcid": None, "doi": None}


def _wikipedia(q: str) -> list[dict]:
    r = _get("https://en.wikipedia.org/w/api.php",
             {"action": "query", "list": "search", "srsearch": q, "srlimit": 3, "format": "json"})
    if not r:
        return []
    out = []
    for hit in r.json().get("query", {}).get("search", []):
        e = _get("https://en.wikipedia.org/w/api.php",
                 {"action": "query", "prop": "extracts", "explaintext": 1, "pageids": hit["pageid"], "format": "json"})
        if not e:
            continue
        page = e.json().get("query", {}).get("pages", {}).get(str(hit["pageid"]), {})
        text = (page.get("extract") or "").strip()
        if text:
            title = page.get("title", hit["title"])
            out.append(_item(title, text, "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"), "Wikipedia"))
    return out


def _medlineplus(q: str) -> list[dict]:
    r = _get("https://wsearch.nlm.nih.gov/ws/query", {"db": "healthTopics", "term": q, "retmax": 3})
    if not r:
        return []
    out = []
    try:
        root = ET.fromstring(r.text)
    except ET.ParseError:
        return []
    for doc in root.iter("document"):
        c = {x.get("name"): "".join(x.itertext()) for x in doc.findall("content")}
        title, text = _strip(c.get("title", "")), _strip(c.get("FullSummary", ""))
        if title and text:
            out.append(_item(title, text, doc.get("url", "https://medlineplus.gov/"), "MedlinePlus"))
    return out


def _statpearls(q: str) -> list[dict]:
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    r = _get(base + "esearch.fcgi", {"db": "books", "term": f"({q}) AND StatPearls[Book]",
                                      "retmax": 3, "retmode": "json"})
    if not r:
        return []
    ids = r.json().get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []
    s = _get(base + "esummary.fcgi", {"db": "books", "id": ",".join(ids), "retmode": "json"})
    if not s:
        return []
    res = s.json().get("result", {})
    out = []
    for uid in ids:
        entry = res.get(uid, {})
        m = re.search(r"NBK\d+", json.dumps(entry))
        if not m:
            continue
        url = f"https://www.ncbi.nlm.nih.gov/books/{m.group(0)}/"
        page = _get(url)
        if not page:
            continue
        paras = [_strip(p) for p in re.findall(r"<p[^>]*>(.*?)</p>", page.text, flags=re.S)]
        text = "\n\n".join(p for p in paras if len(p) > 40)
        tm = re.search(r"<title>(.*?)</title>", page.text, flags=re.S)
        title = _strip(tm.group(1)) if tm else str(entry.get("title") or m.group(0))
        if text:
            out.append(_item(title, text, url, "StatPearls"))
    return out


def _extra_sources(concepts: list[str], words: list[str]) -> list[dict]:
    q = " ".join(concepts[:3])
    found = []
    for fn in (_statpearls, _medlineplus, _wikipedia):
        try:
            for it in fn(q):
                it["relevance"] = round(_relevance(it["title"] + " " + it["text"], words), 2)
                if it["relevance"] >= MIN_RELEVANCE:
                    found.append(it)
        except Exception as e:  # one broken source must not break the rest
            print(f"  [retrieve] {fn.__name__} failed ({type(e).__name__})")
    return found


def _mix(*groups: list[dict]) -> list[dict]:
    """Best record of each source first (so every source is represented), then the rest by relevance."""
    allr = sorted([x for g in groups for x in g], key=lambda s: -s["relevance"])
    firsts, seen = [], set()
    for x in allr:
        if x["source"] not in seen:
            seen.add(x["source"]); firsts.append(x)
    rest = [x for x in allr if x not in firsts]
    return firsts + rest


def find_sources(case_text: str, verbose: bool = False) -> tuple[list[str], list[dict], bool]:
    """Returns (concepts, ranked relevant records, search_ok)."""
    concepts = _llm_concepts(case_text) or _fallback_concepts(case_text)
    if not concepts:
        return [], [], True
    words = _concept_words(concepts[:3])   # judge relevance on the same concepts that were searched
    attempts = [(concepts[:3], True), (concepts[:3], False), (concepts[:2], False)]
    found: dict[str, dict] = {}
    any_ok = False
    for cs, review in attempts:
        query = _build_query(cs, review)
        records = _search(query)
        if verbose:
            print(f"  query: {query}  ->  {'failed' if records is None else str(len(records)) + ' hits'}")
        if records is None:
            continue
        any_ok = True
        for rec in records:
            item = _normalise_record(rec)
            if not item:
                continue
            item["relevance"] = round(_relevance(item["title"] + " " + item["text"], words), 2)
            if item["relevance"] >= MIN_RELEVANCE:
                found.setdefault(item["pmid"] or item["title"], item)
        if len(found) >= WANT:
            break
    europe = sorted(found.values(), key=lambda s: -s["relevance"])
    ranked = _mix(europe, _extra_sources(concepts, words))[:LIMIT]
    return concepts, ranked, any_ok


def retrieve_sources(case_text: str) -> list[dict]:
    """Up to six relevant Europe PMC records for this case; [] if nothing relevant or on errors."""
    case_text = (case_text or "").strip()
    if not case_text:
        return []
    key = _cache_key(case_text)
    cache = _load_cache()
    if key in cache:
        return cache[key]
    _, selected, ok = find_sources(case_text)
    if not ok:
        return []  # search failed: do not cache, a later run can retry
    for s in selected:
        _full_text(s)
    for i, s in enumerate(selected, 1):
        s["id"] = f"S{i}"
    cache[key] = selected
    _save_cache(cache)
    return selected


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python retrieve.py case.txt")
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    if not os.environ.get("GROQ_API_KEY"):
        from getpass import getpass
        os.environ["GROQ_API_KEY"] = getpass("GROQ_API_KEY (Enter to skip): ")
    text = open(sys.argv[1], encoding="utf-8").read()
    cs, found, ok = find_sources(text, verbose=True)
    print("concepts:", cs)
    print("search ok:", ok)
    if not found:
        print("NO relevant sources (the debate would run without sources)")
    for s in found:
        print(f"  relevance {s['relevance']} | {s['content_type']:<20} | {s['title'][:100]}")
