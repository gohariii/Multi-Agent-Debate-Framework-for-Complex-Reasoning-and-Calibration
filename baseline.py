"""
Baseline (single-shot) on MedQA-USMLE-4-options using Groq.
Outputs: accuracy + ECE + reliability table.

Setup (Colab):
    !pip install datasets requests
    import os; os.environ["GROQ_API_KEY"] = "..."   # don't share your key
    !python baseline.py --model openai/gpt-oss-120b --n 100
"""
import argparse, hashlib, json, os, random, re, time
import requests
from datasets import load_dataset

API_URL = "https://api.groq.com/openai/v1/chat/completions"
CACHE_FILE = "cache.jsonl"

SYSTEM = (
    "You are a medical expert answering USMLE-style questions. "
    "Reply with ONLY a JSON object: "
    '{"answer": "<A|B|C|D>", "confidence": <integer 0-100>, "reasoning": "<short>"}. '
    "Confidence must reflect the real probability that your answer is correct."
)


# ---------- cache ----------
def load_cache():
    cache = {}
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                cache[row["key"]] = row["value"]
    return cache


def save_cache(key, value):
    with open(CACHE_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


# ---------- LLM call ----------
class RateLimitError(RuntimeError):
    """Raised when a model's limit will not reset soon (e.g. daily token limit)."""


def _retry_after(r):
    """Seconds Groq says we must wait, or None."""
    h = r.headers.get("retry-after")
    if h:
        try:
            return float(h)
        except ValueError:
            pass
    m = re.search(r"try again in\s*(?:(\d+)h)?\s*(?:(\d+)m(?!s))?\s*(?:([\d.]+)s)?", r.text)
    if m and any(m.groups()):
        hh, mm, ss = (float(x) if x else 0.0 for x in m.groups())
        return hh * 3600 + mm * 60 + ss
    return None


def call_llm(model, messages, cache, max_tokens=4096, retries=6, validate=None,
             max_cap=16000, max_wait=120):
    """validate(text)->bool: if given, invalid replies are NOT cached and are retried
    with a bigger token budget (reasoning models sometimes run out of tokens)."""
    key = hashlib.md5(json.dumps([model, messages], ensure_ascii=False).encode()).hexdigest()
    if key in cache and (validate is None or validate(cache[key])):
        return cache[key]
    headers = {"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}
    body = {"model": model, "messages": messages, "temperature": 0.2,
            "max_completion_tokens": max_tokens}
    for attempt in range(retries):
        r = requests.post(API_URL, headers=headers, json=body, timeout=120)
        if r.status_code == 200:
            text = r.json()["choices"][0]["message"].get("content") or ""
            if validate is not None and not validate(text):
                max_tokens = min(max_tokens * 2, max_cap)
                body["max_completion_tokens"] = max_tokens
                print(f"  [unparsable reply, retrying with max_tokens={max_tokens}]")
                last_bad = text
                continue
            cache[key] = text
            save_cache(key, text)
            return text
        if r.status_code == 429:
            wait = _retry_after(r)
            if wait is not None and wait > max_wait:
                raise RateLimitError(f"{model}: limit resets in ~{int(wait)}s | {r.text[:200]}")
            wait = (wait if wait is not None else min(60, 2 ** attempt * 3)) + 1
            print(f"  [429] {model}: waiting {int(wait)}s")
            last_429 = True
            time.sleep(wait)
            continue
        if r.status_code in (500, 502, 503):
            wait = min(60, 2 ** attempt * 3)
            print(f"  [{r.status_code}] waiting {wait}s ... {r.text[:120]}")
            time.sleep(wait)
            continue
        raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
    if validate is not None and "last_bad" in dir():
        return last_bad  # unparsable, not cached
    if "last_429" in dir():
        raise RateLimitError(f"{model}: still rate-limited after {retries} tries")
    raise RuntimeError("too many retries - rerun later, cache keeps progress")


# ---------- parsing ----------
def parse_answer(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    for m in reversed(re.findall(r"\{.*?\}", text, flags=re.S)):
        try:
            obj = json.loads(m)
            ans = str(obj.get("answer", "")).strip().upper()[:1]
            conf = float(obj.get("confidence", 50))
            if ans in "ABCD" and ans:
                return ans, max(0.0, min(100.0, conf)) / 100.0
        except Exception:
            continue
    return None, None


# ---------- metrics ----------
def ece_score(confs, corrects, n_bins=10):
    n = len(confs)
    bins = [[] for _ in range(n_bins)]
    for c, ok in zip(confs, corrects):
        bins[min(int(c * n_bins), n_bins - 1)].append((c, ok))
    ece, table = 0.0, []
    for i, b in enumerate(bins):
        if not b:
            continue
        avg_conf = sum(c for c, _ in b) / len(b)
        acc = sum(ok for _, ok in b) / len(b)
        ece += len(b) / n * abs(avg_conf - acc)
        table.append((f"{i/n_bins:.1f}-{(i+1)/n_bins:.1f}", len(b), avg_conf, acc))
    return ece, table


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ds = load_dataset("GBaker/MedQA-USMLE-4-options", split="test")
    idx = list(range(len(ds)))
    random.Random(args.seed).shuffle(idx)
    idx = idx[: args.n]

    cache = load_cache()
    results = []
    for k, i in enumerate(idx, 1):
        row = ds[i]
        opts = "\n".join(f"{l}. {t}" for l, t in row["options"].items())
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{row['question']}\n\n{opts}"},
        ]
        text = call_llm(args.model, messages, cache)
        ans, conf = parse_answer(text)
        results.append({"idx": i, "gold": row["answer_idx"], "pred": ans, "conf": conf})
        print(f"[{k}/{len(idx)}] gold={row['answer_idx']} pred={ans} conf={conf}")

    valid = [r for r in results if r["pred"]]
    corrects = [int(r["pred"] == r["gold"]) for r in valid]
    confs = [r["conf"] for r in valid]
    ece, table = ece_score(confs, corrects)

    print("\n===== BASELINE =====")
    print(f"model: {args.model}")
    print(f"answered: {len(valid)}/{len(results)} (parse failures: {len(results) - len(valid)})")
    print(f"accuracy: {sum(corrects) / len(corrects):.3f}")
    print(f"mean confidence: {sum(confs) / len(confs):.3f}")
    print(f"ECE: {ece:.3f}")
    print("\nbin        n   conf   acc")
    for b, n, c, a in table:
        print(f"{b}  {n:3d}  {c:.2f}  {a:.2f}")

    out = f"baseline_{args.model.replace('/', '_')}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
