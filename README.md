# Multi-Agent Debate for Question Answering

**Blind peer consultation among three language models, grounded in retrieved sources.**

You enter a clinical case. Three language models act as physicians: they read the same pack of retrieved sources, work alone, critique each other without knowing who wrote what, and commit to an answer. A neutral note-taker then summarises where they agree, where they disagree and what is still missing. Every claim taken from a source carries its source number and a quote, and the quote is checked against the source text.

The project grew out of a research question: *does a group of language models that discuss a medical question give more accurate answers and better-calibrated confidence than a single model?* It uses three models served by [Groq](https://groq.com): `openai/gpt-oss-20b`, `openai/gpt-oss-120b` and `qwen/qwen3.8-27b`.

> **Status: work in progress.** The consultation system and its viewer work end to end. The large evaluation against a single-model baseline has **not** been run yet. All numbers below come from a 20-question sample and are exploratory only.

> **For study only. Not medical advice and not a diagnosis tool.**

## How it works

**Evidence layer** (`retrieve.py`, `sources.py`)

1. A small model turns the case into a few medical search phrases.
2. The code searches four sources: Europe PMC (research articles), StatPearls, MedlinePlus and Wikipedia. The lookups in StatPearls, MedlinePlus and Wikipedia are best-effort; if one fails or finds nothing, the others still work.
3. It keeps the most relevant records and cuts the best passages of each, up to a size limit (`SOURCE_COUNT` and `SOURCE_CHARS` in `consult.py`).
4. The passages become one numbered pack (S1, S2, ...) that is given identically to all three doctors. The doctors do not search and do not choose sources.

**Debate layer** (`consult.py`), 10 model calls per case

1. **Round 1, independent:** each doctor gives up to 3 ranked hypotheses with the findings for and against each, what the top hypothesis does not explain, and what would change their mind.
2. **Round 2, blind cross-examination:** each doctor sees the others' hypotheses anonymised ("Colleague 1", "Colleague 2"), names the decisive missing information, critiques the colleagues and re-ranks.
3. **Round 3, commitment:** each doctor commits to a leading answer, the reason, and what is not settled.
4. **Neutral note-taker:** summarises what was agreed, what was disagreed, what was flagged but dismissed, what would make everyone wrong and what the reader should double-check. It never picks a winner.

All prompts tell the models to reason from the clinical facts only, not from what an exam writer might intend.

## Viewer (`show.py`)

A local web page with a box for the case. The sources appear first, then each doctor round by round, then the summary.

```bash
python show.py   # type a case (needs GROQ_API_KEY)
```

A run is saved to `last_consult_live.json`, and the page can reopen it.

## What was tried

| Approach | Accuracy | ECE | Notes |
|---|---|---|---|
| Single-model baseline (`baseline.py`) | 0.95 | 0.001 | One answer per question, with a stated confidence |
| Debate with a judge | 0.85 | 0.099 | Worse than the baseline; the judge added errors |
| Blind rounds, no judge | 0.95 | 0.005 | 0 position changes: the models already agreed in round 0 |
| Blind consultation with sources (`consult.py`) | not evaluated | not evaluated | Tried on single cases only |

20 MedQA questions, seed 42. The sample is too small to conclude anything. The scripts for the second and third experiments are not included in this repository.

What this showed so far:

- The models usually agree from the start, so there is often nothing to resolve.
- Stated confidence is almost constant (about 0.95), so ECE barely moves.
- On a hard case the consultation does change positions, but a single case is not evidence. The same case gave different outcomes under two prompt versions.
- Agreement between the doctors is not proof that they are right. A quote check shows that a sentence exists in a source, not that the medical claim is correct.

## Known limits

- It is not shown yet that the panel beats a single model.
- Source quality varies, and some retrieved sources can be only weakly related to the case.
- Groq's free tier limits the tokens per request and per minute, which caps how much source text each doctor can receive. If you see a 413 or 429 error, lower `SOURCE_CHARS` in `consult.py`.

## Next steps

- Run the consultation on a larger MedQA sample and compare it with the baseline on accuracy, ECE and the number of right-to-wrong and wrong-to-right changes.
- Use identical prompts for the baseline and the consultation.
- Focus on questions where the models disagree or the baseline fails.

## Files

| File | Purpose |
|---|---|
| `show.py` | Local viewer (live and replay) |
| `consult.py` | The blind consultation system |
| `retrieve.py` | Finds and cuts the sources |
| `sources.py` | Search-term helper and quote checking |
| `baseline.py` | Shared engine (Groq calls, cache, retries, answer parsing, ECE) and the single-model baseline |
| `experiments.ipynb` | Baseline on MedQA, ECE, reliability diagram, error overlap between models |

## Setup

```bash
pip install datasets requests python-dotenv matplotlib pandas jupyter
```

Create a `.env` file next to the code with your key (never commit it):

```
GROQ_API_KEY=your_key_here
```

## Disclaimer

A research and study tool. Not medical advice.
