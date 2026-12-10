# Multi-Agent Debate for Question Answering

Does a group of language models that discuss a medical question give **more accurate answers** and **better-calibrated confidence** than a single model?

This project tests that on **MedQA** (USMLE-style questions), using three different models served by [Groq](https://groq.com): `openai/gpt-oss-20b`, `openai/gpt-oss-120b` and `qwen/qwen3.8-27b`.

> **Status: work in progress.** The consultation system and its viewer work end to end. The large evaluation against the baseline has **not** been run yet. All numbers below come from a 20-question sample and are exploratory only.

## The system: blind peer consultation (`consult.py`)

Three "physicians" (one per model) work on a case written in free text. 10 model calls per case:

1. **Round 1, independent:** each one gives up to 3 ranked hypotheses, with the findings for and against each, what the top hypothesis does not explain, and what would change their mind.
2. **Round 2, blind cross-examination:** each one sees the others' hypotheses *anonymised* (Colleague 1, 2), names the most discriminating facts and the decisive missing information, critiques the colleagues, and re-ranks.
3. **Round 3, commitment:** each one commits to a leading answer, says what changed since round 1, what is still not settled, which points they set aside and why, and whether they have a genuinely new argument.
4. **Neutral note-taker:** summarises what was agreed, what was disagreed, what was flagged but dismissed, what would make everyone wrong, and what the reader should double-check. It never picks a winner.

All prompts tell the models to reason from the clinical facts only, not from what an exam writer might intend.

## Live Debate Show (`show.py`)

A local web page that shows the consultation step by step.

```bash
python show.py          # live: type a case, the doctors appear one after another (needs GROQ_API_KEY)
python show.py --demo   # replays last_consult.json slowly, no API calls
```

It also replays any saved result (`last_consult*.json`) and shows a table of who changed their position in each round. A live run is saved to `last_consult_live.json`.

## What was tried

| Approach | Accuracy | ECE | Notes |
|---|---|---|---|
| Single-model baseline (`baseline.py`) | 0.95 | 0.001 | One answer per question, with a stated confidence |
| Debate with a judge | 0.85 | 0.099 | Worse than the baseline; the judge added errors |
| Blind rounds, no judge | 0.95 | 0.005 | 0 position changes: the models already agreed in round 0 |
| Blind consultation (`consult.py`) | not evaluated | not evaluated | Evaluated only on single cases so far |

(20 MedQA questions, seed 42. The 20-question sample is too small to conclude anything.)

What this showed so far:

- The models usually agree from the start, so there is often nothing to resolve.
- Stated confidence is almost constant (about 0.95), so ECE barely moves.
- On a hard case the consultation does change positions, but a single case is not evidence. The same case gave different outcomes under two prompt versions.

## Next steps

- Run the consultation on a larger MedQA sample and compare it with the baseline on accuracy, ECE and the number of right-to-wrong / wrong-to-right changes.
- Use identical prompts for the baseline and the consultation.
- Focus on questions where models disagree or the baseline fails.

## Files

| File | Purpose |
|---|---|
| `baseline.py` | Shared engine (Groq calls, cache, retries, answer parsing, ECE) and the single-model baseline |
| `consult.py` | The blind consultation system |
| `show.py` | Local viewer (live and replay) |
| `consult.ipynb` | Run one consultation from Jupyter |
| `experiments.ipynb` | Baseline on MedQA, ECE, reliability diagram, error overlap between models |
| `last_consult.json` | Example saved consultation (used by `--demo`) |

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
