# HealthTrack AI - Patient Symptom Checker

A small web app where a patient types their symptoms and gets a ranked list of
possible conditions with confidence scores, which they can save for later.
It is a **fictional demo** trained on **synthetic data**: it is not medical advice.

- **Stack:** Python 3.10+, Flask, scikit-learn, SQLite, pytest
- **No external services or API keys needed.** Everything runs locally.

## Quick start

```bash
git clone <this-repo-url> && cd healthtrack-ai
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m healthtrack.app                              # http://127.0.0.1:5000
```

The model trains automatically on first launch if `models/symptom_model.joblib`
is missing (takes about a second). To train it explicitly and see the evaluation:

```bash
python -m healthtrack.ml.training
```

Run the tests:

```bash
python -m pytest
```

Optional environment variables: `SECRET_KEY` (session signing; a random key is
generated per process if unset), `DB_PATH`, `MODEL_PATH`, `FLASK_DEBUG=1`.

## How to use the app

1. Open the home page and type symptoms separated by commas (for example
   `fever, chills, body aches`), or tap the symptom chips. Everyday phrases
   such as "tummy ache" or "throwing up" are mapped to the model's terms.
2. Choose **Check symptoms** to see ranked conditions with confidence bars.
3. Choose **Save result** to keep a copy. **Saved results** lists them and lets you delete them.

## Requirements coverage

| Requirement | Priority | Where |
|---|---|---|
| Symptom form, at least one symptom required | Must | `healthtrack/symptoms.py`, `templates/index.html` |
| ML model on a mock symptom/condition dataset | Must | `scripts/generate_dataset.py`, `healthtrack/ml/` |
| Results page with confidence scores and save option | Should | `templates/results.html`, `healthtrack/storage.py` |
| Graceful handling when no prediction can be made | Should | `healthtrack/ml/model.py` (`PredictionError`), `service.py` |
| README and documented training process | Could | this file, `models/metrics.json` |

## Project layout

```
healthtrack/
  app.py          Flask factory, routes, CSRF, security headers
  service.py      Glue: parse input -> predict -> shape errors for the UI
  symptoms.py     Parsing, normalisation, synonyms, validation (no ML imports)
  storage.py      SQLite store for saved results (parameterised queries)
  ml/model.py     SymptomModel: vectorise, predict, thresholds, save/load
  ml/training.py  Train, compare candidates, evaluate, write metrics report
  templates/, static/
scripts/generate_dataset.py   Seeded synthetic dataset generator
data/symptom_data.csv         Generated dataset (3,000 rows, 50 symptoms, 15 conditions)
models/metrics.json           Evaluation report from the last training run
tests/                        60 tests
```

## Model training process

**Data.** `scripts/generate_dataset.py` defines a symptom probability profile for
each of 15 conditions (for example, Influenza: fever 0.9, body aches 0.85, ...)
and samples 200 synthetic patients per condition with a fixed seed. A small amount
of noise (3% chance of an unrelated symptom) makes classes overlap as real cases do.
Each row is a binary vector over 50 symptoms plus the condition label.

**Candidates.** `MultinomialNB`, `BernoulliNB` and `LogisticRegression` are trained on an
80/20 stratified split and evaluated in two scenarios:

- **Full reporting:** the test rows exactly as generated.
- **Partial reporting:** each present symptom is hidden with probability 0.3, because real
  users list only some of their symptoms.

**Selection.** The model with the lowest log loss under partial reporting is chosen
(best-calibrated probabilities in realistic use), then refit on all data.
Latest run (`models/metrics.json`):

| Model | Scenario | Accuracy | Top-3 | Log loss |
|---|---|---|---|---|
| MultinomialNB | full | 0.930 | 0.990 | 0.225 |
| MultinomialNB | partial | 0.805 | 0.938 | 0.587 |
| BernoulliNB | full | 0.953 | 1.000 | 0.152 |
| BernoulliNB | partial | 0.792 | 0.940 | 0.674 |
| LogisticRegression | full | 0.923 | 0.997 | 0.217 |
| LogisticRegression | partial | 0.770 | 0.932 | 0.683 |

**Selected: MultinomialNB.** BernoulliNB wins on complete data, but it treats a symptom you
did not mention as evidence the symptom is absent. That is wrong for this app, and it
loses under partial reporting. MultinomialNB only uses the symptoms that were entered.

## Key decisions and trade-offs

- **Naive Bayes over something heavier.** The data is small, binary and synthetic. NB is fast,
  needs no tuning and is easy to explain. The trade-off is that it assumes symptoms are
  independent, so it can be **overconfident** when several symptoms fit one profile
  (a result of 96% means "matches this profile very closely", not a 96% chance of illness).
  The results page says so.
- **Thresholds, not guesses.** Conditions under 5% are hidden. If the best candidate is under
  20%, or none of the symptoms are recognised, the user sees an explanation instead of a
  misleading ranking (`NoPredictionError`, `UnrecognisedSymptomsError`).
- **Separation of concerns.** Input parsing has no ML dependency, the model wrapper knows nothing
  about Flask, and the routes are thin. Each layer is tested on its own.
- **Server-side recompute on save.** The save endpoint re-validates and re-predicts from the
  symptom text. Scores sent by the browser are never trusted or stored.
- **Works without JavaScript.** The chips are a progressive enhancement over a plain textarea.
- **Model file not committed.** `*.joblib` is git-ignored and rebuilt on demand, so a pickle
  built with one scikit-learn version is never loaded by another. `metrics.json` is committed.

## Security notes

- Input is whitelisted (letters, spaces, hyphens), length-capped (500 chars, 15 symptoms) and
  request size is capped (16 KB).
- All SQL is parameterised; templates auto-escape output.
- CSRF token on every POST; `Content-Security-Policy`, `X-Content-Type-Options` and
  `Referrer-Policy` headers on every response.
- No secrets in the repo: `SECRET_KEY` comes from the environment.
- Not in scope (per the brief): authentication and deployment. Saved results are shared by
  everyone using the same database, so this is a single-user demo.

## Testing

`python -m pytest` runs 60 tests covering input validation and synonyms, dataset loading
errors, training and metrics, expected top predictions, the no-prediction paths, model
persistence, SQL-injection-style input, every route (including CSRF, oversized requests,
save/list/delete) and security headers.

## Limitations

- The dataset is synthetic, so the model reflects the profiles written in the generator and
  not real epidemiology. Do not use it for real health decisions.
- 50 symptoms and 15 conditions only; unrecognised symptoms are reported and ignored.
- The UI was exercised in headless Chromium at desktop and phone widths (chips, check, save,
  validation error, no CSP violations or horizontal overflow). It has not been tested in other
  browsers or with a screen reader.

## AI usage

- **Tool:** Claude (Anthropic), used as a coding assistant in a chat interface.
- **What it touched:** it generated the first draft of the project structure, the dataset
  generator, the training/evaluation code, the Flask app, templates, CSS, tests and this README.
- **What was verified or changed afterwards:**
  - Ran the full test suite (60 passing) and an HTTP-level end-to-end flow against a live server.
  - Found and fixed a real bug in review: SQLite `:memory:` gives each connection its own empty
    database, so that option was removed.
  - Tightened two weak tests (one dead line, one assertion that could never fail) and confirmed a
    forged confidence value sent to `/save` is ignored.
  - Compared three models empirically and let the partial-reporting results choose, rather than
    assuming the most complex one was best.

> Edit this section so it matches what you personally reviewed, ran and changed before submitting.
