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

On macOS, port 5000 is often taken by AirPlay Receiver. Use another port:

```bash
flask --app "healthtrack.app:create_app" run --port 5050   # http://127.0.0.1:5050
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
   You can filter the symptom list, or start from one of the examples in the sidebar.
2. Choose **Check symptoms** to see ranked conditions with confidence bars. Each condition
   says which of your symptoms drove it ("Mostly because of: chills, body aches").
3. If the top matches are close, **Help narrow it down** asks up to three yes/no questions.
   *Yes* adds the symptom and re-checks; *No* rules it out and asks something else.
   Try `fever, cough` (Influenza 44% vs COVID-19 42%), then answer *Yes* to chills.
4. If you enter an urgent combination (for example `chest pain, shortness of breath`), a red
   **Get urgent medical help** banner appears above the results, whatever the model predicts.
5. Choose **Save result** to keep a copy, or **Print or save as PDF**. **Saved results** lists
   them, lets you filter them by text and delete them.

## Requirements coverage

| Requirement | Priority | Where |
|---|---|---|
| Symptom form, at least one symptom required | Must | `healthtrack/symptoms.py`, `templates/index.html` |
| ML model on a mock symptom/condition dataset | Must | `scripts/generate_dataset.py`, `healthtrack/ml/` |
| Results page with confidence scores and save option | Should | `templates/results.html`, `healthtrack/storage.py` |
| Graceful handling when no prediction can be made | Should | `healthtrack/ml/model.py` (`PredictionError`), `service.py` |
| README and documented training process | Could | this file, `models/metrics.json` |
| Extra: why each condition was suggested | - | `SymptomModel.explain` in `ml/model.py` |
| Extra: adaptive follow-up questions | - | `healthtrack/followup.py` |
| Extra: red-flag urgent-care rules beside the model | - | `healthtrack/safety.py` |

## Project layout

```
healthtrack/
  app.py          Flask factory, routes, CSRF, security headers
  service.py      Glue: parse -> red flags -> predict -> explain -> follow-ups
  symptoms.py     Parsing, normalisation, synonyms, validation (no ML imports)
  safety.py       Red-flag rules as data, checked independently of the model
  followup.py     Picks distinguishing yes/no questions; folds answers into the form
  storage.py      SQLite store for saved results (parameterised queries)
  ml/model.py     SymptomModel: vectorise, predict, explain, thresholds, save/load
  ml/training.py  Train, compare candidates, evaluate, write metrics report
  templates/, static/
scripts/generate_dataset.py   Seeded synthetic dataset generator
data/symptom_data.csv         Generated dataset (3,000 rows, 50 symptoms, 15 conditions)
models/metrics.json           Evaluation report from the last training run
tests/                        105 tests
```

### How a request flows

```
POST /check  (app.py: CSRF, thin route)
   |
   v
followup.apply_answer   fold a Yes/No answer into the symptom text / ruled-out list
   |
   v
service.run_check
   |-- symptoms.parse_symptoms     validate, normalise, split known / unknown
   |-- safety.check_red_flags      urgent rules (runs first, never depends on the model)
   |-- SymptomModel.predict        ranked conditions, or a graceful "no prediction"
   |-- SymptomModel.explain        top supporting symptoms per condition
   '-- followup.suggest_followups  questions that separate the top 3
   |
   v
results.html
```

Dependencies only point downwards: `symptoms.py` and `safety.py` import nothing from the
ML layer, `ml/` knows nothing about Flask, and `app.py` only calls `service.py`/`followup.py`.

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
- **Explanations from the model itself, not a separate explainer.** Naive Bayes scores a
  condition by adding log P(symptom | condition) for every entered symptom. For each entered
  symptom we show that term minus log of the *average* P(symptom | other conditions): a
  log-likelihood ratio. Positive means "this symptom points to this condition more than to a
  typical alternative". It is exact for this model, costs one numpy operation and needs no
  extra library (SHAP/LIME would be heavier and approximate). It only works for estimators
  with per-feature log probabilities; for others `explain` returns nothing and the line is hidden.
- **Follow-up questions by likelihood spread.** For the top 3 conditions we ask about the
  unentered symptoms whose P(symptom | condition) differs most between them. Expected
  information gain is the more principled choice, but it needs the posterior for both answers
  of every candidate; the spread is one line, easy to verify, and with Naive Bayes picks the same
  kind of symptom (strongly tied to some leaders, not others). With one candidate left, no
  questions are asked. The ruled-out list lives in a hidden form field (validated against the
  vocabulary), so the server stays stateless. *No* does not change the scores, because
  MultinomialNB treats an unmentioned symptom as "not reported" rather than "absent";
  it only stops us asking again.
- **A rule layer beside the model, not inside it.** The model only measures similarity to demo
  profiles: it has no idea of urgency, it can be confidently wrong, and it has no class for
  emergencies such as a heart attack (`chest pain, shortness of breath` ranks Hypertension
  first). Safety should never depend on one statistical component, so a small, auditable list of
  red-flag combinations in `safety.py` runs *before* the model and its banner shows even if
  prediction fails. Rules are plain data, a test checks every rule symptom exists in the model
  vocabulary (so a typo cannot silently disable a rule), and the rules are illustrative, not a
  validated triage protocol.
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

`python -m pytest` runs 105 tests covering input validation and synonyms, dataset loading
errors, training and metrics, expected top predictions, the no-prediction paths, model
persistence, SQL-injection-style input, every route (including CSRF, oversized requests,
save/list/delete) and security headers. Feature tests: explanation ordering and filtering
(`test_model.py`), follow-up suggestions, answers and a known example where *Yes* raises the top
confidence (`test_followup.py`), and every red-flag rule, partial combinations, benign input and
the alert surviving a failed prediction (`test_safety.py`).

## Limitations

- The dataset is synthetic, so the model reflects the profiles written in the generator and
  not real epidemiology. Do not use it for real health decisions.
- 50 symptoms and 15 conditions only; unrecognised symptoms are reported and ignored.
- The UI was exercised in Chrome at 1280px and 578px widths (symptom filter, examples, check,
  explanations, yes/no follow-ups by mouse and keyboard, red-flag banner, save, saved-list filter;
  no CSP violations or horizontal overflow). The 390px phone layout relies on the same CSS but was
  not rendered at exactly that width. It has not been tested in other browsers or with a screen reader.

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
