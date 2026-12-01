# HealthTrack AI - Patient Symptom Checker

A small web app where a patient types their symptoms and gets a ranked list of
possible conditions with confidence scores, the reasons behind each one, follow-up
questions that narrow the result down, and an urgent-care warning when a dangerous
combination is entered. Results can be saved, exported and queried through a JSON API.
It is a **fictional demo** trained on **synthetic data**: it is not medical advice.

- **Stack:** Python 3.10+, Flask, scikit-learn, SQLite, pytest
- **No external services or API keys needed.** Everything runs locally. An optional
  AI-generated summary is switched on only if you set `ANTHROPIC_API_KEY`.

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

### Make shortcuts (macOS/Linux)

| Command | Does |
|---|---|
| `make install` | Create `.venv` and install requirements |
| `make data` | Regenerate `data/symptom_data.csv` (seeded, so the file is identical) |
| `make train` | Train, compare models, write `models/metrics.json` |
| `make run` | Dev server on port 5050 (`make run PORT=8000` to change) |
| `make test` | Run the test suite |
| `make docker-build` / `make docker-run` | Build and run the container on port 8080 |

### Docker

```bash
docker build -t healthtrack-ai .
docker run --rm -p 8080:8080 -e SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')" healthtrack-ai
```

The image runs as an unprivileged user, trains the model at build time and contains no
secrets: `SECRET_KEY` (and optionally `ANTHROPIC_API_KEY`) are passed at run time.

### Continuous integration

`.github/workflows/tests.yml` installs the requirements and runs `pytest` on Python 3.10 and
3.12 for every push and pull request.

### Configuration

All optional, read from the environment:

| Variable | Purpose |
|---|---|
| `SECRET_KEY` | Signs the session (CSRF token). A random key is generated per process if unset. |
| `DB_PATH`, `MODEL_PATH`, `METRICS_PATH` | Where saved results, the model and the training report live |
| `ANTHROPIC_API_KEY` | Turns on the optional AI-generated summary |
| `FLASK_DEBUG=1` | Flask debug mode (development only) |

## How to use the app

1. Open the home page and type symptoms separated by commas (for example
   `fever, chills, body aches`), or pick them from the symptom list. Everyday phrases
   such as "tummy ache" or "throwing up" are mapped to the model's terms.
   You can filter the symptom list, or start from one of the examples in the sidebar.
2. Choose **Check symptoms** to see ranked conditions with confidence bars. Each condition
   says which of your symptoms drove it ("Mostly because of: chills, body aches").
3. If the top matches are close, **Help narrow it down** asks up to three yes/no questions and
   says why each is asked. *Yes* adds the symptom; *No* records that you don't have it. Both
   re-check the result and the page says what changed. Try `fever, cough` (Influenza 44% vs
   COVID-19 42%): *Yes* to chills gives Influenza 94%; *No* to chills makes COVID-19 the top match (62%).
4. Say **how bad it feels** (mild, moderate, severe, or not sure). The **Who to see** card names
   the kind of doctor for the top condition and how soon (for example a throat infection points to
   an ENT specialist, a migraine to a neurologist), and mentions other specialists for organ-specific
   symptoms such as blurred vision. A severe symptom such as high fever or chest pain makes the
   case severe whatever you selected.
5. If you enter an urgent combination (for example `chest pain, shortness of breath`), a red
   **Get urgent medical help** banner appears above the results, whatever the model predicts.
6. Choose **Save result** to keep a copy, or **Print or save as PDF**. **Saved results** lists
   them, filters them by symptom or condition (works with or without JavaScript), opens a
   detail page with the full ranking, deletes them, and exports everything as **CSV** or **JSON**.
7. **How the model works** (`/model`) shows the model comparison, per-condition precision,
   recall and F1, a colour-coded confusion matrix and the model's intended use and limitations.
8. With `ANTHROPIC_API_KEY` set, the results page offers **Get an AI-generated summary**: a
   2-3 sentence plain-language explanation of the result, clearly labelled as AI-generated.

### JSON API

`POST /api/predict` takes a list or a comma-separated string (and an optional `"severity"`:
`mild`, `moderate` or `severe`) and returns the same analysis as the web page:

```bash
curl -s -H 'Content-Type: application/json' \
     -d '{"symptoms": ["fever", "cough"]}' http://127.0.0.1:5050/api/predict
```

```json
{
  "symptoms": {"recognised": ["fever", "cough"], "unrecognised": []},
  "predictions": [
    {"condition": "Influenza", "confidence": 0.4428, "reasons": ["fever", "cough"]},
    {"condition": "COVID-19", "confidence": 0.4211, "reasons": ["fever", "cough"]}
  ],
  "follow_up_questions": ["chills", "loss of smell", "loss of taste"],
  "referral": {"condition": "Influenza", "specialist": "General practitioner (GP)", "urgency": "watch",
               "severity": null, "advice": "Rest and keep an eye on it. See a GP if it lasts more than a few days or gets worse."},
  "alerts": [],
  "disclaimer": "Demo trained on synthetic data. Not medical advice or a diagnosis."
}
```

| Status | When |
|---|---|
| 200 | Prediction made (red-flag `alerts` and `urgent_advice` included when triggered) |
| 400 | Invalid JSON, missing or wrongly typed `symptoms`, an unknown `severity`, or symptoms that fail validation |
| 413 | Body over 16 KB |
| 415 | Body is not `application/json` |
| 422 | Valid input but no prediction (nothing recognised, or too uncertain); body still carries `symptoms` and `alerts` |
| 429 | More than 30 requests per minute from one IP; see the `Retry-After` header |

## Requirements coverage

| Requirement | Priority | Where |
|---|---|---|
| Symptom form, at least one symptom required | Must | `healthtrack/symptoms.py`, `templates/index.html` |
| ML model on a mock symptom/condition dataset | Must | `scripts/generate_dataset.py`, `healthtrack/ml/` |
| Results page with confidence scores and save option | Should | `templates/results.html`, `healthtrack/storage.py` |
| Graceful handling when no prediction can be made | Should | `healthtrack/ml/model.py` (`PredictionError`), `service.py` |
| README and documented training process | Could | this file, `models/metrics.json`, `/model` page |
| Extra: why each condition was suggested | - | `SymptomModel.explain` in `ml/model.py` |
| Extra: adaptive follow-up questions | - | `healthtrack/followup.py` |
| Extra: red-flag urgent-care rules beside the model | - | `healthtrack/safety.py` |
| Extra: severity and "which doctor to see" recommendation | - | `healthtrack/referrals.py` |
| Extra: model insights page and model card | - | `ml/evaluation.py`, `insights.py`, `templates/model.html` |
| Extra: saved-result detail, filter, CSV/JSON export | - | `saved_results.py`, `templates/saved_detail.html` |
| Extra: JSON API with per-IP rate limiting | - | `api.py`, `ratelimit.py` |
| Extra: optional AI-generated summary (GenAI) | - | `llm_explainer.py` |
| Extra: Docker, CI, Makefile | - | `Dockerfile`, `.github/workflows/tests.yml`, `Makefile` |

## Project layout

```
healthtrack/
  app.py            Flask factory, thin routes, CSRF, security headers
  service.py        Glue: parse -> red flags -> predict -> explain -> follow-ups
  symptoms.py       Parsing, normalisation, synonyms, validation (no ML imports)
  safety.py         Red-flag rules as data, checked independently of the model
  referrals.py      Severity, which specialist to see and how soon (data tables + one function)
  followup.py       Picks distinguishing yes/no questions; folds answers into the form
  insights.py       Shapes models/metrics.json for the /model page (colour levels, sorting)
  saved_results.py  Filter saved results; JSON/CSV export with formula-injection guard
  api.py            Blueprint for POST /api/predict (reuses service.run_check)
  ratelimit.py      In-memory sliding-window rate limiter, per client IP
  llm_explainer.py  Optional AI summary (Anthropic), off unless ANTHROPIC_API_KEY is set
  storage.py        SQLite store for saved results (parameterised queries)
  ml/model.py       SymptomModel: vectorise, predict, explain, thresholds, save/load
  ml/training.py    Train, compare candidates, evaluate, write metrics report
  ml/evaluation.py  Per-condition precision/recall/F1 and confusion matrix
  templates/, static/
scripts/generate_dataset.py   Seeded synthetic dataset generator
data/symptom_data.csv         Generated dataset (3,000 rows, 50 symptoms, 15 conditions)
models/metrics.json           Evaluation report from the last training run
tests/                        243 tests
docs/DEMO_SCRIPT.md           Talk track for the demo video
Dockerfile, Makefile, .github/workflows/tests.yml
```

### How a request flows

```
POST /check  (app.py: CSRF, thin route)        POST /api/predict  (api.py: rate limit, JSON only)
   |                                               |
   v                                               |
followup.apply_answer   fold a Yes/No answer       |
   |                                               |
   v                                               v
service.run_check  <-------------------------------'
   |-- symptoms.parse_symptoms     validate, normalise, split known / unknown
   |-- safety.check_red_flags      urgent rules (runs first, never depends on the model)
   |-- referrals.recommend         which specialist, how soon (top condition + severity + alerts)
   |-- SymptomModel.predict        ranked conditions, or a graceful "no prediction"
   |-- SymptomModel.explain        top supporting symptoms per condition
   '-- followup.suggest_followups  questions that separate the top 3
   |
   v
results.html  or  JSON
   |
   '-- POST /summary (on demand) -> llm_explainer.summarize(result)  -> labelled AI summary, or nothing
```

Dependencies only point downwards: `symptoms.py` and `safety.py` import nothing from the
ML layer, `ml/` knows nothing about Flask, and the web routes and the API both go through
`service.run_check`, so validation, safety rules and predictions cannot drift apart. The LLM
only ever sees the finished `CheckResult`; it cannot change the prediction.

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

**Per-condition evaluation.** For the selected model, training also records precision,
recall, F1 and a confusion matrix on the held-out split in both scenarios (macro F1 0.93 full,
0.80 partial). They are shown on the `/model` page.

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
- **Server-side recompute on save (and on summary).** These endpoints re-validate and re-predict
  from the symptom text. Scores sent by the browser are never trusted or stored.
- **Works without JavaScript.** The symptom picker, filters, examples and print button are
  progressive enhancements over plain forms.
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
  vocabulary), so the server stays stateless. **A "No" is evidence, an unmentioned symptom is not.**
  MultinomialNB ignores symptoms you did not mention, so on its own a "No" would change nothing
  (that was a bug: the buttons looked broken). An explicit "No" now multiplies each condition by
  1 - P(symptom present | condition), using the fitted training counts with add-one smoothing,
  then renormalises: a Bayes update, like adding the symptom but in the other direction. Unmentioned
  symptoms stay neutral. Example: *No* to chills drops Influenza from 44% to 18% because 73% of its
  patients have chills. Trade-off: the update assumes the user's "No" is reliable, and a
  wrongly denied symptom can sink the right condition.
- **A rule layer beside the model, not inside it.** The model only measures similarity to demo
  profiles: it has no idea of urgency, it can be confidently wrong, and it has no class for
  emergencies such as a heart attack (`chest pain, shortness of breath` ranks Hypertension
  first). Safety should never depend on one statistical component, so a small, auditable list of
  red-flag combinations in `safety.py` runs *before* the model and its banner shows even if
  prediction fails. Rules are plain data, a test checks every rule symptom exists in the model
  vocabulary (so a typo cannot silently disable a rule), and the rules are illustrative, not a
  validated triage protocol.
- **Specialist recommendations as data, not model output.** Which doctor to see is a lookup from
  the top condition (plus organ-specific symptoms such as blurred vision), and how soon depends on
  severity: red-flag alert means urgent care first, severe means soon, moderate means a GP visit in
  a few days, mild or unknown means watch and wait. Like the safety rules it is auditable, tested
  against the model's vocabulary (a test fails if a condition has no specialist) and does not depend
  on the ML model's confidence. A few symptoms (high fever, chest pain, shortness of breath, severe
  headache) force "severe" whatever the user selected, because people under-report. The mapping and
  wording are illustrative, not a clinical referral pathway; the top condition may be wrong, which
  is why the GP is always the fallback in the advice.
- **Per-condition metrics and a model card.** Overall accuracy hides which conditions fail.
  The detailed metrics use the model fitted on the training split only (the final refit on all
  data has seen the test rows). The weakest condition is Hypertension (F1 0.48 with partial
  reporting): only 16 of 40 test cases are found, and the most common misses go to Anemia and
  Migraine (5 each). In the generator Hypertension has no strong signature symptom (none above
  0.5), and its headache, dizziness, fatigue and blurred vision also appear in the Anemia and
  Migraine profiles. The confusion matrix is an HTML table whose colour comes from CSS classes
  (`cm-0`..`cm-5`), because the CSP forbids inline styles.
- **CSV export guarded against formula injection.** A cell starting with `=`, `+`, `-`, `@`, tab or
  carriage return is prefixed with `'` so Excel/Sheets show it as text. Symptom input is already
  whitelisted, but the guard sits at the output boundary so it also covers condition names and any
  future field. The filter runs in Python over the list (fine at demo scale; a large store would
  use a parameterised SQL query).
- **API without the form CSRF token, with a different defence.** CSRF abuses a victim's cookies.
  The API reads no session or cookie and changes no data, and it accepts only
  `Content-Type: application/json`. A cross-site page cannot send that without a CORS preflight,
  which fails because the app sends no CORS headers. Trade-off: the endpoint is public and
  unauthenticated (authentication is out of scope), so it is rate-limited instead.
- **A small rate limiter instead of a dependency.** `RateLimiter` keeps a deque of timestamps per
  IP (sliding window, thread lock, injectable clock for tests) and drops expired keys so memory
  stays bounded. Trade-offs: counters live in one process (reset on restart, not shared between
  workers; production would use Redis or similar), and behind a reverse proxy every client shares
  the proxy's IP unless `ProxyFix` is configured.
- **Optional GenAI summary, kept outside the decision path.** The ML model and the rules make
  every decision; the LLM only rewords the finished result for a patient.
  - *Privacy:* it is off without `ANTHROPIC_API_KEY`, and even then a call happens only when the
    user clicks the button, which says what will be sent. The prompt contains only recognised
    symptom names and our model's output; unrecognised free text is never sent, and the app has
    no personal data to send.
  - *Hallucination:* the system prompt forbids new diagnoses and treatment advice; a summary that
    names any of our conditions outside the result is discarded; refused or truncated answers are
    dropped; the text is labelled "AI-generated summary", auto-escaped, and shown below the real
    results, never instead of them. The guard cannot catch a condition outside our 15 names, which
    is why the label and the disclaimer stay.
  - *Reliability:* 20-second timeout, no retries, and any error returns nothing, so the page works
    exactly as without a key. Model `claude-opus-5-5` at low effort (the output is three
    sentences), with the API's server-side fallback in case the request is declined.
  - *On demand, not on every check:* it would otherwise add latency and cost to every request and
    send data the user did not ask to share.
- **One gunicorn worker in Docker.** The rate limiter, and the session key if `SECRET_KEY` is not
  set, live in process memory, so several workers would not share them; threads handle
  concurrency instead.
- **Model file not committed.** `*.joblib` is git-ignored and rebuilt on demand (at build time in
  Docker), so a pickle built with one scikit-learn version is never loaded by another.
  `metrics.json` is committed.

## Dependencies

| Package | Why |
|---|---|
| Flask | Web framework |
| scikit-learn, numpy, pandas, joblib | Model training, inference, dataset loading, model persistence |
| pytest | Tests |
| gunicorn | Production WSGI server used by the Dockerfile (not imported by the app) |
| anthropic | Official SDK for the optional AI summary; imported only when `ANTHROPIC_API_KEY` is set |

## Security notes

- Input is whitelisted (letters, spaces, hyphens), length-capped (500 chars, 15 symptoms) and
  request size is capped (16 KB).
- All SQL is parameterised; templates auto-escape output, including the AI summary.
- CSRF token on every form POST (including `/summary`); the JSON API instead requires
  `application/json` and is rate-limited (see decisions). `Content-Security-Policy` (no inline
  scripts or styles), `X-Content-Type-Options` and `Referrer-Policy` headers on every response.
- Hidden follow-up fields and Yes/No answers are accepted only if they are known symptom names.
- CSV exports neutralise spreadsheet formulas.
- No secrets in the repo or the Docker image: `SECRET_KEY` and `ANTHROPIC_API_KEY` come from the
  environment. Tests remove `ANTHROPIC_API_KEY` and use a fake client, so they never call the network.
- The container runs as an unprivileged user.
- Not in scope (per the brief): authentication and deployment. Saved results are shared by
  everyone using the same database (including the export links), so this is a single-user demo.

## Testing

`python -m pytest` runs 243 tests:

| File | Covers |
|---|---|
| `test_symptoms.py` | Input parsing, synonyms, validation limits, injection-style input |
| `test_model.py` | Dataset loading errors, training report, expected predictions, thresholds, persistence, explanation ordering and filtering |
| `test_followup.py` | Suggestions and their reasons, *Yes* raises and *No* lowers confidence, unmentioned symptoms stay neutral, form handling, describing what an answer changed |
| `test_referrals.py` | Every condition has a specialist, severity parsing and overrides, urgency per severity, red-flag wording, also-relevant specialists, grammar |
| `test_safety.py` | Every red-flag rule, partial combinations, benign input, vocabulary coverage, alert surviving a failed prediction |
| `test_insights.py` | Metrics schema, confusion matrix shape and row sums, colour levels |
| `test_saved_results.py`, `test_storage.py` | Filtering, JSON/CSV export, formula-injection guard, SQLite store (SQL-injection text stored as plain data) |
| `test_api.py`, `test_ratelimit.py` | Every API status code, rate limiting per IP, limiter with a fake clock |
| `test_llm_explainer.py` | Off without a key, what is sent, failures/refusals return nothing, hallucination guard |
| `test_app.py` | Every page and route, CSRF, security headers, oversized requests, save/list/delete, follow-ups, banner, model page, AI summary on demand and escaped |

## Limitations

- The dataset is synthetic, so the model reflects the profiles written in the generator and
  not real epidemiology. Do not use it for real health decisions.
- 50 symptoms and 15 conditions only; unrecognised symptoms are reported and ignored.
- The UI was exercised in Chrome at 1280px and 578px widths (symptom filter, examples, check,
  explanations, yes/no follow-ups by mouse and keyboard, red-flag banner, save, saved-list filter,
  saved detail, model page, AI summary button and its failure message; no CSP violations or
  horizontal overflow). Exports and every API status code were checked with curl against the
  running server. The 390px phone layout relies on the same CSS but was not rendered at exactly
  that width. It has not been tested in other browsers or with a screen reader.
- Not verified on the development machine: `docker build` (Docker was not installed; the
  container's gunicorn command was run locally instead), a real GitHub Actions run (no remote
  yet), the test suite on Python 3.10 (scipy's prebuilt 3.10 wheel fails to load on the local
  macOS version; 3.12 and 3.14 pass, and every file parses with the 3.10 grammar), and the AI
  summary with a real API key (the error path was exercised against the real API with an invalid key).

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

### Factual log of the second AI-assisted session (to edit into your own words)

**Tool:** Claude Code (Anthropic) in VS Code, working in this repository with a browser extension
for UI checks. Each feature was built from a written spec, then reviewed before the next tier.

**Generated by the assistant (one commit per feature, tests in the same commit):**
- UI redesign: wider layout, green hero, filterable symptom grid, counter, examples, print button.
- `SymptomModel.explain` (log-likelihood-ratio explanations) and the "Mostly because of" line.
- `followup.py` (distinguishing yes/no questions, stateless ruled-out list), later fixed so a "No"
  answer updates the scores (it originally changed nothing).
- `referrals.py` (severity selector, "Who to see" card, specialist per condition).
- `safety.py` (red-flag rules as data) and the urgent-care banner.
- `ml/evaluation.py`, `insights.py`, `/model` page with confusion matrix and model card.
- `saved_results.py`, saved detail page, CSV/JSON export with formula-injection guard, `?q=` filter.
- `api.py` and `ratelimit.py` (JSON API, per-IP sliding-window limiter).
- `Dockerfile`, `.dockerignore`, GitHub Actions workflow, `Makefile`.
- `llm_explainer.py` and the on-demand `/summary` route.
- README updates and `docs/DEMO_SCRIPT.md`.

**What was run to verify it:**
- The full suite before every commit (60 -> 243 tests passing); suite also run on Python 3.12 in
  an isolated environment.
- Each feature exercised in Chrome on the running app (including keyboard-only Yes/No answers),
  with the console checked for errors and CSP violations.
- Exports, every API status code (200/400/415/422/429) and the rate limit checked with curl.
- `make data` and `make train` reproduced the committed dataset and metrics byte for byte.
- The container's gunicorn start command run locally; workflow YAML parsed.
- The AI summary's error path exercised against the real API with an invalid key (401 handled).
- Claims in this README were checked against the data, e.g. the Hypertension confusion counts.

**Problems found and fixed during the session:** the follow-up "No" button did nothing visible
(MultinomialNB ignores unmentioned symptoms; fixed with an explicit-absence update and a "what
changed" line), a sticky submit button that covered the symptom
counter, a filter button that wrapped under its input, two test assertions that were too broad
or too weak, and title-cased symptom tags ("Loss Of Smell").
