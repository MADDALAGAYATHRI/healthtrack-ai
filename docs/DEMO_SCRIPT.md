# Demo video script (about 9 minutes)

Limit is 10 minutes, webcam on. Lines in quotes are suggestions: say them in your own words.

## Before you record

- Start a clean instance so the saved list is empty:
  `DB_PATH=instance/demo.db make run` and open http://127.0.0.1:5050
- Terminal 2, ready to paste:
  `curl -s -H 'Content-Type: application/json' -d '{"symptoms":["fever","cough"]}' http://127.0.0.1:5050/api/predict | python -m json.tool`
- Editor tabs open in this order: `service.py`, `ml/model.py` (`explain`), `followup.py`,
  `safety.py`, `api.py`, `tests/test_safety.py`.
- Optional: if you have an Anthropic key, start with `ANTHROPIC_API_KEY=... DB_PATH=instance/demo.db make run`
  to show the AI summary. Without a key, mention it during the code walkthrough instead.
- Browser zoom ~110% so text is readable in the recording.

## Talk track

| Time | Show | Say | Criteria |
|---|---|---|---|
| 0:00-0:30 | Webcam, home page | "HealthTrack AI lets a patient enter symptoms and get ranked possible conditions with confidence scores, before seeing a provider. Flask, scikit-learn Naive Bayes, SQLite, 243 tests. Synthetic data, not medical advice." | Technical explanation |
| 0:30-1:30 | README request-flow diagram | "Every request goes through one function, `service.run_check`: parse and validate, red-flag rules, predict, explain, follow-up questions. The web form and the JSON API both call it, so they can't drift apart. Dependencies point downwards: parsing has no ML imports, the model knows nothing about Flask, routes are thin." | Technical explanation, Code quality |
| 1:30-2:15 | Submit empty form; then `fever<script>`; then `tummy ache, throwing up` | "Must-have 1: at least one symptom is required, validated on the server. Input is whitelisted, and everyday words map to the model's vocabulary." | Requirement coverage, Security |
| 2:15-3:00 | Example "Fever, body aches, chills" -> Check | "Must-have 2: the model ranks conditions with confidence scores. Each one says *why*: these come straight from the Naive Bayes log-probabilities. The caveat explains a score is similarity to demo data, not the chance of illness." | Requirement coverage, Technical explanation |
| 3:00-3:40 | `fever, cough` -> **No** to chills, then go back and answer **Yes** | "Influenza and COVID-19 are almost tied, so the app asks the symptoms that separate them best and says why. No to chills: 73 percent of flu patients have chills, so Influenza drops from 44 to 18 and COVID-19 becomes the top match; the page tells you what changed. Yes to chills instead takes Influenza to 94 percent. A No is real evidence, an unmentioned symptom is not. The state lives in the form, not on the server." | Requirement coverage, UX, Technical explanation |
| 3:40-4:20 | `chest pain, shortness of breath` | "The model's top answer is Hypertension, because it has no heart-attack class. That is exactly why a rule layer sits beside the model: it shows an urgent-care banner regardless of the prediction. The model should never be the only safety net." | Technical explanation, Security & correctness |
| 4:20-4:35 | `sore throat, painful swallowing, swollen glands` with **Severe** selected | "Severity decides how soon; the condition decides which doctor. A throat infection points to an ENT specialist, a migraine to a neurologist. Data tables, not model output, and a test checks every condition has a specialist." | Requirement coverage, Code quality |
| 4:35-4:50 | `toothache` | "Should-have: graceful handling. Nothing recognised, so we explain instead of showing a misleading ranking. The same happens when the best match is under 20 percent." | Requirement coverage |
| 4:50-5:30 | Save -> Saved results -> filter -> View details -> point at Export CSV/JSON | "Should-have: save. The server re-predicts on save, so browser-sent scores are never trusted. Detail page, filter, and exports; the CSV export neutralises spreadsheet formula injection." | Requirement coverage, Security |
| 5:30-6:30 | **How the model works** page | "Three models compared on a held-out split, also with 30 percent of symptoms hidden, because people don't list everything. MultinomialNB wins there: BernoulliNB treats an unmentioned symptom as absent. Per-condition metrics show the weak spot honestly: Hypertension, F1 0.48, confused with Anemia and Migraine because its profile has no signature symptom." | Technical explanation, Documentation |
| 6:30-8:00 | Code walkthrough (below) | | Code walkthrough |
| 8:00-8:30 | Terminal: `make test`; then the curl command | "243 tests: every rule, every API status code, the rate limiter with a fake clock, the LLM with a fake client so tests never hit the network. CI runs them on every push. The API returns the same analysis as JSON with proper status codes and per-IP rate limiting." | Testing, Requirement coverage |
| 8:30-9:00 | README: Security notes and AI usage | "Security: CSRF on every form, a strict Content-Security-Policy, parameterised SQL, no secrets in the repo or the Docker image. I used Claude as a coding assistant; the README lists what it generated and what I verified. Biggest limitation: synthetic data, so this is a demo, not a medical tool." | Security, Documentation, Git hygiene |

## Code walkthrough (90 seconds)

1. **`service.py` -> `run_check`** (20 s). "The whole pipeline in one place. Note the red-flag
   check runs *before* the model, so the warning appears even if prediction fails."
2. **`ml/model.py` -> `explain`** (25 s). "Naive Bayes adds log P(symptom | condition) for each
   symptom. I subtract the log of the average for the other conditions: a log-likelihood ratio.
   Positive means the symptom points to this condition. Exact for this model, one numpy line,
   no SHAP."
3. **`followup.py` -> `suggest_followups`** (15 s). "For the top three conditions, ask about the
   symptom whose likelihood differs most between them. Simpler than information gain and easy
   to verify; a test proves a Yes raises the top confidence."
4. **`safety.py`** (15 s). "Rules are data, not if-statements, and a test checks every rule symptom
   exists in the vocabulary, so a typo can't silently disable a safety rule."
5. **`api.py`** (15 s). "The API reuses `run_check`. It skips the form CSRF token because it only
   accepts JSON, which a cross-site page can't send without a preflight, and it's rate-limited."
   If time allows: "`llm_explainer.py` only rewords the finished result, sends only symptom names,
   throws away any summary that names a condition outside the result, and fails silently."

## Criteria checklist

| Criterion (weight) | Where it is covered |
|---|---|
| Requirement coverage (26%) | 1:30-5:30 walks through every Must and Should, then extras |
| Technical explanation (18%) | 0:30 architecture, 3:40 rule layer, 5:30 model selection and weak spots |
| Code quality & architecture (16%) | 0:30 layering, code walkthrough |
| Code walkthrough (10%) | 6:30-8:00 |
| Testing (9%) | 8:00 `make test`, test names mentioned in the walkthrough |
| Security & correctness (7%) | 1:30 validation, 3:40 safety net, 4:50 server-side recompute and CSV guard, 8:30 |
| Documentation & README (5%) | README diagram at 0:30, model page at 5:30 |
| Git hygiene (5%) | Optionally show `git log --oneline` at 8:30: one Conventional Commit per feature, no secrets or model files |
| UX & polish (4%) | Throughout: examples, filter, keyboard-accessible follow-ups, print |
