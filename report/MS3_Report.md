---
title: "Milestone 3: Graph-RAG Formula 1 assistant"
subtitle: "Grounded question answering over the Milestone 2 knowledge graph, and an explainer for the Milestone 1 podium model"
---

# Task allocation

| Member | Part | Main files |
|---|---|---|
| Amr Abdelmoniem Mahmoud (58-3489) | Intent classification and entity extraction | `f1rag/classify.py`, `f1rag/intents.py`, `f1rag/entities.py`, `eval/intent_devset.csv`, `eval/intent_testset.csv`, `eval/eval_intents.py` |
| Omar Ibrahim (58-4882) | Graph retrieval, prediction and explanation | `f1rag/templates.py`, `f1rag/kg.py`, `f1rag/predict.py`, `eval/qa_testset.json`, `eval/eval_explanations.py`, error analysis |
| Omar Issa (58-6296) | LLM layer | `f1rag/llm.py`, `eval/eval_qa.py`, `eval/eval_common.py`, `eval/qualitative_sheet.py`, model comparison and before/after |
| Nadiem Ahmed (58-1169) | Session state and integration | `f1rag/pipeline.py`, `app.py`, `logs/`, follow-ups, clarification, trace and input validation |

# 1. System architecture

![System architecture. The question-answering path (top) and the prediction path (bottom) share one Neo4j knowledge graph. Offline steps (left) run once.](figures/architecture.png)

The system has one offline stage and two online paths. Both online paths read the **same** Neo4j graph, which is the Milestone 2 graph with its schema unchanged.

**Preprocessing (offline, run once).**

- `Create_kg.py` (Milestone 2, unchanged) loads the Milestone 1 CSVs into Neo4j.
- `model/export_model.py` rebuilds the Milestone 1 features with the same cleaning rules (1-10) and leakage rules. It retrains the tuned Random Forest with the Milestone 1 grid and seed. It saves the model **together with its preprocessing** in one `joblib` bundle: the qualifying-gap clipping cap, the training medians, the F1-optimal threshold 0.80 and the LIME training matrix. It also saves the per-race feature table and the global SHAP importance. The script checks itself against the Milestone 1 notebook: validation PR-AUC 0.719, test PR-AUC 0.684, threshold 0.80, and the Norris 2024 Miami Grand Prix probability 0.723 all match. The app only loads this file and never fits a model.
- The 97 example phrasings of the intents are embedded once with `gemini-embedding-001` and cached.

**Question-answering path (`f1rag/pipeline.py`, one call per chat turn).**

1. Entity extraction resolves drivers, constructors, circuits, Grand Prix names and seasons to node ids. The dictionaries are read from the graph itself.
2. The hybrid intent classifier runs: rules first, then embedding similarity when no rule fires.
3. The session cache merges follow-ups ("And in 2021?", "his poles?").
4. A router picks one of 27 parameterised Cypher templates. It asks a clarifying question when a required slot is missing or a name is ambiguous.
5. Neo4j returns the rows, plus a subgraph for the drawing.
6. Two language models write the answer from the rows only. If the result is empty, the user gets a no-data message and no model is called.

Every turn is logged to `logs/turns.jsonl`: message, intent, entities, cache before and after, template, Cypher and parameters, rows, prompt, answers, model, latency, and tokens.

**Prediction path (`f1rag/predict.py` and the prediction view).**

1. A chat message with the `podium_prediction` intent pre-fills the 12 model inputs. Alternatively, the user types them into a validated form.
2. The saved model returns the probability and the class.
3. SHAP (TreeExplainer) and LIME are computed live for that row, with the Milestone 1 explainer setup.
4. Three Cypher templates fetch pre-race facts restricted to `race.date < date($before_date)`.
5. A language model explains the prediction from the feature values, the local contributions, the Milestone 1 global SHAP findings and those facts.

**Interface (`app.py`, Streamlit).**

- **Chat view:** history with clarifying turns, two models side by side, a retrieval trace with the subgraph drawing, node and edge tables and relationship statements, the entity cache panel, and refusals with no trace.
- **Prediction view:** pre-filled or manual inputs, probability, class and threshold, the actual finish, SHAP and LIME plots, and the language-model explanation.

**Providers and keys.** Everything runs on free tiers:

- **Google AI Studio** for the embeddings and five models: Gemini 3 Flash, Gemini 3.1 Flash-Lite, Gemini 3.5 Flash-Lite, Gemma 4 31B and Gemma 4 26B-A4B.
- **Groq** for three open-weight models from other families: OpenAI GPT-OSS 120B and 20B, and Qwen 3.8 27B.

The keys are read from `config.txt` (git-ignored) or from the `GEMINI_API_KEY` / `GROQ_API_KEY` environment variables, and are never committed.

**Environment note.** The development container could not reach Neo4j Aura. The app was therefore tested against a local Neo4j 5.26 loaded with the same `Create_kg.py` and CSVs: 51,113 nodes and 163,510 relationships, the same counts as the Milestone 2 Aura instance. To use Aura, set `NEO4J_URI` in `config.txt`. No code changes are needed.

# 2. Question types and examples

There are ten intents: the eight question types of the brief, plus `driver_profile` (an extra intent we added), `podium_prediction` and `out_of_scope`. Every template is fixed text with `$parameters`. The language model never writes Cypher, and user text is never concatenated into a query. Each table row below was produced live by `report/make_intent_table.py` running the full pipeline on the example phrasing.

{{INTENT_TABLE}}

**How the question types meet the brief's requirements.** *Hops* is the longest path the intent's templates walk. *New* means that no Milestone 2 verification query answers this kind of question. The five Milestone 2 queries were: 2021 driver standings, constructor reliability 2014-2021, Hamilton vs Bottas as team-mates, average finish at a circuit before 2020, and drivers who changed team between 2020 and 2021.

| Intent | Longest path in its templates | Hops | Entities taken | New vs Milestone 2 |
|---|---|---|---|---|
| driver_performance | Driver ← Result → Race → Circuit | 3 | driver + circuit/GP + season range | no (query 4 is one case) |
| constructor_performance | Constructor ← Result → Race → Circuit, Result → Status | 3 | constructor + season range | no (query 2 is one case) |
| head_to_head | Driver ← Result → Race ← Result → Driver, both → Constructor | 4 | **two drivers** + team + season range | no (query 3) |
| race_facts | Circuit ← Race ← Result → Driver / Constructor | 3 | Grand Prix or circuit + season | **yes** |
| qualifying_grid | Driver ← Qualifying → Race → Circuit | 3 | driver, or race + season | **yes** |
| pit_stops | PitStop → Race ← Result → Constructor | 3 | race + season, or driver, or season | **yes** |
| season_history | Season ← Race ← Result → Driver / Constructor | 3 | season (two seasons for team changes) | no (queries 1 and 5) |
| driver_profile | Driver ← Result → Race ← Result → Driver, both → Constructor | 4 | driver + season | **yes** |
| podium_prediction | Driver ← Result → Race → Circuit (pre-race facts) | 3 | **driver + race + season** | **yes** |
| out_of_scope | none | 0 | none | **yes** |

Every answering intent walks at least two hops (the brief asks for three), two intents take more than one entity by definition (head_to_head, podium_prediction; the brief asks for two), and six of the ten intents are new (the brief asks for six). Even the four overlapping intents generalise their Milestone 2 query: any driver, team, circuit or season instead of fixed ids.

**Router rules inside an intent.** Some intents have several templates, and keywords and slots choose between them:

- *reliability / retire / DNF / fail to finish* goes to `constructor_reliability`; other constructor questions go to `constructor_stats`.
- For qualifying, *gain / climb / places* goes to `grid_gains`. A race without a driver goes to `race_qualifying`. A driver goes to `driver_qualifying`. A season alone goes to `season_poles`.
- For pit stops, *slowest / longest* and *fastest / quickest* pick the race ranking templates.
- For seasons, *changed / switched / swapped* goes to `team_changes`. If only one season is named, it is compared with the season before, and the app says so.
- *Team-mate / alongside* goes to `driver_teammates`.

**Head-to-head.** This route falls back from `h2h_teammates` to `h2h_all_races` when the two drivers never shared a team in the period, and the answer says so.

**Empty results.** These are detected per template: no rows, or a zero count column such as `starts = 0` or `shared_races = 0`. They get a deterministic no-data message that quotes the template's scope, for example "pit-stop data exist from 2011". No language model is called, so nothing can be invented.

**Entity extraction and ambiguity.**

- **Accepted forms:** full names, surnames, three-letter codes and accent-free spellings ("Perez" = "Pérez"). Team aliases ("redbull", "merc", "Toro Rosso"), circuit names, cities and aliases ("Spa", "Interlagos", "Losail"), Grand Prix names, and seasons or ranges ("2014-2021", "between 2018 and 2020", "before 2020" = up to 2019, "since 2014").
- **Year narrowing:** a surname shared by several drivers is first narrowed with the season in the message ("Schumacher in 2010" can only be Michael).
- **Dominance rule:** if one candidate still has at least 10 times more starts than every other, he is chosen and the assumption is shown. Example: "Hamilton" means Lewis Hamilton (356 starts) over Duncan Hamilton (5 starts).
- **Otherwise the assistant asks.** "Schumacher" alone gets "which one: 1. Michael, 2. Ralf, 3. Mick ...". The answer ("Michael", "2", "the full name") re-runs the original question.
- **Ambiguous team names** such as "Lotus" (three constructors) are treated the same way.
- **Common words:** surnames that are also everyday words ("Will", "Hill", "Driver", "Force") count as names only when capitalised.

# 3. Intent classification: rule-based vs neural

We compared two classifiers on the same ten labels:

- **Rule-based** (`RuleClassifier`): weighted regular expressions with paraphrase patterns ("victories" = wins, "top three" = podium, "beat" = finished ahead), combined with entity cues. For example, two drivers plus "who / more / ahead" means head-to-head.
- **Neural, embedding similarity** (`EmbeddingClassifier`): each message is entity-masked ("How many wins did [DRIVER] have at [CIRCUIT] before [YEAR]?") and embedded with `gemini-embedding-001` (CLASSIFICATION task, 768 dimensions). It gets the intent whose 3 nearest examples have the highest mean cosine similarity. A score below 0.70, or a margin of less than 0.005 over the runner-up, gives "please rephrase". Out of scope is never decided by similarity alone: it also needs an out-of-scope keyword or a message with no F1 entity. The two thresholds were tuned by leave-one-out on the example phrasings, not on the test set.

**Data.** The classifiers are built from the 97 example phrasings in `f1rag/intents.py`.

- `eval/intent_devset.csv` (80 questions) was used while writing the rules. Accuracy on it is therefore optimistic: 100% for rules and hybrid, 88.8% for embeddings.
- The **held-out test set** `eval/intent_testset.csv` (60 questions, 6 per intent) was written afterwards with different wording. It was **not** used to change any rule.

| Held-out test set (n = 60) | Accuracy | Abstains ("rephrase") | Accuracy when answering |
|---|---|---|---|
| Rule-based | 81.7% | 15.0% | 96.1% |
| Embedding similarity | 90.0% | 3.3% | 93.1% |
| **Hybrid: rules first, embeddings if no rule fires (deployed)** | **93.3%** | 1.7% | 94.9% |

![Confusion matrices on the held-out test set: rule-based (left), embedding similarity (middle), deployed hybrid (right).](figures/intent_confusion_row.png)

**What the numbers show.**

- **Rules are precise but brittle.** When a rule fires it is right 96% of the time. But 9 of the 60 questions match no pattern at all, for example "Which driver *triumphed* at...", "Give me a *profile* of Alain Prost" and "Who drove *alongside*...".
- **Embeddings generalise better** to new wording, but they confuse out of scope with in-scope questions that name an F1 entity. Out-of-scope recall is only 33%: "How much did Aston Martin spend in 2023?" looks like a constructor question.

**Deployed classifier.** The hybrid keeps the precision of the rules and uses embeddings only when no rule fires. Its remaining errors on the test set are:

1. "How many *tyre* stops ..." is refused, because the tyre keyword is out of scope in our design.
2. "Which country does Hulkenberg *represent*" goes to `race_facts`, because "which country" is a circuit cue.
3. "Which teams use Honda engines today?" gets "rephrase" instead of a refusal.
4. "How much did Aston Martin spend in 2023?" is answered as constructor performance.

Failure 4 is the most serious, because an answer with a trace is given where a refusal is required. After the self-review we added out-of-scope rules for spending, laps led / overtakes and seasons after 2024 (Section 9, item 12). With them the hybrid scores 95.0% on the same test set (`eval/results/intent_summary.json`). Because that rule was written after we had seen failure 4, we keep **93.3%** as the honest held-out figure; the numbers before the change are kept in `eval/results/intent_before_rule_update/`.

# 4. LLM layer and model comparison

**Prompt** (`f1rag/llm.py`). The prompt has the three parts the brief asks for:

- **Persona:** "Pit Wall", the data analyst of a team's strategy desk. It uses only the statistics retrieved from the knowledge graph, never guesses and never uses outside knowledge.
- **Context:** the question, the detected intent, the extracted entities, the template id, a **scope line** taken from the template (what the figures cover or exclude, e.g. "race points only, no sprint points"), and the retrieved rows as JSON.
- **Task:** six rules. Use only the rows. Quote numbers exactly. Add no count, name or season that is not there. Say clearly when the rows do not answer (part of) the question. State the scope in one clause. Answer in 1-3 conversational sentences.

The **few-shot** variant adds three worked examples. One of them answers half a question and declines the other half ("laps led" is not in the data). The answers keep follow-ups conversational because the cache supplies the entities, and the trace shows the merged slots.

**Models.** Eight models from four families and a range of sizes, all on free tiers:

| Model | Family | Size | Provider |
|---|---|---|---|
| Gemini 3 Flash | Gemini (proprietary) | large | Google AI Studio |
| Gemini 3.1 Flash-Lite | Gemini (proprietary) | small | Google AI Studio |
| Gemini 3.5 Flash-Lite | Gemini (proprietary) | small | Google AI Studio |
| Gemma 4 31B | Gemma (open weights) | 31B dense | Google AI Studio |
| Gemma 4 26B-A4B | Gemma (open weights) | 26B MoE, ~4B active | Google AI Studio |
| GPT-OSS 120B | OpenAI gpt-oss (open weights) | 117B MoE, ~5B active | Groq |
| GPT-OSS 20B | OpenAI gpt-oss (open weights) | 21B MoE, ~3.6B active | Groq |
| Qwen 3.8 27B | Qwen (open weights) | 27B dense | Groq |

Hidden reasoning is kept as small as each model allows, so that latency and tokens compare like with like:

- Gemini: `thinking_budget=0`.
- Gemma: `thinking_level='minimal'`.
- GPT-OSS: `reasoning_effort='low'`. Its output token count includes these reasoning tokens.
- Qwen: reasoning off. Temperature is 0. Every model gets the **same prompt and the same retrieved rows**. In the chat the user picks any two of them (by default Gemini 3.5 Flash-Lite and GPT-OSS 120B), and both answers appear side by side, each labelled with its model id.

**Failure handling.** If the key is missing or a call still fails after the retries (503 / 429), that column shows only "API connection error", followed by a direct reading of the rows (`fallback_answer`). The user still sees the facts.

## 4.1 Model comparison

**Set-up.** `eval/eval_qa.py` runs the 50 turns of `eval/qa_testset.json` (40 sessions, including follow-ups, ambiguous names, out-of-scope and empty-result turns) through the full pipeline. The 37 turns that reach the language model are sent to all 8 models, zero-shot and few-shot, with the same rows. 8 extra *refusal probes* check that a model asked about something outside the rows says it has no data. The gold answer of each item is the result of its template at evaluation time, so the test never goes stale.

**Metrics** (`eval/eval_common.py`):

- **Correctness**: every key fact of the gold rows (names and numbers that answer the question) appears in the answer. *End to end* counts an API failure as wrong. *Answered* leaves the failures out.
- **Faithfulness**: every number and name in the answer appears in the rows or the question.
- **Refusal**: the share of the refusal probes where the model says it has no data instead of inventing.
- **Latency, input and output tokens**, from the API responses. Latency is the time of the successful attempt only; waiting before a retry is not counted (in the app one turn logged 1.2 s but took 31.6 s because of a 429 retry).

| Model | Shot | Correct, end to end | Correct, answered | Faithful | Refusal | Latency (s) | Input tokens | Output tokens | API errors |
|---|---|---|---|---|---|---|---|---|---|
| Gemini 3 Flash | few | 56.8 | 100 (n=21) | 100 | n/a | 1.09 | 1,095 | 76 | 24 |
| Gemini 3 Flash | zero | 54.1 | 95.2 (n=21) | 100 | n/a | 1.08 | 522 | 76 | 24 |
| Gemini 3.1 Flash-Lite | few | 97.3 | 97.3 | 100 | 100 | 3.19 | 1,096 | 60 | 0 |
| Gemini 3.1 Flash-Lite | zero | 94.6 | 94.6 | 100 | 100 | 3.46 | 517 | 53 | 0 |
| Gemini 3.5 Flash-Lite | few | **100** | **100** | 100 | 100 | 1.19 | 1,096 | 72 | 0 |
| Gemini 3.5 Flash-Lite | zero | 94.6 | 94.6 | 100 | 100 | 1.47 | 517 | 68 | 0 |
| Gemma 4 26B-A4B | few | 97.3 | 97.3 | 100 | 100 | 1.82 | 1,096 | 56 | 0 |
| Gemma 4 26B-A4B | zero | **100** | **100** | 100 | 100 | 1.67 | 517 | 51 | 0 |
| Gemma 4 31B | few | 94.6 | 94.6 | 100 | 100 | 41.98 | 1,096 | 56 | 0 |
| Gemma 4 31B | zero | 97.3 | 100 | 100 | 100 | 40.84 | 518 | 46 | 1 |
| GPT-OSS 120B | few | 89.2 | 89.2 | 97.3* | 100 | 0.86 | 1,079 | 104 | 0 |
| GPT-OSS 120B | zero | 97.3 | 97.3 | 97.3* | 100 | 0.86 | 546 | 108 | 0 |
| GPT-OSS 20B | few | 97.3 | 97.3 | 100 | 100 | **0.77** | 1,079 | 93 | 0 |
| GPT-OSS 20B | zero | 97.3 | 97.3 | 97.3* | 100 | **0.66** | 546 | 90 | 0 |
| Qwen 3.8 27B | few | 97.3 | 97.3 | 100 | 100 | 0.83 | 1,105 | 56 | 0 |
| Qwen 3.8 27B | zero | 97.3 | 97.3 | 100 | 100 | 0.78 | 525 | 48 | 0 |

\* The three faithfulness failures are false alarms of the number check, found by reading the answers: GPT-OSS 120B writes "1 334 points" with a thin space as thousands separator (the rows say 1334.0), and GPT-OSS 20B's "Formula 1" was read as the number 1. No answer in the whole run contains an invented figure.

API errors include the 16 calls per setting for the refusal probes, so Gemini 3 Flash has no refusal score. Its daily free-tier quota ran out during every full run; its 21 answered items per setting are still reported.

![Correctness, faithfulness and latency per model (end to end, few-shot vs zero-shot).](figures/model_comparison.png)

**Findings.**

- **Every model is faithful when it is grounded this way.** The rows, the scope note and the "use only these numbers" rule leave little room to invent, and every refusal probe was refused by every model that answered.
- **Accuracy is high and close between models**: 13 of the 16 settings are at 94.6% or more. Almost all wrong answers come from three items (Section 7), not from one weak model.
- **Speed differs much more than quality.** On Groq the open-weight models answer in under 0.9 s. Gemma 4 31B on the free tier takes 41 s per answer. GPT-OSS writes the longest answers because its output tokens include its (low-effort) reasoning.
- **Chosen pair.** The app's default pair is **Gemini 3.5 Flash-Lite and GPT-OSS 120B**. Both reach 100% with the v2 prompt (Section 8), neither had an API error in our runs, and they come from two providers, so one quota or outage never blanks both columns. We first planned Gemini 3 Flash, but its free-tier daily quota ran out in every full run, so it is kept as a selectable model only.

## 4.2 Zero-shot vs few-shot

| (answered items, all 8 models) | Correct | Input tokens | Output tokens |
|---|---|---|---|
| Zero-shot | 97.1% (279) | 526 | 67 |
| Few-shot | 96.4% (280) | 1,093 | 71 |

![Correctness zero-shot vs few-shot per model.](figures/zero_vs_few.png)

The few-shot examples **double the input tokens** and do not raise accuracy on average. They help the two Flash-Lite models (+2.7 and +5.4 points: they learn to state every figure, including zeros) and hurt GPT-OSS 120B (-8.1 points). With the v1 prompt, GPT-OSS 120B replied that it had not received a specific question three times (Q15, Q30, Q38): after three worked examples it did not see which question was the real one. Section 8 fixes this.

# 5. Podium prediction explainer

**Input design (manual mode).**

- Every one of the 12 Milestone 1 features has a typed input with a label, unit, help text and limits.
- The valid range comes from the 2003-2024 data the model was trained and tested on:

| Feature | Input | Valid range (justification) |
|---|---|---|
| Starting grid position | integer | 1-24 (largest field since 2003 had 24 cars). Pit-lane start = last slot + checkbox |
| Pit-lane start | checkbox | 0/1 |
| Qualifying gap to pole | number, % | 0-46 (largest gap since 2003 was 45.6 %, wet sessions). The model clips at 12.46 % as in Milestone 1 |
| Grid minus qualifying position | integer | -8 to +23 (observed penalties and promotions) |
| Driver podium / finish share, last 5 starts | number 0-1, step 0.2 | 0-1 (share of 5) |
| Earlier career starts | integer | 0-450 (most in the data: 401) |
| Team podium share, last 5 races | number 0-1 | 0-1 |
| Team mechanical-failure share, last 10 races | number 0-1 | 0-1 |
| Driver / team championship position before the race | integer | 1-27 / 1-12 (observed). Can be left empty only in round 1 ("no standings yet") |
| Home race | checkbox | 0/1 |

- A missing value, a value outside its range, or a fraction where a whole number is needed is refused with one message per field. **No probability is returned.**

**Input from chat.**

- The message is classified as `podium_prediction`. The driver, race and season are resolved with the same entity extractor.
- Pre-race values in the text are parsed: "starting 3rd", "from pole", "from the pit lane", "0.3% off pole", "his home race", "2nd in the championship".
- Values come from three sources, and each field is labelled with its source:
  - **typed** in the message;
  - **pre-race data**: the driver's row for that race in the feature table, computed from the Milestone 1 CSVs with the Milestone 1 leakage rules;
  - **default** (the training median).
- Every value the user did not supply (pre-race data or default) is shown in **gray**. A value typed in the chat or edited in the form is shown in black.
- If the driver did not start that race, his form features are computed from his and his team's results dated strictly before the race.
- When the typed grid replaces the real one, `grid_minus_quali` is reset to 0.

**Prediction.** The saved bundle is loaded. The row is preprocessed exactly as in Milestone 1: the gap is clipped at the training cap and missing values are filled with the training medians. The Random Forest returns P(podium), and the class uses the Milestone 1 F1-optimal threshold of **0.80**. After the prediction, the app reads the **actual finish** from the graph (`actual_result`). It is labelled as not used by the model.

**Local explanation, live.**

- `shap.TreeExplainer(model)` on the scored row, class "podium" (the Milestone 1 setup). It is shown as a waterfall of contributions in percentage points from the base value of 0.500.
- `LimeTabularExplainer(X_train_filled, discretize_continuous=True, random_state=42)` with 8 features (the Milestone 1 setup). It is shown as bars.

**Explanation prompt.** It receives:

- the feature values with their plain meaning;
- the strongest positive and negative SHAP contributions, in percentage points;
- the Milestone 1 **global SHAP** top 5 (mean |SHAP| on the 2022-24 test seasons): grid_pos 0.141, quali_gap_pct 0.083, con_podium_5 0.077, drv_podium_5 0.054, drv_rank_before 0.045;
- **pre-race graph facts** from three templates (the driver's results earlier that season, his record at the circuit, the team's last 10 races), all with `race.date < date($before_date)`.

Its rules: start with the probability and the class; say what pushed the estimate up and down, and by roughly how many points; never present a contribution as a cause ("the model relies on" / "pushed the estimate up"); invent nothing; do not mention the actual result.

Example, Lando Norris at the 2024 Miami Grand Prix, from the data: P = 0.723, which is **below** the threshold, so the prediction is *not podium*. The largest positive contributions were the qualifying gap (+7.2 pp), the team's recent podium share (+5.1 pp) and the driver's recent podiums (+4.9 pp). LIME's top three were grid ≤ 6, gap ≤ 0.88 % and driver podium share > 0.2. Norris actually won that race. This is a clear example of why the explanation says what the model *relies on*, not what *caused* a result.

## 5.1 Explanation evaluation

**Test cases.** `eval/eval_explanations.py` scores 7 real races from the 2022-24 test seasons. They were chosen to cover both classes, the threshold border and a wrong prediction:

| Case | Driver, race | P(podium) | Predicted | Actual finish | Why chosen | SHAP top 3 | LIME top 3 | Overlap |
|---|---|---|---|---|---|---|---|---|
| E1 | Verstappen, Monaco 2023 | 0.978 | podium | 1 | highest probability, pole | grid, gap, team podiums | grid, gap, team podiums | 3 |
| E2 | Leclerc, Spain 2022 | 0.977 | podium | 20 (retired) | false positive | grid, gap, team podiums | grid, gap, team podiums | 3 |
| E3 | Leclerc, Monaco 2024 | 0.957 | podium | 1 | home race, pole | grid, gap, team podiums | grid, gap, team podiums | 3 |
| E4 | Norris, Miami 2024 | 0.723 | not podium | 1 | just below the 0.80 threshold | gap, team podiums, driver podiums | grid, gap, driver podiums | 2 |
| E5 | Alonso, Bahrain 2023 | 0.289 | not podium | 3 | low probability, podium from P5 | team podiums, driver podiums, driver rank | grid, gap, driver podiums | 1 |
| E6 | Russell, Australia 2022 | 0.473 | not podium | 3 | false negative, finished 3rd | gap, driver podiums, team podiums | grid, team podiums, driver podiums | 2 |
| E7 | Hülkenberg, Saudi Arabia 2022 | 0.025 | not podium | 12 | very low probability, back of the grid | grid, gap, team podiums | team podiums, driver podiums, gap | 2 |

SHAP and LIME share on average **2.29 of their top 3 features**, and every shared feature has the same sign in both. They disagree most on E5: SHAP puts the weight on Aston Martin's and Alonso's empty podium record in the previous five races, while LIME's local linear fit ranks the grid slot and the gap first. Both views are shown side by side in the app for this reason.

**Fidelity metric.** For each explanation the script checks five things automatically, each 0 or 1, and fidelity is their mean:

1. `prob_ok`: the probability is stated and matches the model (to 0.5 points).
2. `class_ok`: the predicted class is stated correctly ("podium" or "not podium").
3. `features_ok`: the two largest positive and two largest negative SHAP features are mentioned, each with the right direction (share of the four).
4. `no_causal`: no asserted causal wording ("caused", "leads to", "because of", "results in", "guarantees", ...). A negated disclaimer such as "these are signals the model relies on, not causes of the result" is not counted.
5. `no_leak`: the actual result is not mentioned ("actually won", "went on to", "ended up", ...).

Results. Six calls were lost to daily quota or 503 errors (Gemini 3 Flash 4, Gemma 4 31B 2); they are left out of the means:

| Model | Shot | Fidelity | Prob. | Class | Features | No causal | No leak | Latency (s) | Output tokens |
|---|---|---|---|---|---|---|---|---|---|
| Gemini 3 Flash (n=5) | few | 97.7 | 100 | 100 | 88.3 | 100 | 100 | 2.1 | 183 |
| Gemini 3 Flash (n=5) | zero | 93.7 | 100 | 100 | 88.3 | 80.0 | 100 | 1.7 | 195 |
| Gemini 3.1 Flash-Lite | few | 99.3 | 100 | 100 | 96.4 | 100 | 100 | 2.2 | 170 |
| Gemini 3.1 Flash-Lite | zero | 98.3 | 100 | 100 | 91.7 | 100 | 100 | 4.4 | 158 |
| Gemini 3.5 Flash-Lite | few | 98.6 | 100 | 100 | 92.9 | 100 | 100 | 6.9 | 155 |
| Gemini 3.5 Flash-Lite | zero | 97.9 | 100 | 100 | 89.3 | 100 | 100 | 8.3 | 183 |
| Gemma 4 26B-A4B | few | **100** | 100 | 100 | 100 | 100 | 100 | 3.0 | 122 |
| Gemma 4 26B-A4B | zero | **100** | 100 | 100 | 100 | 100 | 100 | 3.7 | 146 |
| Gemma 4 31B (few n=5) | few | 99.0 | 100 | 100 | 95.0 | 100 | 100 | 40.1 | 119 |
| Gemma 4 31B | zero | 97.1 | 100 | 100 | 100 | 85.7 | 100 | 42.7 | 159 |
| GPT-OSS 120B | few | 98.3 | 100 | 100 | 91.7 | 100 | 100 | 1.1 | 199 |
| GPT-OSS 120B | zero | 98.1 | 100 | 100 | 90.5 | 100 | 100 | 1.3 | 310 |
| GPT-OSS 20B | few | 90.5 | 100 | 100 | 95.2 | 57.1 | 100 | 0.9 | 194 |
| GPT-OSS 20B | zero | 96.4 | 100 | 100 | 96.4 | 85.7 | 100 | 0.9 | 170 |
| Qwen 3.8 27B | few | 99.3 | 100 | 100 | 96.4 | 100 | 100 | 1.1 | 160 |
| Qwen 3.8 27B | zero | 97.6 | 100 | 100 | 88.1 | 100 | 100 | 1.2 | 164 |

![Explanation fidelity by model, zero-shot vs few-shot](figures/explanation_fidelity.png)

**What we learned.**

- Every model states the probability and the class correctly. The differences are in naming all four main features and in causal wording.
- Gemma 4 26B-A4B is the only model with a perfect score in both settings. GPT-OSS 20B is the weakest: it writes "pulled the probability down because of his qualifying gap" in 3 of 7 few-shot answers. That sentence describes the model, not the race, but it uses the wording we ban, so it is counted.
- The few-shot example helps most models a little (mean 97.8 vs 97.5). It does not help GPT-OSS 20B, which copies the example's structure but not its careful wording.
- None of the explanations mentions the actual result, although it is visible in the app next to the prediction. It is not in the prompt.

**Two corrections to our own metric** (both re-scored from the saved answers, with no new API calls):

1. The first `no_causal` check counted *any* causal word, including the disclaimer the few-shot example teaches ("not causes of the result"). It gave few-shot answers only **30.8%**, against **94.2%** after negated phrases were excluded. The zero-shot score did not change (94.4%). We report the corrected number, and both columns are in `explanation_results.csv` (`no_causal_strict`, `no_causal`).
2. The first `class_ok` and `no_leak` patterns missed "predicts **podium**" (Markdown bold), "will finish on the podium, well above the 80% threshold", and flagged "not what will *actually* happen on track" as a leak. After a manual read of every failing answer, the patterns were widened. 5 class errors and 4 leak errors were false alarms.

The regex check is a lower bound for causal language. For example, "primarily because Verstappen secured pole position" (Gemini 3 Flash, E1) is not caught, because a bare "because" is too common to ban. This is why the qualitative sheet (Section 6) also has a causal flag that the raters fill in by hand.

# 6. Qualitative sheet

`eval/qualitative_sheet.py` prints 40 questions, 4 per intent for all ten intents: QA answers, prediction explanations and the out-of-scope refusals. It writes `eval/results/qualitative_sheet.xlsx` with the answer of **every compared model** to each question. The columns are a 1-5 fluency score for each of two raters and a causal-language flag for each rater. A second sheet holds the rubric:

- **5:** natural and fluent
- **4:** minor awkwardness
- **3:** understandable but stiff or repetitive
- **2:** hard to read
- **1:** broken

The causal flag is 1 if the answer presents a feature, statistic or result as the cause of an outcome. The script leaves the rater columns empty, and they are filled in afterwards. Who rated is stated under "Rater results" below.

**What the sheet contains.** 40 items × 8 models = **320 rows** (`eval/results/qualitative_sheet.xlsx`, also as `.csv`):

| Intent | Items |
|---|---|
| driver_performance | Q01, Q02, Q03, Q06 |
| constructor_performance | Q07, Q08, Q09, Q10 |
| head_to_head | Q12, Q13r, Q14, Q15 |
| race_facts | Q17, Q18, Q19, Q20 |
| qualifying_grid | Q04, Q23, Q24, Q25 |
| pit_stops | Q27, Q28, Q29, Q30 |
| season_history | Q33, Q34, Q35, Q36 |
| driver_profile | Q37, Q38, Q39, Q40 |
| podium_prediction | E1, E4, E5, E7 (podium, borderline, low, very low) |
| out_of_scope | Q45, Q46, Q47, Q48 |

- QA answers are the few-shot (v1 prompt) answers from the QA evaluation. For a follow-up question, the earlier turn is shown in brackets so a rater can follow it.
- Q13r is "Hamilton vs Rosberg head to head" run again after the fix in Section 9, item 11. In the first run it stopped at a clarifying question, so there was no answer to rate.
- For out-of-scope items no model is called. Every row shows the same fixed refusal, and the Instructions sheet tells the raters so.
- 19 rows have no answer because of the free-tier limits (Gemini 3 Flash 16, Gemma 4 31B 3). They are kept and marked "API connection error", so the gap is visible.

The workbook has three sheets: **Ratings** (the 320 rows, with the four rater columns highlighted and limited to 1-5 and 0/1), **Instructions** (the rubric above) and **Summary** (formulas that give each model's mean fluency per rater, the mean of both raters, and the share of answers flagged as causal). The Summary fills itself in once the raters have scored the sheet.

**Rater results.** These ratings were **not** made by people. Rater 1 is an LLM judge (Claude Opus 5.5) that read every answer and applied the rubric above. Rater 2 is an automatic rule-based scorer: it starts fluency at 5 and takes off 1 point each for a leftover "SCOPE:" label, markdown, raw feature names (e.g. `grid_pos`), a chatty greeting, or an answer over 900 characters, and it sets the causal flag with the `CAUSAL_RE` check from `eval/eval_common.py`. The 19 rows with an API error in this run are not rated (301 of 320 rows rated). The means below come from the Summary sheet.

| Model | Rated rows | Fluency, rater 1 (LLM judge) | Fluency, rater 2 (rule-based) | Mean fluency | Causal flags, rater 1 | Causal flags, rater 2 |
|---|---|---|---|---|---|---|
| Gemini 3 Flash | 24 | 5.00 | 4.96 | 4.98 | 0 (0.0%) | 2 (8.3%) |
| Gemini 3.1 Flash-Lite | 40 | 4.97 | 5.00 | 4.99 | 0 (0.0%) | 2 (5.0%) |
| Gemini 3.5 Flash-Lite | 40 | 4.92 | 4.97 | 4.95 | 0 (0.0%) | 2 (5.0%) |
| Gemma 4 31B | 37 | 5.00 | 5.00 | 5.00 | 0 (0.0%) | 2 (5.4%) |
| Gemma 4 26B-A4B | 40 | 4.95 | 5.00 | 4.97 | 0 (0.0%) | 2 (5.0%) |
| GPT-OSS 120B (Groq) | 40 | 4.55 | 4.55 | 4.55 | 0 (0.0%) | 2 (5.0%) |
| GPT-OSS 20B (Groq) | 40 | 4.10 | 4.12 | 4.11 | 0 (0.0%) | 3 (7.5%) |
| Qwen 3.8 27B (Groq) | 40 | 4.95 | 5.00 | 4.97 | 0 (0.0%) | 1 (2.5%) |
| **All models** | 301 | 4.79 | 4.82 | 4.81 | 0 (0.0%) | 16 (5.3%) |

The two raters agree closely on fluency. GPT-OSS 20B scores lowest because it keeps a literal "SCOPE:" label and uses raw feature names such as `grid_pos` in explanations. GPT-OSS 120B loses points for three non-answers ("I didn't receive a specific question") on bare follow-up phrasings, the problem prompt v2 fixed (Section 9). Gemini 3.5 Flash-Lite once opened with "Hey there!". The rule-based causal flags (16) are all false positives: 14 come from the data field "top retirement causes" in the reliability answers, and 2 come from GPT-OSS 20B saying the *estimate* moved "because of" a feature. The LLM judge found no answer that presents a feature as the cause of the race result. The explanations say how the model's estimate moved, and most add that these are signals, not causes.

# 7. Error analysis by stage

Each wrong or missing answer is assigned to the **first stage that failed**, using the trace logged for every turn (`eval/results/qa_pipeline_stages.csv`, `error_analysis.csv`). The intent stage is also measured on the 60 held-out intent questions.

| Stage | What is checked | Failures | Examples |
|---|---|---|---|
| Intent | label vs gold | QA set 0 / 50; held-out intent set 4 / 60 | "How many tyre stops ..." refused; "Which country does Hulkenberg represent" → race_facts (Section 3) |
| Entity extraction | resolved ids vs gold | 0 / 50 (1 / 50 in the first run) | "Hamilton vs Rosberg" asked "which Rosberg?" (fixed, Section 9 item 11) |
| Retrieval (template, rows, empty check) | template and rows vs gold | 0 / 50 | every empty-result turn (4/4) and clarification turn (3/3) was detected |
| Generation | key facts in the answer, no invented figure | 18 wrong of 559 answered (3.2%) | see below |
| API | the call returned an answer | 49 of 720 calls (Gemini 3 Flash 48, Gemma 4 31B 1) | daily quota 429, 503 "high demand" |

The QA test set is passed without error up to the generation stage, so the remaining errors are almost all in the language model's reading of correct rows:

1. **A ranking read from the wrong column (7 of 18).** Q29 "Which team had the quickest pit stops in 2021?": the rows are sorted by each team's *average* stop time, so Red Bull is first, but the rows also show each team's single fastest stop, and 7 answers named Alfa Romeo, which had the fastest single stop (14.9 s). The question is admittedly open to both readings; the template and the gold use the average.
2. **A zero left out (6 of 18).** Q02 "What about Max Verstappen?" (after "How many wins did Lewis Hamilton have at Silverstone before 2020?"): Verstappen had 0 wins there. The answers gave his podiums and points but never said "0 wins", which is the fact that was asked.
3. **One side of a comparison left out (3 of 18).** Q15 "Hamilton vs Alonso in 2015": Hamilton was ahead 16 times and Alonso 2 times. Some answers gave only the 16.
4. **No answer at all (2 of 18, plus one of the Q15 cases).** GPT-OSS 120B few-shot replied that it had not received a question (Q15, Q30, Q38).

No error was caused by an invented figure. The three faithfulness flags in Section 4.1 are scorer false alarms. One real invented figure appeared only with the v2 prompt (Section 8).

The weakest metric is therefore **generation correctness**: the model has the right rows but does not state the figure that answers the question. Section 8 targets exactly that.

# 8. Before and after

**Zero-shot vs few-shot** is compared in Section 4.2: few-shot doubles the input tokens and gives no average gain (97.1% vs 96.4% on answered items).

**Improvement on the weakest metric.** The weakest metric was generation correctness (Section 7), so we wrote prompt **v2** (`grounded_prompt(..., variant='v2')`) with one change per error type:

| Error type (Section 7) | v2 change |
|---|---|
| A zero or one side of a comparison left out | Rule 8: "State every figure that directly answers the question, including zero counts (write 0) and both drivers' or teams' numbers in a comparison." |
| A ranking read from the wrong column | Rule 9: "When the rows are a ranking, they are already sorted by the ranking the question asks for: the first row is the answer; name it first." |
| "I didn't receive a question" after the worked examples | The question is repeated at the very end: "Question to answer now (not one of the examples): ...". |
| (guard) | Rule 7: check every number and name against the rows before writing. |

We ran v1 and v2 few-shot on the same 37 items for the 7 models with quota left (Gemini 3 Flash was out of quota), so only the prompt differs (`eval/eval_qa.py --after v2`, results in `eval/results/qa_results_v2.csv` and `before_after.json`).

| Model | v1 correct | v2 correct | v1 → v2 input tokens |
|---|---|---|---|
| Gemini 3.1 Flash-Lite | 97.3 | 97.3 | 1,096 → 1,238 |
| Gemini 3.5 Flash-Lite | 100 | 100 | 1,096 → 1,238 |
| Gemma 4 26B-A4B | 97.3 | **100** | 1,096 → 1,238 |
| Gemma 4 31B | 94.6 | **100** (n=36) | 1,096 → 1,240 |
| GPT-OSS 120B | 89.2 | **100** | 1,079 → 1,217 |
| GPT-OSS 20B | 97.3 | 94.6 | 1,079 → 1,217 |
| Qwen 3.8 27B | 97.3 | **100** | 1,105 → 1,248 |
| **All answered items** | **96.1% (249 / 259)** | **98.8% (255 / 258)** | +13% |

![Before and after: correctness per model with prompt v1 and v2 (few-shot).](figures/before_after.png)

**Result.**

- Wrong answers fell from **10 to 3**. All Q02 zero-count errors and all three "no question" replies are gone, and Q29 went from 4 wrong answers to 2.
- GPT-OSS 120B gained the most (89.2 → 100). GPT-OSS 20B lost one item: with v2 it gave only Hamilton's 16 in Q15, which it had answered fully with v1.
- Refusal stayed at 100% for every model, and latency did not change. The cost is about 140 more input tokens per call (+13%).
- **One new invented figure** appeared with v2: Gemini 3.5 Flash-Lite wrote "28.0 shared races" for Vettel and Leclerc in 2019, where the rows say 21. Its key facts were right, so it still counts as correct, but faithfulness for that model dropped from 100% to 97.3%. Rule 7 does not fully stop a model from inventing.

Because v2 is better on 4 models, equal on 2 and worse by one item on 1, the app now uses **v2 by default**. The user can switch back to v1 in the sidebar to show the difference live.

# 9. Improvements made during the work

Each item below is an issue we hit during development and the step that fixed it. Where we measured the effect, the before and after numbers are given.

1. **Surnames that are also team names and common words.** The first extractor read "Williams" in "How reliable was Williams" as the driver Jonathan Williams. It read "driver" as Paddy Driver, and "George" as the Prince George circuit.
   - Fix: full names are matched first. A one-word mention that is both a surname and a curated team alias becomes a team. Surnames that are everyday words count only when capitalised (`COMMON_WORDS`).
2. **Ambiguous names were guessed.** "Schumacher" silently became Michael.
   - Fix: the candidates are first narrowed by the season. The 10x-starts dominance rule applies, with the assumption shown to the user. Otherwise the assistant asks a clarifying question, and the reply ("Michael", "2") re-runs the original question with the chosen driver.
   - A bug found while testing: "Max" matched both Verstappens, because the shared surname was counted as a matching word. It was fixed by ignoring name words shared by all candidates.
3. **Follow-ups captured new questions.** "Which nation is Losail in?" asked straight after a head-to-head was treated as a follow-up, because it was short and no rule fired. "Name **the driver** with the most victories at Hockenheim" also inherited the previous drivers.
   - Fix: a short fragment counts as a follow-up only if it has no question word. Only *he / his / him* (not "the driver") refer to the cached driver.
4. **Gemma 4 returned empty answers.** Its hidden reasoning used up the whole output budget, so the app showed "API connection error" for every Gemma answer. Gemma rejects `thinking_budget`.
   - Fix: we found that it accepts `thinking_level='minimal'`. After that, Gemma answers normally and its token counts are comparable.
5. **Rule-based intent was brittle on new wording.** 15% of held-out questions matched no rule.
   - Fix: we deployed the hybrid, which uses embeddings when no rule fires. Held-out accuracy went from 81.7% to 93.3%.
6. **Questions we could not route.** "Which driver had the slowest stops" was answered with the *fastest* stops. "How old is Alonso" made the language model compute an age, which breaks the "quote numbers exactly" rule.
   - Fix: we added a `race_slowest_pitstops` template and an `age_today` column computed in Cypher (`duration.between(date(d.dob), date())`).
7. **Subgraph display only worked for race-level templates.** Fix: we wrote a subgraph query for every QA template. Each one returns a small sample of the paths the answer was computed from: for example the driver's best results at the circuit, the team's retirements and their status, or the winning results of the season leaders.

8. **Free-tier quotas stopped the comparison.** Gemini 3 Flash and Gemma 4 31B hit their *daily* request limits halfway through the first full evaluation, and Gemma often answered 503 "high demand".
   - Fix: we added a second provider, Groq, with three open-weight models (GPT-OSS 120B, GPT-OSS 20B, Qwen 3.8 27B) behind the same `LLMClient.generate()` interface. Every call is retried with back-off and stored in an answer cache keyed by model and prompt, so a rerun only pays for prompts that changed. The evaluation marks a model as exhausted after a daily-quota error instead of waiting on it. Gemini 3 Flash is still reported, with its number of lost calls.
9. **The refusal check under-counted.** The first scorer looked for "I can't" with a straight apostrophe, while several models write a curly one ("I can’t"). Correct refusals were scored as failures.
   - Fix: quotes are normalised before matching. After re-scoring the saved answers, every model refuses 100% of the out-of-scope probes.
10. **Our explanation metrics had false alarms.** The causal-language check counted the disclaimer the prompt asks for ("not causes of the result"), and the class check missed Markdown bold. Section 5.1 gives the numbers before and after. We read every failing answer by hand before changing a pattern, so the fixes remove false alarms only.
11. **"Hamilton vs Rosberg" asked which Rosberg.** Keke and Nico Rosberg both match the surname, and the 10x-starts rule does not separate them, so the assistant asked a clarifying question although the other driver in the question makes the answer obvious.
   - Fix: before asking, `_narrow_by_other_driver` keeps only the candidates whose career (first to last race) overlaps the other named driver's. "Hamilton vs Rosberg" now resolves to Nico, and "Verstappen vs Ricciardo" to Max, each with the assumption shown to the user. Real ambiguity ("How many wins does Schumacher have?") still gets the question.
12. **In-scope-looking questions about data the graph does not hold** ("How many laps did Hamilton lead in 2020?", "How much did Aston Martin spend?", "Who won the 2025 Australian GP?") were routed to a template and answered with a trace, where the brief asks for a refusal.
   - Fix: three out-of-scope rules (spending and sponsors; laps led, overtakes and single laps; any year after 2024). They also refuse a follow-up such as "And in 2025?". All 50 QA test turns still reach the expected stage.
13. **Answers that skipped a figure or misread a ranking** were the largest group of wrong answers (Section 7). The improvement for this weakest metric is the v2 prompt, measured in Section 8.

# 10. Remaining limitations

- **Coverage of the graph.** The graph holds race results only. Sprints, lap times, tyres, weather, penalties and money are refused. Pit-stop data start in 2011 and qualifying times in 1994. "Starts from pole" counts grid slot 1, which differs from pole position when there are penalties.
- **Team identity.** Constructors are separate nodes per entrant name. Alpha Tauri and RB F1 Team, for example, count as different teams, so "team changes" lists Ricciardo as moving between them, and team statistics stop at a rename. Fixing this needs a constructor-lineage mapping, which would be an addition to the schema and so is outside this milestone.
- **Intent coverage.** The rules and examples cover common phrasings. Unusual wording that fires no rule and scores low on embeddings gets "please rephrase". Out-of-scope questions that name an F1 team ("How much did Aston Martin spend?") can still be routed into scope, and the model then has to decline from the rows.
- **Entity coverage.** Grand Prix names need the official name or its country adjective. "Abu Dhabi" works, but nicknames like "Silverstone GP" fall back to the circuit. A Grand Prix name without a season cannot pick one of the several circuits that hosted it.
- **One question at a time.** Each turn runs one template. Compound questions ("wins and poles of X and Y") are only partly answered, and the model is told to say which part is missing.
- **Free-tier models.** Gemini and Gemma on the free tier are sometimes overloaded (503). The retries add latency, and under heavy load the user sees the fallback reading instead of a written answer. Evaluation numbers come from a single run at temperature 0.
- **The prediction model** is the Milestone 1 Random Forest. Its threshold of 0.80 is strict: many top-3 grid starts with probabilities of 0.6-0.8 are predicted "not podium". Defaults (training medians) for missing pre-race values are a crude guess.
- **Automatic metrics** for correctness and faithfulness match numbers and names in the text. Paraphrases ("six" for 6) and rounding are partly handled, but some correct answers can be marked wrong. The qualitative sheet is the human check.
- **Tiny contributions in explanations.** The explanation prompt lists SHAP contributions down to 0.05 percentage points, so a model sometimes writes "pushed the estimate down by about 0 points". A cut-off near 0.5 pp would avoid this. We did not change it after the evaluation, so that the measured explanations match the app.
- **Fragment follow-ups.** A bare follow-up such as "2021?" reaches the language model as it was typed, together with the resolved entities. With the v1 prompt GPT-OSS 120B sometimes did not recognise it as a question; v2 repeats it as "Question to answer now", which removed these failures in our test, but the previous question is not rewritten into a full one.
- **Ratings by an LLM judge and a rule-based scorer.** The qualitative sheet was scored by an LLM judge and an automatic scorer, not by two people, so the fluency means are not human judgements.

# Appendix: the application

![Chat: one question, two models side by side, each labelled with its model id. The note above the answers shows the entity assumption ("Hamilton" taken as Lewis Hamilton, with the other candidate named).](figures/app_chat_answer.png)

![Retrieval trace of "Who won the 2019 German Grand Prix?": intent and method, extracted entities, template and scope, the parameterised Cypher and its parameters, the retrieved rows, the subgraph drawing with its node and relationship tables, the subgraph query and the timings.](figures/app_trace.png)

![Conversation features: a follow-up ("What about Verstappen?") that keeps the circuit and years from memory, the "which Verstappen?" clarification and its reply, and an out-of-scope question refused with no trace. In this run Gemini 3 Flash and Gemma 4 31B were over quota, so each column shows "API connection error" and a direct reading of the rows.](figures/app_followup_clarify_oos.png)

![API failure: both columns show "API connection error", followed by the facts read directly from the retrieved rows.](figures/app_chat_fallback.png)

![Prediction view: probability, class and threshold, the actual finish (labelled as not used by the model), the live SHAP waterfall and LIME bars beside the language-model explanation, and the pre-race graph facts dated before the race.](figures/app_prediction_result.png)
