# Milestone 3: Graph-RAG Formula 1 assistant

This is a Streamlit app that answers Formula 1 questions using only the Milestone 2 Neo4j knowledge graph and explains Milestone 1 podium predictions. For each chat question it:

1. classifies the question's intent,
2. extracts the entities,
3. runs a fixed, parameterised Cypher template,
4. passes the returned rows to two language models side by side.

The prediction view runs the saved Milestone 1 Random Forest on one row of pre-race features. It shows a live SHAP and LIME explanation next to an explanation written by a language model.

The full report is `report/MS3_Report.pdf` (Markdown source: `report/MS3_Report.md`). The system diagram is `report/figures/architecture.png`.

## Task allocation

Each member owns one part, as in the brief, and every member can explain the whole pipeline.

| Member | Part | Main files |
|---|---|---|
| Amr Abdelmoniem Mahmoud (58-3489) | Intent classification and entity extraction | `f1rag/classify.py`, `f1rag/intents.py`, `f1rag/entities.py`, `eval/intent_devset.csv`, `eval/intent_testset.csv`, `eval/eval_intents.py` |
| Omar Ibrahim (58-4882) | Graph retrieval, prediction and explanation | `f1rag/templates.py`, `f1rag/kg.py`, `f1rag/predict.py`, `eval/qa_testset.json`, `eval/eval_explanations.py`, error analysis |
| Omar Issa (58-6296) | LLM layer | `f1rag/llm.py`, `eval/eval_qa.py`, `eval/eval_common.py`, `eval/qualitative_sheet.py`, model comparison and before/after |
| Nadiem Ahmed (58-1169) | Session state and integration | `f1rag/pipeline.py`, `app.py`, `logs/`, follow-ups, clarification, trace and input validation |

## Repository layout

| Path | What it is |
|---|---|
| `app.py` | Streamlit app with two views: **Chat** and **Podium prediction** |
| `f1rag/config.py` | Reads settings from `config.txt` or environment variables |
| `f1rag/kg.py` | Neo4j access. Every query is parameterised. Paths are turned into nodes and edges for drawing |
| `f1rag/entities.py` | Entity extraction (drivers, teams, circuits, Grand Prix, seasons/ranges), ambiguity handling, the session entity cache and follow-up merging |
| `f1rag/intents.py` | The 10 intents, their descriptions, and the example phrasings the classifiers are built from |
| `f1rag/classify.py` | Rule-based classifier, embedding-similarity classifier (Gemini embeddings) and threshold tuning |
| `f1rag/templates.py` | 27 parameterised Cypher templates (plus a subgraph query for each template) |
| `f1rag/llm.py` | Grounded-answer prompt (persona / context / task, zero- and few-shot), explanation prompt, model client, "API connection error" fallback |
| `f1rag/pipeline.py` | One chat turn end to end: clarification, extraction, intent, follow-up, router, Cypher, empty results, LLMs, logging |
| `f1rag/predict.py` | Loads the saved model bundle. Also holds input specs and validation, prediction, live SHAP and LIME, and the chat pre-fill |
| `model/export_model.py` | Rebuilds the Milestone 1 features and model and saves `podium_model.joblib`, `feature_table.csv.gz` and `global_shap.json` (run once) |
| `data/` | The Milestone 1 CSVs, which are also the source of the Milestone 2 graph |
| `kg/` | The unchanged Milestone 2 loader (`Create_kg.py`) and its 9 CSVs, to load the graph into a local Neo4j |
| `eval/` | Test sets and evaluation scripts (intent, QA, LLM comparison, explanations, qualitative sheet) |
| `eval/results/` | Evaluation outputs: CSV and JSON results, confusion matrices, charts |
| `report/` | Report, figures, and the script that draws the architecture diagram |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -r requirements.txt
cp config.example.txt config.txt                        # then fill it in (config.txt is git-ignored)
```

`config.txt` holds the Neo4j connection, a **Google AI Studio API key** and, optionally, a **Groq API key** (both free tier). Every setting can also be given as an environment variable with the same name (`NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`, `GEMINI_API_KEY`, `GROQ_API_KEY`). The keys are never committed.

**Knowledge graph.** Use the Milestone 2 graph. Either point `NEO4J_URI` at the Aura instance, or load a local Neo4j (for example Neo4j Desktop) with the unchanged Milestone 2 loader in `kg/`: copy `kg/config.example.txt` to `kg/config.txt`, fill it in, and run `python kg/Create_kg.py` (about 20 s; 51,113 nodes and 163,510 relationships). The app only reads the graph and never writes to it.

**Saved model.** `model/podium_model.joblib` is included. To rebuild it from the CSVs, run `python model/export_model.py`. The script checks that it matches the Milestone 1 notebook: validation PR-AUC 0.719, test PR-AUC 0.684, threshold 0.80, Norris at the 2024 Miami Grand Prix = 0.723.

## Running the app

```bash
streamlit run app.py
```

- **Chat view**
  - Pick two of the eight models in the sidebar (default: Gemini 3.5 Flash-Lite and GPT-OSS 120B, the best measured pair, from two providers). You can also turn few-shot prompting on or off and clear the conversation (this also clears the entity cache).
  - Every answered question has a *How I answered* trace: intent and method, entities, follow-up merge, template, Cypher and parameters, raw rows, and a drawing of the subgraph with node and edge tables and relationship statements.
  - The entity cache is shown in the sidebar.
- **Podium prediction view**
  - A question such as *"Predict Norris at the 2024 Miami Grand Prix starting 3rd"* switches to this view with the fields pre-filled. Defaults are shown in gray.
  - You can also pick a driver and a race, or type all 12 features yourself.
  - **Predict** checks every input first. If an input is missing or out of range, the app refuses with a message and shows no probability. Otherwise it shows the probability, the class (threshold 0.80), the actual finish if the race is in the data, the SHAP waterfall and LIME bars, the language-model explanation, and the pre-race graph facts used.
- Every chat and prediction turn is logged to `logs/turns.jsonl`: message, intent, entities, cache, template, Cypher and parameters, rows, prompt, answers, model, latency, and token counts.
- If the API key is missing or a model call fails, that model's column shows **"API connection error"** and, under it, a direct reading of the retrieved rows.

## Language models

Eight models from four families, small to large, all on free tiers: five through Google AI Studio (`GEMINI_API_KEY`) and three through Groq (`GROQ_API_KEY`, optional):

| Model id | Family | Size |
|---|---|---|
| `gemini-3-flash-preview` | Gemini (proprietary) | large |
| `gemini-3.1-flash-lite` | Gemini (proprietary) | small / fast |
| `gemini-3.5-flash-lite` | Gemini (proprietary) | small / fast, newer |
| `gemma-4-31b-it` | Gemma 4 (open weights) | 31B dense |
| `gemma-4-26b-a4b-it` | Gemma 4 (open weights) | 26B mixture-of-experts, ~4B active |
| `openai/gpt-oss-120b` (Groq) | OpenAI gpt-oss (open weights) | 117B mixture-of-experts, ~5B active |
| `openai/gpt-oss-20b` (Groq) | OpenAI gpt-oss (open weights) | 21B mixture-of-experts, ~3.6B active |
| `qwen/qwen3.8-27b` (Groq) | Qwen (open weights) | 27B dense |

Hidden reasoning is kept as small as each model allows, so that latency and token counts are comparable: `thinking_budget=0` for Gemini, `thinking_level='minimal'` for Gemma, `reasoning_effort='low'` for gpt-oss (its output token count includes those reasoning tokens), and reasoning off for Qwen. The language model never writes Cypher. It only sees the rows the template returned.

## Running the evaluation

```bash
export PYTHONPATH=$PWD
python eval/eval_intents.py          # intent classifiers: accuracy and confusion matrices (held-out test set)
python eval/eval_qa.py               # QA test set: stage errors, model comparison, zero vs few-shot, before/after
python eval/eval_explanations.py     # explanation cases: fidelity, SHAP vs LIME agreement
python eval/qualitative_sheet.py     # prints the 40 qualitative items and writes the empty rating sheet
```

Evaluation answers are cached in `eval/results/llm_cache_eval.jsonl` (included), so a rerun only calls the API for prompts that changed. Set `EVAL_CACHE_ONLY=1` to re-score from the cache without any API call. The free tier sometimes answers *503 high demand* or runs out of its daily quota (429). The client retries, and any error that remains is counted as an error in the results. The report lists every reported number and the file it comes from.

Test sets:

- `eval/intent_testset.csv`: 60 held-out labelled questions, 6 per intent.
- `eval/intent_devset.csv`: 80 questions used while writing the rules.
- `eval/qa_testset.json`: QA items, including ambiguous names, follow-up sessions, out-of-scope questions and empty results. The gold facts are the template results at evaluation time.
- `eval/explain_cases.json`: driver-and-race explanation cases, including predicted podiums and non-podiums.

## How the pre-race features are computed

The model uses the 12 Milestone 1 features. The graph schema was **not** extended for them. They are computed from the Milestone 1 CSVs by `model/export_model.py`, with the same cleaning rules (1-10) and leakage rules as Milestone 1, and stored in `model/feature_table.csv.gz`:

| Feature | How it is computed (only information available before the race) |
|---|---|
| `grid_pos`, `pitlane_start` | Starting grid slot. A pit-lane start (grid 0) gets the last slot and `pitlane_start = 1` |
| `quali_gap_pct` | Best qualifying lap vs the pole lap, in %. Clipped at the training 99th percentile (12.46 %) |
| `grid_minus_quali` | Grid slot minus qualifying position (penalties or promotions) |
| `drv_podium_5`, `drv_finish_5` | Mean over the driver's **previous** 5 starts (`shift(1)` then a rolling mean) |
| `drv_starts` | Number of **earlier** starts |
| `con_podium_5`, `con_mech_10` | The team's podium share over its previous 5 races, and its mechanical-failure share over its previous 10 races (`shift(1)` per team) |
| `drv_rank_before`, `con_rank_before` | Championship positions after the **previous** round (empty in round 1) |
| `home_race` | Whether the circuit's country matches the driver's nationality |

For a driver and race in the data, the form is pre-filled from that row. If the driver did not start that race, the form features are computed from the driver's and team's results dated strictly before the race. Anything else is filled with the training median and shown in gray.

The pre-race graph facts given to the explanation prompt come from three templates: `pre_race_driver_season`, `pre_race_driver_at_circuit` and `pre_race_constructor_form`. All three filter on `race.date < date($before_date)`, so only races **strictly before** the scored race are used. The actual result is read only after the prediction and is never an input.

Manual input ranges come from the 2003-2024 data the model was trained and tested on. Examples: grid 1-24 (largest field), qualifying gap 0-46 % (largest seen 45.6 %), championship position 1-27 (drivers) and 1-12 (teams). A missing value or a value outside its range is refused, and no probability is returned. The only exception is the two championship positions in round 1, where you tick "no standings yet".

## The graph schema is unchanged

The app reads the Milestone 2 graph exactly as `Create_kg.py` builds it:

- Labels: `Driver`, `Constructor`, `Circuit`, `Season`, `Status`, `Race`, `Result`, `Qualifying`, `PitStop`.
- Relationships: `AT_CIRCUIT`, `IN_SEASON`, `FOR_RACE`, `BY_DRIVER`, `FOR_CONSTRUCTOR`, `HAS_STATUS`, with their Milestone 2 directions.

No label, relationship or property is renamed, removed or added. All templates are read-only `MATCH` queries.

## Questions that are refused

The assistant answers only what the graph holds: World Championship race results 1950-2024 (drivers, constructors, circuits, races, qualifying, pit stops, status, race points). It also runs the podium model. These questions get the fixed refusal with no retrieval trace:

- Anything that is not about Formula 1 (e.g. "What is the capital of France?").
- F1 data the graph does not hold:
  - weather and track temperature
  - tyres and compounds
  - lap times, fastest laps and speeds
  - sprint races and sprint points
  - salaries, budgets, spending and money
  - laps led, overtakes and lap-by-lap events
  - engine suppliers
  - penalties, regulations and stewarding
  - news, rumours, opinions, "best ever"
  - any season after 2024 (e.g. "Who won the 2025 Australian GP?", or "And in 2025?" as a follow-up)
  - other series (F2, IndyCar, ...)
- "Why" questions that ask for a cause or story (e.g. "Why was Hamilton penalised in Brazil 2021?").

Other questions get a follow-up question instead:

- **Unclear questions** (no rule fires and the embedding score is too low): "could you rephrase?"
- **Ambiguous names** ("Schumacher"): "which one?", with the candidates read from the graph.
- **Missing slots** ("Who won the race?"): "which race and season?"
- **Questions with no matching data** (e.g. pit stops before 2011): a no-data message stating the scope, with no language-model call, so nothing is invented.
