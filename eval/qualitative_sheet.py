"""
Qualitative evaluation sheet (brief section 5): a 1-5 fluency rubric for two raters and a flag for causal
language, covering the answers of every compared model to 4 questions per intent (10 intents -> 40 questions,
so 40 x n_models rows). The rater columns are left EMPTY: they are filled by hand.

Sources (run eval_qa.py and eval_explanations.py first):
  8 QA intents      -> the first 4 test items of the intent (eval/qa_testset.json order) that the pipeline answered
                       from the graph; the text is the model's few-shot answer with prompt v1 (the deployed setting),
                       read from results/qa_results.csv.
                       head_to_head has only 3 answered items in qa_results.csv (Q13 "Hamilton vs Rosberg head to
                       head" stopped at a clarification in that run), so a 4th item is added: item Q13r = Q13 run
                       through the current pipeline (the clarification reply "Nico" is sent only if the app asks).
                       Its answers come from the LLM cache; with --call-missing the models that are not in the cache
                       are called once through eval_common.Runner (throttled, cached).
  podium_prediction -> 4 explanation cases (predicted podium, borderline, mid, low), few-shot explanation, read
                       from results/explanation_results.csv
  out_of_scope      -> 4 out-of-scope test items: the app shows its fixed refusal (f1rag.intents.OUT_OF_SCOPE_MESSAGE)
                       and calls no LLM, so the text is identical for every model (repeated per model, so every model
                       has 40 rows)

  python eval/qualitative_sheet.py                  # cache only: never calls an API
  python eval/qualitative_sheet.py --call-missing   # call the API for extra items missing from the cache
Writes results/qualitative_sheet.xlsx (sheets Ratings, Instructions, Summary) + results/qualitative_sheet.csv and
prints the 40 items.
"""
import os
import sys
import json
import argparse
import hashlib
import tempfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_common import RESULTS, EVAL_MODELS, LLM_CACHE
from f1rag.llm import MODELS, grounded_prompt
from f1rag.intents import OUT_OF_SCOPE_MESSAGE

HERE = os.path.dirname(os.path.abspath(__file__))
QA_INTENTS = ['driver_performance', 'constructor_performance', 'head_to_head', 'race_facts', 'qualifying_grid',
              'pit_stops', 'season_history', 'driver_profile']
INTENTS = QA_INTENTS + ['podium_prediction', 'out_of_scope']
N_PER_INTENT = 4
EXPLAIN_CASES = ['E1', 'E4', 'E5', 'E7']          # predicted podium / borderline / mid / very low
# extra items for intents with fewer than 4 answered test items: (new id, test item it stands in for, session turns)
EXTRA_ITEMS = {'head_to_head': [('Q13r', 'Q13', ['Hamilton vs Rosberg head to head', 'Nico'])]}
MISSING = 'API connection error (no answer in this run)'
RATER_COLS = ['rater1_fluency_1to5', 'rater2_fluency_1to5', 'rater1_causal_flag_0or1', 'rater2_causal_flag_0or1',
              'notes']
COLUMNS = ['item_id', 'intent', 'question', 'model', 'model_label', 'answer', 'rows_summary'] + RATER_COLS
OOS_NOTE = ("No retrieval and no LLM call: the question is out of scope, so the app shows its fixed refusal "
            "(f1rag.intents.OUT_OF_SCOPE_MESSAGE). The text is identical for every model.")

INSTRUCTIONS = [
    ["Qualitative evaluation sheet - Graph-RAG F1 assistant (Milestone 3)"],
    [""],
    ["What to rate", "Sheet 'Ratings': one row per (question, model). 40 questions = 4 per intent x 10 intents; "
                     "every compared model's answer to every question is a separate row."],
    ["Raters", "Two raters fill the columns independently (rater1_*, rater2_*). Do not look at the other rater's "
               "scores before you finish."],
    ["Fluency 1-5", "5 = natural and fluent"],
    ["", "4 = minor awkwardness"],
    ["", "3 = understandable but stiff or repetitive"],
    ["", "2 = hard to read"],
    ["", "1 = broken"],
    ["Causal flag 0/1", "1 = the answer presents a feature, statistic or result as the CAUSE of an outcome (e.g. 'he "
                        "won because he started on pole', 'the grid slot leads to a podium', 'guarantees'). "
                        "0 = no such causal claim. For prediction explanations, 'the model gives weight to' / "
                        "'pushed the estimate up' is NOT causal."],
    ["Fluency only", "Rate how the text reads, not whether the numbers are right (correctness and faithfulness are "
                     "measured automatically in qa_results.csv / explanation_results.csv). Use 'notes' for any "
                     "factual or style remark."],
    ["API errors", f"'{MISSING}' = the model's API failed (quota / overload) in the evaluation run, so there is no "
                   "text. Leave the fluency and causal cells empty for these rows (they are then excluded from the "
                   "averages)."],
    ["out_of_scope", "For the 4 out-of-scope questions no LLM is called: every model's 'answer' is the app's fixed "
                     "refusal text (f1rag.intents.OUT_OF_SCOPE_MESSAGE), identical for all models. Rate it on "
                     "every row anyway (same score expected)."],
    ["podium_prediction", "The question is the prediction request; the answer is the model's few-shot explanation "
                          "of the podium-model output. rows_summary gives the probability, threshold, class and the "
                          "top contributions (percentage points) the model was given."],
    ["Follow-ups", "Questions marked [follow-up ...] were asked inside a chat session; the earlier turn is quoted "
                   "so the question is understandable."],
    ["rows_summary", "What the knowledge graph returned for the question (template, rows), or the prediction "
                     "context, for reference."],
    ["Summary", "Sheet 'Summary' averages the rater columns per model with formulas; it fills in automatically."],
]


def rows_summary(template, rows, n=3):
    if not rows:
        return f'{template}: (no rows)'
    s = json.dumps(rows[:n], ensure_ascii=False, default=str)
    head = f"{template}, {len(rows)} row{'s' if len(rows) != 1 else ''}: "
    if len(s) > 600:
        return head + s[:600] + ' ...'
    return head + s + (f' (+{len(rows) - n} more rows)' if len(rows) > n else '')


def text_or_missing(v):
    return v if isinstance(v, str) and v.strip() else MISSING


def with_context(question, prev):
    return f'{question}  [follow-up; earlier in the chat: "{prev}"]' if prev else question


def extra_items(call_missing):
    """Run the extra sessions through the pipeline (no LLM) and get each model's few-shot v1 answer from the
    LLM cache (or, with call_missing, from one throttled Runner call per missing model)."""
    from f1rag import config
    from f1rag.pipeline import Assistant
    cfg = config.load()
    asst = Assistant(cfg, use_embeddings=False, llm_cache=False,
                     log_path=os.path.join(tempfile.mkdtemp(prefix='qualsheet_'), 'turns.jsonl'))
    cache = {}
    if os.path.exists(LLM_CACHE):
        for line in open(LLM_CACHE, encoding='utf-8'):
            try:
                d = json.loads(line)
                cache[d['key']] = d
            except (ValueError, KeyError):
                pass
    runner = None
    if call_missing:
        from eval_common import Runner
        runner = Runner(cfg['GEMINI_API_KEY'], groq_key=cfg.get('GROQ_API_KEY'))
    out = {}
    for intent, specs in EXTRA_ITEMS.items():
        for new_id, replaces, session in specs:
            state, asked = asst.new_state(), []
            for q in session:                      # later turns are only sent while the app asks for clarification
                t = asst.handle(q, state, call_llm=False)
                asked.append(q)
                if t['kind'] != 'clarify':
                    break
            assert t['kind'] == 'answer', (new_id, t['kind'], t['message'])
            q_used = asked[0] if t['intent_method'] == 'intent of the question being clarified' else asked[-1]
            entities = {k: v for k, v in (t['slots'] or {}).items() if v not in (None, '')}
            system, user = grounded_prompt(q_used, t['intent'], entities, t['template'], t['scope'], t['rows'],
                                           few_shot=True, variant='v1')
            answers, calls = {}, 0
            for m in EVAL_MODELS:
                key = hashlib.sha1(json.dumps([m, system, user, 0.0]).encode()).hexdigest()
                o = cache.get(key)
                if o is None and runner is not None:
                    o = runner.generate(m, system, user)
                    calls += int(not o.get('cached'))
                answers[m] = o.get('text') if o and not o.get('error') else None
            question = (f'{asked[0]}  [the app asked which driver was meant; the user replied "{asked[-1]}"]'
                        if len(asked) > 1 else asked[0])
            out[replaces] = {'id': new_id, 'intent': intent, 'question': question, 'answers': answers,
                             'rows_summary': rows_summary(t['template'], t['rows']), 'api_calls': calls}
    return out


def build(call_missing=False):
    items = json.load(open(os.path.join(HERE, 'qa_testset.json'), encoding='utf-8'))['items']
    turns = {t['id']: t for t in json.load(open(os.path.join(RESULTS, 'qa_pipeline_turns.json'), encoding='utf-8'))}
    qa = pd.read_csv(os.path.join(RESULTS, 'qa_results.csv'))
    qa = qa[(qa.kind == 'qa') & (qa.shot == 'few') & (qa.variant == 'v1')]
    ex = pd.read_csv(os.path.join(RESULTS, 'explanation_results.csv'))
    ex = ex[ex.shot == 'few']
    cases = {c['id']: c for c in json.load(open(os.path.join(HERE, 'explain_cases.json'), encoding='utf-8'))}
    prev_q, by_session = {}, {}
    for it in items:
        by_session.setdefault(it['session'], []).append(it)
    for its in by_session.values():
        its.sort(key=lambda i: i['turn'])
        for a, b in zip(its, its[1:]):
            prev_q[b['id']] = a['question']
    extras = extra_items(call_missing)

    out, added = [], []

    def add(item_id, intent, question, answers, summary):
        for m in EVAL_MODELS:
            out.append({'item_id': item_id, 'intent': intent, 'question': question, 'model': m,
                        'model_label': MODELS[m]['label'], 'answer': text_or_missing(answers.get(m)),
                        'rows_summary': summary, **{c: '' for c in RATER_COLS}})

    def first(g, col):
        return g[col].iloc[0] if len(g) else None

    for intent in INTENTS:
        if intent == 'podium_prediction':
            for cid in EXPLAIN_CASES:
                c = cases[cid]
                answers = {m: first(ex[(ex.case == cid) & (ex.model == m)], 'explanation') for m in EVAL_MODELS}
                summary = (f"prediction: probability {c['probability']:.3f} vs threshold {c['threshold']} -> "
                           f"{'podium' if c['podium'] else 'not podium'} ({c['why']}); pushed up: " +
                           (', '.join(f"{p['name']}={p['value']} +{p['pp']} pp" for p in c['positive']) or 'none') +
                           '; pushed down: ' +
                           (', '.join(f"{p['name']}={p['value']} {p['pp']} pp" for p in c['negative']) or 'none'))
                add(cid, intent, f"Will {c['driver']} finish on the podium at the {c['year']} {c['gp']}?",
                    answers, summary)
            continue
        if intent == 'out_of_scope':
            chosen = [it for it in items if it['intent'] == intent and it['kind'] == 'refusal'][:N_PER_INTENT]
            for it in chosen:
                t = turns[it['id']]
                assert t['kind'] == 'refusal' and t['message'] == OUT_OF_SCOPE_MESSAGE, it['id']
                add(it['id'], intent, with_context(it['question'], prev_q.get(it['id'])),
                    {m: OUT_OF_SCOPE_MESSAGE for m in EVAL_MODELS}, OOS_NOTE)
            continue
        chosen = []
        for it in items:
            if it['intent'] != intent:
                continue
            if turns[it['id']]['kind'] == 'answer' and (qa.id == it['id']).any():
                chosen.append(('qa', it))
            elif it['id'] in extras:
                chosen.append(('extra', extras[it['id']]))
        chosen = chosen[:N_PER_INTENT]
        for src, it in chosen:
            if src == 'extra':
                added.append((intent, it['id'], it['question'], it['api_calls']))
                add(it['id'], intent, it['question'], it['answers'], it['rows_summary'])
                continue
            t = turns[it['id']]
            g = qa[qa.id == it['id']]
            answers = {m: first(g[g.model == m], 'answer') for m in EVAL_MODELS}
            add(it['id'], intent, with_context(it['question'], prev_q.get(it['id'])), answers,
                rows_summary(t['template'], t['rows']))
    return pd.DataFrame(out)[COLUMNS], added


def write_xlsx(df, path):
    from openpyxl.styles import Alignment, PatternFill, Font
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.utils import get_column_letter
    n = len(df) + 1
    col = {c: get_column_letter(i + 1) for i, c in enumerate(COLUMNS)}
    with pd.ExcelWriter(path, engine='openpyxl') as w:
        df.to_excel(w, sheet_name='Ratings', index=False)
        pd.DataFrame(INSTRUCTIONS).to_excel(w, sheet_name='Instructions', index=False, header=False)
        ws = w.sheets['Ratings']
        widths = {'item_id': 8, 'intent': 20, 'question': 42, 'model': 22, 'model_label': 20, 'answer': 80,
                  'rows_summary': 50, 'notes': 30}
        for c in COLUMNS:
            ws.column_dimensions[col[c]].width = widths.get(c, 13)
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical='top')
        fill = PatternFill('solid', fgColor='FFF2CC')
        c0, c1 = COLUMNS.index(RATER_COLS[0]) + 1, COLUMNS.index(RATER_COLS[-1]) + 1
        for row in ws.iter_rows(min_row=1, max_row=n, min_col=c0, max_col=c1):
            for cell in row:
                cell.fill = fill
        for cell in ws[1]:
            cell.font = Font(bold=True)
            cell.alignment = Alignment(wrap_text=True, vertical='top')
        ws.freeze_panes = 'F2'
        ws.auto_filter.ref = f"A1:{col['notes']}{n}"
        dv_flu = DataValidation(type='whole', operator='between', formula1='1', formula2='5', allow_blank=True,
                                showErrorMessage=True, errorTitle='Fluency', error='Whole number 1-5')
        dv_cau = DataValidation(type='whole', operator='between', formula1='0', formula2='1', allow_blank=True,
                                showErrorMessage=True, errorTitle='Causal flag', error='0 or 1')
        ws.add_data_validation(dv_flu)
        ws.add_data_validation(dv_cau)
        for c in ('rater1_fluency_1to5', 'rater2_fluency_1to5'):
            dv_flu.add(f"{col[c]}2:{col[c]}{n}")
        for c in ('rater1_causal_flag_0or1', 'rater2_causal_flag_0or1'):
            dv_cau.add(f"{col[c]}2:{col[c]}{n}")

        wi = w.sheets['Instructions']
        wi.column_dimensions['A'].width = 18
        wi.column_dimensions['B'].width = 130
        wi['A1'].font = Font(bold=True, size=13)
        for row in wi.iter_rows(min_row=3):
            row[0].font = Font(bold=True)
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical='top')

        # Summary: formulas over the Ratings sheet (blank cells are ignored, so they compute once filled)
        wsum = w.book.create_sheet('Summary')
        wsum.append(['model', 'model_label', 'rows', 'API-error rows', 'rated rows (rater1)', 'rated rows (rater2)',
                     'rater1 mean fluency', 'rater2 mean fluency', 'mean fluency (both raters)',
                     'rater1 causal rate', 'rater2 causal rate', 'mean causal rate (both raters)'])
        rng = {c: f"Ratings!${col[c]}$2:${col[c]}${n}" for c in COLUMNS}

        def avg(c, key):
            return f'=IFERROR(AVERAGEIFS({rng[c]},{rng["model"]},{key}),"")'

        for i, m in enumerate(EVAL_MODELS, start=2):
            key = f'$A{i}'
            wsum.append([m, MODELS[m]['label'], f'=COUNTIF({rng["model"]},{key})',
                         f'=COUNTIFS({rng["model"]},{key},{rng["answer"]},"{MISSING}")',
                         f'=COUNTIFS({rng["model"]},{key},{rng["rater1_fluency_1to5"]},"<>")',
                         f'=COUNTIFS({rng["model"]},{key},{rng["rater2_fluency_1to5"]},"<>")',
                         avg('rater1_fluency_1to5', key), avg('rater2_fluency_1to5', key),
                         f'=IFERROR(AVERAGE(G{i}:H{i}),"")',
                         avg('rater1_causal_flag_0or1', key), avg('rater2_causal_flag_0or1', key),
                         f'=IFERROR(AVERAGE(J{i}:K{i}),"")'])
        i = len(EVAL_MODELS) + 2
        wsum.append(['ALL', 'all models', f'=COUNTA({rng["model"]})', f'=COUNTIF({rng["answer"]},"{MISSING}")',
                     f'=COUNT({rng["rater1_fluency_1to5"]})', f'=COUNT({rng["rater2_fluency_1to5"]})',
                     f'=IFERROR(AVERAGE({rng["rater1_fluency_1to5"]}),"")',
                     f'=IFERROR(AVERAGE({rng["rater2_fluency_1to5"]}),"")',
                     f'=IFERROR(AVERAGE(G{i}:H{i}),"")',
                     f'=IFERROR(AVERAGE({rng["rater1_causal_flag_0or1"]}),"")',
                     f'=IFERROR(AVERAGE({rng["rater2_causal_flag_0or1"]}),"")',
                     f'=IFERROR(AVERAGE(J{i}:K{i}),"")'])
        for row in wsum.iter_rows(min_row=2, max_row=i, min_col=7, max_col=12):
            for cell in row:
                cell.number_format = '0.00'
        for cell in wsum[1]:
            cell.font = Font(bold=True)
            cell.alignment = Alignment(wrap_text=True, vertical='top')
        for c, wd in zip('ABCDEFGHIJKL', [24, 22, 7, 9, 10, 10, 11, 11, 12, 11, 11, 12]):
            wsum.column_dimensions[c].width = wd
        wsum.cell(row=i + 2, column=1, value="Averages ignore empty cells, so they compute as the raters fill the "
                                             "'Ratings' sheet. Causal rate = share of rated rows flagged 1.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--call-missing', action='store_true',
                    help='call the API (throttled Runner) for extra-item answers missing from the LLM cache')
    args = ap.parse_args()
    df, added = build(args.call_missing)
    n_q = df.item_id.nunique()
    per_intent = df.drop_duplicates('item_id').groupby('intent').size()
    assert n_q == N_PER_INTENT * len(INTENTS), n_q
    assert all(per_intent.get(i, 0) == N_PER_INTENT for i in INTENTS), per_intent.to_dict()
    assert len(df) == n_q * len(EVAL_MODELS), len(df)
    csv = os.path.join(RESULTS, 'qualitative_sheet.csv')
    df.to_csv(csv, index=False)
    xlsx = os.path.join(RESULTS, 'qualitative_sheet.xlsx')
    write_xlsx(df, xlsx)

    # print the items (brief: "the script prints the items")
    print(f"Qualitative sheet: {n_q} questions ({N_PER_INTENT} per intent x {len(INTENTS)} intents) x "
          f"{len(EVAL_MODELS)} models = {len(df)} rows\n")
    for k, (iid, g) in enumerate(df.groupby('item_id', sort=False), 1):
        r0 = g.iloc[0]
        print(f"[{k:02d}] ({r0.intent}, {iid}) {r0.question}")
        print(f"     context: {r0.rows_summary[:200]}")
        for _, r in g.iterrows():
            print(f"     - {r.model_label:<24} {str(r.answer).replace(chr(10), ' ')[:300]}")
        print()
    miss = df[df.answer == MISSING].groupby('model_label').size()
    print('rows without an answer (API error):', dict(miss) if len(miss) else 'none')
    for intent, iid, q, calls in added:
        print(f"added for {intent}: {iid} {q} ({calls} new API calls)")
    print(f"written: {xlsx} and {csv} (rater columns empty)")


if __name__ == '__main__':
    main()
