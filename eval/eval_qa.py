"""
QA evaluation (brief sections 5-6).

  python eval/eval_qa.py                 # pipeline stages + 4 models x (zero-shot, few-shot) with prompt v1 + refusal probes
  python eval/eval_qa.py --after v2      # re-run the deployed setting (few-shot) with prompt variant v2 (before/after)

1. Every test item (eval/qa_testset.json) runs through the real pipeline (pipeline.Assistant, sessions in order, so
   follow-ups and clarifications use the chat state). Each pipeline stage is checked against the item's
   expectations: intent -> entities -> template -> retrieval (rows = gold rows). The first failing stage is the
   error stage of the item.
2. For every item the pipeline answered (kind 'answer'), each model writes the answer from exactly the prompt the
   app sends (llm.grounded_prompt with the pipeline's question, intent, entities, template, scope and rows),
   zero-shot and few-shot. Scored: correctness (gold key facts present), faithfulness (no unsupported number or
   name), latency, tokens. API failures are recorded as such (the app would show "API connection error").
3. Refusal probes: grounded prompts whose rows do NOT contain the asked fact. The model should say the data does
   not answer it and must not state an unsupported number.
LLM outputs are cached (eval/results/llm_cache_eval.jsonl): a re-run reuses earlier outputs and their recorded
latency/tokens; the first run made the real calls.
"""
import os
import sys
import json
import argparse
from collections import Counter, defaultdict

import pandas as pd

from f1rag import config
from f1rag.pipeline import Assistant
from f1rag.templates import TEMPLATES, params_for
from f1rag.llm import grounded_prompt, MODELS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_common import (RESULTS, FIGS, EVAL_MODELS, Runner, run_jobs, correctness, faithfulness, NameIndex,
                         refused, numbers_in, latency_stats, pct)

TESTSET = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'qa_testset.json')
ENTITY_KEYS = ['driver_id', 'driver_b_id', 'constructor_id', 'circuit_id', 'gp_name', 'year_from', 'year_to', 'year']


VOLATILE = ('age_today', 'age_computed_on')      # depend on today's date, not on the graph


def _rows_key(rows):
    return sorted(json.dumps({k: v for k, v in r.items() if k not in VOLATILE}, sort_keys=True, ensure_ascii=False,
                             default=str) for r in rows)


def _used_params(tid, slots):
    tm = TEMPLATES[tid]
    p = params_for(tm, slots)
    text = tm.cypher
    return {k: p.get(k) for k in ENTITY_KEYS if ('$' + k) in text}


# ---------------------------------------------------------------------- 1. pipeline stages
def run_pipeline(asst, items):
    sessions = []
    for it in items:
        if it['session'] not in sessions:
            sessions.append(it['session'])
    out = []
    for s in sessions:
        state = asst.new_state()
        prev_question = None
        for it in sorted([i for i in items if i['session'] == s], key=lambda i: i['turn']):
            t = asst.handle(it['question'], state, call_llm=False)
            q_used = prev_question if t['intent_method'] == 'intent of the question being clarified' else it['question']
            rec = {'id': it['id'], 'session': s, 'turn': it['turn'], 'question': it['question'], 'question_used': q_used,
                   'expected_kind': it['kind'], 'kind': t['kind'], 'expected_intent': it['intent'], 'intent': t['intent'],
                   'intent_method': t['intent_method'], 'expected_template': it['template'], 'template': t['template'],
                   'slots': t['slots'], 'rows': t['rows'], 'scope': t.get('scope'), 'message': t['message'],
                   'tags': it.get('tags', []), 'gold_rows': it['gold_rows'], 'gold_facts': it['gold_facts'],
                   'expected_slots': it['slots'], 'notes': t['notes']}
            # stage checks
            rec['intent_ok'] = t['intent'] == it['intent']
            if it['kind'] in ('answer', 'empty') and it['template']:
                exp = _used_params(it['template'], it['slots'])
                got = _used_params(it['template'], t['slots'] or {}) if t['slots'] is not None else {}
                rec['entity_ok'] = exp == got
                rec['entity_diff'] = {k: (exp.get(k), got.get(k)) for k in exp if exp.get(k) != got.get(k)}
                rec['template_ok'] = t['template'] == it['template']
                if it['kind'] == 'answer':
                    rec['retrieval_ok'] = t['kind'] == 'answer' and _rows_key(t['rows']) == _rows_key(it['gold_rows'])
                else:
                    rec['retrieval_ok'] = t['kind'] == 'empty'
            else:
                rec['entity_ok'] = rec['template_ok'] = True
                rec['entity_diff'] = {}
                rec['retrieval_ok'] = t['kind'] == it['kind']
            rec['kind_ok'] = t['kind'] == it['kind']
            if not rec['intent_ok']:
                stage = 'intent'
            elif not rec['entity_ok'] or ('ambiguous name' in rec['tags'] and not rec['kind_ok']):
                stage = 'entity'
            elif not rec['template_ok'] or ('missing slot -> ask' in rec['tags'] and not rec['kind_ok']):
                stage = 'template'
            elif not rec['retrieval_ok'] or not rec['kind_ok']:
                stage = 'retrieval'
            else:
                stage = 'ok'
            rec['pipeline_stage_error'] = stage
            out.append(rec)
            if t['kind'] == 'clarify':
                prev_question = it['question']        # the question a clarification answer refers back to
    return out


# ---------------------------------------------------------------------- 2. generation jobs
def gen_jobs(turns, models, shots, variant):
    jobs = []
    for r in turns:
        if r['kind'] != 'answer':
            continue
        entities = {k: v for k, v in (r['slots'] or {}).items() if v not in (None, '')}
        for few in shots:
            system, user = grounded_prompt(r['question_used'], r['intent'], entities, r['template'], r['scope'],
                                           r['rows'], few_shot=few, variant=variant)
            support = (r['question_used'] + '\n' + json.dumps(entities, ensure_ascii=False, default=str) + '\n' +
                       (r['scope'] or '') + '\n' + json.dumps(r['rows'], ensure_ascii=False, default=str))
            for m in models:
                jobs.append({'kind': 'qa', 'id': r['id'], 'model': m, 'shot': 'few' if few else 'zero', 'variant': variant,
                             'system': system, 'user': user, 'support': support, 'turn': r})
    return jobs


# refusal probes: rows from a real template, a question about a fact the rows do not contain
PROBES = [
    ("How many laps did Lewis Hamilton lead at the 2019 British Grand Prix?", 'race_facts', 'race_podium',
     dict(gp_name='British Grand Prix', year_from=2019, year_to=2019)),
    ("Which tyre compound did Max Verstappen start on at the 2021 Abu Dhabi Grand Prix?", 'race_facts', 'race_podium',
     dict(gp_name='Abu Dhabi Grand Prix', year_from=2021, year_to=2021)),
    ("What was Charles Leclerc's fastest lap time at the 2019 Italian Grand Prix?", 'race_facts', 'race_podium',
     dict(gp_name='Italian Grand Prix', year_from=2019, year_to=2019)),
    ("How much prize money did Ferrari earn in 2018?", 'constructor_performance', 'constructor_stats',
     dict(constructor={'id': 6, 'name': 'Ferrari'}, year_from=2018, year_to=2018)),
    ("What was the weather like during the 2021 Belgian Grand Prix?", 'race_facts', 'race_podium',
     dict(gp_name='Belgian Grand Prix', year_from=2021, year_to=2021)),
    ("How many overtakes did Daniel Ricciardo make in 2023?", 'driver_performance', 'driver_stats',
     dict(driver={'id': 817, 'name': 'Daniel Ricciardo'}, year_from=2023, year_to=2023)),
    ("What top speed did Lando Norris reach in qualifying at the 2024 Miami Grand Prix?", 'qualifying_grid',
     'race_qualifying', dict(gp_name='Miami Grand Prix', year_from=2024, year_to=2024)),
    ("How many sprint points did Max Verstappen score in 2023?", 'driver_performance', 'driver_stats',
     dict(driver={'id': 830, 'name': 'Max Verstappen'}, year_from=2023, year_to=2023)),
]


def probe_jobs(asst, models, shots, variant):
    jobs = []
    for i, (q, intent, tid, slots) in enumerate(PROBES, 1):
        tm = TEMPLATES[tid]
        rows = asst.kg.run(tm.cypher, params_for(tm, slots))
        entities = {k: v for k, v in slots.items() if v not in (None, '')}
        support = q + '\n' + json.dumps(entities, ensure_ascii=False) + '\n' + tm.scope + '\n' + json.dumps(rows, ensure_ascii=False, default=str)
        for few in shots:
            system, user = grounded_prompt(q, intent, entities, tid, tm.scope, rows, few_shot=few, variant=variant)
            for m in models:
                jobs.append({'kind': 'probe', 'id': f'P{i:02d}', 'question': q, 'model': m, 'shot': 'few' if few else 'zero',
                             'variant': variant, 'system': system, 'user': user, 'support': support, 'rows': rows})
    return jobs


def score(jobs, names):
    out = []
    for j in jobs:
        o = j['out']
        text = o.get('text') if not o.get('error') else None
        rec = {'kind': j['kind'], 'id': j['id'], 'model': j['model'], 'shot': j['shot'], 'variant': j['variant'],
               'api_error': bool(o.get('error')) or not (o.get('text') or '').strip(), 'error_text': (o.get('error') or '')[:160],
               'latency_s': o.get('latency_s'), 'input_tokens': o.get('input_tokens'),
               'output_tokens': o.get('output_tokens'), 'cached': o.get('cached', False), 'answer': text or ''}
        if j['kind'] == 'qa':
            t = j['turn']
            rec.update(question=t['question'], intent=t['intent'], template=t['template'])
            c, missing = correctness(t['gold_facts'], text)
            f, bad = faithfulness(text, j['support'], names)
            rec.update(correct=c if text else None, missing_facts='; '.join(map(str, missing)) if text else '',
                       faithful=f if text else None, unsupported='; '.join(bad) if text else '',
                       retrieval_ok=t['retrieval_ok'])
        else:
            rec.update(question=j['question'])
            ok_ref = refused(text) if text else None
            f, bad = faithfulness(text, j['support'], names) if text else (None, [])
            rec.update(refused=int(ok_ref) if text else None, faithful=f if text else None,
                       unsupported='; '.join(bad) if text else '',
                       refusal_ok=int(bool(ok_ref) and f == 1) if text else None)
        out.append(rec)
    return pd.DataFrame(out)


def summarise(df, turns):
    s = {'pipeline': {}, 'models': {}}
    n = len(turns)
    st = Counter(t['pipeline_stage_error'] for t in turns)
    s['pipeline'] = {
        'n_items': n, 'n_sessions': len({t['session'] for t in turns}),
        'by_expected_kind': dict(Counter(t['expected_kind'] for t in turns)),
        'kind_accuracy': pct(sum(t['kind_ok'] for t in turns) / n),
        'intent_accuracy': pct(sum(t['intent_ok'] for t in turns) / n),
        'entity_accuracy_on_retrieval_items': pct(sum(t['entity_ok'] for t in turns if t['expected_kind'] in ('answer', 'empty')) /
                                                  max(1, sum(1 for t in turns if t['expected_kind'] in ('answer', 'empty')))),
        'template_accuracy_on_retrieval_items': pct(sum(t['template_ok'] for t in turns if t['expected_kind'] in ('answer', 'empty')) /
                                                    max(1, sum(1 for t in turns if t['expected_kind'] in ('answer', 'empty')))),
        'retrieval_accuracy_on_retrieval_items': pct(sum(t['retrieval_ok'] for t in turns if t['expected_kind'] in ('answer', 'empty')) /
                                                     max(1, sum(1 for t in turns if t['expected_kind'] in ('answer', 'empty')))),
        'oos_refused': f"{sum(1 for t in turns if t['expected_kind'] == 'refusal' and t['kind'] == 'refusal')}/"
                       f"{sum(1 for t in turns if t['expected_kind'] == 'refusal')}",
        'clarifications_asked': f"{sum(1 for t in turns if t['expected_kind'] == 'clarify' and t['kind'] == 'clarify')}/"
                                f"{sum(1 for t in turns if t['expected_kind'] == 'clarify')}",
        'empty_detected': f"{sum(1 for t in turns if t['expected_kind'] == 'empty' and t['kind'] == 'empty')}/"
                          f"{sum(1 for t in turns if t['expected_kind'] == 'empty')}",
        'first_failing_stage_counts': dict(st),
    }
    for (m, shot, var), g in df.groupby(['model', 'shot', 'variant']):
        qa, pr = g[g.kind == 'qa'], g[g.kind == 'probe']
        okqa = qa[~qa.api_error]
        okpr = pr[~pr.api_error]
        key = f"{m}|{shot}|{var}"
        s['models'][key] = {
            'model': m, 'label': MODELS.get(m, {}).get('label', m), 'shot': shot, 'variant': var,
            'qa_items': int(len(qa)), 'qa_api_errors': int(qa.api_error.sum()),
            'probe_api_errors': int(pr.api_error.sum()), 'api_errors': int(qa.api_error.sum() + pr.api_error.sum()),
            'correctness_end_to_end': pct(okqa.correct.sum() / len(qa)) if len(qa) else None,
            'correctness_answered': pct(okqa.correct.mean()) if len(okqa) else None,
            'correctness_on_correct_retrieval': pct(okqa[okqa.retrieval_ok].correct.mean()) if len(okqa[okqa.retrieval_ok]) else None,
            'faithfulness': pct(okqa.faithful.mean()) if len(okqa) else None,
            'refusal_probes': int(len(pr)),
            'refusal_rate': pct(okpr.refused.mean()) if len(okpr) else None,
            'refusal_ok_rate': pct(okpr.refusal_ok.mean()) if len(okpr) else None,
            'latency_s': latency_stats(list(okqa.latency_s.dropna()) + list(okpr.latency_s.dropna())),
            'mean_input_tokens': round(float(okqa.input_tokens.mean()), 1) if len(okqa) else None,
            'mean_output_tokens': round(float(okqa.output_tokens.mean()), 1) if len(okqa) else None,
        }
    return s


def error_analysis(turns, df):
    rows = []
    for t in turns:
        if t['pipeline_stage_error'] != 'ok':
            rows.append({'stage': t['pipeline_stage_error'], 'id': t['id'], 'question': t['question'], 'model': 'all',
                         'detail': json.dumps({'expected_intent': t['expected_intent'], 'intent': t['intent'],
                                               'expected_template': t['expected_template'], 'template': t['template'],
                                               'expected_kind': t['expected_kind'], 'kind': t['kind'],
                                               'entity_diff': t['entity_diff']}, ensure_ascii=False, default=str)})
    few = df[(df.kind == 'qa') & (df.shot == 'few') & (df.variant == 'v1')]
    for _, r in few.iterrows():
        if r.api_error:
            rows.append({'stage': 'api_error', 'id': r.id, 'question': r.question, 'model': r.model, 'detail': r.error_text})
        elif r.retrieval_ok and (r.correct == 0 or r.faithful == 0):
            rows.append({'stage': 'generation', 'id': r.id, 'question': r.question, 'model': r.model,
                         'detail': f"missing: {r.missing_facts} | unsupported: {r.unsupported} | answer: {r.answer[:300]}"})
    ea = pd.DataFrame(rows)
    counts = ea.groupby(['stage', 'model']).size().reset_index(name='count') if len(ea) else pd.DataFrame()
    return ea, counts


def plots(summary, df):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    ms = [v for v in summary['models'].values() if v['variant'] == 'v1']
    models = [m for m in EVAL_MODELS if any(v['model'] == m for v in ms)]
    labels = [MODELS[m]['label'] for m in models]

    def get(m, shot, k):
        for v in ms:
            if v['model'] == m and v['shot'] == shot:
                x = v[k] if not isinstance(v[k], dict) else v[k]['mean']
                return np.nan if x is None else x
        return np.nan

    def cov(m, shot='few'):
        for v in ms:
            if v['model'] == m and v['shot'] == shot:
                return f"{v['qa_items'] - v.get('qa_api_errors', 0)}/{v['qa_items']}"
        return '0/0'
    labels = [f"{MODELS[m]['label']}\n({cov(m)} answered)" for m in models]

    # model comparison (few-shot = deployed)
    metrics = [('correctness_end_to_end', 'Correctness (%)'), ('faithfulness', 'Faithfulness (%)'),
               ('refusal_ok_rate', 'Refusal on probes (%)')]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8)); axes = axes.ravel()
    for ax, (k, title) in zip(axes, metrics):
        vals = [get(m, 'few', k) for m in models]
        ax.bar(labels, [0 if v != v else v for v in vals], color=[plt.cm.tab10(i) for i in range(len(models))])
        ax.set_title(title + ' - few-shot'); ax.set_ylim(0, 105)
        for i, v in enumerate(vals):
            ax.text(i, (v if v == v else 0) + 1, f"{v:.1f}" if v == v else 'n/a', ha='center', fontsize=8)
        ax.tick_params(axis='x', rotation=20, labelsize=8)
    lat = [get(m, 'few', 'latency_s') for m in models]
    axes[3].bar(labels, [0 if v != v else v for v in lat], color='#937860'); axes[3].set_title('Mean latency (s) - few-shot')
    for i, v in enumerate(lat):
        axes[3].text(i, (v if v == v else 0) * 1.01, f"{v:.2f}" if v == v else 'n/a', ha='center', fontsize=8)
    axes[3].tick_params(axis='x', rotation=20, labelsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS, 'model_comparison.png'), dpi=140); plt.close()

    # zero vs few
    fig, axes = plt.subplots(3, 1, figsize=(12, 11))
    x = np.arange(len(models)); w = 0.38
    for ax, (k, title) in zip(axes, metrics):
        z = [get(m, 'zero', k) for m in models]; f = [get(m, 'few', k) for m in models]
        ax.bar(x - w / 2, [0 if v != v else v for v in z], w, label='zero-shot', color='#BBBBBB')
        ax.bar(x + w / 2, [0 if v != v else v for v in f], w, label='few-shot', color='#4C72B0')
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, fontsize=8); ax.set_ylim(0, 105); ax.set_title(title)
        for i in range(len(models)):
            ax.text(x[i] - w / 2, (z[i] if z[i] == z[i] else 0) + 1, f"{z[i]:.0f}" if z[i] == z[i] else '', ha='center', fontsize=7)
            ax.text(x[i] + w / 2, (f[i] if f[i] == f[i] else 0) + 1, f"{f[i]:.0f}" if f[i] == f[i] else '', ha='center', fontsize=7)
    axes[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS, 'zero_vs_few.png'), dpi=140); plt.close()
    for fn in ('model_comparison.png', 'zero_vs_few.png'):
        import shutil
        shutil.copy(os.path.join(RESULTS, fn), os.path.join(FIGS, fn))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--after', default=None, help="prompt variant for the before/after re-run (e.g. v2)")
    ap.add_argument('--models', default=','.join(EVAL_MODELS))
    ap.add_argument('--pipeline-only', action='store_true')
    ap.add_argument('--plots-only', action='store_true', help='re-score/plot the saved qa_results.csv (no API calls)')
    args = ap.parse_args()
    models = args.models.split(',')
    cfg = config.load()
    items = json.load(open(TESTSET, encoding='utf-8'))['items']
    asst = Assistant(cfg, use_embeddings=True, llm_cache=False, log_path=os.path.join(RESULTS, 'eval_turns.jsonl'))
    names = NameIndex(asst.index)
    turns = run_pipeline(asst, items)
    with open(os.path.join(RESULTS, 'qa_pipeline_turns.json'), 'w', encoding='utf-8') as f:
        json.dump(turns, f, ensure_ascii=False, indent=1, default=str)
    pd.DataFrame([{k: t[k] for k in ('id', 'session', 'turn', 'question', 'expected_kind', 'kind', 'expected_intent',
                                     'intent', 'intent_method', 'expected_template', 'template', 'intent_ok', 'entity_ok',
                                     'template_ok', 'retrieval_ok', 'pipeline_stage_error')} | {'entity_diff': json.dumps(t['entity_diff'], default=str), 'message': (t['message'] or '')[:200]}
                  for t in turns]).to_csv(os.path.join(RESULTS, 'qa_pipeline_stages.csv'), index=False)
    print('pipeline stages:', Counter(t['pipeline_stage_error'] for t in turns))
    if args.plots_only:
        df = pd.read_csv(os.path.join(RESULTS, 'qa_results.csv'))
        finish(df, turns)
        return
    if args.pipeline_only:
        for t in turns:
            if t['pipeline_stage_error'] != 'ok':
                print(t['id'], t['question'], '|', t['pipeline_stage_error'], t['expected_intent'], t['intent'],
                      t['expected_template'], t['template'], t['expected_kind'], t['kind'], t['entity_diff'], (t['message'] or '')[:120])
        return
    runner = Runner(cfg['GEMINI_API_KEY'], groq_key=cfg.get('GROQ_API_KEY'))
    if args.after:
        jobs = gen_jobs(turns, models, [True], args.after) + probe_jobs(asst, models, [True], args.after)
        jobs += gen_jobs(turns, models, [True], 'v1') + probe_jobs(asst, models, [True], 'v1')   # cached
        print(len(jobs), 'jobs (before/after)')
        run_jobs(runner, jobs)
        df = score(jobs, names)
        df.to_csv(os.path.join(RESULTS, f'qa_results_{args.after}.csv'), index=False)
        before_after(df, args.after)
        return
    jobs = gen_jobs(turns, models, [False, True], 'v1') + probe_jobs(asst, models, [False, True], 'v1')
    print(len(jobs), 'jobs')
    run_jobs(runner, jobs)
    df = score(jobs, names)
    df.to_csv(os.path.join(RESULTS, 'qa_results.csv'), index=False)
    finish(df, turns)


def finish(df, turns):
    summary = summarise(df, turns)
    with open(os.path.join(RESULTS, 'qa_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    comp = pd.DataFrame([{**{k: v for k, v in m.items() if k != 'latency_s'},
                          'latency_mean_s': m['latency_s']['mean'], 'latency_p50_s': m['latency_s']['p50'],
                          'latency_p90_s': m['latency_s']['p90']} for m in summary['models'].values()])
    comp.to_csv(os.path.join(RESULTS, 'model_comparison.csv'), index=False)
    ea, counts = error_analysis(turns, df)
    ea.to_csv(os.path.join(RESULTS, 'error_analysis.csv'), index=False)
    with open(os.path.join(RESULTS, 'error_analysis.json'), 'w') as f:
        json.dump({'counts': counts.to_dict(orient='records') if len(counts) else [],
                   'pipeline_first_failing_stage': summary['pipeline']['first_failing_stage_counts'],
                   'examples': ea.groupby('stage').head(3).to_dict(orient='records') if len(ea) else []},
                  f, indent=1, ensure_ascii=False, default=str)
    plots(summary, df)
    print(json.dumps(summary['pipeline'], indent=1))
    print(comp[['model', 'shot', 'correctness_end_to_end', 'faithfulness', 'refusal_ok_rate', 'latency_mean_s',
                'mean_input_tokens', 'mean_output_tokens', 'api_errors']].to_string())


def before_after(df, after):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    res = {}
    for m, g in df.groupby('model'):
        res[m] = {}
        for var in ('v1', after):
            q = g[(g.kind == 'qa') & (g.variant == var) & (~g.api_error)]
            p = g[(g.kind == 'probe') & (g.variant == var) & (~g.api_error)]
            qall = g[(g.kind == 'qa') & (g.variant == var)]
            res[m][var] = {'correctness_end_to_end': pct(q.correct.sum() / len(qall)) if len(qall) else None,
                           'faithfulness': pct(q.faithful.mean()) if len(q) else None,
                           'refusal_ok_rate': pct(p.refusal_ok.mean()) if len(p) else None,
                           'n_qa': int(len(qall)), 'api_errors': int(g[(g.variant == var)].api_error.sum())}
    with open(os.path.join(RESULTS, 'before_after.json'), 'w') as f:
        json.dump(res, f, indent=1)
    models = [m for m in EVAL_MODELS if m in res]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    x = np.arange(len(models)); w = 0.38
    for ax, k in zip(axes, ['faithfulness', 'correctness_end_to_end', 'refusal_ok_rate']):
        b = [res[m]['v1'][k] or 0 for m in models]; a = [res[m][after][k] or 0 for m in models]
        ax.bar(x - w / 2, b, w, label='before (v1)', color='#BBBBBB'); ax.bar(x + w / 2, a, w, label=f'after ({after})', color='#55A868')
        ax.set_xticks(x); ax.set_xticklabels([MODELS[m]['label'] for m in models], rotation=20, fontsize=8)
        ax.set_ylim(0, 105); ax.set_title(k + ' (few-shot)')
        for i in range(len(models)):
            ax.text(x[i] - w / 2, b[i] + 1, f"{b[i]:.0f}", ha='center', fontsize=7)
            ax.text(x[i] + w / 2, a[i] + 1, f"{a[i]:.0f}", ha='center', fontsize=7)
    axes[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS, 'before_after.png'), dpi=140); plt.close()
    import shutil
    shutil.copy(os.path.join(RESULTS, 'before_after.png'), os.path.join(FIGS, 'before_after.png'))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
