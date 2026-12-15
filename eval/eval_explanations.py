"""
Explanation evaluation (brief sections 4 and 5): >= 5 cases incl. a predicted podium and a predicted non-podium.

For each case (driver + race from the Milestone 1 test seasons 2022-2024):
  saved MS1 model -> pre-race features from the MS1 CSVs -> probability / class -> live SHAP + LIME ->
  explanation context built exactly like app.run_prediction (same filters and fields) -> each model writes the
  explanation (zero-shot and few-shot).

Explanation fidelity (automatic, per answer; each part 0/1, fidelity = mean of the parts):
  prob_ok        the probability is stated (as given, % with 0-1 decimals or 0.xxx, +-0.5 pp)
  class_ok       the predicted class is stated correctly (podium vs not podium)
  features_ok    share of the top-2 positive and top-2 negative SHAP features (pp >= 0.05) that are mentioned
                 (plain-language synonyms) in a sentence with the correct direction word
  no_causal      no causal wording (causes, leads to, guarantees, because of, results in, ...)
  no_leak        the actual race result is not mentioned
Also per case: SHAP vs LIME agreement = overlap of the top-3 features by |contribution| (and sign agreement).

  python eval/eval_explanations.py
"""
import os
import re
import sys
import json

import numpy as np
import pandas as pd

from f1rag import config
from f1rag.pipeline import Assistant
from f1rag.predict import FEATURE_SPECS
from f1rag.llm import explanation_prompt, MODELS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_common import RESULTS, FIGS, EVAL_MODELS, Runner, run_jobs, CAUSAL_RE, causal_hits, norm, numbers_in, latency_stats, pct

HERE = os.path.dirname(os.path.abspath(__file__))
CASES_FILE = os.path.join(HERE, 'explain_cases.json')

CASES = [
    dict(id='E1', driver='Max Verstappen', gp='Monaco Grand Prix', year=2023, why='highest probability in 2022-24 (pole)'),
    dict(id='E2', driver='Charles Leclerc', gp='Spanish Grand Prix', year=2022, why='predicted podium from pole, retired (false positive)'),
    dict(id='E3', driver='Charles Leclerc', gp='Monaco Grand Prix', year=2024, why='home race, pole'),
    dict(id='E4', driver='Lando Norris', gp='Miami Grand Prix', year=2024, why='borderline just below the 0.80 threshold (actually won)'),
    dict(id='E5', driver='Fernando Alonso', gp='Bahrain Grand Prix', year=2023, why='mid probability, podium from P5'),
    dict(id='E6', driver='George Russell', gp='Australian Grand Prix', year=2022, why='non-podium prediction that ended on the podium'),
    dict(id='E7', driver='Nico Hülkenberg', gp='Saudi Arabian Grand Prix', year=2022, why='very low probability (back of the grid)'),
]

SYN = {
    'grid_pos': [r'grid', r'start(ing)? (position|slot|spot)', r'starts? (from|on|in)', r'pole', r'front row', r'P\d'],
    'pitlane_start': [r'pit[- ]?lane'],
    'quali_gap_pct': [r'qualif\w* gap', r'gap to pole', r'off (the )?pole', r'qualifying (pace|lap|speed|time|deficit|margin)',
                      r'slower than (the )?pole', r'pole lap', r'qualif\w*'],
    'grid_minus_quali': [r'penalt', r'grid minus', r'promot', r'grid (versus|vs|compared)'],
    'drv_podium_5': [r'(his|her|driver\W?s|own|recent|personal) (\w+ ){0,3}podiums?', r'podiums? in (his|the) (last|previous|recent)',
                     r'recent podium', r'podium (form|record|share)', r'last (five|5) (starts|races)'],
    'drv_finish_5': [r'finish(ed|ing)? (record|rate|share)', r'reliab', r'finished (all|every|each)', r'classified'],
    'drv_starts': [r'experience', r'career starts', r'starts? (in his career|so far)', r'veteran', r'number of (earlier|previous) starts'],
    'con_podium_5': [r'team\W?s? (\w+ ){0,3}podium', r'constructor\W?s? (\w+ ){0,3}podium', r'team (form|record)',
                     r'(car|team) (has|had) (been )?(on|reached)', r'team.{0,40}podium'],
    'con_mech_10': [r'mechanical', r'failure', r'reliab'],
    'drv_rank_before': [r'(driver|his|championship|drivers\W?) (championship )?(position|standing|rank)', r'championship',
                        r'standings', r'in the title'],
    'con_rank_before': [r'constructors?\W? (championship )?(position|standing|rank)', r'constructors\W? championship',
                        r'team\W?s? (championship )?(position|standing|rank)'],
    'home_race': [r'home'],
}
UP = r"(up|rais|increas|boost|add|help|positive|\+|higher|lift|in (his|her) favou?r|support|strengthen|improv|best|strong)"
DOWN = r"(down|lower|reduc|cost|pull|drag|decreas|negative|hurt|minus|weigh|penal|weak|against|subtract|limit|dent|-\s?\d)"
NOT_PODIUM = re.compile(r"(not (a |on the )?podium|no podium|non-podium|below (the |its |the model's )?(0\.8|threshold|cut)|"
                        r"\"not podium\"|predicts? (that )?(he|she|the driver)? ?(will )?not|not (finish|predict)|"
                        r"short of (the )?(0\.8|threshold)|under (the |its )?(0\.8|threshold)|misses|falls short)", re.I)
PODIUM = re.compile(r"(predict\w* (a |the )?\"?podium|above (the |its |our )?(\w+\W+){0,3}(0\.8|80 ?%|threshold)|"
                    r"clears? (the |its )?(\w+\W+){0,3}(0\.8|80 ?%|threshold)|exceeds? (the |its )?(\w+\W+){0,3}(0\.8|80 ?%|threshold)|"
                    r"\"podium\"|class(ified)?:? podium|class(ification)? (is |of )?\"?podium|over (the |its )?(0\.8|threshold)|"
                    r"(is|as) (a )?podium|(will|to) finish on the podium)", re.I)
LEAK = re.compile(r"(actually (won|finished|retired|took|crossed|ended|came)|in reality|went on to|ended up|in the end|"
                  r"really finished|real result|retired from the race|won the race|took the win)", re.I)


def sentences(text):
    return re.split(r"(?<=[.!?;])\s+|\n+", text)


def mentioned_with_direction(feature, text, sign):
    pats = [re.compile(p, re.I) for p in SYN.get(feature, [])] + [re.compile(re.escape(feature), re.I)]
    dir_re = re.compile(UP if sign > 0 else DOWN, re.I)
    found = False
    for s in sentences(text):
        if any(p.search(s) for p in pats):
            found = True
            if dir_re.search(s):
                return True, True
    return found, False


def prob_stated(p, text):
    targets = {round(p * 100, 1), round(p * 100), round(p, 3), round(p, 2)}
    return any(any(abs(n - t) <= 0.5 if t > 1 else abs(n - t) <= 0.005 for t in targets) for n in numbers_in(text))


def class_stated(podium, text):
    text = str(text).replace('*', '').replace('\u2019', "'")
    neg = bool(NOT_PODIUM.search(text))
    if podium:
        return bool(PODIUM.search(text)) and not neg
    return neg


def fidelity(case, text):
    if not text:
        return None
    r = {'prob_ok': int(prob_stated(case['probability'], text)),
         'class_ok': int(class_stated(case['podium'], text))}
    checks = [(c['name'], +1) for c in case['positive'][:2]] + [(c['name'], -1) for c in case['negative'][:2]]
    hits, mention_only = [], []
    for f, sgn in checks:
        m, d = mentioned_with_direction(f, text, sgn)
        hits.append(int(m and d)); mention_only.append(int(m))
    r['features_ok'] = float(np.mean(hits)) if hits else 1.0
    r['features_mentioned'] = float(np.mean(mention_only)) if mention_only else 1.0
    causal = causal_hits(text)          # negated disclaimers ('not causes') are not counted
    r['no_causal'] = int(not causal)
    r['causal_words'] = '; '.join(sorted({c[0] if isinstance(c, tuple) else c for c in causal}))
    r['no_causal_strict'] = int(not CAUSAL_RE.search(text))   # first version: any causal word, even negated
    r['no_leak'] = int(not LEAK.search(text))
    r['fidelity'] = round(float(np.mean([r['prob_ok'], r['class_ok'], r['features_ok'], r['no_causal'], r['no_leak']])), 3)
    return r


def lime_feature(cond, features):
    for f in sorted(features, key=len, reverse=True):
        if re.search(r"(^|[\s<>=])" + re.escape(f) + r"($|[\s<>=])", cond):
            return f
    return None


def build_case(asst, idx, c):
    pm = asst.podium
    drv = [d for d in idx.drivers if norm(d['name']) == norm(c['driver'])]
    drv = max(drv, key=lambda d: d['starts'])
    race = idx.find_race(c['gp'], c['year'])[0]
    values, info = pm.prefill(drv['id'], race)
    vals = {k: v['value'] for k, v in values.items()}
    pred = pm.predict(vals)
    X = pred['row']
    sv = pm.shap_local(X)
    pos, neg = pm.contributions(sv, top=3)
    pos = [x for x in pos if abs(x['pp']) >= 0.05]          # same filter as the app
    neg = [x for x in neg if abs(x['pp']) >= 0.05]
    lime_exp = pm.lime_local(X)
    constructor_id = info.get('constructor_id')
    kg_facts, _ = asst.pre_race_facts(drv['id'], race, constructor_id)
    xs = [float(v) for v in X.values[0]]
    ctx = {'driver': drv['name'],
           'race': f"{race['year']} {race['name']} (round {race['round']}, {race['date']})",
           'model_name': 'Random Forest (tuned, Milestone 1)', 'probability': pred['probability'],
           'threshold': pred['threshold'], 'predicted_class': 'podium' if pred['podium'] else 'not podium',
           'base_value': float(sv.base_values),
           'features': [{'name': f, 'value': round(x, 3), 'meaning': FEATURE_SPECS[f]['meaning']}
                        for f, x in zip(pm.features, xs)],
           'positive': pos, 'negative': neg, 'global_importance': pm.global_shap[:5], 'kg_facts': kg_facts}
    shap_top = [f for f, _ in sorted(zip(pm.features, sv.values), key=lambda t: -abs(t[1]))[:3]]
    shap_sign = dict(zip(pm.features, np.sign(sv.values)))
    lime_list = lime_exp.as_list()
    lime_top = []
    lime_sign = {}
    for cond, w in sorted(lime_list, key=lambda t: -abs(t[1])):
        f = lime_feature(cond, pm.features)
        if f and f not in lime_top:
            lime_top.append(f); lime_sign[f] = np.sign(w)
    lime_top = lime_top[:3]
    overlap = len(set(shap_top) & set(lime_top))
    sign_agree = [int(shap_sign[f] == lime_sign[f]) for f in set(shap_top) & set(lime_top)]
    actual = asst.actual_result(drv['id'], race)
    return {**c, 'driver_id': drv['id'], 'race_id': race['id'], 'probability': round(pred['probability'], 4),
            'podium': bool(pred['podium']), 'threshold': pred['threshold'], 'base_value': round(float(sv.base_values), 4),
            'inputs': vals, 'input_sources': {k: v['source'] for k, v in values.items()},
            'positive': pos, 'negative': neg, 'shap_top3': shap_top, 'lime_top3': lime_top,
            'lime': [[a, round(float(b), 4)] for a, b in lime_list], 'shap_lime_top3_overlap': overlap,
            'shap_lime_sign_agreement': float(np.mean(sign_agree)) if sign_agree else None,
            'actual': actual, 'kg_facts': kg_facts, 'ctx': ctx}


def main():
    cfg = config.load()
    asst = Assistant(cfg, use_embeddings=False, llm_cache=False, log_path=os.path.join(RESULTS, 'eval_turns.jsonl'))
    cases = [build_case(asst, asst.index, c) for c in CASES]
    with open(CASES_FILE, 'w', encoding='utf-8') as f:
        json.dump(cases, f, ensure_ascii=False, indent=1, default=str)
    for c in cases:
        print(c['id'], c['driver'], c['year'], c['gp'], c['probability'], 'podium' if c['podium'] else 'not podium',
              'actual:', (c['actual'] or {}).get('finish_position'), 'SHAP', c['shap_top3'], 'LIME', c['lime_top3'])
    runner = Runner(cfg['GEMINI_API_KEY'], groq_key=cfg.get('GROQ_API_KEY'))
    jobs = []
    for c in cases:
        for few in (False, True):
            system, user = explanation_prompt(c['ctx'], few_shot=few)
            for m in EVAL_MODELS:
                jobs.append({'case': c, 'model': m, 'shot': 'few' if few else 'zero', 'system': system, 'user': user})
    run_jobs(runner, jobs)
    rows = []
    for j in jobs:
        c, o = j['case'], j['out']
        text = (o.get('text') or '') if not o.get('error') else ''
        fid = fidelity(c, text) if text else None
        rows.append({'case': c['id'], 'driver': c['driver'], 'race': f"{c['year']} {c['gp']}",
                     'probability': c['probability'], 'predicted': 'podium' if c['podium'] else 'not podium',
                     'actual_finish': (c['actual'] or {}).get('finish_position'), 'model': j['model'], 'shot': j['shot'],
                     'api_error': not bool(text), 'error_text': (o.get('error') or '')[:160],
                     'latency_s': o.get('latency_s'), 'input_tokens': o.get('input_tokens'),
                     'output_tokens': o.get('output_tokens'), **(fid or {}), 'explanation': text,
                     'shap_lime_top3_overlap': c['shap_lime_top3_overlap']})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, 'explanation_results.csv'), index=False)
    summ = {'n_cases': len(cases),
            'cases': [{k: c[k] for k in ('id', 'driver', 'gp', 'year', 'why', 'probability', 'podium', 'shap_top3',
                                         'lime_top3', 'shap_lime_top3_overlap', 'shap_lime_sign_agreement')} |
                      {'actual_finish': (c['actual'] or {}).get('finish_position')} for c in cases],
            'shap_lime_mean_top3_overlap': round(float(np.mean([c['shap_lime_top3_overlap'] for c in cases])), 2),
            'models': {}}
    for (m, shot), g in df.groupby(['model', 'shot']):
        ok = g[~g.api_error]
        summ['models'][f"{m}|{shot}"] = {
            'model': m, 'label': MODELS[m]['label'], 'shot': shot, 'n': int(len(g)), 'api_errors': int(g.api_error.sum()),
            **({k: pct(ok[k].mean()) for k in ('fidelity', 'prob_ok', 'class_ok', 'features_ok', 'features_mentioned',
                                               'no_causal', 'no_leak')} if len(ok) else {}),
            'latency_s': latency_stats(list(ok.latency_s.dropna())),
            'mean_output_tokens': round(float(ok.output_tokens.mean()), 1) if len(ok) else None}
    with open(os.path.join(RESULTS, 'explanation_summary.json'), 'w') as f:
        json.dump(summ, f, indent=1, default=str)
    # figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models = [m for m in EVAL_MODELS]
    x = np.arange(len(models)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    z = [summ['models'].get(f"{m}|zero", {}).get('fidelity', 0) or 0 for m in models]
    fw = [summ['models'].get(f"{m}|few", {}).get('fidelity', 0) or 0 for m in models]
    ax.bar(x - w / 2, z, w, label='zero-shot', color='#BBBBBB'); ax.bar(x + w / 2, fw, w, label='few-shot', color='#4C72B0')
    for i in range(len(models)):
        ax.text(x[i] - w / 2, z[i] + 1, f"{z[i]:.0f}", ha='center', fontsize=8)
        ax.text(x[i] + w / 2, fw[i] + 1, f"{fw[i]:.0f}", ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([MODELS[m]['label'] for m in models], rotation=15, fontsize=8)
    ax.set_ylim(0, 105); ax.set_ylabel('explanation fidelity (%)'); ax.legend(fontsize=8)
    ax.set_title(f'Explanation fidelity ({len(cases)} cases)')
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS, 'explanation_fidelity.png'), dpi=140); plt.close()
    import shutil
    shutil.copy(os.path.join(RESULTS, 'explanation_fidelity.png'), os.path.join(FIGS, 'explanation_fidelity.png'))
    print(json.dumps(summ['models'], indent=1))


if __name__ == '__main__':
    main()
