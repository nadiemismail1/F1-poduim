"""Check your part of the starter project against the reference results.

    python check_my_part.py --member 1      # intent classification and entity extraction
    python check_my_part.py --member 2      # Cypher templates and input validation
    python check_my_part.py --member 3      # prompts and fallback answer (structure checks)
    python check_my_part.py --member 4      # follow-ups, clarification replies, empty results

Needs config.txt (Neo4j, and a Gemini key for member 1) and the loaded graph.
The expected values are in checks/expected.json. A check prints PASS or FAIL with what differed.
"""
import argparse
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
EXPECTED = os.path.join(ROOT, 'checks', 'expected.json')

YEAR_CASES = ["How many wins did Hamilton have at Silverstone before 2020?",
              "How reliable was Williams between 2014 and 2021?",
              "Red Bull points 2010-2013",
              "Vettel's podiums since 2015",
              "Alonso's wins after 2010",
              "How many points did Verstappen score in 2021?",
              "Compare Hamilton and Rosberg in 2014 and 2016",
              "Leclerc podiums from 2019 to 2022",
              "Bottas results prior to 2017",
              "Total career points of Kimi Raikkonen"]

TEMPLATE_CASES = {
    "race_podium": "Who won the 2019 German Grand Prix?",
    "circuit_winners": "Who has won the most races at Monza?",
    "season_poles": "Which driver collected the most pole positions in 2010?",
    "race_fastest_pitstops": "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
    "team_changes": "Who changed team between the 2023 and 2024 seasons?",
    "driver_teammates": "Who were Fernando Alonso's team-mates in 2023?",
}

VALIDATE_CASES = [
    {},                                                           # everything missing
    {"grid_pos": 30},                                             # out of range
    {"grid_pos": 2.5},                                            # not a whole number
    {"grid_pos": "abc"},                                          # not a number
]

FOLLOW_UP_CASES = [  # (previous question, new message)
    ("How many wins did Lewis Hamilton have at Silverstone before 2020?", "What about Max Verstappen?"),
    ("How many wins did Lewis Hamilton have at Silverstone before 2020?", "And in 2021?"),
    ("How many points did Hamilton score in 2019?", "How many poles did he get?"),
    ("How reliable was Williams between 2014 and 2021?", "And their points?"),
    ("How many points did Hamilton score in 2019?", "2021?"),
    ("Hamilton vs Bottas head to head", "Which nation is Losail in?"),
    ("How many wins did Ferrari get in 2022?", "Name the driver with the most victories at Hockenheim"),
    ("How many points did Red Bull score in 2023?", "What is the capital of France?"),
]

PENDING_CASES = [  # (reply, ambiguous mention)
    ("Michael", "Schumacher"), ("2", "Schumacher"), ("Ralf Schumacher", "Schumacher"), ("the third one", "Schumacher"),
    ("Max", "Verstappen"), ("Jos", "Verstappen"), ("1", "Verstappen"), ("no idea", "Verstappen"),
]


def _round(v):
    if isinstance(v, float):
        return round(v, 3)
    if isinstance(v, list):
        return [_round(x) for x in v]
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    return v


def member1(a):
    from f1rag.entities import norm
    out = {'years': {}, 'embedding': {}}
    for t in YEAR_CASES:
        ex = a.index.extract(t)
        out['years'][t] = [ex.year_from, ex.year_to]
    with open(os.path.join(ROOT, 'eval', 'intent_testset.csv'), encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if a.embed is None:
        print("No embedding classifier (GEMINI_API_KEY missing?): the embedding check is skipped.")
        return out
    for r in rows:
        ex = a.index.extract(r['question'])
        out['embedding'][r['question']] = a.embed.predict(r['question'], ex).label
    return out


def member2(a):
    from f1rag.templates import TEMPLATES, params_for
    out = {'templates': {}, 'validate': []}
    exp = _load().get('2', {}).get('slots', {})
    slots_out = {}
    for tid, q in TEMPLATE_CASES.items():
        slots = exp.get(tid)
        if slots is None:                        # generating: take the slots from the full pipeline
            turn = a.handle(q, a.new_state(), call_llm=False)
            assert turn.get('template') == tid, (tid, turn.get('template'))
            slots = turn['slots']
        slots_out[tid] = slots
        rows = a.kg.run(TEMPLATES[tid].cypher, params_for(TEMPLATES[tid], slots))
        out['templates'][tid] = _round(rows)
    out['slots'] = slots_out
    pm = a.podium
    for case in VALIDATE_CASES:
        values = {f: pm.medians[f] for f in pm.features}
        values = {} if not case else {**values, **case}
        out['validate'].append(len(pm.validate(values)))
    return out


def member3(a):
    from f1rag import llm
    rows = [{"driver": "Lewis Hamilton", "starts": 13, "wins": 6, "points": 206.0}]
    problems = []
    for few in (False, True):
        for variant in ('v1', 'v2'):
            system, user = llm.grounded_prompt("How many wins did Hamilton have at Silverstone before 2020?",
                                               "driver_performance", {"driver": "Lewis Hamilton"}, "driver_stats",
                                               "Race starts only.", rows, few, variant)
            tag = f"grounded_prompt(few_shot={few}, variant={variant})"
            if not system.strip():
                problems.append(f"{tag}: empty persona (system prompt)")
            for need in ("Hamilton", "206", "driver_stats", "Race starts only", "Silverstone"):
                if need not in user:
                    problems.append(f"{tag}: the user prompt does not contain {need!r}")
    fb = llm.fallback_answer(rows, 'driver_stats')
    for need in ("Lewis Hamilton", "6", "206"):
        if need not in fb:
            problems.append(f"fallback_answer: {need!r} missing")
    if 'no data' not in llm.fallback_answer([], 'x').lower():
        problems.append("fallback_answer([]) should say there is no data")
    ctx = {'driver': 'Lando Norris', 'race': '2024 Miami Grand Prix', 'model_name': 'Random Forest',
           'probability': 0.7232, 'threshold': 0.8, 'predicted_class': 'not podium', 'base_value': 0.5,
           'features': [{'name': 'grid_pos', 'value': 5, 'meaning': 'starting grid slot'}],
           'positive': [{'name': 'quali_gap_pct', 'pp': 7.2}], 'negative': [{'name': 'drv_starts', 'pp': -1.0}],
           'global_importance': [{'feature': 'grid_pos', 'mean_abs_shap': 0.141, 'direction': 'lower is better'}],
           'kg_facts': {'pre_race_driver_season': [{'points_so_far': 55}]}}
    system, user = llm.explanation_prompt(ctx, True)
    for need in ("72.3", "0.80", "not podium", "quali_gap_pct", "7.2", "drv_starts", "55"):
        if need not in user:
            problems.append(f"explanation_prompt: {need!r} missing")
    if 'cause' not in user.lower():
        problems.append("explanation_prompt: no rule against causal language ('cause')")
    return {'problems': problems}


def member4(a):
    from f1rag.entities import merge_follow_up, slots_from_extraction
    out = {'follow_up': [], 'merge': [], 'pending': [], 'empty': []}
    for prev, new in FOLLOW_UP_CASES:
        st = a.new_state()
        a.handle(prev, st, call_llm=False)
        ex = a.index.extract(new)
        rule = a.rule.predict(new, ex).label
        out['follow_up'].append(bool(a._is_follow_up(new, ex, rule, st['cache'])))
        out['merge'].append(_round(merge_follow_up(st['cache'], slots_from_extraction(ex), ex)))
    for reply, mention in PENDING_CASES:
        ex = a.index.extract(f"How many wins does {mention} have?")
        amb = next((x for x in ex.ambiguous if x['mention'].lower() == mention.lower()), None)
        res = a._resolve_pending(reply, amb) if amb else None
        out['pending'].append(res['name'] if res else None)
    out['empty'] = [a.is_empty('driver_stats', []),
                    a.is_empty('driver_stats', [{'driver': 'X', 'starts': 0, 'wins': 0}]),
                    a.is_empty('driver_stats', [{'driver': 'X', 'starts': 3, 'wins': 0}])]
    return out


def _load():
    if os.path.exists(EXPECTED):
        with open(EXPECTED, encoding='utf-8') as f:
            return json.load(f)
    return {}


def compare(member, got, exp):
    fails = 0
    if member == 3:
        for p in got['problems']:
            print("FAIL", p); fails += 1
        if not fails:
            print("PASS structure checks. Now measure quality: python eval/eval_qa.py (needs API keys).")
        return fails
    for key, val in got.items():
        if key == 'slots':
            continue
        ev = exp.get(key)
        if isinstance(val, dict):
            for k, v in val.items():
                if ev is None or k not in ev:
                    continue
                ok = v == ev[k]
                if key == 'templates' and not ok and v and ev[k]:
                    cols_ok = set(v[0]) == set(ev[k][0])
                    print(f"FAIL {key}/{k}: " + ("same columns, different rows" if cols_ok else
                          f"columns {sorted(v[0])} vs expected {sorted(ev[k][0])}"))
                elif not ok:
                    print(f"FAIL {key}/{k}: got {str(v)[:150]} | expected {str(ev[k])[:150]}")
                fails += not ok
            if key == 'embedding' and ev:
                agree = sum(val.get(k) == ev[k] for k in ev)
                print(f"embedding classifier agrees with the reference on {agree}/{len(ev)} test questions")
        else:
            for i, (v, e) in enumerate(zip(val, ev or [])):
                if v != e:
                    print(f"FAIL {key}[{i}]: got {str(v)[:150]} | expected {str(e)[:150]}"); fails += 1
    print("PASS" if not fails else f"{fails} check(s) failed")
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', type=int, required=True, choices=[1, 2, 3, 4])
    ap.add_argument('--generate', action='store_true', help=argparse.SUPPRESS)   # used once on the reference code
    args = ap.parse_args()
    from f1rag.pipeline import Assistant
    a = Assistant(log_path=os.path.join(ROOT, 'logs', 'check_turns.jsonl'))
    try:
        got = {1: member1, 2: member2, 3: member3, 4: member4}[args.member](a)
    except NotImplementedError as e:
        print(f"NOT DONE YET: {e}")
        print("If this TODO belongs to another member, this check needs their part first "
              "(Member 1's EntityIndex._years is used by every check).")
        sys.exit(1)
    if args.generate:
        data = _load()
        data[str(args.member)] = got
        os.makedirs(os.path.dirname(EXPECTED), exist_ok=True)
        with open(EXPECTED, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=1, ensure_ascii=False, default=str)
        print("expected values written for member", args.member)
        return
    sys.exit(1 if compare(args.member, got, _load().get(str(args.member), {})) else 0)


if __name__ == '__main__':
    main()
