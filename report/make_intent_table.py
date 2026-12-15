"""Builds report/intent_table.md: intents, entities needed, one example phrasing, template, result (live)."""
import os, json
from f1rag.pipeline import Assistant
from f1rag.templates import TEMPLATES

EX = [
    ('driver_performance', 'driver (+ optional season/range, circuit or Grand Prix)', 'How many wins did Hamilton have at Silverstone before 2020?'),
    ('constructor_performance', 'constructor (+ optional season/range)', 'How often did Williams cars fail to finish between 2018 and 2020?'),
    ('head_to_head', 'two drivers (+ optional team, season/range)', 'Vettel or Leclerc - who led the intra-team battle in 2019?'),
    ('race_facts', 'Grand Prix or circuit + season, or a circuit', 'Who won the 2019 German Grand Prix?'),
    ('qualifying_grid', 'driver, or race + season, or season', 'Which driver collected the most pole positions in 2010?'),
    ('pit_stops', 'race + season, or driver, or season', 'What was the fastest pit stop at the 2023 Qatar Grand Prix?'),
    ('season_history', 'season (or two seasons for team changes)', 'Who changed team between the 2023 and 2024 seasons?'),
    ('driver_profile', 'driver (+ optional season for team-mates)', 'How old is Fernando Alonso?'),
    ('podium_prediction', 'driver + race (+ optional pre-race values)', 'Predict Norris at the 2024 Miami Grand Prix starting 3rd'),
    ('out_of_scope', 'none', 'Which tyre compound did Hamilton use in Monaco 2019?'),
]
KEEP = 4
a = Assistant(use_embeddings=True)
lines = ['| Intent | Entities needed | Example phrasing | Template(s) | Result of the matching template (live) |',
         '|---|---|---|---|---|']
for intent, ents, q in EX:
    st = a.new_state()
    t = a.handle(q, st, call_llm=False)
    tpls = ', '.join(sorted({k for k, v in TEMPLATES.items() if v.intent == intent})) or 'none'
    if t['kind'] == 'answer':
        rows = t['rows']
        cols = list(rows[0].keys())
        short = [{k: r[k] for k in cols[:7]} for r in rows[:3]]
        res = f"`{t['template']}`: " + json.dumps(short, ensure_ascii=False)[:330] + (f" (+{len(rows) - 3} rows)" if len(rows) > 3 else '')
    elif t['kind'] == 'prediction':
        p = t['prediction']
        res = 'pre-filled form: ' + ', '.join(f"{k}={v['value']} ({v['source']})" for k, v in list(p['values'].items())[:6]) + ' ...'
    else:
        res = f"{t['kind']}: {t['message'][:120]}..."
    assert t['intent'] == intent, (q, t['intent'])
    lines.append(f"| {intent} | {ents} | {q} | {tpls} | {res.replace('|', '/')} |")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'intent_table.md')
open(out, 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
