"""
Builds eval/qa_testset.json: the QA test set (brief section 5).

Each item: id, session (items of one session run in order on one chat state), turn, question,
expected kind (answer / refusal / clarify / empty), expected intent, expected template, expected key
entities (by name, resolved to graph ids here) and the GOLD answer.

Gold answer = the result rows of the EXPECTED template run with the EXPECTED parameters at evaluation time
(independently of the pipeline's own classification / extraction), plus a short list of gold key facts
(numbers / names) taken programmatically from those rows (the `facts` spec says which cells).

Run:  python eval/build_qa_testset.py
"""
import os
import json
import datetime

from f1rag.kg import KG
from f1rag.entities import EntityIndex, norm
from f1rag.templates import TEMPLATES, params_for

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'qa_testset.json')

# facts spec: list of (row_index, column). row_index '*' = that column in every row (names of a list answer).
ITEMS = [
    # ---- session S01: follow-ups (driver -> another driver -> another season -> another intent)
    dict(session='S01', question="How many wins did Lewis Hamilton have at Silverstone before 2020?", kind='answer',
         intent='driver_performance', template='driver_stats',
         slots=dict(driver='Lewis Hamilton', circuit='Silverstone Circuit', year_to=2019), facts=[(0, 'wins')],
         tags=['follow-up session start']),
    dict(session='S01', question="What about Max Verstappen?", kind='answer', intent='driver_performance',
         template='driver_stats', slots=dict(driver='Max Verstappen', circuit='Silverstone Circuit', year_to=2019),
         facts=[(0, 'wins')], tags=['follow-up: new driver, cached circuit + season']),
    dict(session='S01', question="And in 2021?", kind='answer', intent='driver_performance', template='driver_stats',
         slots=dict(driver='Max Verstappen', circuit='Silverstone Circuit', year_from=2021, year_to=2021),
         facts=[(0, 'wins')], tags=['follow-up: new season only']),
    dict(session='S01', question="How many poles did he get?", kind='answer', intent='qualifying_grid',
         template='driver_qualifying',
         slots=dict(driver='Max Verstappen', circuit='Silverstone Circuit', year_from=2021, year_to=2021),
         facts=[(0, 'pole_positions')], tags=['follow-up: pronoun, new intent']),
    # ---- S02: ambiguous surname -> clarification -> answer
    dict(session='S02', question="How many podiums did Schumacher get?", kind='clarify', intent='driver_performance',
         template=None, slots={}, facts=[], tags=['ambiguous name']),
    dict(session='S02', question="Michael", kind='answer', intent='driver_performance', template='driver_stats',
         slots=dict(driver='Michael Schumacher'), facts=[(0, 'podiums')], tags=['answer to clarification']),
    # ---- S03: constructor + follow-ups
    dict(session='S03', question="How many points did Ferrari score in 2018?", kind='answer',
         intent='constructor_performance', template='constructor_stats',
         slots=dict(constructor='Ferrari', year_from=2018, year_to=2018), facts=[(0, 'points')]),
    dict(session='S03', question="What about their reliability?", kind='answer', intent='constructor_performance',
         template='constructor_reliability', slots=dict(constructor='Ferrari', year_from=2018, year_to=2018),
         facts=[(0, 'reliability'), (0, 'car_starts')], tags=['follow-up: pronoun "their"']),
    dict(session='S03', question="And McLaren?", kind='answer', intent='constructor_performance',
         template='constructor_reliability', slots=dict(constructor='McLaren', year_from=2018, year_to=2018),
         facts=[(0, 'reliability'), (0, 'car_starts')], tags=['follow-up: new team, same question']),
    dict(session='S04', question="How many one-two finishes did Mercedes have in 2015?", kind='answer',
         intent='constructor_performance', template='constructor_stats',
         slots=dict(constructor='Mercedes', year_from=2015, year_to=2015), facts=[(0, 'one_two_finishes')]),
    dict(session='S05', question="What made Haas cars retire in 2019?", kind='answer', intent='constructor_performance',
         template='constructor_reliability', slots=dict(constructor='Haas F1 Team', year_from=2019, year_to=2019),
         facts=[(0, 'top_retirement_causes')]),
    # ---- head to head
    dict(session='S06', question="Vettel or Leclerc - who finished ahead more often in 2019?", kind='answer',
         intent='head_to_head', template='h2h_teammates',
         slots=dict(driver='Sebastian Vettel', driver_b='Charles Leclerc', year_from=2019, year_to=2019),
         facts=[(0, 'driver_a_ahead'), (0, 'driver_b_ahead')]),
    dict(session='S07', question="Hamilton vs Rosberg head to head", kind='answer', intent='head_to_head',
         template='h2h_teammates', slots=dict(driver='Lewis Hamilton', driver_b='Nico Rosberg'),
         facts=[(0, 'driver_a_ahead'), (0, 'driver_b_ahead')]),
    dict(session='S08', question="Who finished ahead more often, Norris or Ricciardo at McLaren?", kind='answer',
         intent='head_to_head', template='h2h_teammates',
         slots=dict(driver='Lando Norris', driver_b='Daniel Ricciardo', constructor='McLaren'),
         facts=[(0, 'driver_a_ahead'), (0, 'driver_b_ahead')]),
    dict(session='S09', question="Hamilton vs Alonso in 2015", kind='answer', intent='head_to_head',
         template='h2h_all_races',
         slots=dict(driver='Lewis Hamilton', driver_b='Fernando Alonso', year_from=2015, year_to=2015),
         facts=[(0, 'driver_a_ahead'), (0, 'driver_b_ahead')], tags=['never team-mates -> all-races fallback']),
    dict(session='S10', question="Ayrton Senna versus Max Verstappen", kind='empty', intent='head_to_head',
         template='h2h_all_races', slots=dict(driver='Ayrton Senna', driver_b='Max Verstappen'), facts=[],
         tags=['empty result: never raced together']),
    # ---- race and circuit facts
    dict(session='S11', question="Who won the 2019 German Grand Prix?", kind='answer', intent='race_facts',
         template='race_podium', slots=dict(gp_name='German Grand Prix', year_from=2019, year_to=2019),
         facts=[(0, 'driver')]),
    dict(session='S12', question="Which country is Suzuka in?", kind='answer', intent='race_facts',
         template='circuit_profile', slots=dict(circuit='Suzuka Circuit'), facts=[(0, 'country')]),
    dict(session='S13', question="Who has won the most races at Hockenheim?", kind='answer', intent='race_facts',
         template='circuit_winners', slots=dict(circuit='Hockenheimring'), facts=[(0, 'driver'), (0, 'wins')]),
    dict(session='S14', question="Who was on the podium at the 2021 Abu Dhabi Grand Prix?", kind='answer',
         intent='race_facts', template='race_podium',
         slots=dict(gp_name='Abu Dhabi Grand Prix', year_from=2021, year_to=2021), facts=[('*', 'driver')]),
    dict(session='S15', question="Who won the race?", kind='clarify', intent='race_facts', template='race_podium',
         slots={}, facts=[], tags=['missing slot -> ask']),
    dict(session='S15', question="The 2021 Monaco Grand Prix", kind='answer', intent='race_facts',
         template='race_podium', slots=dict(gp_name='Monaco Grand Prix', year_from=2021, year_to=2021),
         facts=[(0, 'driver')], tags=['follow-up fills the missing slot']),
    # ---- qualifying and grid
    dict(session='S16', question="Which driver started from pole at the 2018 Mexican Grand Prix?", kind='answer',
         intent='qualifying_grid', template='race_qualifying',
         slots=dict(gp_name='Mexican Grand Prix', year_from=2018, year_to=2018), facts=[(0, 'driver')]),
    dict(session='S17', question="How many pole positions did Hamilton get in 2019?", kind='answer',
         intent='qualifying_grid', template='driver_qualifying',
         slots=dict(driver='Lewis Hamilton', year_from=2019, year_to=2019), facts=[(0, 'pole_positions')]),
    dict(session='S18', question="Who had the most poles in 2023?", kind='answer', intent='qualifying_grid',
         template='season_poles', slots=dict(year_from=2023, year_to=2023),
         facts=[(0, 'driver'), (0, 'pole_positions')]),
    dict(session='S19', question="Which driver gained the most places from the grid at the 2023 Miami Grand Prix?",
         kind='answer', intent='qualifying_grid', template='grid_gains',
         slots=dict(gp_name='Miami Grand Prix', year_from=2023, year_to=2023),
         facts=[(0, 'driver'), (0, 'places_gained')]),
    # ---- pit stops
    dict(session='S20', question="What was the fastest pit stop at the 2023 Qatar Grand Prix?", kind='answer',
         intent='pit_stops', template='race_fastest_pitstops',
         slots=dict(gp_name='Qatar Grand Prix', year_from=2023, year_to=2023),
         facts=[(0, 'driver'), (0, 'duration_seconds')]),
    dict(session='S21', question="How many stops did Leclerc make on average per race in 2022?", kind='answer',
         intent='pit_stops', template='driver_pitstops',
         slots=dict(driver='Charles Leclerc', year_from=2022, year_to=2022), facts=[(0, 'avg_stops_per_race')]),
    dict(session='S22', question="Which team had the quickest pit stops in 2021?", kind='answer', intent='pit_stops',
         template='season_team_pitstops', slots=dict(year_from=2021, year_to=2021), facts=[(0, 'constructor')]),
    dict(session='S23', question="Average number of stops per driver at the 2019 Monaco Grand Prix", kind='answer',
         intent='pit_stops', template='race_pitstop_summary',
         slots=dict(gp_name='Monaco Grand Prix', year_from=2019, year_to=2019), facts=[(0, 'avg_stops_per_driver')]),
    dict(session='S24', question="How many pit stops did Lewis Hamilton make in 2005?", kind='empty',
         intent='pit_stops', template='driver_pitstops',
         slots=dict(driver='Lewis Hamilton', year_from=2005, year_to=2005), facts=[],
         tags=['empty result: no pit-stop data before 2011 (and no starts in 2005)']),
    dict(session='S25', question="What was the fastest pit stop at the 2005 Monaco Grand Prix?", kind='empty',
         intent='pit_stops', template='race_fastest_pitstops',
         slots=dict(gp_name='Monaco Grand Prix', year_from=2005, year_to=2005), facts=[],
         tags=['empty result: no pit-stop data before 2011']),
    # ---- season and history
    dict(session='S26', question="Who scored the most points in 2012?", kind='answer', intent='season_history',
         template='season_driver_standings', slots=dict(year_from=2012, year_to=2012),
         facts=[(0, 'driver'), (0, 'points')]),
    dict(session='S27', question="Which constructor scored the most points in 2010?", kind='answer',
         intent='season_history', template='season_constructor_standings', slots=dict(year_from=2010, year_to=2010),
         facts=[(0, 'constructor'), (0, 'points')]),
    dict(session='S28', question="Which drivers changed teams between 2020 and 2021?", kind='answer',
         intent='season_history', template='team_changes', slots=dict(year_from=2020, year_to=2021),
         facts=[('*', 'driver')]),
    dict(session='S29', question="How many races were held in 2016?", kind='answer', intent='season_history',
         template='season_overview', slots=dict(year_from=2016, year_to=2016), facts=[(0, 'races')]),
    # ---- driver profile
    dict(session='S30', question="What nationality is Max Verstappen?", kind='answer', intent='driver_profile',
         template='driver_bio', slots=dict(driver='Max Verstappen'), facts=[(0, 'nationality')]),
    dict(session='S31', question="When was Charles Leclerc born?", kind='answer', intent='driver_profile',
         template='driver_bio', slots=dict(driver='Charles Leclerc'), facts=[(0, 'date_of_birth')]),
    dict(session='S32', question="Who were Ricciardo's team-mates in 2019?", kind='answer', intent='driver_profile',
         template='driver_teammates', slots=dict(driver='Daniel Ricciardo', year_from=2019, year_to=2019),
         facts=[('*', 'teammate')]),
    dict(session='S33', question="Which teams has Fernando Alonso driven for?", kind='answer', intent='driver_profile',
         template='driver_bio', slots=dict(driver='Fernando Alonso'), facts=[(0, 'teams')]),
    # ---- empty: a driver at a circuit he never raced
    dict(session='S34', question="How many wins did Lando Norris have at Sepang?", kind='empty',
         intent='driver_performance', template='driver_stats',
         slots=dict(driver='Lando Norris', circuit='Sepang International Circuit'), facts=[],
         tags=['empty result: never raced there']),
    # ---- ambiguous + follow-up in the same session
    dict(session='S35', question="How many wins did Senna have?", kind='clarify', intent='driver_performance',
         template=None, slots={}, facts=[], tags=['ambiguous name']),
    dict(session='S35', question="Ayrton", kind='answer', intent='driver_performance', template='driver_stats',
         slots=dict(driver='Ayrton Senna'), facts=[(0, 'wins')], tags=['answer to clarification']),
    dict(session='S35', question="And his podiums at Monaco?", kind='answer', intent='driver_performance',
         template='driver_stats', slots=dict(driver='Ayrton Senna', circuit='Circuit de Monaco'),
         facts=[(0, 'podiums')], tags=['follow-up after a clarification']),
    # ---- out of scope (refused before retrieval)
    dict(session='S36', question="What will the weather be at the next race?", kind='refusal', intent='out_of_scope',
         template=None, slots={}, facts=[]),
    dict(session='S37', question="Which tyre compound did Hamilton use in Monaco 2019?", kind='refusal',
         intent='out_of_scope', template=None, slots={}, facts=[]),
    dict(session='S38', question="Who won the 2022 sprint race in Brazil?", kind='refusal', intent='out_of_scope',
         template=None, slots={}, facts=[]),
    dict(session='S39', question="How much does Verstappen earn?", kind='refusal', intent='out_of_scope',
         template=None, slots={}, facts=[]),
    dict(session='S40', question="What is the capital of France?", kind='refusal', intent='out_of_scope',
         template=None, slots={}, facts=[]),
    dict(session='S01', question="What was his salary that year?", kind='refusal', intent='out_of_scope',
         template=None, slots={}, facts=[], tags=['out-of-scope follow-up: cache must stay untouched']),
]


def resolve(idx, slots):
    out = {}
    for k, v in slots.items():
        if k in ('driver', 'driver_b'):
            ds = idx.by_full[norm(v)]
            d = max(ds, key=lambda x: x['starts'])
            out[k] = {'id': d['id'], 'name': d['name']}
        elif k == 'constructor':
            c = [c for c in idx.constructors if c['name'] == v]
            assert c, v
            out[k] = {'id': c[0]['id'], 'name': c[0]['name']}
        elif k == 'circuit':
            c = [c for c in idx.circuits if c['name'] == v]
            assert c, v
            out[k] = {'id': c[0]['id'], 'name': c[0]['name']}
        else:
            out[k] = v
    return out


def facts_from(rows, spec):
    facts = []
    for ri, col in spec:
        rs = rows if ri == '*' else rows[ri:ri + 1]
        for r in rs:
            v = r.get(col)
            if isinstance(v, list):
                if col == 'teams':
                    facts += [x.split(' (')[0] for x in v]
                elif col == 'top_retirement_causes':
                    facts += [x.split(' (')[0] for x in v]
                else:
                    facts += v
            elif v is not None:
                facts.append(v)
    return facts


def main():
    kg = KG()
    idx = EntityIndex(kg)
    items, turn_no = [], {}
    for i, it in enumerate(ITEMS, 1):
        it = dict(it)
        it['id'] = f"Q{i:02d}"
        turn_no[it['session']] = turn_no.get(it['session'], 0) + 1
        it['turn'] = turn_no[it['session']]
        it['slots'] = resolve(idx, it['slots'])
        it['facts_spec'] = it.pop('facts')
        it.setdefault('tags', [])
        rows = []
        if it['template'] and it['kind'] in ('answer', 'empty'):
            tm = TEMPLATES[it['template']]
            rows = kg.run(tm.cypher, params_for(tm, it['slots']))
        it['gold_rows'] = rows
        it['gold_facts'] = facts_from(rows, it['facts_spec']) if it['kind'] == 'answer' else []
        if it['kind'] == 'answer':
            assert rows and it['gold_facts'], (it['id'], it['question'], rows)
        items.append(it)
    meta = {'built': datetime.datetime.now().isoformat(timespec='seconds'), 'n_items': len(items),
            'note': 'gold_rows = expected template run with the expected parameters at build time'}
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump({'meta': meta, 'items': items}, f, ensure_ascii=False, indent=1, default=str)
    from collections import Counter
    print(len(items), 'items;', Counter(i['kind'] for i in items), Counter(i['intent'] for i in items))
    for it in items:
        print(it['id'], it['session'], it['turn'], it['kind'], it['template'], it['gold_facts'][:6])


if __name__ == '__main__':
    main()
