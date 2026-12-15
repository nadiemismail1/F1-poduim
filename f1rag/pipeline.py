"""
The chat pipeline (brief sections 1-3 put together). One call of Assistant.handle() = one turn:

  message
    -> pending clarification?  (the user answers "which Schumacher?" -> the original question is re-run)
    -> entity extraction (EntityIndex, from the graph)
    -> intent: rule-based classifier first; if it finds nothing, embedding similarity ("hybrid")
       a follow-up ("What about Norris?", "And in 2021?", "his poles?") keeps the cached intent / slots
    -> out of scope                -> fixed refusal, no retrieval, cache untouched
    -> unclear                     -> ask to rephrase, cache untouched
    -> ambiguous entity            -> ask which one (candidates from the graph)
    -> podium_prediction           -> pre-filled prediction form (handled by the prediction view)
    -> template router per intent  -> missing required slot? ask for it (the cache keeps the rest)
    -> parameterised Cypher on Neo4j (+ the subgraph query for the drawing)
    -> empty result                -> "no matching data" message (no LLM call, nothing invented)
    -> two LLMs answer side by side from the retrieved rows only (API error -> fallback reading of the rows)
    -> cache update, full turn log (logs/turns.jsonl)
"""
import os
import re
import json
import time
import uuid
import datetime
from concurrent.futures import ThreadPoolExecutor

from . import config
from .kg import KG
from .entities import EntityIndex, empty_cache, slots_from_extraction, merge_follow_up, SLOTS, norm
from .classify import RuleClassifier, EmbeddingClassifier, GeminiEmbedder, Prediction, RULES
from .templates import TEMPLATES, params_for, DATA_COVERAGE
from .intents import OUT_OF_SCOPE_MESSAGE, REPHRASE_MESSAGE
from .llm import LLMClient, grounded_prompt, fallback_answer, API_ERROR, DEFAULT_PAIR

FOLLOW_UP_START = r"^\s*(and|what about|how about|same|also|now|then|ok|okay|what if|and what about|in|for|at)\b"

# the column that says "how many records matched" for aggregate templates (0 = empty result)
COUNT_COLUMN = {'driver_stats': 'starts', 'constructor_stats': 'races', 'constructor_reliability': 'car_starts',
                'h2h_teammates': 'shared_races', 'h2h_all_races': 'shared_races', 'circuit_profile': 'races_held',
                'driver_qualifying': 'qualifying_sessions', 'driver_pitstops': 'total_stops',
                'season_overview': 'races', 'race_pitstop_summary': 'total_stops',
                'pre_race_driver_at_circuit': 'previous_starts_here'}

SLOT_QUESTIONS = {
    'driver': "Which driver do you mean? Please name him (e.g. \"Lewis Hamilton\" or \"Hamilton\").",
    'driver_b': "Which second driver should I compare with?",
    'constructor': "Which team (constructor) do you mean? (e.g. \"Ferrari\", \"McLaren\")",
    'circuit': "Which circuit do you mean? (e.g. \"Silverstone\", \"Monza\")",
    'year': "Which single season do you mean? (e.g. \"2021\")",
    'year_from': "Which season (or range of seasons) do you mean? (e.g. \"2021\" or \"2014-2021\")",
    'race_or_circuit': "Which race do you mean? Please name the Grand Prix (or circuit) and the season, "
                       "e.g. \"the 2021 Monaco Grand Prix\".",
}

RELIABILITY = r"reliab|dependab|retire|dnf|mechanical|failure|fail to finish|finishing rate|finish rate|classified|break ?down|drop(ped)? out"


def oos_keyword(text):
    """True if the message names something the graph does not hold (weather, tyres, sprint, salary, ...)."""
    t = norm(text)
    return any(re.search(p, t) for p, _ in RULES['out_of_scope'])


def words_common(cands):
    """Name words shared by every candidate (the ambiguous surname itself) do not identify one."""
    sets = [set(norm(c['name']).split()) for c in cands]
    return set.intersection(*sets) if sets else set()


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


class Assistant:
    def __init__(self, cfg=None, kg=None, use_embeddings=True, llm_cache=False, max_retries=2, log_path=None):
        self.cfg = cfg or config.load()
        self.kg = kg or KG(self.cfg)
        self.index = EntityIndex(self.kg)
        self.rule = RuleClassifier()
        self.embed = None
        self.embed_error = None
        key = self.cfg.get('GEMINI_API_KEY')
        if use_embeddings and key:
            try:
                emb = GeminiEmbedder(key, config.PATHS['intent_examples_cache'])
                self.embed = EmbeddingClassifier(emb, self.index)
            except Exception as e:                     # no network: the rule classifier still works
                self.embed_error = str(e)[:200]
        self.llm = LLMClient(key, cache_path=config.PATHS['llm_cache'], use_cache=llm_cache, max_retries=max_retries,
                             groq_key=self.cfg.get('GROQ_API_KEY'))
        self.log_path = log_path or os.path.join(config.PATHS['logs'], 'turns.jsonl')
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        self._podium = None

    @property
    def podium(self):
        if self._podium is None:
            from .predict import PodiumModel
            self._podium = PodiumModel()
        return self._podium

    # ------------------------------------------------------------------ session state
    @staticmethod
    def new_state():
        return {'session': uuid.uuid4().hex[:12], 'cache': empty_cache(), 'pending': None, 'turn': 0}

    # ------------------------------------------------------------------ intent
    def classify(self, text, ex):
        """Hybrid (deployed): the rule-based classifier decides when a pattern fires; otherwise embedding
        similarity. Returns (label, method, rule_pred, emb_pred)."""
        r = self.rule.predict(text, ex)
        e = None
        if r.label != 'unknown':
            return r.label, 'rule-based', r, e
        if self.embed is None:
            return 'clarify', 'rule-based (no embedding model available)', r, e
        try:
            e = self.embed.predict(text, ex)
        except Exception as err:
            return 'clarify', f'embedding unavailable ({str(err)[:80]})', r, None
        return e.label, 'embedding similarity (no rule fired)', r, e

    def _is_follow_up(self, text, ex, rule_label, cache):
        if not cache.get('intent'):
            return False
        t = norm(text)
        if re.search(FOLLOW_UP_START, t) and len(t.split()) <= 12:
            return True
        if re.search(r"\b(he|him|his|himself)\b", t) and cache.get('driver') and not ex.drivers:
            return True
        if re.search(r"\b(they|them|their|that team|the same team)\b", t) and cache.get('constructor') \
                and not ex.constructor and not ex.drivers:
            return True
        # a short fragment without a question word: "Norris?" / "2021?" / "at Monza" / "for Ferrari"
        if rule_label in ('unknown', 'out_of_scope') and len(t.split()) <= 6 and \
                not re.search(r"\b(who|what|which|where|when|how|why|name|list|tell|give|show|is|are|does|did)\b", t):
            return True
        return False

    # ------------------------------------------------------------------ template router
    def route(self, intent, text, slots):
        """Return (template_id, missing_slot or None, notes)."""
        t = norm(text)
        notes = []
        race = bool(slots.get('gp_name') or slots.get('circuit'))
        yf, yt = slots.get('year_from'), slots.get('year_to')
        single = yf is not None and yf == yt
        drv, team = slots.get('driver'), slots.get('constructor')

        def need(tid):
            tm = TEMPLATES[tid]
            for s in sorted(tm.required, key=lambda x: x != 'race_or_circuit'):
                if s == 'race_or_circuit':
                    if not race:
                        return 'race_or_circuit'
                elif s == 'year':
                    if not single:
                        return 'year'
                elif s == 'year_from':
                    if yf is None and yt is None:
                        return 'year_from'
                elif not slots.get(s):
                    return s
            return None

        if intent == 'driver_performance':
            tid = 'constructor_stats' if (not drv and team) else 'driver_stats'
        elif intent == 'constructor_performance':
            tid = 'constructor_reliability' if re.search(RELIABILITY, t) else 'constructor_stats'
            if not team and drv:
                tid = 'driver_stats'
        elif intent == 'head_to_head':
            tid = 'h2h_teammates'
        elif intent == 'race_facts':
            if race and single:
                tid = 'race_podium'
            elif slots.get('circuit') and re.search(r"most (wins|victories|races won)|won (the )?most|winners|who has won|most successful|record", t):
                tid = 'circuit_winners'
            elif slots.get('circuit'):
                tid = 'circuit_profile'
            elif slots.get('gp_name'):
                tid = 'race_podium'              # a Grand Prix name without a season: ask for the season
            else:
                tid = 'race_podium'
        elif intent == 'qualifying_grid':
            gains = re.search(r"gain|climb|made up|moved up|places|positions gained|from (his|the|their) grid|grid to finish", t)
            if race and not drv and (single or not re.search(r"\bpoles?\b", t)):
                tid = 'grid_gains' if gains else 'race_qualifying'
            elif drv:
                tid = 'driver_qualifying'
            else:
                tid = 'season_poles'
        elif intent == 'pit_stops':
            if race and not drv:
                if re.search(r"slowest|longest", t):
                    tid = 'race_slowest_pitstops'
                elif re.search(r"fastest|quickest|shortest", t):
                    tid = 'race_fastest_pitstops'
                else:
                    tid = 'race_pitstop_summary'
            elif drv:
                tid = 'driver_pitstops'
            else:
                tid = 'season_team_pitstops'
        elif intent == 'season_history':
            if re.search(r"chang|switch|swap|moved|joined|transfer|new team", t):
                tid = 'team_changes'
                if single:                       # "who changed team for 2024" = 2023 -> 2024
                    slots['year_from'] = yf - 1
                    notes.append(f"Compared seasons {yf - 1} and {yt} (the season named and the one before it).")
            elif re.search(r"constructor|team", t) and not re.search(r"how many|number of", t):
                tid = 'season_constructor_standings'
            elif re.search(r"how many|number of|field|how big|size of|count", t):
                tid = 'season_overview'
            else:
                tid = 'season_driver_standings'
        elif intent == 'driver_profile':
            tid = 'driver_teammates' if re.search(r"team-?mates?|team mates?|alongside|partner", t) else 'driver_bio'
        else:
            return None, None, notes
        return tid, need(tid), notes

    @staticmethod
    def is_empty(tid, rows):
        if not rows:
            return True
        col = COUNT_COLUMN.get(tid)
        if col and all((r.get(col) in (0, None)) for r in rows):
            return True
        return False

    # ------------------------------------------------------------------ main entry
    def handle(self, text, state, models=DEFAULT_PAIR, few_shot=True, variant='v1', call_llm=True):
        t_start = time.time()
        state['turn'] += 1
        cache_before = json.loads(json.dumps(state['cache']))
        turn = {'session': state['session'], 'turn': state['turn'], 'time': _now(), 'question': text,
                'kind': None, 'message': None, 'notes': [], 'intent': None, 'intent_method': None,
                'rule_prediction': None, 'embedding_prediction': None, 'follow_up': False,
                'entities': None, 'slots': None, 'template': None, 'cypher': None, 'params': None,
                'rows': [], 'graph': None, 'answers': [], 'prediction': None, 'timings': {},
                'few_shot': few_shot, 'prompt_variant': variant, 'models': list(models)}
        question, resolved, pend = text, None, None

        # ---- 1. an answer to a pending "which one did you mean?" question
        if state.get('pending'):
            pend = state['pending']
            resolved = self._resolve_pending(text, pend['ambiguous'])
            if resolved:
                question = pend['question']
                turn['notes'].append(f"'{pend['ambiguous']['mention']}' = {resolved['name']}.")
            state['pending'] = None

        # ---- 2. entities
        t0 = time.time()
        ex = self.index.extract(question)
        if resolved:
            amb = state_amb = next((a for a in ex.ambiguous if a['mention'] == resolved['_mention']), None)
            if amb is not None:
                ex.ambiguous.remove(state_amb)
                if amb['type'] == 'driver':
                    ex.drivers.append({'id': resolved['id'], 'name': resolved['name'], 'pos': amb.get('pos', 0)})
                else:
                    ex.constructor = {'id': resolved['id'], 'name': resolved['name']}
        turn['timings']['entities_s'] = round(time.time() - t0, 3)
        turn['notes'] += ex.notes
        turn['entities'] = {'drivers': [{'id': d['id'], 'name': d['name']} for d in ex.drivers],
                            'constructor': ex.constructor, 'circuit': ex.circuit, 'gp_name': ex.gp_name,
                            'year_from': ex.year_from, 'year_to': ex.year_to, 'ambiguous': ex.ambiguous,
                            'pronoun_driver': ex.pronoun_driver, 'pronoun_team': ex.pronoun_team,
                            'masked_text': ex.masked()}

        # ---- 3. intent (+ follow-up detection)
        t0 = time.time()
        rule_first = self.rule.predict(question, ex)
        if resolved:
            follow = pend.get('follow_up', False)
        else:
            follow = self._is_follow_up(question, ex, rule_first.label, state['cache'])
        if resolved and pend.get('intent'):
            intent, method, rp, ep = pend['intent'], 'intent of the question being clarified', rule_first, None
        elif follow and (rule_first.label == 'unknown' or
                       (rule_first.label == 'out_of_scope' and not oos_keyword(question))):
            intent, method, rp, ep = state['cache']['intent'], 'follow-up: intent kept from the previous turn', rule_first, None
        else:
            intent, method, rp, ep = self.classify(question, ex)
            if follow and intent == 'clarify':
                intent, method = state['cache']['intent'], 'follow-up: intent kept from the previous turn'
        turn['timings']['intent_s'] = round(time.time() - t0, 3)
        turn.update(intent=intent, intent_method=method, follow_up=follow,
                    rule_prediction={'label': rp.label, 'score': rp.score, 'detail': rp.detail} if rp else None,
                    embedding_prediction={'label': ep.label, 'score': round(ep.score, 4), 'detail': ep.detail} if ep else None)

        # ---- 4. refusals / rephrase (cache untouched, no retrieval trace)
        if intent == 'out_of_scope':
            turn.update(kind='refusal', message=OUT_OF_SCOPE_MESSAGE)
            return self._finish(turn, state, cache_before, t_start)
        if intent in ('clarify', 'unknown', None):
            turn.update(kind='clarify', message=REPHRASE_MESSAGE)
            return self._finish(turn, state, cache_before, t_start)

        # ---- 5a. an ambiguous surname next to a named driver ("Hamilton vs Rosberg"): keep only the
        # candidates whose career overlaps that driver's (they must have raced together to be compared)
        self._narrow_by_other_driver(ex, turn)

        # ---- 5. ambiguous entity -> ask which one
        if ex.ambiguous:
            amb = ex.ambiguous[0]
            state['pending'] = {'question': question, 'ambiguous': amb, 'intent': intent, 'follow_up': follow}
            opts = '; '.join(f"{i + 1}. {c['name']}" + (f" ({c['seasons']}, {c['starts']} starts)" if c.get('seasons') else '')
                             for i, c in enumerate(amb['candidates'][:8]))
            kind = 'driver' if amb['type'] == 'driver' else 'team'
            turn.update(kind='clarify', message=f"\"{amb['mention']}\" matches several {kind}s in the knowledge graph: "
                                                f"{opts}. Which one do you mean? (reply with the number or the full name)")
            return self._finish(turn, state, cache_before, t_start)

        # ---- 6. slots (follow-ups merge with the cache)
        new_slots = slots_from_extraction(ex)
        if follow:
            slots = merge_follow_up(state['cache'], new_slots, ex)
        else:
            slots = {k: new_slots.get(k) for k in SLOTS}
        turn['slots'] = json.loads(json.dumps(slots))

        # ---- 7. podium prediction -> the prediction view
        if intent == 'podium_prediction':
            turn.update(kind='prediction', prediction=self.prediction_request(question, slots))
            turn['message'] = turn['prediction']['message']
            self._update_cache(state, intent, slots)
            return self._finish(turn, state, cache_before, t_start)

        # ---- 8. template
        tid, missing, notes = self.route(intent, question, slots)
        # "And McLaren?" after "What about their reliability?": a follow-up that keeps the intent also keeps
        # the previous template variant (same intent, same required slots), e.g. reliability vs points.
        prev_t = state['cache'].get('template')
        if method.startswith('follow-up') and prev_t and prev_t != tid and prev_t in TEMPLATES and tid in TEMPLATES \
                and TEMPLATES[prev_t].intent == intent and TEMPLATES[prev_t].required == TEMPLATES[tid].required:
            tid = prev_t
        turn['notes'] += notes
        turn['slots'] = json.loads(json.dumps(slots))
        turn['template'] = tid
        if missing:
            turn.update(kind='clarify', message=SLOT_QUESTIONS.get(missing, "Could you give me more detail?"))
            self._update_cache(state, intent, slots)      # the next message can fill the missing slot
            return self._finish(turn, state, cache_before, t_start)
        tm = TEMPLATES[tid]
        params = params_for(tm, slots)
        t0 = time.time()
        rows = self.kg.run(tm.cypher, params)
        if tid == 'h2h_teammates' and self.is_empty(tid, rows):
            tid, tm = 'h2h_all_races', TEMPLATES['h2h_all_races']
            params = params_for(tm, slots)
            rows = self.kg.run(tm.cypher, params)
            turn['notes'].append("They were never team-mates in the selected period, so all races they both "
                                 "started are compared.")
            turn['template'] = tid
        turn['timings']['cypher_s'] = round(time.time() - t0, 3)
        turn.update(cypher=tm.cypher.strip(), params={k: v for k, v in params.items() if k not in ('non_start', 'mechanical')},
                    rows=rows, scope=tm.scope)
        # subgraph for the drawing
        if tm.graph:
            t0 = time.time()
            try:
                nodes, edges = self.kg.run_graph(tm.graph, params)
                turn['graph'] = {'cypher': tm.graph.strip(), 'nodes': nodes, 'edges': edges}
            except Exception as e:
                turn['graph'] = {'error': str(e)[:200]}
            turn['timings']['graph_s'] = round(time.time() - t0, 3)
        self._update_cache(state, intent, slots)
        state['cache']['template'] = 'h2h_teammates' if tid == 'h2h_all_races' else tid   # for follow-ups (step 8)

        # ---- 9. empty result
        if self.is_empty(tid, rows):
            turn.update(kind='empty', message=self.empty_message(tm, slots))
            return self._finish(turn, state, cache_before, t_start)

        # ---- 10. LLM answers (side by side)
        turn['kind'] = 'answer'
        if call_llm:
            entities = {k: v for k, v in slots.items() if v not in (None, '')}
            system, user = grounded_prompt(question, intent, entities, tid, tm.scope, rows, few_shot, variant)
            turn['prompt'] = {'system': system, 'user': user}
            t0 = time.time()
            with ThreadPoolExecutor(max_workers=len(models)) as pool:
                outs = list(pool.map(lambda m: self.llm.generate(m, system, user), models))
            for o in outs:
                o['fallback'] = None
                if o['error'] or not o['text']:
                    o['fallback'] = fallback_answer(rows, tid)
                    o['display'] = API_ERROR
                else:
                    o['display'] = o['text']
            turn['answers'] = outs
            turn['timings']['llm_wall_s'] = round(time.time() - t0, 3)
        return self._finish(turn, state, cache_before, t_start)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _resolve_pending(text, amb):
        t = norm(text).strip(" .!?")
        cands = amb['candidates']
        for c in cands:
            if norm(c['name']) in t:
                return dict(c, _mention=amb['mention'])
        words = set(re.findall(r"[a-z]+", t))
        hits = [c for c in cands if words & (set(norm(c['name']).split()) - words_common(cands))]
        if len(hits) == 1:
            return dict(hits[0], _mention=amb['mention'])
        m = re.fullmatch(r"\D*?(\d{1,2})\D*", t)
        if m and 1 <= int(m.group(1)) <= len(cands):
            return dict(cands[int(m.group(1)) - 1], _mention=amb['mention'])
        return None

    def _narrow_by_other_driver(self, ex, turn):
        if not ex.drivers:
            return
        known = [self.index.driver_by_id[d['id']] for d in ex.drivers if d['id'] in self.index.driver_by_id]
        for amb in list(ex.ambiguous):
            if amb['type'] != 'driver':
                continue
            keep = []
            for c in amb['candidates']:
                d = self.index.driver_by_id.get(c['id'])
                if d and d.get('first') and all(k.get('first') and d['first'] <= k['last'] and d['last'] >= k['first']
                                                for k in known):
                    keep.append(c)
            if len(keep) == 1:
                c = keep[0]
                ex.ambiguous.remove(amb)
                ex.drivers.append({'id': c['id'], 'name': c['name'], 'pos': amb.get('pos', 0)})
                others = ', '.join(x['name'] for x in amb['candidates'] if x['id'] != c['id'])
                turn['notes'].append(f"'{amb['mention']}' taken as {c['name']}, the only driver of that name who raced "
                                     f"in the same seasons as {', '.join(k['name'] for k in known)} (not {others}).")

    @staticmethod
    def _update_cache(state, intent, slots):
        state['cache'] = {'intent': intent, **{k: slots.get(k) for k in SLOTS}}

    @staticmethod
    def empty_message(tm, slots):
        what = ', '.join(f"{k}={v['name'] if isinstance(v, dict) else v}" for k, v in slots.items() if v not in (None, ''))
        return (f"I found no matching records in the knowledge graph for that ({what or 'no filters'}). "
                f"Scope of this lookup: {tm.scope} {DATA_COVERAGE}")

    def _finish(self, turn, state, cache_before, t_start):
        turn['timings']['total_s'] = round(time.time() - t_start, 3)
        turn['cache_before'] = cache_before
        turn['cache_after'] = json.loads(json.dumps(state['cache']))
        self.log(turn)
        return turn

    def log(self, turn):
        rec = dict(turn)
        rec['rows'] = turn.get('rows', [])[:50]
        if rec.get('graph') and 'nodes' in rec['graph']:
            rec['graph'] = {'cypher': rec['graph']['cypher'], 'n_nodes': len(rec['graph']['nodes']),
                            'n_edges': len(rec['graph']['edges'])}
        # the full prompt is logged (brief: message, intent, entities, template, Cypher, results, prompt, answer,
        # model, latency, tokens)
        if rec.get('prediction'):
            rec['prediction'] = {k: v for k, v in rec['prediction'].items() if k != 'values'} | \
                                {'values': {k: v for k, v in rec['prediction'].get('values', {}).items()}}
        try:
            with open(self.log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + '\n')
        except Exception:
            pass

    # ------------------------------------------------------------------ prediction support
    def prediction_request(self, text, slots):
        """Resolve driver + race from the message/cache and pre-fill the 12 model inputs:
        typed in the message > computed from the MS1 CSVs (pre-race) > train median (gray default)."""
        from .predict import parse_feature_values
        typed = parse_feature_values(text)
        drv = slots.get('driver')
        race = None
        yf, yt = slots.get('year_from'), slots.get('year_to')
        year = yf if yf is not None and yf == yt else None
        if slots.get('gp_name') or slots.get('circuit'):
            races = self.index.find_race(slots.get('gp_name'), year,
                                         slots['circuit']['id'] if slots.get('circuit') else None)
            if year is not None and races:
                race = races[0]
            elif races:
                race = races[-1]                 # no season given: the latest edition (stated to the user)
        constructor_id = slots['constructor']['id'] if slots.get('constructor') else None
        values, info = self.podium.prefill(drv['id'] if drv else None, race, constructor_id, typed)
        msgs = []
        if not drv:
            msgs.append("I could not tell which driver to predict for; pick one in the prediction form.")
        if race is None:
            msgs.append("No race was named, so the form uses defaults (gray) for the pre-race values; you can edit them.")
        elif year is None:
            msgs.append(f"No season was given, so I used the latest {race['name']} in the data ({race['year']}).")
        if race is not None and drv and not info.get('race_known'):
            msgs.append(f"{drv['name']} did not start the {race['year']} {race['name']} in the data, so his form "
                        f"values were computed from his earlier races and the rest are defaults.")
        msg = ' '.join(["Prediction form pre-filled for " + (drv['name'] if drv else 'a driver') +
                        (f" at the {race['year']} {race['name']}." if race else '.')] + msgs +
                       ["Check the values (gray = default) and press Predict."])
        return {'driver': drv, 'race': race, 'constructor_id': info.get('constructor_id', constructor_id),
                'values': values, 'typed': typed, 'info': info, 'message': msg}

    def pre_race_facts(self, driver_id, race, constructor_id):
        """Pre-race facts from the graph, strictly before the race date (for the explanation prompt)."""
        facts, queries = {}, []
        if not race or not driver_id:
            return facts, queries
        slots = {'driver': {'id': driver_id}, 'before_date': race['date'], 'year_from': race['year'],
                 'year_to': race['year'], 'circuit': {'id': race['circuit_id']},
                 'constructor': {'id': constructor_id} if constructor_id else None}
        for tid in ('pre_race_driver_season', 'pre_race_driver_at_circuit', 'pre_race_constructor_form'):
            tm = TEMPLATES[tid]
            if tid == 'pre_race_constructor_form' and not constructor_id:
                continue
            p = params_for(tm, slots)
            rows = self.kg.run(tm.cypher, p)
            queries.append({'template': tid, 'cypher': tm.cypher.strip(),
                            'params': {k: v for k, v in p.items() if k not in ('non_start', 'mechanical') and v is not None}})
            if rows:
                facts[tid] = rows[0]
        return facts, queries

    def actual_result(self, driver_id, race):
        if not race or not driver_id:
            return None
        tm = TEMPLATES['actual_result']
        rows = self.kg.run(tm.cypher, params_for(tm, {'driver': {'id': driver_id}, 'race_id': race['id']}))
        return rows[0] if rows else None
