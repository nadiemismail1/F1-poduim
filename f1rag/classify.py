"""
Intent classification (brief section 1.a): two approaches on the same label set.

1. RuleClassifier  - keyword and regular-expression patterns, including paraphrase patterns
                     ("victories" = "wins", "top three" = "podium", "beat" = "finished ahead", ...),
                     combined with simple entity cues (two drivers -> head-to-head).
2. EmbeddingClassifier - embedding similarity: the example phrasings of every intent (intents.EXAMPLES)
                     are embedded ONCE (cached to disk) with Google's gemini-embedding-001; a message is
                     assigned to the intent of its nearest examples by cosine similarity, with a minimum
                     score and a margin over the second-best intent. Below the minimum, or too close to the
                     runner-up, the user is asked to rephrase. "out_of_scope" is never decided by similarity
                     alone: it also needs an out-of-scope cue (an OOS keyword, or no F1 entity at all).

Both return a Prediction(label, score, detail). label can also be 'unknown' (rule: no pattern matched)
or 'clarify' (embedding: below minimum / margin).
"""
import os
import re
import json
import time
import hashlib
from dataclasses import dataclass, field

import numpy as np

from .intents import INTENTS, EXAMPLES
from .entities import norm

LABELS = list(INTENTS)


@dataclass
class Prediction:
    label: str
    score: float = 0.0
    detail: dict = field(default_factory=dict)


# ---------------------------------------------------------------------- rule-based
# (pattern, weight). Patterns run on the lower-cased, accent-free text.
PODIUM_WORDS = r"(podium|top 3|top three|top-three|top-3|first three)"
CONDITIONAL = r"\b(would|will|can|could|estimate|estimated|model|odds|probability|chance|chances|likely|likelihood|forecast|predict\w*|expect)\b"

RULES = {
    'podium_prediction': [
        (r"\bpredict(ion|ed|s)?\b", 4), (r"\bforecast\b", 4), (r"\bpodium model\b", 4), (r"\buse the model\b", 4),
        (r"\b(if he|if she) (starts|qualifies)\b", 2), (r"\bstarting (from|in|on) (p\d|pole|\d)", 1),
    ],
    'out_of_scope': [
        (r"\b(weather|temperature|rain|wet race)\b", 3),
        (r"\b(tyres?|tires?|compounds?|rubber|softs?|mediums?|hards?|intermediates?)\b", 3),
        (r"\b(lap ?times?|fastest laps?|quickest laps?|best laps?|lap records?|top speeds?|speed traps?|how fast|km/?h|mph)\b", 3),
        (r"\bsprints?\b", 3),
        (r"\b(salary|salaries|earns?|paid|pay|contracts?|net worth|money|budget|cost|costs|prize|spend|spends|spent|spending|sponsors?)\b", 3),
        (r"\b(laps?\b[^?.]{0,30}\b(lead|led)|laps? led|led (\w+ ){0,2}laps|laps? in the lead|leading laps|overtak\w*|lap \d+|pit ?lane speed)\b", 3),
        (r"\b20(2[5-9]|[3-9]\d)\b", 3),            # the graph ends with the 2024 season
        (r"\b(engine supplier|power unit supplier|engine (does|do)|which engine|what engine)\b", 3),
        (r"^why\b|\bwhy (did|does|do|was|is)\b", 3),
        (r"\b(recipe|cook|cooking|food|football|soccer|basketball|tennis|golf|movie|film|song|music|poem|joke|"
         r"stocks?|bitcoin|crypto|capital of|president|homework|translate)\b", 4),
        (r"\b(news|rumou?rs?|opinion|favou?rite|best driver ever|greatest of all time|goat)\b", 3),
        (r"\b(f2|f3|formula 2|formula two|formula 3|formula e|indycar|motogp|nascar|wec|le mans)\b", 4),
        (r"\b(tickets?|merch|merchandise|livery|helmets?|girlfriend|wife|instagram|twitter|social media)\b", 3),
        (r"\b(drs|regulations?|rules? (of|for|in)|the rules|penalt(y|ies)|stewards?|safety car)\b", 3),
        (r"\b(will|going to) win\b.*\b20(2[5-9]|3\d)\b|\b20(2[5-9]|3\d)\b.*\b(will|going to) win\b", 4),
        (r"\b(next|upcoming) (race|season|year)\b", 2),
    ],
    'head_to_head': [
        (r"\b(vs\.?|versus|against|head[- ]to[- ]head|h2h)\b", 3), (r"\bcompare(d)?\b|\bcomparison\b", 2),
        (r"\b(ahead|in front) (more|most)\b|\busually (ahead|in front)\b", 3), (r"\bmore often\b", 1),
        (r"\bbeat\b|\bbeat whom\b|\bbetter of\b|\bupper hand\b|\bstack(ed)? up\b|\bget the better\b", 3),
        (r"\boutperform|\bout-?qualif|\bout-?score", 2), (r"\bcame out on top\b|\bcome out on top\b", 3),
        (r"\bfinish(ed)? (ahead of|in front of)\b", 3), (r"\bwho was (ahead|better)\b", 2),
        (r"\braced together\b|\bas team-?mates\b|\bwhen they (raced|drove)\b", 2),
    ],
    'driver_profile': [
        (r"\b(nationality|born|birthday|date of birth|how old|age)\b", 4), (r"\b(car|race|racing|permanent) number\b|\bnumber does\b", 3),
        (r"\b(driver )?code\b|\babbreviation\b|\bthree-?letter\b", 3), (r"\bteam-?mates?\b|\bteam mates?\b|\bpartnered\b", 4),
        (r"\b(driven|drove|drive|raced|race|driving) for\b", 3),
        (r"\btell me about\b|\bbackground\b|\bbiography\b|\bwho is\b", 3),
        (r"\b(come|comes|is|are) from\b|\bwhat country\b.*\bfrom\b|\bhome country\b", 3), (r"\bcareer (history|path)\b", 2),
    ],
    'pit_stops': [
        (r"\bpit ?stops?\b|\bpitstops?\b|\bpit(ted|ting|s)?\b|\bpit ?lane\b|\bthe pits\b|\bboxed\b", 4),
        (r"\b(quickest|fastest|shortest|slowest|longest|average) stops?\b|\bstops? (per|did|made)\b|\bnumber of stops\b", 3),
        (r"\b(made|make|makes) the most stops\b|\bmost stops\b|\bhow many stops\b|\bstop count\b", 3),
        (r"\bstrategy\b", 1),
    ],
    'qualifying_grid': [
        (r"\bpoles?\b|\bpole positions?\b|\bpole-?sitter\b|\btook pole\b|\bon pole\b", 4),
        (r"\bqualif(y|ying|ied|ier|iers|ication)\b", 4), (r"\bq3\b|\bq2\b|\bq1\b", 4), (r"\bfront row\b|\bfront-row\b", 3),
        (r"\b(gained|gain|gains|climbed|made up|moved up) (the )?(most )?(places|positions|spots)\b", 4),
        (r"\b(places|positions|spots) (gained|from the grid|between the start)\b", 4), (r"\bgrid (to|vs\.?|versus) finish\b", 4),
        (r"\bfrom the (grid|back)\b", 1), (r"\bstarting grid\b", 2),
    ],
    'season_history': [
        (r"\b(changed|switched|moved|swapped|change|switch|joined)( to)? (a )?(new )?(teams?|constructors?)\b", 4),
        (r"\b(team|constructor) changes?\b", 4),
        (r"\b(led|lead|leader|leading|top of|topped|won|win) the (championship|standings|title|points table|table)\b", 4),
        (r"\b(championship|standings|title|points table|points leader|calendar)\b", 3), (r"\bchampion\b", 2),
        (r"\b(how many|number of|count of) (different )?(drivers|races|teams|constructors|rounds|grands? prix)\b", 3),
        (r"\b(most|highest) points\b|\bscored the most\b|\bcollected the most\b|\bmost successful\b", 2),
        (r"\bseason\b", 1),
    ],
    'race_facts': [
        (r"\bwho won\b|\bwinner of\b|\bwon the\b|\btook (the )?victory\b|\bfinished first\b|\bwho (came|finished) (first|second|third)\b", 3),
        (r"\bpodium (at|of|in)\b|\b(stood|was|were) on the podium\b|\bpodium finishers\b", 3),
        (r"\btop (three|3) (finishers|at|in|of)\b", 2),
        (r"\b(where is|where can i find|located|location|which country|what country|which city|in which city|in what city)\b", 3),
        (r"\braces? (have been |were |was )?held\b|\bhost(ed|s)?\b|\btook place\b|\brounds?\b.*\bat\b", 3),
        (r"\bhow many races\b.*\b(at|in)\b", 2),
        (r"\bfirst race (at|in)\b|\blast race (at|in)\b", 3), (r"\bmost (wins|victories|races won) at\b|\bwon (the )?most (races )?at\b", 3),
        (r"\bresult of the\b|\bfinishing order\b", 2), (r"\bcircuit\b", 1),
    ],
    'constructor_performance': [
        (r"\breliab(le|ility)\b|\bdependab(le|ility)\b|\bfinishing rate\b|\bfinish rate\b|\bretire(d|ments?)?\b|\bdnfs?\b|\bbreak ?downs?\b|\bdrop(ped)? out\b", 4),
        (r"\bmechanical\b|\bfailures?\b|\bclassified\b", 3), (r"\bone-?two\b|\b1-2 (finish|result)", 3),
        (r"\b(team|constructor)('s)? (points|wins|results|podiums)\b|\bpoints haul\b", 3),
    ],
    'driver_performance': [
        (r"\b(wins?|won|victor(y|ies)|podiums?|points|tally|results?|finish(es|ed)?|perform(ance|ed)?)\b", 2),
        (r"\b(starts|started|races? (started|entered)|entered)\b", 2),
        (r"\baverage (finish|finishing|position|result)\b|\baverage result\b", 3), (r"\bbest (result|finish)\b", 3),
        (r"\bcareer\b", 2), (r"\bhow (did|has|well)\b", 1), (r"\btop (three|3) finishes\b|\bin the top (three|3)\b", 2),
    ],
}

F1_VOCAB = (r"\b(f1|formula|grands? prix|gp|rac\w*|driv\w*|team\w*|constructor\w*|season\w*|"
            r"champion\w*|podium\w*|pole\w*|pit\w*|qualif\w*|circuit\w*|track\w*|laps?|win\w*|won|points?|grid|cars?|"
            r"stops?|finish\w*|retire\w*|reliab\w*)\b")

class RuleClassifier:
    name = 'rule-based'

    def predict(self, text, ex=None):
        t = norm(text)
        scores = {}
        hits = {}
        for intent, pats in RULES.items():
            s = 0
            for pat, w in pats:
                if re.search(pat, t):
                    s += w
                    hits.setdefault(intent, []).append(pat)
            if s:
                scores[intent] = s
        t_cond = re.search(CONDITIONAL, t) and re.search(r"\b" + PODIUM_WORDS + r"\b", t)
        if t_cond:
            scores['podium_prediction'] = scores.get('podium_prediction', 0) + 5
        has_entity = False
        if ex is not None:
            n_drivers = len(ex.drivers) + sum(1 for a in ex.ambiguous if a['type'] == 'driver')
            has_entity = bool(ex.drivers or ex.constructor or ex.circuit or ex.gp_name or ex.ambiguous)
            has_team = bool(ex.constructor) or any(a['type'] == 'constructor' for a in ex.ambiguous)
            has_place = bool(ex.gp_name or ex.circuit)
            has_year = ex.year_from is not None or ex.year_to is not None
            asks_who = bool(re.search(r"\b(who|which driver|which team|which constructor|whose)\b", t))
            if n_drivers >= 2 and ('head_to_head' in scores or (re.search(r"\b(or|and|with|against)\b", t) and
                                                                  re.search(r"\b(who|more|better|ahead|front)\b", t))):
                scores['head_to_head'] = scores.get('head_to_head', 0) + 3
            if has_team and not n_drivers and 'driver_performance' in scores:
                scores['constructor_performance'] = scores.get('constructor_performance', 0) + scores.pop('driver_performance')
            if n_drivers and 'constructor_performance' in scores and not re.search(
                    r"\breliab|\bdependab|\bretire|\bdnf|\bmechanical|\bfailure|\bclassified|\bdrop", t):
                scores['driver_performance'] = scores.get('driver_performance', 0) + 1
            # "who won / who was on the podium" about a race, no driver named -> race facts
            if not n_drivers and has_place and asks_who and ('driver_performance' in scores or 'race_facts' in scores) \
                    and 'qualifying_grid' not in scores and 'pit_stops' not in scores:
                scores['race_facts'] = scores.get('race_facts', 0) + 3
            # "who scored the most points in 2012" -> a season ranking, not one driver's record
            if not n_drivers and not has_place and has_year and asks_who and \
                    ('driver_performance' in scores or 'season_history' in scores) and \
                    not any(k in scores for k in ('qualifying_grid', 'pit_stops', 'race_facts')):
                scores['season_history'] = scores.get('season_history', 0) + 3
            if not n_drivers and not has_team and 'driver_profile' in scores and has_year and \
                    re.search(r"\b(races|drivers|teams|constructors|calendar)\b", t):
                scores.pop('driver_profile')            # "number of races on the 2021 calendar"
            if (n_drivers or has_team) and 'season_history' in scores and not re.search(
                    r"\b(chang|switch|moved|swapp|joined|champion|standings|title|table|leader|calendar)", t):
                scores.pop('season_history')            # "how many races has Norris started" is about Norris
            if not has_place and has_year and 'race_facts' in scores and 'season_history' in scores and \
                    not n_drivers and not has_team:
                scores['season_history'] += 3           # "how many races were held in 2016" (no circuit named)
            if 'out_of_scope' in scores and has_entity and scores['out_of_scope'] < 3:
                scores.pop('out_of_scope')
        if not has_entity and not re.search(F1_VOCAB, t):
            # no F1 entity and no F1 word at all: outside Formula 1 (a rule, not a similarity score)
            scores['out_of_scope'] = scores.get('out_of_scope', 0) + 5
        if not scores:
            return Prediction('unknown', 0.0, {'scores': {}})
        # OOS keywords that name data the graph does not hold win over generic patterns
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], LABELS.index(kv[0])))
        best, best_s = ranked[0]
        if 'out_of_scope' in scores and scores['out_of_scope'] >= 3:
            best, best_s = 'out_of_scope', scores['out_of_scope']
        if 'podium_prediction' in scores and scores['podium_prediction'] >= 4 and best != 'out_of_scope':
            best, best_s = 'podium_prediction', scores['podium_prediction']
        return Prediction(best, float(best_s), {'scores': scores})


# ---------------------------------------------------------------------- embedding similarity
EMBED_MODEL = 'gemini-embedding-001'
EMBED_DIM = 768


class GeminiEmbedder:
    """Wrapper around the Gemini embedding API with a small on-disk cache (text -> vector)."""

    def __init__(self, api_key, cache_path=None, model=EMBED_MODEL, task_type='CLASSIFICATION'):
        from google import genai
        from google.genai import types
        self.types = types
        self.client = genai.Client(api_key=api_key) if api_key else None
        self.model = model
        self.task_type = task_type
        self.cache_path = cache_path
        self.cache = {}
        if cache_path and os.path.exists(cache_path):
            data = np.load(cache_path, allow_pickle=True)
            self.cache = dict(zip(data['keys'].tolist(), list(data['vecs'])))

    def _key(self, text):
        return hashlib.sha1((self.model + '|' + self.task_type + '|' + text).encode()).hexdigest()

    def embed(self, texts):
        missing = [t for t in texts if self._key(t) not in self.cache]
        if missing:
            if self.client is None:
                raise RuntimeError('no API key')
            for i in range(0, len(missing), 50):
                chunk = missing[i:i + 50]
                for attempt in range(6):
                    try:
                        r = self.client.models.embed_content(
                            model=self.model, contents=chunk,
                            config=self.types.EmbedContentConfig(task_type=self.task_type,
                                                                 output_dimensionality=EMBED_DIM))
                        break
                    except Exception as e:
                        if attempt == 5:
                            raise
                        # free tier: 100 embedded texts per minute -> wait for the window on a 429
                        time.sleep(35 if '429' in str(e) else 2 * (attempt + 1))
                for t, e in zip(chunk, r.embeddings):
                    v = np.array(e.values, dtype=np.float32)
                    self.cache[self._key(t)] = v / np.linalg.norm(v)
            self.save()
        return np.stack([self.cache[self._key(t)] for t in texts])

    def save(self):
        if self.cache_path:
            os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
            np.savez(self.cache_path, keys=np.array(list(self.cache.keys())), vecs=np.stack(list(self.cache.values())))


class EmbeddingClassifier:
    name = 'embedding similarity'

    def __init__(self, embedder, index=None, min_score=0.70, margin=0.005, top_k=3, examples=None, mask=True):
        self.embedder = embedder
        self.index, self.mask = index, mask
        self.min_score, self.margin, self.top_k = min_score, margin, top_k
        self.examples = examples or EXAMPLES
        self.labels, texts = [], []
        for intent, exs in self.examples.items():
            for e in exs:
                self.labels.append(intent)
                texts.append(e)
        self.texts = texts
        self.matrix = embedder.embed([self.prepare(t) for t in texts])   # embedded once (cached on disk)
        self.labels = np.array(self.labels)

    def prepare(self, text, ex=None):
        """Entity names are replaced by their type before embedding ('[DRIVER]', '[YEAR]', ...)."""
        if not self.mask or self.index is None:
            return text
        ex = ex or self.index.extract(text)
        return ex.masked()

    def intent_scores(self, vec, exclude_index=None):
        sims = self.matrix @ vec
        if exclude_index is not None:
            sims = sims.copy()
            sims[exclude_index] = -1
        scores = {}
        for intent in self.examples:
            s = np.sort(sims[self.labels == intent])[::-1][:self.top_k]
            scores[intent] = float(s.mean())          # mean of the k nearest examples of the intent
        return scores

    def predict(self, text, ex=None, vec=None, exclude_index=None):
        if vec is None:
            vec = self.embedder.embed([self.prepare(text, ex)])[0]
        scores = self.intent_scores(vec, exclude_index)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        (best, s1), (second, s2) = ranked[0], ranked[1]
        detail = {'scores': {k: round(v, 4) for k, v in ranked}, 'best': best, 'second': second,
                  'margin': round(s1 - s2, 4)}
        if s1 < self.min_score:
            detail['reason'] = f'best score {s1:.3f} below minimum {self.min_score}'
            return Prediction('clarify', s1, detail)
        if s1 - s2 < self.margin:
            detail['reason'] = f'margin {s1 - s2:.3f} below {self.margin} ({best} vs {second})'
            return Prediction('clarify', s1, detail)
        if best == 'out_of_scope':
            # never out of scope by similarity alone: needs an OOS keyword or no F1 entity
            oos_cue = RuleClassifier().predict(text, ex).label == 'out_of_scope'
            no_entity = ex is None or not (ex.drivers or ex.constructor or ex.circuit or ex.gp_name or ex.ambiguous)
            if not (oos_cue or no_entity):
                detail['reason'] = 'nearest intent is out_of_scope but the message has F1 entities and no OOS cue'
                return Prediction('clarify', s1, detail)
            detail['oos_confirmed_by'] = 'OOS keyword' if oos_cue else 'no F1 entity'
        return Prediction(best, s1, detail)


def tune_thresholds(clf):
    """Leave-one-out on the EXAMPLE phrasings (never on the test set): pick min_score / margin that keep
    LOO accuracy high while sending low-confidence examples to 'clarify'."""
    best = None
    for ms in [0.50, 0.55, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70]:
        for mg in [0.0, 0.005, 0.01, 0.015, 0.02, 0.03]:
            clf.min_score, clf.margin = ms, mg
            correct = clarify = 0
            for i, (txt, lab) in enumerate(zip(clf.texts, clf.labels)):
                p = clf.predict(txt, None, vec=clf.matrix[i], exclude_index=i)
                if p.label == 'clarify':
                    clarify += 1
                elif p.label == lab:
                    correct += 1
            n = len(clf.texts)
            wrong = n - correct - clarify
            # a wrong route costs twice as much as asking to rephrase
            cost = 2 * wrong + clarify
            if best is None or cost < best[0]:
                best = (cost, ms, mg, correct / n, clarify / n, wrong / n)
    clf.min_score, clf.margin = best[1], best[2]
    return {'min_score': best[1], 'margin': best[2], 'loo_accuracy': round(best[3], 3),
            'loo_clarify_rate': round(best[4], 3), 'loo_wrong_rate': round(best[5], 3)}
