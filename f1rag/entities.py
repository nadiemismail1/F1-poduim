"""
Entity extraction (brief section 1.b) and the session entity cache.

Entity types: drivers, constructors, circuits, races (Grand Prix name + year) and seasons / year ranges.
The dictionaries are read once from the knowledge graph itself (Driver, Constructor, Circuit, Race nodes),
so every extracted value is a real node id that can be passed to a Cypher template as a parameter.

Accepted forms
  driver      : full name ("Lewis Hamilton"), surname ("Hamilton"), three-letter code ("HAM"),
                accents optional ("Perez" = "Pérez")
  constructor : name, short name or compact alias ("redbull", "red bull racing", "mercedes amg", "merc")
  circuit     : circuit name, short name or city ("Silverstone", "Monza", "Spa", "Austin", "Interlagos")
  race        : "<country/adjective> Grand Prix" or "<...> GP" (+ a year)
  season      : "2021", "in 2021", "2014-2021", "between 2014 and 2021", "from 2014 to 2021",
                "before 2020" (<= 2019), "after 2015" (>= 2016), "since 2014" (>= 2014)

Ambiguity: a surname shared by several drivers (e.g. "Schumacher") is NOT guessed. A year in the
message is used first to narrow the candidates (drivers who raced that season). Only if one
driver has at least DOMINANCE times more starts than every other candidate (e.g. Lewis Hamilton
356 starts vs Duncan Hamilton 5) is he chosen, and the assumption is shown to the user.
Otherwise the assistant asks which driver is meant.
"""
import re
import unicodedata
from dataclasses import dataclass, field

DOMINANCE = 10

# compact aliases -> constructorId (modern teams; checked against the graph at load time)
CONSTRUCTOR_ALIASES = {
    'redbull': 9, 'redbullracing': 9, 'rbr': 9, 'oracleredbull': 9,
    'mercedes': 131, 'mercedesamg': 131, 'merc': 131, 'mercedesamgpetronas': 131, 'amg': 131,
    'ferrari': 6, 'scuderiaferrari': 6, 'scuderia': 6,
    'mclaren': 1, 'mclarenf1': 1,
    'williams': 3, 'williamsracing': 3,
    'alpine': 214, 'alpinef1': 214, 'alpinef1team': 214,
    'astonmartin': 117, 'aston': 117,
    'haas': 210, 'haasf1': 210, 'haasf1team': 210,
    'sauber': 15, 'kicksauber': 15, 'stake': 15,
    'alfaromeo': 51, 'alfa': 51,
    'alphatauri': 213, 'tauri': 213,
    'tororosso': 5, 'str': 5,
    'rbf1team': 215, 'racingbulls': 215, 'visacashapprb': 215, 'vcarb': 215,
    'racingpoint': 211, 'forceindia': 10, 'renault': 4, 'brawn': 23, 'brawngp': 23,
    'lotusf1': 208, 'toyota': 7, 'bmwsauber': 2, 'jordan': 17, 'minardi': 18, 'benetton': 22,
    'tyrrell': 25, 'ligier': 27, 'jaguar': 19, 'stewart': 24, 'honda': 11, 'brabham': 34,
    'manor': 209, 'marussia': 206, 'caterham': 207, 'hrt': 164, 'virgin': 166, 'superaguri': 8,
}
# names shared by several constructors: never guessed (narrowed by the year if one is given, else asked)
AMBIGUOUS_TEAMS = {'lotus': {32, 205, 208}}

# words that look like a constructor alias but are commonly driver surnames are listed here to be
# treated as constructors only when "team", "for", "at" etc. make that clear (see _team_context)
TEAM_WORDS_ALSO_SURNAMES = {'williams', 'brabham', 'stewart', 'mclaren', 'alonso'}

CIRCUIT_ALIASES = {
    'silverstone': 9, 'monza': 14, 'spa': 13, 'spafrancorchamps': 13, 'francorchamps': 13,
    'interlagos': 18, 'saopaulo': 18, 'suzuka': 22, 'monaco': 6, 'montecarlo': 6, 'montreal': 7,
    'gillesvilleneuve': 7, 'melbourne': 1, 'albertpark': 1, 'sakhir': 3, 'bahrain': 3,
    'barcelona': 4, 'catalunya': 4, 'montmelo': 4, 'hungaroring': 11, 'budapest': 11,
    'hockenheim': 10, 'hockenheimring': 10, 'nurburgring': 20, 'imola': 21, 'shanghai': 17,
    'yasmarina': 24, 'abudhabi': 24, 'marinabay': 15, 'singapore': 15, 'sepang': 2, 'kualalumpur': 2,
    'istanbul': 5, 'istanbulpark': 5, 'baku': 73, 'sochi': 71, 'redbullring': 70, 'spielberg': 70,
    'austin': 69, 'cota': 69, 'circuitoftheamericas': 69, 'mexicocity': 32, 'hermanosrodriguez': 32,
    'zandvoort': 39, 'jeddah': 77, 'losail': 78, 'lusail': 78, 'miami': 79, 'lasvegas': 80,
    'lasvegasstrip': 80, 'portimao': 75, 'algarve': 75, 'mugello': 76, 'magnycours': 8, 'paulricard': 34,
    'lecastellet': 34, 'valencia': 12, 'fuji': 16, 'yeongam': 35, 'korea': 35, 'buddh': 68,
    'indianapolis': 19, 'estoril': 27, 'jerez': 26, 'kyalami': 30, 'adelaide': 29,
    'brandshatch': 38, 'watkinsglen': 46, 'zolder': 40, 'dijon': 41, 'reims': 55, 'aintree': 58,
    'longbeach': 43, 'detroit': 37, 'jacarepagua': 36, 'donington': 31, 'osterreichring': 70,
}

STOP_CAPS = {'Grand', 'Prix', 'GP', 'Who', 'What', 'How', 'Which', 'When', 'Where', 'Did', 'Does', 'Do',
             'Is', 'Was', 'Were', 'And', 'In', 'At', 'The', 'Predict', 'Show', 'List', 'Tell', 'Give'}


def norm(text):
    """lower case, accents removed."""
    t = unicodedata.normalize('NFKD', str(text))
    t = ''.join(ch for ch in t if not unicodedata.combining(ch))
    return t.lower()


def compact(text):
    return re.sub(r'[^a-z0-9]', '', norm(text))


@dataclass
class Extraction:
    drivers: list = field(default_factory=list)          # resolved: [{'id', 'name', 'span'}]
    constructor: dict = None
    circuit: dict = None
    gp_name: str = None
    year_from: int = None
    year_to: int = None
    years: list = field(default_factory=list)            # every explicit year, in order
    ambiguous: list = field(default_factory=list)        # [{'type', 'mention', 'candidates': [...]}]
    notes: list = field(default_factory=list)            # assumptions shown to the user
    pronoun_driver: bool = False
    pronoun_team: bool = False
    spans: list = field(default_factory=list)            # (start, end, type) of every entity mention
    text: str = ''

    def masked(self):
        """The message with entity mentions replaced by their type, e.g. 'How many wins did [DRIVER] have
        at [CIRCUIT] before [YEAR]?'. Used by the embedding classifier so that similarity reflects the
        question type rather than the names."""
        out, last = [], 0
        for a, b, ty in sorted(self.spans):
            if a < last:
                continue
            out.append(self.text[last:a]); out.append('[' + ty + ']'); last = b
        out.append(self.text[last:])
        return re.sub(r"\b(19[5-9]\d|20\d\d)\b", "[YEAR]", ''.join(out))


class EntityIndex:
    def __init__(self, kg):
        self.drivers = kg.run("""MATCH (d:Driver) OPTIONAL MATCH (d)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(race:Race)
            RETURN d.driverId AS id, d.forename AS forename, d.surname AS surname, d.code AS code,
                   d.driverRef AS ref, count(r) AS starts, min(race.year) AS first, max(race.year) AS last""")
        self.constructors = kg.run("""MATCH (c:Constructor) OPTIONAL MATCH (c)<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(race:Race)
            RETURN c.constructorId AS id, c.constructor_name AS name, c.constructorRef AS ref, count(r) AS entries,
                   min(race.year) AS first, max(race.year) AS last""")
        self.circuits = kg.run("""MATCH (c:Circuit) RETURN c.circuitId AS id, c.circuit_name AS name,
            c.circuitRef AS ref, c.circuit_loc AS location, c.circuit_country AS country""")
        self.races = kg.run("""MATCH (r:Race)-[:AT_CIRCUIT]->(c:Circuit) RETURN r.raceId AS id, r.name AS name,
            r.year AS year, r.round AS round, toString(r.date) AS date, c.circuitId AS circuit_id""")
        self.driver_by_id = {d['id']: d for d in self.drivers}
        self.constructor_by_id = {c['id']: c for c in self.constructors}
        self.circuit_by_id = {c['id']: c for c in self.circuits}
        self.min_year = min(r['year'] for r in self.races)
        self.max_year = max(r['year'] for r in self.races)
        # surname / full name / code lookup
        self.by_full, self.by_surname, self.by_code = {}, {}, {}
        for d in self.drivers:
            d['name'] = f"{d['forename']} {d['surname']}"
            self.by_full.setdefault(norm(d['name']), []).append(d)
            self.by_surname.setdefault(norm(d['surname']), []).append(d)
            if d.get('code') and d['starts'] and d['last'] and d['last'] >= 2000:
                self.by_code.setdefault(d['code'].lower(), []).append(d)
        # Grand Prix names: "british grand prix" and the adjective "british"
        self.full_sorted = sorted(self.by_full.items(), key=lambda kv: -len(kv[0]))
        self.gp_names = sorted({r['name'] for r in self.races}, key=len, reverse=True)
        self.gp_by_norm = {norm(n): n for n in self.gp_names}
        # constructors: exact names, refs, aliases
        self.constructor_lookup = {}
        for c in self.constructors:
            for key in {compact(c['name']), compact(c['ref'])}:
                self.constructor_lookup.setdefault(key, set()).add(c['id'])
        for k, cid in CONSTRUCTOR_ALIASES.items():
            if cid in self.constructor_by_id:
                self.constructor_lookup[k] = {cid}
        for k, ids in AMBIGUOUS_TEAMS.items():
            self.constructor_lookup[k] = {i for i in ids if i in self.constructor_by_id}
        # circuits
        self.circuit_lookup = {}
        for c in self.circuits:
            for key in {compact(c['name']), compact(c['ref']), compact(c['location'])}:
                self.circuit_lookup.setdefault(key, set()).add(c['id'])
        for k, cid in CIRCUIT_ALIASES.items():
            if cid in self.circuit_by_id:
                self.circuit_lookup[k] = {cid}

    # ------------------------------------------------------------------ lookups
    def find_race(self, gp_name=None, year=None, circuit_id=None):
        out = [r for r in self.races
               if (year is None or r['year'] == year)
               and (gp_name is None or r['name'] == gp_name)
               and (circuit_id is None or r['circuit_id'] == circuit_id)]
        return sorted(out, key=lambda r: r['date'])

    def driver_slot(self, d):
        return {'id': d['id'], 'name': d['name']}

    # ------------------------------------------------------------------ extraction
    def extract(self, text):
        ex = Extraction()
        raw = re.sub(r"['\u2019]s\b", "  ", text)          # possessive: "McLaren's" -> "McLaren  "
        t = norm(raw)
        ex.text = raw
        consumed = []          # character spans already used (so "Red Bull Ring" is not also "Red Bull")

        def free(a, b):
            return all(b <= x or a >= y for x, y in consumed)

        # ---- years and ranges
        self._years(t, ex)

        # ---- Grand Prix name ("british grand prix", "miami gp", "abu dhabi gp")
        for m in re.finditer(r"([a-zÀ-ɏ .'-]+?)\s*(grand prix|gp)\b", t):
            words = m.group(1).strip().split()
            hit = None
            for k in range(min(4, len(words)), 0, -1):      # longest suffix of words that names a GP
                cand = ' '.join(words[-k:]) + ' grand prix'
                if cand in self.gp_by_norm:
                    hit = self.gp_by_norm[cand]
                    sub = re.search(re.escape(' '.join(words[-k:])) + r"\s*(grand prix|gp)\b", t[m.start():])
                    span = (m.start() + sub.start(), m.start() + sub.end())
                    break
            if hit:
                ex.gp_name = hit
                consumed.append(span)
                ex.spans.append((span[0], span[1], 'RACE'))
                break

        tokens = [(mm.group(0), mm.start(), mm.end()) for mm in re.finditer(r"[a-z0-9À-ɏ'-]+", t)]
        # ---- drivers by full name first ("Jack Brabham" before the team "Brabham")
        for full, ds in self.full_sorted:
            if full not in t:
                continue
            for m in re.finditer(r'\b' + re.escape(full) + r'\b', t):
                if free(m.start(), m.end()):
                    self._add_driver(ex, ds, raw, m, t)
                    consumed.append((m.start(), m.end()))
                    ex.spans.append((m.start(), m.end(), 'DRIVER'))

        # ---- circuits (longest alias first)
        for n in (4, 3, 2, 1):
            if ex.circuit:
                break
            for i in range(len(tokens) - n + 1):
                a, b = tokens[i][1], tokens[i + n - 1][2]
                if not free(a, b):
                    continue
                key = compact(t[a:b])
                if len(key) < 3:
                    continue
                ids = self.circuit_lookup.get(key)
                if ids and len(ids) == 1:
                    # "monaco"/"bahrain"/"singapore"... inside a GP name is the race, not a circuit filter
                    if ex.gp_name and key in compact(ex.gp_name):
                        continue
                    if key in ('redbull',):
                        continue
                    cid = next(iter(ids))
                    ex.circuit = {'id': cid, 'name': self.circuit_by_id[cid]['name']}
                    consumed.append((a, b))
                    ex.spans.append((a, b, 'CIRCUIT'))
                    break

        # ---- constructors (longest first)
        found_team = None
        for n in (4, 3, 2, 1):
            if found_team:
                break
            for i in range(len(tokens) - n + 1):
                a, b = tokens[i][1], tokens[i + n - 1][2]
                if not free(a, b):
                    continue
                key = compact(t[a:b])
                if len(key) < 3 or key not in self.constructor_lookup:
                    continue
                # a single word that is a driver surname is a constructor only if it is a curated team alias
                if n == 1 and key in self.by_surname and key not in CONSTRUCTOR_ALIASES:
                    continue
                ids = sorted(self.constructor_lookup[key])
                if len(ids) > 1 and (ex.year_from or ex.year_to):
                    y1, y2 = ex.year_from or self.min_year, ex.year_to or self.max_year
                    narrowed = [i for i in ids if self.constructor_by_id[i]['first'] and
                                self.constructor_by_id[i]['first'] <= y2 and self.constructor_by_id[i]['last'] >= y1]
                    if narrowed:
                        ids = narrowed
                if len(ids) > 1:
                    ex.ambiguous.append({'type': 'constructor', 'mention': raw[a:b] if len(raw) == len(t) else t[a:b],
                                         'candidates': [{'id': c, 'name': self.constructor_by_id[c]['name']} for c in ids]})
                else:
                    found_team = {'id': ids[0], 'name': self.constructor_by_id[ids[0]]['name']}
                consumed.append((a, b))
                ex.spans.append((a, b, 'TEAM'))
                break
        ex.constructor = found_team

        # ---- drivers: surnames, then 3-letter codes (full names were matched before the constructors)
        for (w, a, b) in tokens:
            if not free(a, b) or len(w) < 3:
                continue
            if w in self.by_surname:
                cands = self.by_surname[w]
                # a lower-case common word is only a surname if written with a capital letter
                if w in COMMON_WORDS and not _capitalised(raw, a, b, t):
                    continue
                self._add_driver(ex, cands, raw, (a, b), t)
                consumed.append((a, b))
                ex.spans.append((a, b, 'DRIVER'))
            elif w in self.by_code and len(w) == 3 and raw[a:b].isupper():
                self._add_driver(ex, self.by_code[w], raw, (a, b), t)
                consumed.append((a, b))
                ex.spans.append((a, b, 'DRIVER'))

        # ---- pronouns that refer to the cached driver / team
        ex.pronoun_driver = bool(re.search(r"\b(he|him|his|himself|the driver)\b", t))
        ex.pronoun_team = bool(re.search(r"\b(they|them|their|the team|that team)\b", t))
        return ex

    @staticmethod
    def _team_context(t, a, b):
        before = t[max(0, a - 12):a]
        after = t[b:b + 10]
        return bool(re.search(r"\b(for|at|team|with|the|constructor)\s*$", before)) or after.strip().startswith(('team', 'car', 'racing'))

    def _years(self, t, ex):
        years = [int(y) for y in re.findall(r"\b(19[5-9]\d|20[0-4]\d)\b", t)]
        ex.years = years
        m = re.search(r"\b(?:between|from)\s+(19\d\d|20\d\d)\s+(?:and|to|until|-)\s+(19\d\d|20\d\d)", t) or \
            re.search(r"\b(19\d\d|20\d\d)\s*(?:-|–|to|until)\s*(19\d\d|20\d\d)\b", t)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            ex.year_from, ex.year_to = min(a, b), max(a, b)
            return
        m = re.search(r"\b(?:before|prior to|until|up to|pre)[ -](19\d\d|20\d\d)", t)
        if m:
            ex.year_to = int(m.group(1)) - 1 if 'before' in m.group(0) or 'prior' in m.group(0) or 'pre' in m.group(0) else int(m.group(1))
            return
        m = re.search(r"\b(?:after|post)[ -](19\d\d|20\d\d)", t)
        if m:
            ex.year_from = int(m.group(1)) + 1
            return
        m = re.search(r"\b(?:since|from)\s+(19\d\d|20\d\d)", t)
        if m:
            ex.year_from = int(m.group(1))
            return
        if len(years) == 1:
            ex.year_from = ex.year_to = years[0]
        elif len(years) >= 2:
            ex.year_from, ex.year_to = min(years), max(years)

    def _add_driver(self, ex, candidates, raw, span, t):
        a, b = (span.start(), span.end()) if hasattr(span, 'start') else span
        mention = raw[a:b] if len(raw) == len(t) else t[a:b]
        cands = [c for c in candidates if c['starts']]
        if not cands:
            cands = candidates
        if any(d['id'] == c['id'] for d in ex.drivers for c in cands):
            return
        if len(cands) > 1 and (ex.year_from or ex.year_to):
            y1, y2 = ex.year_from or self.min_year, ex.year_to or self.max_year
            in_years = [c for c in cands if c['first'] and c['first'] <= y2 and c['last'] >= y1]
            if len(in_years) >= 1:
                cands = in_years
        if len(cands) > 1:
            cands = sorted(cands, key=lambda c: -c['starts'])
            if cands[0]['starts'] >= DOMINANCE * max(1, cands[1]['starts']):
                others = ', '.join(f"{c['name']} ({c['starts']} starts)" for c in cands[1:])
                ex.notes.append(f"'{mention}' taken as {cands[0]['name']} ({cands[0]['starts']} starts); "
                                f"other driver(s) with that name: {others}. Use the full name to switch.")
                cands = cands[:1]
        if len(cands) == 1:
            ex.drivers.append({'id': cands[0]['id'], 'name': cands[0]['name'], 'pos': a})
        else:
            ex.ambiguous.append({'type': 'driver', 'mention': mention, 'pos': a,
                                 'candidates': [{'id': c['id'], 'name': c['name'],
                                                 'seasons': f"{c['first']}-{c['last']}", 'starts': c['starts']}
                                                for c in cands]})


# Surnames that are also everyday English words: only taken as a driver when capitalised
COMMON_WORDS = {'will', 'hill', 'brown', 'young', 'long', 'wall', 'king', 'rose', 'white', 'black', 'green',
                'hunt', 'mass', 'fry', 'ward', 'west', 'bell', 'fast', 'race', 'team', 'most', 'best', 'pole',
                'grand', 'more', 'less', 'many', 'much', 'points', 'wins', 'win', 'stop', 'stops', 'lap', 'laps',
                'first', 'last', 'gap', 'top', 'home', 'start', 'starts', 'after', 'before', 'since', 'from',
                'gene', 'harris', 'may', 'march', 'gross', 'bonnier', 'moss', 'love', 'nice', 'pace', 'park',
                'lane', 'rule', 'ring', 'bull', 'red', 'ford', 'sole', 'dry', 'wet', 'son', 'law', 'hall', 'field',
                'driver', 'drivers', 'force', 'courage', 'england', 'ireland', 'holland', 'george', 'james',
                'duncan', 'cross', 'craft', 'fisher', 'banks', 'cannon', 'palm', 'monarch', 'lovely', 'hart',
                'ball', 'grim', 'drake', 'duke', 'gamble', 'herman', 'lucas', 'marsh', 'owen', 'miles', 'oliver',
                'jean', 'kelly', 'gaze', 'martin', 'lewis', 'brooks', 'collins', 'barber', 'carter', 'gardner',
                'glock', 'irvine', 'jones', 'parsons', 'peters', 'miller', 'morgan', 'murray', 'jackson',
                'johnson', 'edwards', 'evans', 'davis', 'clark', 'adams', 'arnold', 'bailey', 'binder',
                'chapman', 'gibson', 'hobbs', 'holmes', 'kennedy', 'nice', 'stuck', 'speed', 'power', 'rain'}


def _capitalised(raw, a, b, t):
    if len(raw) != len(t):
        return True
    if a == 0:                       # a capital at the start of the sentence says nothing
        return False
    return raw[a:a + 1].isupper()


# ---------------------------------------------------------------------- session cache
SLOTS = ['driver', 'driver_b', 'constructor', 'circuit', 'gp_name', 'year_from', 'year_to']


def empty_cache():
    return {'intent': None, 'driver': None, 'driver_b': None, 'constructor': None, 'circuit': None,
            'gp_name': None, 'year_from': None, 'year_to': None}


def slots_from_extraction(ex):
    s = {}
    if ex.drivers:
        ds = sorted(ex.drivers, key=lambda d: d['pos'])
        s['driver'] = {'id': ds[0]['id'], 'name': ds[0]['name']}
        if len(ds) > 1:
            s['driver_b'] = {'id': ds[1]['id'], 'name': ds[1]['name']}
    if ex.constructor:
        s['constructor'] = ex.constructor
    if ex.circuit:
        s['circuit'] = ex.circuit
    if ex.gp_name:
        s['gp_name'] = ex.gp_name
    if ex.year_from is not None or ex.year_to is not None:
        s['year_from'], s['year_to'] = ex.year_from, ex.year_to
    return s


def merge_follow_up(cache, new_slots, ex):
    """A follow-up keeps the cache and replaces only the slots the new message names."""
    merged = {k: cache.get(k) for k in SLOTS}
    if 'year_from' in new_slots or 'year_to' in new_slots:          # the season is one slot
        merged['year_from'], merged['year_to'] = new_slots.get('year_from'), new_slots.get('year_to')
    for k in ('constructor', 'circuit', 'gp_name'):
        if k in new_slots:
            merged[k] = new_slots[k]
    if 'gp_name' in new_slots and 'circuit' not in new_slots:
        merged['circuit'] = None           # a new Grand Prix replaces the place slot
    if 'circuit' in new_slots and 'gp_name' not in new_slots:
        merged['gp_name'] = None
    if 'driver' in new_slots:
        if 'driver_b' in new_slots:
            merged['driver'], merged['driver_b'] = new_slots['driver'], new_slots['driver_b']
        else:
            merged['driver'] = new_slots['driver']      # "What about Norris?" replaces the (first) driver
    return merged
