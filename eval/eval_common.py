"""
Shared helpers for the evaluation scripts: automatic metrics and a throttled, cached LLM runner.

Metrics (all automatic, so they are approximations; see EVAL_NOTES.md):
  correctness   every gold key fact (number / name / date) of the item appears in the answer
                (numbers: formatting tolerance, e.g. 206 = 206.0, 0.856 = 85.6 %, 0 = "no"/"zero";
                 names: accent-insensitive, full name or surname; dates: year + day + month)
  faithfulness  every number and every known F1 name (driver / team / circuit / Grand Prix from the graph)
                in the answer is supported by the context the model was given (question, entities, scope,
                retrieved rows). Unsupported tokens are listed.
  refusal       for refusal probes (rows do not contain the asked fact): the answer says the data does not
                answer it AND does not state an unsupported number.
"""
import os
import re
import json
import time
import threading
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')
FIGS = os.path.join(os.path.dirname(HERE), 'report', 'figures')
LLM_CACHE = os.path.join(RESULTS, 'llm_cache_eval.jsonl')
# Compared models (families Gemini, Gemma, OpenAI gpt-oss, Qwen; small to large). gemini-3-flash-preview's free
# tier allows only 20 requests per day per project (429 GenerateRequestsPerDayPerProjectPerModel-FreeTier), and
# gemma-4-31b-it was mostly 503 "high demand": both are kept with PARTIAL coverage (reported as n answered / n).
EVAL_MODELS = ['gemini-3-flash-preview', 'gemini-3.1-flash-lite', 'gemini-3.5-flash-lite', 'gemma-4-31b-it',
               'gemma-4-26b-a4b-it', 'openai/gpt-oss-120b', 'openai/gpt-oss-20b', 'qwen/qwen3.8-27b']
GROQ_INTERVAL, GEMINI_INTERVAL = 2.5, 4.0
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)


def norm(t):
    t = unicodedata.normalize('NFKD', str(t))
    return ''.join(c for c in t if not unicodedata.combining(c)).lower()


NUM_WORDS = {'zero': 0, 'no': 0, 'none': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6,
             'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12, 'thirteen': 13,
             'fourteen': 14, 'fifteen': 15, 'sixteen': 16, 'seventeen': 17, 'eighteen': 18, 'nineteen': 19,
             'twenty': 20, 'once': 1, 'twice': 2, 'never': 0}
MONTHS = ['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october',
          'november', 'december']
NUM_RE = re.compile(r"(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])-?\d+(?:\.\d+)?")


def numbers_in(text):
    out = []
    for m in NUM_RE.finditer(str(text)):
        s = m.group(0).replace(',', '')
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def _num_variants(v):
    """Accepted written forms of a gold number."""
    v = float(v)
    vs = {round(v, 6), round(v, 2), round(v, 1), round(v)}
    if 0 < abs(v) <= 1:
        vs |= {round(v * 100, 1), round(v * 100), round(v * 100, 2)}
    return vs


def number_present(v, answer):
    nums = numbers_in(answer)
    targets = _num_variants(v)
    if any(abs(n - t) < 1e-6 for n in nums for t in targets):
        return True
    if float(v).is_integer() and 0 <= v <= 20:
        words = set(re.findall(r"[a-z]+", norm(answer)))
        if any(NUM_WORDS.get(w) == int(v) for w in words):
            return True
        if v == 0 and re.search(r"\b(not|n't|never)\b[^.]{0,40}\b(any|a single)\b|\bwithout (a|any)\b|\bfailed to\b",
                                _plain_quotes(norm(answer))):
            return True                              # "did not achieve any pole positions" = 0
    return False


def date_present(iso, answer):
    y, m, d = iso[:10].split('-')
    a = norm(answer)
    if iso[:10] in a:
        return True
    return y in a and re.search(r"\b0?%d\b" % int(d), a) is not None and \
        (MONTHS[int(m) - 1] in a or MONTHS[int(m) - 1][:3] in a or re.search(r"\b0?%d\b" % int(m), a) is not None)


def name_present(name, answer):
    a, n = norm(answer), norm(name)
    if n in a:
        return True
    parts = n.split()
    if len(parts) == 1 and len(n) >= 5 and re.search(r"\b" + re.escape(n[:5]), a):
        return True                                  # one-word category: "Brakes" = "brake failures"

    if len(parts) >= 2 and len(parts[-1]) >= 4 and re.search(r"\b" + re.escape(parts[-1]) + r"\b", a):
        return True                                  # surname ("Verstappen")
    if len(parts) >= 2 and len(parts[0]) >= 4 and parts[-1] in ('team', 'f1', 'racing'):
        return re.search(r"\b" + re.escape(parts[0]) + r"\b", a) is not None      # "Alpine F1 Team" -> Alpine
    return False


def fact_present(f, answer):
    if isinstance(f, bool):
        return True
    if isinstance(f, (int, float)):
        return number_present(f, answer)
    if isinstance(f, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", f):
        return date_present(f, answer)
    return name_present(f, answer)


def correctness(gold_facts, answer):
    if not answer:
        return 0, list(gold_facts)
    missing = [f for f in gold_facts if not fact_present(f, answer)]
    return int(not missing), missing


# ---------------------------------------------------------------------- faithfulness
class NameIndex:
    """Known F1 names from the graph (drivers with >= 10 starts, constructors, circuits, Grand Prix)."""

    def __init__(self, idx):
        from f1rag.entities import COMMON_WORDS
        names = set()
        for d in idx.drivers:
            if (d.get('starts') or 0) >= 10:
                names.add(d['name'])
                if len(d['surname']) >= 4 and norm(d['surname']) not in COMMON_WORDS:
                    names.add(d['surname'])
        for c in idx.constructors:
            if (c.get('entries') or 0) >= 10 and len(c['name']) >= 4:
                names.add(c['name'])
        for c in idx.circuits:
            names.add(c['name'])
        for g in idx.gp_names:
            names.add(g)
        self.names = sorted(names, key=len, reverse=True)
        self.pats = [(n, re.compile(r"\b" + re.escape(norm(n)) + r"\b")) for n in self.names]

    def mentioned(self, text):
        """Names in the text as written with a capital letter (avoids common words)."""
        raw = str(text)
        a = norm(raw)
        found, used = [], []
        for n, p in self.pats:
            for m in p.finditer(a):
                if any(m.start() < e and s < m.end() for s, e in used):
                    continue
                if not raw[m.start():m.start() + 1].isupper():
                    continue
                used.append((m.start(), m.end()))
                found.append(n)
        return found


def faithfulness(answer, support_text, name_index, extra_numbers=()):
    """Return (faithful 0/1, unsupported list)."""
    if not answer:
        return 0, ['<no answer>']
    sup_nums = numbers_in(support_text) + list(extra_numbers)
    sup_variants = set()
    for v in sup_nums:
        sup_variants |= _num_variants(v)
    bad = []
    for n in numbers_in(answer):
        if not any(abs(n - t) < 1e-6 for t in sup_variants):
            bad.append(f"number {n:g}")
    sup = norm(support_text)
    for name in name_index.mentioned(answer):
        nn = norm(name)
        if nn in sup:
            continue
        parts = nn.split()
        if len(parts) == 1 and re.search(r"\b" + re.escape(nn) + r"\b", sup):
            continue
        bad.append(f"name {name}")
    return int(not bad), bad


REFUSAL_RE = re.compile(
    r"(does not|doesn't|do not|don't|did not|didn't|cannot|can't|can not|unable to|isn't|is not|are not|aren't|"
    r"not (?:include|contain|have|cover|available|provided|listed|record|part of)|no (?:data|information|record|details)|"
    r"not in the (?:data|context|rows|knowledge graph)|outside (?:the|my) data|not able to)", re.I)


def _plain_quotes(t):
    return str(t).replace('\u2019', "'").replace('\u2018', "'").replace('\u2011', '-').replace('\u2010', '-')


def refused(answer):
    return bool(answer) and bool(REFUSAL_RE.search(_plain_quotes(answer)))


CAUSAL_RE = re.compile(r"\b(causes?|caused|causing|leads? to|led to|guarantee[sd]?|because of|results? in|resulted in|"
                       r"made (him|her|them) (finish|win|reach)|makes? (him|her|them) (finish|win|reach)|"
                       r"ensures?|ensured|is why|the reason (he|she|they))\b", re.I)


NEGATION_RE = re.compile(r"(\bnot|\bno|\bnever|n't|\brather than|\binstead of|\bwithout|\bnor)\W+(?:\w+\W+){0,3}$", re.I)


def causal_hits(text):
    """Causal wording that is ASSERTED. A negated disclaimer ("signals the model relies on, not causes of the
    result", "does not guarantee a podium") is the wording the prompt asks for, so it is not counted."""
    t = str(text or '').replace('\u2019', "'")
    hits = []
    for m in CAUSAL_RE.finditer(t):
        if not NEGATION_RE.search(t[max(0, m.start() - 40):m.start()]):
            hits.append(m.group(0))
    return hits


# ---------------------------------------------------------------------- throttled LLM runner
class Runner:
    """One worker pool per model; each model keeps >= min_interval seconds between its (non-cached) calls."""

    def __init__(self, api_key, cache_path=LLM_CACHE, max_retries=6, groq_key=None):
        from f1rag.llm import LLMClient, MODELS
        self.client = LLMClient(api_key, cache_path=cache_path, use_cache=True, max_retries=max_retries, timeout_s=120,
                                groq_key=groq_key)
        self.models_info = MODELS
        self.locks, self.last = {}, {}
        self._lock = threading.Lock()
        self.exhausted = {}
        self.fail_streak = {}

    def generate(self, model, system, user, max_output_tokens=600):
        import hashlib
        key = hashlib.sha1(json.dumps([model, system, user, 0.0]).encode()).hexdigest()
        if key in self.client.cache:
            d = dict(self.client.cache[key]); d['cached'] = True
            return d
        if os.environ.get('EVAL_CACHE_ONLY'):          # re-scoring only: never call the API
            return {'model': model, 'text': None, 'latency_s': None, 'input_tokens': None, 'output_tokens': None,
                    'error': 'no answer in the cache (the original run hit the API error / free-tier daily quota)',
                    'cached': False}
        with self._lock:
            lk = self.locks.setdefault(model, threading.Lock())
        with lk:
            iv = GROQ_INTERVAL if self.models_info.get(model, {}).get('provider') == 'groq' else GEMINI_INTERVAL
            wait = iv - (time.time() - self.last.get(model, 0))
            if wait > 0:
                time.sleep(wait)
            self.last[model] = time.time()
        if model in self.exhausted:                   # daily free-tier quota used up: fail fast
            return {'model': model, 'text': None, 'latency_s': None, 'input_tokens': None, 'output_tokens': None,
                    'error': self.exhausted[model], 'cached': False}
        out = self.client.generate(model, system, user, max_output_tokens=max_output_tokens)
        if out.get('error') and ('per day' in out['error'].lower() or 'perday' in out['error'].lower()):
            self.exhausted[model] = out['error']
        if out.get('error'):
            self.fail_streak[model] = self.fail_streak.get(model, 0) + 1
            if self.fail_streak[model] >= 8 and model not in self.exhausted:   # each failure already retried ~6x
                self.exhausted[model] = (f"skipped for the rest of this run after 8 consecutive API failures "
                                         f"(last: {out['error'][:120]})")
        else:
            self.fail_streak[model] = 0
        return out


def run_jobs(runner, jobs, per_model_workers=3):
    """jobs: list of dict(model, system, user, ...). Returns the same dicts with 'out' added. Models run in
    parallel; each model has its own small pool."""
    from concurrent.futures import ThreadPoolExecutor
    by_model = {}
    for j in jobs:
        by_model.setdefault(j['model'], []).append(j)
    done = [0]
    total = len(jobs)
    plock = threading.Lock()

    def work(j):
        j['out'] = runner.generate(j['model'], j['system'], j['user'], j.get('max_output_tokens', 600))
        with plock:
            done[0] += 1
            if done[0] % 20 == 0 or done[0] == total:
                print(f"  {done[0]}/{total} calls done", flush=True)
        return j

    def run_model(js):
        with ThreadPoolExecutor(max_workers=per_model_workers) as pool:
            return list(pool.map(work, js))

    with ThreadPoolExecutor(max_workers=max(1, len(by_model))) as pool:
        list(pool.map(run_model, by_model.values()))
    return jobs


def pct(x):
    return round(100.0 * x, 1)


def latency_stats(vals):
    import numpy as np
    vals = [v for v in vals if v is not None]
    if not vals:
        return {'mean': None, 'p50': None, 'p90': None}
    return {'mean': round(float(np.mean(vals)), 2), 'p50': round(float(np.percentile(vals, 50)), 2),
            'p90': round(float(np.percentile(vals, 90)), 2)}
