"""
LLM layer (brief section 3): grounded answers and prediction explanations.

* The prompt has three parts: PERSONA, CONTEXT (question, intent, entities, template, scope and the
  retrieved rows) and TASK (rules). The model never writes Cypher and only sees the retrieved rows.
* Zero-shot and few-shot variants of the same prompt (few-shot adds worked example answers).
* Several models (mixed families and sizes) through the free Gemini API tier:
      gemini-3-flash-preview   Google Gemini 3 Flash (proprietary, large)
      gemini-3.1-flash-lite    Google Gemini 3.1 Flash-Lite (proprietary, small / fast)
      gemini-3.5-flash-lite    Google Gemini 3.5 Flash-Lite (proprietary, small / fast, newer generation)
      gemma-4-31b-it           Google Gemma 4 31B (open weights, dense)
      gemma-4-26b-a4b-it       Google Gemma 4 26B-A4B (open weights, mixture of experts, ~4B active)
  and through the free Groq tier (GROQ_API_KEY):
      openai/gpt-oss-120b      OpenAI gpt-oss 120B (open weights, MoE; reasoning effort 'low')
      openai/gpt-oss-20b       OpenAI gpt-oss 20B (open weights, MoE; reasoning effort 'low')
      qwen/qwen3.8-27b         Alibaba Qwen 3.8 27B (open weights, dense; reasoning off)
* The API key is read from config.txt or the GEMINI_API_KEY environment variable (never committed).
* If a call fails, the caller shows only "API connection error" and uses fallback_answer(), a direct
  reading of the retrieved rows, so the user still sees the facts.
"""
import json
import time
import hashlib
import os

API_ERROR = "API connection error"

MODELS = {
    'gemini-3-flash-preview': {'label': 'Gemini 3 Flash', 'family': 'Gemini (proprietary)', 'size': 'large',
                               'thinking': 'off'},
    'gemini-3.1-flash-lite': {'label': 'Gemini 3.1 Flash-Lite', 'family': 'Gemini (proprietary)', 'size': 'small',
                              'thinking': 'off'},
    'gemini-3.5-flash-lite': {'label': 'Gemini 3.5 Flash-Lite', 'family': 'Gemini (proprietary)', 'size': 'small / fast',
                              'thinking': None},
    'gemma-4-31b-it': {'label': 'Gemma 4 31B', 'family': 'Gemma (open weights)', 'size': '31B dense',
                       'thinking': 'minimal'},
    'gemma-4-26b-a4b-it': {'label': 'Gemma 4 26B-A4B', 'family': 'Gemma (open weights)', 'size': '26B MoE, ~4B active',
                           'thinking': 'minimal'},
    # Groq (free tier, OpenAI-compatible API): other families than Google
    'openai/gpt-oss-120b': {'label': 'GPT-OSS 120B (Groq)', 'family': 'OpenAI gpt-oss (open weights)',
                            'size': '117B MoE, ~5B active', 'provider': 'groq', 'extra': {'reasoning_effort': 'low'}},
    'openai/gpt-oss-20b': {'label': 'GPT-OSS 20B (Groq)', 'family': 'OpenAI gpt-oss (open weights)',
                           'size': '21B MoE, ~3.6B active', 'provider': 'groq', 'extra': {'reasoning_effort': 'low'}},
    'qwen/qwen3.8-27b': {'label': 'Qwen 3.8 27B (Groq)', 'family': 'Qwen (open weights)', 'size': '27B dense',
                         'provider': 'groq', 'extra': {'reasoning_effort': 'none'}},
}
DEFAULT_PAIR = ('gemini-3.5-flash-lite', 'openai/gpt-oss-120b')   # best measured pair, two providers

# ---------------------------------------------------------------------------------------------- prompts
PERSONA = ("You are \"Pit Wall\", the data analyst of a Formula 1 team's strategy desk. You brief engineers and "
           "fans using ONLY the official statistics retrieved from the team's Formula 1 knowledge graph. You are "
           "friendly and conversational, but precise: you never guess, never use outside knowledge, and you say "
           "plainly when the data you were given does not answer the question.")

TASK_RULES = """Answer the user's question using ONLY the CONTEXT above.
Rules:
1. Use only facts that appear in the retrieved rows. Do not use your own knowledge of Formula 1.
2. Quote numbers exactly as they appear in the rows (same value, you may add units such as "points" or "s").
3. Do not add any count, number, name, team, date or season that is not in the context.
4. If the rows do not contain what the question asks (or only part of it), say clearly that the knowledge graph data you have does not answer that part.
5. State the scope of the figures in one short clause (what the data covers or excludes), using the SCOPE line.
6. Be conversational but brief: 1-3 sentences, no lists unless there are several rows, no headings."""

FEW_SHOT = """WORKED EXAMPLES (different questions, showing the expected style):

Example 1
Question: How many podiums did Alonso get at Monaco?
Intent: driver_performance | Entities: driver=Fernando Alonso; circuit=Circuit de Monaco
Scope: Counts are race starts; points are race points only (no sprint points).
Rows: [{"driver": "Fernando Alonso", "starts": 19, "wins": 2, "podiums": 5, "points": 102.0, "avg_finish_position": 7.42}]
Answer: Fernando Alonso has 5 podiums at Monaco, including 2 wins, from 19 starts there (102.0 race points, average finish 7.42). These figures count race starts only and exclude sprint points.

Example 2
Question: Who won the 2010 Bahrain Grand Prix and how many laps did he lead?
Intent: race_facts | Entities: race=Bahrain Grand Prix; season=2010
Scope: Podium = the first three in the official classification.
Rows: [{"race": "Bahrain Grand Prix", "season": 2010, "position": 1, "driver": "Fernando Alonso", "constructor": "Ferrari"}, {"race": "Bahrain Grand Prix", "season": 2010, "position": 2, "driver": "Felipe Massa", "constructor": "Ferrari"}, {"race": "Bahrain Grand Prix", "season": 2010, "position": 3, "driver": "Lewis Hamilton", "constructor": "McLaren"}]
Answer: Fernando Alonso won the 2010 Bahrain Grand Prix for Ferrari, ahead of Felipe Massa (Ferrari) and Lewis Hamilton (McLaren). The knowledge graph data I have does not include laps led, so I can't answer that part.

Example 3
Question: Which drivers changed teams between 2013 and 2014?
Intent: season_history | Entities: seasons=2013-2014
Scope: A driver's team = the constructor he drove most races for in that season.
Rows: [{"driver": "Felipe Massa", "from_team": "Ferrari", "to_team": "Williams"}, {"driver": "Kimi Räikkönen", "from_team": "Lotus F1", "to_team": "Ferrari"}]
Answer: Two drivers changed teams between 2013 and 2014: Felipe Massa moved from Ferrari to Williams, and Kimi Räikkönen moved from Lotus F1 to Ferrari (team = the constructor each drove most races for in that season).
"""


def _entity_text(entities):
    parts = []
    for k, v in entities.items():
        if v in (None, '', []):
            continue
        if isinstance(v, dict):
            v = v.get('name')
        parts.append(f"{k}={v}")
    return '; '.join(parts) or 'none'


def grounded_prompt(question, intent, entities, template_id, scope, rows, few_shot=False, variant='v1'):
    """Return (system, user) prompt text. Persona -> system; Context + Task -> user."""
    rows_json = json.dumps(rows, ensure_ascii=False, default=str)
    context = (f"CONTEXT\nQuestion: {question}\nDetected intent: {intent}\nExtracted entities: {_entity_text(entities)}\n"
               f"Cypher template: {template_id}\nScope: {scope}\nRetrieved rows ({len(rows)}): {rows_json}\n")
    task = "TASK\n" + TASK_RULES
    if variant == 'v2':
        # v2 = the before/after improvement on the weakest metric of the first run (answer correctness):
        # the failures were omitted figures (zero counts, the other side of a comparison), answering a different
        # ranking than the rows (fastest single stop instead of the team ranking) and, for one model with the
        # few-shot examples, losing track of which question to answer.
        task += ("\n7. Before writing, check every number and name you plan to use against the rows; drop anything "
                 "that is not there. Never round or recompute numbers (no percentages, sums or differences that are "
                 "not in the rows)."
                 "\n8. State every figure that directly answers the question, including zero counts (write 0) and "
                 "both drivers' or teams' numbers in a comparison."
                 "\n9. When the rows are a ranking, they are already sorted by the ranking the question asks for: the "
                 "first row is the answer; name it first, then add other columns only as context.")
        user = ((FEW_SHOT + "\n" if few_shot else "") + context + "\n" + task +
                f"\n\nQuestion to answer now (not one of the examples): {question}\nAnswer:")
        return PERSONA, user
    user = (FEW_SHOT + "\n" if few_shot else "") + context + "\n" + task + "\nAnswer:"
    return PERSONA, user


EXPLAIN_PERSONA = ("You are \"Pit Wall\", a Formula 1 data analyst who explains a machine-learning podium "
                   "prediction to a non-technical fan. You only use the numbers you are given.")

EXPLAIN_TASK = """TASK
Write a short explanation (4-6 sentences) of this prediction for a non-technical F1 fan.
Rules:
1. Start with the predicted podium probability and the predicted class exactly as given.
2. Say which features pushed the probability UP and which pushed it DOWN, and roughly by how much (use the
   contribution values in percentage points, rounded to whole points). Mention at least the top 2 of each list
   when they exist.
3. A contribution shows what the model RELIES ON, not what causes a podium. Never say a feature "causes",
   "leads to", "guarantees" or "makes" a podium; say "the model gives it weight" / "pushed the estimate up".
4. Use the pre-race facts from the knowledge graph only if they are listed, and only as supporting context.
5. Do not invent any feature, value, fact, race or name that is not in the context. Do not mention the actual
   result of the race."""


def explanation_prompt(ctx, few_shot=False):
    """ctx: dict with driver, race, probability, threshold, predicted_class, features (list), positive, negative,
    global_importance, kg_facts."""
    lines = ["CONTEXT",
             f"Driver: {ctx['driver']} | Race: {ctx['race']}",
             f"Model: {ctx['model_name']} (Milestone 1). Podium probability: {ctx['probability']:.3f} "
             f"({ctx['probability'] * 100:.1f}%). Decision threshold: {ctx['threshold']:.2f}. "
             f"Predicted class: {ctx['predicted_class']}.",
             f"Baseline (average) model output: {ctx['base_value']:.3f}",
             "Feature values used (name = value, meaning):"]
    for f in ctx['features']:
        lines.append(f"  - {f['name']} = {f['value']} ({f['meaning']})")
    lines.append("Local SHAP contributions that pushed the probability UP (percentage points):")
    lines += [f"  - {c['name']}: +{c['pp']:.1f} pp" for c in ctx['positive']] or ["  - none"]
    lines.append("Local SHAP contributions that pushed the probability DOWN (percentage points):")
    lines += [f"  - {c['name']}: {c['pp']:.1f} pp" for c in ctx['negative']] or ["  - none"]
    lines.append("Global SHAP importance from Milestone 1 (mean |SHAP| on the 2022-24 test seasons, top 5): " +
                 '; '.join(f"{g['feature']} {g['mean_abs_shap']:.3f} ({g['direction']})" for g in ctx['global_importance']))
    if ctx.get('kg_facts'):
        lines.append("Pre-race facts from the knowledge graph (races strictly before this race):")
        lines += [f"  - {k}: {json.dumps(v, ensure_ascii=False, default=str)}" for k, v in ctx['kg_facts'].items()]
    else:
        lines.append("Pre-race facts from the knowledge graph: none available.")
    user = '\n'.join(lines) + '\n\n' + EXPLAIN_TASK + '\nExplanation:'
    if few_shot:
        user = EXPLAIN_EXAMPLE + '\n' + user
    return EXPLAIN_PERSONA, user


EXPLAIN_EXAMPLE = """WORKED EXAMPLE (a different driver and race):
Context summary: probability 0.412 (41.2%), threshold 0.80, predicted class: not podium. UP: grid_pos +18.0 pp,
quali_gap_pct +6.0 pp. DOWN: con_podium_5 -9.0 pp, drv_rank_before -4.0 pp.
Explanation: The model gives this driver a 41.2% chance of a podium, below its 0.80 threshold, so it predicts
"not podium". Starting near the front pushed the estimate up by about 18 points and a small qualifying gap added
about 6 more. Pulling it down, his team's few recent podiums cost about 9 points and his championship position
about 4. These are the signals the model relies on, not causes of the result.
"""


# ---------------------------------------------------------------------------------------------- calling
class LLMClient:
    def __init__(self, api_key, cache_path=None, use_cache=False, max_retries=5, timeout_s=90, groq_key=None):
        self.api_key = api_key
        self.groq_key = groq_key
        self.timeout_s = timeout_s
        self.client = None
        if api_key:
            from google import genai
            from google.genai import types
            self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        self.cache_path, self.use_cache, self.max_retries = cache_path, use_cache, max_retries
        self.cache = {}
        if use_cache and cache_path and os.path.exists(cache_path):
            with open(cache_path, encoding='utf-8') as f:
                for line in f:
                    try:
                        d = json.loads(line)
                        self.cache[d['key']] = d
                    except Exception:
                        pass

    def generate(self, model, system, user, temperature=0.0, max_output_tokens=600):
        """Return dict(text, latency_s, input_tokens, output_tokens, error, model)."""
        key = hashlib.sha1(json.dumps([model, system, user, temperature]).encode()).hexdigest()
        if self.use_cache and key in self.cache:
            d = dict(self.cache[key]); d['cached'] = True
            return d
        out = {'model': model, 'text': None, 'latency_s': None, 'input_tokens': None, 'output_tokens': None,
               'error': None, 'cached': False}
        if MODELS.get(model, {}).get('provider') == 'groq':
            return self._groq(model, system, user, temperature, max_output_tokens, out, key)
        if self.client is None:
            out['error'] = 'missing API key'
            return out
        from google.genai import types
        info = MODELS.get(model, {})
        cfg = {'temperature': temperature, 'max_output_tokens': max_output_tokens}
        if info.get('thinking') == 'off':                 # Gemini: no hidden reasoning tokens (fair latency/tokens)
            cfg['thinking_config'] = types.ThinkingConfig(thinking_budget=0)
        elif info.get('thinking') == 'minimal':           # Gemma 4 only accepts a thinking level
            cfg['thinking_config'] = types.ThinkingConfig(thinking_level='minimal')
        if model.startswith('gemma'):
            contents = system + "\n\n" + user           # Gemma: persona sent as the first part of the prompt
        else:
            cfg['system_instruction'] = system
            contents = user
        last = None
        for attempt in range(self.max_retries):
            t0 = time.time()
            try:
                r = self.client.models.generate_content(model=model, contents=contents,
                                                        config=types.GenerateContentConfig(**cfg))
                out['latency_s'] = round(time.time() - t0, 3)
                out['text'] = (r.text or '').strip()
                u = r.usage_metadata
                out['input_tokens'] = getattr(u, 'prompt_token_count', None)
                out['output_tokens'] = (getattr(u, 'candidates_token_count', 0) or 0)
                out['error'] = None
                if self.use_cache and self.cache_path:
                    rec = dict(out, key=key)
                    self.cache[key] = rec
                    with open(self.cache_path, 'a', encoding='utf-8') as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                return out
            except Exception as e:                      # 503 overloaded / 429 rate limit / network
                last = str(e)
                if attempt < self.max_retries - 1:
                    wait = 30 if '429' in last else (8 * (attempt + 1) if '503' in last else 3)
                    time.sleep(wait)
        out['error'] = last[:300] if last else 'unknown error'
        return out


    def _groq(self, model, system, user, temperature, max_output_tokens, out, key):
        """Groq (OpenAI-compatible chat completions). Same prompt: persona as the system message."""
        if not self.groq_key:
            out['error'] = 'missing GROQ_API_KEY'
            return out
        import httpx
        body = {'model': model, 'temperature': temperature, 'max_completion_tokens': max_output_tokens,
                'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
        extra = MODELS[model].get('extra') or {}
        body.update(extra)
        last = None
        for attempt in range(self.max_retries):
            t0 = time.time()
            try:
                r = httpx.post('https://api.groq.com/openai/v1/chat/completions', json=body, timeout=self.timeout_s,
                               headers={'Authorization': f'Bearer {self.groq_key}'})
                if r.status_code != 200:
                    raise RuntimeError(f'{r.status_code} {r.text[:200]}')
                d = r.json()
                out['latency_s'] = round(time.time() - t0, 3)
                text = (d['choices'][0]['message'].get('content') or '').strip()
                if '</think>' in text:                       # reasoning models may inline their thoughts
                    text = text.split('</think>')[-1].strip()
                out['text'] = text
                u = d.get('usage', {})
                out['input_tokens'] = u.get('prompt_tokens')
                out['output_tokens'] = u.get('completion_tokens')
                out['error'] = None
                if self.use_cache and self.cache_path:
                    rec = dict(out, key=key)
                    self.cache[key] = rec
                    with open(self.cache_path, 'a', encoding='utf-8') as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                return out
            except Exception as e:
                last = str(e)
                if attempt < self.max_retries - 1:
                    time.sleep(20 if '429' in last else 3 * (attempt + 1))
        out['error'] = last[:300] if last else 'unknown error'
        return out


# ---------------------------------------------------------------------------------------------- fallback
def _fmt(v):
    if isinstance(v, float) and v.is_integer():
        return str(v)
    if isinstance(v, list):
        return ', '.join(str(x) for x in v) if v else 'none'
    return str(v)


def fallback_answer(rows, template_id='', max_rows=10):
    """Direct reading of the retrieved rows (used when the API key is missing or the call fails)."""
    if not rows:
        return "The knowledge graph has no data for that question."
    head = f"From the knowledge graph ({template_id}):" if template_id else "From the knowledge graph:"
    if len(rows) == 1:
        return head + " " + "; ".join(f"{k.replace('_', ' ')}: {_fmt(v)}" for k, v in rows[0].items()) + "."
    lines = [head]
    for r in rows[:max_rows]:
        lines.append("- " + "; ".join(f"{k.replace('_', ' ')}: {_fmt(v)}" for k, v in r.items()))
    if len(rows) > max_rows:
        lines.append(f"(+{len(rows) - max_rows} more rows)")
    return "\n".join(lines)
