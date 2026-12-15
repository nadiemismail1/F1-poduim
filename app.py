"""
Pit Wall - Formula 1 Graph-RAG assistant (Milestone 3).

    streamlit run app.py

Two views:
  * Chat              grounded question answering over the Milestone 2 Neo4j knowledge graph
                      (intent -> entities -> parameterised Cypher template -> two LLMs answer from the rows)
  * Podium prediction the saved Milestone 1 model, pre-filled from the chat or filled by hand, with live
                      SHAP / LIME and an LLM explanation that uses only the local contributions.
Settings / secrets: config.txt or environment variables (see config.example.txt).
"""
import json
import time

import pandas as pd
import streamlit as st

from f1rag import config
from f1rag.llm import MODELS, DEFAULT_PAIR, API_ERROR, explanation_prompt
from f1rag.intents import OUT_OF_SCOPE_MESSAGE
from f1rag.predict import RANKS as RANKS_

st.set_page_config(page_title="Pit Wall - F1 Graph-RAG", page_icon="🏁", layout="wide")

# gray = a value the user did not supply (training median or pre-race data) and has not changed; see the prediction view
st.markdown("""
<style>
[class*="st-key-fbox_default_"] input { color: #8a8f98 !important; background-color: #eef0f3 !important; font-style: italic; }
[class*="st-key-fbox_default_"] label p { color: #8a8f98 !important; }
[class*="st-key-fbox_default_"] [data-testid="stCheckbox"] p { color: #8a8f98 !important; }
.small-note { color: #6b7280; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

LABEL_COLOURS = {'Driver': '#4C78A8', 'Constructor': '#F58518', 'Circuit': '#54A24B', 'Race': '#E45756',
                 'Season': '#B279A2', 'Result': '#9D9D9D', 'Qualifying': '#72B7B2', 'PitStop': '#EECA3B',
                 'Status': '#FF9DA6'}
CANT_ANSWER = ("weather and track temperature, tyres and compounds, lap times and fastest laps, sprint races, "
               "salaries / budgets / contracts, engine suppliers, penalties and the reasons behind incidents, "
               "news, rumours and opinions, the future (2025+), and anything outside Formula 1.")
SS = st.session_state


# ---------------------------------------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Connecting to the knowledge graph and loading the models ...")
def get_assistant():
    from f1rag.pipeline import Assistant
    return Assistant(llm_cache=False, max_retries=2)


def init_state():
    if 'chat_state' not in SS:
        SS.chat_state = ASSISTANT.new_state()
        SS.history = []                  # [{'role': 'user'|'assistant', 'text' | 'turn'}]
    SS.setdefault('pred_loaded', {})     # feature -> (value, source) last loaded into the form
    SS.setdefault('pred_rejected', [])   # values from the chat message that failed validation
    SS.setdefault('pred_result', None)
    SS.setdefault('pred_info', None)


try:
    ASSISTANT = get_assistant()
except Exception as e:                      # Neo4j not reachable / graph not loaded
    st.error("Could not connect to the Neo4j knowledge graph: " + str(e)[:300])
    st.markdown("**How to fix:** start Neo4j (Desktop / Aura / local server) with the Milestone 2 graph loaded "
                "(`python Create_kg.py`), then put its connection in `config.txt` "
                "(`NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, optional `NEO4J_DATABASE`) or the same-named "
                "environment variables, and reload this page.")
    st.stop()
try:
    if not ASSISTANT.index.drivers:
        st.error("Connected to Neo4j, but the database is empty. Load the Milestone 2 graph first "
                 "(`python Create_kg.py`) and reload.")
        st.stop()
except Exception as e:
    st.error(str(e)[:300])
    st.stop()
init_state()
HAS_KEY = bool(ASSISTANT.cfg.get('GEMINI_API_KEY'))

# ---------------------------------------------------------------------------------------------- sidebar
if 'goto_view' in SS:                       # switch to the prediction view after a chat prediction turn
    SS.view = SS.pop('goto_view')
with st.sidebar:
    st.title("🏁 Pit Wall")
    st.caption("Formula 1 Graph-RAG assistant · Milestone 3")
    view = st.radio("View", ["Chat", "Podium prediction"], key='view', horizontal=True)
    st.divider()
    st.subheader("Language models")
    pair = st.multiselect("Two models answer side by side", list(MODELS), default=list(DEFAULT_PAIR),
                          max_selections=2, format_func=lambda m: f"{MODELS[m]['label']} ({m})", key='pair')
    if len(pair) != 2:
        st.warning("Pick two models to compare (one is used if only one is selected).")
    few_shot = st.toggle("Few-shot prompt (worked examples)", value=True, key='few_shot')
    variant = st.radio("Prompt version", ['v1', 'v2'], index=1, horizontal=True, key='variant',
                       help="v2 (default, the improved prompt of the report's before/after section) adds three rules: "
                            "check every number against the rows, state every figure that answers the question "
                            "(including zeros and both sides of a comparison), and read a ranking from its first "
                            "row. It also repeats the question at the end of the prompt.")
    missing = [k for k in ('GEMINI_API_KEY', 'GROQ_API_KEY') if not ASSISTANT.cfg.get(k)]
    if missing:
        st.warning(f"No {' / '.join(missing)} found (config.txt or environment). Models that need "
                   f"{'it' if len(missing) == 1 else 'them'} fall back to a direct reading of the retrieved rows.")
    if ASSISTANT.embed is None:
        st.caption("Embedding intent classifier unavailable: rule-based classifier only. "
                   + (ASSISTANT.embed_error or ''))
    st.divider()
    st.subheader("Conversation memory")
    c = SS.chat_state['cache']
    def _n(v):
        return v['name'] if isinstance(v, dict) else v
    yrs = (f"{c.get('year_from') or '…'}–{c.get('year_to') or '…'}"
           if (c.get('year_from') or c.get('year_to')) else None)
    mem = {'intent': c.get('intent'), 'driver': _n(c.get('driver')), 'second driver': _n(c.get('driver_b')),
           'team': _n(c.get('constructor')), 'circuit': _n(c.get('circuit')), 'Grand Prix': c.get('gp_name'),
           'seasons': yrs}
    st.table(pd.DataFrame([{'slot': k, 'value': '' if v is None else str(v)} for k, v in mem.items()]),
             hide_index=True)                # st.table wraps long values instead of cutting them off
    if SS.chat_state.get('pending'):
        st.caption("Waiting for you to say which "
                   f"'{SS.chat_state['pending']['ambiguous']['mention']}' you mean.")
    if st.button("Clear conversation", width='stretch'):
        SS.chat_state = ASSISTANT.new_state()
        SS.history = []
        st.rerun()
    st.divider()
    with st.expander("What I can't answer"):
        st.markdown("The knowledge graph holds World Championship results 1950-2024 (drivers, constructors, "
                    "circuits, races, results, qualifying, pit stops). I refuse questions about " + CANT_ANSWER)


# ---------------------------------------------------------------------------------------------- chat helpers
def dot_graph(graph):
    ids = {n['id']: f"n{i}" for i, n in enumerate(graph['nodes'])}
    lines = ['digraph G {', 'rankdir=LR; bgcolor="transparent";',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, fontcolor="white"];',
             'edge [fontname="Helvetica", fontsize=8, color="#888888", fontcolor="#555555"];']
    for n in graph['nodes']:
        cap = str(n['caption'])
        cap = (cap[:34] + '…') if len(cap) > 35 else cap
        cap = cap.replace('"', "'")
        col = LABEL_COLOURS.get(n['label'], '#777777')
        lines.append(f'{ids[n["id"]]} [label="{n["label"]}\\n{cap}", fillcolor="{col}"];')
    for e in graph['edges']:
        if e['source'] in ids and e['target'] in ids:
            lines.append(f'{ids[e["source"]]} -> {ids[e["target"]]} [label="{e["type"]}"];')
    lines.append('}')
    return '\n'.join(lines)


KEY_PROPS = ['driverId', 'constructorId', 'circuitId', 'raceId', 'resultId', 'qualifyId', 'year', 'round', 'date',
             'position', 'positionOrder', 'grid', 'points', 'status', 'stop', 'lap', 'duration', 'milliseconds',
             'nationality', 'circuit_country']


def node_table(graph):
    rows = []
    for n in graph['nodes']:
        props = {k: n['properties'][k] for k in KEY_PROPS if k in n['properties']}
        rows.append({'label': n['label'], 'caption': n['caption'], 'key properties': json.dumps(props, default=str)})
    return pd.DataFrame(rows)


def edge_tables(graph):
    cap = {n['id']: f"{n['label']} · {n['caption']}" for n in graph['nodes']}
    rows, statements = [], []
    for e in graph['edges']:
        a, b = cap.get(e['source'], '?'), cap.get(e['target'], '?')
        rows.append({'from': a, 'relationship': e['type'], 'to': b})
        statements.append(f"({a}) -[:{e['type']}]-> ({b})")
    return pd.DataFrame(rows), statements


def show_values(turn):
    """Non-graphical answers (counts, maxima, averages): the value(s) themselves, up front."""
    rows = turn.get('rows') or []
    if len(rows) == 1:
        r = rows[0]
        nums = {k: v for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if nums:
            st.markdown("**Retrieved value(s)**")
            items = list(nums.items())[:8]
            cols = st.columns(min(4, len(items)))
            for i, (k, v) in enumerate(items):
                cols[i % len(cols)].metric(k.replace('_', ' '), v)


def show_trace(turn):
    with st.expander("How I answered (intent, entities, Cypher, retrieved rows, subgraph)"):
        a, b = st.columns(2)
        with a:
            st.markdown(f"**Intent:** `{turn['intent']}`  \n**Method:** {turn['intent_method']}")
            if turn.get('rule_prediction'):
                st.caption("Rule-based scores: " + json.dumps(turn['rule_prediction']['detail'].get('scores', {})))
            if turn.get('embedding_prediction'):
                ep = turn['embedding_prediction']
                top = dict(list(ep['detail'].get('scores', {}).items())[:3])
                st.caption(f"Embedding similarity: {ep['label']} (score {ep['score']}); top-3 {json.dumps(top)}")
            st.markdown(f"**Follow-up:** {'yes (merged with the conversation memory)' if turn['follow_up'] else 'no'}")
        with b:
            ents = turn.get('entities') or {}
            st.markdown("**Extracted entities**")
            st.json({k: v for k, v in ents.items() if v not in (None, [], False, '') and k != 'masked_text'},
                    expanded=False)
            if ents.get('masked_text'):
                st.caption("Masked text (embedding input): " + ents['masked_text'])
            if turn.get('slots'):
                st.markdown("**Slots used**")
                st.json({k: (v['name'] if isinstance(v, dict) else v) for k, v in turn['slots'].items()
                         if v is not None}, expanded=False)
        for n in turn.get('notes') or []:
            st.caption("Assumption: " + n)
        if turn.get('template'):
            st.markdown(f"**Cypher template:** `{turn['template']}`" +
                        (f"  \n**Scope:** {turn['scope']}" if turn.get('scope') else ''))
        if turn.get('cypher'):
            st.code(turn['cypher'], language='cypher')
            st.markdown("**Parameters**")
            st.json({k: v for k, v in (turn.get('params') or {}).items() if v is not None}, expanded=False)
        if turn.get('rows'):
            show_values(turn)
            st.markdown(f"**Retrieved rows ({len(turn['rows'])})**")
            st.dataframe(pd.DataFrame(turn['rows']).astype(str), hide_index=True, width='stretch')
        g = turn.get('graph')
        if g and g.get('nodes'):
            st.markdown(f"**Subgraph behind the answer** ({len(g['nodes'])} nodes, {len(g['edges'])} relationships; "
                        "a sample of the paths the figures were computed from)")
            st.graphviz_chart(dot_graph(g), width='stretch')
            t1, t2 = st.tabs(["Nodes", "Relationships"])
            with t1:
                st.dataframe(node_table(g), hide_index=True, width='stretch')
            with t2:
                df, statements = edge_tables(g)
                st.dataframe(df, hide_index=True, width='stretch')
                st.code('\n'.join(statements[:40]), language=None)
            st.markdown("**Subgraph query**")
            st.code(g['cypher'], language='cypher')
        elif g and g.get('error'):
            st.caption("Subgraph could not be drawn: " + g['error'])
        st.caption("Timings (s): " + json.dumps(turn.get('timings', {})))


def show_answers(turn):
    outs = turn.get('answers') or []
    if not outs:
        return
    cols = st.columns(len(outs))
    for col, o in zip(cols, outs):
        with col:
            m = o['model']
            st.markdown(f"**{MODELS.get(m, {}).get('label', m)}** · `{m}`")
            if o.get('fallback'):
                st.error(API_ERROR)
                st.markdown("*Wording taken directly from the retrieved results:*")
                st.markdown(o['fallback'].replace('\n', '  \n'))
            else:
                st.markdown(o['display'])
            lat = f"{o['latency_s']:.2f} s" if o.get('latency_s') is not None else "–"
            toks = (f"{o['input_tokens']} in / {o['output_tokens']} out tokens"
                    if o.get('input_tokens') is not None else "tokens –")
            st.caption(f"latency {lat} · {toks}" + (" · cached" if o.get('cached') else ''))


def show_memory_use(turn):
    """For a follow-up, say which slots came from the conversation memory and which from this message."""
    if not turn.get('follow_up') or not turn.get('slots'):
        return
    before, slots = turn.get('cache_before') or {}, turn['slots']
    names = {'driver': 'driver', 'driver_b': 'second driver', 'constructor': 'team', 'circuit': 'circuit',
             'gp_name': 'Grand Prix'}

    def _v(v):
        return v['name'] if isinstance(v, dict) else v
    kept, new = [], []
    for k, lab in names.items():
        if slots.get(k) not in (None, ''):
            (kept if _v(slots[k]) == _v(before.get(k)) else new).append(f"{lab} = {_v(slots[k])}")
    yf, yt = slots.get('year_from'), slots.get('year_to')
    if yf is not None or yt is not None:
        yrs = str(yf) if yf == yt else f"{yf or '…'}–{yt or '…'}"
        same = (yf, yt) == (before.get('year_from'), before.get('year_to'))
        (kept if same else new).append(f"seasons = {yrs}")
    st.caption("Follow-up · kept from the conversation memory: " + (', '.join(kept) or 'nothing') +
               " · new in this message: " + (', '.join(new) or 'nothing'))


def render_turn(turn, idx):
    kind = turn['kind']
    if kind in ('answer', 'empty'):
        show_memory_use(turn)
    for n in turn.get('notes') or []:
        if kind != 'refusal':
            st.info(n, icon="ℹ️")
    if kind == 'refusal':
        st.markdown(turn['message'])               # out of scope: no retrieval trace
        return
    if kind == 'clarify':
        st.markdown(turn['message'])
        return
    if kind == 'prediction':
        st.markdown(turn['message'])
        if st.button("Open the prediction form", key=f"open_pred_{idx}"):
            load_prefill_from_chat(turn['prediction'])
            SS.goto_view = "Podium prediction"
            st.rerun()
        return
    if kind == 'empty':
        st.markdown(turn['message'])
        show_trace(turn)
        return
    show_answers(turn)
    show_trace(turn)


def chat_view():
    st.header("Ask about Formula 1 (World Championship 1950-2024)")
    if not SS.history:
        st.markdown("<span class='small-note'>Try: <i>How many wins did Hamilton have at Silverstone before 2020?</i> · "
                    "<i>What about Verstappen?</i> · <i>Who won the 2019 German Grand Prix?</i> · "
                    "<i>Compare Hamilton and Bottas as team-mates</i> · "
                    "<i>Predict Norris at the 2024 Miami Grand Prix starting 3rd</i></span>",
                    unsafe_allow_html=True)
    for i, h in enumerate(SS.history):
        with st.chat_message(h['role']):
            if h['role'] == 'user':
                st.markdown(h['text'])
            else:
                render_turn(h['turn'], i)
    q = st.chat_input("Ask a question about F1 results, drivers, teams, races, qualifying or pit stops")
    if q:
        SS.history.append({'role': 'user', 'text': q})
        with st.chat_message('user'):
            st.markdown(q)
        with st.chat_message('assistant'):
            with st.spinner("Retrieving from the knowledge graph and asking the models ..."):
                models = tuple(pair) if pair else DEFAULT_PAIR
                try:
                    turn = ASSISTANT.handle(q, SS.chat_state, models=models, few_shot=few_shot, variant=variant)
                except Exception as e:
                    st.error("Something went wrong while answering: " + str(e)[:300])
                    return
        SS.history.append({'role': 'assistant', 'turn': turn})
        if turn['kind'] == 'prediction':
            load_prefill_from_chat(turn['prediction'])
            SS.goto_view = "Podium prediction"
        st.rerun()


# ---------------------------------------------------------------------------------------------- prediction helpers
def _widget_value(f, v):
    from f1rag.predict import FEATURE_SPECS
    k = FEATURE_SPECS[f]['kind']
    if v is None:
        return None
    if k == 'bool':
        return bool(int(v))
    if k == 'int':
        return int(round(float(v)))
    return float(v)


def load_values(values):
    """Put {feature: {'value', 'source'}} into the form widgets. Values typed in the chat that are outside the
    valid range are refused (shown as an error) and replaced by the computed / default value."""
    from f1rag.predict import FEATURE_SPECS
    pm = ASSISTANT.podium
    SS.pred_rejected = []
    loaded = {}
    for f in pm.features:
        item = values.get(f) or {'value': pm.medians[f], 'source': 'default'}
        v, src = item['value'], item['source']
        spec = FEATURE_SPECS[f]
        if v is None or not (spec['min'] <= float(v) <= spec['max']):
            if src == 'message':
                SS.pred_rejected.append(f"{spec['label']}: {v} from your message is outside the valid range "
                                        f"{spec['min']}-{spec['max']} {spec['unit']}, so it was not used.")
            from f1rag.predict import _clean
            v, src = _clean(pm.medians[f], f), 'default'
        loaded[f] = (_widget_value(f, v), src)
        SS['in_' + f] = loaded[f][0]
    SS.pred_loaded = loaded
    r = selected_race()                         # round 1: no championship standings exist yet
    SS.no_standings = bool(r and r['round'] == 1 and all(loaded[f][1] == 'default' for f in RANKS_))
    SS.pred_result = None


def load_prefill_from_chat(pref):
    drv, race = pref.get('driver'), pref.get('race')
    if drv:
        SS.pred_driver = drv['id']
    if race:
        SS.pred_season = race['year']
        SS.pred_race = race['id']
    else:
        SS.pred_race = 0
    SS.pred_constructor = pref.get('constructor_id')
    SS.pred_info = {'from_chat': True, 'message': pref.get('message'), 'info': pref.get('info'),
                    'typed': pref.get('typed')}
    load_values(pref['values'])


def selected_race():
    rid = SS.get('pred_race') or 0
    if not rid:
        return None
    return next((r for r in ASSISTANT.index.races if r['id'] == rid), None)


def shap_waterfall(features, labels, shap_vals, X, base, prob):
    import matplotlib.pyplot as plt
    order = sorted(range(len(features)), key=lambda i: abs(shap_vals[i]))
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    cum = base * 100
    starts, widths, names = [], [], []
    for i in sorted(range(len(features)), key=lambda i: -abs(shap_vals[i])):
        starts.append(cum)
        widths.append(shap_vals[i] * 100)
        cum += shap_vals[i] * 100
        names.append(f"{labels[i]} = {X[i]:g}")
    y = list(range(len(names)))[::-1]
    colours = ['#2E8B57' if w > 0 else '#C0392B' for w in widths]
    ax.barh(y, widths, left=starts, color=colours, height=0.6)
    for yi, s, w in zip(y, starts, widths):
        ax.text(s + w + (0.4 if w >= 0 else -0.4), yi, f"{w:+.1f}", va='center',
                ha='left' if w >= 0 else 'right', fontsize=7)
    ends = starts + [s + w for s, w in zip(starts, widths)] + [base * 100, prob * 100, 80]
    span = max(ends) - min(ends)
    ax.set_xlim(max(0, min(ends) - 0.08 * span - 1), min(100, max(ends) + 0.12 * span + 1))
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7)
    ax.axvline(base * 100, color='#555', ls='--', lw=0.8)
    ax.axvline(prob * 100, color='#000', lw=1)
    ax.axvline(80, color='#8e44ad', ls=':', lw=1)
    ax.set_xlabel("podium probability (%)", fontsize=8)
    ax.set_title(f"Local SHAP waterfall: base {base * 100:.1f}% → {prob * 100:.1f}% (threshold 80%)", fontsize=9)
    ax.tick_params(axis='x', labelsize=7)
    fig.tight_layout()
    return fig


def lime_chart(pairs):
    import matplotlib.pyplot as plt
    pairs = list(pairs)[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.barh([p[0] for p in pairs], [p[1] * 100 for p in pairs],
            color=['#2E8B57' if p[1] > 0 else '#C0392B' for p in pairs], height=0.6)
    ax.set_xlabel("LIME weight (percentage points of podium probability)", fontsize=8)
    ax.set_title("Local LIME explanation (8 features)", fontsize=9)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    return fig


def global_chart(gs):
    import matplotlib.pyplot as plt
    gs = sorted(gs, key=lambda g: g['mean_abs_shap'])
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.barh([g['feature'] for g in gs], [g['mean_abs_shap'] * 100 for g in gs], color='#4C78A8', height=0.6)
    ax.set_xlabel("mean |SHAP| (percentage points), MS1 test seasons 2022-24", fontsize=8)
    ax.set_title("Global SHAP importance (Milestone 1)", fontsize=9)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    return fig


def run_prediction(values, drv, race, constructor_id, expl_model):
    from f1rag.predict import FEATURE_SPECS, fallback_explanation
    pm = ASSISTANT.podium
    t0 = time.time()
    pred = pm.predict(values)
    X = pred['row']
    sv = pm.shap_local(X)
    pos, neg = pm.contributions(sv, top=3)
    pos = [c for c in pos if abs(c['pp']) >= 0.05]
    neg = [c for c in neg if abs(c['pp']) >= 0.05]
    lime_exp = pm.lime_local(X)
    t_model = time.time() - t0
    kg_facts, kg_queries = ASSISTANT.pre_race_facts(drv['id'] if drv else None, race, constructor_id)
    xs = [float(v) for v in X.values[0]]
    ctx = {'driver': drv['name'] if drv else 'unknown driver',
           'race': f"{race['year']} {race['name']} (round {race['round']}, {race['date']})" if race else 'unspecified race',
           'model_name': 'Random Forest (tuned, Milestone 1)', 'probability': pred['probability'],
           'threshold': pred['threshold'], 'predicted_class': 'podium' if pred['podium'] else 'not podium',
           'base_value': float(sv.base_values),
           'features': [{'name': f, 'value': round(x, 3), 'meaning': FEATURE_SPECS[f]['meaning']}
                        for f, x in zip(pm.features, xs)],
           'positive': pos, 'negative': neg, 'global_importance': pm.global_shap[:5], 'kg_facts': kg_facts}
    system, user = explanation_prompt(ctx, few_shot=SS.get('few_shot', True))
    out = ASSISTANT.llm.generate(expl_model, system, user)
    fallback = None
    if out.get('error') or not out.get('text'):
        fallback = fallback_explanation(pred, pos, neg)
    actual = ASSISTANT.actual_result(drv['id'] if drv else None, race)
    res = {'probability': pred['probability'], 'podium': pred['podium'], 'threshold': pred['threshold'],
           'X': xs, 'shap': [float(v) for v in sv.values], 'base': float(sv.base_values),
           'positive': pos, 'negative': neg, 'lime': lime_exp.as_list(), 'ctx': ctx, 'kg_queries': kg_queries,
           'llm': out, 'fallback': fallback, 'actual': actual, 'model_s': round(t_model, 3),
           'driver': drv, 'race': race, 'prompt': {'system': system, 'user': user}}
    ASSISTANT.log({'session': SS.chat_state['session'], 'time': pd.Timestamp.utcnow().isoformat(),
                   'kind': 'prediction_run', 'driver': drv, 'race': race, 'inputs': values,
                   'input_sources': {f: SS.pred_loaded.get(f, (None, 'user'))[1] for f in pm.features},
                   'probability': pred['probability'], 'predicted_class': ctx['predicted_class'],
                   'threshold': pred['threshold'], 'positive': pos, 'negative': neg, 'lime': lime_exp.as_list(),
                   'kg_facts': kg_facts, 'prompt': {'system': system, 'user': user},
                   'explanation_model': expl_model, 'explanation': out.get('text'), 'fallback': fallback,
                   'error': out.get('error'), 'latency_s': out.get('latency_s'),
                   'input_tokens': out.get('input_tokens'), 'output_tokens': out.get('output_tokens'),
                   'actual_result': actual})
    return res


def prediction_view():
    from f1rag.predict import FEATURE_SPECS, RANKS
    pm = ASSISTANT.podium
    idx = ASSISTANT.index
    st.header("Podium prediction explainer")
    st.markdown("<span class='small-note'>Milestone 1 Random Forest (tuned) loaded from "
                "<code>model/podium_model.joblib</code> with its preprocessing (qualifying-gap cap "
                f"{pm.gap_cap:.2f} %, training medians, threshold {pm.threshold:.2f}). Nothing is retrained here.</span>",
                unsafe_allow_html=True)
    info = SS.get('pred_info')
    if info and info.get('from_chat'):
        st.info("From the chat: " + (info.get('message') or ''), icon="💬")
    for r in SS.pred_rejected:
        st.error(r)

    # ---- driver + race
    drivers = sorted([d for d in idx.drivers if d['starts']], key=lambda d: (-(d['last'] or 0), d['name']))
    dids = [d['id'] for d in drivers]
    dmap = {d['id']: d for d in drivers}
    if SS.get('pred_driver') not in dmap:
        SS.pred_driver = next((d['id'] for d in drivers if d['surname'] == 'Norris'), dids[0])
    seasons = sorted({r['year'] for r in idx.races}, reverse=True)
    if SS.get('pred_season') not in seasons:
        SS.pred_season = 2024
    c1, c2, c3 = st.columns([2, 1, 2])
    c1.selectbox("Driver", dids, key='pred_driver',
                 format_func=lambda i: f"{dmap[i]['name']} ({dmap[i]['first']}-{dmap[i]['last']})")
    c2.selectbox("Season", seasons, key='pred_season')
    races = sorted([r for r in idx.races if r['year'] == SS.pred_season], key=lambda r: r['round'])
    rids = [0] + [r['id'] for r in races]
    rmap = {r['id']: r for r in races}
    if SS.get('pred_race') not in rids:
        SS.pred_race = 0
    c3.selectbox("Race", rids, key='pred_race',
                 format_func=lambda i: "(no specific race)" if i == 0 else
                 f"R{rmap[i]['round']} · {rmap[i]['name']} ({rmap[i]['date']})")
    drv = {'id': SS.pred_driver, 'name': dmap[SS.pred_driver]['name']}
    race = selected_race()
    if pm.features and not SS.pred_loaded:
        load_values({})
    if st.button("Load pre-race values for this driver and race", help="Computed from the Milestone 1 CSVs with "
                 "the Milestone 1 leakage rules (only races before this one); fields without a value get the "
                 "training median. Loaded values stay gray until you change them."):
        values, pinfo = pm.prefill(drv['id'], race, None, {})
        SS.pred_constructor = pinfo.get('constructor_id')
        SS.pred_info = {'from_chat': False, 'info': pinfo}
        load_values(values)
        st.rerun()
    if race and SS.pred_info and SS.pred_info.get('info') and not SS.pred_info['info'].get('race_known'):
        st.caption(f"{drv['name']} has no start at this race in the data: form values were estimated from his "
                   "earlier races where possible, the rest are defaults.")
    if race and race['year'] < 2003:
        st.warning("The model was trained on 2003-2024 races; predictions for earlier seasons are outside its data.")

    # ---- the 12 inputs
    st.subheader("Pre-race inputs")
    st.caption("Gray = a value you did not supply: 'default' = training median, 'from data' = computed from the "
               "race data before this race. Black = 'from your message' (typed in the chat) or 'edited' here.")
    no_st = st.checkbox("No standings yet (round 1 of the season): leave both championship positions empty",
                        key='no_standings')
    cols = st.columns(3)
    values = {}
    for i, f in enumerate(pm.features):
        spec = FEATURE_SPECS[f]
        loaded_v, src = SS.pred_loaded.get(f, (None, 'default'))
        cur = SS.get('in_' + f, loaded_v)
        if cur != loaded_v:
            src = 'edited'
        disabled = no_st and f in RANKS
        gray = src in ('default', 'csv') and not disabled   # not supplied by the user
        tag = {'default': 'default (train median)', 'csv': 'from data', 'message': 'from your message',
               'edited': 'edited'}.get(src, src)
        with cols[i % 3]:
            with st.container(key=f"fbox_{'default' if gray else 'set'}_{f}"):
                helptext = spec['help'] + f" Valid range: {spec['min']}-{spec['max']} {spec['unit']}."
                if spec['kind'] == 'bool':
                    v = st.checkbox(f"{spec['label']}", key='in_' + f, help=helptext)
                    values[f] = int(bool(v))
                # No widget-side min/max and value=None: an out-of-range or empty entry reaches pm.validate(),
                # which refuses it with a message and returns no probability (the widget would otherwise
                # silently keep the previous value and still predict).
                elif spec['kind'] == 'int':
                    v = st.number_input(f"{spec['label']} ({spec['unit']})", value=None,
                                        step=int(spec.get('step', 1)), key='in_' + f, help=helptext,
                                        disabled=disabled, placeholder=f"{spec['min']} to {spec['max']}")
                    values[f] = None if disabled else v
                else:
                    v = st.number_input(f"{spec['label']} ({spec['unit']})", value=None,
                                        step=float(spec.get('step', 0.05)), key='in_' + f, help=helptext,
                                        disabled=disabled, format="%.3f",
                                        placeholder=f"{spec['min']} to {spec['max']}")
                    values[f] = None if disabled else v
                st.caption(tag if not disabled else "empty (no standings yet)")
    if no_st:
        values['_no_standings'] = True

    expl_default = (pair[0] if pair else DEFAULT_PAIR[0])
    expl_model = st.selectbox("Language model for the explanation", list(MODELS),
                              index=list(MODELS).index(expl_default) if expl_default in MODELS else 0,
                              format_func=lambda m: f"{MODELS[m]['label']} ({m})", key='expl_model')
    if st.button("Predict", type="primary"):
        errors = pm.validate(values)
        if errors:
            st.error("I can't run the model with these inputs:\n\n" + '\n'.join(f"- {e}" for e in errors))
            SS.pred_result = None
        else:
            with st.spinner("Scoring, explaining (SHAP + LIME) and asking the language model ..."):
                SS.pred_result = run_prediction({k: v for k, v in values.items()}, drv, race,
                                                SS.get('pred_constructor'), expl_model)
    res = SS.pred_result
    if not res:
        st.divider()
        st.pyplot(global_chart(pm.global_shap), width='content')
        return

    # ---- results
    st.divider()
    who = f"{res['driver']['name']}" + (f" · {res['race']['year']} {res['race']['name']}" if res['race'] else '')
    st.subheader("Prediction · " + who)
    m1, m2, m3 = st.columns(3)
    m1.metric("Podium probability", f"{res['probability'] * 100:.1f} %")
    m2.metric("Predicted class", "PODIUM" if res['podium'] else "not podium")
    m3.metric("Decision threshold", f"{res['threshold']:.2f}")
    a = res['actual']
    if a:
        fin = a['position_text']
        st.success(f"Actual result (shown after the prediction, not used by the model): grid {a['grid']}, finished "
                   f"{fin} (classified position {a['finish_position']}, {a['status']}) for {a['constructor']} → "
                   f"{'podium' if a['finish_position'] <= 3 else 'no podium'}.")
    elif res['race']:
        st.caption("Actual result: this driver has no result at this race in the knowledge graph.")
    left, right = st.columns([1.1, 1])
    with left:
        labels = [f for f in pm.features]
        st.pyplot(shap_waterfall(pm.features, labels, res['shap'], res['X'], res['base'], res['probability']))
        st.pyplot(lime_chart(res['lime']))
    with right:
        st.markdown(f"**Explanation** · {MODELS.get(res['llm']['model'], {}).get('label', res['llm']['model'])}")
        if res['fallback']:
            st.error(API_ERROR)
            st.markdown("*Read directly from the SHAP values:* " + res['fallback'])
        else:
            st.markdown(res['llm']['text'])
            o = res['llm']
            st.caption(f"latency {o['latency_s']:.2f} s · {o['input_tokens']} in / {o['output_tokens']} out tokens")
        st.markdown("**Top local contributions (SHAP, percentage points)**")
        st.dataframe(pd.DataFrame(
            [{'feature': c['name'], 'value': c['value'], 'contribution (pp)': c['pp']}
             for c in res['positive'] + res['negative']]), hide_index=True, width='stretch')
        st.caption("Contributions show what the model relies on for this input, not what causes a podium.")
        st.pyplot(global_chart(pm.global_shap))
    with st.expander("Pre-race facts from the knowledge graph (only races strictly before the race date)"):
        if res['ctx']['kg_facts']:
            st.json(res['ctx']['kg_facts'])
        else:
            st.caption("No race selected or no earlier data.")
        for q in res['kg_queries']:
            st.markdown(f"`{q['template']}`  params: `{json.dumps(q['params'], default=str)}`")
            st.code(q['cypher'], language='cypher')
    with st.expander("Model inputs after preprocessing and the explanation prompt"):
        st.dataframe(pd.DataFrame({'feature': pm.features, 'value used by the model': res['X'],
                                   'SHAP (pp)': [round(v * 100, 2) for v in res['shap']]}),
                     hide_index=True, width='stretch')
        st.code(res['prompt']['user'], language=None)


# ---------------------------------------------------------------------------------------------- main
if view == "Chat":
    chat_view()
else:
    prediction_view()
