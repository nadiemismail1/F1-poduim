"""Draws report/figures/architecture.png (system architecture diagram)."""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures', 'architecture.png')
fig, ax = plt.subplots(figsize=(19, 9.4))
ax.set_xlim(0, 200); ax.set_ylim(-2, 96); ax.axis('off')
C = {'pre': '#e8eef7', 'qa': '#e6f4ea', 'llm': '#fdf1e1', 'ui': '#f3e8f7', 'pred': '#fde8e8', 'kg': '#fff3b0', 'log': '#eeeeee'}


def box(x, y, w, h, title, body, color, fs=8.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.5', fc=color, ec='#444', lw=1))
    ax.text(x + w / 2, y + h - 1.8, title, ha='center', va='top', fontsize=10.2, fontweight='bold')
    ax.text(x + w / 2, y + h - 6.0, body, ha='center', va='top', fontsize=fs, linespacing=1.35)


def arrow(pts, label=None, color='#333', ls='-', lpos=None):
    for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x1, x2], [y1, y2], color=color, lw=1.4, ls=ls)
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=14, lw=1.4, color=color, ls=ls))
    if label:
        lx, ly = lpos if lpos else ((x1 + x2) / 2, (y1 + y2) / 2)
        ax.text(lx, ly, label, fontsize=8.2, ha='center', va='center', color=color,
                bbox=dict(fc='white', ec='none', pad=0.5))


ax.text(100, 94, 'Graph-RAG F1 assistant - questions and predictions share one knowledge graph',
        ha='center', fontsize=14, fontweight='bold')
# lane titles
ax.text(36, 87.5, 'QUESTION ANSWERING PATH (one chat turn)', fontsize=9.5, color='#2e7d32', fontweight='bold')
ax.text(36, 29.5, 'PODIUM PREDICTION PATH (prediction view)', fontsize=9.5, color='#b03030', fontweight='bold')
ax.text(2, 87.5, 'OFFLINE (run once)', fontsize=9.5, color='#3555a0', fontweight='bold')
ax.plot([33, 33], [0, 88], color='#bbb', lw=1, ls=':')

# offline column (from the Milestone 1/2 CSVs)
box(2, 64, 29, 20, 'Intent examples', '97 phrasings (intents.py),\nentity-masked and embedded\nonce with gemini-embedding-001\n(cached .npz)', C['pre'], 8.4)
box(2, 34, 29, 24, 'Create_kg.py (MS2)', 'MS1/MS2 CSVs -> Driver, Constructor,\nCircuit, Season, Status, Race, Result,\nQualifying, PitStop + AT_CIRCUIT,\nIN_SEASON, FOR_RACE, BY_DRIVER,\nFOR_CONSTRUCTOR, HAS_STATUS', C['pre'], 8.0)
box(2, 1, 29, 25, 'model/export_model.py', 'MS1 cleaning rules, 12 leakage-\nsafe pre-race features, tuned RF,\nthreshold 0.80 -> podium_model\n.joblib (+ gap cap, medians),\nfeature_table.csv.gz,\nglobal_shap.json', C['pre'], 8.2)

# QA lane
box(36, 63, 24, 21, '1. Entity extraction', 'drivers, teams, circuits,\nGrand Prix, seasons/ranges\n(dictionaries read from\nthe graph); ambiguous\nname -> clarifying question', C['qa'], 8.3)
box(64, 63, 25, 21, '2. Intent (hybrid)', 'rules first (regex + cues);\nif none fires: embedding\nsimilarity (min score,\nmargin); out of scope ->\nrefusal, no trace', C['qa'], 8.3)
box(93, 63, 24, 21, '3. Session cache', 'intent + slots kept;\nfollow-ups ("And in\n2021?", "his poles?")\nmerge with the cache;\nmissing slot -> ask', C['qa'], 8.3)
box(121, 63, 25, 21, '4. Template router', '27 fixed parameterised\nCypher templates (+ one\nsubgraph query each);\nempty result ->\nno-data message', C['qa'], 8.3)
box(150, 63, 26, 21, '5. LLM layer', 'Persona / Context (question,\nintent, entities, template,\nscope, rows) / Task; zero or\nfew-shot; 2 of 5 models;\nfail -> "API connection error"\n+ direct reading of rows', C['llm'], 8.0)
arrow([(60, 73.5), (64, 73.5)]); arrow([(89, 73.5), (93, 73.5)]); arrow([(117, 73.5), (121, 73.5)]); arrow([(146, 73.5), (150, 73.5)])
arrow([(16.5, 84.4), (16.5, 89.5), (76.5, 89.5), (76.5, 84.4)], 'example embeddings', color='#3555a0', ls='--', lpos=(46, 89.5))

# knowledge graph + log
box(72, 39, 60, 14, 'Neo4j knowledge graph (MS2 schema unchanged)',
    'one graph, read-only, shared by both paths\nDriver, Constructor, Circuit, Season, Status,\nRace, Result, Qualifying, PitStop', C['kg'], 8.6)
arrow([(31, 50), (72, 50)], 'loads', color='#3555a0', lpos=(40, 50))
arrow([(128, 63), (128, 53.4)], '$params', lpos=(128, 58))
arrow([(124, 53.4), (124, 63)], None, color='#777')
ax.text(119.5, 58, 'rows +\nsubgraph', fontsize=8, ha='center', va='center', color='#555')
box(137, 39, 39, 14, 'Turn log (logs/turns.jsonl)', 'message, intent, entities, cache, template,\nCypher + params, rows, prompt, answers,\nmodel, latency, tokens (+ prediction turns)', C['log'], 8.0)
arrow([(163, 63), (163, 53.4)], None, color='#777')

# prediction lane
box(36, 2, 24, 24, 'a. Input', 'from chat: driver, race,\n"starting 3rd", "from pole"\n(gray = default) or\nmanual form with ranges;\ninvalid -> refused, no\nprobability', C['pred'], 8.2)
box(64, 2, 25, 24, 'b. Saved MS1 model', 'joblib bundle loaded,\nno refitting: clip gap,\nfill medians, RF proba,\nthreshold 0.80; live\nSHAP TreeExplainer +\nLIME (MS1 setup)', C['pred'], 8.2)
box(93, 2, 25, 24, 'c. Pre-race KG facts', 'driver at the circuit,\nseason so far, team\nform: only races with\ndate < race date', C['pred'], 8.2)
box(122, 2, 25, 24, 'd. Explanation LLM', 'values, top +/- SHAP\n(pp), MS1 global SHAP,\nKG facts; "the model\nrelies on", never\n"causes"', C['llm'], 8.2)
arrow([(60, 14), (64, 14)]); arrow([(89, 14), (93, 14)]); arrow([(118, 14), (122, 14)])
arrow([(105.5, 26.4), (105.5, 38.6)], 'Cypher', lpos=(105.5, 32))
arrow([(16.5, 0.6), (16.5, -1.2), (76.5, -1.2), (76.5, 1.6)], 'model file', color='#3555a0', ls='--', lpos=(46, -1.2))
arrow([(70, 62.6), (56, 26.4)], 'podium_prediction intent\n-> switch view, pre-fill form', color='#b03030', lpos=(46, 36))

# UI
box(180, 2, 19, 82, 'Streamlit app', 'CHAT VIEW\n\nhistory incl.\nclarifying turns\n\ntwo models side\nby side, labelled\n\ntrace: intent,\nentities, Cypher,\nparams, raw rows,\nsubgraph drawing,\nnode + edge tables,\nrelationship\nstatements\n\nentity cache panel\n\nrefusal: no trace\n\n\nPREDICTION VIEW\n\npre-filled or\nmanual inputs\n\nprobability, class,\nthreshold, actual\nfinish\n\nSHAP / LIME plot\nbeside the LLM\nexplanation', C['ui'], 8.0)
arrow([(176, 73.5), (180, 73.5)])
arrow([(147, 14), (180, 14)])
plt.savefig(OUT, dpi=160, bbox_inches='tight')
print('saved', OUT)
