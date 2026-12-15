"""
Intent classification evaluation (brief 1.a / 6): accuracy and confusion matrix of the rule-based and the
embedding-similarity classifier on the SAME labelled set(s).

  eval/intent_devset.csv  - 80 questions used while writing the rule patterns (development set)
  eval/intent_testset.csv - 60 questions written afterwards and run once (held-out test set)

Run:  python eval/eval_intents.py
Writes eval/results/intent_*.csv / .png / .json
"""
import os
import sys
import csv
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from f1rag import config                                   # noqa: E402
from f1rag.kg import KG                                     # noqa: E402
from f1rag.entities import EntityIndex                      # noqa: E402
from f1rag.intents import INTENTS                           # noqa: E402
from f1rag.classify import RuleClassifier, GeminiEmbedder, EmbeddingClassifier   # noqa: E402

OUT = os.path.join(ROOT, 'eval', 'results')
LABELS = list(INTENTS)


def confusion(gold, pred, extra):
    cols = LABELS + extra
    m = pd.DataFrame(0, index=LABELS, columns=cols)
    for g, p in zip(gold, pred):
        m.loc[g, p] += 1
    return m


def plot(m, title, path):
    fig, ax = plt.subplots(figsize=(11, 8))
    im = ax.imshow(m.values, cmap='Blues')
    ax.set_xticks(range(m.shape[1])); ax.set_xticklabels(m.columns, rotation=45, ha='right')
    ax.set_yticks(range(m.shape[0])); ax.set_yticklabels(m.index)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            if v:
                ax.text(j, i, str(v), ha='center', va='center', color='white' if v > m.values.max() / 2 else 'black')
    ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg = config.load()
    idx = EntityIndex(KG(cfg))
    rule = RuleClassifier()
    emb = EmbeddingClassifier(GeminiEmbedder(cfg['GEMINI_API_KEY'], config.PATHS['intent_examples_cache']), idx)
    summary = {}
    for name in ['devset', 'testset']:
        rows = list(csv.DictReader(open(os.path.join(ROOT, 'eval', f'intent_{name}.csv'), encoding='utf-8')))
        exs = [idx.extract(r['question']) for r in rows]
        vecs = emb.embedder.embed([emb.prepare(r['question'], e) for r, e in zip(rows, exs)])
        gold = [r['intent'] for r in rows]
        p_rule = [rule.predict(r['question'], e).label for r, e in zip(rows, exs)]
        p_emb_obj = [emb.predict(r['question'], e, vec=v) for r, e, v in zip(rows, exs, vecs)]
        p_emb = [p.label for p in p_emb_obj]
        # deployed: rule first (precise when it fires), embedding when no rule fires
        p_hyb = [pr if pr != 'unknown' else pe for pr, pe in zip(p_rule, p_emb)]
        detail = []
        for r, pr, pe in zip(rows, p_rule, p_emb_obj):
            detail.append({'id': r['id'], 'question': r['question'], 'gold': r['intent'], 'rule': pr,
                           'embedding': pe.label, 'embedding_best': pe.detail.get('best'),
                           'embedding_score': round(pe.score, 4), 'embedding_margin': pe.detail.get('margin'),
                           'embedding_reason': pe.detail.get('reason', ''),
                           'hybrid': pr if pr != 'unknown' else pe.label})
        pd.DataFrame(detail).to_csv(os.path.join(OUT, f'intent_{name}_predictions.csv'), index=False)
        res = {}
        for cname, pred, extra in [('rule', p_rule, ['unknown']), ('embedding', p_emb, ['clarify']),
                                   ('hybrid', p_hyb, ['clarify'])]:
            m = confusion(gold, pred, extra)
            m.to_csv(os.path.join(OUT, f'intent_{name}_confusion_{cname}.csv'))
            acc = float(np.mean([g == p for g, p in zip(gold, pred)]))
            abstain = float(np.mean([p in extra for p in pred]))
            answered = [(g, p) for g, p in zip(gold, pred) if p not in extra]
            acc_answered = float(np.mean([g == p for g, p in answered])) if answered else 0.0
            plot(m, f'{cname} classifier - {name} (n={len(rows)}, accuracy {acc:.3f})',
                 os.path.join(OUT, f'intent_{name}_confusion_{cname}.png'))
            per_intent = {lab: float(np.mean([p == lab for g, p in zip(gold, pred) if g == lab])) for lab in LABELS}
            res[cname] = {'accuracy': round(acc, 4), 'abstain_rate': round(abstain, 4),
                          'accuracy_when_answering': round(acc_answered, 4),
                          'per_intent_recall': {k: round(v, 3) for k, v in per_intent.items()}}
            print(f'{name:8s} {cname:10s} accuracy {acc:.3f} | abstained ({extra[0]}) {abstain:.3f} | '
                  f'accuracy when answering {acc_answered:.3f}')
        res['n'] = len(rows)
        summary[name] = res
    summary['embedding_setup'] = {'model': 'gemini-embedding-001', 'task_type': emb.embedder.task_type,
                                  'dimensions': 768, 'masked_entities': emb.mask, 'top_k': emb.top_k,
                                  'min_score': emb.min_score, 'margin': emb.margin}
    json.dump(summary, open(os.path.join(OUT, 'intent_summary.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
