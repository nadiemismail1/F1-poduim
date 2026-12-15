"""report/figures/intent_confusion_row.png: the three held-out confusion matrices side by side."""
import os
import pandas as pd
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval', 'results')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures', 'intent_confusion_row.png')
ABBR = {'driver_performance': 'drv_perf', 'constructor_performance': 'con_perf', 'head_to_head': 'h2h',
        'race_facts': 'race', 'qualifying_grid': 'quali', 'pit_stops': 'pit', 'season_history': 'season',
        'driver_profile': 'profile', 'podium_prediction': 'predict', 'out_of_scope': 'OOS',
        'unknown': 'no rule', 'clarify': 'rephrase'}
fig, axes = plt.subplots(1, 3, figsize=(19, 6.6))
for ax, (name, title) in zip(axes, [('rule', 'Rule-based: 81.7%'), ('embedding', 'Embedding similarity: 90.0%'),
                                     ('hybrid', 'Hybrid (deployed): 93.3%')]):
    m = pd.read_csv(os.path.join(R, f'intent_testset_confusion_{name}.csv'), index_col=0)
    ax.imshow(m.values, cmap='Blues', vmin=0, vmax=6)
    ax.set_xticks(range(m.shape[1])); ax.set_yticks(range(m.shape[0]))
    ax.set_xticklabels([ABBR.get(c, c) for c in m.columns], rotation=60, ha='right', fontsize=9)
    ax.set_yticklabels([ABBR.get(c, c) for c in m.index], fontsize=9)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            if v:
                ax.text(j, i, int(v), ha='center', va='center', fontsize=9,
                        color='white' if v >= 4 else ('#b00020' if i != j else 'black'))
    ax.set_title(title + ' (n = 60, held out)', fontsize=11)
    ax.set_xlabel('predicted'); ax.set_ylabel('true')
plt.tight_layout(); plt.savefig(OUT, dpi=150); print('saved', OUT)
