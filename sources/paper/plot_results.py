"""Render descriptive plots from recorded values; no experiment execution."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
rows = list(csv.DictReader((ROOT / 'data/final_baselines.csv').open()))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42})
styles = {
    'SC': dict(color='black', marker='o', linestyle='-', label='SC: raw-log verified'),
    'BF': dict(color='0.35', marker='s', linestyle='--', label='BF: team reported'),
    'Adaptive': dict(color='0.60', marker='^', linestyle=':', label='Adaptive: reported replay'),
}
for xkey, xlabel, fname in [
    ('mean_tokens', 'Mean charged tokens per problem', 'accuracy_vs_tokens'),
    ('latency_seconds', 'Recorded latency per problem (seconds)', 'accuracy_vs_latency'),
]:
    fig, ax = plt.subplots(figsize=(3.48, 2.85), layout='constrained')
    for method, style in styles.items():
        group = [r for r in rows if r['method'] == method and r[xkey]]
        if not group:
            continue
        xs = [float(r[xkey]) for r in group]
        ys = [float(r['accuracy_percent']) for r in group]
        ax.plot(xs, ys, linewidth=1.2, markersize=4, **style)
        for x, y, r in zip(xs, ys, group):
            ax.annotate(str(r['budget']), (x, y), xytext=(3, 5),
                        textcoords='offset points', fontsize=6.5)
    ax.set(xlabel=xlabel, ylabel='Automatic accuracy (%)', ylim=(-3, 100))
    ax.grid(axis='y', color='0.88', linewidth=.6)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.02),
              borderaxespad=0, frameon=False, fontsize=6.7)
    fig.savefig(ROOT / 'figures' / (fname + '.pdf'))
    fig.savefig(ROOT / 'figures' / (fname + '.png'), dpi=180)
    plt.close(fig)
