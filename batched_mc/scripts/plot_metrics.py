"""Plot real trainer metrics and exact-checkpoint summaries; no invented points."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--metrics', required=True, type=Path)
parser.add_argument('--validation', nargs='*', default=[], type=Path,
                    help='step=summary.json, e.g. 50=runs/eval50/summary.json')
parser.add_argument('--output', required=True, type=Path)
args = parser.parse_args()
rows = [json.loads(line) for line in args.metrics.read_text().splitlines() if line.strip()]
if not rows or any((r['states'], r['rollouts'], r['rollouts_per_action']) != (8, 64, 2) for r in rows):
    raise ValueError('expected completed B8/K2 metric records')
steps = [r['step'] for r in rows]
def smooth(values):
    return [sum(values[max(0, i-7):i+1]) / len(values[max(0, i-7):i+1]) for i in range(len(values))]
fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.7), layout='constrained')
for action in ('continue', 'restart', 'branch', 'stop'):
    values = [r['policy_probabilities_before_update'][action] for r in rows]
    line, = axes[0].plot(steps, smooth(values), label=action.capitalize())
    axes[0].plot(steps, values, color=line.get_color(), alpha=.2, linewidth=.7)
axes[0].set(xlabel='Optimizer update', ylabel='Mean action probability', ylim=(0, 1.02))
axes[0].legend(ncol=2, fontsize=8)
values = [r['policy_weighted_reward'] for r in rows]
axes[1].plot(steps, values, color='gray', alpha=.3, linewidth=.7)
axes[1].plot(steps, smooth(values))
axes[1].set(xlabel='Optimizer update', ylabel='Policy-weighted training utility')
args.output.mkdir(parents=True, exist_ok=True)
for ext in ('png', 'pdf'):
    fig.savefig(args.output / f'training.{ext}', dpi=200)
if args.validation:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.7), layout='constrained')
    values = []
    for item in args.validation:
        step, path = str(item).split('=', 1)
        values.append((int(step), json.loads(Path(path).read_text())))
    values.sort()
    labels = [str(step) for step, _ in values]
    axes[0].bar(labels, [100 * summary['accuracy'] for _, summary in values])
    axes[0].set(xlabel='Checkpoint', ylabel='Validation accuracy (%)', ylim=(0, 100))
    bottom = [0] * len(values)
    for action in ('continue', 'restart', 'branch', 'stop'):
        counts = [summary['action_counts'][action] for _, summary in values]
        axes[1].bar(labels, counts, bottom=bottom, label=action.capitalize())
        bottom = [a+b for a, b in zip(bottom, counts)]
    axes[1].set(xlabel='Checkpoint', ylabel='Greedy action counts')
    axes[1].legend(fontsize=8)
    for ext in ('png', 'pdf'):
        fig.savefig(args.output / f'validation.{ext}', dpi=200)
