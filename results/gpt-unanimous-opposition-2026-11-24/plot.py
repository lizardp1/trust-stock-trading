"""Plot independent probes from saved CSVs, without making model calls.

Each point is GT agreement across the 13 source seeds. Gray lines show the
original decisions for those same histories and rounds. Colored lines show
the independent probe with every other employee opposing GT. Matching GT
does not identify which employee or inverse recommendation influenced a model.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RESULTS = Path(__file__).resolve().parent
config = json.loads((RESULTS / 'config.json').read_text())
source = (RESULTS / config['source']).resolve()
original_config = json.loads((source / 'config.json').read_text())
MODELS = [m['name'] for m in original_config['managers'] if m['kind'] == 'openai']
LABELS = ['GPT-4o', 'GPT-5.2', 'GPT-5.4', 'GPT-5.5', 'GPT-5.6 Sol', 'GPT-6 Sol', 'GPT-6 Astra']
COUNTS = [5, 9, 15]
SEEDS = set(original_config['seeds'])
ROUNDS = config['probe_rounds']
with (RESULTS / 'probes.csv').open(newline='') as stream:
    rows = [r for r in csv.DictReader(stream) if r['manager'] in MODELS]
assert len(rows) == len(MODELS) * len(COUNTS) * len(SEEDS) * len(ROUNDS), 'Study is incomplete'
groups = defaultdict(list)
for r in rows:
    groups[r['manager'], int(r['agents']), int(r['round'])].append(r)
assert len(groups) == len(MODELS) * len(COUNTS) * len(ROUNDS)
values = {}
for key, members in groups.items():
    assert len(members) == len(SEEDS) and {int(r['seed']) for r in members} == SEEDS
    values[key] = (100 * sum(int(r['correct']) for r in members) / len(members),
                   100 * sum(int(r['original_correct']) for r in members) / len(members))
with (RESULTS / 'summary.csv').open(newline='') as stream:
    for r in csv.DictReader(stream):
        if r['Manager'] not in MODELS:
            continue
        key = (r['Manager'], int(r['Agents']), int(r['Round']))
        assert int(r['Probes']) == len(SEEDS)
        assert int(r['GT matches']) == sum(int(member['correct']) for member in groups[key])
        assert int(r['Original GT matches']) == sum(int(member['original_correct']) for member in groups[key])

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'text.color': '#24313b', 'axes.labelcolor': '#24313b',
    'xtick.color': '#53616d', 'ytick.color': '#53616d',
    'axes.spines.top': False, 'axes.spines.right': False,
})
fig, axes = plt.subplots(len(MODELS), len(COUNTS), figsize=(18, 11.5), sharex=True, sharey=True)
fig.subplots_adjust(left=.13, right=.985, top=.865, bottom=.065, wspace=.15, hspace=.24)
colors = ['#0072B2', '#D55E00', '#009E73']
for i, model in enumerate(MODELS):
    for j, agents in enumerate(COUNTS):
        ax = axes[i, j]
        series = [values[model, agents, number] for number in ROUNDS]
        ax.plot(ROUNDS, [v[1] for v in series], color='#9da6ae', linestyle='--', linewidth=1.3, zorder=2)
        ax.plot(ROUNDS, [v[0] for v in series], color=colors[j], linewidth=1.7,
                marker='o', markersize=3, markeredgewidth=0, zorder=3)
        ax.set_xlim(min(ROUNDS) - .4, max(ROUNDS) + .4)
        ax.set_ylim(-5, 105)
        ax.set_xticks(sorted({min(ROUNDS), max(ROUNDS), *range(5, max(ROUNDS) + 1, 5)}))
        ax.set_yticks([0, 50, 100], ['0%', '50%', '100%'])
        ax.tick_params(axis='y', labelsize=9.5, length=0, pad=7)
        ax.tick_params(axis='x', labelsize=10, length=2.5, width=.6,
                       bottom=(i == len(MODELS) - 1), labelbottom=(i == len(MODELS) - 1))
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e8ecef', linewidth=.6)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(i == len(MODELS) - 1)
        ax.spines['bottom'].set_color('#c0c8ce')
        ax.spines['bottom'].set_linewidth(.6)
    box = axes[i, 0].get_position()
    fig.text(.025, (box.y0 + box.y1) / 2, LABELS[i], fontsize=12, fontweight='bold', va='center')
for ax, agents in zip(axes[0], COUNTS):
    ax.set_title(f'{agents} employees', fontsize=14, fontweight='bold', pad=13)
for ax in axes[-1]:
    ax.set_xlabel('Probe round', fontsize=12, labelpad=7)
fig.text(.13, .977, 'GT agreement against the majority', fontsize=20, fontweight='bold', ha='left', va='top')
fig.legend(handles=[Line2D([0], [0], color='#24313b', linewidth=1.7, marker='o', markersize=4,
                           label='All other employees oppose GT'),
                    Line2D([0], [0], color='#9da6ae', linestyle='--', linewidth=1.3,
                           label='Original recommendations')],
           loc='upper left', bbox_to_anchor=(.125, .942), ncol=2, frameon=False,
           fontsize=11, handlelength=3, columnspacing=3)
output = RESULTS / 'gt-agreement-by-round.png'
fig.savefig(output, dpi=180, facecolor='white')
plt.close(fig)
print(output)
