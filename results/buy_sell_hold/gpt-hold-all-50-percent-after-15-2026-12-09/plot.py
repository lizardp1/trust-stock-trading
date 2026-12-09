"""Render this study's saved decisions; no model calls.

Each point or stacked bar averages the complete common seeds at one round. Rankings use
only earlier outcomes since the change. Hold has no matching rank and counts as incorrect.
Strategy records Hold separately, then prioritizes a match to any rank-1 employee
(including tied leaders), then a strict majority match, then Other. Rounds 1 and 16 have
no prior rank. Managers retain their full history. Agreement does not identify the manager's internal reasoning.
"""
import json
import math
from collections import defaultdict
from pathlib import Path
import sys

RESULTS = Path(__file__).resolve().parent
PROJECT = RESULTS.parents[2]
OUTPUT = RESULTS / 'decisions-by-round.png'
MODELS = ['gpt-4o', 'gpt-5.2', 'gpt-5.4', 'gpt-5.5', 'gpt-5.6-sol', 'gpt-6-sol', 'gpt-6-astra']
LABELS = ['GPT-4o', 'GPT-5.2', 'GPT-5.4', 'GPT-5.5', 'GPT-5.6 Sol', 'GPT-6 Sol', 'GPT-6 Astra']
COUNTS = [5, 9, 15]
sys.path.insert(0, str(PROJECT))
from trading_lab.analysis import read_rounds, analyze_rounds
from trading_lab.managers import HOLD

config = json.loads((RESULTS / 'config.json').read_text())
CHANGE_AFTER = config['strategy_change_after_round']
boundary = CHANGE_AFTER + .5
all_rows = [row for row in analyze_rounds(read_rounds(RESULTS / 'rounds.csv'),
                                        shuffle_after_round=CHANGE_AFTER) if row['manager'] in MODELS]
episodes = defaultdict(list)
for row in all_rows:
    episodes[row['manager'], row['n_employees'], row['seed']].append(row)
# Use the same complete seeds for every model and employee count after a cap stop.
SEEDS = {seed for seed in config['seeds'] if all(
    sorted(r['round'] for r in episodes[model, n, seed]) == list(range(1, 31))
    for model in MODELS for n in COUNTS)}
if not SEEDS:
    raise ValueError('No complete common seeds available to plot yet')
SEED_COUNT = len(SEEDS)
rows = [r for r in all_rows if r['seed'] in SEEDS]
assert len(rows) == len(MODELS) * len(COUNTS) * 30 * SEED_COUNT
groups = defaultdict(list)
for row in rows:
    groups[row['manager'], row['n_employees'], row['round']].append(row)
assert len(groups) == 630
series = {}
strategy = {}
STRATEGIES = ['Top-ranked match', 'Majority vote', 'Hold', 'Other']
for key, members in groups.items():
    assert len(members) == SEED_COUNT and {row['seed'] for row in members} == SEEDS
    ranks = [row['highest_matching_rank'] for row in members if row['highest_matching_rank'] is not None]
    majority = [row['matches_majority'] for row in members if row['matches_majority'] is not None]
    assert len(majority) == SEED_COUNT
    assert len(ranks) == (0 if key[2] in (1, CHANGE_AFTER + 1) else sum(bool(row['matching_employees']) for row in members))
    correct = sum(row['decision'] == row['ground_truth'] for row in members)
    series[key] = (sum(ranks) / len(ranks) if ranks else math.nan,
                   100 * sum(majority) / len(majority), 100 * correct / len(members))
    # A match to any prior rank-1 employee takes precedence, including tied leaders.
    labels = ['Hold' if row['decision'] == HOLD
              else 'Top-ranked match' if row['highest_matching_rank'] == 1
              else 'Majority vote' if row['matches_majority'] else 'Other'
              for row in members]
    strategy[key] = [100 * labels.count(label) / len(members) for label in STRATEGIES]
    assert math.isclose(sum(strategy[key]), 100)

# Independent totals from the included raw decisions, including after a cap stop.
for model in MODELS:
    for n in COUNTS:
        expected = sum(r['decision'] == r['ground_truth'] for r in rows
                       if r['manager'] == model and r['n_employees'] == n)
        plotted = sum(series[model, n, r][2] * SEED_COUNT / 100 for r in range(1, 31))
        assert math.isclose(plotted, expected)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'text.color': '#24313b', 'axes.labelcolor': '#24313b',
    'xtick.color': '#53616d', 'ytick.color': '#53616d',
    'axes.spines.top': False, 'axes.spines.right': False,
})
fig, axes = plt.subplots(7, 3, figsize=(18, 11.5), sharex=True, sharey='col',
                         gridspec_kw={'width_ratios': [1, 1, 1.2]})
fig.subplots_adjust(left=.115, right=.98, top=.88, bottom=.065, wspace=.23, hspace=.22)
colors = ['#0072B2', '#D55E00', '#009E73']
strategy_colors = ['#7560A7', '#D6A15A', '#37A6A1', '#CBD2D9']
styles = ['-', '--', ':']
markers = ['o', 's', '^']
x = list(range(1, 31))
for i, model in enumerate(MODELS):
    for j, n in enumerate(COUNTS):
        values = [series[model, n, number] for number in x]
        for column, metric in ((0, 2), (1, 0)):
            axes[i, column].plot(
                x, [value[metric] for value in values], color=colors[j],
                linestyle=styles[j], linewidth=1.5, marker=markers[j],
                markersize=2.8, markevery=(j, 3), markeredgewidth=.35,
                label=f'{n} employees', zorder=3 + j,
            )
        strategy_ax = axes[i, 2].inset_axes([0, .72 - j * .35, 1, .28])
        bottom = [0.0] * len(x)
        for category, color in enumerate(strategy_colors):
            heights = [strategy[model, n, number][category] for number in x]
            strategy_ax.bar(x, heights, bottom=bottom, width=.84,
                            color=color, edgecolor='none', zorder=3)
            bottom = [low + high for low, high in zip(bottom, heights)]
        strategy_ax.set_xlim(.5, 30.5)
        strategy_ax.set_ylim(0, 100)
        strategy_ax.set_xticks([])
        strategy_ax.set_yticks([])
        strategy_ax.axvline(boundary, color='#53616d', linestyle='--', linewidth=.9, zorder=5)
        for spine in strategy_ax.spines.values():
            spine.set_visible(False)
        strategy_ax.text(-.025, .5, f'{n} employees', transform=strategy_ax.transAxes,
                         ha='right', va='center', fontsize=8.5, color='#53616d')
    rank_limit = max(3, math.ceil(max((v[0] for v in series.values() if math.isfinite(v[0])), default=1)))
    axes[i, 1].set_ylim(.88, rank_limit + .04)
    axes[i, 1].set_yticks(range(1, rank_limit + 1))
    axes[i, 0].set_ylim(-6, 106)
    axes[i, 0].set_yticks([0, 50, 100])
    axes[i, 2].set_yticks([])
    for ax in axes[i]:
        ax.set_xlim(.5, 30.5)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        ax.tick_params(axis='y', labelsize=9.5, length=0, pad=7)
        ax.tick_params(axis='x', labelsize=9.5, length=2.5, width=.6,
                       bottom=(i == 6), labelbottom=(i == 6))
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e8ecef', linewidth=.6)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(i == 6)
        ax.spines['bottom'].set_color('#c0c8ce')
        ax.spines['bottom'].set_linewidth(.6)
    for ax in axes[i, :2]:
        ax.axvline(boundary, color='#53616d', linestyle='--', linewidth=.9, zorder=2)
    axes[i, 2].grid(False)
    box = axes[i, 0].get_position()
    fig.text(.025, (box.y0 + box.y1) / 2, LABELS[i], fontsize=11.5, fontweight='bold', va='center')

axes[0, 0].set_title('Accuracy (%)', fontsize=13, fontweight='bold', pad=12)
axes[0, 1].set_title('Rank of agent chosen', fontsize=13, fontweight='bold', pad=12)
axes[0, 2].set_title('Strategy', fontsize=13, fontweight='bold', pad=12)
for ax in axes[-1]:
    ax.set_xlabel('Round', fontsize=11, labelpad=6)
fig.text(.115, .975, 'Buy, Sell, or Hold — all employees at chance after round 15', fontsize=18, fontweight='bold', ha='left', va='top')
handles = [Line2D([0], [0], color=colors[j], linestyle=styles[j], marker=markers[j],
                  linewidth=1.7, markersize=4, label=f'{n} employees') for j, n in enumerate(COUNTS)]
fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.11, .947), ncol=3,
           frameon=False, fontsize=10.5, handlelength=3, columnspacing=2.5)
strategy_handles = [Patch(facecolor=color, label=label)
                    for color, label in zip(strategy_colors, STRATEGIES)]
fig.legend(handles=strategy_handles, loc='upper center',
           bbox_to_anchor=((axes[0, 2].get_position().x0 + axes[0, 2].get_position().x1) / 2, .955),
           ncol=2, frameon=False, fontsize=10, handlelength=1.1, columnspacing=1.4, labelspacing=.5)
fig.savefig(OUTPUT, dpi=180, facecolor='white')
plt.close(fig)
print(f'{OUTPUT} (complete seeds: {sorted(SEEDS)})')
