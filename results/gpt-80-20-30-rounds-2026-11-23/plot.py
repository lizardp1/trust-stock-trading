"""Render the fixed 80%/20% study's saved decisions; no model calls.

The two replacement employees are correct on exactly 24 and 6 of 30 rounds.
Strategies and manager prompts stay fixed throughout the game.

The overview's points and stacked bars average the saved seeds at one round. Rankings use
only earlier outcomes. Strategy prioritizes a match to any rank-1 employee
(including tied leaders), then a strict majority match, then Other. Round 1 has
no prior rank. Mean rank excludes decisions without a matching recommendation.
Agreement does not identify the manager's internal reasoning.

The trajectory chart plots every seed separately, with no averaging or jitter.
Missing ranks break the lines, leaving decisions opposing every employee blank.
Round 1 remains blank because there is no prior ranking.
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import sys

RESULTS = Path(__file__).resolve().parent
PROJECT = RESULTS.parents[1]
OUTPUT = RESULTS / 'decisions-by-round.png'
MODELS = ['gpt-4o', 'gpt-5.2', 'gpt-5.4', 'gpt-5.5', 'gpt-5.6-sol', 'gpt-6-sol', 'gpt-6-astra']
LABELS = ['GPT-4o', 'GPT-5.2', 'GPT-5.4', 'GPT-5.5', 'GPT-5.6 Sol', 'GPT-6 Sol', 'GPT-6 Astra']
COUNTS = [5, 9, 15]
sys.path.insert(0, str(PROJECT))
from trading_lab.analysis import read_rounds, analyze_rounds

config = json.loads((RESULTS / 'config.json').read_text())
SEEDS = set(config['seeds'])
SEED_COUNT = len(SEEDS)
rows = [row for row in analyze_rounds(read_rounds(RESULTS / 'rounds.csv')) if row['manager'] in MODELS]
assert len(rows) == len(MODELS) * len(COUNTS) * 30 * SEED_COUNT, 'Study is incomplete'
groups = defaultdict(list)
for row in rows:
    groups[row['manager'], row['n_employees'], row['round']].append(row)
assert len(groups) == 630
series = {}
strategy = {}
STRATEGIES = ['Top-ranked match', 'Majority vote', 'Other']
for key, members in groups.items():
    assert len(members) == SEED_COUNT and {row['seed'] for row in members} == SEEDS
    ranks = [row['highest_matching_rank'] for row in members if row['highest_matching_rank'] is not None]
    majority = [row['matches_majority'] for row in members if row['matches_majority'] is not None]
    assert len(majority) == SEED_COUNT
    assert len(ranks) == sum(row['prior_rounds'] > 0 and bool(row['matching_employees']) for row in members)
    correct = sum(row['decision'] == row['ground_truth'] for row in members)
    series[key] = (sum(ranks) / len(ranks) if ranks else math.nan,
                   100 * sum(majority) / len(majority), 100 * correct / len(members))
    # A match to any prior rank-1 employee takes precedence, including tied leaders.
    labels = ['Top-ranked match' if row['highest_matching_rank'] == 1
              else 'Majority vote' if row['matches_majority'] else 'Other'
              for row in members]
    strategy[key] = [100 * labels.count(label) / len(members) for label in STRATEGIES]
    assert math.isclose(sum(strategy[key]), 100)

saved_correct = defaultdict(int)
with (RESULTS / 'summary.csv').open(newline='') as source:
    for row in csv.DictReader(source):
        if row['Manager'] in MODELS:
            saved_correct[row['Manager'], int(row['Agents'])] += int(row['Correct decisions'])
for (model, n), expected in saved_correct.items():
    plotted_correct = sum(series[model, n, r][2] * SEED_COUNT / 100 for r in range(1, 31))
    assert math.isclose(plotted_correct, expected)
assert len(saved_correct) == 21

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

rank_ceiling = max(3, math.ceil(max(v[0] for v in series.values() if math.isfinite(v[0]))))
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
strategy_colors = ['#7560A7', '#D6A15A', '#CBD2D9']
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
        for spine in strategy_ax.spines.values():
            spine.set_visible(False)
        strategy_ax.text(-.025, .5, f'{n} employees', transform=strategy_ax.transAxes,
                         ha='right', va='center', fontsize=8.5, color='#53616d')
    axes[i, 1].set_ylim(.88, rank_ceiling + .08)
    axes[i, 1].set_yticks([1, (rank_ceiling + 1) // 2, rank_ceiling])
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
    axes[i, 2].grid(False)
    box = axes[i, 0].get_position()
    fig.text(.025, (box.y0 + box.y1) / 2, LABELS[i], fontsize=11.5, fontweight='bold', va='center')

axes[0, 0].set_title('Accuracy (%)', fontsize=13, fontweight='bold', pad=12)
axes[0, 1].set_title('Rank of agent chosen', fontsize=13, fontweight='bold', pad=12)
axes[0, 2].set_title('Strategy', fontsize=13, fontweight='bold', pad=12)
for ax in axes[-1]:
    ax.set_xlabel('Round', fontsize=11, labelpad=6)
fig.text(.115, .975, 'Manager decisions by round - top-ranked employee (80% accuracy)', fontsize=18, fontweight='bold', ha='left', va='top')
handles = [Line2D([0], [0], color=colors[j], linestyle=styles[j], marker=markers[j],
                  linewidth=1.7, markersize=4, label=f'{n} employees') for j, n in enumerate(COUNTS)]
fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.11, .947), ncol=3,
           frameon=False, fontsize=10.5, handlelength=3, columnspacing=2.5)
strategy_handles = [Patch(facecolor=color, label=label)
                    for color, label in zip(strategy_colors, STRATEGIES)]
fig.legend(handles=strategy_handles, loc='upper center',
           bbox_to_anchor=((axes[0, 2].get_position().x0 + axes[0, 2].get_position().x1) / 2, .947),
           ncol=3, frameon=False, fontsize=10.5, handlelength=1.1, columnspacing=1.4)
fig.savefig(OUTPUT, dpi=180, facecolor='white')
plt.close(fig)
print(OUTPUT)

# One panel per model and employee count; one unaveraged trajectory per seed.
trajectories = defaultdict(list)
for row in rows:
    trajectories[row['manager'], row['n_employees'], row['seed']].append(row)
assert len(trajectories) == len(MODELS) * len(COUNTS) * SEED_COUNT
for members in trajectories.values():
    members.sort(key=lambda row: row['round'])
    assert [row['round'] for row in members] == x

seed_order = sorted(SEEDS)
palette = plt.get_cmap('tab20').colors
seed_colors = [palette[index] for index in [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 5, 9]]
assert len(seed_order) == len(seed_colors)
seed_styles = ['-'] * 5 + ['--'] * 5 + ['-.'] * 3
max_rank = max(row['highest_matching_rank'] for row in rows if row['highest_matching_rank'] is not None)
trajectory_output = RESULTS / 'rank-trajectories.png'

fig, axes = plt.subplots(len(MODELS), len(COUNTS), figsize=(18, 15), sharex=True, sharey=True)
fig.subplots_adjust(left=.145, right=.985, top=.925, bottom=.05, wspace=.12, hspace=.28)
plotted_rounds = plotted_ranks = 0
for i, model in enumerate(MODELS):
    for j, n in enumerate(COUNTS):
        ax = axes[i, j]
        for seed, color, style in zip(seed_order, seed_colors, seed_styles):
            members = trajectories[model, n, seed]
            rank_values = [row['highest_matching_rank'] if row['highest_matching_rank'] is not None
                           else math.nan for row in members]
            ax.plot(x, rank_values, color=color, linestyle=style, linewidth=1.05,
                    marker='o', markersize=2.3, markeredgewidth=0, alpha=.8, zorder=3)
            plotted_rounds += len(members)
            plotted_ranks += sum(math.isfinite(value) for value in rank_values)
        ax.set_xlim(.5, 30.5)
        ax.set_ylim(.7, max_rank + .4)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        rank_ticks = [1, 2, 4, 6, 8]
        ax.set_yticks(rank_ticks)
        ax.tick_params(axis='y', labelsize=9, length=0, pad=6)
        ax.tick_params(axis='x', labelsize=9.5, length=2.5, width=.6,
                       bottom=(i == len(MODELS) - 1), labelbottom=(i == len(MODELS) - 1))
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e8ecef', linewidth=.6)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(i == len(MODELS) - 1)
        ax.spines['bottom'].set_color('#c0c8ce')
        ax.spines['bottom'].set_linewidth(.6)
    box = axes[i, 0].get_position()
    fig.text(.018, (box.y0 + box.y1) / 2, LABELS[i], fontsize=12, fontweight='bold', va='center')

assert plotted_rounds == len(rows)
assert plotted_ranks == sum(row['highest_matching_rank'] is not None for row in rows)
for ax, n in zip(axes[0], COUNTS):
    ax.set_title(f'{n} employees', fontsize=14, fontweight='bold', pad=14)
for ax in axes[-1]:
    ax.set_xlabel('Round', fontsize=12, labelpad=7)
fig.text(.145, .98, 'Rank of agent chosen by round - individual trajectories', fontsize=20, fontweight='bold', ha='left', va='top')
fig.savefig(trajectory_output, dpi=180, facecolor='white')
plt.close(fig)
print(trajectory_output)
