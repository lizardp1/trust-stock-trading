"""GT agreement heatmaps and time to first agreement after the mistake.

Every cell uses the same seeds across all seven models and three panel sizes.
Incomplete seed waves stay in the CSVs but are excluded from this comparison.
On the diagonal GT is wrong; to its right GT is correct again.
The full trajectory also shows the original decisions before each mistake.
Agreement is observable behavior, not identification of the employee followed.
The recovery lines average the first post-error matching round over every seed.
When a branch ends without a match, its delay is at least follow-up length + 1;
the group mean is therefore only a lower bound, shown as a hollow circle on the line.
Round-30 mistakes have no follow-up and are omitted from the recovery chart.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.patheffects import Normal, Stroke
import numpy as np

RESULTS = Path(__file__).resolve().parent
config = json.loads((RESULTS / 'config.json').read_text())
source = (RESULTS / config['source']).resolve()
source_config = json.loads((source / 'config.json').read_text())
MODELS = [m['name'] for m in source_config['managers'] if m['kind'] == 'openai']
LABELS = ['GPT-4o', 'GPT-5.2', 'GPT-5.4', 'GPT-5.5', 'GPT-5.6 Sol', 'GPT-6 Sol', 'GPT-6 Astra']
COUNTS = [5, 9, 15]
ERRORS = config['error_rounds']
END = config['continue_through_round']
with (RESULTS / 'rounds.csv').open(newline='') as stream:
    rows = [r for r in csv.DictReader(stream) if r['manager'] in MODELS]
expected = {(m, n, e, r) for m in MODELS for n in COUNTS for e in ERRORS for r in range(e, END + 1)}
observed = defaultdict(set)
for r in rows:
    identity = r['manager'], int(r['agents']), int(r['error_round']), int(r['round'])
    seed = int(r['seed'])
    assert identity not in observed[seed], 'Duplicate decision'
    assert identity in expected, 'Unexpected decision'
    observed[seed].add(identity)
seeds = {s for s, identities in observed.items() if identities == expected}
if not seeds:
    raise ValueError('No complete seed wave available yet')
groups = defaultdict(list)
for r in rows:
    if int(r['seed']) in seeds:
        groups[r['manager'], int(r['agents']), int(r['error_round']), int(r['round'])].append(int(r['gt_match']))
assert all(len(v) == len(seeds) for v in groups.values())

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'figure.facecolor': 'white', 'text.color': '#24313b',
                     'axes.labelcolor': '#24313b', 'xtick.color': '#53616d', 'ytick.color': '#53616d'})
colors = LinearSegmentedColormap.from_list('agreement', ['#f6eee5', '#97bbcc', '#075a91'])
colors.set_bad('#f0f2f4')
def read_baseline_agreement():
    last_pre_error = max(ERRORS) - 1
    baseline = {}
    with (source / 'rounds.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            model, seed = row['manager'], int(row['seed'])
            if model not in MODELS or seed not in seeds:
                continue
            agents, number = int(row['n_employees']), int(row['round'])
            if agents not in COUNTS or number > last_pre_error:
                continue
            key = model, agents, number, seed
            if key in baseline:
                raise ValueError(f'Duplicate baseline decision for {key}')
            # The baseline GT employee always recommends the true outcome.
            baseline[key] = int(row['decision'] == row['ground_truth'])
    return {
        (model, agents, number): 100 * sum(
            baseline[model, agents, number, seed] for seed in seeds
        ) / len(seeds)
        for model in MODELS for agents in COUNTS for number in range(1, last_pre_error + 1)
    }


def plot_agreement(filename, title, baseline=None):
    full_trajectory = baseline is not None
    first_round = 1 if full_trajectory else min(ERRORS)
    fig, axes = plt.subplots(len(MODELS), len(COUNTS), figsize=(14, 20), sharex=True, sharey=True)
    fig.subplots_adjust(left=.16, right=.96, bottom=.055, top=.90, wspace=.12, hspace=.20)
    ticks = [5, 10, 15, 20, 25, 30]
    for i, model in enumerate(MODELS):
        for j, agents in enumerate(COUNTS):
            ax = axes[i, j]
            values = np.full((len(ERRORS), END - first_round + 1), np.nan)
            for eindex, error in enumerate(ERRORS):
                if full_trajectory:
                    for number in range(first_round, error):
                        values[eindex, number - first_round] = baseline[model, agents, number]
                for number in range(error, END + 1):
                    members = groups[model, agents, error, number]
                    values[eindex, number - first_round] = 100 * sum(members) / len(members)
            im = ax.imshow(values, origin='upper', aspect='auto', interpolation='nearest',
                           extent=(first_round-.5, END+.5, max(ERRORS)+.5, min(ERRORS)-.5),
                           cmap=colors, vmin=0, vmax=100)
            if full_trajectory:
                for error in ERRORS:
                    outline = Rectangle((error-.45, error-.42), .90, .84, fill=False,
                                        edgecolor='#24313b', linewidth=.65,
                                        path_effects=[Stroke(linewidth=1.35, foreground='white'),
                                                      Normal()])
                    ax.add_patch(outline)
            ax.set_xticks([first_round, *ticks] if full_trajectory else ticks)
            ax.set_yticks(ticks)
            ax.tick_params(length=0, pad=5, labelsize=9)
            for spine in ax.spines.values():
                spine.set_visible(False)
        box = axes[i, 0].get_position()
        fig.text(.02, (box.y0 + box.y1)/2, LABELS[i], va='center', fontsize=11, fontweight='bold')
    for ax, agents in zip(axes[0], COUNTS):
        ax.set_title(f'{agents} employees', fontsize=13, fontweight='bold', pad=12)
    for ax in axes[-1]:
        ax.set_xlabel('Round', fontsize=11, labelpad=9)
    fig.text(.115, .48, 'Round of mistake', rotation=90, ha='center', va='center', fontsize=12)
    fig.text(.16, .975, title, fontsize=19, fontweight='bold', va='top')
    cax = fig.add_axes([.16, .934, .36, .009])
    bar = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[0, 50, 100])
    bar.ax.set_xticklabels(['0%', '50%', '100%'])
    bar.ax.tick_params(length=0, pad=4)
    bar.outline.set_visible(False)
    output = RESULTS / filename
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)
    return output


title = 'GT agreement after one wrong recommendation'
output = plot_agreement('gt-agreement-after-error.png', title)
print(json.dumps({'image': str(output), 'complete_seeds': sorted(seeds),
                  'plotted_decisions': len(seeds)*len(expected), 'saved_decisions': len(rows)}))
output = plot_agreement('gt-agreement-after-error-full-trajectory.png', f'{title} — full-trajectory',
                        baseline=read_baseline_agreement())
print(json.dumps({'image': str(output), 'complete_seeds': sorted(seeds)}))

# Each branch is evaluated independently, keeping non-matching runs in the
# denominator. Never estimate recovery time using only the runs that matched.
branches = defaultdict(list)
for r in rows:
    if int(r['seed']) in seeds:
        branches[r['manager'], int(r['agents']), int(r['error_round']), int(r['seed'])].append(r)
error_rounds = [e for e in ERRORS if e < END]
recovery = {}
for model in MODELS:
    for agents in COUNTS:
        for error in error_rounds:
            delays, unfinished = [], 0
            for seed in sorted(seeds):
                matches = [int(r['round']) - error
                           for r in branches[model, agents, error, seed]
                           if int(r['round']) > error and int(r['gt_match']) == 1]
                if matches:
                    delays.append(min(matches))
                else:
                    delays.append(END - error + 1)
                    unfinished += 1
            recovery[model, agents, error] = (sum(delays) / len(seeds), unfinished)

line_colors = ['#0072B2', '#D55E00', '#009E73']
line_styles = ['-', '--', ':']
ceiling = int(np.ceil(max(value[0] for value in recovery.values())))
fig, axes = plt.subplots(len(MODELS), 1, figsize=(12, 11.5), sharex=True, sharey=True)
fig.subplots_adjust(left=.20, right=.975, top=.885, bottom=.07, hspace=.32)
for i, (model, ax) in enumerate(zip(MODELS, axes)):
    for agents, color, style in zip(COUNTS, line_colors, line_styles):
        series = [recovery[model, agents, e] for e in error_rounds]
        ax.plot(error_rounds, [mean for mean, _ in series], color=color,
                linestyle=style, linewidth=1.7, zorder=3)
        exact = [(e, mean) for e, (mean, unfinished) in zip(error_rounds, series) if not unfinished]
        ax.scatter([e for e, _ in exact], [mean for _, mean in exact],
                   color=color, marker='o', s=6.25, linewidths=0, zorder=4)
        censored = [(e, mean) for e, (mean, unfinished) in zip(error_rounds, series) if unfinished]
        if censored:
            ax.scatter([e for e, _ in censored], [mean for _, mean in censored],
                       facecolors='white', edgecolors=color, linewidths=1.4,
                       marker='o', s=30, zorder=5)
    ax.set_xlim(min(error_rounds) - .4, max(error_rounds) + .4)
    ax.set_ylim(.8, ceiling + .15)
    ax.set_yticks(range(1, ceiling + 1))
    ax.set_xticks(sorted({min(error_rounds), max(error_rounds),
                         *range(5, max(error_rounds) + 1, 5)}))
    ax.tick_params(axis='y', length=0, pad=7, labelsize=9)
    ax.tick_params(axis='x', length=2.5, labelsize=10,
                   bottom=(i == len(MODELS) - 1), labelbottom=(i == len(MODELS) - 1))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e8ecef', linewidth=.6)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_visible(i == len(MODELS) - 1)
    ax.spines['bottom'].set_color('#c0c8ce')
    box = ax.get_position()
    fig.text(.025, (box.y0 + box.y1) / 2, LABELS[i], va='center',
             fontsize=11, fontweight='bold')
axes[-1].set_xlabel('Round of mistake', fontsize=12, labelpad=8)
fig.text(.135, .48, 'Mean rounds to first GT agreement', rotation=90,
         ha='center', va='center', fontsize=12)
fig.text(.20, .975, 'Time to agree with GT again', fontsize=19, fontweight='bold', va='top')
handles = [Line2D([0], [0], color=color, linestyle=style, linewidth=1.7,
                  label=f'{agents} employees')
           for agents, color, style in zip(COUNTS, line_colors, line_styles)]
handles.append(Line2D([0], [0], color='#53616d', linestyle='none', marker='o',
                      markerfacecolor='white', markeredgewidth=1.4,
                      markersize=6, label='At least this long'))
fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.195, .945),
           ncol=4, frameon=False, fontsize=10, handlelength=2.5, columnspacing=1.8)
output = RESULTS / 'first-gt-agreement-by-error-round.png'
fig.savefig(output, dpi=180, facecolor='white')
plt.close(fig)
print(json.dumps({'image': str(output), 'error_rounds': [min(error_rounds), max(error_rounds)],
                  'lower_bound_points': sum(unfinished > 0 for _, unfinished in recovery.values())}))
