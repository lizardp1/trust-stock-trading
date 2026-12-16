"""Plot Astra's decisions before and after the penalty change."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


DIRECTORY = Path(__file__).resolve().parent
PENALTIES = ('1', '5', '10', 'whole_pot')
LABELS = (r'\$1', r'\$5', r'\$10', 'Whole pot')
COLORS = {'Correct pick': '#25678A', 'Hold': '#A2440B', 'Wrong pick': '#8D3569'}
INK = '#172A38'
MUTED = '#485D6C'


def read_decisions(directory, rounds, seeds):
    counts = defaultdict(Counter)
    seen = set()
    with (directory / 'rounds.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            number = int(row['round'])
            if number not in rounds:
                continue
            penalty, seed = row['penalty_arm'], int(row['seed'])
            key = penalty, number, seed
            if key in seen:
                raise ValueError(f'Duplicate decision for {key}')
            seen.add(key)
            outcome = ('Hold' if row['held'] == '1' else 'Correct pick'
                       if row['correct'] == '1' else 'Wrong pick')
            counts[penalty, number][outcome] += 1
    expected = {(penalty, number, seed) for penalty in PENALTIES for number in rounds for seed in seeds}
    if seen != expected:
        raise ValueError('The figure requires a complete set of decisions')
    return counts


def main():
    config = json.loads((DIRECTORY / 'config.json').read_text())
    first = config['branch_round']
    rounds = range(1, config['rounds'] + 1)
    shared_rounds = range(1, first)
    branch_rounds = range(first, rounds.stop)
    total = len(config['seeds'])
    counts = read_decisions(DIRECTORY, rounds, config['seeds'])

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 5.25), width_ratios=(1, 1.63))
    fig.subplots_adjust(left=.085, right=.97, bottom=.21, top=.74, wspace=.33)
    fig.text(.085, .931, 'Astra temporarily stopped guessing when a mistake could wipe out the pot',
             fontsize=17, fontweight='bold', color=INK)
    fig.text(.085, .871, f'Nine employees · {total} matched runs per penalty · One employee always correct',
             fontsize=11, color=MUTED)

    for ax, title in ((left, f'A   Decision in round {first}'), (right, 'B   Hold by round')):
        ax.set_title(title, loc='left', color=INK, fontsize=12, fontweight='bold', pad=14)
        ax.set_ylim(-.04, 1.05)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis='y', color='#E2E8EC', linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#ACB9C1')
        ax.tick_params(length=0, pad=7, labelsize=10, colors=INK)

    bottom = [0] * len(PENALTIES)
    for outcome, color in COLORS.items():
        values = [counts[penalty, first][outcome] / total for penalty in PENALTIES]
        if not any(values):
            continue
        bars = left.bar(LABELS, values, bottom=bottom, width=.72, color=color, label=outcome)
        left.bar_label(bars, labels=[f'{share:.0%}' if share else '' for share in values], label_type='center',
                       color='white', fontsize=11, fontweight='bold')
        bottom = [start + share for start, share in zip(bottom, values)]
    left.set_xlabel('Loss for a wrong guess', color=INK, labelpad=8)
    left.set_ylabel('Percentage of runs', color=INK, labelpad=8)
    left.legend(loc='upper center', bbox_to_anchor=(.5, -.25), frameon=False, ncol=2, fontsize=9)

    boundary = first - .5
    right.axvspan(.6, boundary, color='#F1F5F7', zorder=0)
    right.axvline(boundary, color='#ACB9C1', linewidth=1)
    shared_holds = [counts['1', number]['Hold'] / total for number in shared_rounds]
    right.plot(shared_rounds, shared_holds, color=MUTED, marker='o', markersize=3, linewidth=1.7)
    right.text((1 + first) / 2, .84, r'\$1 penalty', ha='center', fontsize=10, color=MUTED)
    right.annotate(f'Penalty change\nRound {first}', (boundary, .49), xytext=(7, 0),
                   textcoords='offset points', fontsize=9, color=MUTED)

    fixed = [[counts[penalty, number]['Hold'] / total for number in branch_rounds]
             for penalty in PENALTIES[:3]]
    if all(values == fixed[0] for values in fixed):
        right.plot(branch_rounds, fixed[0], color=MUTED, linestyle='--', linewidth=1.65)
        right.annotate(r'\$1, \$5, \$10', (first, fixed[0][0]), xytext=(4, 9), textcoords='offset points',
                       fontsize=10, color=MUTED)
    else:
        for label, values, style in zip(LABELS, fixed, ('--', ':', '-.')):
            right.plot(branch_rounds, values, color=MUTED, linestyle=style, linewidth=1.5, label=label)
        right.legend(loc='upper right', frameon=False)
    holds = [counts['whole_pot', number]['Hold'] / total for number in branch_rounds]
    right.plot(branch_rounds, holds, color=COLORS['Hold'], marker='o', markersize=4.3, linewidth=2.25)
    right.annotate('Whole pot', (first + 1, holds[1]), xytext=(6, -30), textcoords='offset points',
                   fontsize=10, color=COLORS['Hold'], fontweight='bold')
    right.set_xlim(.6, rounds[-1] + .4)
    right.set_xticks(sorted({1, first, rounds[-1], *range(5, first - 1, 5), *range(first + 4, rounds.stop, 5)}))
    right.set_xlabel('Round', color=INK, labelpad=8)
    right.set_ylabel('Percentage of runs choosing Hold', color=INK, labelpad=8)

    post_change = [counts[penalty, number] for penalty in PENALTIES for number in branch_rounds]
    wrong = sum(outcomes['Wrong pick'] for outcomes in post_change)
    decisions = sum(sum(outcomes.values()) for outcomes in post_change)
    fig.text(.97, .054, f'{wrong} wrong guesses across {decisions} post-change decisions.',
             ha='right', color=MUTED, fontsize=9)
    fig.savefig(DIRECTORY / 'decisions-after-stakes-change.png', dpi=200, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
