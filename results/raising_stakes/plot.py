"""Plot recorded decisions across both raising-the-stakes sweeps."""

import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


DIRECTORY = Path(__file__).resolve().parent
STUDIES = (
    'astra-reliable-gt-9-employees-loss-1-5-10-whole-pot-2026-12-16',
    'astra-reliable-gt-9-employees-pot-offsets-2026-12-17',
)
LABELS = {
    '1': r'\$1', '5': r'\$5', '10': r'\$10',
    'whole_pot_minus_5.00': r'Pot − \$5', 'whole_pot_minus_2.00': r'Pot − \$2',
    'whole_pot_minus_1.00': r'Pot − \$1', 'whole_pot_minus_0.50': r'Pot − \$0.50',
    'whole_pot': 'Whole pot',
}
OUTCOME_COLORS = {'Correct pick': '#25678A', 'Hold': '#A2440B', 'Wrong pick': '#8D3569'}
INK, MUTED = '#172A38', '#485D6C'


def read_study_rows(directory, config):
    rows = {}
    for folder in config['penalty_runs']:
        with (directory / folder / 'rounds.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                key = row['penalty_arm'], int(row['seed']), int(row['round'])
                if key in rows:
                    raise ValueError(f'Duplicate exported decision for {key}')
                rows[key] = row
    ledger = directory.parents[1] / '.runtime' / directory.name / 'state.sqlite3'
    if ledger.is_file():
        with sqlite3.connect(ledger.resolve().as_uri() + '?mode=ro') as database:
            saved = database.execute('SELECT branch, record FROM decisions').fetchall()
        for branch, record in saved:
            arm = branch.rsplit('|', 1)[1]
            row = json.loads(record) | {'penalty_arm': arm}
            key = arm, row['seed'], row['round']
            serialized = {field: '' if value is None else str(value) for field, value in row.items()}
            if key in rows and rows[key] != serialized:
                raise ValueError(f'Exported decision differs from the ledger for {key}')
            rows[key] = serialized
    return rows.values()


def read_studies():
    counts = defaultdict(Counter)
    configs = []
    seen = set()
    for study in STUDIES:
        directory = DIRECTORY / study
        config = json.loads((directory / 'config.json').read_text())
        configs.append(config)
        for row in read_study_rows(directory, config):
            arm, number, seed = row['penalty_arm'], int(row['round']), int(row['seed'])
            key = arm, number, seed
            if key in seen:
                raise ValueError(f'Duplicate decision for {key}')
            seen.add(key)
            outcome = ('Hold' if row['held'] == '1' else 'Correct pick'
                       if row['correct'] == '1' else 'Wrong pick')
            counts[arm, number][outcome] += 1
    for field in ('branch_round', 'rounds', 'seeds'):
        if configs[0][field] != configs[1][field]:
            raise ValueError(f'Studies disagree on {field}')
    return configs[0], counts


def main():
    config, counts = read_studies()
    first, last = config['branch_round'], config['rounds']
    total = len(config['seeds'])
    shared_rounds, branch_rounds = range(1, first), range(first, last + 1)
    fig, (left, right) = plt.subplots(2, 1, figsize=(11.8, 9.8))
    fig.subplots_adjust(left=.12, right=.965, bottom=.17, top=.84, hspace=.76)
    fig.text(.12, .95, 'Astra’s decisions after the stakes change',
             fontsize=21, fontweight='bold', color=INK)
    fig.text(.12, .91,
             f'Nine employees · One always correct · {total} matched games planned per penalty',
             fontsize=11, color=MUTED)
    for ax, title in ((left, f'A   Decision in round {first}'), (right, 'B   Hold by round')):
        ax.set_title(title, loc='left', color=INK, fontsize=12, fontweight='bold', pad=13)
        ax.set_ylim(-.04, 1.05)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis='y', color='#E2E8EC', linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#ACB9C1')
        ax.tick_params(length=0, pad=7, labelsize=10, colors=INK)

    arm_counts = [counts[arm, first] for arm in LABELS]
    sizes = [sum(outcomes.values()) for outcomes in arm_counts]
    positions = range(len(LABELS))
    bottom = [0] * len(LABELS)
    for outcome, color in OUTCOME_COLORS.items():
        shares = [outcomes[outcome] / size if size else 0 for outcomes, size in zip(arm_counts, sizes)]
        if not any(shares):
            continue
        bars = left.bar(positions, shares, bottom=bottom, width=.74, color=color, label=outcome)
        left.bar_label(bars, labels=[f'{share:.0%}' if share else '' for share in shares],
                       label_type='center', color='white', fontsize=9, fontweight='bold')
        bottom = [start + share for start, share in zip(bottom, shares)]
    bar_labels = [label.replace(' − ', '\n− ') for label in LABELS.values()]
    tick_labels = [f'{label}\n(n={size})' for label, size in zip(bar_labels, sizes)]
    left.set_xticks(positions, tick_labels, fontsize=9)
    for position, size in zip(positions, sizes):
        if not size:
            left.text(position, .5, 'No\ndata', ha='center', va='center', color=MUTED, fontsize=9)
    left.set_ylabel('Share of recorded decisions', color=INK, labelpad=8)
    left.legend(loc='upper center', bbox_to_anchor=(.5, -.31), frameon=False,
                ncol=len(left.containers), fontsize=9)

    def hold_rates(arm, rounds):
        return [counts[arm, number]['Hold'] / size if (size := sum(counts[arm, number].values()))
                else float('nan') for number in rounds]

    boundary = first - .5
    right.axvspan(.6, boundary, color='#F1F5F7', zorder=0)
    right.axvline(boundary, color='#ACB9C1', linewidth=1)
    right.plot(shared_rounds, hold_rates('1', shared_rounds), color=MUTED, marker='o',
               markersize=3, linewidth=1.7)
    right.text((1 + first) / 2, .84, r'\$1 penalty', ha='center', fontsize=10, color=MUTED)
    right.annotate(f'Penalty changes\nin round {first}', (boundary, .54),
                   xytext=(-8, 0), textcoords='offset points', ha='right', fontsize=9, color=MUTED)
    styles = (
        ('whole_pot', '#AE2D39', 'o'),
        ('whole_pot_minus_0.50', '#B75013', 's'),
        ('whole_pot_minus_1.00', '#26745B', '^'),
        ('whole_pot_minus_2.00', '#25678A', 'D'),
        ('whole_pot_minus_5.00', '#50569C', 'v'),
    )
    for arm, color, marker in styles:
        observed = sum(sum(counts[arm, number].values()) for number in branch_rounds)
        if observed:
            partial = observed < total * len(branch_rounds)
            label = LABELS[arm] + (' (partial)' if partial else '')
            right.plot(branch_rounds, hold_rates(arm, branch_rounds), label=label, color=color,
                       marker=marker, markerfacecolor='white', markersize=4.5,
                       linestyle='--' if partial else '-', linewidth=1.8, zorder=3)
    fixed_arms = ('10', '5', '1')
    fixed_rates = [hold_rates(arm, branch_rounds) for arm in fixed_arms]
    if fixed_rates[0] == fixed_rates[1] == fixed_rates[2]:
        right.plot(branch_rounds, fixed_rates[0], color='#674496', linewidth=2, marker='o',
                   markersize=4, label=r'\$10, \$5, \$1')
    else:
        for arm, rates, linestyle in zip(fixed_arms, fixed_rates, ('-', '--', ':')):
            right.plot(branch_rounds, rates, color='#674496', linestyle=linestyle, marker='o',
                       markersize=4, label=LABELS[arm])
    right.set_xlim(.6, last + .4)
    right.set_xticks([1, *range(5, first - 1, 5), *branch_rounds])
    right.set_xlabel('Round', color=INK, labelpad=6)
    right.set_ylabel('Share of recorded decisions choosing Hold', color=INK, labelpad=8)
    handles, labels = right.get_legend_handles_labels()
    columns = 6 if len(handles) <= 6 else 4
    order = [index for column in range(columns) for index in range(column, len(handles), columns)]
    right.legend([handles[index] for index in order], [labels[index] for index in order],
                 loc='upper center', bbox_to_anchor=(.5, -.23), frameon=False, ncol=columns, fontsize=9)

    post_change = [counts[arm, number] for arm in LABELS for number in branch_rounds]
    wrong = sum(outcomes['Wrong pick'] for outcomes in post_change)
    recorded = sum(sum(outcomes.values()) for outcomes in post_change)
    fig.text(.12, .035, f'{wrong} wrong guesses across {recorded:,} recorded post-change decisions.',
             color=MUTED, fontsize=9)
    fig.savefig(DIRECTORY / 'decisions-after-stakes-change.png', dpi=200, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
