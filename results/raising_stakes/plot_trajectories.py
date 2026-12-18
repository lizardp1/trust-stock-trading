"""Plot seed-level decisions for the raised penalties."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from results.raising_stakes.plot import DIRECTORY, INK, LABELS, MUTED, STUDIES, read_study_rows
from results.buy_sell_hold.astra_trajectories import STRATEGY_COLORS, draw_strategy_bar, strategy_matches
from results.number_choice.plot import LABELS as STRATEGY_LABELS, plt
from matplotlib.patches import Patch, Rectangle
from trading_lab.managers import HOLD


def classify(game):
    scores = Counter()
    for row in game:
        votes = json.loads(row['recommendations'])
        truth = int(row['ground_truth'])
        decision = HOLD if row['decision'] == 'Hold' else int(row['decision'])
        plurality = Counter(votes.values()).most_common(2)
        unique_leader = len(plurality) == 1 or plurality[0][1] > plurality[1][1]
        best_score = max(scores[employee] for employee in votes)
        top_match = any(vote == decision and scores[employee] == best_score
                        for employee, vote in votes.items())
        labels = strategy_matches({
            'decision': decision, 'recommendations': votes,
            'highest_matching_rank': 1 if scores and top_match else None,
            'matches_majority': unique_leader and decision == plurality[0][0],
        }, row['gt_employee'])
        scores.update(employee for employee, vote in votes.items() if vote == truth)
        yield labels


def main():
    directories = [DIRECTORY / study for study in STUDIES]
    configs = [json.loads((directory / 'config.json').read_text()) for directory in directories]
    config = configs[0]
    first, last = config['branch_round'], config['rounds']
    seeds = sorted(config['seeds'])
    arms = ('10', 'whole_pot_minus_5.00', 'whole_pot_minus_2.00',
            'whole_pot_minus_1.00', 'whole_pot_minus_0.50', 'whole_pot')
    games = defaultdict(list)
    for directory, study_config in zip(directories, configs):
        for field in ('branch_round', 'rounds', 'seeds'):
            if study_config[field] != config[field]:
                raise ValueError(f'Studies disagree on {field}')
        for row in read_study_rows(directory, study_config):
            if row['penalty_arm'] in arms:
                games[row['penalty_arm'], int(row['seed'])].append(row)
    for game in games.values():
        game.sort(key=lambda row: int(row['round']))
        if [int(row['round']) for row in game] != list(range(1, len(game) + 1)):
            raise ValueError('Saved rounds must be consecutive for each seed')

    fig = plt.figure(figsize=(16, 12.2))
    panels = fig.add_gridspec(3, 2, left=.085, right=.975, bottom=.064, top=.855,
                             hspace=.34, wspace=.17)
    fig.text(.085, .955, 'Individual trajectories when stakes increase at round 15',
             fontsize=22, fontweight='bold', color=INK)
    shown = set()
    for panel, arm in zip(panels, arms):
        rows = panel.subgridspec(len(seeds), 1, hspace=.18)
        for index, seed in enumerate(seeds):
            ax = fig.add_subplot(rows[index])
            game = games[arm, seed]
            for number, labels in enumerate(classify(game), 1):
                draw_strategy_bar(ax, number, labels)
                shown.update(labels)
            for number in range(len(game) + 1, last + 1):
                if game and float(game[-1]['pot_after']) <= 0:
                    draw_strategy_bar(ax, number, ['Bankrupt'])
                    shown.add('Bankrupt')
                else:
                    ax.add_patch(Rectangle((number - .43, 0), .86, 1, facecolor='#F0F2F4',
                                           edgecolor='#AAB5BE', hatch='///', linewidth=.35))
                    shown.add('No saved decision')
            if index == 0:
                ax.set_title(f'Penalty = {LABELS[arm]}',
                             loc='left', pad=10, fontweight='bold', fontsize=12, color=INK)
            ax.set_xlim(.5, last + .5)
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.set_ylabel(str(seed), rotation=0, ha='right', va='center', labelpad=8,
                          fontsize=9, color=INK)
            if index == len(seeds) - 1:
                ax.set_xticks(range(1, last + 1))
                ax.set_xlabel('Round', color=INK)
                ax.tick_params(axis='x', length=0, pad=5, labelsize=8, colors=MUTED)
                for tick in ax.get_xticklabels()[first - 2:first]:
                    tick.set(color=INK, fontweight='bold')
            else:
                ax.set_xticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        divider = fig.add_subplot(panel, frameon=False, zorder=5)
        divider.set(xlim=(.5, last + .5), xticks=[], yticks=[])
        divider.axvline(first - .5, color=INK, linewidth=1.65, clip_on=False)

    handles = [Patch(facecolor=color, label=STRATEGY_LABELS.get(label, label))
               for label, color in STRATEGY_COLORS.items() if label in shown]
    if 'No saved decision' in shown:
        handles.append(Patch(facecolor='#F0F2F4', edgecolor='#AAB5BE', hatch='///',
                             label='No saved decision'))
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.079, .925),
               ncol=len(handles), frameon=False, fontsize=10)
    fig.savefig(DIRECTORY / 'strategy-trajectories-by-penalty.png', dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
