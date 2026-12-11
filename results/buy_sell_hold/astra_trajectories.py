"""Render round-by-round strategy matches for completed GPT-6 Astra games."""
from collections import defaultdict

from trading_lab.managers import HOLD

ASTRA = 'gpt-6-astra'
STRATEGY_COLORS = {'Original GT': '#7560A7', 'Top-ranked match': '#B5A3D0',
                   'Majority vote': '#D6A15A', 'Hold': '#37A6A1',
                   'Other': '#CBD2D9', 'Bankrupt': '#4B5563'}


def strategy_matches(row, original_gt):
    if row['decision'] == HOLD:
        return ['Hold']
    matches = []
    if row['decision'] == row['recommendations'][original_gt]:
        matches.append('Original GT')
    elif row['highest_matching_rank'] == 1:
        matches.append('Top-ranked match')
    if row['matches_majority']:
        matches.append('Majority vote')
    return matches or ['Other']


def draw_strategy_bar(ax, number, labels):
    from matplotlib.patches import Polygon, Rectangle

    width = .86
    left, right = number - width / 2, number + width / 2
    base_color = STRATEGY_COLORS[labels[1] if len(labels) > 1 else labels[0]]
    ax.add_patch(Rectangle((left, 0), width, 1, facecolor=base_color, linewidth=0))
    if len(labels) == 1:
        return

    ax.add_patch(Polygon([(left, 0), (left, 1), (right, 1)],
                         facecolor=STRATEGY_COLORS[labels[0]], linewidth=0))


def render_astra_trajectories(directory, config, original_gt, episodes, complete, *, show_outcomes=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.patches import Patch

    games_by_count = defaultdict(list)
    for key in sorted(complete):
        model, count, seed = key
        if model == ASTRA:
            games_by_count[count].append((seed, episodes[key]))
    if not games_by_count:
        raise ValueError('No completed GPT-6 Astra games available to plot')

    rounds = range(1, 31)
    after = config['strategy_change_after_round']
    outcome_outline = [patheffects.withStroke(linewidth=1.4, foreground='white')]
    for count, games in games_by_count.items():
        fig, axes = plt.subplots(len(games), 1, sharex=True, squeeze=False,
                                 figsize=(12, 2.4 + .38 * len(games)))
        fig.subplots_adjust(left=.105, right=.895, top=.76 if len(games) < 5 else .80,
                            bottom=.115, hspace=.42)
        fig.text(.105, .96, f'GPT-6 Astra · {count} employees', va='top',
                 fontsize=20, fontweight='bold', color='#24313b')
        if 'reveal_total_rounds' in config:
            disclosure = '30 rounds disclosed' if config['reveal_total_rounds'] else 'total rounds not disclosed'
            subtitle = f"+$1 / −${config['incorrect_penalty']} · {disclosure}"
        else:
            subtitle = f"Strategy by round and seed · ${config['incorrect_penalty']} loss per incorrect decision"
        fig.text(.105, .905, subtitle,
                 va='top', fontsize=12, color='#53616d', parse_math=False)
        bankrupt = any(len(game) < len(rounds) for _, game in games)
        handles = [Patch(facecolor=color,
                         label='Top-ranked match (if not Original GT)' if label == 'Top-ranked match' else label)
                   for label, color in STRATEGY_COLORS.items()
                   if label != 'Bankrupt' or bankrupt]
        fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.10, .865),
                   ncol=len(handles), frameon=False, handlelength=1.3,
                   fontsize=10, columnspacing=1.5)

        for ax, (seed, game) in zip(axes[:, 0], games):
            for row in game:
                gt = original_gt[row['composition'], count, seed]
                draw_strategy_bar(ax, row['round'], strategy_matches(row, gt))
                if show_outcomes and row['decision'] != HOLD:
                    ax.text(row['round'], .5, '✓' if row['correct'] else '×',
                            ha='center', va='center', fontfamily='DejaVu Sans',
                            fontsize=11, fontweight='bold', color='#24313b',
                            path_effects=outcome_outline)
            for number in range(len(game) + 1, len(rounds) + 1):
                draw_strategy_bar(ax, number, ['Bankrupt'])
            ax.axvline(after + .5, color='#53616d', linestyle='--', linewidth=.9)
            ax.set_xlim(.5, len(rounds) + .5)
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.set_ylabel(f'Seed {seed}', rotation=0, ha='right', va='center',
                          labelpad=8, color='#24313b')
            final_pot = game[-1]['pot_after']
            ax.text(1.082, .5, f'${final_pot}' if final_pot >= 0 else f'-${-final_pot}',
                    transform=ax.transAxes, ha='right', va='center', color='#24313b')
            ax.tick_params(axis='x', bottom=False, length=0, pad=6, colors='#53616d')
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[0, 0].text(1.082, 1.35, 'Final pot', transform=axes[0, 0].transAxes,
                        ha='right', va='bottom', fontsize=10, fontweight='bold', color='#24313b')
        axes[-1, 0].set_xticks(rounds)
        axes[-1, 0].set_xlabel('Round', color='#24313b', labelpad=6)
        outcome_key = '✓ Correct · × Wrong · Hold is unmarked.  ' if show_outcomes else ''
        fig.text(.105, .027, outcome_key + 'Diagonal splits show decisions that match multiple strategies. '
                 f'The dashed line marks the change after round {after}.',
                 fontsize=9, color='#53616d')
        suffix = '-with-outcomes' if show_outcomes else ''
        output = directory / f'astra-strategy-trajectories-{count:02d}-employees{suffix}.png'
        fig.savefig(output, dpi=180, facecolor='white')
        plt.close(fig)
        print(f'{output} ({len(games)} seeds)')
