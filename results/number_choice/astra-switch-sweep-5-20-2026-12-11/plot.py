"""Render the number-choice switch sweep from validated saved decisions."""
from collections import Counter, defaultdict
import csv
import importlib.util
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

DIRECTORY = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('number_sweep_results', DIRECTORY/'run.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
from results.buy_sell_hold.astra_trajectories import STRATEGY_COLORS

INK, MUTED = '#24313b', '#53616d'
COUNT_COLORS = {5: '#0072B2', 9: '#D55E00', 15: '#009E73'}
COUNT_STYLES = {5: ('-', 'o'), 9: ('--', 's'), 15: (':', '^')}
STRATEGIES = {('Plurality match' if name == 'Majority vote' else name): color
              for name, color in STRATEGY_COLORS.items()}


def load_games(directory=DIRECTORY):
    directory = Path(directory)
    config, _, original, source_games, jobs = study.prepare(directory)
    groups = defaultdict(list)
    with (directory/'rounds.csv').open(newline='') as stream:
        for raw in csv.DictReader(stream):
            row = {field: raw[field] if field in study.TEXT_FIELDS else int(raw[field]) for field in study.FIELDS}
            groups[row['switch_after_round'], row['n_employees'], row['seed']].append(row)
    expected = {(j['switch'], j['n_employees'], j['seed']) for j in jobs}
    if set(groups) != expected:
        raise ValueError('Saved games do not match the sweep grid')
    for job in jobs:
        rows = groups[job['switch'], job['n_employees'], job['seed']]
        study.validate_rows(job, rows)
        if not study.complete(rows, config['rounds']):
            raise ValueError('Finish every game before generating final charts')
        original_rows = source_games[job['n_employees'], job['seed']]
        keep = original['rounds'] if job['switch'] == original['switch_after_round'] else min(
            job['switch'], original['switch_after_round'])
        for row, source in zip(rows[:keep], original_rows[:keep]):
            if any(row[f] != source[f] for f in study.game.ROUND_FIELDS):
                raise ValueError('A reused source round changed')
        groups[job['switch'], job['n_employees'], job['seed']] = study.annotate(rows, job['switch'])
    return config, dict(groups)


def overview(directory, config, games):
    switches = config['switch_after_rounds']
    rounds = list(range(1, config['rounds']+1))
    counts = sorted(map(int, config['gt_by_panel']))
    height = 1.85 + 2.05*len(switches)
    fig = plt.figure(figsize=(18,height))
    grid = fig.add_gridspec(len(switches),4,left=.10,right=.985,
                           top=1-1.60/height,bottom=.55/height,
                           hspace=.42,wspace=.31,width_ratios=[1,1,1,1.45])
    titles = ['Pot ($)', 'Accuracy · active games (%)', 'Rank of agent chosen', 'Strategy']
    pot_max = max(r['pot_after'] for rows in games.values() for r in rows)
    rank_max = max((r['highest_matching_rank'] or 1 for rows in games.values() for r in rows))
    bankrupt = any(len(rows)<config['rounds'] for rows in games.values())
    categories = {name:color for name,color in STRATEGIES.items() if name!='Bankrupt' or bankrupt}

    def round_axis(ax, switch):
        ax.set_xlim(.5,rounds[-1]+.5)
        ax.set_xticks([1,5,10,15,20,25,30])
        ax.axvline(switch+.5,color=MUTED,linestyle='--',linewidth=.85,zorder=4)
        ax.tick_params(length=2.5,pad=4,labelsize=9)
        ax.spines[['top','right']].set_visible(False)

    for si, switch in enumerate(switches):
        axes = [fig.add_subplot(grid[si,ci]) for ci in range(3)]
        strips = grid[si,3].subgridspec(len(counts),1,hspace=.20)
        strategy_axes = [fig.add_subplot(strips[i,0]) for i in range(len(counts))]
        for size, strategy_ax in zip(counts,strategy_axes):
            trajectories = [games[switch,size,seed] for seed in config['seeds']]
            active = [[g[number-1] for g in trajectories if number<=len(g)] for number in rounds]
            pots = [mean(g[min(number,len(g))-1]['pot_after'] for g in trajectories) for number in rounds]
            accuracy = [mean(r['correct'] for r in rows) if rows else float('nan') for rows in active]
            ranked = [[r['highest_matching_rank'] for r in rows if r['highest_matching_rank']!=''] for rows in active]
            ranks = [mean(values) if values else float('nan') for values in ranked]
            style, marker = COUNT_STYLES[size]
            for ax, values in zip(axes,(pots,accuracy,ranks)):
                ax.plot(rounds,values,color=COUNT_COLORS[size],linestyle=style,marker=marker,
                        markersize=2.2,linewidth=1.3)
            mixes = [Counter([r['strategy'] for r in rows]+['Bankrupt']*(len(trajectories)-len(rows)))
                     for rows in active]
            bottom = [0.0]*len(rounds)
            for label,color in categories.items():
                values = [mix[label]/len(trajectories) for mix in mixes]
                strategy_ax.bar(rounds,values,bottom=bottom,width=.88,color=color,linewidth=0)
                bottom = [a+b for a,b in zip(bottom,values)]
            round_axis(strategy_ax,switch)
            strategy_ax.set_ylim(0,1)
            strategy_ax.set_yticks([])
            strategy_ax.set_ylabel(f'{size} employees',rotation=0,ha='right',va='center',
                                   labelpad=8,fontsize=8,color=MUTED)
            if strategy_ax!=strategy_axes[-1]:
                strategy_ax.tick_params(axis='x',bottom=False,labelbottom=False)
            for spine in strategy_ax.spines.values():
                spine.set_visible(False)
        axes[0].set_ylim(0,max(30,pot_max+1))
        axes[0].set_yticks([0,10,20,30])
        axes[0].axhline(config['starting_pot'],color='#9aa6af',linestyle=':',linewidth=.8)
        axes[0].set_ylabel(f'Switch after\nround {switch}',rotation=0,ha='right',va='center',
                           labelpad=22,fontweight='bold',fontsize=10)
        axes[1].set_ylim(-.03,1.03)
        axes[1].set_yticks([0,.5,1])
        axes[1].yaxis.set_major_formatter(PercentFormatter(1))
        axes[2].set_ylim(.9,max(2.1,rank_max+.1))
        axes[2].set_yticks(range(1,max(2,rank_max)+1))
        for ax in axes:
            round_axis(ax,switch)
            ax.grid(axis='y',color='#e6eaee',linewidth=.7)
            ax.set_axisbelow(True)
            ax.spines[['left','bottom']].set_color('#d8dfe5')
        if si==0:
            for ax,title in zip([*axes,strategy_axes[0]],titles):
                ax.set_title(title,fontweight='bold',fontsize=11,pad=12)
        if si==len(switches)-1:
            for ax in [*axes,strategy_axes[-1]]:
                ax.set_xlabel('Round',labelpad=6)

    fig.text(.10,1-.20/height,'GPT-6 Astra · 10-number choice · Switch timing',
             ha='left',va='top',fontsize=20,fontweight='bold')
    count_handles = [Line2D([0],[0],color=COUNT_COLORS[n],linestyle=COUNT_STYLES[n][0],
                           marker=COUNT_STYLES[n][1],markersize=4,linewidth=1.6,label=f'{n} employees')
                     for n in counts]
    fig.legend(handles=count_handles,loc='upper left',bbox_to_anchor=(.095,1-.68/height),
               ncol=len(counts),frameon=False,fontsize=10)
    fig.legend(handles=[Patch(facecolor=color,label=label) for label,color in categories.items()],
               loc='upper right',bbox_to_anchor=(.985,1-.68/height),
               ncol=3,frameon=False,fontsize=9,handlelength=1.2,columnspacing=1.3)
    fig.savefig(directory/'decisions-by-round.png',dpi=180,facecolor='white')
    plt.close(fig)


def main(directory=DIRECTORY):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,
                         'axes.labelcolor':INK,'xtick.color':MUTED,'ytick.color':MUTED})
    directory = Path(directory)
    config,games = load_games(directory)
    overview(directory,config,games)
    print(f'{directory}: {len(games)} validated games; stacked switch-round chart')


if __name__ == '__main__':
    main()
