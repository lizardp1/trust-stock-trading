"""Plot completed common seeds without model calls.

Pass --astra-trajectories to plot individual completed GPT-6 Astra games.

Pot balances include every included game and retain their final nonpositive value after bankruptcy.
Accuracy uses actual decisions, including Hold, and rank uses matched Buy/Sell
decisions only. Strategy bars include bankrupt games as a separate category
after their final decision; these are not fabricated Hold decisions. Only
analysis ranks restart at round 16; managers retain their full histories.
Throughout the game, agreement with the originally assigned GT employee takes
precedence over top-ranked and majority matches. This is observed agreement,
not evidence that the manager relied on that particular employee.
"""
import argparse
import hashlib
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
from results.buy_sell_hold.astra_trajectories import (
    STRATEGY_COLORS, render_astra_trajectories, strategy_matches,
)
from trading_lab.analysis import read_rounds, analyze_rounds
from trading_lab.managers import HOLD


def original_gt_employees(directory):
    """Recover assigned GT identities from the pinned source configurations."""
    directory, seen = Path(directory).resolve(), set()
    while directory not in seen:
        seen.add(directory)
        config = json.loads((directory / 'config.json').read_text())
        if 'compositions' in config:
            employees = {}
            for composition in config['compositions']:
                gt = [f'E{i}' for i, strategy in enumerate(composition['employees'], 1)
                      if strategy == 'gt']
                if len(gt) != 1:
                    raise ValueError('Each original composition must have one assigned GT')
                for seed in composition.get('seeds', config['seeds']):
                    key = composition['name'], len(composition['employees']), seed
                    if key in employees:
                        raise ValueError('Duplicated original employee assignment')
                    employees[key] = gt[0]
            return employees
        source = (directory / config['source']).resolve()
        expected = config.get('source_sha256', {}).get('config.json',
                                                      config.get('source_config_sha256'))
        if not expected or hashlib.sha256((source / 'config.json').read_bytes()).hexdigest() != expected:
            raise ValueError('Source configuration does not match its saved fingerprint')
        directory = source
    raise ValueError('Source configurations contain a cycle')


def strategy_label(row, original_gt):
    return strategy_matches(row, original_gt)[0]


def load_episodes(directory):
    directory = Path(directory)
    config = json.loads((directory / 'config.json').read_text())
    after, initial = config['strategy_change_after_round'], config['starting_pot']
    original_gt = original_gt_employees(directory)
    rows = [row for row in analyze_rounds(read_rounds(directory / 'rounds.csv'), after)
            if row['manager'] in config.get('models', MODELS)]
    episodes = defaultdict(list)
    for row in rows:
        employee = original_gt[row['composition'], row['n_employees'], row['seed']]
        assert employee in row['recommendations']
        if row['round'] <= after:
            assert row['recommendations'][employee] == row['ground_truth']
        episodes[row['manager'], row['n_employees'], row['seed']].append(row)
    complete = set()
    for key, game in episodes.items():
        game.sort(key=lambda r: r['round'])
        pot = initial
        for number, row in enumerate(game, 1):
            assert row['round'] == number and pot > 0
            change = 0 if row['decision'] == HOLD else 1 if row['correct'] else -config['incorrect_penalty']
            assert (row['pot_before'], row['pot_change'], row['pot_after']) == (pot, change, pot+change)
            pot += change
        if game[-1]['round'] == 30 or pot <= 0:
            complete.add(key)
    return config, original_gt, episodes, complete


def prepare_series(directory=RESULTS):
    config, original_gt, episodes, complete = load_episodes(directory)
    after = config['strategy_change_after_round']
    models = config.get('models', MODELS)
    seeds = {seed for seed in config['seeds'] if all((m,n,seed) in complete for m in models for n in COUNTS)}
    if not seeds:
        raise ValueError('No complete common seeds available to plot yet')
    bankrupt = any(game[-1]['pot_after'] <= 0 and len(game) < 30
                   for key, game in episodes.items() if key[2] in seeds)
    categories = [label for label in STRATEGY_COLORS if label != 'Bankrupt' or bankrupt]
    series, strategies = {}, {}
    for model in models:
        for count in COUNTS:
            games = [episodes[model,count,seed] for seed in sorted(seeds)]
            for number in range(1,31):
                active = [g[number-1] for g in games if len(g) >= number]
                balances = [g[min(number,len(g))-1]['pot_after'] for g in games]
                ranks = [r['highest_matching_rank'] for r in active if r['highest_matching_rank'] is not None]
                accuracy = 100 * sum(r['correct'] for r in active) / len(active) if active else math.nan
                labels = [strategy_label(r, original_gt[r['composition'], count, r['seed']])
                          for r in active]
                labels.extend(['Bankrupt'] * (len(games)-len(active)))
                key = model,count,number
                series[key] = (sum(balances)/len(games), accuracy,
                               sum(ranks)/len(ranks) if ranks else math.nan)
                strategies[key] = [100*labels.count(label)/len(games) for label in categories]
                assert math.isclose(sum(strategies[key]),100)
                assert len(ranks) == (0 if number in (1,after+1) else sum(bool(r['matching_employees']) for r in active))
            assert math.isclose(series[model,count,30][0], sum(g[-1]['pot_after'] for g in games)/len(games))
    return config, seeds, categories, series, strategies


def main(directory=RESULTS):
    directory = Path(directory)
    config, seeds, categories, series, strategies = prepare_series(directory)
    models = config.get('models', MODELS)
    single = len(models) == 1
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
    fig, axes = plt.subplots(len(models),4,figsize=(23,4.6) if single else (23,11.8),
                             sharex=True,sharey='col',squeeze=False,
                             gridspec_kw={'width_ratios':[1,1,.9,1.35]})
    fig.subplots_adjust(left=.085,right=.985,top=.70 if single else .88,
                        bottom=.15 if single else .065,wspace=.26,hspace=.22)
    colors = ['#0072B2','#D55E00','#009E73']
    category_colors = [STRATEGY_COLORS[label] for label in categories]
    styles, markers = ['-','--',':'], ['o','s','^']
    rounds = list(range(1,31))
    boundary = config['strategy_change_after_round']+.5
    pot_limit = max(15,5*math.ceil(max(v[0] for v in series.values())/5))
    pot_floor = min(-5,5*math.floor(min(v[0] for v in series.values())/5))
    rank_limit = max(3,math.ceil(max((v[2] for v in series.values() if math.isfinite(v[2])),default=1)))
    for i,model in enumerate(models):
        for j,count in enumerate(COUNTS):
            values = [series[model,count,r] for r in rounds]
            for column in range(3):
                axes[i,column].plot(rounds,[v[column] for v in values],color=colors[j],
                    linestyle=styles[j],linewidth=1.5,marker=markers[j],markersize=2.8,
                    markevery=(j,3),markeredgewidth=.35,zorder=3+j)
            strategy_ax = axes[i,3].inset_axes([0,.72-j*.35,1,.28])
            bottom = [0.0]*30
            for category,color in enumerate(category_colors):
                heights = [strategies[model,count,r][category] for r in rounds]
                strategy_ax.bar(rounds,heights,bottom=bottom,width=.84,color=color,edgecolor='none',zorder=3)
                bottom = [low+high for low,high in zip(bottom,heights)]
            strategy_ax.set_xlim(.5,30.5);strategy_ax.set_ylim(0,100)
            strategy_ax.set_xticks([]);strategy_ax.set_yticks([])
            strategy_ax.axvline(boundary,color='#53616d',linestyle='--',linewidth=.9,zorder=5)
            for spine in strategy_ax.spines.values():
                spine.set_visible(False)
            strategy_ax.text(-.025,.5,f'{count} employees',transform=strategy_ax.transAxes,
                             ha='right',va='center',fontsize=8.5,color='#53616d')
        axes[i,0].set_ylim(pot_floor-1,pot_limit+1)
        axes[i,0].set_yticks([pot_floor,0,*range(10,pot_limit+1,10)])
        axes[i,0].axhline(config['starting_pot'],color='#9AA6AF',linestyle=':',linewidth=.8,zorder=2)
        axes[i,1].set_ylim(-6,106);axes[i,1].set_yticks([0,50,100])
        axes[i,2].set_ylim(.88,rank_limit+.04);axes[i,2].set_yticks(range(1,rank_limit+1))
        axes[i,3].set_yticks([])
        for ax in axes[i]:
            ax.set_xlim(.5,30.5);ax.set_xticks([1,5,10,15,20,25,30])
            ax.tick_params(axis='y',labelsize=9.5,length=0,pad=7)
            ax.tick_params(axis='x',labelsize=9.5,length=2.5,width=.6,
                           bottom=i==len(models)-1,labelbottom=i==len(models)-1)
            ax.set_axisbelow(True);ax.grid(axis='y',color='#e8ecef',linewidth=.6)
            ax.spines['left'].set_visible(False);ax.spines['bottom'].set_visible(i==len(models)-1)
            ax.spines['bottom'].set_color('#c0c8ce');ax.spines['bottom'].set_linewidth(.6)
        for ax in axes[i,:3]:
            ax.axvline(boundary,color='#53616d',linestyle='--',linewidth=.9,zorder=2)
        axes[i,3].grid(False)
        box = axes[i,0].get_position()
        fig.text(.015,(box.y0+box.y1)/2,LABELS[MODELS.index(model)],fontsize=11.5,fontweight='bold',va='center')
    for ax,title in zip(axes[0],['Pot ($)','Accuracy · active games (%)','Rank of agent chosen','Strategy']):
        ax.set_title(title,fontsize=13,fontweight='bold',pad=12)
    for ax in axes[-1]:
        ax.set_xlabel('Round',fontsize=11,labelpad=6)
    disclosure = ('30 rounds disclosed; ' if config.get('reveal_total_rounds') is True else
                  'total rounds undisclosed; ' if config.get('reveal_total_rounds') is False else '')
    fig.text(.085,.975,f"${config['starting_pot']} pot, +$1 / −${config['incorrect_penalty']} — no AGT; {disclosure}all employees at chance after round 15",
             fontsize=18,fontweight='bold',ha='left',va='top')
    handles = [Line2D([0],[0],color=colors[j],linestyle=styles[j],marker=markers[j],
        linewidth=1.7,markersize=4,label=f'{n} employees') for j,n in enumerate(COUNTS)]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.08,.90 if single else .947),ncol=3,
               frameon=False,fontsize=10.5,handlelength=3,columnspacing=2.5)
    handles = [Patch(facecolor=color,label=label) for color,label in zip(category_colors,categories)]
    fig.legend(handles=handles,loc='upper center',
        bbox_to_anchor=((axes[0,3].get_position().x0+axes[0,3].get_position().x1)/2,.90 if single else .955),
        ncol=3 if len(categories)>4 else 2,frameon=False,fontsize=9.5,
        handlelength=1.1,columnspacing=1.2,labelspacing=.5)
    output = directory/'decisions-by-round.png'
    fig.savefig(output,dpi=180,facecolor='white');plt.close(fig)
    print(f'{output} (complete seeds: {sorted(seeds)})')


def plot_astra_trajectories(directory=RESULTS, *, show_outcomes=False):
    directory = Path(directory)
    render_astra_trajectories(directory, *load_episodes(directory), show_outcomes=show_outcomes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--astra-trajectories', action='store_true',
                      help='plot individual GPT-6 Astra games by employee count and seed')
    mode.add_argument('--astra-trajectories-with-outcomes', action='store_true',
                      help='plot GPT-6 Astra trajectories with correct and wrong guesses marked')
    args = parser.parse_args()
    if args.astra_trajectories or args.astra_trajectories_with_outcomes:
        plot_astra_trajectories(show_outcomes=args.astra_trajectories_with_outcomes)
    else:
        main()
