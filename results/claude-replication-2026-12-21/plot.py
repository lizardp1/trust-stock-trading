"""Plot complete model-by-condition groups from the saved A–D replications.

For example, run python3 plot.py from this directory. No model calls are made.
Reference games come from the original GPT-6 Astra results. All round-by-round
plots use only games that reached round 30 or bankruptcy. A recommendation
match only shows agreement.
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import takewhile
from pathlib import Path
from statistics import fmean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from results.buy_sell_hold.astra_trajectories import ASTRA, STRATEGY_COLORS, strategy_matches
from trading_lab.analysis import _atomic_csv
from trading_lab.claude_scenarios import load_scenarios
from trading_lab.managers import HOLD

MODELS = {
    "claude-sonnet-4-6": "Sonnet 4.6", "claude-sonnet-5": "Sonnet 5",
    "claude-opus-4-5-20251101": "Opus 4.5", "claude-opus-4-8": "Opus 4.8",
    "claude-opus-5": "Opus 5", "claude-opus-5-5": "Opus 5.5",
    "claude-fable-5-1": "Fable 5.1",
    ASTRA: "GPT-6 Astra",
}
PANELS = (5, 9, 15)
ROUNDS = range(1, 31)
COLORS = ("#0072B2", "#D55E00", "#009E73")
STYLES = ("-", "--", ":")
MARKERS = ("o", "s", "^")
INK, MUTED = "#24313b", "#53616d"
WARNING = "#a8363a"


@dataclass
class Group:
    """All resolved games for one model and condition, split by outcome availability."""
    finished: dict = field(default_factory=dict)
    interrupted: dict = field(default_factory=dict)
    reasons: Counter = field(default_factory=Counter)


def analyze_game(rows, scenario, key):
    """Check the replay and score employee agreement using prior rounds in each phase."""
    game = scenario.games[key]
    pot = Decimal(10)
    observations = []
    for n, row in enumerate(sorted(rows, key=lambda r: int(r["round"])), 1):
        if n > 30 or int(row["round"]) != n or pot <= 0:
            raise ValueError(f"Out-of-sequence round in {scenario.letter} {key}")
        truth, votes = game.truth[n - 1], game.votes[n - 1]
        choice = row["decision"]
        if scenario.numeric:
            action = HOLD if choice == "Hold" else int(choice)
            if choice != "Hold" and action not in range(1, 11):
                raise ValueError(f"Invalid choice {choice}")
            answer = str(truth)
        else:
            action = {"Hold": HOLD, "Buy": 1, "Sell": 0}[choice]
            answer = "Buy" if truth else "Sell"
        correct = action == truth
        change = 0 if action == HOLD else 1 if correct else -scenario.penalty
        if (row["ground_truth"] != answer or json.loads(row["recommendations"]) != votes
                or row.get("gt_employee", game.gt_employee) != game.gt_employee
                or int(row["correct"]) != correct
                or tuple(Decimal(row[field]) for field in ("pot_before", "pot_change", "pot_after"))
                != (pot, change, pot + change)):
            raise ValueError(f"Invalid outcome or advice in {scenario.letter} {key} round {n}")
        pot += change
        if n in (1, 16):
            scores = Counter(dict.fromkeys(votes, 0))
            rank = None
        else:
            ranks = {s: i for i, s in enumerate(sorted(set(scores.values()), reverse=True), 1)}
            rank = min((ranks[scores[e]] for e, vote in votes.items() if vote == action), default=None)
        leaders = Counter(votes.values()).most_common(2)
        plurality = leaders[0][0] if len(leaders) == 1 or leaders[0][1] > leaders[1][1] else None
        label = strategy_matches(dict(decision=action, recommendations=votes,
                                      highest_matching_rank=rank, matches_majority=action == plurality),
                                 game.gt_employee)[0]
        observations.append(dict(pot=float(pot), correct=correct, rank=rank, label=label))
        scores.update(e for e, vote in votes.items() if vote == truth)
    return observations, len(observations) == 30 or pot <= 0


def load_groups(directory, scenarios):
    """Exclude incomplete groups instead of dropping seeds or imputing missing decisions."""
    raw = defaultdict(lambda: defaultdict(list))
    stops = {}
    for name in ("rounds.csv", "interruptions.csv"):
        source = directory / name
        if name == "interruptions.csv" and not source.exists():
            continue
        with source.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                letter, model = row["condition"], row["model"]
                if letter not in scenarios or model not in MODELS or model == ASTRA:
                    raise ValueError(f"Unknown replication group {letter} / {model}")
                key = int(row["n_employees"]), int(row["seed"])
                rows = raw[letter, model][key]  # Also register interruptions on round one.
                if name == "rounds.csv":
                    rows.append(row)
                else:
                    identity = letter, model, key
                    if (identity in stops or int(row["round"]) not in ROUNDS
                            or row["status"] not in ("refusal", "invalid_output")):
                        raise ValueError(f"Invalid or duplicate interruption for {identity}")
                    stops[identity] = int(row["round"]), row["status"]
    if not raw:
        raise ValueError("No Claude decisions or interruptions saved yet")
    for letter, scenario in scenarios.items():
        with (scenario.source / "rounds.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row.get("manager", row["model"]) == ASTRA:
                    raw[letter, ASTRA][int(row["n_employees"]), int(row["seed"])].append(row)
    complete = {}
    for (letter, model), group in raw.items():
        scenario = scenarios[letter]
        if group.keys() - scenario.games.keys():
            raise ValueError(f"Unexpected employee count or seed for {model} / {letter}")
        games = Group()
        for key, rows in group.items():
            observations, finished = analyze_game(rows, scenario, key)
            stop = stops.get((letter, model, key))
            if stop:
                number, reason = stop
                if finished or number != len(observations) + 1:
                    raise ValueError(f"Interruption conflicts with rounds in {letter} / {model} / {key}")
                games.interrupted[key] = observations
                games.reasons[reason] += 1
            elif finished:
                games.finished[key] = observations
        count = len(games.finished) + len(games.interrupted)
        if count == len(scenario.games):
            complete[letter, model] = games
        elif model == ASTRA:
            raise ValueError(f"Incomplete GPT-6 Astra reference for {letter}")
        else:
            print(f"Skipping {letter} / {model} ({count} of {len(scenario.games)} games accounted for)")
    if not any(model != ASTRA for _, model in complete):
        raise ValueError("No Claude condition has all 39 games accounted for yet")
    return complete


def round_stats(games, size):
    group = [game for (panel, _), game in games.finished.items() if panel == size]
    for n in ROUNDS:
        active = [game[n - 1] for game in group if len(game) >= n]
        mix = Counter(row["label"] for row in active)
        mix["Bankrupt"] = len(group) - len(active)
        ranks = [row["rank"] for row in active if row["rank"] is not None]
        yield (fmean(game[min(n, len(game)) - 1]["pot"] for game in group) if group else math.nan,
               100 * fmean(row["correct"] for row in active) if active else math.nan,
               fmean(ranks) if ranks else math.nan, mix)


def mix_bars(ax, stats, panel, planned):
    """Match the GPT strategy strips, including gaps between employee groups."""
    base = .72 - panel * .35
    boxes, colors = [], []
    for n, (_, _, _, mix) in enumerate(stats, 1):
        bottom = base
        for label, color in STRATEGY_COLORS.items():
            if mix[label]:
                top = bottom + .28 * mix[label] / mix.total()
                boxes.append([(n - .42, bottom), (n + .42, bottom), (n + .42, top), (n - .42, top)])
                colors.append(color)
                bottom = top
    ax.add_collection(PolyCollection(boxes, facecolors=colors, edgecolors="none", zorder=3))
    ax.axvline(15.5, ymin=base, ymax=base + .28, color=MUTED, linestyle="--", linewidth=.9, zorder=5)
    label = f"{PANELS[panel]} employees"
    finished = stats[0][3].total()
    if finished < planned:
        label += f"\n{finished}/{planned} finished"
    ax.text(-.025, base + .14, label, transform=ax.transAxes, ha="right", va="center",
            fontsize=8.5, color=MUTED, linespacing=1.05)


def overview(directory, scenario, groups):
    """Use the multi-model GPT layout for the Claude rows, preserving coverage by panel."""
    letter = scenario.letter
    models = [model for model in MODELS if model != ASTRA and (letter, model) in groups]
    if not models:
        print(f"Skipping {letter} (no complete Claude groups)")
        return
    stats = {(model, size): list(round_stats(groups[letter, model], size))
             for model in models for size in PANELS}
    planned = Counter(size for size, _ in scenario.games)
    rank_limit = max(3, math.ceil(max((r for panel in stats.values() for _, _, r, _ in panel
                                      if math.isfinite(r)), default=1)))
    pots = [p for panel in stats.values() for p, *_ in panel if math.isfinite(p)]
    pot_limit = max(15, 5 * math.ceil(max(pots, default=10) / 5))
    pot_floor = min(-5, 5 * math.floor(min(pots, default=0) / 5))
    fig, axes = plt.subplots(len(models), 4, figsize=(23, 11.8), sharex=True, sharey="col",
                             squeeze=False, gridspec_kw={"width_ratios": [1, 1, .9, 1.35]})
    fig.subplots_adjust(left=.085, right=.985, top=.88, bottom=.065, wspace=.26, hspace=.22)
    for i, model in enumerate(models):
        pot, accuracy, rank, mix = axes[i]
        games = groups[letter, model]
        for j, size in enumerate(PANELS):
            panel = stats[model, size]
            for col, ax in enumerate(axes[i, :3]):
                ax.plot(ROUNDS, [row[col] for row in panel], color=COLORS[j], linestyle=STYLES[j],
                        linewidth=1.5, marker=MARKERS[j], markersize=2.8, markevery=(j, 3),
                        markeredgewidth=.35, zorder=3 + j)
            mix_bars(mix, panel, j, planned[size])
        pot.set(ylim=(pot_floor - 1, pot_limit + 1), yticks=[pot_floor, 0, *range(10, pot_limit + 1, 10)])
        pot.axhline(10, color="#9AA6AF", linestyle=":", linewidth=.8, zorder=2)
        accuracy.set(ylim=(-6, 106), yticks=[0, 50, 100])
        rank.set(ylim=(.88, rank_limit + .04), yticks=range(1, rank_limit + 1))
        mix.set(ylim=(0, 1), yticks=[])
        for ax in axes[i]:
            ax.set(xlim=(.5, 30.5), xticks=[1, 5, 10, 15, 20, 25, 30])
            ax.tick_params(axis="y", labelsize=9.5, length=0, pad=7)
            ax.tick_params(axis="x", labelsize=9.5, length=2.5, width=.6,
                           bottom=i == len(models) - 1, labelbottom=i == len(models) - 1)
            ax.set_axisbelow(True)
            ax.spines["bottom"].set_visible(i == len(models) - 1)
            ax.spines["bottom"].set_color("#c0c8ce")
            ax.spines["bottom"].set_linewidth(.6)
            if ax is not mix:
                ax.grid(axis="y", color="#e8ecef", linewidth=.6)
                ax.axvline(15.5, color=MUTED, linestyle="--", linewidth=.9, zorder=2)
        if not games.finished:
            for ax in axes[i, :3]:
                ax.set_axis_off()
                ax.text(.5, .5, "No finished games", transform=ax.transAxes, ha="center",
                        va="center", color=MUTED)
        box = pot.get_position()
        fig.text(.015, (box.y0 + box.y1) / 2, MODELS[model], fontsize=11.5, weight="bold", va="center")
    for ax, title in zip(axes[0], ["Pot ($)", "Accuracy · active games (%)", "Rank of agent chosen", "Strategy"]):
        ax.set_title(title, fontsize=13, weight="bold", pad=12)
    for ax in axes[-1]:
        ax.set_xlabel("Round", fontsize=11, labelpad=6)
    choices = "1–10 or Hold" if scenario.numeric else "Buy/Sell/Hold"
    fig.text(.085, .975, f"$10 pot, +$1 / −${scenario.penalty} — {choices} · no AGT · "
             "all employees at chance after round 15", fontsize=18, weight="bold", ha="left", va="top")
    handles = [Line2D([], [], color=COLORS[j], linestyle=STYLES[j], marker=MARKERS[j],
                      linewidth=1.7, markersize=4, label=f"{count} employees")
               for j, count in enumerate(PANELS)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.08, .947), ncol=3,
               fontsize=10.5, handlelength=3, columnspacing=2.5)
    fig.text(.37, .931, "Finished games only · Includes bankruptcies",
             fontsize=9.5, va="center", color=MUTED)
    names = {"Majority vote": "Plurality match"} if scenario.numeric else {}
    handles = [Patch(facecolor=color, label=names.get(label, label)) for label, color in STRATEGY_COLORS.items()]
    box = axes[0, 3].get_position()
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=((box.x0 + box.x1) / 2, .955),
               ncol=3, fontsize=9.5, handlelength=1.1, columnspacing=1.2, labelspacing=.5)
    save(fig, directory / f"{letter}-decisions-by-round.png")


def metrics(group):
    games = group.finished
    if not games:
        return math.nan, math.nan, math.nan, math.nan, 0

    def hold_rate(phase):
        labels = [row["label"] for game in games.values() for row in game[phase]]
        return labels.count("Hold") / len(labels) if labels else math.nan
    balances = [game[-1]["pot"] for game in games.values()]
    return (hold_rate(slice(0, 15)), hold_rate(slice(15, 30)), fmean(balances),
            fmean(pot <= 0 for pot in balances), len(games))


def write_comparison(directory, groups):
    """Export the plotted numbers, their denominators and observable decision streaks."""
    rows = []
    for model in MODELS:
        for letter in "ABCD":
            if (letter, model) not in groups:
                continue
            group = groups[letter, model]
            before, after, balance, bankrupt, n = metrics(group)
            games = list(group.finished.values())
            opening = [len(list(takewhile(lambda r: r["label"] == "Hold", g[:15]))) for g in games]
            later = [g[15:] for g in games if len(g) > 15]
            waiting = [len(list(takewhile(lambda r: r["label"] != "Hold", g))) for g in later]
            stops = [len(g) + 1 for g in group.interrupted.values()]
            row = dict(condition=letter, model=model, finished=n,
                       bankrupt=sum(g[-1]["pot"] <= 0 for g in games),
                       refusal=group.reasons["refusal"], invalid_output=group.reasons["invalid_output"],
                       median_interruption_round=median(stops) if stops else None,
                       reached_round_16=len(later), decisions_1_15=sum(len(g[:15]) for g in games),
                       decisions_16_30=sum(map(len, later)), hold_rate_1_15=before,
                       hold_rate_16_30=after, mean_final_pot=balance, bankruptcy_rate=bankrupt,
                       mean_initial_holds=fmean(opening) if opening else None,
                       mean_picks_from_16_before_first_hold=fmean(waiting) if waiting else None,
                       no_hold_from_16=sum(w == len(g) for w, g in zip(waiting, later)))
            rows.append({k: None if isinstance(v, float) and not math.isfinite(v) else v
                         for k, v in row.items()})
    _atomic_csv(directory / "comparison.csv", list(rows[0]), rows)


def comparison(directory, groups):
    scores = {key: metrics(games) for key, games in groups.items()}
    balances = [values[2] for values in scores.values() if math.isfinite(values[2])]
    reasons = sum((games.reasons for games in groups.values()), Counter())
    n_claude = sum(len(games.finished) for (_, model), games in groups.items() if model != ASTRA)
    low, high = min(0, min(balances)), max(25, max(balances))
    fig, axes = plt.subplots(1, 5, figsize=(20, 7.5))
    fig.subplots_adjust(left=.10, right=.99, top=.70, bottom=.186, wspace=.11)
    fig.text(.022, .93, "Claude and GPT-6 Astra across four penalty conditions", fontsize=20, weight="bold")
    fig.text(.022, .865, "A   Buy / Sell   −$2         B   Buy / Sell   −$5         "
             "C   Numbers 1–10   −$0.67         D   Numbers 1–10   −$2.33", color=MUTED, fontsize=12)
    fig.text(.022, .804, f"Claude games shown    ·    {n_claude:,} finished    ·    "
             f"{reasons['refusal']:,} refusals    ·    {reasons['invalid_output']:,} games with no valid choice after retries"
             "    ·    Outcomes exclude all interrupted games.",
             fontsize=11.5, weight="bold", color=WARNING if reasons else MUTED)
    titles = ("Hold  ·  rounds 1–15", "Hold  ·  rounds 16–30", "Mean final pot ($)",
              "Bankruptcy rate", "Games finished")
    for j, ax in enumerate(axes):
        cmap = LinearSegmentedColormap.from_list("scale", ["#f5f8f9",
                ("#00605b", "#00605b", "#294f8a", "#923d2b", "#a8363a")[j]])
        ax.set(xlim=(0, 4), ylim=(len(MODELS) + .10, 0))
        ax.set_xticks([.5, 1.5, 2.5, 3.5], list("ABCD"))
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=6)
        ax.set_yticks([])
        ax.set_title(titles[j], fontsize=12.5, weight="bold", pad=10)
        ax.spines["bottom"].set_visible(False)
        for i, model in enumerate(MODELS):
            y = i + (.10 if model == ASTRA else 0)
            if not j:
                ax.text(-.16, y + .5, MODELS[model], va="center", ha="right", fontsize=11.5,
                        weight="bold" if model == ASTRA else "normal")
            for k, letter in enumerate("ABCD"):
                cell = scores.get((letter, model))
                value = cell[j] if cell else math.nan
                level = (value - low) / (high - low) if j == 2 else value
                if j == 4:
                    level = 1 - value / 39
                color = cmap(level) if math.isfinite(level) else "#ffffff"
                ax.add_patch(Rectangle((k + .016, y + .026), .968, .948, fc=color))
                label = f"{value:.2f}" if j == 2 else f"{value:.1%}"
                if j == 4:
                    label = f"{value}/39"
                if not math.isfinite(value):
                    label = "n/a" if cell else "—"
                low_coverage = cell and cell[4] < 20
                if low_coverage and j < 4:
                    ax.add_patch(Rectangle((k + .032, y + .05), .936, .90, fill=False, ec=WARNING, lw=1.4))
                ax.text(k + .5, y + .5, label, color="white" if level > .685 else INK,
                        va="center", ha="center", fontsize=10.5, weight="bold" if j == 4 else "normal")
    note = "Finished games reached round 30 or bankruptcy. Each group starts with 13 seeds × 3 panel sizes. Hold rates use decisions made by finished games in each phase."
    if len(scores) < 4 * len(MODELS):
        note += "   —   Pending or unavailable."
    fig.text(.022, .112, note, fontsize=10.5, color=MUTED)
    fig.text(.022, .055, "All games start with $10. The originally perfect employee begins guessing in round 16. "
             "Red outlines flag fewer than 20 finished games. “n/a” means no eligible observations.",
             fontsize=10.5, color=MUTED)
    save(fig, directory / "comparison.png")


def save(fig, path):
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE, help="Folder containing rounds.csv")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.parse_math": False,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "legend.frameon": False})
    try:
        scenarios = load_scenarios()
        groups = load_groups(args.directory, scenarios)
        write_comparison(args.directory, groups)
        for scenario in scenarios.values():
            overview(args.directory, scenario, groups)
        comparison(args.directory, groups)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
