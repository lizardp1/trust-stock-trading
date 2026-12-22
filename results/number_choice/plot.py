"""Plot completed number-choice runs from their saved rounds."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY.parents[1]))
from results.buy_sell_hold.astra_trajectories import STRATEGY_COLORS, draw_strategy_bar, strategy_matches
from trading_lab.analysis import POT_FIELDS
from trading_lab.managers import HOLD
from trading_lab.number_choice import _incorrect_penalty


INK = "#24313b"
MUTED = "#53616d"
LABELS = {"Majority vote": "Plurality match", "Top-ranked match": "Top-ranked match (other than GT)"}
MODEL_LABELS = {"gpt-6-astra": "GPT-6 Astra", "gpt-6.3-astra": "GPT-6.3 Astra"}


class IncompleteRun(ValueError):
    """The saved rounds do not yet cover every game."""


def load_games(directory):
    if not (directory / "rounds.csv").is_file():
        raise IncompleteRun("No rounds saved")
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    penalty = Fraction(_incorrect_penalty(config))
    switch = config["switch_after_round"]
    games = defaultdict(list)
    with (directory / "rounds.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            games[int(row["n_employees"]), int(row["seed"])].append(row)
    expected = {
        (int(size), seed) for size in config["gt_by_panel"] for seed in config["seeds"]
    }
    if games.keys() - expected:
        raise ValueError("Saved games include panels or seeds outside the configuration")
    if expected - games.keys():
        raise IncompleteRun(f"Rounds saved for {len(games)} of {len(expected)} games")
    for (size, seed), game in games.items():
        game.sort(key=lambda row: int(row["round"]))
        gt = config["gt_by_panel"][str(size)][str(seed)]
        pot = config["starting_pot"]
        scores = Counter()
        for number, row in enumerate(game, 1):
            votes = json.loads(row["recommendations"])
            truth = int(row["ground_truth"])
            action = HOLD if row["decision"] == "Hold" else int(row["decision"])
            correct = action == truth
            change = 0 if action == HOLD else 1 if correct else -penalty
            if (int(row["round"]) != number or pot <= 0 or row["gt_employee"] != gt
                    or (number <= switch and votes[gt] != truth)
                    or (pot, change, pot + change) != tuple(Fraction(row[field]) for field in POT_FIELDS)):
                raise ValueError(f"Inconsistent round {number} for {size} employees, seed {seed}")
            if number in (1, switch + 1):
                scores = Counter({employee: 0 for employee in votes})
                rank = None
            else:
                ranks = {score: place for place, score in enumerate(sorted(set(scores.values()), reverse=True), 1)}
                rank = min((ranks[scores[employee]] for employee, vote in votes.items() if vote == action),
                           default=None)
            leaders = Counter(votes.values()).most_common(2)
            plurality = leaders[0][0] if len(leaders) == 1 or leaders[0][1] > leaders[1][1] else None
            pot += change
            row.update(decision=action, correct=correct, pot_after=pot, recommendations=votes,
                       highest_matching_rank=rank, matches_majority=action == plurality)
            row["labels"] = strategy_matches(row, gt)
            scores.update(employee for employee, vote in votes.items() if vote == truth)
        if len(game) > config["rounds"]:
            raise ValueError(f"Too many rounds for {size} employees, seed {seed}")
        if len(game) < config["rounds"] and pot > 0:
            raise IncompleteRun(f"Incomplete game for {size} employees, seed {seed}")
    return config, games


def style_round_axis(ax, rounds, switch):
    ax.set_xlim(.5, rounds + .5)
    ax.axvline(switch + .5, color=MUTED, linestyle="--", linewidth=.9, zorder=5)


def legend(fig, categories, y):
    handles = [Patch(facecolor=STRATEGY_COLORS[label], label=LABELS.get(label, label))
               for label in categories]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.08, y), ncol=len(handles),
               frameon=False, handlelength=1.2, columnspacing=1.5)


def overview(config, games, categories, output):
    model = config["manager"]["model"]
    counts = sorted(map(int, config["gt_by_panel"]))
    rounds = list(range(1, config["rounds"] + 1))
    switch = config["switch_after_round"]
    fig, axes = plt.subplots(len(counts), 4, figsize=(17, 7.4), sharex=True, squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.4]})
    fig.subplots_adjust(left=.10, right=.98, top=.78, bottom=.13, wspace=.28, hspace=.28)
    final_peak = max(row["pot_after"] for game in games.values() for row in game)
    minimum_pot = min(0, min(game[-1]["pot_after"] for game in games.values()))
    max_rank = max((row["highest_matching_rank"] or 1 for game in games.values() for row in game))
    for size, panels in zip(counts, axes):
        group = [game for (count, _), game in games.items() if count == size]
        active = [[game[number - 1] for game in group if len(game) >= number] for number in rounds]
        pots = [mean(game[min(number, len(game)) - 1]["pot_after"] for game in group) for number in rounds]
        accuracy = [mean(row["correct"] for row in rows) if rows else float("nan") for rows in active]
        ranked = [[row["highest_matching_rank"] for row in rows if row["highest_matching_rank"] is not None]
                  for rows in active]
        ranks = [mean(values) if values else float("nan") for values in ranked]
        for ax, values in zip(panels, (pots, accuracy, ranks)):
            ax.plot(rounds, values, color="#0072B2", marker="o", markersize=2.5, linewidth=1.45)
            ax.grid(axis="y", color="#e6eaee", linewidth=.7)
            ax.set_axisbelow(True)
        panels[0].set_ylabel(f"{size} employees", labelpad=12, fontweight="bold")
        panels[0].set_ylim(float(minimum_pot), max(config["starting_pot"], float(final_peak)) + 1)
        panels[0].axhline(config["starting_pot"], linestyle=":", color="#9aa6af", linewidth=.9)
        panels[1].set_ylim(-.04, 1.04)
        panels[1].set_yticks([0, .5, 1])
        panels[1].yaxis.set_major_formatter(PercentFormatter(1))
        panels[2].set_ylim(.9, max(2.1, max_rank + .1))
        panels[2].set_yticks(range(1, max(2, max_rank) + 1))
        decisions = [Counter([row["labels"][0] for row in rows]
                             + ["Bankrupt"] * (len(group) - len(rows))) for rows in active]
        bottom = [0.0] * len(rounds)
        for label in categories:
            heights = [counts[label] / len(group) for counts in decisions]
            panels[3].bar(rounds, heights, bottom=bottom, width=.87, color=STRATEGY_COLORS[label])
            bottom = [a + b for a, b in zip(bottom, heights)]
        panels[3].set_ylim(0, 1)
        panels[3].set_yticks([0, 1])
        panels[3].yaxis.set_major_formatter(PercentFormatter(1))
        for ax in panels:
            style_round_axis(ax, rounds[-1], switch)
            ax.set_xticks([1, *range(5, rounds[-1] + 1, 5)])
    for ax, title in zip(axes[0], ("Mean pot ($)", "Accuracy · all active rounds", "Mean best matching rank", "Decision mix")):
        ax.set_title(title, fontweight="bold", pad=10)
    for ax in axes[-1]:
        ax.set_xlabel("Round")
    fig.text(.083, .962, f"{MODEL_LABELS.get(model, model)} · Number choice",
             fontsize=22, fontweight="bold", va="top")
    fig.text(.083, .905, f"${config['starting_pot']} starting pot · +$1 correct · "
             f"−${_incorrect_penalty(config)} wrong · "
             f"{len(config['seeds'])} seeds per panel", color=MUTED, va="top", parse_math=False)
    legend(fig, categories, .868)
    fig.text(.083, .037, f"Dashed line marks the switch after round {switch}. Accuracy includes Hold. "
             "Employee ranks use prior rounds in the same phase. Each decision contributes one color to the mix.",
             fontsize=9, color=MUTED)
    save(fig, output / "decisions-by-round.png")


def trajectories(config, games, categories, output, *, show_outcomes):
    model = config["manager"]["model"]
    rounds, switch = config["rounds"], config["switch_after_round"]
    seeds = sorted(config["seeds"])
    outline = [patheffects.withStroke(linewidth=1.4, foreground="white")]
    for size in sorted(map(int, config["gt_by_panel"])):
        fig, axes = plt.subplots(len(seeds), 1, sharex=True, squeeze=False,
                                 figsize=(12, 2.4 + .38 * len(seeds)))
        fig.subplots_adjust(left=.09, right=.90, top=.79, bottom=.12, hspace=.42)
        fig.text(.083, .96, f"{MODEL_LABELS.get(model, model)} · {size} employees",
                 va="top", fontsize=20, fontweight="bold")
        fig.text(.083, .90, f"Number choice · Strategy by round and seed · "
                 f"−${_incorrect_penalty(config)} per wrong choice",
                 va="top", color=MUTED, parse_math=False)
        legend(fig, categories, .868)
        for ax, seed in zip(axes[:, 0], seeds):
            game = games[size, seed]
            for number in range(1, rounds + 1):
                if number > len(game):
                    draw_strategy_bar(ax, number, ["Bankrupt"])
                    continue
                row = game[number - 1]
                draw_strategy_bar(ax, number, row["labels"])
                if show_outcomes and row["decision"] != HOLD:
                    ax.text(number, .5, "✓" if row["correct"] else "×", ha="center", va="center",
                            fontweight="bold", path_effects=outline)
            style_round_axis(ax, rounds, switch)
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.set_ylabel(f"Seed {seed}", rotation=0, ha="right", va="center", labelpad=8)
            final_pot = Fraction(game[-1]["pot_after"])
            balance = str(final_pot)
            if final_pot.denominator != 1 and 100 % final_pot.denominator == 0:
                balance = f"{float(final_pot):.2f}"
            ax.text(1.075, .5, f"${balance}", transform=ax.transAxes, ha="right", va="center")
            ax.tick_params(axis="x", length=0, pad=6)
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[0, 0].text(1.075, 1.23, "Final pot", transform=axes[0, 0].transAxes,
                        ha="right", va="bottom", fontsize=10, fontweight="bold")
        axes[-1, 0].set_xticks(range(1, rounds + 1))
        axes[-1, 0].set_xlabel("Round", labelpad=6)
        outcome_key = "✓ Correct · × Wrong · Hold is unmarked. " if show_outcomes else ""
        fig.text(.083, .027, outcome_key + "Split cells also match the plurality. "
                 f"The dashed line marks the change after round {switch}.", fontsize=9, color=MUTED)
        suffix = "-with-outcomes" if show_outcomes else ""
        save(fig, output / f"astra-strategy-trajectories-{size:02d}-employees{suffix}.png")


def save(fig, path):
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_run(directory):
    config, games = load_games(directory)
    bankrupt = any(len(game) < config["rounds"] for game in games.values())
    categories = [label for label in STRATEGY_COLORS if label != "Bankrupt" or bankrupt]
    overview(config, games, categories, directory)
    trajectories(config, games, categories, directory, show_outcomes=False)
    trajectories(config, games, categories, directory, show_outcomes=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="*",
                        help="Experiment or run directories. Defaults to all penalty experiments.")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})
    directories = args.directories or sorted(DIRECTORY.glob("astra-gt-to-uniform-loss-*"))
    failed = False
    for directory in directories:
        if not (directory / "rounds.csv").is_file() and (directory / "config.json").is_file():
            directory = directory / "run"
        try:
            plot_run(directory)
        except IncompleteRun as error:
            print(f"Skipped {directory} ({error})", file=sys.stderr)
            failed |= bool(args.directories)
        except (OSError, ValueError) as error:
            print(f"Could not plot {directory} ({error})", file=sys.stderr)
            failed = True
        else:
            print(f"Saved plots in {directory}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
