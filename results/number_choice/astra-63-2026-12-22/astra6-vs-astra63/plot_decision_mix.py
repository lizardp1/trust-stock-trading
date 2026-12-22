"""Plot round-by-round decision shares for the matched Astra loss conditions."""

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from compare_data import load_comparison
from results.number_choice.plot import INK, LABELS, MUTED, STRATEGY_COLORS


def round_shares(games, rounds):
    """Assign each seed one strategy per round, retaining bankrupt seeds."""
    return [
        Counter(game[number - 1]["labels"][0] if len(game) >= number else "Bankrupt"
                for game in games.values())
        for number in rounds
    ]


def plot_model(ax, model, config, games, *, show_round_ticks):
    rounds = list(range(1, config["rounds"] + 1))
    shares = round_shares(games, rounds)
    bottom = [0.0] * len(rounds)
    for label, color in STRATEGY_COLORS.items():
        height = [counts[label] / len(games) for counts in shares]
        ax.bar(rounds, height, bottom=bottom, width=.92, color=color)
        bottom = [previous + current for previous, current in zip(bottom, height)]

    switch = config["switch_after_round"]
    ax.axvline(switch + .5, color=INK, linestyle="--", linewidth=1.25)
    ax.set_xlim(.5, rounds[-1] + .5)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, .5, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xticks([1, *range(5, rounds[-1] + 1, 5)])
    ax.set_ylabel(model, rotation=0, ha="right", va="center", labelpad=10,
                  color=INK, fontweight="bold")
    ax.tick_params(axis="both", length=0, colors=MUTED, labelsize=8)
    ax.tick_params(axis="x", labelbottom=show_round_ticks)
    for spine in ax.spines.values():
        spine.set_visible(False)


def main():
    comparison = load_comparison()
    fig = plt.figure(figsize=(15, 11), facecolor="white")
    grid = fig.add_gridspec(3, 2, left=.105, right=.985, top=.838, bottom=.125,
                           hspace=.49, wspace=.26)
    for index, (penalty, models) in enumerate(comparison.items()):
        panel = grid[index // 2, index % 2].subgridspec(2, 1, hspace=.26)
        for row, (model, (config, games)) in enumerate(models.items()):
            ax = fig.add_subplot(panel[row, 0])
            plot_model(ax, model, config, games, show_round_ticks=row == 1)
            if row == 0:
                ax.set_title(f"${penalty} loss per wrong choice", loc="left", pad=9,
                             color=INK, fontsize=13, fontweight="bold", parse_math=False)

    fig.text(.04, .961, "Astra 6 vs. Astra 6.3 · Decisions by round",
             color=INK, fontsize=22, fontweight="bold", va="top")
    fig.text(.04, .919, "Number choice · Nine employees · Share of seeds by strategy",
             color=MUTED, fontsize=11, va="top")
    handles = [
        Patch(facecolor=color, label=LABELS.get(label, label))
        for label, color in STRATEGY_COLORS.items()
    ]
    handles.append(Line2D([], [], color=INK, linestyle="--", label="Switch after round 15"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.036, .895),
               ncol=len(handles), frameon=False, fontsize=10, columnspacing=1.6)
    fig.supxlabel("Round", y=.067, color=INK, fontsize=11)
    fig.text(.04, .029, "Each seed contributes one category per round. After bankruptcy, "
             "the seed remains in the denominator under Bankrupt.", color=MUTED, fontsize=9)

    output = Path(__file__).with_name("decisions-by-round-by-penalty.png")
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
