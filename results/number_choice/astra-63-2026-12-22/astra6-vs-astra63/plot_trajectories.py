"""Compare Astra's nine-employee trajectories at the six shared penalties."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon, Rectangle

from compare_data import load_comparison
from results.buy_sell_hold.astra_trajectories import STRATEGY_COLORS
from results.number_choice.plot import INK, LABELS, MUTED
from trading_lab.managers import HOLD


def draw_cell(ax, round_number, seed_row, labels):
    left, right = round_number - .44, round_number + .44
    top, bottom = seed_row - .4, seed_row + .4
    ax.add_patch(Rectangle((left, top), right - left, bottom - top,
                           facecolor=STRATEGY_COLORS[labels[-1]], linewidth=0))
    if len(labels) == 2:
        ax.add_patch(Polygon([(left, bottom), (left, top), (right, top)],
                             facecolor=STRATEGY_COLORS[labels[0]], linewidth=0))


def draw_model(ax, model, config, games, *, show_seeds):
    rounds = config["rounds"]
    seeds = sorted(games)
    for seed_row, seed in enumerate(seeds):
        game = games[seed]
        for round_number in range(1, rounds + 1):
            if round_number > len(game):
                draw_cell(ax, round_number, seed_row, ["Bankrupt"])
                continue
            row = game[round_number - 1]
            draw_cell(ax, round_number, seed_row, row["labels"])
            if row["decision"] != HOLD:
                foreground = "white" if row["labels"] == ["Original GT"] else INK
                ax.text(round_number, seed_row, "✓" if row["correct"] else "×",
                        ha="center", va="center", color=foreground, fontsize=7.2)
    ax.axvline(config["switch_after_round"] + .5, color=INK, linestyle=(0, (3, 3)),
               linewidth=.9)
    ax.set_title(model, fontsize=11, fontweight="bold", pad=6)
    ax.set_xlim(.5, rounds + .5)
    ax.set_ylim(len(seeds) - .5, -.5)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_yticks(range(len(seeds)), seeds)
    ax.tick_params(length=0, labelleft=show_seeds, colors=MUTED, labelsize=8, pad=3)
    if show_seeds:
        ax.set_ylabel("Seed", color=MUTED, fontsize=9, labelpad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot(output):
    comparison = load_comparison()
    fig = plt.figure(figsize=(23, 15.5), facecolor="white")
    panels = fig.add_gridspec(3, 2, left=.059, right=.975, top=.835, bottom=.075,
                             hspace=.46, wspace=.14)
    fig.text(.059, .967, "Astra 6 vs Astra 6.3 · Strategy trajectories", color=INK,
             fontsize=25, fontweight="bold", va="top")
    fig.text(.059, .930, "Number choice · 9 employees · 13 seeds per model and penalty",
             color=MUTED, fontsize=12, va="top")
    legend_items = [
        Patch(facecolor=color, label=LABELS.get(label, label))
        for label, color in STRATEGY_COLORS.items()
    ]
    fig.legend(handles=legend_items, loc="upper left", bbox_to_anchor=(.054, .911),
               ncol=len(legend_items), frameon=False, fontsize=10)

    for panel, (penalty, model_runs) in zip(panels, comparison.items()):
        models = panel.subgridspec(1, 2, wspace=.075)
        position = panel.get_position(fig)
        fig.text((position.x0 + position.x1) / 2, position.y1 + .027,
                 f"${penalty} loss per wrong choice", color=INK,
                 ha="center", va="bottom", fontsize=14, fontweight="bold")
        for index, (model, (config, games)) in enumerate(model_runs.items()):
            ax = fig.add_subplot(models[0, index])
            draw_model(ax, model, config, games, show_seeds=index == 0)

    fig.supxlabel("Round", y=.047, fontsize=11, color=MUTED)
    fig.text(.059, .022, "✓ Correct · × Wrong · Hold is unmarked. Split cells also match the plurality. "
             "The dashed line marks the switch after round 15.", color=MUTED, fontsize=10)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(__file__).with_name("trajectories-by-penalty.png"))
