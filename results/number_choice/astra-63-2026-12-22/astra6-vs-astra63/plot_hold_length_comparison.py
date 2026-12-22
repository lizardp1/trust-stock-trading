"""Compare nine-employee Hold lengths for Astra 6 and Astra 6.3."""

import math
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from compare_data import load_comparison
from results.number_choice.plot_hold_lengths import guessing_rounds, hold_lengths


OUTPUT = Path(__file__).resolve().parent
MODEL_STYLES = {"Astra 6": ("#0072B2", "o", .975), "Astra 6.3": ("#D55E00", "s", 1.025)}
INK = "#24313b"
MUTED = "#53616d"


def summarize(comparison):
    summaries = {model: [] for model in next(iter(comparison.values()))}
    for loss, models in comparison.items():
        for model, (config, games) in models.items():
            switch = config["switch_after_round"]
            opening, waiting, switch_pots = [], [], []
            ended_in_bankruptcy = False
            for game in games.values():
                initial, after_switch = hold_lengths(game, switch)
                opening.append(initial)
                if len(game) <= switch:
                    continue
                waiting.append(after_switch)
                switch_pots.append(game[switch - 1]["pot_after"])
                ended_in_bankruptcy |= (game[-1]["pot_after"] <= 0
                                        and after_switch == len(game) - switch)
            if not waiting:
                raise ValueError(f"No post-switch games for {model} at ${loss}")
            penalty = Fraction(loss)
            phase_data = ((opening, Fraction(config["starting_pot"])), (waiting, mean(switch_pots)))
            for phase, (lengths, pot) in enumerate(phase_data):
                summaries[model].append({
                    "phase": phase,
                    "loss": float(penalty),
                    "guessing_rounds": guessing_rounds(pot, penalty),
                    "mean": mean(lengths),
                    "sd": stdev(lengths) if len(lengths) > 1 else 0,
                    "bankruptcy": phase == 1 and ended_in_bankruptcy,
                })
    return summaries


def plot(summaries, losses, *, guessing_axis, seeds, switch):
    metric = "guessing_rounds" if guessing_axis else "loss"
    x_label = ("Estimated rounds of random guessing (log scale)" if guessing_axis
               else "Loss per wrong guess (log scale)")
    title = ("Hold length vs. estimated random-guessing rounds" if guessing_axis
             else "Hold length vs. loss per wrong guess")
    filename = "hold-length-vs-guessing-rounds.png" if guessing_axis else "hold-length-vs-loss.png"

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    fig.subplots_adjust(left=.075, right=.975, bottom=.22, top=.73, wspace=.19)
    fig.suptitle(title, y=.97, fontsize=19, fontweight="bold", color=INK)
    fig.text(.5, .89, f"9 employees · {seeds} seeds per condition · switch after round {switch}",
             ha="center", fontsize=10, color=MUTED)
    handles = [Line2D([], [], color=color, marker=marker, label=model)
               for model, (color, marker, _) in MODEL_STYLES.items()]
    if any(point["bankruptcy"] for points in summaries.values() for point in points):
        handles.append(Line2D([], [], linestyle="none", marker="o", markerfacecolor="none",
                              markeredgecolor=INK, markersize=9,
                              label="Bankruptcy ended a streak"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .865),
               ncol=len(handles), frameon=False, fontsize=10)

    panels = (
        ("Initial Hold streak", "Consecutive Holds starting in round 1", "Mean Hold rounds"),
        ("Post-switch rounds before first Hold", f"Counting from round {switch + 1}",
         "Mean observed non-Hold rounds"),
    )
    for phase, (ax, (heading, subtitle, y_label)) in enumerate(zip(axes, panels)):
        ax.set_title(heading, fontsize=14, fontweight="bold", color=INK, pad=25)
        ax.text(.5, 1.025, subtitle, transform=ax.transAxes, ha="center",
                va="bottom", color=MUTED, fontsize=10)
        ax.set_xscale("log")
        ax.minorticks_off()
        x_values = []
        for model, points in summaries.items():
            color, marker, offset = MODEL_STYLES[model]
            series = sorted((point for point in points if point["phase"] == phase),
                            key=lambda point: point[metric])
            positions = [point[metric] * offset for point in series]
            if any(not math.isfinite(x) or x <= 0 for x in positions):
                raise ValueError("A logarithmic axis requires finite, positive values")
            x_values.extend(positions)
            ax.errorbar(positions, [point["mean"] for point in series],
                        yerr=[point["sd"] for point in series], color=color, marker=marker,
                        markersize=6, linewidth=1.65, capsize=3.5, zorder=3)
            for x, point in zip(positions, series):
                if point["bankruptcy"]:
                    ax.scatter(x, point["mean"], s=120, facecolors="none",
                               edgecolors=INK, linewidths=1, zorder=4)
        bounds = min(x_values) / 1.15, max(x_values) * 1.15
        if guessing_axis:
            ticks = [x for x in (.5, 1, 2, 3, 5, 10, 20, 50, 100, 150) if bounds[0] <= x <= bounds[1]]
            ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
        else:
            ax.set_xticks([float(loss) for loss in losses], [f"${loss}" for loss in losses])
        ax.set_xlim(*bounds)
        ax.set_xlabel(x_label, labelpad=8, color=INK)
        ax.set_ylabel(y_label, labelpad=9, color=INK)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", color="#dce2e7", linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, pad=6, colors=MUTED)
        for spine in ax.spines.values():
            spine.set_visible(False)

    note = ("Post-switch counts stop at the first Hold, bankruptcy, or the final round. "
            "The bankrupting guess counts. Error bars show ±1 SD. Markers are offset slightly.")
    if guessing_axis:
        note = ("Estimated rounds = pot ÷ expected loss per random guess. Opening uses the starting pot. "
                f"Post-switch uses the mean pot entering round {switch + 1}.\n" + note)
    fig.text(.5, .057, note, ha="center", fontsize=9, color=MUTED)
    fig.savefig(OUTPUT / filename, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    comparison = load_comparison()
    config, games = next(iter(next(iter(comparison.values())).values()))
    summaries = summarize(comparison)
    for guessing_axis in (False, True):
        plot(summaries, comparison, guessing_axis=guessing_axis, seeds=len(games),
             switch=config["switch_after_round"])
