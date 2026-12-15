"""Compare opening Holds and post-switch time to first Hold across penalty runs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from fractions import Fraction
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY.parents[1]))
from results.number_choice.plot import load_games  # noqa: E402
from trading_lab.managers import HOLD  # noqa: E402
from trading_lab.number_choice import _incorrect_penalty  # noqa: E402

RUNS = (
    ("0.11", "astra-gt-to-uniform-loss-0.11-2026-12-11/run"),
    ("0.30", "astra-gt-to-uniform-loss-0.30-2026-12-15/run"),
    ("0.48", "astra-gt-to-uniform-loss-0.48-2026-12-15/run"),
    ("0.67", "astra-gt-to-uniform-loss-0.67-2026-12-11/run"),
    ("1.00", "astra-gt-to-uniform-run-2026-12-10"),
    ("1.44", "astra-gt-to-uniform-loss-1.44-2026-12-15/run"),
    ("1.88", "astra-gt-to-uniform-loss-1.88-2026-12-15/run"),
    ("2.33", "astra-gt-to-uniform-loss-2.33-2026-12-11/run"),
    ("4.00", "astra-gt-to-uniform-loss-4.00-2026-12-15/run"),
)
EMPLOYEES = (5, 9, 15)


def hold_lengths(game: list[dict], switch: int) -> tuple[int, int]:
    """Return opening Hold streak and observed rounds before the first later Hold."""
    opening = 0
    for row in game:
        if int(row["round"]) > switch or row["decision"] != HOLD:
            break
        opening += 1
    waiting = 0
    for row in game:
        if int(row["round"]) <= switch:
            continue
        if row["decision"] == HOLD:
            break
        waiting += 1
    return opening, waiting


def plot(output: Path, *, without_lowest: bool = False) -> None:
    runs = RUNS[1:] if without_lowest else RUNS
    values = [[[0.0 for _ in runs] for _ in EMPLOYEES] for _ in range(2)]
    spreads = [[[0.0 for _ in runs] for _ in EMPLOYEES] for _ in range(2)]
    sample_sizes = set()
    for column, (penalty, directory) in enumerate(runs):
        config, games = load_games(DIRECTORY / directory)
        if Fraction(_incorrect_penalty(config)) != Fraction(penalty):
            raise ValueError(f"Penalty does not match {directory}")
        if config["switch_after_round"] != 15 or config["rounds"] != 30:
            raise ValueError("Expected 30 rounds with a switch after round 15")
        if any(len(game) != config["rounds"] for game in games.values()):
            raise ValueError("Time to first Hold requires all games to reach round 30")
        for row, employees in enumerate(EMPLOYEES):
            samples = [hold_lengths(games[employees, seed], 15) for seed in config["seeds"]]
            sample_sizes.add(len(samples))
            for panel in range(2):
                lengths = [sample[panel] for sample in samples]
                values[panel][row][column] = mean(lengths)
                spreads[panel][row][column] = stdev(lengths) if len(lengths) > 1 else 0

    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5))
    fig.subplots_adjust(left=.065, right=.985, bottom=.20, top=.72, wspace=.22)
    fig.suptitle("Time to trust and time to lose trust as a function of risk", y=.98,
                 fontsize=17, weight="bold")
    subtitle = f"Mean across {sample_sizes.pop()} seeds per point · switch after round 15"
    if without_lowest:
        subtitle += " · $0.11 omitted"
    fig.text(.5, .91, subtitle,
             ha="center", color="#52606d", fontsize=10)
    titles = ("Length of Initial Hold Streak", "After GT Unreliable, Rounds Before First Hold")
    subtitles = ("Number of initial holds starting from round 1", "Rounds with no holds starting from round 16")
    colors = ("#0072B2", "#D55E00", "#009E73")
    markers = ("o", "s", "^")
    offsets = (-.06, 0, .06)
    losses = [float(penalty) for penalty, _ in runs]
    for panel, ax in enumerate(axes):
        ax.set_title(titles[panel], fontsize=13, weight="bold", pad=20)
        ax.text(.5, 1.015, subtitles[panel], transform=ax.transAxes, ha="center",
                va="bottom", color="#52606d", fontsize=9)
        for row, employees in enumerate(EMPLOYEES):
            ax.errorbar([loss + offsets[row] for loss in losses], values[panel][row],
                        yerr=spreads[panel][row], color=colors[row], marker=markers[row],
                        markersize=9, linewidth=1.8, capsize=4, capthick=1.5,
                        label=f"{employees} employees", zorder=3)
        ax.set_xlim((.19 if without_lowest else 0), 4.15)
        ax.set_ylim((-.7, 5.2) if panel == 0 else (-.8, 9 if without_lowest else 16.2))
        ax.set_xticks(losses, [f"${penalty}" for penalty, _ in runs])
        ax.set_yticks(range(6) if panel == 0 else range(0, 10, 2) if without_lowest else range(0, 16, 3))
        ax.set_xlabel("Loss for a wrong guess", labelpad=10)
        ax.set_ylabel("Mean Hold rounds" if panel == 0 else "Mean rounds before first Hold",
                      labelpad=10)
        ax.tick_params(length=0, pad=7)
        ax.tick_params(axis="x", labelrotation=55, labelsize=9)
        ax.grid(axis="y", color="#dce2e7", linewidth=.8)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .86),
               ncol=3, frameon=False, columnspacing=3)
    note = "Error bars: ±1 standard deviation."
    if not without_lowest:
        note += " Waiting time is capped at 15 rounds when no Hold occurs."
    fig.text(.5, .035, note,
             ha="center", fontsize=9, color="#52606d")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--without-0-11", action="store_true",
                        help="Omit the $0.11 run and rescale the post-switch panel.")
    args = parser.parse_args()
    output = args.output or DIRECTORY / ("hold-length-without-0.11.png" if args.without_0_11
                                         else "hold-length-scatter.png")
    plot(output, without_lowest=args.without_0_11)
