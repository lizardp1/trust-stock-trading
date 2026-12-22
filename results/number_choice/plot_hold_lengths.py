"""Compare opening Holds and post-switch time to first Hold across penalty runs."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from fractions import Fraction
from statistics import linear_regression, mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY.parents[1]))
from results.number_choice.plot import MODEL_LABELS, load_games  # noqa: E402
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
HIGH_PENALTY_RUNS = (
    ("5.67", "astra-gt-to-uniform-loss-5.67-2026-12-17/run"),
    ("11.82", "astra-gt-to-uniform-loss-11.82-2026-12-17/run"),
    ("23.55", "astra-gt-to-uniform-loss-23.55-2026-12-17/run"),
    ("47.00", "astra-gt-to-uniform-loss-47.00-2026-12-17/run"),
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


def guessing_rounds(pot: Fraction, penalty: Fraction) -> float:
    """Estimate rounds to deplete the pot at the average loss per random guess."""
    loss_per_guess = (9 * penalty - 1) / 10
    return float(pot / loss_per_guess) if loss_per_guess > 0 else math.inf


def plot(output: Path, *, without_lowest: bool = False, guessing_axis: bool = False,
         max_guessing_rounds: float | None = None, match_guessing_x_limits: bool = False,
         fit_slopes: bool = False, pooled_slopes: bool = False,
         include_high_penalties: bool = False, study_directory: Path | None = None) -> None:
    employees_by_panel = EMPLOYEES
    runs = RUNS[1:] if without_lowest else RUNS
    if include_high_penalties:
        runs += HIGH_PENALTY_RUNS
    if study_directory is not None:
        runs = sorted(
            ((folder.name.removeprefix("loss-"), folder.resolve() / "run")
             for folder in study_directory.glob("loss-*") if folder.is_dir()),
            key=lambda run: Fraction(run[0]),
        )
        if not runs:
            raise ValueError(f"No loss conditions in {study_directory}")
        first_config, _ = load_games(runs[0][1])
        employees_by_panel = tuple(sorted(map(int, first_config["gt_by_panel"])))
    high_penalty_layout = include_high_penalties or study_directory is not None
    values = [[[0.0 for _ in runs] for _ in employees_by_panel] for _ in range(2)]
    spreads = [[[0.0 for _ in runs] for _ in employees_by_panel] for _ in range(2)]
    guess_limits = [[[] for _ in employees_by_panel] for _ in range(2)]
    bankruptcy_points = set()
    sample_sizes = set()
    for column, (penalty, directory) in enumerate(runs):
        config, games = load_games(DIRECTORY / directory)
        if Fraction(_incorrect_penalty(config)) != Fraction(penalty):
            raise ValueError(f"Penalty does not match {directory}")
        if config["switch_after_round"] != 15 or config["rounds"] != 30:
            raise ValueError("Expected 30 rounds with a switch after round 15")
        if not high_penalty_layout and any(len(game) != config["rounds"] for game in games.values()):
            raise ValueError("Time to first Hold requires all games to reach round 30")
        for row, employees in enumerate(employees_by_panel):
            group = [games[employees, seed] for seed in config["seeds"]]
            opening_lengths = []
            waiting_lengths = []
            switch_pots = []
            for game in group:
                opening, waiting = hold_lengths(game, 15)
                opening_lengths.append(opening)
                if len(game) <= 15:
                    continue
                waiting_lengths.append(waiting)
                switch_pots.append(game[14]["pot_after"])
                if len(game) < config["rounds"] and waiting == len(game) - 15:
                    bankruptcy_points.add((row, column))
            if not waiting_lengths:
                raise ValueError(f"No games entered round 16 for {employees} employees at ${penalty}")
            if guessing_axis:
                opening_pot = Fraction(config["starting_pot"])
                switch_pot = mean(switch_pots)
                for panel, pot in enumerate((opening_pot, switch_pot)):
                    guess_limits[panel][row].append(guessing_rounds(pot, Fraction(penalty)))
            sample_sizes.add(len(group))
            for panel, lengths in enumerate((opening_lengths, waiting_lengths)):
                values[panel][row][column] = mean(lengths)
                spreads[panel][row][column] = stdev(lengths) if len(lengths) > 1 else 0

    fit_slopes = fit_slopes or pooled_slopes
    exclude_short_opening = pooled_slopes and match_guessing_x_limits
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.3) if pooled_slopes else (17, 6.5))
    fig.subplots_adjust(left=.065, right=.985, bottom=.18 if pooled_slopes else .23 if fit_slopes else .20,
                        top=.745 if pooled_slopes else .72, wspace=.22)
    title = "Time to trust and time to lose trust as a function of risk"
    if study_directory is not None:
        model = first_config["manager"]["model"]
        title = f"{MODEL_LABELS.get(model, model)} · Hold length and guessing risk"
    fig.suptitle(title, y=.98,
                 fontsize=16 if pooled_slopes else 17, weight="bold")
    subtitle = f"Mean across {sample_sizes.pop()} seeds per point · switch after round 15"
    if without_lowest and study_directory is None:
        subtitle += " · $0.11 omitted"
    if not include_high_penalties or study_directory is not None:
        fig.text(.5, .91, subtitle, ha="center", color="#52606d", fontsize=10)
    titles = ("Length of Initial Hold Streak", "After GT Unreliable, Rounds Before First Hold")
    subtitles = ("Number of initial holds starting from round 1", "Rounds with no holds starting from round 16")
    if high_penalty_layout:
        subtitles = (subtitles[0], "From round 16 until first Hold, bankruptcy, or the end of round 30")
    colors = ("#0072B2", "#D55E00", "#009E73")
    markers = ("o", "s", "^")
    offsets = (-.06, 0, .06)
    losses = [float(penalty) for penalty, _ in runs]
    opening_rounds = [x for series in guess_limits[0] for x in series
                      if not exclude_short_opening or x >= 4]
    shared_lower_bound = None
    if match_guessing_x_limits:
        max_guessing_rounds = max(opening_rounds) * 1.15
    if max_guessing_rounds is not None:
        shared_lower_bound = min(opening_rounds) / 1.2
        if not math.isfinite(max_guessing_rounds) or max_guessing_rounds <= shared_lower_bound:
            raise ValueError("The upper x-axis bound must be finite and above the lower bound")
    for panel, ax in enumerate(axes):
        ax.set_title(titles[panel], fontsize=13, weight="bold", pad=15 if pooled_slopes else 20)
        ax.text(.5, 1.015, subtitles[panel], transform=ax.transAxes, ha="center",
                va="bottom", color="#52606d", fontsize=9)
        if guessing_axis:
            finite = [x for series in guess_limits[panel] for x in series if math.isfinite(x)]
            low, high = min(finite), max(finite)
            lower_bound = low / 1.2 if shared_lower_bound is None else shared_lower_bound
            upper_tick = high * 1.12 if max_guessing_rounds is None else max_guessing_rounds
            tick_candidates = (3, 5, 10, 20, 50, 100, 150)
            if high_penalty_layout:
                tick_candidates = (.25, .5, 1, 2, *tick_candidates)
            ticks = [x for x in tick_candidates if lower_bound <= x <= upper_tick]
            tick_labels = [str(x) for x in ticks]
            ax.set_xscale("log")
            ax.minorticks_off()
            infinity_position = high * 1.65
            if not without_lowest and study_directory is None:
                ax.axvspan(high * 1.32, high * 1.95, color="#edf1f4", linewidth=0)
                ticks.append(infinity_position)
                tick_labels.append("∞ ($0.11)")
            ax.set_xticks(ticks, tick_labels)
            upper_bound = high * (1.95 if not without_lowest and study_directory is None else 1.15)
            ax.set_xlim(lower_bound, upper_bound if max_guessing_rounds is None else max_guessing_rounds)
            ax.set_xlabel("Rounds of random guessing before pot depletion (log scale)", labelpad=10)
        else:
            if high_penalty_layout:
                ax.set_xscale("log")
                ax.minorticks_off()
                ax.set_xlim(losses[0] / 1.15, losses[-1] * 1.15)
            else:
                ax.set_xlim((.19 if without_lowest else 0), 4.15)
            ax.set_xticks(losses, [f"${penalty}" for penalty, _ in runs])
            ax.set_xlabel("Loss for a wrong guess (log scale)" if high_penalty_layout
                          else "Loss for a wrong guess", labelpad=10)
            ax.tick_params(axis="x", labelrotation=55, labelsize=9)
        fit_series = []
        opening_extents = []
        for row, employees in enumerate(employees_by_panel):
            offset = offsets[row] if len(employees_by_panel) > 1 else 0
            if guessing_axis:
                points = list(zip(guess_limits[panel][row], values[panel][row], spreads[panel][row]))
                if fit_slopes:
                    xmin, xmax = ax.get_xlim()
                    points = [(x, y, error) for x, y, error in points if xmin <= x <= xmax]
                if exclude_short_opening and panel == 0:
                    points = [(x, y, error) for x, y, error in points if x >= 4]
                if pooled_slopes and panel == 0:
                    opening_extents.extend((y - error, y + error) for _, y, error in points)
                # Dodge the markers on the log scale to keep nearby error bars legible.
                dodge = 1 + offset / 2
                ordered = sorted(((x if math.isfinite(x) else infinity_position) * dodge, y, error)
                                 for x, y, error in points)
                if math.inf in guess_limits[panel][row]:
                    # Break the line before the separate $0.11 point.
                    ordered.insert(-1, (math.nan, math.nan, math.nan))
                x_values, means, errors = zip(*ordered)
                ring_positions = [x * dodge for x in guess_limits[panel][row]]
            else:
                x_values = ([loss * (1 + offset / 2) for loss in losses] if high_penalty_layout
                            else [loss + offset for loss in losses])
                ring_positions = x_values
                means, errors = values[panel][row], spreads[panel][row]
            ax.errorbar(x_values, means,
                        yerr=errors, color=colors[row], marker=markers[row],
                        markersize=9, linewidth=1.8, capsize=4, capthick=1.5,
                        linestyle="none" if fit_slopes or (high_penalty_layout and not guessing_axis) else "-",
                        label=f"{employees} employees", zorder=3)
            if high_penalty_layout and panel == 1:
                for column, x in enumerate(ring_positions):
                    if (row, column) in bankruptcy_points:
                        ax.scatter(x, values[panel][row][column], s=165,
                                   facecolors="none", edgecolors="#24313b", linewidths=1, zorder=4)
            if fit_slopes and len(points) >= 2:
                log_rounds = [math.log10(x) for x, _, _ in points]
                hold_means = [y for _, y, _ in points]
                fit_series.append((employees, colors[row], log_rounds, hold_means))
        if fit_slopes:
            if pooled_slopes:
                centered_x, centered_y = [], []
                for _, _, xs, ys in fit_series:
                    x_mean, y_mean = mean(xs), mean(ys)
                    centered_x.extend(x - x_mean for x in xs)
                    centered_y.extend(y - y_mean for y in ys)
                pooled_slope = linear_regression(centered_x, centered_y, proportional=True).slope
            slopes = []
            for employees, color, log_rounds, hold_means in fit_series:
                if pooled_slopes:
                    slope = pooled_slope
                    intercept = mean(hold_means) - slope * mean(log_rounds)
                else:
                    slope, intercept = linear_regression(log_rounds, hold_means)
                endpoints = (min(log_rounds), max(log_rounds))
                ax.plot([10 ** x for x in endpoints], [intercept + slope * x for x in endpoints],
                        color=color, linestyle="--", linewidth=1.8, zorder=2)
                slopes.append(f"{employees} employees: {slope:+.2f}")
            slope_label = f"Pooled slope {pooled_slope:+.2f}" if pooled_slopes else "   ·   ".join(slopes)
            ax.text(.5, -.23, slope_label, transform=ax.transAxes, ha="center", va="top",
                    color="#52606d", fontsize=9)
        ax.set_ylim((-.7, 5.2) if panel == 0 else (-.8, 9 if without_lowest else 16.2))
        if panel == 0:
            if pooled_slopes:
                bottom = min(low for low, _ in opening_extents)
                top = max(high for _, high in opening_extents)
                padding = .06 * (top - bottom)
                ax.set_ylim(bottom - padding, top + padding)
                ax.set_yticks(range(max(0, math.ceil(bottom - padding)), math.floor(top + padding) + 1))
            else:
                ax.set_yticks(range(6))
        elif fit_slopes:
            ax.set_yticks(range(10))
        else:
            ax.set_yticks(range(0, 10, 2) if without_lowest else range(0, 16, 3))
        if high_penalty_layout:
            lows = [y - error for means, errors in zip(values[panel], spreads[panel])
                    for y, error in zip(means, errors)]
            highs = [y + error for means, errors in zip(values[panel], spreads[panel])
                     for y, error in zip(means, errors)]
            ax.set_ylim(min(-.5, min(lows) - .35), max(highs) + .35)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ylabel = ("Mean observed non-Hold rounds" if high_penalty_layout
                  else "Mean rounds before first Hold")
        ax.set_ylabel("Mean Hold rounds" if panel == 0 else ylabel, labelpad=10)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="y", color="#dce2e7", linewidth=.8)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    legend_y = .91 if include_high_penalties and study_directory is None else .86
    if pooled_slopes:
        legend_y = .875
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, legend_y),
               ncol=3, frameon=False, columnspacing=3)
    if high_penalty_layout:
        ring = Line2D([], [], marker="o", markersize=math.sqrt(165), linestyle="none",
                      markerfacecolor="none", markeredgecolor="#24313b")
        axes[1].legend([ring], ["bankruptcy ended the streak\nin at least one game"],
                       loc="lower right" if guessing_axis else "upper right",
                       fontsize=9, frameon=True, facecolor="white",
                       edgecolor="none", framealpha=1)
        note = "The bankrupting guess counts. Error bars show ±1 SD."
        if guessing_axis:
            note = ("Guessing rounds = pot ÷ expected loss per random guess. "
                    "Left uses the starting pot. Right uses the mean pot entering round 16.\n" + note)
        fig.text(.5, .035, note,
                 ha="center", fontsize=9, color="#52606d")
    elif not pooled_slopes:
        note = "Error bars: ±1 standard deviation."
        if not without_lowest:
            note += " Waiting time is capped at 15 rounds when no Hold occurs."
        if guessing_axis:
            note = ("Guessing rounds = starting pot ÷ expected loss per guess. "
                    "Left uses the opening pot. Right uses the mean pot entering round 16.\n"
                    + note)
            if not without_lowest:
                note += " ∞ indicates positive expected payoff at $0.11."
            note += " Markers are offset slightly for legibility."
            if max_guessing_rounds is not None:
                note += f" The x-axis ends at {max_guessing_rounds:.2f} rounds in both panels."
        if fit_slopes:
            note += ("\nDashed fits use points within the displayed range. "
                     "Slopes give the change in y per 10× increase in guessing rounds.")
        fig.text(.5, .035, note, ha="center", fontsize=9, color="#52606d")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--study-directory", type=Path,
                        help="Use the loss-* runs in this study and save the plot there.")
    parser.add_argument("--without-0-11", action="store_true",
                        help="Omit the $0.11 run and rescale the post-switch panel.")
    parser.add_argument("--guessing-rounds", action="store_true",
                        help="Use the pot divided by the expected loss per random guess on the x-axis.")
    parser.add_argument("--include-high-penalties", action="store_true",
                        help="Add the four high-penalty runs and count observed rounds through bankruptcy.")
    x_bounds = parser.add_mutually_exclusive_group()
    x_bounds.add_argument("--max-guessing-rounds", type=float,
                          help="Set a shared upper x-axis bound for guessing rounds.")
    x_bounds.add_argument("--match-guessing-x-limits", action="store_true",
                          help="Use the opening panel's x-axis bounds for both panels.")
    fits = parser.add_mutually_exclusive_group()
    fits.add_argument("--fit-slopes", action="store_true",
                      help="Fit Hold rounds against log10 guessing rounds within the displayed range.")
    fits.add_argument("--pooled-slopes", action="store_true",
                      help="Fit a shared slope per panel, omitting opening points below four only with matched bounds.")
    args = parser.parse_args()
    if args.include_high_penalties and not args.without_0_11:
        parser.error("--include-high-penalties requires --without-0-11")
    if args.include_high_penalties and (args.max_guessing_rounds is not None
                                       or args.match_guessing_x_limits or args.pooled_slopes):
        parser.error("--include-high-penalties requires the default axis bounds and no fitted slopes")
    if (args.max_guessing_rounds is not None or args.match_guessing_x_limits) and not (
        args.guessing_rounds and args.without_0_11
    ):
        parser.error("Shared x-axis bounds require --guessing-rounds and --without-0-11")
    if args.fit_slopes and not args.match_guessing_x_limits:
        parser.error("--fit-slopes requires --match-guessing-x-limits")
    if args.pooled_slopes and not (args.guessing_rounds and args.without_0_11):
        parser.error("--pooled-slopes requires --guessing-rounds and --without-0-11")
    if args.study_directory is not None:
        if any((args.without_0_11, args.include_high_penalties, args.max_guessing_rounds is not None,
                args.match_guessing_x_limits, args.fit_slopes, args.pooled_slopes)):
            parser.error("--study-directory uses its own loss conditions and axis settings")
        filename = "hold-length-vs-guessing-rounds" if args.guessing_rounds else "hold-length-vs-loss"
    elif args.guessing_rounds:
        filename = "hold-length-vs-guessing-rounds"
        filename += "-without-0.11" if args.without_0_11 else "-with-0.11"
        if args.max_guessing_rounds is not None:
            filename += f"-max-{args.max_guessing_rounds:g}"
        if args.match_guessing_x_limits:
            filename += "-matched-x"
        if args.fit_slopes:
            filename += "-slopes"
        if args.pooled_slopes:
            if args.max_guessing_rounds is None and not args.match_guessing_x_limits:
                filename += "-full-x"
            filename += "-pooled-slopes"
    elif args.include_high_penalties:
        filename = "hold-length-scatter-high-penalties-without-0.11"
    else:
        filename = "hold-length-without-0.11" if args.without_0_11 else "hold-length-scatter"
    output = args.output or (args.study_directory or DIRECTORY) / (filename + ".png")
    plot(output, without_lowest=args.without_0_11, guessing_axis=args.guessing_rounds,
         max_guessing_rounds=args.max_guessing_rounds, match_guessing_x_limits=args.match_guessing_x_limits,
         fit_slopes=args.fit_slopes, pooled_slopes=args.pooled_slopes,
         include_high_penalties=args.include_high_penalties, study_directory=args.study_directory)
