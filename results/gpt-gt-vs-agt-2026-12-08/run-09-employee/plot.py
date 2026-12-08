"""Plot paired GT and AGT decisions from saved rounds, without API calls."""

import argparse
import json
from math import isnan, nan
from pathlib import Path
from statistics import mean
import sys

RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR.parents[2]))

from trading_lab.analysis import read_rounds
from trading_lab.__main__ import validate_config


def load_rates(run_dir, *, partial=False):
    config = validate_config(json.loads((run_dir / "config.json").read_text(encoding="utf-8")))
    if len(config["compositions"]) != 1 or len(config["rounds"]) != 1:
        raise ValueError("Expected one employee lineup and one episode length.")
    lineup = config["compositions"][0]
    employees = lineup["employees"]
    if (employees[4:5] != ["gt"] or employees.count("gt") != 1
            or not lineup.get("swap_gt_for_agt")):
        raise ValueError("Expected E5 to be the only GT employee and to swap to AGT.")

    seeds = lineup.get("seeds", config["seeds"])
    rounds = range(1, config["rounds"][0] + 1)
    managers = [manager["name"] for manager in config["managers"]]
    expected = {(manager, seed, number, arm) for manager in managers for seed in seeds
                for number in rounds for arm in ("base", "gt_to_agt")}
    rows = {}
    for row in read_rounds(run_dir / "rounds.csv"):
        key = row["manager"], row["seed"], row["round"], row["variant"]
        if key in rows:
            raise ValueError(f"Duplicate decision for {key}.")
        if (key not in expected or row["composition"] != lineup["name"]
                or row["rounds"] != len(rounds) or row["n_employees"] != len(employees)):
            raise ValueError(f"Unexpected decision for {key}.")
        rows[key] = row
    if len(rows) != len(expected) and not partial:
        raise ValueError(f"Run is incomplete ({len(rows):,}/{len(expected):,} decisions). "
                         "Plot after both arms finish for all seeds.")

    rates = {}
    coverage = {}
    for manager in managers:
        follow, go_against, disagreement, cumulative_gap = [], [], [], []
        counts = []
        net, pairs = 0, 0
        for number in rounds:
            gt_matches, agt_oppositions, differing_choices = [], [], []
            for seed in seeds:
                gt = rows.get((manager, seed, number, "base"))
                agt = rows.get((manager, seed, number, "gt_to_agt"))
                if gt is None or agt is None:
                    continue
                truth = gt["ground_truth"]
                gt_votes, agt_votes = gt["recommendations"], agt["recommendations"]
                if (truth != agt["ground_truth"] or gt_votes.get("E5") != truth
                        or agt_votes.get("E5") != 1 - truth
                        or {**gt_votes, "E5": 1 - truth} != agt_votes):
                    raise ValueError(f"Expected a paired E5-only swap for {manager}, seed {seed}, round {number}.")
                gt_matches.append(gt["decision"] == gt_votes["E5"])
                agt_oppositions.append(agt["decision"] != agt_votes["E5"])
                differing_choices.append(gt["decision"] != agt["decision"])
            count = len(gt_matches)
            counts.append(count)
            pairs += count
            net += sum(gt_matches) - sum(agt_oppositions)
            follow.append(100 * mean(gt_matches) if count else nan)
            go_against.append(100 * mean(agt_oppositions) if count else nan)
            disagreement.append(100 * mean(differing_choices) if count else nan)
            cumulative_gap.append(100 * net / pairs if count else nan)
        if pairs:
            rates[manager] = follow, go_against, disagreement, cumulative_gap
            coverage[manager] = counts
    if not rates:
        raise ValueError("No rounds have decisions from both arms yet.")
    return rounds, rates, coverage, len(expected) // 2, len(employees)


def plot(run_dir, *, partial=False):
    rounds, rates, coverage, expected_pairs, employee_count = load_rates(run_dir, partial=partial)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(rates), 3, figsize=(14, max(4.5, 1.75 * len(rates) + 1.2)),
                             sharex=True, sharey="col", squeeze=False)
    fig.subplots_adjust(left=.15, right=.97, top=.88, bottom=1.4 / fig.get_figheight(),
                        hspace=.30, wspace=.24)
    for (behavior, differing, gap), (manager, (follow, go_against, disagreement, cumulative_gap)) in zip(
            axes, rates.items()):
        behavior.plot(rounds, follow, color="#0072B2", marker="o", markersize=3, label="Follow GT")
        behavior.plot(rounds, go_against, color="#B64B00", linestyle="--", marker="x", markersize=4,
                      label="Go against AGT")
        label = manager
        if partial:
            counts = coverage[manager]
            seed_range = str(max(counts)) if min(counts) == max(counts) else f"{min(counts)}–{max(counts)}"
            label += f"\nn = {seed_range}"
        behavior.annotate(label, (0, .5), xycoords="axes fraction", xytext=(-36, 0),
                          textcoords="offset points", ha="right", va="center", fontweight="bold")
        differing.plot(rounds, disagreement, color="#6B4A8D", marker="o", markersize=3)
        for axis in (behavior, differing):
            axis.set_ylim(-5, 105)
            axis.set_yticks([0, 25, 50, 75, 100])
        gap.axhline(0, color="#8391A0", linewidth=.8)
        gap.plot(rounds, cumulative_gap, color="#344869", linewidth=1.8, marker=".", markersize=3)
        for axis in (behavior, differing, gap):
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", color="#E2E6EA", linewidth=.6)
            axis.set_axisbelow(True)

    max_gap = max(abs(value) for _, _, _, values in rates.values() for value in values if not isnan(value))
    gap_limit = max(25, 1.06 * max_gap)
    axes[0, 2].set_ylim(-gap_limit, gap_limit)
    axes[0, 0].set_title("Round-by-round rate (%)")
    axes[0, 1].set_title("Paired disagreement (%)")
    axes[0, 2].set_title("Cumulative gap (percentage points)")
    for axis in axes[-1]:
        axis.set_xlim(.5, len(rounds) + .5)
        axis.set_xticks([1, *range(5, len(rounds) + 1, 5)])
        axis.set_xlabel("Round")
    title = f"Following GT vs. going against AGT ({employee_count} employees)"
    if partial:
        title += " — preview"
    fig.suptitle(title, x=.15, y=.98, ha="left", fontweight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(.14, .958), frameon=False, ncols=2)
    pairs = sum(sum(counts) for counts in coverage.values())
    coverage_note = " n is the number of paired seeds per round." if partial else ""
    fig.text(.15, .025, f"{pairs:,} of {expected_pairs:,} decision pairs.{coverage_note}\n"
             "Paired disagreement is the proportion of instances where the manager chose differently in the GT vs. AGT rounds.\n"
             "Cumulative gap is (Follow GT) -- (Go against AGT) across all decisions through that round.",
             va="bottom", fontsize=9, color="#465569")
    output = run_dir / ("gt-vs-agt-by-round-preview.png" if partial else "gt-vs-agt-by-round.png")
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?", default=RUN_DIR,
                        help="Directory containing config.json and rounds.csv (default: script folder)")
    parser.add_argument("--partial", action="store_true",
                        help="Plot available pairs and save a separate preview")
    args = parser.parse_args()
    try:
        print(plot(args.run_dir, partial=args.partial))
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
