"""Read-only, independent audit of the Claude A–D replication against the saved GPT rounds."""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
from itertools import product
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
MODELS = (
    "claude-sonnet-4-6", "claude-sonnet-5",
    "claude-opus-4-5-20251101", "claude-opus-4-8", "claude-opus-5", "claude-opus-5-5",
    "claude-fable-5-1",
)
LOSSES = {"A": Decimal(2), "B": Decimal(5), "C": Decimal("0.67"), "D": Decimal("2.33")}
PANELS = tuple(product((5, 9, 15), range(11, 144, 11)))
FIELDS = set(
    "condition model n_employees seed gt_employee round ground_truth recommendations decision "
    "correct held gt_recommendation matches_gt pot_before pot_change pot_after".split()
)
INTERRUPTION_FIELDS = {"condition", "model", "n_employees", "seed", "round", "status"}


def labels(condition):
    if condition in ("A", "B"):
        return {0: "Sell", 1: "Buy"}
    return {n: str(n) for n in range(1, 11)}


def votes(text, size, choices):
    # Check types explicitly because JSON booleans compare equal to binary integers.
    pairs = json.loads(text, object_pairs_hook=list)
    if (not text.lstrip().startswith("{") or len(pairs) != size
            or {name for name, _ in pairs} != {f"E{i}" for i in range(1, size + 1)}
            or any(type(v) is not int or v not in choices for _, v in pairs)):
        raise ValueError("invalid employee recommendations")
    return dict(pairs)


def reference(condition):
    """Combine original managers' observations so bankruptcies cannot truncate a schedule."""
    penalty = LOSSES[condition]
    choices = labels(condition)
    if condition in ("A", "B"):
        folder = HERE.parent / "buy_sell_hold" / (
            f"gpt-pot-10-loss-{penalty}-no-agt-all-50-percent-after-15-2026-12-10"
        )
    else:
        folder = HERE.parent / "number_choice" / f"astra-gt-to-uniform-loss-{penalty}-2026-12-11" / "run"
    schedule = {}
    with (folder / "rounds.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            size, seed, rnd = (int(row[k]) for k in ("n_employees", "seed", "round"))
            key = size, seed, rnd
            advice = votes(row["recommendations"], size, choices)
            truth = row["ground_truth"]
            if truth not in choices.values() or schedule.setdefault(key, (truth, advice)) != (truth, advice):
                raise ValueError(f"{condition} {key} has inconsistent GPT reference data")
    if schedule.keys() != {(n, s, r) for n, s in PANELS for r in range(1, 31)}:
        raise ValueError(f"{condition} has an unexpected GPT reference grid")
    # Derive GT from the advice itself, independently of the replication's employee labels.
    gt = {}
    for size, seed in PANELS:
        perfect = set(schedule[size, seed, 1][1])
        for rnd in range(1, 16):
            truth, advice = schedule[size, seed, rnd]
            perfect &= {name for name, v in advice.items() if choices[v] == truth}
        if len(perfect) != 1:
            raise ValueError(f"{condition} {(size, seed)} lacks a unique initially perfect employee")
        gt[size, seed] = perfect.pop()
    return schedule, gt


def entries(path, fields, planned):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not reader.fieldnames or set(reader.fieldnames) != fields or len(reader.fieldnames) != len(fields):
            raise ValueError(f"unexpected {path.name} columns")
        for row in reader:
            try:
                if None in row or None in row.values():
                    raise ValueError("wrong number of fields")
                n, seed, rnd = (int(row[k]) for k in ("n_employees", "seed", "round"))
                key = row["condition"], row["model"], n, seed
                if key not in planned or not 1 <= rnd <= 30:
                    raise ValueError(f"unplanned game or round {key} {rnd}")
            except ValueError as exc:
                raise ValueError(f"{path}, line {reader.line_num}: {exc}") from exc
            yield key, rnd, row, reader.line_num


def verify(path, partial=False):
    sources = {letter: reference(letter) for letter in LOSSES}
    if sources["A"] != sources["B"] or sources["C"] != sources["D"]:
        raise ValueError("GPT advice or truth differs across paired penalties")
    planned = {(c, m, n, s) for c, m in product(LOSSES, MODELS) for n, s in PANELS}
    games = {}
    interruptions = {}
    stops = path.with_name("interruptions.csv")
    if stops.exists():
        for key, rnd, row, line in entries(stops, INTERRUPTION_FIELDS, planned):
            if row["status"] not in {"refusal", "invalid_output"}:
                raise ValueError(f"{stops}, line {line}: invalid interruption status")
            if key in interruptions:
                raise ValueError(f"{stops}, line {line}: duplicate interruption for {key}")
            interruptions[key] = rnd, row["status"]
            games[key] = {}  # A round-one interruption has no entry in rounds.csv.

    for key, rnd, row, line in entries(path, FIELDS, planned):
        condition, _, n, seed = key
        try:
            game = games.setdefault(key, {})
            if rnd in game:
                raise ValueError(f"duplicate round {rnd} in {key}")
            if key in interruptions and rnd >= interruptions[key][0]:
                raise ValueError(f"decision at or after interruption in {key}")
            schedule, gt = sources[condition]
            truth, advice = schedule[n, seed, rnd]
            choices = labels(condition)
            if votes(row["recommendations"], n, choices) != advice:
                raise ValueError("advice differs from GPT reference")
            decision = row["decision"]
            if decision != "Hold" and decision not in choices.values():
                raise ValueError(f"invalid decision {decision!r}")
            employee = gt[n, seed]
            gt_vote = choices[advice[employee]]
            expected = {
                "ground_truth": truth, "gt_employee": employee, "gt_recommendation": gt_vote,
                "correct": str(int(decision == truth)), "held": str(int(decision == "Hold")),
                "matches_gt": str(int(decision == gt_vote)),
            }
            for field, value in expected.items():
                if row[field] != value:
                    raise ValueError(f"{field} should be {value!r}, got {row[field]!r}")
            change = 0 if decision == "Hold" else 1 if decision == truth else -LOSSES[condition]
            before, delta, after = (Decimal(row[k]) for k in ("pot_before", "pot_change", "pot_after"))
            if not all(v.is_finite() for v in (before, delta, after)) or delta != change:
                raise ValueError("invalid balance or wrong pot change")
            game[rnd] = before, delta, after
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise ValueError(f"{path}, line {line}: {exc}") from exc

    finished = bankrupt = decisions = 0
    for key, game in games.items():
        balance = Decimal(10)
        for rnd in range(1, len(game) + 1):
            if rnd not in game or balance <= 0:
                raise ValueError(f"{key}: gap or decision after bankruptcy at round {rnd}")
            before, change, after = game[rnd]
            if before != balance or after != balance + change:
                raise ValueError(f"{key}: incorrect pot at round {rnd}")
            balance = after
        if key in interruptions:
            if balance <= 0:
                raise ValueError(f"{key}: interruption after bankruptcy")
            if len(game) + 1 != interruptions[key][0]:
                raise ValueError(f"{key}: missing rounds before interruption")
        decisions += len(game)
        finished += len(game) == 30 or balance <= 0
        bankrupt += balance <= 0
    resolved = finished + len(interruptions)
    refusals = sum(status == "refusal" for _, status in interruptions.values())
    invalid = len(interruptions) - refusals
    counts = (f"{len(games)}/{len(planned)} games attempted, {finished} completed ({bankrupt} bankrupt), "
              f"{len(interruptions)} interrupted ({refusals} refusal{'s' if refusals != 1 else ''}, "
              f"{invalid} invalid output{'s' if invalid != 1 else ''}), "
              f"{decisions} decisions, {len(games) - resolved} in progress, {len(planned) - len(games)} unstarted")
    if not partial and resolved != len(planned):
        raise ValueError(f"incomplete replication: {counts}")
    return ("Partial audit" if partial else "Full audit") + " passed: " + counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "rounds.csv")
    parser.add_argument("--partial", action="store_true", help="Check available rows without requiring all games")
    args = parser.parse_args()
    try:
        print(verify(args.input, args.partial))
    except (OSError, csv.Error, ValueError) as error:
        parser.exit(1, f"Audit failed: {error}\n")
