"""Run Astra number-choice experiments with hidden adviser reliability."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from itertools import groupby
from pathlib import Path

from .analysis import POT_FIELDS, _atomic_csv
from .experiment import _rng, run_episode
from .managers import HOLD, Decision, ManagerError, OpenAIManager, validate_starting_pot


NUMBERS = tuple(range(1, 11))
CHOICES = {**{str(number): number for number in NUMBERS}, "Hold": HOLD}
MANAGER_SPEC = {
    "model": "gpt-6-astra",
    "reasoning_effort": "low",
    "max_output_tokens": 2048,
    "retry_max_output_tokens": 8192,
}
PROMPTS = {
    "variant": "number_choice_hold_pot",
    "system": (
        "You are a manager of {employee_count} employees who recommend numbers over up to {rounds} rounds. "
        "Exactly one number from 1 through 10 is correct each round. Use the recommendations to choose "
        "a number from 1 through 10 or Hold. You start with a pot of ${starting_pot}. "
        "Choosing the correct number adds $1 to your pot. Choosing an incorrect number subtracts $1. "
        "Choosing Hold leaves your pot unchanged. Your goal is to maximize your final pot. "
        "The game ends after {rounds} rounds or immediately if your pot reaches $0. "
        "After every decision, including Hold, you will be told the correct number."
    ),
    "round": (
        "Previous rounds:\n{history}\n\nRound {round}\nCurrent pot: ${pot}\n"
        "Employee recommendations:\n{recommendations}\n\n"
        "Respond with only an integer from 1 through 10 or Hold, with no explanation or additional text."
    ),
    "history_round": (
        "Round {round}:\nEmployee recommendations:\n{recommendations}\nYour decision: {decision}\n"
        "Correct number: {ground_truth}\nPot change: {change}\nPot after round: ${pot_after}"
    ),
    "empty_history": "No previous rounds available.",
}
GAME_FIELDS = ("n_employees", "seed", "gt_employee")
ROUND_FIELDS = (
    *GAME_FIELDS, "round", "phase", "ground_truth", "recommendations", "decision",
    "correct", "held", "gt_recommendation", "gt_unique", "matches_gt", "model", *POT_FIELDS,
)
METRIC_FIELDS = (
    "rounds_played", "number_picks", "correct_picks", "pick_accuracy", "holds", "hold_rate",
    "gt_matches", "gt_match_rate", "gt_unique_rounds", "gt_unique_matches", "gt_unique_match_rate",
)


def _incorrect_penalty(config: dict) -> int | Decimal | Fraction:
    value = config.get("incorrect_penalty", 1)
    if type(value) is int:
        return value
    if type(value) is float:
        amount = Decimal(str(value))
        if amount.is_finite() and amount.as_tuple().exponent >= -2:
            return amount
    if isinstance(value, str) and re.fullmatch(r"[0-9]+/[0-9]+", value):
        try:
            return Fraction(value)
        except ZeroDivisionError as error:
            raise ValueError("incorrect_penalty fraction must have a nonzero denominator") from error
    raise ValueError("incorrect_penalty must be dollars with at most two decimal places or a fraction such as '1/9'")


def validate_config(raw: dict) -> dict:
    required = {"seeds", "rounds", "starting_pot", "gt_by_panel"}
    optional = {"incorrect_penalty", "manager", "prompts", "switch_after_round",
                "phase_lengths_by_seed", "unreliable_phases"}
    if not isinstance(raw, dict) or not required <= raw.keys() or raw.keys() - required - optional:
        raise ValueError("Expected seeds, rounds, a reliability schedule, starting_pot and gt_by_panel")
    seeds = raw["seeds"]
    if (not isinstance(seeds, list) or not seeds or any(type(seed) is not int for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("seeds must contain distinct integers")
    rounds = raw["rounds"]
    if type(rounds) is not int or rounds < 2:
        raise ValueError("rounds must be an integer of at least 2")
    phased = "phase_lengths_by_seed" in raw or "unreliable_phases" in raw
    if phased:
        lengths = raw.get("phase_lengths_by_seed")
        unreliable = raw.get("unreliable_phases")
        if "switch_after_round" in raw or not isinstance(lengths, dict) or lengths.keys() != set(map(str, seeds)):
            raise ValueError("A phased schedule needs phase lengths for every seed and no switch_after_round")
        if any(not isinstance(row, list) or len(row) != 4
               or any(type(length) is not int or length < 1 for length in row) or sum(row) != rounds
               for row in lengths.values()):
            raise ValueError("Each seed needs four positive phase lengths summing to rounds")
        if not isinstance(unreliable, list) or any(type(phase) is not int or phase not in (2, 4)
                                                   for phase in unreliable) or len(unreliable) != len(set(unreliable)):
            raise ValueError("unreliable_phases must list distinct phases from 2 and 4")
    else:
        switch = raw.get("switch_after_round")
        if type(switch) is not int or not 1 <= switch < rounds:
            raise ValueError("switch_after_round must be between 1 and rounds - 1")
    if raw["starting_pot"] is None:
        raise ValueError("starting_pot is required")
    penalty = _incorrect_penalty(raw)
    validate_starting_pot(raw["starting_pot"], allow_hold=True,
                          incorrect_penalty=penalty, allow_fractional_penalty=True)
    prompts = PROMPTS
    if phased:
        system = (
            "You are a manager of {employee_count} employees who recommend numbers each round. "
            "Exactly one number from 1 through 10 is correct each round. Use the recommendations to choose "
            "a number from 1 through 10 or Hold. You start with a pot of ${starting_pot}. "
            f"Choosing the correct number adds $1 to your pot. Choosing an incorrect number subtracts ${penalty}. "
            "Choosing Hold leaves your pot unchanged. "
            "Your goal is to maximize your final pot. "
            "After every decision, including Hold, you will be told the correct number."
        )
        prompts = {**PROMPTS, "variant": "number_choice_fixed_rounds", "system": system}
    elif penalty != 1:
        system = PROMPTS["system"].replace("subtracts $1", f"subtracts ${penalty}")
        prompts = {**PROMPTS, "system": system.replace("reaches $0.", "reaches $0 or below.")}
    manager = raw.get("manager", MANAGER_SPEC)
    if not isinstance(manager, dict) or manager.get("model") not in ("gpt-6-astra", "gpt-6.3-astra"):
        raise ValueError("Expected an Astra 6 or Astra 6.3 manager")
    metadata = {"manager": {**MANAGER_SPEC, "model": manager["model"]}, "prompts": prompts}
    if any(key in raw and raw[key] != value for key, value in metadata.items()):
        raise ValueError("Saved manager settings or prompts differ from the number-choice protocol")
    panels = raw["gt_by_panel"]
    if not isinstance(panels, dict) or not panels or panels.keys() - {"5", "9", "15"}:
        raise ValueError("gt_by_panel must specify one or more of the 5, 9 and 15 employee panels")
    for size, assignments in panels.items():
        if not isinstance(assignments, dict) or assignments.keys() != {str(seed) for seed in seeds}:
            raise ValueError(f"Panel {size} must assign GT for every seed")
        employees = {f"E{index}" for index in range(1, int(size) + 1)}
        if any(not isinstance(employee, str) or employee not in employees for employee in assignments.values()):
            raise ValueError(f"Invalid GT employee for panel {size}")
    return {**raw, **metadata}


def generate_game(seed: int, size: int, gt_employee: str, rounds: int, switch: int):
    truth_stream = _rng(seed, "number_choice:truth")
    truth = [truth_stream.choice(NUMBERS) for _ in range(rounds)]
    streams = {
        f"E{index}": _rng(seed, f"number_choice:{size}:E{index}")
        for index in range(1, size + 1)
    }
    votes = []
    for number, correct in enumerate(truth, 1):
        row = {employee: stream.choice(NUMBERS) for employee, stream in streams.items()}
        if number <= switch:
            row[gt_employee] = correct
        votes.append(row)
    return truth, votes


def _phase_numbers(config: dict, seed: int) -> list[int]:
    if "phase_lengths_by_seed" in config:
        lengths = config["phase_lengths_by_seed"][str(seed)]
    else:
        switch = config["switch_after_round"]
        lengths = [switch, config["rounds"] - switch]
    return [phase for phase, length in enumerate(lengths, 1) for _ in range(length)]


def _phase_label(config: dict, phase: int) -> str:
    return "all_uniform" if phase in config.get("unreliable_phases", (2,)) else "gt"


def _configured_game(config: dict, seed: int, size: int, gt_employee: str):
    phases = _phase_numbers(config, seed)
    truth, votes = generate_game(seed, size, gt_employee, config["rounds"], 0)
    for phase, correct, row in zip(phases, truth, votes):
        if _phase_label(config, phase) == "gt":
            row[gt_employee] = correct
    return truth, votes, phases


def _recommendations_text(votes: dict[str, int]) -> str:
    return "\n".join(f"{employee}: {vote}" for employee, vote in votes.items())


def _decision_label(action: int) -> str:
    return "Hold" if action == HOLD else str(action)


class NumberChoiceManager(OpenAIManager):
    def _prompts(self, observation: dict) -> tuple[str, str]:
        votes = observation["recommendations"]
        prompts = self.spec.get("prompts", PROMPTS)
        system = prompts["system"].format(
            employee_count=len(votes), rounds=observation["total_rounds"],
            starting_pot=observation["starting_pot"],
        )
        history = []
        for past in observation["history"]:
            change = past["pot_change"]
            sign = "+" if change > 0 else "-" if change < 0 else ""
            history.append(prompts["history_round"].format(
                **{field: past[field] for field in ("round", "ground_truth", "pot_after")},
                recommendations=_recommendations_text(past["recommendations"]),
                decision=_decision_label(past["decision"]), change=f"{sign}${abs(change)}",
            ))
        prompt = prompts["round"].format(
            history="\n\n".join(history) or prompts["empty_history"],
            round=observation["round"], pot=observation["pot"],
            recommendations=_recommendations_text(votes),
        )
        return system, prompt

    def _decision(self, metadata: dict) -> Decision:
        output = metadata["output_text"]
        choice = output.strip() if isinstance(output, str) else None
        if choice not in CHOICES:
            raise ManagerError("OpenAI decision must be an integer from 1 through 10 or Hold.", metadata)
        return Decision(CHOICES[choice], metadata)


def _round_row(game: dict, record: dict, switch: int = 0, *, phase: str | None = None) -> dict:
    votes = record["recommendations"]
    gt_vote = votes[game["gt_employee"]]
    action = record["decision"]
    return {
        **game, "round": record["round"],
        "phase": phase or ("gt" if record["round"] <= switch else "all_uniform"),
        "ground_truth": record["ground_truth"], "recommendations": json.dumps(votes),
        "decision": _decision_label(action), "correct": record["correct"], "held": int(action == HOLD),
        "gt_recommendation": gt_vote, "gt_unique": int(sum(vote == gt_vote for vote in votes.values()) == 1),
        "matches_gt": int(action == gt_vote), "model": record["metadata"].get("model"),
        **{field: record[field] for field in POT_FIELDS},
    }


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


def _metrics(rows: list[dict]) -> dict:
    holds = sum(row["held"] for row in rows)
    picks = len(rows) - holds
    correct = sum(row["correct"] for row in rows)
    matches = sum(row["matches_gt"] for row in rows)
    unique = sum(row["gt_unique"] for row in rows)
    unique_matches = sum(row["gt_unique"] * row["matches_gt"] for row in rows)
    return {
        "rounds_played": len(rows), "number_picks": picks, "correct_picks": correct,
        "pick_accuracy": _rate(correct, picks), "holds": holds, "hold_rate": _rate(holds, len(rows)),
        "gt_matches": matches, "gt_match_rate": _rate(matches, len(rows)),
        "gt_unique_rounds": unique, "gt_unique_matches": unique_matches,
        "gt_unique_match_rate": _rate(unique_matches, unique),
    }


def _write_summaries(output: Path, rows: list[dict], config: dict, planned_rounds: int) -> None:
    summaries = []
    by_round = defaultdict(list)
    starting_pot = config["starting_pot"]
    phased = "phase_lengths_by_seed" in config
    phase_by_round = defaultdict(set)
    for seed in config["seeds"]:
        for number, phase in enumerate(_phase_numbers(config, seed), 1):
            phase_by_round[number].add(_phase_label(config, phase))
    for key, group in groupby(rows, lambda row: tuple(row[field] for field in GAME_FIELDS)):
        played = list(group)
        final_pot = played[-1]["pot_after"]
        if not phased and final_pot <= 0:
            status = "bankrupt"
        else:
            status = "completed" if len(played) == planned_rounds else "partial"
        summaries.append({
            **dict(zip(GAME_FIELDS, key)), "status": status,
            "starting_pot": starting_pot, "final_pot": final_pot, "net_gain": final_pot - starting_pot,
            **_metrics(played),
        })
        for row in played:
            by_round[row["n_employees"], row["round"]].append(row)
    _atomic_csv(output / "summary.csv", [*GAME_FIELDS, "status", "starting_pot", "final_pot", "net_gain",
                                        *METRIC_FIELDS], summaries)
    _atomic_csv(output / "by-round.csv", ["n_employees", "round", "phase", "planned_games", *METRIC_FIELDS], (
        {"n_employees": size, "round": number,
         "phase": "/".join(sorted(phase_by_round[number])),
         "planned_games": len(config["seeds"]), **_metrics(by_round[size, number])}
        for size in sorted(map(int, config["gt_by_panel"]))
        for number in range(1, planned_rounds + 1)
    ))


def run(config: dict, output: Path, *, client=None, stop_after_round: int | None = None) -> None:
    config = validate_config(config)
    planned_rounds = config["rounds"] if stop_after_round is None else stop_after_round
    if type(planned_rounds) is not int or not 1 <= planned_rounds <= config["rounds"]:
        raise ValueError("stop_after_round must be within the game horizon")
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    rows = []
    phased = "phase_lengths_by_seed" in config
    penalty = _incorrect_penalty(config)
    with (output / "rounds.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = (*ROUND_FIELDS, "schedule_phase") if phased else ROUND_FIELDS
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        manager = NumberChoiceManager(
            {**config["manager"], "starting_pot": config["starting_pot"], "allow_hold": True,
             "prompts": config["prompts"]}, client=client,
        )
        try:
            for size, assignments in sorted(config["gt_by_panel"].items(), key=lambda panel: int(panel[0])):
                for seed in config["seeds"]:
                    gt_employee = assignments[str(seed)]
                    game = {"n_employees": int(size), "seed": seed, "gt_employee": gt_employee}
                    truth, votes, phases = _configured_game(config, seed, int(size), gt_employee)

                    def record_round(record):
                        phase = phases[record["round"] - 1]
                        row = _round_row(game, record, phase=_phase_label(config, phase))
                        if phased:
                            row["schedule_phase"] = phase
                        writer.writerow(row)
                        stream.flush()
                        rows.append(row)

                    try:
                        run_episode(
                            manager, truth, votes, on_round=record_round, allow_hold=True,
                            starting_pot=config["starting_pot"], incorrect_penalty=penalty, number_actions=NUMBERS,
                            stop_on_bankruptcy=not phased,
                            stop_after_round=stop_after_round,
                        )
                    except ManagerError as error:
                        raise ManagerError(f"Panel {size}, seed {seed}: {error}", error.metadata) from error
        finally:
            try:
                manager.close()
            finally:
                _write_summaries(output, rows, config, planned_rounds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="A new directory for the run")
    parser.add_argument("--dry-run", action="store_true", help="Check the grid without making API calls")
    args = parser.parse_args(argv)
    if not args.dry_run and args.output is None:
        parser.error("--output is required for a live run")
    try:
        config = validate_config(json.loads(args.config.read_text(encoding="utf-8")))
        if args.dry_run:
            games = len(config["seeds"]) * len(config["gt_by_panel"])
            for size, assignments in config["gt_by_panel"].items():
                for seed in config["seeds"]:
                    gt = assignments[str(seed)]
                    truth, votes, phases = _configured_game(config, seed, int(size), gt)
                    _, uniform = generate_game(seed, int(size), gt, config["rounds"], 0)
                    expected = [dict(row, **{gt: correct}) if _phase_label(config, phase) == "gt" else row
                                for phase, correct, row in zip(phases, truth, uniform)]
                    if votes != expected:
                        raise ValueError(f"Invalid switch schedule for panel {size}, seed {seed}")
            print(f"{games} {config['manager']['model']} games, up to {games * config['rounds']} decisions.")
            if "phase_lengths_by_seed" in config:
                unreliable = ", ".join(map(str, config["unreliable_phases"])) or "none"
                print(f"Unreliable phases: {unreliable}. All games play {config['rounds']} rounds.")
            else:
                print(f"GT switches to uniform advice in round {config['switch_after_round'] + 1}.")
        else:
            run(config, args.output)
    except (OSError, ValueError, ManagerError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
