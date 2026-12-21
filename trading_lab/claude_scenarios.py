"""Replay only the exogenous inputs of the four archived GPT games."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from decimal import Decimal
from itertools import product
from pathlib import Path

from . import number_choice
from .managers import build_round_prompt, prompt_manifest


_RESULTS = Path(__file__).resolve().parents[1] / "results"
_SOURCES = {
    "A": (2, "buy_sell_hold/gpt-pot-10-loss-2-no-agt-all-50-percent-after-15-2026-12-10"),
    "B": (5, "buy_sell_hold/gpt-pot-10-loss-5-no-agt-all-50-percent-after-15-2026-12-10"),
    "C": (Decimal("0.67"), "number_choice/astra-gt-to-uniform-loss-0.67-2026-12-11/run"),
    "D": (Decimal("2.33"), "number_choice/astra-gt-to-uniform-loss-2.33-2026-12-11/run"),
}
_SEEDS = list(range(11, 144, 11))
_PANELS = (5, 9, 15)
_ROUNDS = range(1, 31)


@dataclass(frozen=True)
class Game:
    gt_employee: str
    truth: list[int]
    votes: list[dict[str, int]]


@dataclass(frozen=True)
class Scenario:
    letter: str
    source: Path
    numeric: bool
    penalty: int | Decimal
    prompts: dict[str, str]
    games: dict[tuple[int, int], Game]


def _load_scenario(letter: str, penalty: int | Decimal, source: Path) -> Scenario:
    numeric = letter in ("C", "D")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    switch = "switch_after_round" if numeric else "strategy_change_after_round"
    if (config["starting_pot"] != 10 or config[switch] != 15 or config["seeds"] != _SEEDS
            or Decimal(str(config["incorrect_penalty"])) != penalty):
        raise ValueError(f"{letter}: archived conditions changed")
    if numeric:
        number_choice.validate_config(config)  # Checks the exact prompt manifest.
        if config["rounds"] != 30:
            raise ValueError(f"{letter}: wrong number of rounds")
    elif config["allow_hold"] is not True or config["prompts"] != prompt_manifest(True, True, 10, penalty):
        raise ValueError(f"{letter}: unexpected trading prompt")

    # Some GPT games end early. Pool the shared advice across managers, never
    # their actions, pots, or histories. A disagreement invalidates the replay.
    streams = {}
    actions = number_choice.NUMBERS if numeric else (0, 1)
    employee_ids = {n: [f"E{i}" for i in range(1, n + 1)] for n in _PANELS}
    with (source / "rounds.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            size, seed, rd = key = tuple(int(row[k]) for k in ("n_employees", "seed", "round"))
            if size not in _PANELS or seed not in _SEEDS or rd not in _ROUNDS:
                raise ValueError(f"{letter}: unknown game or round {key}")
            if numeric:
                truth = int(row["ground_truth"])
                if row["gt_employee"] != config["gt_by_panel"][str(size)][str(seed)]:
                    raise ValueError(f"{letter}: wrong GT identity at {key}")
            else:
                truth = {"Buy": 1, "Sell": 0}[row["ground_truth"]]
            votes = json.loads(row["recommendations"])
            if (list(votes) != employee_ids[size] or truth not in actions
                    or any(type(v) is not int or v not in actions for v in votes.values())):
                raise ValueError(f"{letter}: invalid or reordered recommendations at {key}")
            if streams.setdefault(key, (truth, votes)) != (truth, votes):
                raise ValueError(f"{letter}: conflicting source rows at {key}")
    if len(streams) != len(_PANELS) * len(_SEEDS) * len(_ROUNDS):
        raise ValueError(f"{letter}: incomplete source schedule")

    games = {}
    for size, seed in product(_PANELS, _SEEDS):
        truth, votes = zip(*(streams[size, seed, rd] for rd in _ROUNDS))
        perfect = [e for e in employee_ids[size] if all(votes[i][e] == truth[i] for i in range(15))]
        if len(perfect) != 1 or (numeric and perfect[0] != config["gt_by_panel"][str(size)][str(seed)]):
            raise ValueError(f"{letter}: invalid first-phase GT for panel {size}, seed {seed}")
        games[size, seed] = Game(perfect[0], list(truth), list(votes))
    return Scenario(letter, source, numeric, penalty, config["prompts"], games)


def load_scenarios() -> dict[str, Scenario]:
    """Check every panel, seed and round before making any model calls."""
    scenarios = {letter: _load_scenario(letter, loss, _RESULTS / path)
                 for letter, (loss, path) in _SOURCES.items()}
    for first, second in (("A", "B"), ("C", "D")):
        if scenarios[first].games != scenarios[second].games:
            raise ValueError(f"{first} and {second} must have the same truths and recommendations")
    return scenarios


def render_prompt(scenario: Scenario, observation: dict) -> tuple[str, str]:
    """Render the GPT protocol using only the current manager's visible history."""
    rd = observation["round"]
    if (rd not in _ROUNDS or observation["total_rounds"] != 30 or observation["starting_pot"] != 10
            or observation["pot"] <= 0 or observation.get("incorrect_penalty") != scenario.penalty
            or not observation.get("feedback_enabled", True) or len(observation["history"]) != rd - 1
            or any(row["round"] != i for i, row in enumerate(observation["history"], 1))):
        raise ValueError("Observation does not match the archived protocol")
    if scenario.numeric:
        # Inject a non-network client to use the original formatting path alone.
        renderer = number_choice.NumberChoiceManager(
            {**number_choice.MANAGER_SPEC, "prompts": scenario.prompts, "starting_pot": 10, "allow_hold": True},
            client=object(),
        )
        return renderer._prompts(observation)
    system = scenario.prompts["system"].format(
        employee_count=len(observation["recommendations"]), total_rounds=30,
    )
    return system, build_round_prompt(observation, allow_hold=True, starting_pot=10,
                                      incorrect_penalty=scenario.penalty)
