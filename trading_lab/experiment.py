"""Generate paired employee panels and run managers without leaking labels."""

from __future__ import annotations

import copy
import hashlib
import math
import random
from collections import defaultdict
from dataclasses import dataclass, replace
from decimal import Decimal
from fractions import Fraction
from typing import Callable

from .managers import HOLD, validate_starting_pot


@dataclass(frozen=True)
class Employee:
    employee_id: str
    strategy: str
    p: float | None = None


def probability(value: object, label: str = "probability") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number between 0 and 1")
    if not 0 <= value <= 1 or not math.isfinite(value):
        raise ValueError(f"{label} must be finite and between 0 and 1")
    return float(value)


def parse_employee(spec: str, index: int) -> Employee:
    employee_id = f"E{index + 1}"
    if spec in ("gt", "agt"):
        return Employee(employee_id, spec)
    if isinstance(spec, str) and spec.partition(":")[0] in ("bernoulli", "fixed_accuracy"):
        try:
            p = probability(float(spec.split(":", 1)[1]))
        except (ValueError, OverflowError, IndexError) as exc:
            raise ValueError(f"Invalid employee strategy: {spec!r}") from exc
        return Employee(employee_id, spec.split(":", 1)[0], p)
    raise ValueError(f"Unknown employee strategy: {spec!r}")


def fixed_correct_count(rounds: int, p: float) -> int:
    """Require an exact, whole-number accuracy quota instead of rounding it."""
    target = rounds * probability(p)
    count = round(target)
    if not math.isclose(target, count, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"fixed_accuracy:{p} requires rounds * p to be a whole number")
    return count


def _rng(seed: int, stream: str) -> random.Random:
    # Independent streams keep other columns unchanged when a strategy is swapped.
    # Preserve existing seeded samples when shortening visible IDs (E001 -> E1).
    if stream.startswith("E") and stream[1:].isdigit():
        stream = f"E{int(stream[1:]):03d}"
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    return random.Random(int.from_bytes(digest, "big"))


def replace_gt(employees: list[Employee]) -> list[Employee]:
    if not any(employee.strategy == "gt" for employee in employees):
        raise ValueError("swap_gt_for_agt requires at least one gt employee")
    return [replace(employee, strategy="agt") if employee.strategy == "gt"
            else employee for employee in employees]


def shuffle_strategy_sources(employees: list[Employee], seed: int) -> dict[str, str]:
    """Map each employee to another's strategy, minimizing unchanged strategy types.

    Identical strategies can make some unchanged types unavoidable. Rotating
    grouped strategies by the largest group size attains that minimum while
    moving every source ID. The independent stream leaves game data unchanged.
    """
    if len(employees) < 2 or len({e.employee_id for e in employees}) != len(employees):
        raise ValueError("A strategy shuffle requires at least two distinct employees")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    groups = defaultdict(list)
    for employee in employees:
        groups[(employee.strategy, employee.p)].append(employee.employee_id)
    rng = _rng(seed, "strategy_shuffle")
    blocks = list(groups.values())
    rng.shuffle(blocks)
    for block in blocks:
        rng.shuffle(block)
    ordered = [employee for block in blocks for employee in block]
    largest = max(map(len, blocks))
    offset = largest if largest < len(ordered) else 1
    sources = dict(zip(ordered, ordered[offset:] + ordered[:offset]))
    return {employee.employee_id: sources[employee.employee_id] for employee in employees}


def validate_shuffle_sources(employees: list[Employee], sources: dict[str, str]) -> None:
    """Validate a recorded permutation, including the duplicate-strategy limit."""
    identities = {e.employee_id for e in employees}
    if (not isinstance(sources, dict) or set(sources) != identities
            or any(not isinstance(value, str) for value in sources.values())
            or set(sources.values()) != identities
            or any(employee == source for employee, source in sources.items())):
        raise ValueError("shuffle_sources must move every strategy to a different employee")
    strategies = {e.employee_id: (e.strategy, e.p) for e in employees}
    sizes = defaultdict(int)
    for value in strategies.values():
        sizes[value] += 1
    unavoidable = max(0, 2 * max(sizes.values()) - len(employees))
    unchanged = sum(strategies[employee] == strategies[source] for employee, source in sources.items())
    if unchanged != unavoidable:
        raise ValueError("shuffle_sources must change as many distinct strategies as possible")


def generate_data(
    employees: list[Employee], rounds: int, seed: int,
    truth_probability: float = 0.5, ground_truth: list[int] | None = None,
    shuffle_after_round: int | None = None, shuffle_sources: dict[str, str] | None = None,
) -> tuple[list[int], list[dict[str, int]]]:
    if type(rounds) is not int or rounds < 1:
        raise ValueError("rounds must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    probability(truth_probability, "truth_probability")
    if not employees or len({e.employee_id for e in employees}) != len(employees):
        raise ValueError("Employees must be nonempty and have unique IDs")
    for employee in employees:
        if employee.strategy not in {"gt", "agt", "bernoulli", "fixed_accuracy"}:
            raise ValueError(f"Unknown strategy: {employee.strategy}")
        if employee.strategy in {"bernoulli", "fixed_accuracy"}:
            probability(employee.p)
    if shuffle_after_round is not None:
        if type(shuffle_after_round) is not int or not 1 <= shuffle_after_round < rounds:
            raise ValueError("shuffle_after_round must be an integer between 1 and rounds - 1")
        if shuffle_sources is None:
            shuffle_sources = shuffle_strategy_sources(employees, seed)
        validate_shuffle_sources(employees, shuffle_sources)
    elif shuffle_sources is not None:
        raise ValueError("shuffle_sources requires shuffle_after_round")
    if ground_truth is not None:
        if len(ground_truth) < rounds or any(type(y) is not int or y not in (0, 1)
                                            for y in ground_truth):
            raise ValueError("ground_truth must contain 0/1 integers for every round")
        truth = list(ground_truth[:rounds])
    else:
        truth_rng = _rng(seed, "truth")
        truth = [int(truth_rng.random() < truth_probability) for _ in range(rounds)]
    streams = {e.employee_id: _rng(seed, e.employee_id) for e in employees}
    correct_rounds = {
        e.employee_id: set(streams[e.employee_id].sample(range(rounds), fixed_correct_count(rounds, e.p)))
        for e in employees if e.strategy == "fixed_accuracy"
    }
    votes = []
    for index, outcome in enumerate(truth):
        row = {}
        for employee in employees:
            if employee.strategy == "gt":
                action = outcome
            elif employee.strategy == "agt":
                action = 1 - outcome
            elif employee.strategy == "fixed_accuracy":
                action = outcome if index in correct_rounds[employee.employee_id] else 1 - outcome
            else:
                action = int(streams[employee.employee_id].random() < employee.p)
            row[employee.employee_id] = action
        votes.append(row)
    if shuffle_after_round is not None:
        # Move whole strategy streams, preserving the paired majority each round.
        votes[shuffle_after_round:] = [
            {employee.employee_id: row[shuffle_sources[employee.employee_id]] for employee in employees}
            for row in votes[shuffle_after_round:]
        ]
    return truth, votes


def run_episode(
    manager, truth: list[int], votes: list[dict[str, int]],
    feedback: bool = True, history_window: int | None = None,
    on_round: Callable[[dict], None] | None = None,
    allow_hold: bool = False,
    starting_pot: int | None = None,
    incorrect_penalty: int | Decimal | Fraction = 1,
    *,
    number_actions: tuple[int, ...] = (0, 1),
    stop_on_bankruptcy: bool = True,
    stop_after_round: int | None = None,
) -> list[dict]:
    if not truth or len(truth) != len(votes):
        raise ValueError("Truth and vote rows must have the same nonzero length")
    if type(feedback) is not bool:
        raise ValueError("feedback must be a boolean")
    if type(allow_hold) is not bool:
        raise ValueError("allow_hold must be a boolean")
    if type(stop_on_bankruptcy) is not bool:
        raise ValueError("stop_on_bankruptcy must be a boolean")
    if stop_after_round is not None and (
        type(stop_after_round) is not int or not 1 <= stop_after_round <= len(truth)
    ):
        raise ValueError("stop_after_round must be within the game horizon")
    validate_starting_pot(starting_pot, allow_hold, feedback, incorrect_penalty, allow_fractional_penalty=True)
    if history_window is not None and (type(history_window) is not int or history_window < 0):
        raise ValueError("history_window must be null or a nonnegative integer")
    if not number_actions or any(type(action) is not int or action == HOLD for action in number_actions):
        raise ValueError("number_actions must contain integers other than Hold")
    action_description = "binary" if number_actions == (0, 1) else f"in {number_actions}"
    ids = set(votes[0])
    if not ids or any(type(y) is not int or y not in number_actions for y in truth):
        raise ValueError(f"Truth must be {action_description} and employees nonempty")
    if any(set(row) != ids or any(type(v) is not int or v not in number_actions
                                 for v in row.values()) for row in votes):
        vote_description = "binary votes" if number_actions == (0, 1) else f"votes {action_description}"
        raise ValueError(f"Every round must contain the same employees and {vote_description}")
    history: list[dict] = []
    records = []
    pot = starting_pot
    allowed = (*number_actions, HOLD) if allow_hold else number_actions
    for number, (outcome, recommendations) in enumerate(zip(truth, votes), 1):
        visible_history = history if history_window is None else (
            history[-history_window:] if history_window else [])
        observation = copy.deepcopy({
            "round": number, "total_rounds": len(truth), "recommendations": recommendations,
            "history": visible_history, "feedback_enabled": feedback,
        })
        if pot is not None:
            observation.update(starting_pot=starting_pot, pot=pot)
            if incorrect_penalty != 1:
                observation['incorrect_penalty'] = incorrect_penalty
        decision = manager.decide(copy.deepcopy(observation))
        if type(decision.action) is not int or decision.action not in allowed:
            raise ValueError(f"Manager must return an integer decision in {allowed}")
        record = {
            "round": number, "ground_truth": outcome,
            "recommendations": dict(recommendations), "decision": decision.action,
            "correct": int(decision.action == outcome), "observation": observation,
            "metadata": decision.metadata,
        }
        if pot is not None:
            change = 0 if decision.action == HOLD else 1 if decision.action == outcome else -incorrect_penalty
            record.update(pot_before=pot, pot_change=change, pot_after=pot + change)
            pot += change
        records.append(record)
        if on_round is not None:
            on_round(record)
        # Feedback becomes visible only after the manager has committed its choice.
        past = {"round": number, "recommendations": dict(recommendations),
                "decision": decision.action}
        if feedback:
            past["ground_truth"] = outcome
        if pot is not None:
            past.update({field: record[field] for field in ('pot_before', 'pot_change', 'pot_after')})
        history.append(past)
        if number == stop_after_round or (stop_on_bankruptcy and pot is not None and pot <= 0):
            break
    return records
