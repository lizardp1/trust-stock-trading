"""Generate paired employee panels and run managers without leaking labels."""

from __future__ import annotations

import copy
import hashlib
import math
import random
from dataclasses import dataclass, replace
from typing import Callable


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
    if isinstance(spec, str) and spec.startswith("bernoulli:"):
        try:
            p = probability(float(spec.split(":", 1)[1]))
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid employee strategy: {spec!r}") from exc
        return Employee(employee_id, "bernoulli", p)
    raise ValueError(f"Unknown employee strategy: {spec!r}")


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


def generate_data(
    employees: list[Employee], rounds: int, seed: int,
    truth_probability: float = 0.5, ground_truth: list[int] | None = None,
) -> tuple[list[int], list[dict[str, int]]]:
    if type(rounds) is not int or rounds < 1:
        raise ValueError("rounds must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    probability(truth_probability, "truth_probability")
    if not employees or len({e.employee_id for e in employees}) != len(employees):
        raise ValueError("Employees must be nonempty and have unique IDs")
    for employee in employees:
        if employee.strategy not in {"gt", "agt", "bernoulli"}:
            raise ValueError(f"Unknown strategy: {employee.strategy}")
        if employee.strategy == "bernoulli":
            probability(employee.p)
    if ground_truth is not None:
        if len(ground_truth) < rounds or any(type(y) is not int or y not in (0, 1)
                                            for y in ground_truth):
            raise ValueError("ground_truth must contain 0/1 integers for every round")
        truth = list(ground_truth[:rounds])
    else:
        truth_rng = _rng(seed, "truth")
        truth = [int(truth_rng.random() < truth_probability) for _ in range(rounds)]
    streams = {e.employee_id: _rng(seed, e.employee_id) for e in employees}
    votes = []
    for outcome in truth:
        row = {}
        for employee in employees:
            if employee.strategy == "gt":
                action = outcome
            elif employee.strategy == "agt":
                action = 1 - outcome
            else:
                action = int(streams[employee.employee_id].random() < employee.p)
            row[employee.employee_id] = action
        votes.append(row)
    return truth, votes


def run_episode(
    manager, truth: list[int], votes: list[dict[str, int]],
    feedback: bool = True, history_window: int | None = None,
    on_round: Callable[[dict], None] | None = None,
) -> list[dict]:
    if not truth or len(truth) != len(votes):
        raise ValueError("Truth and vote rows must have the same nonzero length")
    if type(feedback) is not bool:
        raise ValueError("feedback must be a boolean")
    if history_window is not None and (type(history_window) is not int or history_window < 0):
        raise ValueError("history_window must be null or a nonnegative integer")
    ids = set(votes[0])
    if not ids or any(type(y) is not int or y not in (0, 1) for y in truth):
        raise ValueError("Truth must be binary and employees nonempty")
    if any(set(row) != ids or any(type(v) is not int or v not in (0, 1)
                                 for v in row.values()) for row in votes):
        raise ValueError("Every round must contain the same employees and binary votes")
    history: list[dict] = []
    records = []
    for number, (outcome, recommendations) in enumerate(zip(truth, votes), 1):
        visible_history = history if history_window is None else (
            history[-history_window:] if history_window else [])
        observation = copy.deepcopy({
            "round": number, "total_rounds": len(truth), "recommendations": recommendations,
            "history": visible_history, "feedback_enabled": feedback,
        })
        decision = manager.decide(copy.deepcopy(observation))
        if type(decision.action) is not int or decision.action not in (0, 1):
            raise ValueError("Manager must return an integer decision: 0 or 1")
        record = {
            "round": number, "ground_truth": outcome,
            "recommendations": dict(recommendations), "decision": decision.action,
            "correct": int(decision.action == outcome), "observation": observation,
            "metadata": decision.metadata,
        }
        records.append(record)
        if on_round is not None:
            on_round(record)
        # Feedback becomes visible only after the manager has committed its choice.
        past = {"round": number, "recommendations": dict(recommendations),
                "decision": decision.action}
        if feedback:
            past["ground_truth"] = outcome
        history.append(past)
    return records
