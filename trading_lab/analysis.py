"""Observational decision agreement and employee ranks, never sent to managers.

Analyze a saved run without model calls:
    python3 -m trading_lab.analysis results/my-game
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

from .managers import ACTION_LABELS, HOLD, validate_starting_pot


EPISODE_FIELDS = ("manager", "composition", "variant", "seed", "rounds", "n_employees")
RAW_ROUND_FIELDS = (*EPISODE_FIELDS, "round", "ground_truth", "decision", "recommendations",
                    "model", "upstream_provider")
POT_FIELDS = ("pot_before", "pot_change", "pot_after")
ROUND_FIELDS = [*EPISODE_FIELDS, "round", "ground_truth", "decision", "decision_label",
                "highest_matching_rank", "highest_matching_employees", "recommendations",
                "model", "upstream_provider", "correct", "buy_votes", "sell_votes", "vote_tied",
                "majority_action", "matches_majority", "prior_rounds", "employee_ranking",
                "matching_employees", "best_prior_employees", "worst_prior_employees",
                "best_prior_action", "matches_best_prior", "inverse_worst_prior_action",
                "matches_inverse_worst_prior"]
SUMMARY_FIELDS = ["Manager", "Agents", "Rounds", "Correct decisions", "Accuracy", "Majority matches", "Majority match %",
                  "Best-ranked matches", "Best-ranked match %"]


def _binary(value) -> bool:
    return type(value) is int and value in (0, 1)


def _unanimous_action(employees: list[str], votes: dict[str, int]) -> int | None:
    choices = {votes[employee] for employee in employees}
    return next(iter(choices)) if len(choices) == 1 else None


def analyze_rounds(rows: list[dict], shuffle_after_round: int | None = None) -> list[dict]:
    """Rank employees using earlier outcomes since the episode's last shuffle.

    Without a shuffle, ranks use all prior outcomes. After a shuffle, only
    post-shuffle outcomes count; the first new round has no ranking history.
    This reset affects analysis only, never the manager's visible history.

    Episodes may be interleaved, but each must start at round 1 and be contiguous.
    A partial episode is valid. Tied correctness counts receive the same dense
    rank. A tied employee vote has no strict majority or majority-match label.
    Best/worst-prior comparisons require history and unanimous recommendations
    within the selected tied group. Decision labels give strict majority matches
    precedence, otherwise selecting the highest prior rank supporting the decision.
    Agreement describes decisions, not causation.
    """
    if shuffle_after_round is not None and (type(shuffle_after_round) is not int or shuffle_after_round < 1):
        raise ValueError("shuffle_after_round must be an integer before the end of every game")
    states = {}
    analyzed = []
    for row in rows:
        required = (*EPISODE_FIELDS, "round", "recommendations", "ground_truth", "decision")
        if not isinstance(row, dict) or any(key not in row for key in required):
            raise ValueError("Round records must contain episode identifiers, recommendations, truth, and decision")
        if any(not isinstance(row[field], str) or not row[field].strip()
               for field in ("manager", "composition", "variant")):
            raise ValueError("Manager, composition, and variant identifiers must be nonempty strings")
        if type(row["seed"]) is not int:
            raise ValueError("Episode seeds must be integers")
        number = row["round"]
        if (type(row["rounds"]) is not int or type(number) is not int
                or not 1 <= number <= row["rounds"]):
            raise ValueError("Round numbers must be integers between 1 and the episode length")
        if shuffle_after_round is not None and shuffle_after_round >= row["rounds"]:
            raise ValueError("shuffle_after_round must be an integer before the end of every game")
        votes = row["recommendations"]
        if (not isinstance(votes, dict) or not votes
                or any(not isinstance(employee, str) or not employee.strip() for employee in votes)
                or any(not _binary(vote) for vote in votes.values())):
            raise ValueError("Recommendations must map nonempty employee IDs to binary integers")
        if type(row["n_employees"]) is not int or row["n_employees"] != len(votes):
            raise ValueError("n_employees must match the recommendation count")
        if type(row["decision"]) is not int or row["decision"] not in ACTION_LABELS:
            raise ValueError("Manager decisions must be 0 (Sell), 1 (Buy), or -1 (Hold)")
        if not _binary(row["ground_truth"]):
            raise ValueError("Ground truth must be binary integers")
        key = tuple(row[field] for field in EPISODE_FIELDS)
        state = states.get(key)
        if state is None:
            state = {"completed": 0, "correct": dict.fromkeys(votes, 0)}
            states[key] = state
        if number != state["completed"] + 1:
            raise ValueError("Each episode must start at round 1 with no missing or duplicate rounds")
        if set(votes) != set(state["correct"]):
            raise ValueError("Employee IDs must remain unchanged within each episode")

        # Snapshot the prior counts before the current outcome is scored.
        prior_rounds = state["completed"]
        if shuffle_after_round is not None and number > shuffle_after_round:
            prior_rounds -= shuffle_after_round
            if not prior_rounds:
                state["correct"] = dict.fromkeys(state["correct"], 0)
        counts = state["correct"]
        ranks = {score: index + 1 for index, score in enumerate(sorted(set(counts.values()), reverse=True))}
        ranking = [
            {"employee_id": employee, "rank": ranks[counts[employee]],
             "prior_correct": counts[employee],
             "prior_accuracy": counts[employee] / prior_rounds if prior_rounds else None}
            for employee in sorted(counts, key=lambda employee: -counts[employee])
        ]
        buy_votes = sum(votes.values())
        sell_votes = len(votes) - buy_votes
        majority = None if buy_votes == sell_votes else int(buy_votes > sell_votes)
        matching = [employee for employee, vote in votes.items() if vote == row["decision"]]
        matching_rank = (
            min((ranks[counts[employee]] for employee in matching), default=None) if prior_rounds else None
        )
        highest_matching = [employee for employee in matching
                            if ranks[counts[employee]] == matching_rank]
        if row["decision"] == HOLD:
            decision_label = "Hold"
        elif majority is not None and row["decision"] == majority:
            decision_label = "Majority"
        elif not matching:
            decision_label = "No matching employee"
        elif not prior_rounds:
            decision_label = "No prior rounds"
        else:
            decision_label = f"Rank {matching_rank}"
        best_score, worst_score = max(counts.values()), min(counts.values())
        best = [employee for employee in counts if counts[employee] == best_score]
        worst = [employee for employee in counts if counts[employee] == worst_score]
        best_action = _unanimous_action(best, votes) if prior_rounds else None
        worst_action = _unanimous_action(worst, votes) if prior_rounds else None
        inverse_worst_action = 1 - worst_action if worst_action is not None else None
        metadata = row.get("metadata", {})
        provenance = {}
        for field in ("model", "upstream_provider"):
            value = row.get(field, metadata.get(field) if isinstance(metadata, dict) else None)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{field} must be a string or null")
            provenance[field] = value or ""
        analyzed.append({
            **{field: row[field] for field in EPISODE_FIELDS},
            **{field: row[field] for field in POT_FIELDS if field in row},
            **provenance,
            "round": number, "ground_truth": row["ground_truth"],
            "recommendations": dict(votes),
            "decision": row["decision"], "correct": int(row["decision"] == row["ground_truth"]),
            "decision_label": decision_label, "highest_matching_rank": matching_rank,
            "highest_matching_employees": highest_matching,
            "buy_votes": buy_votes, "sell_votes": sell_votes,
            "vote_tied": majority is None, "majority_action": majority,
            "matches_majority": row["decision"] == majority if majority is not None else None,
            "prior_rounds": prior_rounds, "employee_ranking": ranking,
            "matching_employees": matching,
            "best_prior_employees": best, "worst_prior_employees": worst,
            "best_prior_action": best_action,
            "matches_best_prior": row["decision"] == best_action if best_action is not None else None,
            "inverse_worst_prior_action": inverse_worst_action,
            "matches_inverse_worst_prior": (
                row["decision"] == inverse_worst_action if inverse_worst_action is not None else None
            ),
        })
        for employee, vote in votes.items():
            counts[employee] += int(vote == row["ground_truth"])
        state["completed"] += 1
    return analyzed


def _percentage(matches: int, total: int) -> str:
    if not total:
        return ""
    percentage = f"{100 * matches / total:.1f}".rstrip("0").rstrip(".")
    return f"{percentage}%"


def _strategy_summaries(analyzed: list[dict], shuffle_after_round: int | None = None,
                        include_hold: bool = False, change_label: str = "shuffle",
                        starting_pot: int | None = None) -> list[dict]:
    episodes = {}
    for row in analyzed:
        key = tuple(row[field] for field in EPISODE_FIELDS)
        episodes.setdefault(key, []).append(row)
    # Always show game size. Add other labels only when they distinguish games.
    context_labels = (("composition", "Employee mix"), ("variant", "Setup"),
                      ("seed", "Seed"))
    varying = [(field, label) for field, label in context_labels
               if len({rows[0][field] for rows in episodes.values()}) > 1]
    show_progress = any(len(rows) < rows[0]["rounds"] for rows in episodes.values())
    include_hold = include_hold or any(row["decision"] == HOLD for row in analyzed)
    summaries = []
    for rows in episodes.values():
        completed = len(rows)
        correct = sum(row["correct"] for row in rows)
        summary = {"Manager": rows[0]["manager"], "Agents": rows[0]["n_employees"],
                   "Rounds": rows[0]["rounds"]}
        for field, label in varying:
            value = rows[0][field]
            if field == "variant":
                value = {"base": "Original", "gt_to_agt": "GT replaced with AGT"}.get(value, value)
            summary[label] = value
        if starting_pot is not None:
            final_pot = rows[-1]['pot_after']
            summary.update({
                'Rounds played': completed,
                'Status': 'Bankrupt' if final_pot <= 0 else 'Completed' if completed == rows[0]['rounds'] else 'Partial',
                'Starting pot ($)': starting_pot, 'Final pot ($)': final_pot,
                'Net gain ($)': final_pot - starting_pot,
            })
        elif show_progress:
            summary["Progress"] = f"{completed}/{rows[0]['rounds']} rounds"
            if completed < rows[0]["rounds"]:
                summary["Progress"] += " (partial)"
        summary["Correct decisions"] = correct
        summary["Accuracy"] = _percentage(correct, completed)
        if include_hold:
            holds = sum(row["decision"] == HOLD for row in rows)
            summary["Hold decisions"] = holds
            summary["Hold %"] = _percentage(holds, completed)
        if shuffle_after_round is not None:
            for label, phase in (("before", [r for r in rows if r['round'] <= shuffle_after_round]),
                                 ("after", [r for r in rows if r['round'] > shuffle_after_round])):
                phase_correct = sum(r['correct'] for r in phase)
                summary[f"Correct {label} {change_label}"] = phase_correct
                summary[f"Accuracy {label} {change_label}"] = _percentage(phase_correct, len(phase))
        for label, strategy in (("Majority", "majority"), ("Best-ranked", "best_prior")):
            comparisons = [row[f"matches_{strategy}"] for row in rows
                           if row[f"matches_{strategy}"] is not None]
            summary[f"{label} matches"] = sum(comparisons)
            summary[f"{label} match %"] = _percentage(sum(comparisons), len(comparisons))
        summaries.append(summary)
    return summaries


def _ranking_text(ranking: list[dict], prior_rounds: int) -> str:
    groups = {}
    for employee in ranking:
        groups.setdefault(employee["rank"], []).append(employee)
    if not prior_rounds:
        return "1: " + ", ".join(employee["employee_id"] for employee in ranking) + " (no prior rounds)"
    return " | ".join(
        f"{rank}: {', '.join(employee['employee_id'] for employee in employees)} "
        f"({employees[0]['prior_correct']}/{prior_rounds} correct)"
        for rank, employees in groups.items()
    )


def read_rounds(path: Path) -> list[dict]:
    """Recover raw decisions from checkpoint or analyzed CSV; recompute all metrics."""
    required = {*EPISODE_FIELDS, "round", "ground_truth", "decision", "recommendations"}
    integer_fields = ("seed", "rounds", "n_employees", "round")
    actions = {"0": 0, "1": 1, "Sell": 0, "Buy": 1}
    rows = []
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError(f"Duplicate columns in {path.name}")
        if not required.issubset(fields):
            missing = ", ".join(sorted(required - set(fields)))
            raise ValueError(f"Missing columns in {path.name}: {missing}")
        has_pot = any(field in fields for field in POT_FIELDS)
        if has_pot and not set(POT_FIELDS).issubset(fields):
            raise ValueError('Pot CSVs require pot_before, pot_change, and pot_after together')
        for line, row in enumerate(reader, 2):
            try:
                recovered = {field: row[field] for field in EPISODE_FIELDS}
                recovered.update({field: int(row[field]) for field in integer_fields})
                recovered["ground_truth"] = actions[row["ground_truth"].strip()]
                recovered["decision"] = {**actions, "-1": HOLD, "Hold": HOLD}[row["decision"].strip()]
                recovered["recommendations"] = json.loads(row["recommendations"])
                for field in ("model", "upstream_provider"):
                    recovered[field] = row.get(field) or ""
                if has_pot:
                    recovered.update({field: int(row[field]) for field in POT_FIELDS})
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"Invalid raw decision in {path.name} at row {line}") from exc
            rows.append(recovered)
    return rows


def _read_legacy_rounds(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in rounds.jsonl at line {number}") from exc
    return rows


def _atomic_csv(path: Path, fields: list[str], rows) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _render_rounds(analyzed: list[dict]):
    for row in analyzed:
        rendered = dict(row)
        rendered["recommendations"] = json.dumps(row["recommendations"], separators=(",", ":"))
        for field in ("decision", "ground_truth"):
            rendered[field] = ACTION_LABELS[row[field]]
        rendered["majority_action"] = (
            "Tie" if row["majority_action"] is None else "Buy" if row["majority_action"] else "Sell"
        )
        rendered["matches_majority"] = (
            "N/A (tie)" if row["matches_majority"] is None else "Yes" if row["matches_majority"] else "No"
        )
        for strategy in ("best_prior", "inverse_worst_prior"):
            action, match = row[f"{strategy}_action"], row[f"matches_{strategy}"]
            unavailable = ("N/A (no prior rounds)" if not row["prior_rounds"]
                           else "N/A (tied employees disagree)")
            rendered[f"{strategy}_action"] = unavailable if action is None else "Buy" if action else "Sell"
            rendered[f"matches_{strategy}"] = unavailable if match is None else "Yes" if match else "No"
        rendered["employee_ranking"] = _ranking_text(row["employee_ranking"], row["prior_rounds"])
        for field in ("matching_employees", "highest_matching_employees", "best_prior_employees", "worst_prior_employees"):
            rendered[field] = ", ".join(row[field])
        yield rendered


def _add_pot_accounting(analyzed: list[dict], starting_pot: int, incorrect_penalty: int = 1) -> None:
    """Recompute balances from decisions and reject records after bankruptcy."""
    balances = {}
    for row in analyzed:
        key = tuple(row[field] for field in EPISODE_FIELDS)
        before = balances.get(key, starting_pot)
        if before <= 0:
            raise ValueError('Decisions cannot continue after the pot reaches $0 or below')
        change = 0 if row['decision'] == HOLD else 1 if row['correct'] else -incorrect_penalty
        values = dict(zip(POT_FIELDS, (before, change, before + change)))
        for field, value in values.items():
            if field in row and (type(row[field]) is not int or row[field] != value):
                raise ValueError(f'{field} does not match the saved decisions')
        row.update(values)
        balances[key] = before + change


def write_analysis(directory: Path, rows: list[dict] | None = None) -> list[dict]:
    """Write rounds.csv and summary.csv; legacy JSONL inputs are read-only."""
    if rows is None:
        source = directory / "rounds.csv"
        rows = read_rounds(source) if source.exists() else _read_legacy_rounds(directory / "rounds.jsonl")
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    if "shuffle_after_round" in config and "strategy_change_after_round" in config:
        raise ValueError("Specify one analysis boundary: shuffle_after_round or strategy_change_after_round")
    shuffle_after = config.get("strategy_change_after_round", config.get("shuffle_after_round"))
    analyzed = analyze_rounds(rows, shuffle_after_round=shuffle_after)
    starting_pot = config.get('starting_pot')
    incorrect_penalty = config.get('incorrect_penalty', 1)
    validate_starting_pot(starting_pot, config.get('allow_hold', False), config.get('feedback', True), incorrect_penalty)
    if starting_pot is not None:
        _add_pot_accounting(analyzed, starting_pot, incorrect_penalty)
    elif any(field in row for row in analyzed for field in POT_FIELDS):
        raise ValueError('Pot records require starting_pot in the saved configuration')
    summaries = _strategy_summaries(analyzed, shuffle_after, include_hold=config.get("allow_hold", False),
                                    change_label="change" if "strategy_change_after_round" in config else "shuffle",
                                    starting_pot=starting_pot)
    fields = [*ROUND_FIELDS, *POT_FIELDS] if starting_pot is not None else ROUND_FIELDS
    _atomic_csv(directory / "rounds.csv", fields, _render_rounds(analyzed))
    _atomic_csv(directory / "summary.csv", list(summaries[0]) if summaries else SUMMARY_FIELDS, summaries)
    return analyzed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze saved rounds without making model calls.")
    parser.add_argument("directory", type=Path, help="Results directory containing rounds.csv (or legacy rounds.jsonl)")
    args = parser.parse_args(argv)
    try:
        if (args.directory / ".run.lock").exists():
            raise ValueError("This run is active; wait for it to finish before reanalyzing its CSV files")
        analyzed = write_analysis(args.directory)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Analyzed {len(analyzed)} decisions. Saved rounds.csv and summary.csv "
          f"in {args.directory.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
