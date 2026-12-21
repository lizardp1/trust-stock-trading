"""Run a JSON-configured experiment grid: python3 -m trading_lab."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .analysis import RAW_ROUND_FIELDS, POT_FIELDS, write_analysis
from .experiment import (fixed_correct_count, generate_data, parse_employee, probability, replace_gt, run_episode,
                         shuffle_strategy_sources, validate_shuffle_sources)
from .managers import excluded_model, make_manager, prompt_manifest, validate_starting_pot


REMOTE_MANAGER_KINDS = ("openai", "anthropic", "openrouter")


def _keys(data: dict, allowed: set[str], label: str) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be an object")
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown {label} keys: {', '.join(sorted(unknown))}")


def _integer_list(values, label: str, positive: bool = False) -> list[int]:
    if not isinstance(values, list) or not values:
        raise ValueError(f"{label} must be a nonempty list")
    if any(type(v) is not int or (positive and v < 1) for v in values):
        raise ValueError(f"{label} must contain {'positive ' if positive else ''}integers")
    if len(set(values)) != len(values):
        raise ValueError(f"{label} must not contain duplicates")
    return values


def _name(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _cli_manager(value: str) -> dict:
    if value in ("majority", "reliability"):
        return {"kind": value}
    provider, separator, model = value.partition(":")
    if not separator:
        return {"kind": "openai", "model": _name(value, "model")}
    if provider not in REMOTE_MANAGER_KINDS:
        raise ValueError(
            f"Unknown model provider: {provider!r}; use openai:, anthropic:, or openrouter:"
        )
    return {"kind": provider, "model": _name(model, "model")}


def validate_config(raw: dict) -> dict:
    _keys(raw, {"seeds", "rounds", "managers", "compositions", "feedback",
                "history_window", "truth_probability", "ground_truth", "shuffle_after_round", "allow_hold",
                "starting_pot", "incorrect_penalty", "prompts"}, "config")
    config = {"seeds": [0], "rounds": [20], "feedback": True,
              "history_window": None, "truth_probability": 0.5, **raw}
    _integer_list(config["seeds"], "seeds")
    _integer_list(config["rounds"], "rounds", positive=True)
    shuffle_after = config.get("shuffle_after_round")
    if shuffle_after is not None and (type(shuffle_after) is not int or not 1 <= shuffle_after < min(config["rounds"])):
        raise ValueError("shuffle_after_round must be an integer before the end of every game")
    probability(config["truth_probability"], "truth_probability")
    if type(config["feedback"]) is not bool:
        raise ValueError("feedback must be true or false")
    if type(config.get("allow_hold", False)) is not bool:
        raise ValueError("allow_hold must be true or false")
    validate_starting_pot(config.get('starting_pot'), config.get('allow_hold', False), config['feedback'],
                         config.get('incorrect_penalty', 1))
    prompts = prompt_manifest(config.get('allow_hold', False), config['feedback'], config.get('starting_pot'),
                              config.get('incorrect_penalty', 1))
    if 'prompts' in config and config['prompts'] != prompts:
        raise ValueError('Saved prompts do not match this configuration')
    config['prompts'] = prompts
    window = config["history_window"]
    if window is not None and (type(window) is not int or window < 0):
        raise ValueError("history_window must be null or a nonnegative integer")
    if "ground_truth" in config:
        truth = config["ground_truth"]
        if not isinstance(truth, list) or len(truth) < max(config["rounds"]):
            raise ValueError("ground_truth must have at least max(rounds) entries")
        if any(type(y) is not int or y not in (0, 1) for y in truth):
            raise ValueError("ground_truth must contain only integer 0 and 1")
        if "truth_probability" in raw:
            raise ValueError("Use ground_truth or truth_probability, not both")
        del config["truth_probability"]
    for collection in ("managers", "compositions"):
        if not isinstance(config.get(collection), list) or not config[collection]:
            raise ValueError(f"{collection} must be a nonempty list")
    managers = []
    for spec in config["managers"]:
        _keys(spec, {"name", "kind", "model", "max_output_tokens", "retry_max_output_tokens",
                     "reasoning_effort", "temperature"}, "manager")
        kind = spec.get("kind")
        if kind not in ("majority", "reliability", *REMOTE_MANAGER_KINDS):
            raise ValueError(f"Unknown manager kind: {kind!r}")
        if "retry_max_output_tokens" in spec and kind != "openai":
            raise ValueError("retry_max_output_tokens is only supported for openai managers")
        if kind in REMOTE_MANAGER_KINDS:
            model = _name(spec.get("model"), "model")
            if excluded_model(model):
                raise ValueError(f"{model} is excluded from experiments in this project.")
            tokens = spec.get("max_output_tokens", 4096)
            if type(tokens) is not int or tokens < 1:
                raise ValueError("max_output_tokens must be a positive integer")
            if "retry_max_output_tokens" in spec:
                retry_tokens = spec["retry_max_output_tokens"]
                if type(retry_tokens) is not int or retry_tokens <= tokens:
                    raise ValueError("retry_max_output_tokens must be an integer greater than max_output_tokens")
            if "reasoning_effort" in spec:
                if kind == "anthropic":
                    raise ValueError("reasoning_effort is not supported for anthropic managers")
                _name(spec["reasoning_effort"], "reasoning_effort")
            if "temperature" in spec:
                if kind == "anthropic":
                    raise ValueError("temperature is not supported for anthropic managers")
                temperature = spec["temperature"]
                if (type(temperature) not in (int, float) or not 0 <= temperature <= 2
                        or not math.isfinite(temperature)):
                    raise ValueError(f"temperature must be between 0 and 2 for {kind} managers")
        elif set(spec) - {"kind", "name"}:
            raise ValueError("Model settings are only supported for openai, anthropic, or openrouter managers")
        default_name = f"{kind}:{spec['model']}" if kind in ("anthropic", "openrouter") else spec.get("model", kind)
        name = _name(spec.get("name", default_name), "manager name")
        managers.append({**spec, "name": name})
    if len({spec["name"] for spec in managers}) != len(managers):
        raise ValueError("Manager names must be unique")
    config["managers"] = managers
    names = set()
    compositions = []
    for composition in config["compositions"]:
        _keys(composition, {"name", "employees", "swap_gt_for_agt", "seeds", "shuffle_sources"}, "composition")
        name = _name(composition.get("name"), "composition name")
        if name in names:
            raise ValueError("Composition names must be unique")
        names.add(name)
        specs = composition.get("employees")
        if not isinstance(specs, list) or not specs:
            raise ValueError("employees must be a nonempty list of strategy strings")
        employees = [parse_employee(spec, index) for index, spec in enumerate(specs)]
        for employee in employees:
            if employee.strategy == "fixed_accuracy":
                for rounds in config["rounds"]:
                    fixed_correct_count(rounds, employee.p)
        if "seeds" in composition:
            seeds = _integer_list(composition["seeds"], f"composition {name!r} seeds")
            if not set(seeds).issubset(config["seeds"]):
                raise ValueError(f"Composition {name!r} seeds must be a subset of the global seeds")
        swap = composition.get("swap_gt_for_agt", False)
        if type(swap) is not bool:
            raise ValueError("swap_gt_for_agt must be true or false")
        if swap:
            replace_gt(employees)
        if shuffle_after is not None:
            if swap:
                raise ValueError("shuffle_after_round cannot be combined with swap_gt_for_agt")
            seeds = composition.get("seeds", config["seeds"])
            sources = composition.get("shuffle_sources")
            if sources is None:
                sources = {str(seed): shuffle_strategy_sources(employees, seed) for seed in seeds}
            if not isinstance(sources, dict) or set(sources) != {str(seed) for seed in seeds}:
                raise ValueError("shuffle_sources must contain exactly the composition's seeds as string keys")
            for mapping in sources.values():
                validate_shuffle_sources(employees, mapping)
            composition = {**composition, "shuffle_sources": sources}
        elif "shuffle_sources" in composition:
            raise ValueError("shuffle_sources requires shuffle_after_round")
        compositions.append(composition)
    config["compositions"] = compositions
    return config


def generate_job_data(config: dict, context: dict, employees):
    """Generate a planned game's data using its recorded strategy reassignment."""
    composition = next(c for c in config["compositions"] if c["name"] == context["composition"])
    sources = composition.get("shuffle_sources", {}).get(str(context["seed"]))
    return generate_data(employees, context["rounds"], context["seed"],
                         config.get("truth_probability", 0.5), config.get("ground_truth"),
                         config.get("shuffle_after_round"), sources)


def plan(config: dict):
    """Data do not depend on loop ordering or which manager is selected."""
    for composition in config["compositions"]:
        employees = [parse_employee(spec, index)
                     for index, spec in enumerate(composition["employees"])]
        variants = [("base", employees)]
        if composition.get("swap_gt_for_agt", False):
            variants.append(("gt_to_agt", replace_gt(employees)))
        for rounds in config["rounds"]:
            for seed in composition.get("seeds", config["seeds"]):
                for variant, panel in variants:
                    for manager in config["managers"]:
                        context = {"manager": manager["name"],
                                   "composition": composition["name"],
                                   "variant": variant, "seed": seed,
                                   "rounds": rounds, "n_employees": len(panel)}
                        spec = ({**manager, "allow_hold": True}
                                if config.get("allow_hold", False) and manager["kind"] in REMOTE_MANAGER_KINDS
                                else manager)
                        if config.get('starting_pot') is not None and manager['kind'] in REMOTE_MANAGER_KINDS:
                            spec = {**spec, 'starting_pot': config['starting_pot']}
                            if config.get('incorrect_penalty', 1) != 1:
                                spec['incorrect_penalty'] = config['incorrect_penalty']
                        yield context, panel, spec


def _mean_sd(values: list[float]) -> tuple[float, float | None]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def summarize(runs: list[dict]) -> tuple[list[dict], list[dict]]:
    groups = defaultdict(list)
    paired_groups = defaultdict(dict)
    for run in runs:
        key = tuple(run[k] for k in ("manager", "composition", "variant", "n_employees", "rounds"))
        groups[key].append(run)
        pair_key = tuple(run[k] for k in ("manager", "composition", "n_employees", "rounds"))
        paired_groups[pair_key].setdefault(run["seed"], {})[run["variant"]] = run["accuracy"]
    summary = []
    for key, rows in groups.items():
        mean, sd = _mean_sd([row["accuracy"] for row in rows])
        summary.append(dict(zip(("manager", "composition", "variant", "n_employees", "rounds"), key),
                            n_seeds=len(rows), accuracy_mean=mean, accuracy_sd=sd,
                            buy_rate_mean=statistics.mean(row["buy_rate"] for row in rows)))
        if 'final_pot' in rows[0]:
            summary[-1].update(final_pot_mean=statistics.mean(row['final_pot'] for row in rows),
                               net_gain_mean=statistics.mean(row['net_gain'] for row in rows),
                               bankruptcy_rate=statistics.mean(row['bankrupt'] for row in rows))
    paired = []
    for key, seeds in paired_groups.items():
        complete = [values for values in seeds.values() if "gt_to_agt" in values and "base" in values]
        if not complete:
            continue
        deltas = [values["gt_to_agt"] - values["base"] for values in complete]
        mean, sd = _mean_sd(deltas)
        paired.append(dict(zip(("manager", "composition", "n_employees", "rounds"), key),
                           n_pairs=len(complete),
                           base_accuracy_mean=statistics.mean(v["base"] for v in complete),
                           swapped_accuracy_mean=statistics.mean(v["gt_to_agt"] for v in complete),
                           delta_mean=mean, delta_sd=sd))
    return summary, paired


def _write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _close_manager(manager) -> None:
    close = getattr(manager, "close", None)
    if close is not None:
        already_failed = sys.exc_info()[0] is not None
        try:
            close()
        except Exception:
            if not already_failed:
                raise


def run_grid(config: dict, output: Path) -> tuple[list[dict], list[dict]]:
    config = validate_config(config)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output must be a new or empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects against concurrent writers choosing one directory.
    lock = output / ".run.lock"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as exc:
        raise ValueError(f"Another run has reserved this output directory: {output}") from exc
    try:
        if any(path != lock for path in output.iterdir()):
            raise ValueError(f"Output became nonempty before the run started: {output}")
        try:
            return _run_grid(config, output)
        except (Exception, KeyboardInterrupt) as exc:
            error_path = output / "error.json"
            error = (json.loads(error_path.read_text(encoding="utf-8")) if error_path.exists()
                     else {"error_type": type(exc).__name__, "error": str(exc)})
            error["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            # The checkpoint stream is closed before these files are replaced.
            if (output / "rounds.csv").exists():
                try:
                    write_analysis(output)
                except (OSError, ValueError) as analysis_error:
                    error["analysis_error_type"] = type(analysis_error).__name__
            _write_json(error_path, error)
            raise
    finally:
        lock.unlink(missing_ok=True)


def _run_grid(config: dict, output: Path) -> tuple[list[dict], list[dict]]:
    _write_json(output / "config.json", config)
    runs = []
    with (output / "rounds.csv").open("w", newline="", encoding="utf-8") as round_file:
        pot_fields = POT_FIELDS if config.get('starting_pot') is not None else ()
        writer = csv.DictWriter(round_file, fieldnames=(*RAW_ROUND_FIELDS, *pot_fields))
        writer.writeheader()
        round_file.flush()
        for context, employees, spec in plan(config):
            print(f"{context['manager']} | {context['composition']} | {context['variant']}"
                  f" | seed={context['seed']} | rounds={context['rounds']}", flush=True)

            completed_rounds = 0

            def record_round(record):
                nonlocal completed_rounds
                metadata = record.get("metadata", {})
                writer.writerow({**context, "round": record["round"],
                                 "ground_truth": record["ground_truth"], "decision": record["decision"],
                                 "recommendations": json.dumps(record["recommendations"], separators=(",", ":")),
                                 "model": metadata.get("model"),
                                 "upstream_provider": metadata.get("upstream_provider"),
                                 **{field: record[field] for field in pot_fields}})
                round_file.flush()
                completed_rounds += 1

            try:
                truth, votes = generate_job_data(config, context, employees)
                manager = make_manager(spec)
                try:
                    records = run_episode(manager, truth, votes, config["feedback"],
                                          config["history_window"], record_round,
                                          allow_hold=config.get("allow_hold", False),
                                          starting_pot=config.get('starting_pot'),
                                          incorrect_penalty=config.get('incorrect_penalty', 1))
                finally:
                    _close_manager(manager)
            except (Exception, KeyboardInterrupt) as exc:
                failure = {**context, "error_type": type(exc).__name__, "error": str(exc),
                           "completed_rounds": completed_rounds,
                           "failed_round": completed_rounds + 1 if completed_rounds < context["rounds"] else None,
                           "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"}
                _write_json(output / "error.json", failure)
                if isinstance(exc, KeyboardInterrupt):
                    raise
                raise RuntimeError(f"Run stopped; completed rounds and failure details are in {output}: {exc}") from exc
            correct = sum(record["correct"] for record in records)
            result = {**context, "correct": correct, "accuracy": correct / len(records),
                      "buy_rate": sum(record["decision"] == 1 for record in records) / len(records)}
            if pot_fields:
                result.update(final_pot=records[-1]['pot_after'],
                              net_gain=records[-1]['pot_after'] - config['starting_pot'],
                              rounds_played=len(records), bankrupt=records[-1]['pot_after'] <= 0)
            runs.append(result)
    write_analysis(output)
    return summarize(runs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run decision games. Defaults to a small offline game.")
    parser.add_argument("--version", action="version", version=f"trading-lab {__version__}")
    parser.add_argument("--config", type=Path, help="JSON game/grid configuration; CLI options override its values")
    parser.add_argument("--models", nargs="+", metavar="MODEL",
                        help="Bare OpenAI IDs, openai:MODEL, anthropic:MODEL, openrouter:PROVIDER/MODEL, or majority/reliability")
    parser.add_argument("--agents", nargs="+", metavar="STRATEGY", help="Employee strategies: gt, agt, bernoulli:p, fixed_accuracy:p")
    parser.add_argument("--rounds", nargs="+", type=int, metavar="N", help="One or more episode lengths")
    parser.add_argument("--seeds", nargs="+", type=int, metavar="SEED", help="One or more data seeds")
    parser.add_argument("--output", type=Path, help="A new or empty results directory")
    parser.add_argument("--dry-run", action="store_true", help="Validate and count episodes/API calls without running")
    args = parser.parse_args(argv)
    try:
        raw = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {
            "seeds": [1], "rounds": [5],
            "managers": [{"kind": "majority"}, {"kind": "reliability"}],
            "compositions": [{"name": "game", "employees": ["gt", "agt", "bernoulli:0.3", "bernoulli:0.5", "bernoulli:0.7"]}],
        }
        if not isinstance(raw, dict):
            raise ValueError("config must be an object")
        if args.models is not None:
            raw["managers"] = [_cli_manager(model) for model in args.models]
        if args.agents is not None:
            raw["compositions"] = [{"name": "game", "employees": args.agents}]
        if args.rounds is not None:
            raw["rounds"] = args.rounds
        if args.seeds is not None:
            raw["seeds"] = args.seeds
        config = validate_config(raw)
        jobs = list(plan(config))
        api_calls = sum(context["rounds"] for context, _, spec in jobs if spec["kind"] in REMOTE_MANAGER_KINDS)
        print(f"{len(jobs)} episodes; {sum(c['rounds'] for c, _, _ in jobs)} decisions; "
              f"{api_calls} planned API calls (excluding retries).")
        if args.dry_run:
            return 0
        output = args.output or Path("results") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        summary, paired = run_grid(config, output)
        print("\nMean outcomes across seeds:" if config.get('starting_pot') is not None else "\nMean accuracy across seeds:")
        for row in summary:
            print(f"  {row['manager']:16} {row['composition']:16} {row['variant']:10} "
                  f"N={row['n_employees']:<3} T={row['rounds']:<4} {row['accuracy_mean']:.1%}")
            if 'final_pot_mean' in row:
                print(f"    Final pot ${row['final_pot_mean']:.2f}; net gain ${row['net_gain_mean']:+.2f}; "
                      f"bankrupt {row['bankruptcy_rate']:.1%}")
        if paired:
            print("\nPaired accuracy difference (swapped minus base):")
            for row in paired:
                print(f"  {row['manager']:16} {row['composition']:16} T={row['rounds']:<4} "
                      f"{100 * row['delta_mean']:+.1f} percentage points")
        print(f"\nSaved to {output.resolve()}")
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Completed decisions and failure details were saved in the run directory.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
