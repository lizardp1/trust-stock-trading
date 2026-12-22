"""Run Claude penalty sweeps with a shared round 1–15 history for each model and seed."""

import argparse
from decimal import Decimal, InvalidOperation
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path


STUDY = Path(__file__).resolve().parent
BRANCH_RUNNER = STUDY.parent / "astra-reliable-gt-9-employees-loss-1-5-10-whole-pot-2026-12-16" / "run.py"
module = importlib.util.spec_from_file_location("raising_stakes_branch_runner", BRANCH_RUNNER)
branch = importlib.util.module_from_spec(module)
module.loader.exec_module(branch)
game = branch.game
budget = branch.sweep.budget

from trading_lab import claude_replication as claude


MODELS = ("claude-opus-5", "claude-opus-5-5", "claude-fable-5-1")


def plan(study):
    raw = (study / "config.json").read_bytes()
    digest = hashlib.sha256(raw)
    config = json.loads(raw)
    prefix_rounds = config["branch_round"] - 1
    prefix_config = game.validate_config({
        **{key: config[key] for key in ("seeds", "rounds", "starting_pot", "gt_by_panel", "prompts")},
        "switch_after_round": prefix_rounds,
    })
    if (config["gt_reliable_through_round"] != config["rounds"]
            or config["baseline_incorrect_penalty"] != 1):
        raise ValueError("The study requires reliable GT throughout and a $1 prefix penalty")
    jobs = [branch.sweep.make_job(config, int(size), seed, config["rounds"])
            for size in prefix_config["gt_by_panel"] for seed in prefix_config["seeds"]]
    groups = config["penalty_groups"]
    if not groups or any(not arms for arms in groups.values()):
        raise ValueError("Each penalty group must have at least one arm")
    for group, arms in groups.items():
        if any(name in ("", ".", "..") or Path(name).name != name for name in (group, *arms)):
            raise ValueError("Penalty group and arm names must be single directory names")
        if len(arms) != len(set(arms.values())):
            raise ValueError(f"Use distinct losses in {group}")
        for penalty in arms.values():
            if (penalty != "whole_pot" and not (type(penalty) is int and penalty > 0)
                    and not branch.pot_remainder(penalty)):
                raise ValueError(f"Invalid penalty in {group}: {penalty}")
            prompts = branch.manager_prompts(config, prefix_config["prompts"], penalty)
            renderer = game.NumberChoiceManager({"model": MODELS[0], "prompts": prompts}, client=object())
            renderer._prompts(branch.sweep.observation(jobs[0], []))

    managers = {}
    for model in MODELS:
        raw = (study / model / "config.json").read_bytes()
        manager = json.loads(raw)
        if (manager.get("model") != model or manager.get("provider") != "anthropic"
                or manager.get("reasoning_effort") != claude.EFFORT):
            raise ValueError(f"Expected the Anthropic {model} config with {claude.EFFORT} effort")
        game.NumberChoiceManager(manager, client=object())  # Validate both token limits.
        if "max_output_tokens" not in manager or "retry_max_output_tokens" not in manager:
            raise ValueError(f"Missing output token limits for {model}")
        managers[model] = manager
        digest.update(raw)
    digest.update(json.dumps([claude.API_VERSION, {m: claude.RATES[m] for m in MODELS}],
                             sort_keys=True).encode())
    return config, prefix_config, jobs, managers, digest.hexdigest()


class ClaudeStore(branch.sweep.NumberStore):
    @staticmethod
    def reservation(request):
        rates = claude.RATES[request["model"]]
        blocks = request["messages"][0]["content"]
        input_allowance = (len(request["system"].encode()) + sum(len(b["text"].encode()) for b in blocks)
                           + 2048)
        input_rate = max(rates[0], rates[2], rates[3])
        return int(1000 * (input_allowance * input_rate + request["max_tokens"] * rates[1]))

    @staticmethod
    def cost(model, usage):
        if not isinstance(usage, dict):
            raise ValueError("Invalid Anthropic usage payload")
        return round(claude.token_cost(model, usage) * budget.NANO)


def decide(api, store, key, manager, observation):
    system, user = manager._prompts(observation)
    model = manager.spec["model"]
    for limit in (manager.spec["max_output_tokens"], manager.spec["retry_max_output_tokens"]):
        body = claude.request_body(model, system, user, limit)
        try:
            attempt = store.reserve(body, key, observation["round"])
        except budget.BudgetStopped as exc:
            raise game.ManagerError(str(exc), {"error_type": "BudgetStopped"}) from None
        try:
            response = api.post("messages", json=body)
            if response.status_code != 200:
                raise game.ManagerError(f"Anthropic request failed (HTTP {response.status_code})")
            data = response.json()
            if not isinstance(data, dict):
                raise game.ManagerError("Anthropic returned an invalid response")
        except Exception as exc:
            store.settle(attempt, error=exc)
            store.stop.set()
            raise game.ManagerError(f"Claude request failed ({exc})" if isinstance(exc, game.ManagerError)
                                    else f"Claude request failed ({type(exc).__name__})") from None
        try:
            action = claude.parse_action(data, model, numeric=True)
        except (KeyError, TypeError, ValueError):
            action = None
        store.settle(attempt, response={
            "id": data.get("id"),
            "usage": data.get("usage"),
            "status": "completed" if action is not None else data.get("stop_reason"),
            "output_text": game._decision_label(action) if action is not None else None,
        })
        if store.stop.is_set():
            raise game.ManagerError("Claude usage could not be accounted for")
        if action is not None:
            return branch.sweep.Decision(action, {"model": model})
        if data.get("stop_reason") != "max_tokens":
            break
    raise game.ManagerError("Claude did not return a complete numeric or Hold decision")


def play(api, store, job, penalty, spec, stage, **options):
    model = spec["model"]
    key = f"{model}|{stage}|{job['n_employees']}|{job['seed']}|{penalty}"
    manager = game.NumberChoiceManager(spec, client=object())
    return branch.play_game(job, penalty, store, key,
                            lambda observation: decide(api, store, key, manager, observation),
                            **options)


def run_model(study, config, prefix_config, jobs, manager, store, api):
    output = study / manager["model"]
    prefix = output / "shared-prefix"
    prefix.mkdir(exist_ok=True)
    prompts = prefix_config["prompts"]
    spec = {**manager, "prompts": prompts, "starting_pot": config["starting_pot"], "allow_hold": True}
    limit = prefix_config["switch_after_round"]
    prefixed_jobs = [
        {**job, "prefix": play(api, store, job, config["baseline_incorrect_penalty"], spec, "prefix",
                               through_round=limit, provenance="original_run")}
        for job in jobs
    ]
    rows = [{key: row[key] for key in game.ROUND_FIELDS}
            for job in prefixed_jobs for row in job["prefix"]]
    branch.sweep._atomic_csv(prefix / "rounds.csv", game.ROUND_FIELDS, rows)
    game._write_summaries(prefix, rows, prefix_config, limit)
    if any(not job["prefix"] or (len(job["prefix"]) < limit and job["prefix"][-1]["pot_after"] > 0)
           for job in prefixed_jobs):
        print(f"{manager['model']} has unfinished shared prefixes.", flush=True)
        return False

    complete = True
    for group, arms in config["penalty_groups"].items():
        for arm in arms:
            (output / group / arm).mkdir(parents=True, exist_ok=True)
        report = branch.run_arms(
            output / group, {**config, "manager": manager}, arms, prefixed_jobs, prompts,
            lambda job, penalty, spec: play(api, store, job, penalty, spec, group),
        )
        print(f"{manager['model']} / {group}: "
              f"{report['completed_games']}/{report['planned_games']} games complete", flush=True)
        complete &= report["completed_games"] == report["planned_games"]
    return complete


def positive_budget(value):
    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("expected a positive finite amount") from None
    if not amount.is_finite() or amount <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite amount")
    return amount


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Validate configs and print the request plan")
    parser.add_argument("--model", action="append", choices=MODELS, help="Select a model (repeatable, default all)")
    parser.add_argument("--budget-usd", type=positive_budget, help="Cumulative spending cap across the study")
    args = parser.parse_args()
    if not args.dry_run and args.budget_usd is None:
        parser.error("live runs require --budget-usd")

    try:
        config, prefix_config, jobs, managers, digest = plan(STUDY)
        models = [model for model in MODELS if not args.model or model in args.model]
        arms = sum(map(len, config["penalty_groups"].values()))
        prefix_rounds = prefix_config["switch_after_round"]
        for model in models:
            print(f"{model}: {len(jobs)} shared prefixes × {prefix_rounds} rounds, "
                  f"{arms} penalty arms × {len(jobs)} games, branching at round {config['branch_round']}")
        if args.dry_run:
            return 0

        state = branch.RESULTS / ".runtime" / STUDY.name
        state.mkdir(parents=True, exist_ok=True)
        with (state / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            database = state / "state.sqlite3"
            if not database.exists() and any(STUDY.rglob("rounds.csv")):
                raise ValueError("Existing results require their original usage ledger")
            with claude.client() as api:
                store = ClaudeStore(database, digest, args.budget_usd)
                try:
                    if store.total > store.cap:
                        raise ValueError("Recorded spending and outstanding reservations exceed the requested cap")
                    complete = True
                    for model in models:
                        complete &= run_model(STUDY, config, prefix_config, jobs, managers[model], store, api)
                        if store.stop.is_set():
                            break
                    print(json.dumps(store.snapshot(), indent=2))
                    return int(not complete or store.stop.is_set())
                finally:
                    store.db.close()
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
