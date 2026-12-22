"""Launch the December 22 Astra 6.3 reruns from the repository root."""

import argparse
from contextlib import closing
from decimal import Decimal, InvalidOperation
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from trading_lab import number_choice
from trading_lab.managers import ManagerError, _load_api_key


RESULTS = PROJECT / "results"
STUDY = "astra-63-2026-12-22"
MODEL = "gpt-6.3-astra"
RAISING_STAKES = RESULTS / "raising_stakes"
BRANCH_RUNNER = RAISING_STAKES / "astra-reliable-gt-9-employees-loss-1-5-10-whole-pot-2026-12-16" / "run.py"


def read_config(folder):
    return json.loads((folder / "config.json").read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_branch_runner():
    spec = importlib.util.spec_from_file_location("raising_stakes_runner", BRANCH_RUNNER)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def study_plan():
    folders = [
        *(RESULTS / "multiple-defects" / STUDY / condition for condition in (
            "always-reliable", "late-drop-only", "drop-then-recovery", "drop-recovery-second-drop",
        )),
        *(RESULTS / "number_choice" / STUDY / f"loss-{loss}" for loss in (
            "0.30", "0.67", "2.33", "5.67", "11.82", "23.55",
        )),
    ]
    prefix = RAISING_STAKES / STUDY / "shared-prefix"
    configs = {folder: number_choice.validate_config(read_config(folder)) for folder in [*folders, prefix]}
    for folder, config in configs.items():
        if config["manager"]["model"] != MODEL or set(config["gt_by_panel"]) != {"9"}:
            raise ValueError(f"Expected a nine-employee {MODEL} config in {folder}")

    prefix_config = configs[prefix]
    groups = [RAISING_STAKES / STUDY / label for label in ("fixed-loss-and-whole-pot", "pot-offsets")]
    for group in groups:
        config = read_config(group)
        matched_fields = ("manager", "rounds", "starting_pot", "gt_by_panel", "seeds")
        if (any(config[field] != prefix_config[field] for field in matched_fields)
                or config["branch_round"] != prefix_config["switch_after_round"] + 1
                or config["gt_reliable_through_round"] != config["rounds"]
                or (group / config["source"]).resolve() != (prefix / "run").resolve()
                or config["source_sha256"]["config.json"] != sha256(prefix / "config.json")):
            raise ValueError(f"Shared prefix disagrees with {group}")
        for arm in config["penalty_runs"]:
            read_config(group / arm)["incorrect_penalty"]
        print(f"{group.name}: {len(config['penalty_runs'])} arms × {len(config['seeds'])} seeds")
    for folder, config in configs.items():
        rounds = config["switch_after_round"] if folder == prefix else config["rounds"]
        print(f"{folder.name}: {len(config['seeds'])} seeds × up to {rounds} decisions")
    return configs, folders, prefix, groups


def run_number_choice(folder, config, client, budget, usage, *, stop_after_round=None):
    output = folder / "run"
    if output.exists():
        if read_config(output) != config or any(
            not (output / name).is_file() for name in ("rounds.csv", "summary.csv", "by-round.csv")
        ):
            raise ValueError(f"Existing run has a different config or missing outputs: {output}")
        print(f"Reusing completed run: {folder.name}", flush=True)
        return
    # Publish successful runs together. A failed attempt stays available for diagnosis.
    attempt = Path(tempfile.mkdtemp(prefix=".attempt-", dir=folder)) / "run"
    print(f"Running {folder.name}; work in progress at {attempt}", flush=True)
    responses = budget.RequestProxy(client, usage, folder.name, 0)
    number_choice.run(config, attempt, client=SimpleNamespace(responses=responses),
                      stop_after_round=stop_after_round)
    if usage.stop.is_set():
        raise ValueError(f"Budget or usage accounting stopped the run. See {attempt}")
    attempt.rename(output)
    attempt.parent.rmdir()


def pin_prefix(group, prefix):
    config = read_config(group)
    rounds_hash = sha256(prefix / "run" / "rounds.csv")
    pins = config["source_sha256"]
    if "rounds.csv" in pins:
        if pins["rounds.csv"] != rounds_hash:
            raise ValueError(f"Shared prefix changed after it was pinned in {group}")
        return
    pins["rounds.csv"] = rounds_hash
    temp = group / "config.json.tmp"
    temp.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    temp.replace(group / "config.json")


def committed_nanos(path):
    if not path.exists():
        return 0
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as ledger:
        return ledger.execute("SELECT coalesce(sum(coalesce(estimated, reserved)), 0) FROM attempts").fetchone()[0]


def launch(plan, client, total_budget, prices, cache_writes):
    configs, folders, prefix, groups = plan
    runner = load_branch_runner()
    budget = runner.sweep.budget
    budget.PRICES[MODEL] = prices
    if cache_writes:
        budget.WRITE_MODELS.add(MODEL)

    runtime = RESULTS / ".runtime"
    number_ledger = runtime / STUDY / "number-choice-usage.sqlite3"
    branch_ledgers = {group: runtime / group.name / "state.sqlite3" for group in groups}
    prior = {group: committed_nanos(path) for group, path in branch_ledgers.items()}
    cap = int(total_budget * budget.NANO)
    number_cap = cap - sum(prior.values())
    if committed_nanos(number_ledger) > number_cap:
        raise ValueError("Recorded usage and outstanding reservations already exceed the requested budget.")

    price_key = json.dumps([list(map(str, prices)), cache_writes])
    usage = budget.Store(number_ledger, hashlib.sha256(price_key.encode()).hexdigest(),
                         Decimal(number_cap) / budget.NANO)
    try:
        run_number_choice(prefix, configs[prefix], client, budget, usage,
                          stop_after_round=configs[prefix]["switch_after_round"])
        for group in groups:
            pin_prefix(group, prefix)
        for group in groups:
            config, arms, jobs, prompts, digest = runner.prepare(group, allow_prefix_bankruptcy=True)
            digest = hashlib.sha256((digest + price_key).encode()).hexdigest()
            group_cap = cap - usage.total - sum(prior.values()) + prior[group]
            report = runner.run(group, config, arms, jobs, prompts, digest,
                                Decimal(group_cap) / budget.NANO, client)
            prior[group] = committed_nanos(branch_ledgers[group])
            print(json.dumps(report, indent=2), flush=True)
            if report["stopped"] or report["completed_games"] != report["planned_games"]:
                raise ValueError(f"{group.name} stopped. The next launch reuses its ledger.")
        usage.cap = cap - sum(prior.values())
        for folder in folders:
            run_number_choice(folder, configs[folder], client, budget, usage)
    finally:
        print(f"Total committed against cap: ${budget.dollars(usage.total + sum(prior.values()))} / ${total_budget:f}",
              flush=True)
        usage.db.close()


def decimal_value(value):
    try:
        amount = Decimal(value).normalize()
    except InvalidOperation:
        raise argparse.ArgumentTypeError("expected a decimal amount") from None
    if not amount.is_finite() or amount <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite amount")
    return amount


def load_run_key():
    if os.environ.get("OPENAI_API_KEY", "").strip() or Path(".env").is_file():
        return _load_api_key()

    try:
        result = subprocess.run(
            ["/usr/bin/security", "find-generic-password", "-l", "openai-key", "-a", "trust-openai", "-w"],
            check=True, capture_output=True, text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        raise ManagerError("Could not read the openai-key / trust-openai item from macOS Keychain.") from None
    key = result.stdout.strip()
    if not key:
        raise ManagerError("The openai-key / trust-openai Keychain item is empty.")
    return key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the plan without API requests")
    parser.add_argument("--budget-usd", type=decimal_value, help="Combined spending cap across all three experiment sets")
    parser.add_argument("--prices", type=decimal_value, nargs=3, metavar=("INPUT", "CACHED", "OUTPUT"),
                        help="Astra 6.3 account prices per million tokens")
    parser.add_argument("--cache-writes", action="store_true", help="Use the ledger's cache-write accounting")
    args = parser.parse_args()
    if not args.dry_run and (args.budget_usd is None or args.prices is None):
        parser.error("live runs require --budget-usd and --prices INPUT CACHED OUTPUT")
    try:
        plan = study_plan()
        if args.dry_run:
            return 0
        from openai import OpenAI

        state = RESULTS / ".runtime" / STUDY
        state.mkdir(parents=True, exist_ok=True)
        with (state / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with OpenAI(api_key=load_run_key(), timeout=90, max_retries=0) as client:
                launch(plan, client, args.budget_usd, args.prices, args.cache_writes)
    except (OSError, ValueError, RuntimeError, sqlite3.Error, ManagerError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
