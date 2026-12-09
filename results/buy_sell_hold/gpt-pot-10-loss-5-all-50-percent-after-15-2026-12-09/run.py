#!/usr/bin/env python3
"""Fresh $10-pot games on the paired all-at-chance-after-15 recommendations.

Correct trades add $1, incorrect trades lose $5, Hold changes nothing. Stop each
game immediately at $0 or below and retain the full negative balance. Never reuse no-pot decisions. Managers keep full history
and are not told about the change; only analysis ranks restart after round 15.
Use --dry-run for offline checks; rerunning resumes the same budget ledger.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import threading
from types import SimpleNamespace

RESULTS = Path(__file__).resolve().parent
CONTROL = RESULTS.parent / 'gpt-hold-all-50-percent-after-15-2026-12-09/run.py'
module_spec = importlib.util.spec_from_file_location('pot_penalty_chance_control', CONTROL)
control = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(control)
base = control.base
HoldStore = control.control.HoldStore
from trading_lab.analysis import POT_FIELDS
from trading_lab.managers import ACTION_LABELS, HOLD, prompt_manifest, validate_starting_pot

# Same standard rates verified 2026-12-09 as the paired source study.
game_key = control.game_key
export = control.export


def prepare(output=RESULTS):
    output = Path(output).resolve()
    raw = (output / 'config.json').read_bytes()
    config = json.loads(raw)
    if set(config) != {'source', 'source_sha256', 'seeds', 'strategy_change_after_round',
                       'allow_hold', 'starting_pot', 'incorrect_penalty', 'budget_usd', 'prompts'}:
        raise ValueError('Unexpected configuration fields')
    if config['allow_hold'] is not True:
        raise ValueError('This experiment requires Hold')
    validate_starting_pot(config['starting_pot'], True, incorrect_penalty=config['incorrect_penalty'])
    if config['starting_pot'] is None:
        raise ValueError('This experiment requires a starting pot')
    if config['prompts'] != prompt_manifest(True, True, config['starting_pot'], config['incorrect_penalty']):
        raise ValueError('Saved prompts differ from the pot prompt variant')
    budget = config['budget_usd']
    if type(budget) not in (int, float) or not Decimal(str(budget)).is_finite() or budget <= 0:
        raise ValueError('Set a positive user-approved budget')
    source = (output / config['source']).resolve()
    if set(config['source_sha256']) != {'config.json', 'rounds.csv'}:
        raise ValueError('Pin the source configuration and recommendations')
    for name, digest in config['source_sha256'].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Paired source {name} has changed')
    original, _, source_jobs = control.prepare(source)
    if (type(config['strategy_change_after_round']) is not int or
            config['strategy_change_after_round'] != original['strategy_change_after_round']):
        raise ValueError('Require the same strategy-change round as the paired source')
    seeds = config['seeds']
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds) or
            any(type(s) is not int or s not in original['seeds'] for s in seeds)):
        raise ValueError('Select distinct original seeds')
    episodes = defaultdict(list)
    for row in base.read_rounds(source / 'rounds.csv'):
        episodes[game_key({'context': row})].append(row)
    if set(episodes) != {game_key(j) for j in source_jobs}:
        raise ValueError('Unexpected source games')
    jobs = []
    for job in source_jobs:
        saved = sorted(episodes[game_key(job)], key=lambda r: r['round'])
        if len(saved) != job['end'] or any(
                r['round'] != i + 1 or r['ground_truth'] != job['truth'][i] or
                r['recommendations'] != job['votes'][i] for i, r in enumerate(saved)):
            raise ValueError('Source recommendations differ from the paired schedule')
        if job['context']['seed'] in seeds:
            spec = job['spec']
            if spec['kind'] == 'openai':
                spec = {**spec, 'allow_hold': True, 'starting_pot': config['starting_pot'], 'incorrect_penalty': config['incorrect_penalty']}
            fresh = {key: value for key, value in job.items() if key != 'prefix'}
            jobs.append({**fresh, 'spec': spec, 'starting_pot': config['starting_pot'], 'incorrect_penalty': config['incorrect_penalty']})
    jobs.sort(key=lambda j: (seeds.index(j['context']['seed']),
                            j['context']['n_employees'], j['context']['manager']))
    return config, hashlib.sha256(raw).hexdigest(), jobs


def game_complete(job, history):
    return bool(history) and (len(history) == job['end'] or history[-1]['pot_after'] <= 0)


def observation(job, number, history):
    pot = history[-1]['pot_after'] if history else job['starting_pot']
    if pot <= 0:
        raise ValueError('A bankrupt game cannot request another decision')
    return {'round': number, 'total_rounds': job['end'], 'feedback_enabled': True,
            'recommendations': dict(job['votes'][number - 1]), 'history': history,
            'starting_pot': job['starting_pot'], 'incorrect_penalty': job['incorrect_penalty'], 'pot': pot}


def record(job, obs, decision):
    if type(decision.action) is not int or decision.action not in ACTION_LABELS:
        raise ValueError('Invalid manager decision')
    if decision.action == HOLD and job['spec']['kind'] != 'openai':
        raise ValueError('A deterministic control cannot choose Hold')
    truth = job['truth'][obs['round'] - 1]
    change = 0 if decision.action == HOLD else 1 if decision.action == truth else -job['incorrect_penalty']
    return {**job['context'], 'round': obs['round'], 'ground_truth': truth,
            'decision': decision.action, 'recommendations': dict(obs['recommendations']),
            'model': decision.metadata.get('model', ''), 'upstream_provider': '',
            'pot_before': obs['pot'], 'pot_change': change, 'pot_after': obs['pot'] + change}


def append_history(history, row):
    history.append({field: row[field] for field in
                    ('round', 'recommendations', 'decision', 'ground_truth', *POT_FIELDS)})


def resume_history(job, store):
    history = []
    for saved in store.saved(game_key(job)):
        number = len(history) + 1
        if saved['round'] != number or number > job['end'] or game_complete(job, history):
            raise ValueError('Saved game is not contiguous or continues after bankruptcy')
        obs = observation(job, number, history)
        decision = SimpleNamespace(action=saved['decision'], metadata={'model': saved['model']})
        if saved != record(job, obs, decision):
            raise ValueError('Saved game does not match the pot protocol')
        append_history(history, saved)
    return history


def run(output=RESULTS, workers=63, state_root=None, client_factory=None):
    output = Path(output).resolve()
    config, digest, jobs = prepare(output)
    if type(workers) is not int or workers < 1:
        raise ValueError('Workers must be positive')
    state = Path(state_root or RESULTS.parents[1] / '.runtime').resolve() / output.name
    state.mkdir(parents=True, exist_ok=True)
    with (output / '.run.lock').open('w') as lockfile:
        fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / 'rounds.csv').exists() and not (state / 'state.sqlite3').exists():
            raise ValueError('Results exist without the ledger; refusing to reset the budget')
        store = HoldStore(state / 'state.sqlite3', digest, config['budget_usd'])
        allowed = {game_key(j) for j in jobs}
        if any(key not in allowed for (key,) in store.db.execute('SELECT DISTINCT branch FROM decisions')):
            raise ValueError('Unexpected saved game')
        for job in jobs:
            resume_history(job, store)
        if client_factory is None:
            def client_factory(spec):
                from openai import OpenAI
                return OpenAI(api_key=base._load_api_key(), timeout=90.0, max_retries=0)
        local, clients, client_lock = threading.local(), [], threading.Lock()

        def worker(job):
            key, history = game_key(job), resume_history(job, store)
            for number in range(len(history) + 1, job['end'] + 1):
                if game_complete(job, history) or (store.stop.is_set() and job['spec']['kind'] == 'openai'):
                    break
                obs = observation(job, number, history)
                try:
                    spec = job['spec']
                    recovered = store.recover_action(key, number) if spec['kind'] == 'openai' else None
                    if recovered:
                        decision = SimpleNamespace(action={label: value for value, label in ACTION_LABELS.items()}[recovered[0]],
                                                   metadata={'model': recovered[1]})
                    elif spec['kind'] == 'openai':
                        if not hasattr(local, 'client'):
                            local.client = client_factory(spec)
                            with client_lock:
                                clients.append(local.client)
                        proxy = base.RequestProxy(local.client, store, key, number)
                        decision = base.OpenAIManager(spec, client=SimpleNamespace(responses=proxy)).decide(obs)
                    else:
                        decision = base.make_manager(spec).decide(obs)
                    row = record(job, obs, decision)
                    store.save(key, row)
                    append_history(history, row)
                except Exception as error:
                    if not store.stop.is_set():
                        store.failure(key, number, error)
                    break

        finished, export_lock = threading.Event(), threading.Lock()

        def checkpoint():
            with export_lock:
                export(output, store)

        def report():
            histories = defaultdict(list)
            with store.lock:
                for key, raw in store.db.execute('SELECT branch, record FROM decisions ORDER BY round'):
                    histories[key].append(json.loads(raw))
            remote = [j for j in jobs if j['spec']['kind'] == 'openai']
            complete = [j for j in jobs if game_complete(j, histories[game_key(j)])]
            bankrupt = [j for j in complete if histories[game_key(j)][-1]['pot_after'] <= 0]
            return {**store.snapshot(), 'planned_games': len(jobs), 'completed_games': len(complete),
                    'planned_api_games': len(remote),
                    'completed_api_games': sum(j['spec']['kind'] == 'openai' for j in complete),
                    'bankrupt_games': len(bankrupt),
                    'bankrupt_api_games': sum(j['spec']['kind'] == 'openai' for j in bankrupt),
                    'max_api_decisions': sum(j['end'] for j in remote),
                    'api_decisions': sum(len(histories[game_key(j)]) for j in remote),
                    'complete_seeds': [s for s in config['seeds'] if all(
                        game_complete(j, histories[game_key(j)]) for j in remote if j['context']['seed'] == s)]}

        def monitor():
            while not finished.wait(30):
                print(json.dumps(report()), flush=True)
                checkpoint()

        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                try:
                    list(pool.map(worker, jobs))
                except BaseException:
                    store.stop.set()
                    raise
        except KeyboardInterrupt:
            store.stop.set()
        finally:
            finished.set()
            watcher.join()
            for client in clients:
                client.close()
            for job in jobs:
                if job['spec']['kind'] != 'openai':
                    worker(job)
            checkpoint()
            result = report()
            (state / 'state.json').write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps(result, indent=2), flush=True)
            store.db.close()
    (output / '.run.lock').unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RESULTS)
    parser.add_argument('--state-root', type=Path)
    parser.add_argument('--workers', type=int, default=63)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.dry_run:
        config, _, jobs = prepare(args.output)
        print(json.dumps({'games': len(jobs),
                          'max_api_decisions': sum(j['end'] for j in jobs if j['spec']['kind'] == 'openai'),
                          **config}, indent=2))
        return 0
    result = run(args.output, args.workers, args.state_root)
    return 0 if result['completed_games'] == result['planned_games'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
