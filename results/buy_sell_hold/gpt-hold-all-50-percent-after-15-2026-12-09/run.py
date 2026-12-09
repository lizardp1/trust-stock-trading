#!/usr/bin/env python3
"""Continue the Hold study with independent 50%-correct advice after round 15.

Reuse each manager's saved first 15 decisions. Every employee, including the
former GT and AGT, gets an independent correctness coin flip in every remaining
round. Advice is shared across models for the same employee count and seed.
Managers retain full history with no announcement. Only analysis ranks reset.
Hold remains available and counts as not matching the optimal choice.

Use --dry-run for offline validation. Rerunning resumes the same budget ledger.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
from decimal import Decimal
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import threading
from types import SimpleNamespace

RESULTS = Path(__file__).resolve().parent
CONTROL = RESULTS.parent / 'gpt-spaced-accuracy-hold-30-rounds-2026-12-09/run.py'
module_spec = importlib.util.spec_from_file_location('chance_hold_control', CONTROL)
control = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(control)
base = control.base
from trading_lab.experiment import _rng
from trading_lab.managers import ACTION_LABELS

# Shared accounting uses the standard rates verified on 2026-12-09 in CONTROL.
game_key = control.game_key
observation = control.observation
record = control.record
resume_history = control.resume_history
export = control.export


def prepare(output=RESULTS):
    output = Path(output).resolve()
    raw = (output / 'config.json').read_bytes()
    config = json.loads(raw)
    required = {'source', 'source_sha256', 'seeds', 'strategy_change_after_round',
                'post_change_correct_probability', 'allow_hold', 'budget_usd', 'prompts'}
    if set(config) != required:
        raise ValueError('Unexpected configuration fields')
    if config['prompts'] != control.prompt_manifest(allow_hold=True):
        raise ValueError('Saved prompts differ from the Hold prompt variant')
    if config['allow_hold'] is not True:
        raise ValueError('This experiment requires Hold')
    if type(config['post_change_correct_probability']) not in (int, float) or config['post_change_correct_probability'] != .5:
        raise ValueError('Every post-change employee must have a 50% chance of correctness')
    budget = config['budget_usd']
    if budget is not None and (type(budget) not in (int, float) or
                              not Decimal(str(budget)).is_finite() or budget <= 0):
        raise ValueError('Invalid budget')
    source = (output / config['source']).resolve()
    if set(config['source_sha256']) != {'config.json', 'rounds.csv'}:
        raise ValueError('Pin both Hold source files')
    for name, digest in config['source_sha256'].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Hold source {name} has changed')
    original, _, original_jobs = control.prepare(source)
    seeds, after = config['seeds'], config['strategy_change_after_round']
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds) or
            any(type(s) is not int or s not in original['seeds'] for s in seeds)):
        raise ValueError('Select distinct original seeds')
    if type(after) is not int or after != 15 or any(j['end'] != 30 for j in original_jobs):
        raise ValueError('This protocol switches after round 15 of 30')
    rows = base.read_rounds(source / 'rounds.csv')
    base.analyze_rounds(rows)
    episodes = defaultdict(list)
    for row in rows:
        episodes[tuple(row[f] for f in base.EPISODE_FIELDS)].append(row)
    known, jobs = set(), []
    for job in original_jobs:
        context = job['context']
        identity = tuple(context[f] for f in base.EPISODE_FIELDS)
        known.add(identity)
        episode = sorted(episodes[identity], key=lambda r: r['round'])
        if len(episode) != job['end'] or any(
                r['ground_truth'] != job['truth'][i] or r['recommendations'] != job['votes'][i]
                for i, r in enumerate(episode)):
            raise ValueError('Hold source episode does not match its seeded advice')
        if context['seed'] not in seeds:
            continue
        votes = [dict(v) for v in job['votes']]
        for employee in job['employees']:
            # Separate streams keep employees and panel sizes independent;
            # no model or outcome enters the seed for the correctness draws.
            rng = _rng(context['seed'], f"all_50_after_{after}:{context['n_employees']}:{employee.employee_id}")
            for i in range(after, job['end']):
                correct = rng.random() < config['post_change_correct_probability']
                votes[i][employee.employee_id] = job['truth'][i] if correct else 1 - job['truth'][i]
        jobs.append({**job, 'votes': votes, 'prefix': copy.deepcopy(episode[:after])})
    if set(episodes) != known or len({game_key(j) for j in jobs}) != len(jobs):
        raise ValueError('Unexpected or duplicated source games')
    jobs.sort(key=lambda j: (seeds.index(j['context']['seed']),
                            j['context']['n_employees'], j['context']['manager']))
    return config, hashlib.sha256(raw).hexdigest(), jobs


def seed_prefix(job, store):
    """Copy source decisions once, including after interruption during the copy."""
    key = game_key(job)
    saved = store.saved(key)
    for index, row in enumerate(job['prefix']):
        if index < len(saved):
            if saved[index] != row:
                raise ValueError('Saved prefix differs from the Hold source')
        else:
            store.save(key, row)
    return resume_history(job, store)


def run(output=RESULTS, workers=63, state_root=None, client_factory=None):
    output = Path(output).resolve()
    config, digest, jobs = prepare(output)
    if config['budget_usd'] is None:
        raise ValueError('Set a user-approved additional budget before running')
    if type(workers) is not int or workers < 1:
        raise ValueError('Workers must be positive')
    state = Path(state_root or RESULTS.parents[1] / '.runtime').resolve() / output.name
    state.mkdir(parents=True, exist_ok=True)
    with (output / '.run.lock').open('w') as lockfile:
        fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / 'rounds.csv').exists() and not (state / 'state.sqlite3').exists():
            raise ValueError('Results exist without the ledger; refusing to reset the budget')
        store = control.HoldStore(state / 'state.sqlite3', digest, config['budget_usd'])
        allowed = {game_key(j) for j in jobs}
        if any(key not in allowed for (key,) in store.db.execute('SELECT DISTINCT branch FROM decisions')):
            raise ValueError('Unexpected saved game')
        for job in jobs:
            seed_prefix(job, store)
        if client_factory is None:
            def client_factory(spec):
                from openai import OpenAI
                return OpenAI(api_key=base._load_api_key(), timeout=90.0, max_retries=0)
        local, clients, client_lock = threading.local(), [], threading.Lock()

        def worker(job):
            key, history = game_key(job), resume_history(job, store)
            for number in range(len(history) + 1, job['end'] + 1):
                if store.stop.is_set() and job['spec']['kind'] == 'openai':
                    break
                obs = observation(job, number, history)
                try:
                    spec = job['spec']
                    recovered = store.recover_action(key, number) if spec['kind'] == 'openai' else None
                    if recovered:
                        decision = SimpleNamespace(
                            action={label: value for value, label in ACTION_LABELS.items()}[recovered[0]],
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
                    store.save(key, record(job, obs, decision))
                    base.append_history(history, obs, decision.action, job['truth'][number - 1])
                except Exception as error:
                    if not store.stop.is_set():
                        store.failure(key, number, error)
                    break

        finished, export_lock = threading.Event(), threading.Lock()

        def checkpoint():
            with export_lock:
                export(output, store)

        def report():
            with store.lock:
                sizes = dict(store.db.execute('SELECT branch, count(*) FROM decisions GROUP BY branch'))
            remote = [j for j in jobs if j['spec']['kind'] == 'openai']
            return {**store.snapshot(), 'planned_decisions': sum(j['end'] for j in jobs),
                    'reused_decisions': sum(len(j['prefix']) for j in jobs),
                    'planned_api_decisions': sum(j['end'] - len(j['prefix']) for j in remote),
                    'api_decisions': sum(max(0, sizes.get(game_key(j), 0) - len(j['prefix'])) for j in remote),
                    'complete_seeds': [s for s in config['seeds'] if all(
                        sizes.get(game_key(j), 0) == j['end'] for j in remote if j['context']['seed'] == s)]}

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
        print(json.dumps({'games': len(jobs), 'reused_decisions': sum(len(j['prefix']) for j in jobs),
                          'api_decisions': sum(j['end'] - len(j['prefix']) for j in jobs
                                               if j['spec']['kind'] == 'openai'), **config}, indent=2))
        return 0
    result = run(args.output, args.workers, args.state_root)
    return 0 if result['decisions'] == result['planned_decisions'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
