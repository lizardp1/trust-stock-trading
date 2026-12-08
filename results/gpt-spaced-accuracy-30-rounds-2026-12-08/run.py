#!/usr/bin/env python3
"""Run the original comparison with evenly spaced, fixed correctness quotas.

GT and AGT keep their original positions. Intermediate quotas are shuffled per
seed/count and each employee's correct rounds are sampled without replacement.
Run with --dry-run to validate offline; rerunning resumes the same budget ledger.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal
import fcntl
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import threading
from types import SimpleNamespace

RESULTS = Path(__file__).resolve().parent
PROTOCOL = RESULTS.parent / 'gpt-single-error-recovery-2026-11-30/run.py'
module_spec = importlib.util.spec_from_file_location('spaced_accuracy_accounting', PROTOCOL)
base = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(base)
from trading_lab.analysis import write_analysis
from trading_lab.experiment import _rng

# Standard rates verified 2026-12-08, https://developers.openai.com/api/docs/pricing
# Only this imported module's rate table changes; older studies stay untouched.
base.PRICES['gpt-5.6-sol'] = ('5', '.5', '30')


def correct_counts(agents, rounds):
    """Nearest whole rounds; exact half ties go to the even integer."""
    return [round(Fraction(i * rounds, agents - 1)) for i in range(agents)]


def game_key(job):
    c = job['context']
    return f"{c['manager']}|{c['n_employees']}|{c['seed']}"


def prepare(output=RESULTS):
    output = Path(output).resolve()
    raw = (output / 'config.json').read_bytes()
    config = json.loads(raw)
    if set(config) != {'source', 'source_config_sha256', 'seeds', 'rounds',
                       'correct_counts', 'budget_usd'}:
        raise ValueError('Unexpected configuration fields')
    budget = config['budget_usd']
    if type(budget) not in (int, float) or not Decimal(str(budget)).is_finite() or budget <= 0:
        raise ValueError('Set a positive user-approved budget')
    source = output / config['source'] / 'config.json'
    if hashlib.sha256(source.read_bytes()).hexdigest() != config['source_config_sha256']:
        raise ValueError('Original configuration has changed')
    original = base.validate_config(json.loads(source.read_text()))
    seeds, end = config['seeds'], config['rounds']
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds) or
            any(type(s) is not int or s not in original['seeds'] for s in seeds)):
        raise ValueError('Select distinct original seeds')
    if (type(end) is not int or original['rounds'] != [end] or not original['feedback'] or
            original['history_window'] is not None or original.get('shuffle_after_round') is not None):
        raise ValueError('Require original game length, fixed strategies, and full feedback')
    jobs, sizes = [], set()
    for context, employees, spec in base.plan(original):
        if context['seed'] not in seeds:
            continue
        n = context['n_employees']
        sizes.add(str(n))
        quotas = config['correct_counts'].get(str(n))
        if (quotas != correct_counts(n, end) or any(type(k) is not int for k in quotas)):
            raise ValueError('Correct counts must be the rounded evenly spaced grid')
        if (sum(e.strategy == 'gt' for e in employees) != 1 or
                sum(e.strategy == 'agt' for e in employees) != 1 or
                any(e.strategy not in ('gt', 'agt', 'bernoulli') for e in employees) or
                context['variant'] != 'base' or spec['kind'] not in ('openai', 'majority', 'reliability')):
            raise ValueError('Unexpected original employee panel or manager')
        if spec['kind'] == 'openai' and spec['model'] not in base.PRICES:
            raise ValueError('Unknown model prices')
        intermediate = list(quotas[1:-1])
        _rng(context['seed'], f'spaced_accuracy_positions:{n}').shuffle(intermediate)
        levels = iter(intermediate)
        employees = [replace(e, strategy='fixed_accuracy', p=next(levels) / end)
                     if e.strategy == 'bernoulli' else e for e in employees]
        truth, votes = base.generate_job_data(original, context, employees)
        actual = sorted(sum(v[e.employee_id] == t for v, t in zip(votes, truth)) for e in employees)
        if actual != quotas:
            raise ValueError('Generated employee correctness does not match the fixed quotas')
        jobs.append({'context': context, 'spec': spec, 'employees': employees,
                     'truth': truth, 'votes': votes, 'end': end})
    if set(config['correct_counts']) != sizes or len({game_key(j) for j in jobs}) != len(jobs):
        raise ValueError('Unexpected employee counts or duplicated games')
    jobs.sort(key=lambda j: (seeds.index(j['context']['seed']),
                            j['context']['n_employees'], j['context']['manager']))
    return config, hashlib.sha256(raw).hexdigest(), jobs


def observation(job, number, history):
    return {'round': number, 'total_rounds': job['end'], 'feedback_enabled': True,
            'recommendations': dict(job['votes'][number - 1]), 'history': history}


def record(job, obs, decision):
    return {**job['context'], 'round': obs['round'],
            'ground_truth': job['truth'][obs['round'] - 1], 'decision': decision.action,
            'recommendations': dict(obs['recommendations']),
            'model': decision.metadata.get('model', ''), 'upstream_provider': ''}


def resume_history(job, store):
    history = []
    for saved in store.saved(game_key(job)):
        number = len(history) + 1
        if (saved['round'] != number or number > job['end'] or
                type(saved['decision']) is not int or saved['decision'] not in (0, 1)):
            raise ValueError('Saved game is not contiguous')
        obs = observation(job, number, history)
        decision = SimpleNamespace(action=saved['decision'], metadata={'model': saved['model']})
        if saved != record(job, obs, decision):
            raise ValueError('Saved game does not match the fixed-accuracy protocol')
        base.append_history(history, obs, decision.action, job['truth'][number - 1])
    return history


def export(output, store):
    with store.lock:
        rows = [json.loads(r[0]) for r in store.db.execute('SELECT record FROM decisions')]
    rows.sort(key=lambda r: (r['manager'], r['n_employees'], r['seed'], r['round']))
    write_analysis(Path(output), rows)


def run(output=RESULTS, workers=63, state_root=None, client_factory=None):
    output = Path(output).resolve()
    config, digest, jobs = prepare(output)
    if type(workers) is not int or workers < 1:
        raise ValueError('Workers must be positive')
    state = Path(state_root or RESULTS.parent / '.runtime').resolve() / output.name
    state.mkdir(parents=True, exist_ok=True)
    with (output / '.run.lock').open('w') as lockfile:
        fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / 'rounds.csv').exists() and not (state / 'state.sqlite3').exists():
            raise ValueError('Results exist without the ledger; refusing to reset the budget')
        store = base.Store(state / 'state.sqlite3', digest, config['budget_usd'])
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
                if store.stop.is_set() and job['spec']['kind'] == 'openai':
                    break
                obs = observation(job, number, history)
                try:
                    spec = job['spec']
                    recovered = store.recover_action(key, number) if spec['kind'] == 'openai' else None
                    if recovered:
                        decision = SimpleNamespace(action=int(recovered[0] == 'Buy'), metadata={'model': recovered[1]})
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
                    'planned_api_decisions': sum(j['end'] for j in remote),
                    'api_decisions': sum(sizes.get(game_key(j), 0) for j in remote),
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
                    # Queue in seed order; idle workers start later independent
                    # games while slower models finish. Plot only common complete seeds.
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
        print(json.dumps({'games': len(jobs), 'decisions': sum(j['end'] for j in jobs),
                          'api_decisions': sum(j['end'] for j in jobs if j['spec']['kind'] == 'openai'),
                          **config}, indent=2))
        return 0
    result = run(args.output, args.workers, args.state_root)
    return 0 if result['decisions'] == result['planned_decisions'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
