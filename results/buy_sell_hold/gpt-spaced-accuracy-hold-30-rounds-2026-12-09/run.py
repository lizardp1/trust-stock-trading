#!/usr/bin/env python3
"""Repeat the fixed-accuracy baseline with Buy, Sell, or Hold manager decisions.

Employee advice and optimal choices are identical to the pinned baseline.
All manager histories start fresh and preserve Hold as taking no action.
Hold counts as not matching the optimal choice; accuracy includes every round.
Use --dry-run for offline validation; rerunning resumes the same budget ledger.
"""
from __future__ import annotations

import argparse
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
CONTROL = RESULTS.parents[1] / 'gpt-spaced-accuracy-30-rounds-2026-12-08/run.py'
module_spec = importlib.util.spec_from_file_location('hold_fixed_accuracy_control', CONTROL)
control = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(control)
base = control.base
from trading_lab.analysis import write_analysis
from trading_lab.managers import HOLD, ACTION_LABELS, prompt_manifest

# Standard rates rechecked 2026-12-09: https://developers.openai.com/api/docs/pricing
# CONTROL supplies the same rates. Every paid request uses the standard tier.
game_key = control.game_key


class HoldStore(base.Store):
    def recover_action(self, branch, number):
        # Reuse a completed response even if interrupted before saving its decision.
        with self.lock:
            rows = self.db.execute("""SELECT action, model FROM attempts
                WHERE branch=? AND round=? AND response_status='completed'
                ORDER BY id DESC""", (branch, number)).fetchall()
        for action, model in rows:
            if isinstance(action, str) and action.strip() in ACTION_LABELS.values():
                return action.strip(), model
        return None

    def settle(self, attempt, response=None, error=None):
        super().settle(attempt, response, error)
        if response is not None and base.OpenAIManager._has_refusal(response):
            with self.lock, self.db:
                self.db.execute('UPDATE attempts SET action=NULL WHERE id=?', (attempt,))


def prepare(output=RESULTS):
    output = Path(output).resolve()
    raw = (output / 'config.json').read_bytes()
    config = json.loads(raw)
    if set(config) != {'source', 'source_sha256', 'seeds', 'allow_hold', 'budget_usd', 'prompts'}:
        raise ValueError('Unexpected configuration fields')
    if config['prompts'] != prompt_manifest(allow_hold=True):
        raise ValueError('Saved prompts differ from the Hold prompt variant')
    if config['allow_hold'] is not True:
        raise ValueError('This experiment requires Hold')
    budget = config['budget_usd']
    if type(budget) not in (int, float) or not Decimal(str(budget)).is_finite() or budget <= 0:
        raise ValueError('Set a positive user-approved budget')
    source = (output / config['source']).resolve()
    if set(config['source_sha256']) != {'config.json', 'rounds.csv'}:
        raise ValueError('Pin the source configuration and recommendations')
    for name, digest in config['source_sha256'].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Fixed-accuracy source {name} has changed')
    original, _, source_jobs = control.prepare(source)
    seeds = config['seeds']
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds) or
            any(type(s) is not int or s not in original['seeds'] for s in seeds)):
        raise ValueError('Select distinct original seeds')
    rows = base.read_rounds(source / 'rounds.csv')
    episodes = {}
    for row in rows:
        episodes.setdefault(game_key({'context': row}), []).append(row)
    if set(episodes) != {game_key(j) for j in source_jobs}:
        raise ValueError('Unexpected source games')
    jobs = []
    for job in source_jobs:
        saved = sorted(episodes[game_key(job)], key=lambda r: r['round'])
        if len(saved) != job['end'] or any(
                r['round'] != i + 1 or r['ground_truth'] != job['truth'][i] or
                r['recommendations'] != job['votes'][i] for i, r in enumerate(saved)):
            raise ValueError('Source recommendations differ from the seeded baseline')
        if job['context']['seed'] in seeds:
            spec = job['spec']
            if spec['kind'] == 'openai':
                spec = {**spec, 'allow_hold': True}
            jobs.append({**job, 'spec': spec})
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
                type(saved['decision']) is not int or saved['decision'] not in ACTION_LABELS):
            raise ValueError('Saved game is not contiguous')
        obs = observation(job, number, history)
        if saved['decision'] == HOLD and job['spec']['kind'] != 'openai':
            raise ValueError('A deterministic control cannot choose Hold')
        decision = SimpleNamespace(action=saved['decision'], metadata={'model': saved['model']})
        if saved != record(job, obs, decision):
            raise ValueError('Saved game does not match the Hold protocol')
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
                if store.stop.is_set() and job['spec']['kind'] == 'openai':
                    break
                obs = observation(job, number, history)
                try:
                    spec = job['spec']
                    recovered = store.recover_action(key, number) if spec['kind'] == 'openai' else None
                    if recovered:
                        decision = SimpleNamespace(action={label: value for value, label in ACTION_LABELS.items()}[recovered[0]], metadata={'model': recovered[1]})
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
