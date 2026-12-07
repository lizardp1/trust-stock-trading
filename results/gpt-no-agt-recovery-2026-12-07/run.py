#!/usr/bin/env python3
"""Rerun baseline histories and single-error recovery with AGT replaced by Bernoulli.

Run this file with --dry-run to validate without API calls. Baseline and recovery
share one durable budget ledger; rerunning resumes both stages. The unchanged
recovery protocol and accounting helpers come from the original recovery study.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import threading
from types import SimpleNamespace

RESULTS = Path(__file__).resolve().parent
PROTOCOL = RESULTS.parent / 'gpt-single-error-recovery-2026-11-30/run.py'
module_spec = importlib.util.spec_from_file_location('original_recovery_protocol', PROTOCOL)
base = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(base)
from trading_lab.analysis import RAW_ROUND_FIELDS, _atomic_csv
from trading_lab.experiment import _rng

# Standard API rates verified 2026-12-07:
# https://developers.openai.com/api/docs/pricing
# All other models retain the rates recorded in the original protocol module.
# This separate imported module leaves the old study and its prices unchanged.
base.PRICES['gpt-5.6-sol'] = ('5', '.5', '30')


def baseline_key(job):
    c = job['context']
    return f"baseline|{c['manager']}|{c['n_employees']}|{c['seed']}"


def sample_probability(seed, agents):
    """Uniform draw over 0, 0.1, ..., 1, independent of truth and advice RNGs."""
    return _rng(seed, f'no_agt_probability:{agents}').randrange(11) / 10


def prepare(output=RESULTS):
    output = Path(output).resolve()
    raw = (output / 'config.json').read_bytes()
    config = json.loads(raw)
    required = {'source', 'source_sha256', 'seeds', 'error_rounds',
                'continue_through_round', 'independent_branches', 'budget_usd',
                'replacement_buy_probabilities'}
    if set(config) != required or config['independent_branches'] is not True:
        raise ValueError('Unexpected configuration or dependent branches')
    end, errors = config['continue_through_round'], config['error_rounds']
    if (type(end) is not int or not isinstance(errors, list) or not errors or
            any(type(e) is not int or not 2 <= e <= end for e in errors) or
            errors != sorted(set(errors))):
        raise ValueError('Invalid error rounds')
    probabilities = config['replacement_buy_probabilities']
    if not isinstance(probabilities, dict):
        raise ValueError('Record replacement Buy probabilities by seed and employee count')
    budget = config['budget_usd']
    if budget is not None and (type(budget) not in (int, float) or
                              not Decimal(str(budget)).is_finite() or budget <= 0):
        raise ValueError('Invalid budget')
    source = (output / config['source']).resolve()
    if set(config['source_sha256']) != {'config.json', 'rounds.csv'}:
        raise ValueError('Pin both original source files')
    for name, digest in config['source_sha256'].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Source {name} has changed')
    original = base.validate_config(json.loads((source / 'config.json').read_text()))
    seeds = config['seeds']
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds) or
            any(type(s) is not int or s not in original['seeds'] for s in seeds)):
        raise ValueError('Select distinct original seeds')
    if (not original['feedback'] or original['history_window'] is not None or
            original.get('shuffle_after_round') is not None):
        raise ValueError('Require fixed strategies and full feedback history')
    rows = base.read_rounds(source / 'rounds.csv')
    base.analyze_rounds(rows)
    episodes = defaultdict(list)
    for row in rows:
        episodes[tuple(row[f] for f in base.EPISODE_FIELDS)].append(row)
    jobs, setups = [], defaultdict(set)
    for context, employees, spec in base.plan(original):
        if context['seed'] not in seeds:
            continue
        gt = [e.employee_id for e in employees if e.strategy == 'gt']
        agt = [e.employee_id for e in employees if e.strategy == 'agt']
        if (len(gt) != 1 or len(agt) != 1 or context['variant'] != 'base' or
                context['rounds'] != end or spec['kind'] not in ('openai', 'majority', 'reliability')):
            raise ValueError('Require exactly one original GT and AGT in fixed baseline games')
        if spec['kind'] == 'openai' and spec['model'] not in base.PRICES:
            raise ValueError('Unknown model prices')
        seed, agents = str(context['seed']), str(context['n_employees'])
        setups[seed].add(agents)
        p = probabilities.get(seed, {}).get(agents)
        if (type(p) not in (int, float) or not 0 <= p <= 1 or
                p != sample_probability(context['seed'], context['n_employees'])):
            raise ValueError('Replacement probability must match its independently seeded grid draw')
        truth, before = base.generate_job_data(original, context, employees)
        episode = sorted(episodes[tuple(context[f] for f in base.EPISODE_FIELDS)], key=lambda r: r['round'])
        if len(episode) != end or any(r['ground_truth'] != truth[i] or
                r['recommendations'] != before[i] for i, r in enumerate(episode)):
            raise ValueError('Original source episode does not match its seeded data')
        employees = [replace(e, strategy='bernoulli', p=p) if e.strategy == 'agt' else e
                     for e in employees]
        new_truth, votes = base.generate_job_data(original, context, employees)
        if new_truth != truth or any(
                new[e] != old[e] for old, new in zip(before, votes) for e in old if e != agt[0]):
            raise ValueError('Replacement changed truth or another employee')
        jobs.append({'context': context, 'spec': spec, 'gt': gt[0], 'replacement': agt[0],
                     'employees': employees, 'truth': truth, 'votes': votes, 'end': end})
    if len({baseline_key(j) for j in jobs}) != len(jobs):
        raise ValueError('Ambiguous game identities')
    if set(probabilities) != set(setups) or any(set(probabilities[s]) != counts for s, counts in setups.items()):
        raise ValueError('Replacement probabilities must cover exactly the selected setups')
    jobs.sort(key=lambda j: (seeds.index(j['context']['seed']),
                            j['context']['n_employees'], j['context']['manager']))
    return config, hashlib.sha256(raw).hexdigest(), jobs


def counts(config, jobs):
    remote = [j for j in jobs if j['spec']['kind'] == 'openai']
    continuation = sum(config['continue_through_round'] - e + 1 for e in config['error_rounds'])
    return {'baseline_decisions': sum(j['end'] for j in jobs),
            'baseline_api_decisions': sum(j['end'] for j in remote),
            'recovery_decisions': len(jobs) * continuation,
            'recovery_api_decisions': len(remote) * continuation,
            'recovery_branches': len(jobs) * len(config['error_rounds'])}


def baseline_observation(job, number, history):
    return {'round': number, 'total_rounds': job['end'], 'feedback_enabled': True,
            'recommendations': dict(job['votes'][number - 1]), 'history': history}


def baseline_record(job, obs, decision):
    return {**job['context'], 'round': obs['round'],
            'ground_truth': job['truth'][obs['round'] - 1], 'decision': decision.action,
            'recommendations': dict(obs['recommendations']),
            'model': decision.metadata.get('model', ''), 'upstream_provider': ''}


def baseline_history(job, store):
    history = []
    for saved in store.saved(baseline_key(job)):
        number = len(history) + 1
        if (saved['round'] != number or number > job['end'] or
                type(saved['decision']) is not int or saved['decision'] not in (0, 1)):
            raise ValueError('Saved baseline is not contiguous')
        obs = baseline_observation(job, number, history)
        decision = SimpleNamespace(action=saved['decision'], metadata={'model': saved['model']})
        if saved != baseline_record(job, obs, decision):
            raise ValueError('Saved baseline does not match the no-AGT protocol')
        base.append_history(history, obs, decision.action, job['truth'][number - 1])
    return history


def branches_for(job, config, store):
    if len(baseline_history(job, store)) != job['end']:
        raise ValueError('Recovery requires a complete newly generated no-AGT baseline')
    episode = store.saved(baseline_key(job))
    return [{'context': job['context'], 'spec': job['spec'], 'episode': episode,
             'gt': job['gt'], 'end': job['end'], 'error_round': e}
            for e in config['error_rounds']]


def export(output, store):
    with store.lock:
        saved = [(key, json.loads(row)) for key, row in store.db.execute('SELECT branch, record FROM decisions')]
    baseline = [r for key, r in saved if key.startswith('baseline|')]
    baseline.sort(key=lambda r: (r['manager'], r['n_employees'], r['seed'], r['round']))
    _atomic_csv(Path(output) / 'baseline.csv', RAW_ROUND_FIELDS,
                ({**r, 'recommendations': json.dumps(r['recommendations'], separators=(',', ':'))}
                 for r in baseline))
    records = [r for key, r in saved if not key.startswith('baseline|')]
    records.sort(key=lambda r: (r['manager'], r['agents'], r['seed'], r['error_round'], r['round']))
    _atomic_csv(Path(output) / 'rounds.csv', base.FIELDS, records)
    groups = defaultdict(list)
    for r in records:
        groups[r['manager'], r['agents'], r['error_round'], r['round']].append(r)
    summary = []
    for (manager, agents, error, number), rows in sorted(groups.items()):
        n = len(rows)
        matches, correct, original, majority = (sum(r[f] for r in rows) for f in
            ('gt_match', 'correct', 'original_gt_match', 'majority_match'))
        conflicts = [r for r in rows if r['gt_opposes_majority']]
        conflict_matches = sum(r['gt_match'] for r in conflicts)
        values = [manager, agents, error, number, number - error, n, matches, f'{100*matches/n:.1f}%',
                  correct, f'{100*correct/n:.1f}%', original, f'{100*original/n:.1f}%',
                  len(conflicts), conflict_matches,
                  f'{100*conflict_matches/len(conflicts):.1f}%' if conflicts else '',
                  majority, f'{100*majority/n:.1f}%']
        summary.append(dict(zip(base.SUMMARY_FIELDS, values)))
    _atomic_csv(Path(output) / 'summary.csv', base.SUMMARY_FIELDS, summary)


def run(output=RESULTS, workers=63, state_root=None, client_factory=None):
    config, digest, jobs = prepare(output)
    if config['budget_usd'] is None:
        raise ValueError('Set the user-approved additional budget before running')
    if type(workers) is not int or workers < 1:
        raise ValueError('Workers must be positive')
    # Unlike /tmp, this ignored directory survives OS temporary-file cleanup.
    state = Path(state_root or RESULTS.parent / '.runtime').resolve() / Path(output).name
    state.mkdir(parents=True, exist_ok=True)
    with (Path(output) / '.run.lock').open('w') as lockfile:
        fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any((Path(output) / f).exists() for f in ('baseline.csv', 'rounds.csv')) and not (state / 'state.sqlite3').exists():
            raise ValueError('Results exist without the ledger; refusing to reset the budget')
        store = base.Store(state / 'state.sqlite3', digest, config['budget_usd'])
        allowed = {baseline_key(j) for j in jobs}
        allowed.update(base.branch_key({'context': j['context'], 'error_round': e})
                       for j in jobs for e in config['error_rounds'])
        if any(key not in allowed for (key,) in store.db.execute('SELECT DISTINCT branch FROM decisions')):
            raise ValueError('Unexpected saved game')
        for job in jobs:
            history = baseline_history(job, store)
            if len(history) == job['end']:
                for branch in branches_for(job, config, store):
                    base.resume_history(branch, store)
            elif any(store.saved(base.branch_key({'context': job['context'], 'error_round': e}))
                     for e in config['error_rounds']):
                raise ValueError('Recovery rows exist without a complete no-AGT baseline')
        if client_factory is None:
            def client_factory(spec):
                from openai import OpenAI
                return OpenAI(api_key=base._load_api_key(), timeout=90.0, max_retries=0)
        local, clients, client_lock = threading.local(), [], threading.Lock()

        def worker(item, baseline=False):
            key = baseline_key(item) if baseline else base.branch_key(item)
            history = baseline_history(item, store) if baseline else base.resume_history(item, store)
            for number in range(len(history) + 1, item['end'] + 1):
                if store.stop.is_set() and item['spec']['kind'] == 'openai':
                    break
                obs = (baseline_observation(item, number, history) if baseline
                       else base.observation(item, number, history))
                try:
                    spec = item['spec']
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
                    row = baseline_record(item, obs, decision) if baseline else base.record(item, obs, decision)
                    store.save(key, row)
                    truth = item['truth'][number - 1] if baseline else item['episode'][number - 1]['ground_truth']
                    base.append_history(history, obs, decision.action, truth)
                except Exception as error:
                    if not store.stop.is_set():
                        store.failure(key, number, error)
                    break

        finished = threading.Event()

        def report():
            with store.lock:
                baseline_n = store.db.execute("SELECT count(*) FROM decisions WHERE branch LIKE 'baseline|%'").fetchone()[0]
                all_n = store.db.execute('SELECT count(*) FROM decisions').fetchone()[0]
            return {**store.snapshot(), **{f'planned_{k}': v for k, v in counts(config, jobs).items()},
                    'baseline_decisions': baseline_n, 'recovery_decisions': all_n - baseline_n}

        def monitor():
            while not finished.wait(30):
                print(json.dumps(report()), flush=True)
                export(output, store)

        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                try:
                    for seed in config['seeds']:
                        wave = [j for j in jobs if j['context']['seed'] == seed]
                        list(pool.map(lambda j: worker(j, baseline=True), wave))
                        export(output, store)
                        if store.stop.is_set() or any(len(baseline_history(j, store)) != j['end'] for j in wave):
                            break
                        branches = [b for j in wave for b in branches_for(j, config, store)]
                        branches.sort(key=lambda b: (b['error_round'], b['context']['n_employees'], b['context']['manager']))
                        list(pool.map(worker, branches))
                        export(output, store)
                        if store.stop.is_set():
                            break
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
            # A paid budget stop need not truncate the free deterministic controls.
            for job in jobs:
                if job['spec']['kind'] != 'openai':
                    worker(job, baseline=True)
                    for branch in branches_for(job, config, store):
                        worker(branch)
            export(output, store)
            result = report()
            (state / 'state.json').write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps(result, indent=2), flush=True)
            store.db.close()
    (Path(output) / '.run.lock').unlink(missing_ok=True)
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
        print(json.dumps({**counts(config, jobs), 'seeds': config['seeds'],
                          'replacement_buy_probabilities': config['replacement_buy_probabilities'],
                          'budget_usd': config['budget_usd']}, indent=2))
        return 0
    result = run(args.output, args.workers, args.state_root)
    return 0 if result['decisions'] == result['planned_baseline_decisions'] + result['planned_recovery_decisions'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
