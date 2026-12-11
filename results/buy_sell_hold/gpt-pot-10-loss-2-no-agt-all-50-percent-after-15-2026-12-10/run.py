#!/usr/bin/env python3
"""Run both no-AGT pot experiments under one combined spending cap.

With initial_accuracy configured, generate the spaced correctness quotas over
rounds 1-15, then replace the original AGT with a sampled 10%-90% fixed accuracy
over those same 15 rounds. Keep every post-change coin flip unchanged.
Older saved configurations without initial_accuracy retain their original
30-round-prefix schedule for historical analysis; new paid runs require it.
Both penalties use identical advice and fresh manager histories. Prompts stay
identical to the corresponding AGT experiment. Managers receive no switch notice.

Either experiment's run.py launches/resumes the pair. --dry-run makes no API calls.
The shared usage ledger lives in results/.runtime and prevents double spending.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import fcntl
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import threading
from types import SimpleNamespace

RESULTS = Path(__file__).resolve().parent
CONTROL = RESULTS.parent / 'gpt-hold-all-50-percent-after-15-2026-12-09/run.py'
module_spec = importlib.util.spec_from_file_location('paired_no_agt_chance_control', CONTROL)
control = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(control)
base, HoldStore = control.base, control.control.HoldStore
from trading_lab.analysis import POT_FIELDS, write_analysis
from trading_lab.experiment import Employee, _rng
from trading_lab.managers import ACTION_LABELS, HOLD, prompt_manifest, validate_starting_pot

# Standard rates rechecked on 2026-12-10 at https://developers.openai.com/api/docs/pricing.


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


def game_key(job):
    return f"{job['incorrect_penalty']}|{control.game_key(job)}"


def initial_accuracy_spec(after=15):
    counts = {str(n): [round(Fraction(i*after,n-1)) for i in range(n)] for n in (5,9,15)}
    return {'rounds':after, 'correct_counts':counts, 'rounding':'nearest_ties_to_even'}


def initial_schedule(job, accuracy):
    """Build exact first-phase quotas while preserving original employee positions."""
    votes = [dict(row) for row in job['votes']]
    if accuracy is None:
        return votes, list(job['employees'])
    after = accuracy['rounds']
    count, seed = job['context']['n_employees'], job['context']['seed']
    # Recover each position on the evenly spaced grid before its 30-round
    # quota was rounded. Scaling those rounded quotas would round twice.
    fixed = sorted((e for e in job['employees'] if e.strategy == 'fixed_accuracy'), key=lambda e:e.p)
    if len(fixed) != count-2 or len({e.p for e in fixed}) != len(fixed):
        raise ValueError('Require the original distinct spaced-accuracy employees')
    levels = {e.employee_id: index for index,e in enumerate(fixed,1)}
    employees = []
    for employee in job['employees']:
        if employee.strategy == 'fixed_accuracy':
            index = levels[employee.employee_id]
            quota = accuracy['correct_counts'][str(count)][index]
            correct = set(_rng(seed, f'initial_accuracy_{after}:{count}:{employee.employee_id}')
                          .sample(range(after), quota))
            for i in range(after):
                votes[i][employee.employee_id] = job['truth'][i] if i in correct else 1-job['truth'][i]
            employee = Employee(employee.employee_id, 'fixed_accuracy', float(Fraction(index,count-1)))
        employees.append(employee)
    return votes, employees


def prepare(output=RESULTS):
    output = Path(output).resolve()
    raw = (output / 'config.json').read_bytes()
    config = json.loads(raw)
    expected = {'source', 'source_sha256', 'seeds', 'strategy_change_after_round',
                'allow_hold', 'starting_pot', 'incorrect_penalty', 'prompts',
                'combined_budget_usd', 'budget_group', 'paired_experiment', 'replacement'}
    if set(config) not in (expected, expected | {'initial_accuracy'}):
        raise ValueError('Unexpected configuration fields')
    if config['allow_hold'] is not True or config['starting_pot'] != 10:
        raise ValueError('This pair requires Hold and a $10 starting pot')
    loss = config['incorrect_penalty']
    validate_starting_pot(config['starting_pot'], True, incorrect_penalty=loss)
    if loss not in (2, 5):
        raise ValueError('This pair compares $2 and $5 losses')
    if config['prompts'] != prompt_manifest(True, True, 10, loss):
        raise ValueError('Saved prompts differ from the corresponding pot variant')
    cap = config['combined_budget_usd']
    if cap is not None and (type(cap) not in (int, float) or not Decimal(str(cap)).is_finite() or cap <= 0):
        raise ValueError('Set a positive user-approved combined budget')
    if not isinstance(config['budget_group'], str) or not re.fullmatch(r'[a-z0-9-]+', config['budget_group']):
        raise ValueError('Invalid shared budget identifier')
    source = (output / config['source']).resolve()
    if set(config['source_sha256']) != {'config.json', 'rounds.csv'}:
        raise ValueError('Pin both source files')
    for name, digest in config['source_sha256'].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Paired source {name} changed')
    original, _, source_jobs = control.prepare(source)
    seeds, after = config['seeds'], config['strategy_change_after_round']
    if type(after) is not int or after != 15 or after != original['strategy_change_after_round']:
        raise ValueError('Require the original switch after round 15')
    accuracy = config.get('initial_accuracy')
    if 'initial_accuracy' in config:
        expected_accuracy = initial_accuracy_spec(after)
        if accuracy != expected_accuracy:
            raise ValueError('Initial accuracy quotas must cover exactly the first 15 rounds')
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds) or
            any(type(s) is not int or s not in original['seeds'] for s in seeds)):
        raise ValueError('Select distinct original seeds')
    replacement = config['replacement']
    if (set(replacement) != {'accuracy_grid', 'quota_rounds', 'rounding', 'by_setup'} or
            replacement['accuracy_grid'] != [i/10 for i in range(1, 10)] or
            replacement['quota_rounds'] != after or replacement['rounding'] != 'nearest_ties_to_even'):
        raise ValueError('Require 10%-90% fixed accuracy over the first 15 rounds')
    episodes = defaultdict(list)
    for row in base.read_rounds(source / 'rounds.csv'):
        episodes[control.game_key({'context': row})].append(row)
    if set(episodes) != {control.game_key(j) for j in source_jobs}:
        raise ValueError('Unexpected source games')
    jobs, setups = [], set()
    for job in source_jobs:
        saved = sorted(episodes[control.game_key(job)], key=lambda r: r['round'])
        if len(saved) != 30 or any(r['round'] != i+1 or r['ground_truth'] != job['truth'][i] or
                                  r['recommendations'] != job['votes'][i] for i, r in enumerate(saved)):
            raise ValueError('Source advice differs from the paired schedule')
        context = job['context']
        if context['seed'] not in seeds:
            continue
        seed, count = context['seed'], context['n_employees']
        setup = f'{count}:{seed}'
        setups.add(setup)
        agt = [e for e in job['employees'] if e.strategy == 'agt']
        if len(agt) != 1:
            raise ValueError('Require exactly one original AGT employee')
        employee = agt[0].employee_id
        target = _rng(seed, f'no_agt_pot_accuracy:{count}').randrange(1, 10)/10
        correct_count = round(after*target)
        assignment = {'employee': employee, 'accuracy': target, 'correct_count': correct_count}
        if replacement['by_setup'].get(setup) != assignment or not 0 < correct_count < after:
            raise ValueError('Saved replacement differs from the seeded assignment')
        correct = set(_rng(seed, f'no_agt_pot_correct_rounds:{count}:{employee}').sample(range(after), correct_count))
        votes, employees = initial_schedule(job, accuracy)
        for i in range(after):
            votes[i][employee] = job['truth'][i] if i in correct else 1-job['truth'][i]
        employees = [Employee(e.employee_id, 'fixed_accuracy', correct_count/after)
                     if e.employee_id == employee else e for e in employees]
        if accuracy is not None:
            scores = {e.employee_id:sum(v[e.employee_id]==t for v,t in zip(votes[:after],job['truth'][:after]))
                      for e in employees}
            quotas = accuracy['correct_counts'][str(count)]
            if sorted(scores.values()) != sorted([*quotas[1:],correct_count]):
                raise ValueError('Initial advice differs from the 15-round quotas')
            perfect = [e for e in employees if scores[e.employee_id]==after]
            if len(perfect)!=1 or perfect[0].strategy!='gt':
                raise ValueError('Only the assigned GT may be perfect in the first 15 rounds')
        spec = job['spec']
        if spec['kind'] == 'openai':
            spec = {**spec, 'allow_hold': True, 'starting_pot': 10, 'incorrect_penalty': loss}
        fresh = {k: v for k, v in job.items() if k != 'prefix'}
        jobs.append({**fresh, 'votes': votes, 'employees': employees, 'spec': spec,
                     'starting_pot': 10, 'incorrect_penalty': loss})
    if set(replacement['by_setup']) != setups:
        raise ValueError('Unexpected replacement assignments')
    jobs.sort(key=lambda j: (seeds.index(j['context']['seed']), j['context']['n_employees'], j['context']['manager']))
    return config, hashlib.sha256(raw).hexdigest(), jobs


def prepare_pair(output=RESULTS):
    output = Path(output).resolve()
    first, digest, jobs = prepare(output)
    partner = (output / first['paired_experiment']).resolve()
    if partner == output:
        raise ValueError('The paired experiment must be distinct')
    second, other_digest, other_jobs = prepare(partner)
    if (partner / second['paired_experiment']).resolve() != output:
        raise ValueError('Both experiments must identify each other')
    changing = {'incorrect_penalty', 'prompts', 'paired_experiment'}
    if {k:v for k,v in first.items() if k not in changing} != {k:v for k,v in second.items() if k not in changing}:
        raise ValueError('Paired experiments must share advice and one budget')
    if {first['incorrect_penalty'], second['incorrect_penalty']} != {2, 5}:
        raise ValueError('Require one run at each penalty')
    entries = sorted([(output, first, digest, jobs), (partner, second, other_digest, other_jobs)],
                     key=lambda e: e[1]['incorrect_penalty'])
    fingerprint = json.dumps([(p.name, h) for p, _, h, _ in entries], separators=(',', ':'))
    combined = [j for _, _, _, group in entries for j in group]
    combined.sort(key=lambda j: (first['seeds'].index(j['context']['seed']),
                                j['context']['n_employees'], j['context']['manager'], j['incorrect_penalty']))
    return entries, hashlib.sha256(fingerprint.encode()).hexdigest(), combined


def resume_history(job, store):
    history = []
    for saved in store.saved(game_key(job)):
        number = len(history)+1
        if saved['round'] != number or number > job['end'] or game_complete(job, history):
            raise ValueError('Saved game is not contiguous or continues after bankruptcy')
        obs = observation(job, number, history)
        decision = SimpleNamespace(action=saved['decision'], metadata={'model': saved['model']})
        if saved != record(job, obs, decision):
            raise ValueError('Saved game differs from the no-AGT protocol')
        append_history(history, saved)
    return history


def export(entries, store):
    rows = defaultdict(list)
    with store.lock:
        for branch, raw in store.db.execute('SELECT branch, record FROM decisions'):
            rows[int(branch.split('|', 1)[0])].append(json.loads(raw))
    for folder, config, _, _ in entries:
        data = rows[config['incorrect_penalty']]
        data.sort(key=lambda r: (r['manager'], r['n_employees'], r['seed'], r['round']))
        write_analysis(folder, data)


def report(entries, jobs, store):
    histories = defaultdict(list)
    with store.lock:
        for key, raw in store.db.execute('SELECT branch, record FROM decisions ORDER BY round'):
            histories[key].append(json.loads(raw))
        usage = list(store.db.execute('SELECT branch, estimated, reserved FROM attempts'))
    complete = [j for j in jobs if game_complete(j, histories[game_key(j)])]
    variants = {}
    for _, config, _, group in entries:
        loss = config['incorrect_penalty']
        remote = [j for j in group if j['spec']['kind'] == 'openai']
        done = [j for j in group if game_complete(j, histories[game_key(j)])]
        bankrupt = [j for j in done if histories[game_key(j)][-1]['pot_after'] <= 0]
        paid = [(est, reserve) for key, est, reserve in usage if key.startswith(f'{loss}|')]
        variants[str(loss)] = {
            'estimated_cost_usd': base.dollars(sum(est or 0 for est, _ in paid)),
            'held_for_unknown_or_pending_usd': base.dollars(sum(reserve for est, reserve in paid if est is None)),
            'completed_games': len(done), 'planned_games': len(group),
            'completed_api_games': sum(j['spec']['kind'] == 'openai' for j in done),
            'planned_api_games': len(remote),
            'api_decisions': sum(len(histories[game_key(j)]) for j in remote),
            'bankrupt_api_games': sum(j['spec']['kind'] == 'openai' for j in bankrupt),
            'complete_seeds': [s for s in config['seeds'] if all(game_complete(j, histories[game_key(j)])
                for j in remote if j['context']['seed'] == s)],
        }
    return {**store.snapshot(), 'planned_games': len(jobs), 'completed_games': len(complete),
            'max_api_decisions': sum(j['end'] for j in jobs if j['spec']['kind'] == 'openai'),
            'experiments': variants}


def run(output=RESULTS, workers=63, state_root=None, client_factory=None, prepare_pair_fn=None):
    entries, digest, jobs = (prepare_pair_fn or prepare_pair)(output)
    config = entries[0][1]
    if 'initial_accuracy' not in config:
        raise ValueError('New paid runs require initial_accuracy quotas over the first 15 rounds')
    if config['combined_budget_usd'] is None:
        raise ValueError('Set an approved additional spending cap before running the corrected experiment')
    if type(workers) is not int or workers < 1:
        raise ValueError('Workers must be positive')
    state = Path(state_root or RESULTS.parents[1]/'.runtime').resolve()/config['budget_group']
    state.mkdir(parents=True, exist_ok=True)
    # Keep one persistent lock inode for both entry points and the entire shared ledger.
    with (state/'.run.lock').open('a') as lockfile:
        fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any((folder/'rounds.csv').exists() for folder, _, _, _ in entries) and not (state/'state.sqlite3').exists():
            raise ValueError('Results exist without the shared ledger; refusing to reset spending')
        store = HoldStore(state/'state.sqlite3', digest, config['combined_budget_usd'])
        allowed = {game_key(j) for j in jobs}
        if any(key not in allowed for (key,) in store.db.execute('SELECT branch FROM decisions UNION SELECT branch FROM attempts')):
            raise ValueError('Unexpected saved game in the shared ledger')
        for job in jobs:
            resume_history(job, store)
        if client_factory is None:
            def client_factory(spec):
                from openai import OpenAI
                return OpenAI(api_key=base._load_api_key(), timeout=90.0, max_retries=0)
        local, clients, client_lock = threading.local(), [], threading.Lock()

        def worker(job):
            key, history = game_key(job), resume_history(job, store)
            for number in range(len(history)+1, job['end']+1):
                if game_complete(job, history) or (store.stop.is_set() and job['spec']['kind'] == 'openai'):
                    break
                obs = observation(job, number, history)
                try:
                    spec = job['spec']
                    recovered = store.recover_action(key, number) if spec['kind'] == 'openai' else None
                    if recovered:
                        decision = SimpleNamespace(action={v:k for k,v in ACTION_LABELS.items()}[recovered[0]],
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
                export(entries, store)

        def monitor():
            while not finished.wait(30):
                print(json.dumps(report(entries, jobs, store)), flush=True)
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
            result = report(entries, jobs, store)
            (state/'state.json').write_text(json.dumps(result, indent=2)+'\n')
            print(json.dumps(result, indent=2), flush=True)
            store.db.close()
    return result


def main(default_output=RESULTS):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=default_output)
    parser.add_argument('--state-root', type=Path)
    parser.add_argument('--workers', type=int, default=63)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.dry_run:
        entries, _, jobs = prepare_pair(args.output)
        print(json.dumps({'games': len(jobs), 'api_games': sum(j['spec']['kind']=='openai' for j in jobs),
            'max_api_decisions': sum(j['end'] for j in jobs if j['spec']['kind']=='openai'),
            'combined_budget_usd': entries[0][1]['combined_budget_usd'],
            'experiments': [str(e[0]) for e in entries]}, indent=2))
        return 0
    result = run(args.output, args.workers, args.state_root)
    return 0 if result['completed_games'] == result['planned_games'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
