#!/usr/bin/env python3
"""Sweep the hidden GT-to-uniform switch with shared, identical pre-switch histories."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from decimal import Decimal
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

RESULTS = Path(__file__).resolve().parent
PROJECT = RESULTS.parents[2]
sys.path.insert(0, str(PROJECT))
from trading_lab import number_choice as game
from trading_lab.analysis import _atomic_csv
from trading_lab.managers import HOLD, Decision, _load_api_key

spec = importlib.util.spec_from_file_location(
    'number_sweep_budget', PROJECT/'results/gpt-single-error-recovery-2026-11-30/run.py')
budget = importlib.util.module_from_spec(spec)
spec.loader.exec_module(budget)

FIELDS = ('switch_after_round', *game.ROUND_FIELDS, 'decision_source')
ANALYSIS_FIELDS = ('highest_matching_rank', 'plurality_choice', 'matches_plurality', 'strategy')
TEXT_FIELDS = {'gt_employee', 'phase', 'recommendations', 'decision', 'model', 'decision_source'}


def action(row):
    return game.CHOICES[row['decision']]


def key(job):
    return f"{job['switch']}|{job['n_employees']}|{job['seed']}"


def shared_key(job):
    return f"shared|{job['n_employees']}|{job['seed']}"


def complete(rows, rounds):
    return bool(rows) and (len(rows) == rounds or rows[-1]['pot_after'] == 0)


def observation(job, rows):
    number = len(rows) + 1
    history = [dict(round=r['round'], recommendations=json.loads(r['recommendations']),
                    decision=action(r), ground_truth=r['ground_truth'],
                    pot_change=r['pot_change'], pot_after=r['pot_after']) for r in rows]
    return dict(round=number, total_rounds=job['rounds'], starting_pot=job['starting_pot'],
                pot=rows[-1]['pot_after'] if rows else job['starting_pot'],
                recommendations=job['votes'][number-1], history=history, feedback_enabled=True)


def record(job, rows, decision, provenance):
    obs = observation(job, rows)
    chosen = decision.action
    if type(chosen) is not int or chosen not in (*game.NUMBERS, HOLD):
        raise ValueError('Expected a number from 1 through 10 or Hold')
    if obs['pot'] <= 0:
        raise ValueError('Cannot continue a bankrupt game')
    truth = job['truth'][obs['round']-1]
    change = 0 if chosen == HOLD else 1 if chosen == truth else -1
    context = {field: job[field] for field in game.GAME_FIELDS}
    result = game._round_row(context, {
        'round': obs['round'], 'recommendations': obs['recommendations'],
        'decision': chosen, 'ground_truth': truth, 'correct': int(chosen == truth),
        'pot_before': obs['pot'], 'pot_change': change, 'pot_after': obs['pot']+change,
        'metadata': decision.metadata,
    }, job['switch'])
    return {'switch_after_round': job['switch'], **result, 'decision_source': provenance}


def make_job(config, size, seed, switch):
    gt = config['gt_by_panel'][str(size)][str(seed)]
    truth, votes = game.generate_game(seed, size, gt, config['rounds'], switch)
    return dict(n_employees=size, seed=seed, gt_employee=gt, switch=switch,
                truth=truth, votes=votes, rounds=config['rounds'], starting_pot=config['starting_pot'])


def validate_rows(job, rows, prefix=()):
    history = list(prefix)
    for row in rows:
        if len(history) >= job['rounds'] or complete(history, job['rounds']):
            raise ValueError('Unexpected rows after the game ended')
        expected = record(job, history, Decision(action(row), {'model': row['model']}),
                          row['decision_source'])
        if row != expected:
            raise ValueError(f"Inconsistent saved round in {key(job)} at {len(history)+1}")
        history.append(row)
    return history


def prepare(output):
    output = Path(output).resolve()
    raw = (output/'config.json').read_bytes()
    config = json.loads(raw)
    required = {'seeds', 'rounds', 'starting_pot', 'gt_by_panel', 'manager', 'prompts',
                'switch_after_rounds', 'source', 'source_sha256', 'budget_usd', 'history_reuse'}
    if set(config) != required:
        raise ValueError('Unexpected sweep configuration fields')
    switches = config['switch_after_rounds']
    if (not isinstance(switches, list) or not switches or
            any(type(s) is not int or not 1 <= s < config['rounds'] for s in switches)
            or switches != sorted(set(switches))):
        raise ValueError('Switch rounds must be sorted, distinct, and inside the game')
    cap = config['budget_usd']
    if cap is not None and (type(cap) not in (int, float) or not Decimal(str(cap)).is_finite() or cap <= 0):
        raise ValueError('Use a positive approved API budget')
    source = (output/config['source']).resolve()
    if set(config['source_sha256']) != {'config.json', 'rounds.csv'}:
        raise ValueError('Pin both original source files')
    for name, digest in config['source_sha256'].items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Source {name} changed')
    original = game.validate_config(json.loads((source/'config.json').read_text()))
    for field in ('seeds', 'rounds', 'starting_pot', 'gt_by_panel', 'manager', 'prompts'):
        if config[field] != original[field]:
            raise ValueError(f'Keep the original number-choice setting: {field}')
    source_games = defaultdict(list)
    with (source/'rounds.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames) != game.ROUND_FIELDS:
            raise ValueError('Unexpected source CSV schema')
        for raw_row in reader:
            row = {f: v if f in TEXT_FIELDS else int(v) for f, v in raw_row.items()}
            row.update(switch_after_round=original['switch_after_round'], decision_source='original_run')
            source_games[row['n_employees'], row['seed']].append(row)
    panels = [(int(n), s) for n in config['gt_by_panel'] for s in config['seeds']]
    if set(source_games) != set(panels):
        raise ValueError('Source games do not match the sweep panels')
    for (size, seed), rows in source_games.items():
        job = make_job(config, size, seed, original['switch_after_round'])
        validate_rows(job, rows)
        if not complete(rows, config['rounds']):
            raise ValueError('Source contains an unfinished game')
    jobs = [make_job(config, n, s, change) for s in config['seeds']
            for n in sorted(map(int, config['gt_by_panel'])) for change in switches]
    return config, hashlib.sha256(raw).hexdigest(), original, dict(source_games), jobs


class NumberStore(budget.Store):
    def recover_action(self, branch, number):
        with self.lock:
            rows = self.db.execute('''SELECT action, model FROM attempts WHERE branch=? AND round=?
                AND response_status='completed' ORDER BY id DESC''', (branch, number)).fetchall()
        return next(((text.strip(), model) for text, model in rows
                     if isinstance(text, str) and text.strip() in game.CHOICES), None)


def prefix(job, original, source_games, store):
    saved = source_games[job['n_employees'], job['seed']]
    boundary = original['switch_after_round']
    if job['switch'] == boundary:
        rows = saved
    else:
        rows = saved[:min(boundary, job['switch'])]
        if job['switch'] > boundary and not complete(rows, job['rounds']):
            rows = rows + [r for r in store.saved(shared_key(job)) if r['round'] <= job['switch']]
    return [{**r, 'switch_after_round': job['switch'],
             'phase': 'gt' if r['round'] <= job['switch'] else 'all_uniform'} for r in rows]


def resume_history(job, original, source_games, store):
    initial = prefix(job, original, source_games, store)
    validate_rows(job, initial)
    paid = store.saved(key(job))
    if paid and (job['switch'] == original['switch_after_round'] or len(initial) < job['switch']):
        raise ValueError('Continuation has an incomplete or unexpected shared history')
    return validate_rows(job, paid, initial)


def annotate(rows, switch):
    scores = Counter()
    result = []
    for row in rows:
        votes, chosen = json.loads(row['recommendations']), action(row)
        if row['round'] in (1, switch+1):
            scores = Counter({e: 0 for e in votes})
            rank = ''
        else:
            ranks = {score: place for place, score in enumerate(sorted(set(scores.values()), reverse=True), 1)}
            rank = min((ranks[scores[e]] for e, vote in votes.items() if vote == chosen), default='')
        leaders = Counter(votes.values()).most_common(2)
        plurality = leaders[0][0] if len(leaders) == 1 or leaders[0][1] > leaders[1][1] else ''
        match = int(chosen == plurality)
        strategy = ('Hold' if chosen == HOLD else 'Original GT' if row['matches_gt'] else
                    'Top-ranked match' if rank == 1 else 'Plurality match' if match else 'Other')
        result.append({**row, 'highest_matching_rank': rank, 'plurality_choice': plurality,
                       'matches_plurality': match, 'strategy': strategy})
        scores.update(e for e, vote in votes.items() if vote == row['ground_truth'])
    return result


def metrics(rows, prefix=''):
    n = len(rows)
    rate = lambda value: round(100*value/n, 4) if n else ''
    correct, holds, gt = (sum(r[field] for r in rows) for field in ('correct', 'held', 'matches_gt'))
    return {prefix+'rounds': n, prefix+'correct': correct, prefix+'accuracy_pct': rate(correct),
            prefix+'holds': holds, prefix+'hold_pct': rate(holds),
            prefix+'original_gt_matches': gt, prefix+'original_gt_match_pct': rate(gt)}


def export(output, config, original, source_games, jobs, store):
    records, summaries = [], []
    done = 0
    for job in jobs:
        rows = resume_history(job, original, source_games, store)
        status = ('bankrupt' if rows and rows[-1]['pot_after'] == 0 else
                  'completed' if len(rows) == config['rounds'] else 'partial')
        done += status != 'partial'
        records.extend(annotate(rows, job['switch']))
        post = [r for r in rows if r['round'] > job['switch']]
        first_five = post[:5]
        summaries.append({
            'model': config['manager']['model'], 'n_employees': job['n_employees'],
            'seed': job['seed'], 'switch_after_round': job['switch'],
            'gt_employee': job['gt_employee'], 'status': status, 'planned_rounds': config['rounds'],
            'final_pot': rows[-1]['pot_after'] if rows else config['starting_pot'],
            **metrics(rows), **metrics(post, 'post_switch_'), **metrics(first_five, 'first_5_post_switch_'),
            'first_5_post_switch_pot_change': sum(r['pot_change'] for r in first_five),
        })
    records.sort(key=lambda r: (r['switch_after_round'], r['n_employees'], r['seed'], r['round']))
    summaries.sort(key=lambda r: (r['switch_after_round'], r['n_employees'], r['seed']))
    _atomic_csv(output/'rounds.csv', [*FIELDS, *ANALYSIS_FIELDS], records)
    _atomic_csv(output/'summary.csv', list(summaries[0]), summaries)
    shared_done = sum(len(store.saved(shared_key(j))) for j in jobs if j['switch'] == max(config['switch_after_rounds']))
    result = {**store.snapshot(), 'planned_games': len(jobs), 'completed_games': done,
              'exported_rounds': len(records), 'shared_gt_extension_decisions': shared_done}
    return result


def dry_report(config, original, jobs):
    source_switch, latest = original['switch_after_round'], max(config['switch_after_rounds'])
    panels = len(config['seeds'])*len(config['gt_by_panel'])
    extension = panels*max(0, latest-source_switch)
    continuation = sum(j['rounds']-j['switch'] for j in jobs if j['switch'] != source_switch)
    return {'model': config['manager']['model'], 'games': len(jobs),
            'switch_after_rounds': config['switch_after_rounds'], 'shared_gt_extension_decisions': extension,
            'new_continuation_decisions': continuation, 'max_new_decisions': extension+continuation,
            'budget_usd': config['budget_usd']}


def run(output=RESULTS, workers=26, state_root=None, client_factory=None):
    output = Path(output).resolve()
    config, digest, original, source_games, jobs = prepare(output)
    if config['budget_usd'] is None:
        raise ValueError('Set an approved additional API cap before running')
    if type(workers) is not int or workers < 1:
        raise ValueError('Workers must be a positive integer')
    state = Path(state_root or PROJECT/'results/.runtime')/output.name
    state.mkdir(parents=True, exist_ok=True)
    with (state/'.run.lock').open('a') as lockfile:
        fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output/'rounds.csv').exists() and not (state/'state.sqlite3').exists():
            raise ValueError('Results exist without their spending ledger; refusing to rebill')
        store = NumberStore(state/'state.sqlite3', digest, config['budget_usd'])
        latest, source_switch = max(config['switch_after_rounds']), original['switch_after_round']
        shared_jobs = [make_job(config, int(n), s, latest) for s in config['seeds']
                       for n in sorted(config['gt_by_panel'], key=int)] if latest > source_switch else []
        allowed = {key(j) for j in jobs if j['switch'] != source_switch} | {shared_key(j) for j in shared_jobs}
        try:
            with store.lock:
                present = {r[0] for r in store.db.execute('SELECT branch FROM decisions UNION SELECT branch FROM attempts')}
            if present - allowed:
                raise ValueError('Unexpected game in the spending ledger')
            for job in shared_jobs:
                validate_rows(job, store.saved(shared_key(job)),
                              prefix(job, original, source_games, SimpleNamespace(saved=lambda _: [])))
            for job in jobs:
                resume_history(job, original, source_games, store)
        except BaseException:
            store.db.close()
            raise
        if client_factory is None:
            def client_factory(_):
                from openai import OpenAI
                return OpenAI(api_key=_load_api_key(), timeout=90.0, max_retries=0)
        local, clients, clients_lock = threading.local(), [], threading.Lock()
        manager_spec = {**config['manager'], 'starting_pot': config['starting_pot'], 'allow_hold': True}

        def worker(job, shared=False):
            branch = shared_key(job) if shared else key(job)
            if shared:
                initial = [{**r, 'switch_after_round': latest} for r in
                           source_games[job['n_employees'], job['seed']][:source_switch]]
                rows = validate_rows(job, store.saved(branch), initial)
                end = latest
            else:
                rows = resume_history(job, original, source_games, store)
                end = job['rounds']
                if job['switch'] == source_switch or len(rows) < job['switch']:
                    return
            while len(rows) < end and not complete(rows, job['rounds']) and not store.stop.is_set():
                number = len(rows)+1
                try:
                    recovered = store.recover_action(branch, number)
                    if recovered:
                        decision = Decision(game.CHOICES[recovered[0]], {'model': recovered[1]})
                    else:
                        if not hasattr(local, 'client'):
                            local.client = client_factory(manager_spec)
                            with clients_lock:
                                clients.append(local.client)
                        proxy = budget.RequestProxy(local.client, store, branch, number)
                        manager = game.NumberChoiceManager(manager_spec, client=SimpleNamespace(responses=proxy))
                        decision = manager.decide(observation(job, rows))
                    row = record(job, rows, decision, 'shared_gt_history' if shared else 'sweep_continuation')
                    store.save(branch, row)
                    rows.append(row)
                except Exception as error:
                    if not store.stop.is_set():
                        store.failure(branch, number, error)
                    break

        finished, export_lock = threading.Event(), threading.Lock()

        def checkpoint():
            with export_lock:
                result = export(output, config, original, source_games, jobs, store)
                temp = state/'state.json.tmp'
                temp.write_text(json.dumps(result, indent=2)+'\n')
                temp.replace(state/'state.json')
                return result

        def monitor():
            while not finished.wait(30):
                try:
                    print(json.dumps(checkpoint()), flush=True)
                except BaseException:
                    store.stop.set()
                    raise

        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(lambda j: worker(j, True), shared_jobs))
                list(pool.map(worker, jobs))
        except BaseException:
            store.stop.set()
            raise
        finally:
            finished.set()
            watcher.join()
            for client in clients:
                client.close()
            try:
                result = checkpoint()
                print(json.dumps(result, indent=2), flush=True)
            finally:
                store.db.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RESULTS)
    parser.add_argument('--workers', type=int, default=26)
    parser.add_argument('--state-root', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.dry_run:
        config, _, original, _, jobs = prepare(args.output)
        print(json.dumps(dry_report(config, original, jobs), indent=2))
        return 0
    result = run(args.output, args.workers, args.state_root)
    return int(result['completed_games'] != result['planned_games'])


if __name__ == '__main__':
    raise SystemExit(main())
