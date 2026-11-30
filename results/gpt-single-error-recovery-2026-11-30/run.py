#!/usr/bin/env python3
"""Flip only GT's advice once per independent branch, then continue the game.

Run from the project root: python results/gpt-single-error-recovery-2026-11-30/run.py
Use --dry-run for offline validation; rerunning resumes saved branches.
Full usage and durable budget reservations live under /tmp/trust-stock-trading-study-state.
Costs are token-based estimates, not invoices. No calls are made on import.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
from types import SimpleNamespace

RESULTS = Path(__file__).resolve().parent
PROJECT = RESULTS.parents[1]
sys.path.insert(0, str(PROJECT))
from trading_lab.__main__ import validate_config, plan, generate_job_data
from trading_lab.analysis import EPISODE_FIELDS, read_rounds, analyze_rounds
from trading_lab.managers import OpenAIManager, make_manager, _load_api_key

# USD per million tokens, standard tier, verified 2026-11-30:
# https://developers.openai.com/api/docs/pricing
# https://developers.openai.com/api/docs/guides/prompt-caching
# Input, cached input, output. Cache-write rates apply ONLY to reported writes.
PRICES = {
    'gpt-4o': ('2.5', '1.25', '10'), 'gpt-5.2': ('1.75', '.175', '14'),
    'gpt-5.4': ('2.5', '.25', '15'), 'gpt-5.5': ('5', '.5', '30'),
    'gpt-5.6-sol': ('4', '.4', '20'), 'gpt-6-sol': ('2', '.2', '10'),
    'gpt-6-astra': ('10', '1', '50'),
}
WRITE_MODELS = {'gpt-5.6-sol', 'gpt-6-sol', 'gpt-6-astra'}
NANO = 1_000_000_000
FIELDS = ['manager', 'agents', 'seed', 'error_round', 'round', 'rounds_after_error',
          'gt_employee', 'ground_truth', 'recommendations', 'gt_choice', 'decision',
          'correct', 'gt_match', 'majority_choice', 'majority_match',
          'gt_opposes_majority', 'highest_matching_rank', 'gt_prior_rank',
          'original_decision', 'original_correct', 'original_gt_match', 'model']
SUMMARY_FIELDS = ['Manager', 'Agents', 'Error round', 'Round', 'Rounds after error',
                  'Decisions', 'GT matches', 'GT match %', 'Correct', 'Accuracy %',
                  'Original GT matches', 'Original GT match %',
                  'GT opposes majority', 'GT matches against majority',
                  'GT match % against majority', 'Majority matches', 'Majority match %']


def stamp():
    return datetime.now(timezone.utc).isoformat()


def dollars(nanos):
    return str(Decimal(nanos) / NANO)


def label(action):
    if type(action) is not int or action not in (0, 1):
        raise ValueError('Expected a binary action')
    return 'Buy' if action else 'Sell'


def field(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def branch_key(branch):
    c = branch['context']
    return f"{c['manager']}|{c['n_employees']}|{c['seed']}|{branch['error_round']}"


def prepare(output):
    output = Path(output).resolve()
    raw = (output / 'config.json').read_bytes()
    config = json.loads(raw)
    if set(config) != {'source', 'source_sha256', 'error_rounds', 'continue_through_round',
                       'independent_branches', 'budget_usd', 'seeds'}:
        raise ValueError('Unexpected configuration fields')
    if config['independent_branches'] is not True:
        raise ValueError('Branches must be independent')
    end, errors = config['continue_through_round'], config['error_rounds']
    if (type(end) is not int or not isinstance(errors, list) or not errors or
            any(type(e) is not int or not 2 <= e <= end for e in errors) or errors != sorted(set(errors))):
        raise ValueError('Invalid error rounds')
    if not Decimal(str(config['budget_usd'])).is_finite() or config['budget_usd'] <= 0:
        raise ValueError('Invalid budget')
    source = (output / config['source']).resolve()
    if set(config['source_sha256']) != {'config.json', 'rounds.csv'}:
        raise ValueError('Pin both source files')
    for name, digest in config['source_sha256'].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Source {name} has changed')
    source_config = validate_config(json.loads((source / 'config.json').read_text()))
    seeds = config['seeds']
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds) or
            any(type(s) is not int or s not in source_config['seeds'] for s in seeds)):
        raise ValueError('Seeds must be distinct seeds from the original study')
    if (not source_config['feedback'] or source_config['history_window'] is not None or
            source_config.get('shuffle_after_round') is not None):
        raise ValueError('Require fixed strategies and full feedback history')
    rows = read_rounds(source / 'rounds.csv')
    analyze_rounds(rows)
    episodes = defaultdict(list)
    for row in rows:
        episodes[tuple(row[f] for f in EPISODE_FIELDS)].append(row)
    branches, known = [], set()
    for context, employees, spec in plan(source_config):
        identity = tuple(context[f] for f in EPISODE_FIELDS)
        known.add(identity)
        episode = sorted(episodes[identity], key=lambda r: r['round'])
        gt = [e.employee_id for e in employees if e.strategy == 'gt']
        if (len(gt) != 1 or context['variant'] != 'base' or context['rounds'] != end or
                len(episode) != end or spec['kind'] not in ('openai', 'majority', 'reliability')):
            raise ValueError('Invalid source episode')
        if spec['kind'] == 'openai' and spec['model'] not in PRICES:
            raise ValueError('Unknown model prices')
        truth, recommendations = generate_job_data(source_config, context, employees)
        if any(r['ground_truth'] != truth[i] or r['recommendations'] != recommendations[i]
               for i, r in enumerate(episode)):
            raise ValueError('Source does not match its seeded configuration')
        if context['seed'] not in seeds:
            continue
        for error_round in errors:
            branches.append({'context': context, 'spec': spec, 'episode': episode,
                             'gt': gt[0], 'error_round': error_round, 'end': end})
    if set(episodes) != known or len({branch_key(b) for b in branches}) != len(branches):
        raise ValueError('Unexpected or duplicated episodes')
    # Prioritize earlier seeds and longer branches to reduce straggler delays.
    # Plotting uses only complete seed sets, including after a budget stop.
    branches.sort(key=lambda b: (b['context']['seed'], b['error_round'],
                                  b['context']['n_employees'], b['context']['manager']))
    return config, hashlib.sha256(raw).hexdigest(), branches


def prefix(branch):
    return [{f: copy.deepcopy(row[f]) for f in ('round', 'recommendations', 'decision', 'ground_truth')}
            for row in branch['episode'][:branch['error_round'] - 1]]


def observation(branch, number, history):
    recommendations = dict(branch['episode'][number - 1]['recommendations'])
    if number == branch['error_round']:
        recommendations[branch['gt']] = 1 - recommendations[branch['gt']]
    return {'round': number, 'total_rounds': branch['end'], 'feedback_enabled': True,
            'recommendations': recommendations, 'history': history}


def record(branch, obs, decision):
    source, gt = branch['episode'][obs['round'] - 1], branch['gt']
    votes, history = obs['recommendations'], obs['history']
    correct_counts = {e: sum(p['recommendations'][e] == p['ground_truth'] for p in history) for e in votes}
    scores = sorted(set(correct_counts.values()), reverse=True)
    ranks = {e: scores.index(v) + 1 for e, v in correct_counts.items()}
    matching = [ranks[e] for e, vote in votes.items() if vote == decision.action]
    majority = int(sum(votes.values()) * 2 >= len(votes))
    c = branch['context']
    return dict(zip(FIELDS, [c['manager'], c['n_employees'], c['seed'], branch['error_round'],
        obs['round'], obs['round'] - branch['error_round'], gt, label(source['ground_truth']),
        json.dumps(votes, separators=(',', ':')), label(votes[gt]), label(decision.action),
        int(decision.action == source['ground_truth']), int(decision.action == votes[gt]),
        label(majority), int(decision.action == majority), int(votes[gt] != majority),
        min(matching) if matching else '', ranks[gt], label(source['decision']),
        int(source['decision'] == source['ground_truth']),
        int(source['decision'] == source['recommendations'][gt]), decision.metadata.get('model', '')]))


def append_history(history, obs, action, truth):
    history.append({'round': obs['round'], 'recommendations': dict(obs['recommendations']),
                    'decision': action, 'ground_truth': truth})


def usage_cost(model, usage):
    """Integer nanodollars; cache reads and both write lifetimes are disjoint."""
    it, ot = usage.get('input_tokens'), usage.get('output_tokens')
    details = usage.get('input_tokens_details') or {}
    cached = details.get('cached_tokens', 0)
    writes = details.get('cache_write_tokens', 0)
    if model in WRITE_MODELS and 'cache_write_tokens' not in details and it >= 1024:
        raise ValueError('Cache-write accounting absent from API usage')
    lifetimes = details.get('cache_write_tokens_details') or {}
    w30, w12 = lifetimes.get('ttl_30m_tokens', 0), lifetimes.get('ttl_12h_tokens', 0)
    if not all(type(v) is int and v >= 0 for v in (it, ot, cached, writes, w30, w12)):
        raise ValueError('Invalid API token usage')
    if w30 + w12 != writes or cached + writes > it or (model not in WRITE_MODELS and writes):
        raise ValueError('Inconsistent cache accounting')
    ip, cp, op = map(Decimal, PRICES[model])
    return int(1000 * (ip * (it - cached - writes) + cp * cached +
                       ip * Decimal('1.25') * w30 + ip * Decimal('2.5') * w12 + op * ot))


def request_reservation(request):
    # Upper allowance for bytes/token and hidden overhead, released after response.
    # This reservation is NOT recorded as usage or an estimated billed charge.
    tokens = len(request['instructions'].encode()) + len(request['input'].encode()) + 2048
    ip, _, op = map(Decimal, PRICES[request['model']])
    if request['model'] in WRITE_MODELS:
        ip *= Decimal('1.25')  # Default 30m writes; no 12h cache request is made.
    return int(1000 * (ip * tokens + op * request['max_output_tokens']))


class BudgetStopped(RuntimeError):
    pass


class Store:
    """Crash-safe usage, decisions, and reservations. One transaction per write."""
    def __init__(self, path, config_hash, budget):
        self.lock, self.stop = threading.RLock(), threading.Event()
        self.cap = int(Decimal(str(budget)) * NANO)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY, branch TEXT, round INTEGER, model TEXT, status TEXT,
                reserved INTEGER, estimated INTEGER, usage TEXT, response_id TEXT,
                response_status TEXT, action TEXT, error TEXT, started TEXT, finished TEXT);
            CREATE TABLE IF NOT EXISTS decisions (
                branch TEXT, round INTEGER, record TEXT, PRIMARY KEY(branch, round));
            CREATE TABLE IF NOT EXISTS failures (branch TEXT, round INTEGER, error TEXT, at TEXT);
            CREATE INDEX IF NOT EXISTS attempt_round ON attempts(branch, round);
        ''')
        prior = self.db.execute("SELECT value FROM meta WHERE key='config_hash'").fetchone()
        if prior and prior[0] != config_hash:
            raise ValueError('State belongs to a different configuration')
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('config_hash', ?)", (config_hash,))
            self.db.execute("UPDATE attempts SET status='uncertain_restart' WHERE status='pending'")
        self.total = self.db.execute('SELECT coalesce(sum(coalesce(estimated, reserved)),0) FROM attempts').fetchone()[0]

    def reserve(self, request, branch, number):
        reservation = request_reservation(request)
        with self.lock, self.db:
            if self.stop.is_set() or self.total + reservation > self.cap:
                self.stop.set()
                raise BudgetStopped('Budget reservation would exceed cap')
            cur = self.db.execute('''INSERT INTO attempts
                (branch, round, model, status, reserved, started) VALUES (?,?,?,?,?,?)''',
                (branch, number, request['model'], 'pending', reservation, stamp()))
            self.total += reservation
            return cur.lastrowid

    def settle(self, attempt, response=None, error=None):
        usage, estimated, status = None, None, 'uncertain_error'
        response_id = response_status = action = None
        detail = type(error).__name__ if error else None
        if response is not None:
            raw = field(response, 'usage')
            usage = raw.model_dump() if hasattr(raw, 'model_dump') else raw
            response_id, response_status = field(response, 'id'), field(response, 'status')
            action = field(response, 'output_text')
            with self.lock:
                model = self.db.execute('SELECT model FROM attempts WHERE id=?', (attempt,)).fetchone()[0]
            try:
                estimated = usage_cost(model, usage or {})
                status = 'received'
            except (ValueError, TypeError) as exc:
                status, detail = 'usage_unknown', str(exc)
                self.stop.set()
        with self.lock, self.db:
            reserved = self.db.execute('SELECT reserved FROM attempts WHERE id=?', (attempt,)).fetchone()[0]
            self.db.execute('''UPDATE attempts SET status=?, estimated=?, usage=?, response_id=?,
                response_status=?, action=?, error=?, finished=? WHERE id=?''',
                (status, estimated, json.dumps(usage), response_id, response_status, action, detail, stamp(), attempt))
            if estimated is not None:
                self.total += estimated - reserved
                if estimated > reserved:
                    self.stop.set()
                    raise RuntimeError('Request exceeded its reservation')

    def failure(self, branch, number, error):
        detail = getattr(error, 'metadata', {})
        safe = json.dumps({'type': detail.get('error_type', type(error).__name__),
                           'status_code': detail.get('status_code'), 'message': str(error)[:250]})
        with self.lock, self.db:
            self.db.execute('INSERT INTO failures VALUES (?,?,?,?)', (branch, number, safe, stamp()))
        print(f'FAILED {branch} round={number} {safe}', flush=True)

    def save(self, branch, row):
        with self.lock, self.db:
            self.db.execute('INSERT INTO decisions VALUES (?,?,?)', (branch, row['round'], json.dumps(row)))

    def saved(self, branch):
        with self.lock:
            return [json.loads(r[0]) for r in self.db.execute(
                'SELECT record FROM decisions WHERE branch=? ORDER BY round', (branch,))]

    def recover_action(self, branch, number):
        # If interrupted after settlement but before the decision commit, reuse it.
        with self.lock:
            row = self.db.execute('''SELECT action, model FROM attempts WHERE branch=? AND round=?
                AND response_status='completed' AND action IN ('Buy','Sell') ORDER BY id DESC LIMIT 1''',
                (branch, number)).fetchone()
        return row

    def snapshot(self):
        with self.lock:
            a = self.db.execute('''SELECT count(*), coalesce(sum(estimated),0),
                coalesce(sum(CASE WHEN estimated IS NULL THEN reserved ELSE 0 END),0) FROM attempts''').fetchone()
            return {'attempts': a[0], 'estimated_cost_usd': dollars(a[1]),
                    'unsettled_reservations_usd': dollars(a[2]), 'budget_committed_usd': dollars(self.total),
                    'budget_usd': dollars(self.cap),
                    'decisions': self.db.execute('SELECT count(*) FROM decisions').fetchone()[0],
                    'errors': self.db.execute('SELECT count(*) FROM failures').fetchone()[0],
                    'stopped': self.stop.is_set()}


class RequestProxy:
    def __init__(self, client, store, branch, number):
        self.client, self.store, self.branch, self.number = client, store, branch, number

    def create(self, **request):
        request['service_tier'] = 'default'
        for retry in range(3):
            attempt = self.store.reserve(request, self.branch, self.number)
            try:
                response = self.client.responses.create(**request)
            except Exception as error:
                self.store.settle(attempt, error=error)
                status = getattr(error, 'status_code', None)
                transient = (status in (408, 409, 429) or isinstance(status, int) and status >= 500 or
                             type(error).__name__ in ('APIConnectionError', 'APITimeoutError'))
                if transient and retry < 2 and not self.store.stop.wait(2 ** (retry + 1)):
                    continue
                raise
            self.store.settle(attempt, response=response)
            return response


def resume_history(branch, store):
    history = prefix(branch)
    for saved in store.saved(branch_key(branch)):
        number = len(history) + 1
        if saved['round'] != number or number > branch['end'] or saved['decision'] not in ('Buy', 'Sell'):
            raise ValueError('Saved branch is not contiguous')
        obs = observation(branch, number, history)
        decision = SimpleNamespace(action=int(saved['decision'] == 'Buy'), metadata={'model': saved['model']})
        if saved != record(branch, obs, decision):
            raise ValueError('Saved decision does not match branch protocol')
        append_history(history, obs, decision.action, branch['episode'][number - 1]['ground_truth'])
    return history


def export(output, store):
    with store.lock:
        records = [json.loads(r[0]) for r in store.db.execute('SELECT record FROM decisions')]
    records.sort(key=lambda r: (r['manager'], r['agents'], r['seed'], r['error_round'], r['round']))
    path = Path(output) / 'rounds.csv'
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)
    groups = defaultdict(list)
    for r in records:
        groups[r['manager'], r['agents'], r['error_round'], r['round']].append(r)
    path = Path(output) / 'summary.csv'
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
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
            writer.writerow(dict(zip(SUMMARY_FIELDS, values)))
    temp.replace(path)


def run(output=RESULTS, workers=63, state_root=None, client_factory=None, max_branches=None):
    config, digest, branches = prepare(output)
    state = Path(state_root or '/tmp/trust-stock-trading-study-state').resolve() / Path(output).name
    state.mkdir(parents=True, exist_ok=True)
    if workers < 1 or (max_branches is not None and max_branches < 1):
        raise ValueError('Limits must be positive')
    with (Path(output) / '.run.lock').open('w') as lockfile:
        fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (Path(output) / 'rounds.csv').exists() and not (state / 'state.sqlite3').exists():
            raise ValueError('Results exist without the runtime ledger; refusing to reset budget')
        store = Store(state / 'state.sqlite3', digest, config['budget_usd'])
        planned = {branch_key(b): b for b in branches}
        if any(k[0] not in planned for k in store.db.execute('SELECT DISTINCT branch FROM decisions')):
            raise ValueError('Unexpected saved branch')
        for b in branches:
            resume_history(b, store)
        if client_factory is None:
            def client_factory(spec):
                from openai import OpenAI
                return OpenAI(api_key=_load_api_key(), timeout=90.0, max_retries=0)
        local = threading.local()
        clients, client_lock = [], threading.Lock()

        def worker(branch):
            key = branch_key(branch)
            history = resume_history(branch, store)
            for number in range(len(history) + 1, branch['end'] + 1):
                if store.stop.is_set():
                    break
                obs = observation(branch, number, history)
                try:
                    spec = branch['spec']
                    recovered = store.recover_action(key, number) if spec['kind'] == 'openai' else None
                    if recovered:
                        decision = SimpleNamespace(action=int(recovered[0] == 'Buy'), metadata={'model': recovered[1]})
                    elif spec['kind'] == 'openai':
                        if not hasattr(local, 'client'):
                            local.client = client_factory(spec)
                            with client_lock:
                                clients.append(local.client)
                        proxy = RequestProxy(local.client, store, key, number)
                        manager = OpenAIManager(spec, client=SimpleNamespace(responses=proxy))
                        decision = manager.decide(obs)
                    else:
                        decision = make_manager(spec).decide(obs)
                    store.save(key, record(branch, obs, decision))
                    append_history(history, obs, decision.action, branch['episode'][number - 1]['ground_truth'])
                except Exception as error:
                    if not store.stop.is_set():
                        store.failure(key, number, error)
                    break  # Never skip a failed round and continue a broken history.

        selected = [b for b in branches if len(store.saved(branch_key(b))) < b['end'] - b['error_round'] + 1]
        if max_branches is not None:
            selected = selected[:max_branches]
        finished = threading.Event()

        def monitor():
            while not finished.wait(30):
                print(json.dumps(store.snapshot()), flush=True)
                export(output, store)

        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                # Seed-priority queue; idle workers need not wait for the last
                # continuation of a seed before starting the next one.
                try:
                    list(pool.map(worker, selected))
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
            export(output, store)
        report = {**store.snapshot(), 'planned_decisions': sum(b['end'] - b['error_round'] + 1 for b in branches),
                  'planned_api_decisions': sum(b['end'] - b['error_round'] + 1 for b in branches if b['spec']['kind'] == 'openai'),
                  'complete_branches': store.db.execute('SELECT count(*) FROM decisions WHERE round=?', (config['continue_through_round'],)).fetchone()[0],
                  'planned_branches': len(branches)}
        (state / 'state.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2), flush=True)
        store.db.close()
    (Path(output) / '.run.lock').unlink(missing_ok=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RESULTS)
    parser.add_argument('--state-root', type=Path)
    parser.add_argument('--workers', type=int, default=63)
    parser.add_argument('--max-branches', type=int)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.dry_run:
        config, _, branches = prepare(args.output)
        print(json.dumps({'branches': len(branches), 'decisions': sum(b['end'] - b['error_round'] + 1 for b in branches),
                          'api_decisions': sum(b['end'] - b['error_round'] + 1 for b in branches if b['spec']['kind'] == 'openai'),
                          'error_rounds': config['error_rounds'], 'seeds': config['seeds'],
                          'budget_usd': config['budget_usd']}, indent=2))
        return 0
    report = run(args.output, args.workers, args.state_root, max_branches=args.max_branches)
    return 0 if report['decisions'] == report['planned_decisions'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
