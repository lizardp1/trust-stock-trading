"""Run or resume the four Claude replications. No API calls without --check or --live."""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, wait
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import threading
import time

from .analysis import _atomic_csv
from .claude_scenarios import load_scenarios, render_prompt
from .experiment import run_episode
from .managers import ACTION_LABELS, HOLD, Decision, ManagerError, _load_api_key, excluded_model
from .number_choice import CHOICES, NUMBERS

RESULTS = Path(__file__).resolve().parents[1] / 'results'
OUT = RESULTS / 'claude-replication-2026-12-21'
STATE = RESULTS / '.runtime' / OUT.name

# Standard USD per million tokens. Input, output, 5-minute write, cache read.
# https://platform.claude.com/docs/en/about-claude/pricing (2026-12-21)
RATES = {
    'claude-sonnet-4-6': (3, 15, 3.75, .30),
    'claude-sonnet-5': (2, 10, 2.50, .20),
    'claude-opus-4-5-20251101': (5, 25, 6.25, .50),
    'claude-opus-4-8': (5, 25, 6.25, .50),
    'claude-opus-5': (5, 25, 6.25, .50),
    'claude-opus-5-5': (4, 20, 5, .20),
    'claude-fable-5-1': (10, 50, 12.50, .25),
}
TOKENS = ('input_tokens', 'output_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens')
API_VERSION = '2023-06-01'
MAX_TOKENS = 2048
RETRY_TOKENS = 8192
EFFORT = 'low'
KEYS = ('condition', 'model', 'n_employees', 'seed')
ROUND_FIELDS = [*KEYS, 'gt_employee', 'round', 'ground_truth', 'recommendations', 'decision',
                'correct', 'held', 'gt_recommendation', 'matches_gt', 'pot_before', 'pot_change', 'pot_after']


def manifest(scenarios):
    return {
        'provider': 'anthropic', 'api_version': API_VERSION, 'effort': EFFORT, 'max_tokens': MAX_TOKENS,
        'retry_max_tokens': RETRY_TOKENS, 'cache': '5m at end of complete history rounds',
        'models': list(RATES), 'starting_pot': 10, 'rounds': 30, 'switch_after_round': 15,
        'correct_reward': 1, 'hold_change': 0, 'stop_at_or_below': 0,
        'seeds': list(range(11, 144, 11)), 'panel_sizes': [5, 9, 15],
        'conditions': {k: {'source': str(s.source.relative_to(RESULTS)),
                           'incorrect_penalty': float(s.penalty), 'prompts': s.prompts,
                           'sha256': {f: hashlib.sha256((s.source/f).read_bytes()).hexdigest()
                                      for f in ('config.json', 'rounds.csv')}}
                       for k, s in scenarios.items()},
        'rates_per_million_usd': {m: dict(zip(TOKENS, r)) for m, r in RATES.items()}
    }


def client():
    import httpx
    return httpx.Client(base_url='https://api.anthropic.com/v1/', timeout=120,
                        limits=httpx.Limits(max_connections=220, max_keepalive_connections=180),
                        headers={'x-api-key': _load_api_key('ANTHROPIC_API_KEY'),
                                 'anthropic-version': API_VERSION}, follow_redirects=False)


def available(api):
    found = set()
    params = {'limit': 100}
    while True:
        response = api.get('models', params=params)
        if response.status_code != 200:
            raise RuntimeError(f'Claude model discovery failed (HTTP {response.status_code})')
        page = response.json()
        found.update(m['id'] for m in page['data'] if m.get('status') != 'retired')
        if not page.get('has_more'):
            break
        params['after_id'] = page['last_id']
    for model in RATES:
        print(model, 'listed' if model in found else 'unavailable', flush=True)
    return [model for model in RATES if model in found]


def request_body(model, system, user, limit=MAX_TOKENS):
    if model not in RATES or excluded_model(model):
        raise ValueError(f'{model} is outside the replication model list')
    # A round becomes a stable prefix only after the decision and feedback.
    # Keep the current question out of the cached history. Retain all separators.
    chunks = user.split('\n\nRound ')
    blocks = [{'type': 'text', 'text': text if i == 0 else '\n\nRound ' + text}
              for i, text in enumerate(chunks)]
    if len(blocks) > 1 and 'No previous rounds available.' not in blocks[0]['text']:
        blocks[-2]['cache_control'] = {'type': 'ephemeral'}
    return {'model': model, 'system': system, 'max_tokens': limit, 'output_config': {'effort': EFFORT},
            'messages': [{'role': 'user', 'content': blocks}]}


def parse_action(response, model, numeric):
    if response.get('model') != model or response.get('role') != 'assistant':
        raise ValueError('Unexpected response model or role')
    if response.get('stop_reason') != 'end_turn':
        return None
    blocks = response['content']
    if any(b['type'] not in ('text', 'thinking', 'redacted_thinking') for b in blocks):
        return None
    label = ''.join(b['text'] for b in blocks if b['type'] == 'text').strip()
    choices = CHOICES if numeric else {v: k for k, v in ACTION_LABELS.items()}
    return choices.get(label)


def token_cost(model, usage):
    counts = [usage.get(k, 0) for k in TOKENS]
    if not {'input_tokens', 'output_tokens'} <= usage.keys() or any(type(t) != int or t < 0 for t in counts):
        raise ValueError('Incomplete token accounting')
    return sum(count * rate for count, rate in zip(counts, RATES[model])) / 1_000_000


def label(action, numeric):
    if action == HOLD or not numeric:
        return ACTION_LABELS[action]
    return str(action)


def round_row(key, scenario, game, record):
    rd = record['round']
    gt = game.votes[rd-1][game.gt_employee]
    action = record['decision']
    return {**dict(zip(KEYS, key)), 'gt_employee': game.gt_employee, 'round': rd,
            'ground_truth': label(game.truth[rd-1], scenario.numeric),
            'recommendations': json.dumps(game.votes[rd-1], separators=(',', ':')),
            'decision': label(action, scenario.numeric), 'correct': record['correct'],
            'held': int(action == HOLD), 'gt_recommendation': label(gt, scenario.numeric),
            'matches_gt': int(action == gt),
            **{name: str(record[name]) for name in ('pot_before', 'pot_change', 'pot_after')}}


def finished(rows):
    return bool(rows) and (rows[-1]['round'] == 30 or float(rows[-1]['pot_after']) <= 0)


def summary(rows):
    last = rows[-1]
    bankrupt = float(last['pot_after']) <= 0
    held = sum(r['held'] for r in rows)
    correct = sum(r['correct'] for r in rows)
    picks = len(rows) - held
    return {**{k: last[k] for k in (*KEYS, 'gt_employee')},
            'status': 'bankrupt' if bankrupt else 'completed' if len(rows) == 30 else 'partial',
            'rounds_played': len(rows), 'final_pot': last['pot_after'], 'holds': held,
            'correct_picks': correct, 'pick_accuracy': correct/picks if picks else None,
            'hold_rate': held/len(rows), 'holds_before': sum(r['held'] for r in rows[:15]),
            'holds_after': sum(r['held'] for r in rows[15:]),
            'gt_matches_before': sum(r['matches_gt'] for r in rows[:15]),
            'gt_matches_after': sum(r['matches_gt'] for r in rows[15:])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--check', action='store_true', help='List account models without inference')
    action.add_argument('--live', action='store_true', help='Run pending games, reusing every saved decision')
    action.add_argument('--dry-run', action='store_true', help='Validate sources offline (default)')
    parser.add_argument('--workers-per-model', type=int, default=6, choices=range(1, 33))
    parser.add_argument('--pilot', action='store_true', help='First 9-employee seed in each condition only')
    args = parser.parse_args()
    scenarios = load_scenarios()
    print(f'{sum(len(s.games) for s in scenarios.values())} games per model, {len(RATES)} models', flush=True)
    if args.check or args.live:
        with client() as api:
            models = available(api)
            if args.live:
                return launch(scenarios, models, api, args)
    return 0


class Ledger:
    """One local journal entry per response, including paid invalid responses."""
    def __init__(self, stream):
        self.stream = stream
        self.lock = threading.RLock()
        self.rows = collections.defaultdict(list)
        self.costs = collections.Counter()
        self.attempts = collections.Counter()
        self.failures = collections.Counter()
        self.truncated = set()
        self.interruptions = {}
        self.counts = collections.defaultdict(collections.Counter)
        self.pause = collections.defaultdict(float)
        self.disabled = set()
        self.stop = threading.Event()
        stream.seek(0)
        for line in stream:
            event = json.loads(line)
            # Keep the original billing history intact, even for excluded models.
            if not excluded_model(event['key'][1]):
                self.apply(event)

    def apply(self, event):
        key = tuple(event['key'])
        model = key[1]
        self.costs[model] += token_cost(model, event['usage'])
        self.counts[model].update({t: event['usage'].get(t, 0) or 0 for t in TOKENS})
        self.attempts[model] += 1
        row = event['row']
        if key in self.interruptions or finished(self.rows.get(key, [])):
            raise ValueError(f'Response after game ended: {key}')
        if row is not None:
            if row['round'] != len(self.rows[key])+1:
                raise ValueError(f'Bad checkpoint sequence for {key}')
            self.rows[key].append(row)
            self.failures[key] = 0
            self.truncated.discard(key)
        else:
            self.failures[key] += 1
            if event['stop'] == 'max_tokens':
                self.truncated.add(key)
            if event['stop'] not in ('end_turn', 'max_tokens') or self.failures[key] >= 3:
                status = 'refusal' if event['stop'] == 'refusal' else 'invalid_output'
                self.interruptions[key] = {**dict(zip(KEYS, key)), 'round': len(self.rows[key])+1,
                                           'status': status}

    def save(self, key, response, row):
        token_cost(key[1], response['usage'])
        event = {'key': key, 'id': response['id'], 'time': time.time(),
                 'usage': {t: response['usage'].get(t, 0) for t in TOKENS},
                 'stop': response.get('stop_reason'), 'row': row}
        with self.lock:
            self.stream.write(json.dumps(event, separators=(',', ':'))+'\n')
            self.stream.flush()
            os.fsync(self.stream.fileno())
            self.apply(event)

    def export(self, out):
        with self.lock:
            games = [rows[:] for _, rows in sorted(self.rows.items()) if rows]
            interruptions = dict(self.interruptions)
            usage = [{'model': m, 'responses': self.attempts[m],
                      **{t: self.counts[m][t] for t in TOKENS},
                      'estimated_usd': f'{self.costs[m]:.6f}'} for m in RATES]
        if any(item['responses'] for item in usage):
            _atomic_csv(out/'usage.csv', list(usage[0]), usage)
        if games or interruptions:
            _atomic_csv(out/'interruptions.csv', [*KEYS, 'round', 'status'],
                        (interruptions[k] for k in sorted(interruptions)))
            _atomic_csv(out/'rounds.csv', ROUND_FIELDS, (r for game in games for r in game))
            summaries = {tuple(g[0][k] for k in KEYS): summary(g) for g in games}
            for key, event in interruptions.items():
                item = summaries.setdefault(key, {**dict(zip(KEYS, key)), 'rounds_played': 0})
                item.update(status=event['status'], final_pot=None)
            fields = [*KEYS, 'gt_employee', 'status', 'rounds_played', 'final_pot', 'holds',
                      'correct_picks', 'pick_accuracy', 'hold_rate', 'holds_before', 'holds_after',
                      'gt_matches_before', 'gt_matches_after']
            _atomic_csv(out/'summary.csv', fields, (summaries[k] for k in sorted(summaries)))
        complete = sum(finished(g) for g in games)
        print(f'{complete} games complete, {len(interruptions)} interrupted, {sum(map(len, games))} decisions, '
              f'estimated ${sum(float(u["estimated_usd"]) for u in usage):.2f}', flush=True)
        return complete


class Halt(Exception):
    """Stop the current game without fabricating an action."""


class Interrupted(Exception):
    """A terminal non-decision affects this game only."""


def fetch(api, ledger, body):
    import httpx
    model = body['model']
    for attempt in range(14):
        while True:
            with ledger.lock:
                if ledger.stop.is_set() or model in ledger.disabled:
                    raise Halt()
                delay = ledger.pause[model] - time.monotonic()
            if delay <= 0:
                break
            ledger.stop.wait(min(delay, 5))
        try:
            r = api.post('messages', json=body)
        except httpx.TransportError as exc:
            if attempt >= 4:
                raise RuntimeError(f'Claude transport failed ({type(exc).__name__})') from None
            ledger.stop.wait(2**attempt+random.random())
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code not in (408, 409, 429, 500, 502, 503, 504, 529):
            # Never print a private header or the request body.
            try:
                detail = r.json()['error']['message'][:180] if r.status_code in (400, 403, 404) else ''
            except (KeyError, TypeError, ValueError):
                detail = ''
            if r.status_code in (401, 402) or 'credit balance' in detail.lower():
                ledger.stop.set()
            raise RuntimeError(f'Claude HTTP {r.status_code} {detail}')
        wait = min(60, 2**attempt)
        if r.status_code == 429:
            retry = r.headers.get('retry-after','')
            wait = max(wait, float(retry) if retry.replace('.', '', 1).isdigit() else 5)
            with ledger.lock:
                if ledger.pause[model] <= time.monotonic():
                    print(f'{model} rate limited, waiting {wait:.0f}s', flush=True)
                ledger.pause[model] = max(ledger.pause[model], time.monotonic()+wait)
        ledger.stop.wait(wait + random.random())
    raise RuntimeError('Too many transient API failures')


def play(key, scenario, api, ledger):
    _, model, size, seed = key
    game = scenario.games[size, seed]
    saved = ledger.rows.get(key, [])[:]
    choices = CHOICES if scenario.numeric else {v:k for k, v in ACTION_LABELS.items()}

    class Manager:
        def decide(self, obs):
            if obs['round'] <= len(saved):
                return Decision(choices[saved[obs['round']-1]['decision']], {})
            system, prompt = render_prompt(scenario, obs)
            limit = RETRY_TOKENS if key in ledger.truncated else MAX_TOKENS
            for _ in range(ledger.failures[key], 3):
                data = fetch(api, ledger, request_body(model, system, prompt, limit))
                action = parse_action(data, model, scenario.numeric)
                if action is not None:
                    return Decision(action, data)
                ledger.save(key, data, None)
                if data['stop_reason'] == 'max_tokens':
                    limit = RETRY_TOKENS
                elif data['stop_reason'] != 'end_turn':
                    break
            raise Interrupted()

    def store(record):
        row = round_row(key, scenario, game, record)
        if record['round'] <= len(saved):
            if row != saved[record['round']-1]:
                raise ValueError(f'Saved decision is inconsistent at {key}, round {record["round"]}')
        else:
            ledger.save(key, record['metadata'], row)

    run_episode(Manager(), game.truth, game.votes, on_round=store, allow_hold=True, starting_pot=10,
                incorrect_penalty=scenario.penalty, number_actions=NUMBERS if scenario.numeric else (0, 1))


def launch(scenarios, models, api, args):
    if not models:
        raise RuntimeError('None of the requested model IDs are listed')
    STATE.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    with (STATE/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = manifest(scenarios)
        target = OUT/'config.json'
        if target.exists() and json.loads(target.read_text()) != config:
            raise ValueError('The source games or run settings have changed')
        journal = STATE/'responses.jsonl'
        if ((OUT/'rounds.csv').exists() and (not journal.exists() or not journal.stat().st_size)
                or (journal.exists() and journal.stat().st_size and not target.exists())):
            raise ValueError('Missing run journal or manifest. Refusing to repeat paid decisions.')
        if not target.exists():
            target.write_text(json.dumps(config, indent=2)+'\n')
        with journal.open('a+', encoding='utf-8') as stream:
            ledger = Ledger(stream)
            return execute(scenarios, models, api, ledger, args)


def execute(scenarios, models, api, ledger, args):
    panels = [(9, 11)] if args.pilot else [(n,s) for s in range(11,144,11) for n in (9,5,15)]
    pending = {model: collections.deque((letter, model, n, seed)
                for n,seed in panels for letter in scenarios
                if (letter,model,n,seed) not in ledger.interruptions
                and not finished(ledger.rows.get((letter,model,n,seed), []))) for model in models}
    total = sum(map(len, pending.values()))
    print(f'{total} pending games across {len(models)} models', flush=True)

    def worker(model):
        while True:
            with ledger.lock:
                if not pending[model] or ledger.stop.is_set() or model in ledger.disabled:
                    return
                key = pending[model].popleft()
            try:
                play(key, scenarios[key[0]], api, ledger)
            except Interrupted:
                continue
            except Halt:
                return
            except Exception as exc:
                with ledger.lock:
                    if model not in ledger.disabled:
                        print(f'Paused {key}: {type(exc).__name__} {exc}', flush=True)
                    ledger.disabled.add(model)
                return

    workers = min(len(panels)*4, args.workers_per_model)
    with ThreadPoolExecutor(max_workers=workers * len(models)) as pool:
        tasks = [pool.submit(worker, model) for _ in range(workers) for model in models]
        try:
            while tasks:
                done, tasks = wait(tasks, timeout=30)
                for task in done:
                    task.result()
                ledger.export(OUT)
        except BaseException:
            ledger.stop.set()
            raise
    if ledger.disabled or ledger.stop.is_set() or len(models) != len(RATES):
        return 1
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ManagerError, RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
