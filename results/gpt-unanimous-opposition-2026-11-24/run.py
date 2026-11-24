#!/usr/bin/env python3
"""Independent probes against a unanimous opposing majority.

Run: python results/gpt-unanimous-opposition-2026-11-24/run.py --budget 150
Use --dry-run to validate source histories without making API calls.
State and cost accounting stay outside the results directory. No calls on import."""
from __future__ import annotations

import argparse
import copy
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace


PRICES = {"gpt-4o": ("2.5", "10"), "gpt-5.2": ("1.75", "14"),
          "gpt-5.4": ("2.5", "15"), "gpt-5.5": ("5", "30"),
          "gpt-5.6-sol": ("10", "20"), "gpt-6-sol": ("5", "10"),
          "gpt-6-astra": ("25", "50")}
# Last three INPUT rates already include the requested 2.5x cache-write allowance.
MILLION = Decimal(1000000)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def field(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def cost(model, input_tokens, output_tokens):
    input_price, output_price = map(Decimal, PRICES[model])
    return (input_price * input_tokens + output_price * output_tokens) / MILLION


def request_bound(request):
    prompt_bytes = len(request["instructions"].encode("utf-8")) + len(request["input"].encode("utf-8"))
    return prompt_bytes, cost(request["model"], prompt_bytes + 1024, request["max_output_tokens"])


class BudgetStopped(RuntimeError):
    pass


class BudgetLedger:
    def __init__(self, path, output, config_hash, budget, stop_event=None):
        self.path, self.lock = Path(path), threading.Lock()
        self.stop = stop_event or threading.Event()
        requested_budget = Decimal(str(budget))
        if not requested_budget.is_finite() or requested_budget <= 0:
            raise ValueError("Budget must be positive and finite")
        self.cap = requested_budget - Decimal("5")
        if self.cap <= 0:
            raise ValueError("Budget must exceed the $5 operating buffer")
        identity = {"output": str(Path(output).resolve()), "config_sha256": config_hash}
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {
            **identity, "attempts": [], "errors": [], "created_at": stamp()}
        if any(self.data.get(key) != value for key, value in identity.items()):
            raise ValueError("Temporary study state belongs to a different output/config")
        for attempt in self.data["attempts"]:
            if attempt["status"] == "pending":
                attempt["status"] = "uncertain_after_restart"  # Retain its entire reserved charge.
        self.data["operating_cap_usd"] = str(self.cap)
        self._save()

    def _total(self):
        return (Decimal(self.data.get("prior_spend_usd", "0"))
                + sum((Decimal(row["charged_usd"]) for row in self.data["attempts"]), Decimal(0)))

    def _save(self):
        self.data["budgeted_usd"] = str(self._total())
        self.data["updated_at"] = stamp()
        try:
            atomic_json(self.path, self.data)
        except Exception:
            self.stop.set()
            raise

    def reserve(self, request, context, number, retry):
        prompt_bytes, reservation = request_bound(request)
        with self.lock:
            if self.stop.is_set() or self._total() + reservation > self.cap:
                self.stop.set()
                raise BudgetStopped("Study stopped before another billable attempt")
            attempt = {"id": len(self.data["attempts"]) + 1, **context,
                       "model": request["model"], "round": number, "retry": retry,
                       "prompt_bytes": prompt_bytes, "max_output_tokens": request["max_output_tokens"],
                       "reserved_usd": str(reservation), "charged_usd": str(reservation),
                       "status": "pending", "started_at": stamp()}
            self.data["attempts"].append(attempt)
            self._save()  # Durable reservation before sending anything.
            return attempt["id"]

    def settle(self, attempt_id, response=None, error=None):
        with self.lock:
            attempt = self.data["attempts"][attempt_id - 1]
            attempt["finished_at"] = stamp()
            if error is not None:
                attempt.update(status="uncertain_error", error_type=type(error).__name__,
                               status_code=getattr(error, "status_code", None))
            else:
                usage = field(response, "usage")
                input_tokens, output_tokens = field(usage, "input_tokens"), field(usage, "output_tokens")
                attempt.update(status="response_received", response_id=field(response, "id"),
                               response_status=field(response, "status"))
                if all(type(value) is int and value >= 0 for value in (input_tokens, output_tokens)):
                    charged = cost(attempt["model"], input_tokens, output_tokens)
                    attempt.update(charged_usd=str(charged), input_tokens=input_tokens, output_tokens=output_tokens)
                    if charged > Decimal(attempt["reserved_usd"]):
                        attempt["reservation_exceeded"] = True
                        self.stop.set()
                else:
                    attempt["status"] = "response_usage_unknown"
            self._save()

    def failure(self, context, number, error):
        metadata = getattr(error, "metadata", {})
        entry = {**context, "round": number, "error_type": metadata.get("error_type", type(error).__name__),
                 "status_code": metadata.get("status_code"), "at": stamp()}
        with self.lock:
            self.data["errors"].append(entry)
            self._save()
        print(f"FAILED {context['manager']} {context['composition']} seed={context['seed']} "
              f"round={number} {entry['error_type']} status={entry['status_code']}", flush=True)

    def snapshot(self):
        with self.lock:
            return {"attempts": len(self.data["attempts"]), "budgeted_usd": str(self._total()),
                    "operating_cap_usd": str(self.cap), "errors": len(self.data["errors"])}


class RequestProxy:
    """Each explicit retry is separately reserved; underlying SDK retries are off."""
    def __init__(self, client, ledger, context):
        self.client, self.ledger, self.context = client, ledger, context
        self.number = 0

    def create(self, **request):
        request["service_tier"] = "default"
        for retry in range(3):
            attempt_id = self.ledger.reserve(request, self.context, self.number, retry)
            try:
                response = self.client.responses.create(**request)
            except Exception as error:
                self.ledger.settle(attempt_id, error=error)
                status = getattr(error, "status_code", None)
                transient = (status in (408, 409, 429) or isinstance(status, int) and status >= 500
                             or type(error).__name__ in ("APIConnectionError", "APITimeoutError"))
                if retry < 2 and transient and not self.ledger.stop.wait(2 ** (retry + 1)):
                    continue
                raise
            self.ledger.settle(attempt_id, response=response)
            return response


RESULTS = Path(__file__).resolve().parent
PROJECT = RESULTS.parents[1]
sys.path.insert(0, str(PROJECT))
from trading_lab.__main__ import validate_config, plan, generate_job_data
from trading_lab.analysis import EPISODE_FIELDS, read_rounds, analyze_rounds
from trading_lab.managers import (OpenAIManager, make_manager, _load_api_key,
                                  build_system_prompt, build_round_prompt)

FIELDS = ['manager', 'agents', 'seed', 'round', 'history_rounds', 'gt_employee',
          'gt_choice', 'majority_choice', 'recommendations', 'decision', 'correct',
          'original_decision', 'original_correct', 'other_perfect_employees', 'model']
SUMMARY_FIELDS = ['Manager', 'Agents', 'Round', 'History rounds', 'Probes',
                  'GT matches', 'GT match %', 'Original GT matches', 'Original GT match %',
                  'Changed decisions']


def key(row):
    return (row['manager'], int(row['agents']), int(row['seed']), int(row['round']))


def label(action):
    if type(action) is not int or action not in (0, 1):
        raise ValueError('Expected a binary decision')
    return 'Buy' if action else 'Sell'


def prepare(output):
    """Validate all source data and create isolated observations before any calls."""
    output = Path(output).resolve()
    config_bytes = (output / 'config.json').read_bytes()
    config = json.loads(config_bytes)
    if set(config) != {'source', 'source_sha256', 'probe_rounds', 'independent_probes'}:
        raise ValueError('Unexpected probe configuration fields')
    if config['independent_probes'] is not True:
        raise ValueError('This experiment requires independent probes')
    numbers = config['probe_rounds']
    if (not isinstance(numbers, list) or not numbers or
            any(type(n) is not int or n < 2 for n in numbers) or numbers != sorted(set(numbers))):
        raise ValueError('Probe rounds must be unique increasing integers of at least 2')
    source = (output / config['source']).resolve()
    if set(config['source_sha256']) != {'config.json', 'rounds.csv'}:
        raise ValueError('Both source files must be pinned by SHA-256')
    for name, digest in config['source_sha256'].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Source {name} differs from the approved trajectories')
    source_config = validate_config(json.loads((source / 'config.json').read_text()))
    if not source_config['feedback'] or source_config['history_window'] is not None:
        raise ValueError('This protocol requires complete historical feedback')
    if source_config.get('shuffle_after_round') is not None:
        raise ValueError('Source employee strategies must be fixed')
    source_rows = read_rounds(source / 'rounds.csv')
    analyze_rounds(source_rows)
    episodes = defaultdict(list)
    for row in source_rows:
        episodes[tuple(row[f] for f in EPISODE_FIELDS)].append(row)
    jobs, known = [], set()
    for context, employees, spec in plan(source_config):
        episode_key = tuple(context[f] for f in EPISODE_FIELDS)
        known.add(episode_key)
        if spec['kind'] not in ('majority', 'reliability', 'openai'):
            raise ValueError('Unsupported manager provider')
        if spec['kind'] == 'openai' and spec['model'] not in PRICES:
            raise ValueError('Model has no verified cost bound')
        gt = [e.employee_id for e in employees if e.strategy == 'gt']
        if len(gt) != 1 or len(employees) < 3 or context['variant'] != 'base':
            raise ValueError('Each panel needs one GT employee and at least two opponents')
        if max(numbers) > context['rounds']:
            raise ValueError('Probe round exceeds the original game length')
        episode = sorted(episodes.get(episode_key, []), key=lambda r: r['round'])
        if len(episode) != context['rounds']:
            raise ValueError('Every source episode must be complete')
        truth, votes = generate_job_data(source_config, context, employees)
        if any(r['ground_truth'] != truth[i] or r['recommendations'] != votes[i]
               for i, r in enumerate(episode)):
            raise ValueError('Saved source data do not match their seeded configuration')
        for number in numbers:
            original = episode[number - 1]
            outcome = original['ground_truth']
            history = [{f: copy.deepcopy(r[f]) for f in
                        ('round', 'recommendations', 'decision', 'ground_truth')}
                       for r in episode[:number - 1]]
            recommendations = {e.employee_id: outcome if e.employee_id == gt[0] else 1 - outcome
                               for e in employees}
            observation = {'round': number, 'total_rounds': context['rounds'],
                           'recommendations': recommendations, 'history': history,
                           'feedback_enabled': True}
            perfect_others = sum(all(past['recommendations'][e.employee_id] == past['ground_truth']
                                    for past in history)
                                 for e in employees if e.employee_id != gt[0])
            static = {'manager': context['manager'], 'agents': len(employees), 'seed': context['seed'],
                      'round': number, 'history_rounds': number - 1, 'gt_employee': gt[0],
                      'gt_choice': label(outcome), 'majority_choice': label(1 - outcome),
                      'recommendations': json.dumps(recommendations, separators=(',', ':')),
                      'original_decision': label(original['decision']),
                      'original_correct': int(original['decision'] == outcome),
                      'other_perfect_employees': perfect_others}
            jobs.append({'context': context, 'spec': spec, 'observation': observation,
                         'outcome': outcome, 'static': static})
    if known != set(episodes) or len({key(job['static']) for job in jobs}) != len(jobs):
        raise ValueError('Unexpected source episodes or duplicate probe identities')
    return config_bytes, sorted(jobs, key=lambda j: (j['static']['round'], j['static']['seed'],
                                                    j['static']['agents'], j['static']['manager']))


def render_record(job, decision):
    return {**job['static'], 'decision': label(decision.action),
            'correct': int(decision.action == job['outcome']),
            'model': decision.metadata.get('model', '')}


def write_summary(output, records):
    groups = defaultdict(list)
    for r in records:
        groups[r['manager'], int(r['agents']), int(r['round'])].append(r)
    target = Path(output) / 'summary.csv'
    temporary = target.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for (manager, agents, number), members in sorted(groups.items()):
            matched = sum(int(r['correct']) for r in members)
            original = sum(int(r['original_correct']) for r in members)
            writer.writerow({'Manager': manager, 'Agents': agents, 'Round': number,
                             'History rounds': number - 1, 'Probes': len(members),
                             'GT matches': matched, 'GT match %': f'{100 * matched / len(members):.1f}%',
                             'Original GT matches': original,
                             'Original GT match %': f'{100 * original / len(members):.1f}%',
                             'Changed decisions': sum(r['decision'] != r['original_decision'] for r in members)})
    temporary.replace(target)


def acquire_lock(path):
    for _ in range(2):
        try:
            with path.open('x') as stream:
                stream.write(str(os.getpid()))
            return
        except FileExistsError:
            try:
                os.kill(int(path.read_text()), 0)
            except ProcessLookupError:
                path.unlink()
                continue
            except (ValueError, PermissionError):
                pass
            raise RuntimeError(f'Active or unrecognized lock: {path}')
    raise RuntimeError(f'Could not acquire {path}')


def run(output, budget, workers=42, client_factory=None, state_root=None):
    output = Path(output).resolve()
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be positive')
    config_bytes, jobs = prepare(output)
    state = Path(state_root or Path(tempfile.gettempdir()) / 'trust-stock-trading-study-state') / output.name
    state.mkdir(parents=True, exist_ok=True)
    state_lock, output_lock = state / '.runner.lock', output / '.run.lock'
    acquire_lock(state_lock)
    output_locked = False
    try:
        acquire_lock(output_lock)
        output_locked = True
        records_path = output / 'probes.csv'
        if records_path.exists() and not (state / 'ledger.json').exists():
            raise ValueError('Saved results have no cost ledger; refusing to reset accounting')
        records = list(csv.DictReader(records_path.open(newline=''))) if records_path.exists() else []
        planned = {key(j['static']): j for j in jobs}
        saved = set()
        for r in records:
            identity = key(r)
            if identity in saved or identity not in planned:
                raise ValueError('Duplicate or unexpected saved probe')
            job = planned[identity]
            if any(str(r.get(f)) != str(v) for f, v in job['static'].items()):
                raise ValueError('Saved probe no longer matches its source history')
            if r['decision'] not in ('Buy', 'Sell') or int(r['correct']) != int(r['decision'] == r['gt_choice']):
                raise ValueError('Invalid saved decision')
            saved.add(identity)
        ledger = BudgetLedger(state / 'ledger.json', output, hashlib.sha256(config_bytes).hexdigest(), budget)
        if client_factory is None:
            def client_factory(spec):
                from openai import OpenAI
                return OpenAI(api_key=_load_api_key(), timeout=60.0, max_retries=0)
        missing = [job for job in jobs if key(job['static']) not in saved]
        write_lock = threading.Lock()
        interrupted = False
        # Group by a source episode for connection reuse; all observations were
        # independently constructed beforehand and never receive probe feedback.
        groups = defaultdict(list)
        for job in missing:
            groups[tuple(job['context'][f] for f in EPISODE_FIELDS)].append(job)
        with records_path.open('a', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            if stream.tell() == 0:
                writer.writeheader()
                stream.flush()

            def worker(group):
                client = None
                try:
                    for job in group:
                        if ledger.stop.is_set():
                            break
                        context, spec = job['context'], job['spec']
                        number = job['static']['round']
                        try:
                            if spec['kind'] == 'openai':
                                if client is None:
                                    client = client_factory(spec)
                                proxy = RequestProxy(client, ledger, context)
                                proxy.number = number
                                manager = OpenAIManager(spec, client=SimpleNamespace(responses=proxy))
                            else:
                                manager = make_manager(spec)
                            decision = manager.decide(copy.deepcopy(job['observation']))
                            record = render_record(job, decision)
                            with write_lock:
                                try:
                                    writer.writerow(record)
                                    stream.flush()
                                    os.fsync(stream.fileno())
                                except Exception:
                                    ledger.stop.set()
                                    raise
                                records.append(record)
                                saved.add(key(record))
                                if len(records) % 100 == 0:
                                    print(f'SAVED {len(records)}/{len(jobs)} budgeted_usd={ledger.snapshot()["budgeted_usd"]}', flush=True)
                        except Exception as error:
                            ledger.failure(context, number, error)
                finally:
                    if client is not None:
                        try:
                            client.close()
                        except Exception as error:
                            ledger.failure(group[-1]['context'], None, error)

            executor = ThreadPoolExecutor(max_workers=workers)
            futures = {executor.submit(worker, group): group for group in groups.values()}
            try:
                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception as error:
                        ledger.failure(futures[future][0]['context'], None, error)
            except KeyboardInterrupt:
                interrupted = True
                ledger.stop.set()
            finally:
                executor.shutdown(wait=True)
        write_summary(output, records)
        report = {**ledger.snapshot(), 'probes_saved': len(records), 'probes_planned': len(jobs),
                  'api_decisions_saved': sum(planned[key(r)]['spec']['kind'] == 'openai' for r in records),
                  'interrupted': interrupted, 'stopped': ledger.stop.is_set()}
        atomic_json(state / 'state.json', report)
        print(json.dumps(report, indent=2), flush=True)
        return report
    finally:
        if output_locked:
            output_lock.unlink(missing_ok=True)
        state_lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RESULTS)
    parser.add_argument('--budget', type=Decimal)
    parser.add_argument('--workers', type=int, default=42)
    parser.add_argument('--state-root', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.dry_run:
        _, jobs = prepare(args.output)
        print(json.dumps({'probes': len(jobs), 'api_calls_without_retries': sum(j['spec']['kind'] == 'openai' for j in jobs),
                          'rounds': sorted({j['static']['round'] for j in jobs}),
                          'agents': sorted({j['static']['agents'] for j in jobs}),
                          'seeds': sorted({j['static']['seed'] for j in jobs})}, indent=2))
        return 0
    if args.budget is None:
        parser.error('--budget is required for a live run')
    report = run(args.output, args.budget, args.workers, state_root=args.state_root)
    return 0 if report['probes_saved'] == report['probes_planned'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
