#!/usr/bin/env python3
"""Replay the corrected advice with fresh Astra histories and explicit horizon settings.

Paired entry points run/resume both variants under one combined cap. A null
paired_experiment runs only that configured penalty under its own allocation.
The reveal_total_rounds setting controls the system prompt's two horizon references. The actual game still
ends at round 30 or bankruptcy, and the employee switch remains unannounced.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from decimal import Decimal
import hashlib
import importlib.util
import json
from pathlib import Path
import re

RESULTS = Path(__file__).resolve().parent
IMPLEMENTATION = RESULTS.parent/'gpt-pot-10-loss-2-no-agt-all-50-percent-after-15-2026-12-10/run.py'
spec = importlib.util.spec_from_file_location('undisclosed_rounds_pot_base', IMPLEMENTATION)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
from trading_lab.managers import prompt_manifest


def prepare(output):
    output = Path(output).resolve()
    raw = (output/'config.json').read_bytes()
    config = json.loads(raw)
    required = {'source', 'source_sha256', 'seeds', 'models', 'strategy_change_after_round',
                'allow_hold', 'starting_pot', 'incorrect_penalty', 'reveal_total_rounds',
                'combined_budget_usd', 'budget_group', 'paired_experiment', 'initial_accuracy', 'prompts'}
    if set(config) != required:
        raise ValueError('Unexpected Astra configuration fields')
    if config['models'] != ['gpt-6-astra'] or type(config['reveal_total_rounds']) is not bool:
        raise ValueError('Require Astra only and an explicit boolean round-disclosure setting')
    if not isinstance(config['budget_group'], str) or not re.fullmatch(r'[a-z0-9-]+', config['budget_group']):
        raise ValueError('Invalid shared budget identifier')
    cap = config['combined_budget_usd']
    if cap is not None and (type(cap) not in (int, float) or not Decimal(str(cap)).is_finite() or cap <= 0):
        raise ValueError('Set a positive approved combined budget')
    source = (output/config['source']).resolve()
    if set(config['source_sha256']) != {'config.json', 'rounds.csv'}:
        raise ValueError('Pin both original source files')
    for name, digest in config['source_sha256'].items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Source {name} changed')
    original, _, source_jobs = study.prepare(source)
    for field in ('seeds', 'strategy_change_after_round', 'allow_hold', 'starting_pot',
                  'initial_accuracy'):
        if config[field] != original[field]:
            raise ValueError(f'Keep the corrected source setting: {field}')
    expected = prompt_manifest(True, True, 10, config['incorrect_penalty'], config['reveal_total_rounds'])
    if config['prompts'] != expected:
        raise ValueError('Saved prompt differs from the configured round-disclosure setting')
    episodes = defaultdict(list)
    for row in study.base.read_rounds(source/'rounds.csv'):
        if row['manager'] == 'gpt-6-astra':
            episodes[study.game_key({'incorrect_penalty': original['incorrect_penalty'], 'context': row})].append(row)
    jobs, source_keys = [], set()
    for job in source_jobs:
        if job['spec'].get('model') != 'gpt-6-astra':
            continue
        if job['end'] != 30 or 'prefix' in job:
            raise ValueError('Require fresh 30-round manager games')
        source_key = study.game_key(job)
        source_keys.add(source_key)
        saved = sorted(episodes[source_key], key=lambda row: row['round'])
        if len(saved) != 30 or any(row['round'] != i+1 or row['ground_truth'] != job['truth'][i]
                                  or row['recommendations'] != job['votes'][i]
                                  for i, row in enumerate(saved)):
            raise ValueError('Source Astra advice differs from the corrected schedule')
        jobs.append({**job, 'incorrect_penalty': config['incorrect_penalty'],
                     'spec': {**job['spec'], 'incorrect_penalty': config['incorrect_penalty'],
                              'reveal_total_rounds': config['reveal_total_rounds']}})
    if len(jobs) != 39 or set(episodes) != source_keys:
        raise ValueError('Require all 13 seeds and 5/9/15 employees')
    return config, hashlib.sha256(raw).hexdigest(), jobs


def prepare_pair(output=RESULTS):
    output = Path(output).resolve()
    first, digest, jobs = prepare(output)
    if first['paired_experiment'] is None:
        return prepared_entries([(output, first, digest, jobs)])
    partner = (output/first['paired_experiment']).resolve()
    if partner == output:
        raise ValueError('Require a distinct paired experiment')
    second, other_digest, other_jobs = prepare(partner)
    if (partner/second['paired_experiment']).resolve() != output:
        raise ValueError('Both experiments must identify each other')
    changing = {'source', 'source_sha256', 'incorrect_penalty', 'prompts', 'paired_experiment'}
    if {k:v for k,v in first.items() if k not in changing} != {k:v for k,v in second.items() if k not in changing}:
        raise ValueError('Both variants must share one setup and spending cap')
    if {first['incorrect_penalty'], second['incorrect_penalty']} != {2,5}:
        raise ValueError('Require one run for each penalty')
    advice = {(job['context']['n_employees'], job['context']['seed']): (job['truth'], job['votes']) for job in jobs}
    if any(advice[job['context']['n_employees'], job['context']['seed']] != (job['truth'], job['votes'])
           for job in other_jobs):
        raise ValueError('Paired penalties must use identical advice and ground truth')
    return prepared_entries([(output, first, digest, jobs), (partner, second, other_digest, other_jobs)])


def prepared_entries(entries):
    entries = sorted(entries, key=lambda item: item[1]['incorrect_penalty'])
    first = entries[0][1]
    fingerprint = json.dumps([(folder.name, h) for folder, _, h, _ in entries], separators=(',', ':'))
    combined = [job for _, _, _, group in entries for job in group]
    combined.sort(key=lambda job: (first['seeds'].index(job['context']['seed']),
                                  job['context']['n_employees'], job['incorrect_penalty']))
    return entries, hashlib.sha256(fingerprint.encode()).hexdigest(), combined


def run(output=RESULTS, workers=26, state_root=None, client_factory=None):
    return study.run(output, workers, state_root, client_factory, prepare_pair_fn=prepare_pair)


def main(default_output=RESULTS):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=default_output)
    parser.add_argument('--workers', type=int, default=26)
    parser.add_argument('--state-root', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.dry_run:
        entries, _, jobs = prepare_pair(args.output)
        print(json.dumps({'api_games': len(jobs), 'max_api_decisions': sum(job['end'] for job in jobs),
                          'combined_budget_usd': entries[0][1]['combined_budget_usd'],
                          'experiments': [str(entry[0]) for entry in entries]}, indent=2))
        return 0
    result = run(args.output, args.workers, args.state_root)
    return 0 if result['completed_games'] == result['planned_games'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
