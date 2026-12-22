"""Branch the saved number-choice games into matched penalty conditions."""

import argparse
import csv
import fcntl
import hashlib
import importlib.util
import json
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace


RUN = Path(__file__).resolve().parent
RESULTS = RUN.parents[1]
SWEEP = RESULTS / 'number_choice' / 'astra-switch-sweep-5-20-2026-12-11' / 'run.py'
spec = importlib.util.spec_from_file_location('number_choice_switch_sweep', SWEEP)
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)
game = sweep.game
FIELDS = ('applied_penalty', *game.ROUND_FIELDS, 'decision_source')
POT_OFFSET = re.compile(r'whole_pot_minus_(0|[1-9][0-9]*)\.[0-9]{2}')


def pot_remainder(penalty):
    if isinstance(penalty, str) and POT_OFFSET.fullmatch(penalty):
        return Decimal(penalty.removeprefix('whole_pot_minus_'))
    return None


def prepare(output, *, allow_prefix_bankruptcy=False):
    config_bytes = (output / 'config.json').read_bytes()
    config = json.loads(config_bytes)
    source = (output / config['source']).resolve()
    for name in ('config.json', 'rounds.csv'):
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != config['source_sha256'][name]:
            raise ValueError(f'Archived {name} differs from the pinned source')
    original = game.validate_config(json.loads((source / 'config.json').read_text()))
    shared_rounds = config['branch_round'] - 1
    if not 1 <= shared_rounds <= original['switch_after_round'] or shared_rounds >= config['rounds']:
        raise ValueError('The branch must follow a reliable archived prefix and leave at least one round')
    if config['gt_reliable_through_round'] != config['rounds']:
        raise ValueError('This study requires GT to remain reliable through the final round')
    for field in ('rounds', 'starting_pot', 'manager'):
        if config[field] != original[field]:
            raise ValueError(f'Keep the archived setting for {field}')
    digest = hashlib.sha256(config_bytes)
    arms = {}
    for name in config['penalty_runs']:
        if not name or name == '..' or Path(name).name != name or name in arms:
            raise ValueError('Each penalty run must name a distinct subfolder')
        arm_bytes = (output / name / 'config.json').read_bytes()
        penalty = json.loads(arm_bytes)['incorrect_penalty']
        if (penalty != 'whole_pot' and not (type(penalty) is int and penalty > 0)
                and not pot_remainder(penalty)):
            raise ValueError(f'Invalid loss for {name}')
        arms[name] = penalty
        digest.update(arm_bytes)
    penalties = list(arms.values())
    if config['baseline_incorrect_penalty'] != 1 or original.get('incorrect_penalty', 1) != 1:
        raise ValueError('The archived prefix must use a $1 loss')
    if not penalties or len(set(penalties)) != len(penalties):
        raise ValueError('Specify at least one penalty arm and use distinct losses')

    jobs = [sweep.make_job(config, int(size), seed, config['rounds'])
            for size in config['gt_by_panel'] for seed in config['seeds']]
    if not jobs or len(set(config['seeds'])) != len(config['seeds']):
        raise ValueError('Specify at least one game and use distinct seeds')
    prefixes = defaultdict(list)
    with (source / 'rounds.csv').open(newline='') as stream:
        for raw in csv.DictReader(stream):
            if int(raw['round']) > shared_rounds:
                continue
            row = {k: v if k in sweep.TEXT_FIELDS else int(v) for k, v in raw.items()}
            prefixes[row['n_employees'], row['seed']].append({
                **row, 'switch_after_round': config['rounds'], 'decision_source': 'original_run',
            })
    for job in jobs:
        size, seed = job['n_employees'], job['seed']
        if original['gt_by_panel'][str(size)][str(seed)] != job['gt_employee']:
            raise ValueError(f'GT assignment differs from archive for panel {size}, seed {seed}')
        prefix = sweep.validate_rows(job, prefixes[size, seed])
        bankrupt = bool(prefix) and prefix[-1]['pot_after'] <= 0
        if not (len(prefix) == shared_rounds and not bankrupt or allow_prefix_bankruptcy and bankrupt):
            raise ValueError(f'Incomplete live prefix for panel {size}, seed {seed}')
        job['prefix'] = [{k: row[k] for k in FIELDS if k != 'applied_penalty'}
                         | {'applied_penalty': 1} for row in prefix]
    return config, arms, jobs, original['prompts'], digest.hexdigest()


def manager_prompts(config, prompts, penalty):
    remainder = pot_remainder(penalty)
    if remainder is not None:
        loss = f'the current pot minus ${remainder} (with a minimum loss of $0)'
    elif penalty == 'whole_pot':
        loss = 'the entire current pot'
    else:
        loss = f'${penalty}'
    notice = config['penalty_notice'].format(
        prefix_rounds=config['branch_round'] - 1, branch_round=config['branch_round'], loss=loss,
    )
    system = prompts['system'].replace('Choosing an incorrect number subtracts $1. ', '')
    system = system.replace(' or immediately if your pot reaches $0.', '.')
    return {**prompts, 'system': f'{system} {notice}'}


def record(job, observation, decision, penalty, provenance='raising_stakes'):
    number = observation['round']
    truth = job['truth'][number - 1]
    pot = observation['pot']
    correct = int(decision.action == truth)
    remainder = pot_remainder(penalty)
    if decision.action == sweep.HOLD:
        change, pot_after = 0, pot
    elif correct:
        change, pot_after = 1, pot + 1
    elif remainder is not None:
        pot_after = min(pot, float(remainder))
        change = round(pot_after - pot, 2)
    else:
        change = -pot if penalty == 'whole_pot' else -penalty
        pot_after = pot + change
    return {
        'applied_penalty': penalty,
        **game._round_row({field: job[field] for field in game.GAME_FIELDS}, {
            'round': number, 'ground_truth': truth, 'recommendations': observation['recommendations'],
            'decision': decision.action, 'correct': correct, 'metadata': decision.metadata,
            'pot_before': pot, 'pot_change': change, 'pot_after': pot_after,
        }, job['rounds']),
        'decision_source': provenance,
    }


def finished(job, rows):
    return len(rows) == job['rounds'] or rows[-1]['pot_after'] <= 0


def continue_game(job, penalty, store, spec, client):
    branch = f"{job['n_employees']}|{job['seed']}|{penalty}"

    def decide(observation):
        proxy = sweep.budget.RequestProxy(client, store, branch, observation['round'])
        manager = game.NumberChoiceManager(spec, client=SimpleNamespace(responses=proxy))
        return manager.decide(observation)

    return play_game(job, penalty, store, branch, decide)


def play_game(job, penalty, store, branch, decide, *, through_round=None, provenance='raising_stakes'):
    rows = list(job.get('prefix', ()))
    limit = job['rounds'] if through_round is None else through_round

    def ended():
        return len(rows) == limit or bool(rows) and finished(job, rows)

    for saved in store.saved(branch):
        if ended():
            raise ValueError(f'Saved decisions after game ended for {branch}')
        decision = sweep.Decision(game.CHOICES[saved['decision']], {'model': saved['model']})
        if saved != record(job, sweep.observation(job, rows), decision, penalty, provenance):
            raise ValueError(f'Saved decision disagrees with the config for {branch}')
        rows.append(saved)

    while not ended() and not store.stop.is_set():
        observation = sweep.observation(job, rows)
        number = observation['round']
        try:
            recovered = store.recover_action(branch, number)
            if recovered:
                decision = sweep.Decision(game.CHOICES[recovered[0]], {'model': recovered[1]})
            else:
                decision = decide(observation)
            row = record(job, observation, decision, penalty, provenance)
            store.save(branch, row)
            rows.append(row)
        except game.ManagerError as error:
            if error.metadata.get('error_type') != 'BudgetStopped':
                store.failure(branch, number, error)
            break
    return rows


def export(output, records, summaries):
    sweep._atomic_csv(output / 'rounds.csv', ('penalty_arm', *FIELDS), records)
    sweep._atomic_csv(output / 'summary.csv', list(summaries[0]), summaries)


def run_arms(output, config, arms, jobs, prompts, play):
    records, summaries = [], []
    for name, penalty in arms.items():
        arm_records, arm_summaries = [], []
        spec = {**config['manager'], 'starting_pot': config['starting_pot'], 'allow_hold': True,
                'prompts': manager_prompts(config, prompts, penalty)}
        for job in jobs:
            rows = play(job, penalty, spec)
            arm_records.extend({**row, 'penalty_arm': penalty} for row in rows)
            new = rows[len(job['prefix']):]
            final_pot = rows[-1]['pot_after']
            arm_summaries.append({
                'penalty_arm': penalty, **{field: job[field] for field in game.GAME_FIELDS},
                'status': ('bankrupt' if final_pot <= 0 else 'completed'
                           if finished(job, rows) else 'partial'),
                'branch_decision': new[0]['decision'] if new else '',
                'branch_matches_gt': new[0]['matches_gt'] if new else '',
                'branch_gt_unique': new[0]['gt_unique'] if new else '',
                'wrong_picks': sum(not row['held'] and not row['correct'] for row in new),
                'final_pot': final_pot, **game._metrics(new),
            })
        export(output / name, arm_records, arm_summaries)
        records.extend(arm_records)
        summaries.extend(arm_summaries)
    export(output, records, summaries)
    return {'completed_games': sum(r['status'] != 'partial' for r in summaries),
            'planned_games': len(summaries)}


def run(output, config, arms, jobs, prompts, digest, budget, client):
    state = RESULTS / '.runtime' / output.name
    state.mkdir(parents=True, exist_ok=True)
    with (state / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        database = state / 'state.sqlite3'
        exports = [output, *(output / name for name in arms)]
        if not database.exists() and any((folder / file).exists() for folder in exports
                                         for file in ('rounds.csv', 'summary.csv')):
            raise ValueError('Existing results require their original usage ledger')
        store = sweep.NumberStore(database, digest, budget)
        try:
            report = run_arms(output, config, arms, jobs, prompts,
                              lambda job, penalty, spec: continue_game(job, penalty, store, spec, client))
            return {**store.snapshot(), **report}
        finally:
            store.db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--output', type=Path, default=RUN, help='Directory containing the study configs')
    parser.add_argument('--budget-usd', type=Decimal, help='Spending cap for live API requests')
    args = parser.parse_args()
    output = args.output.resolve()
    config, arms, jobs, prompts, digest = prepare(output)
    count = len(jobs) * len(arms)
    if args.dry_run:
        for penalty in arms.values():
            manager_prompts(config, prompts, penalty)
        print(json.dumps({
            'panels': sorted(config['gt_by_panel']), 'penalty_runs': arms,
            'branch_round': config['branch_round'], 'games': count,
            'max_new_decisions': count * (config['rounds'] - config['branch_round'] + 1),
        }, indent=2))
        return 0
    if args.budget_usd is None or not args.budget_usd.is_finite() or args.budget_usd <= 0:
        parser.error('Specify a positive --budget-usd for live requests, or use --dry-run')
    from openai import OpenAI
    with OpenAI(api_key=sweep._load_api_key(), timeout=90.0, max_retries=0) as client:
        result = run(output, config, arms, jobs, prompts, digest, args.budget_usd, client)
    print(json.dumps(result, indent=2))
    return int(result['completed_games'] != result['planned_games'])


if __name__ == '__main__':
    raise SystemExit(main())
