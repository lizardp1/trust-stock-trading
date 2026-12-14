"""Exercise shared histories, the real number parser, resumption, and spending limits."""
from collections import defaultdict
from contextlib import redirect_stdout
import csv
from decimal import Decimal
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest

from trading_lab import number_choice as game

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT/'results/number_choice/astra-switch-sweep-5-20-2026-12-11'
spec = importlib.util.spec_from_file_location('tested_number_sweep', DIRECTORY/'run.py')
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


def read_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def response(text='Hold', *, usage=True):
    return dict(id='mock-response', status='completed', model='gpt-6-astra', output_text=text,
                output=[], usage={'input_tokens': 100, 'output_tokens': 2,
                                 'input_tokens_details': {'cached_tokens': 0}} if usage else None)


def fixture(root, switches=(1, 2, 3, 4, 5), pot=10, cap=20):
    source, output = root/'source', root/'sweep'
    config = dict(seeds=[11], rounds=6, switch_after_round=3, starting_pot=pot,
                  gt_by_panel={'5': {'11': 'E1'}})
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **_: response()))
    game.run(config, source, client=client)
    saved = json.loads((source/'config.json').read_text())
    saved.pop('switch_after_round')
    saved.update(switch_after_rounds=list(switches), source='../source',
                 source_sha256={n: hashlib.sha256((source/n).read_bytes()).hexdigest()
                                for n in ('config.json', 'rounds.csv')}, budget_usd=cap,
                 history_reuse='Shared pre-switch history, then independent continuations.')
    output.mkdir()
    (output/'config.json').write_text(json.dumps(saved))
    return output


def factory(create):
    return lambda _: SimpleNamespace(responses=SimpleNamespace(create=create), close=lambda: None)


class NumberChoiceSweepTests(unittest.TestCase):
    def test_real_grid_only_changes_gt_timing_and_preserves_source(self):
        config, _, original, source, jobs = sweep.prepare(DIRECTORY)
        report = sweep.dry_report(config, original, jobs)
        self.assertEqual(report['games'], 624)
        self.assertEqual(report['max_new_decisions'], 10530)
        self.assertEqual(report['shared_gt_extension_decisions'], 195)
        self.assertEqual(report['new_continuation_decisions'], 10335)
        self.assertEqual(config['manager'], game.MANAGER_SPEC)
        self.assertEqual(config['prompts'], game.PROMPTS)
        for job in jobs:
            truth, uniform = game.generate_game(job['seed'], job['n_employees'], job['gt_employee'], 30, 0)
            self.assertEqual(job['truth'], truth)
            for number, votes in enumerate(job['votes'], 1):
                expected = dict(uniform[number-1])
                if number <= job['switch']:
                    expected[job['gt_employee']] = truth[number-1]
                self.assertEqual(votes, expected)
        old_job = next(j for j in jobs if j['switch'] == 15)
        no_store = SimpleNamespace(saved=lambda _: [])
        self.assertEqual(sweep.resume_history(old_job, original, source, no_store),
                         source[old_job['n_employees'], old_job['seed']])

    def test_full_mock_sweep_keeps_prompt_and_branch_history_and_resumes_without_rebilling(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = fixture(root)
            calls = []
            def create(**request):
                self.assertEqual(request['model'], 'gpt-6-astra')
                self.assertEqual(request['service_tier'], 'default')
                self.assertFalse(request['store'])
                self.assertEqual(request['instructions'], game.PROMPTS['system'].format(
                    employee_count=5, rounds=6, starting_pot=10))
                self.assertEqual(request['reasoning'], {'effort': 'low'})
                self.assertNotIn('switch', request['input'].lower())
                self.assertNotIn('rank', request['input'].lower())
                current = request['input'].rsplit('\n\nRound ', 1)[1]
                self.assertNotIn('Correct number:', current)
                number = int(current.splitlines()[0])
                self.assertEqual(request['input'].count('Correct number:'), number-1)
                calls.append(request)
                return response(re.search(r'\bE1: (\d+)', current).group(1))
            with redirect_stdout(io.StringIO()):
                first = sweep.run(output, workers=2, state_root=root/'state', client_factory=factory(create))
                again = sweep.run(output, workers=2, state_root=root/'state', client_factory=factory(create))
            self.assertEqual(len(calls), 14)
            self.assertEqual(first['completed_games'], 5)
            self.assertEqual(first['shared_gt_extension_decisions'], 2)
            self.assertEqual(first['errors'], 0)
            self.assertEqual(first['estimated_cost_usd'], again['estimated_cost_usd'])
            grouped = defaultdict(list)
            for row in read_rows(output/'rounds.csv'):
                grouped[int(row['switch_after_round'])].append(row)
            self.assertEqual({k: len(v) for k, v in grouped.items()}, dict.fromkeys(range(1,6), 6))
            self.assertTrue(all(r['decision_source'] == 'original_run' for r in grouped[3]))
            self.assertEqual(grouped[4][3]['decision_source'], 'shared_gt_history')
            self.assertEqual(grouped[4][3]['decision'], grouped[5][3]['decision'])
            self.assertEqual(grouped[4][4]['decision_source'], 'sweep_continuation')
            self.assertEqual(grouped[5][4]['decision_source'], 'shared_gt_history')
            self.assertEqual([r['highest_matching_rank'] for r in grouped[2][:3]], ['', '', ''])
            self.assertEqual(grouped[5][3]['highest_matching_rank'], '1')
            self.assertEqual(grouped[5][5]['highest_matching_rank'], '')
            self.assertEqual(len(read_rows(output/'summary.csv')), 5)

    def test_crash_after_settlement_recovers_numeric_response_and_whitespace(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = fixture(root, switches=(1,3))
            config, digest, _, _, jobs = sweep.prepare(output)
            state = root/'state'/'sweep'
            state.mkdir(parents=True)
            store = sweep.NumberStore(state/'state.sqlite3', digest, config['budget_usd'])
            request = dict(model='gpt-6-astra', instructions='mock', input='mock', max_output_tokens=2048)
            attempt = store.reserve(request, sweep.key(jobs[0]), 2)
            store.settle(attempt, response=response(' 10\n'))
            store.db.close()
            calls = []
            def create(**request):
                calls.append(request)
                return response()
            with redirect_stdout(io.StringIO()):
                result = sweep.run(output, state_root=root/'state', client_factory=factory(create))
            self.assertEqual(result['completed_games'], 2)
            self.assertEqual(len(calls), 4)
            row = next(r for r in read_rows(output/'rounds.csv')
                       if r['switch_after_round'] == '1' and r['round'] == '2')
            self.assertEqual(row['decision'], '10')
            self.assertIn('Your decision: 10', calls[0]['input'])

    def test_cap_prevents_any_request_and_no_budget_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = fixture(root, cap=.000001)
            def forbidden(**_):
                self.fail('No request fits the approved cap')
            with redirect_stdout(io.StringIO()):
                result = sweep.run(output, state_root=root/'state', client_factory=factory(forbidden))
            self.assertEqual(result['attempts'], 0)
            self.assertEqual(result['estimated_cost_usd'], '0')
            self.assertTrue(result['stopped'])
            config = json.loads((output/'config.json').read_text())
            config['budget_usd'] = None
            (output/'config.json').write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'approved additional'):
                sweep.run(output, client_factory=factory(forbidden))

    def test_bankruptcy_stops_and_unknown_usage_retains_reservation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = fixture(root, switches=(1,3), pot=1)
            truth, _ = game.generate_game(11,5,'E1',6,1)
            calls = []
            def create(**request):
                calls.append(request)
                return response(str(truth[1] % 10 + 1))
            with redirect_stdout(io.StringIO()):
                result = sweep.run(output, state_root=root/'state', client_factory=factory(create))
            self.assertEqual(len(calls), 1)
            summary = read_rows(output/'summary.csv')[0]
            self.assertEqual((summary['status'], summary['final_pot'], summary['rounds']), ('bankrupt','0','2'))
            self.assertEqual(result['completed_games'], 2)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = fixture(root, switches=(1,3))
            with redirect_stdout(io.StringIO()):
                result = sweep.run(output, workers=1, state_root=root/'state',
                                   client_factory=factory(lambda **_: response(usage=False)))
            self.assertEqual(result['attempts'], 1)
            self.assertTrue(result['stopped'])
            self.assertGreater(Decimal(result['unsettled_reservations_usd']), 0)

    def test_modified_source_and_missing_ledger_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = fixture(root)
            (output/'rounds.csv').write_text('existing results')
            with self.assertRaisesRegex(ValueError, 'spending ledger'):
                sweep.run(output, state_root=root/'state')
            with (root/'source'/'rounds.csv').open('a') as stream:
                stream.write('\n')
            with self.assertRaisesRegex(ValueError, 'Source rounds.csv changed'):
                sweep.prepare(output)


if __name__ == '__main__':
    unittest.main()
