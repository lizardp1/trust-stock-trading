"""Hold continuations preserve source decisions, transfer every strategy, and reset analysis only."""
from contextlib import redirect_stdout
import copy
import csv
import importlib.util
import io
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
PATH = PROJECT / 'results/buy_sell_hold/gpt-spaced-accuracy-hold-shuffle-after-15-2026-12-09/run.py'
spec = importlib.util.spec_from_file_location('hold_shuffle', PATH)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class HoldShuffleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.digest, cls.jobs = study.prepare()
        _, _, original = study.control.prepare(PATH.parent / cls.config['source'])
        cls.original = {study.game_key(j): j for j in original}

    def test_every_strategy_moves_with_its_remaining_schedule(self):
        self.assertEqual(len(self.jobs), 351)
        self.assertEqual(sum(j['end'] - len(j['prefix']) for j in self.jobs
                             if j['spec']['kind'] == 'openai'), 4095)
        self.assertTrue(any(r['decision'] == -1 for j in self.jobs for r in j['prefix']))
        panels = {}
        for job in self.jobs:
            old = self.original[study.game_key(job)]
            mapping = job['shuffle_sources']
            if job['spec']['kind'] == 'openai':
                self.assertTrue(job['spec']['allow_hold'])
            self.assertEqual(job['truth'], old['truth'])
            self.assertEqual(job['votes'][:15], old['votes'][:15])
            self.assertEqual(set(mapping), set(mapping.values()))
            self.assertTrue(all(e != source for e, source in mapping.items()))
            levels = {e.employee_id: (e.strategy, e.p) for e in job['employees']}
            self.assertTrue(all(levels[e] != levels[source] for e, source in mapping.items()))
            for before, after in zip(old['votes'][15:], job['votes'][15:]):
                self.assertEqual(after, {e: before[mapping[e]] for e in before})
                self.assertEqual(sum(after.values()), sum(before.values()))
            # Each original quota survives when following its strategy across IDs.
            for employee in old['employees']:
                source = employee.employee_id
                destination = next(e for e in mapping if mapping[e] == source)
                correct = sum(job['votes'][i][source if i < 15 else destination] == job['truth'][i]
                              for i in range(30))
                expected = sum(v[source] == t for v, t in zip(old['votes'], old['truth']))
                self.assertEqual(correct, expected)
            key = job['context']['seed'], job['context']['n_employees']
            signature = job['truth'], job['votes'], mapping
            if key in panels:
                self.assertEqual(signature, panels[key])
            panels[key] = signature
        self.assertEqual(len(panels), 39)

    def test_exact_prefix_and_full_manager_history_but_restarted_analysis_ranks(self):
        from trading_lab.managers import build_round_prompt
        for job in self.jobs:
            history = [{k: copy.deepcopy(r[k]) for k in ('round', 'recommendations', 'decision', 'ground_truth')}
                       for r in job['prefix']]
            obs = study.observation(job, 16, history)
            self.assertEqual(len(obs['history']), 15)
            self.assertEqual(set(obs), {'round', 'total_rounds', 'feedback_enabled', 'recommendations', 'history'})
            prompt = build_round_prompt(obs, allow_hold=True)
            self.assertIn('Respond with only Buy, Sell, or Hold', prompt)
            self.assertEqual(prompt.count('Your decision: Hold'), sum(r['decision'] == -1 for r in job['prefix']))
            self.assertEqual(prompt.count('Optimal choice:'), 15)
            self.assertNotIn('shuffle', prompt.lower())
            self.assertNotIn('rank', prompt.lower())
            rows = copy.deepcopy(job['prefix'])
            for number in (16, 17):
                next_obs = study.observation(job, number, history)
                decision = SimpleNamespace(action=job['truth'][number - 1], metadata={})
                rows.append(study.record(job, next_obs, decision))
                study.base.append_history(history, next_obs, decision.action, job['truth'][number - 1])
            analyzed = study.base.analyze_rounds(rows, shuffle_after_round=15)
            self.assertEqual(analyzed[15]['prior_rounds'], 0)
            self.assertIsNone(analyzed[15]['highest_matching_rank'])
            self.assertTrue(all(e['prior_correct'] == 0 for e in analyzed[15]['employee_ranking']))
            self.assertEqual(analyzed[16]['prior_rounds'], 1)
            for e in analyzed[16]['employee_ranking']:
                self.assertEqual(e['prior_correct'], int(job['votes'][15][e['employee_id']] == job['truth'][15]))

    def test_resume_copies_prefix_once_and_never_calls_api_before_round_16(self):
        job = next(j for j in self.jobs if j['context']['manager'] == 'gpt-4o'
                   and j['context']['seed'] == 11 and j['context']['n_employees'] == 5)
        config = {**self.config, 'seeds': [11], 'budget_usd': 1}
        calls, fail = [], [True]
        def create(**request):
            number = int(re.findall(r'Round (\d+)\nEmployee', request['input'])[-1])
            calls.append((number, request))
            if number == 18 and fail[0]:
                raise ValueError('Controlled continuation failure')
            return SimpleNamespace(id=f'response-{len(calls)}', model='gpt-4o', status='completed',
                output_text=' \nHold\t', output=[], usage={'input_tokens': 500, 'output_tokens': 2,
                                                     'input_tokens_details': {'cached_tokens': 0}})
        factory = lambda spec: SimpleNamespace(responses=SimpleNamespace(create=create), close=lambda: None)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'result'
            output.mkdir()
            (output / 'config.json').write_text('{"shuffle_after_round":15,"allow_hold":true}')
            state = Path(directory) / 'state'
            with patch.object(study, 'prepare', return_value=(config, 'test', [job])), redirect_stdout(io.StringIO()):
                first = study.run(output, 1, state, factory)
                self.assertEqual(first['decisions'], 17)
                self.assertEqual(first['api_decisions'], 2)
                self.assertEqual(first['reused_decisions'], 15)
                fail[0] = False
                done = study.run(output, 1, state, factory)
                self.assertEqual(done['api_decisions'], 15)
                self.assertTrue(all(n >= 16 for n, _ in calls))
                self.assertEqual([n for n, _ in calls].count(16), 1)
                store = study.control.HoldStore(state / 'result/state.sqlite3', 'test', 1)
                saved = store.saved(study.game_key(job))
                self.assertEqual(saved[:15], job['prefix'])
                self.assertTrue(all(r['decision'] == -1 for r in saved[15:]))
                from trading_lab.managers import build_round_prompt
                history = study.resume_history(job, store)
                self.assertEqual(calls[0][1]['input'], build_round_prompt(study.observation(job, 16, history[:15]), allow_hold=True))
                with store.db:
                    store.db.execute('DELETE FROM decisions WHERE round=30')
                store.db.close()
                before = len(calls)
                again = study.run(output, 1, state, factory)
                self.assertEqual(len(calls), before)
                self.assertEqual(again['decisions'], 30)
                self.assertEqual(again['estimated_cost_usd'], done['estimated_cost_usd'])
                with (output / 'rounds.csv').open() as stream:
                    exported = list(csv.DictReader(stream))
                self.assertEqual(exported[15]['prior_rounds'], '0')
                self.assertEqual(exported[16]['prior_rounds'], '1')
                self.assertEqual(exported[16]['decision'], 'Hold')
                self.assertEqual(exported[16]['highest_matching_rank'], '')
                with (output / 'summary.csv').open() as stream:
                    summary = next(csv.DictReader(stream))
                self.assertEqual(summary['Accuracy after shuffle'], '0%')

    def test_budget_stop_keeps_source_prefixes_and_runs_free_continuations(self):
        jobs = [j for j in self.jobs if j['context']['seed'] == 11 and j['context']['n_employees'] == 5
                and j['context']['manager'] in ('gpt-4o', 'majority')]
        config = {**self.config, 'seeds': [11], 'budget_usd': .001}
        factory = lambda spec: SimpleNamespace(
            responses=SimpleNamespace(create=lambda **kw: self.fail('Unbudgeted API call')), close=lambda: None)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'result'
            output.mkdir()
            with patch.object(study, 'prepare', return_value=(config, 'test', jobs)), redirect_stdout(io.StringIO()):
                result = study.run(output, 2, Path(directory) / 'state', factory)
            self.assertEqual(result['attempts'], 0)
            self.assertEqual(result['api_decisions'], 0)
            self.assertEqual(result['reused_decisions'], 30)
            self.assertEqual(result['decisions'], 45)
            self.assertTrue(result['stopped'])


if __name__ == '__main__':
    unittest.main()
