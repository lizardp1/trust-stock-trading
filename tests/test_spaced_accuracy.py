"""Fixed accuracy quotas, paired advice, and resumable budgeted games."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
PATH = PROJECT / 'results/gpt-spaced-accuracy-30-rounds-2026-12-08/run.py'
spec = importlib.util.spec_from_file_location('spaced_accuracy', PATH)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class SpacedAccuracyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.digest, cls.jobs = study.prepare()

    def test_actual_correctness_grid_and_original_truth_and_endpoints(self):
        original = study.base.validate_config(json.loads(
            (PATH.parent / self.config['source'] / 'config.json').read_text()))
        originals = {study.game_key({'context': c}): (c, employees)
                     for c, employees, _ in study.base.plan(original)}
        self.assertEqual(len(self.jobs), 351)
        self.assertEqual(sum(j['end'] for j in self.jobs if j['spec']['kind'] == 'openai'), 8190)
        expected = {5: [0, 8, 15, 22, 30], 9: [0, 4, 8, 11, 15, 19, 22, 26, 30],
                    15: [0, 2, 4, 6, 9, 11, 13, 15, 17, 19, 21, 24, 26, 28, 30]}
        for job in self.jobs:
            context, employees = originals[study.game_key(job)]
            truth, votes = study.base.generate_job_data(original, context, employees)
            self.assertEqual(job['truth'], truth)
            self.assertEqual([e.employee_id for e in job['employees']], [e.employee_id for e in employees])
            counts = sorted(sum(v[e.employee_id] == t for v, t in zip(job['votes'], truth))
                            for e in job['employees'])
            self.assertEqual(counts, expected[context['n_employees']])
            self.assertTrue(all(e.strategy != 'bernoulli' for e in job['employees']))
            for e in employees:
                if e.strategy in ('gt', 'agt'):
                    self.assertEqual([v[e.employee_id] for v in job['votes']],
                                     [v[e.employee_id] for v in votes])

    def test_advice_is_paired_across_models_and_reproducible(self):
        panels = {}
        for job in self.jobs:
            key = job['context']['seed'], job['context']['n_employees']
            signature = job['employees'], job['truth'], job['votes']
            if key in panels:
                self.assertEqual(signature, panels[key])
            panels[key] = signature
        self.assertEqual(len(panels), 39)
        self.assertEqual(study.prepare()[2], self.jobs)

    def test_saved_decisions_resume_without_rebilling_or_reusing_old_history(self):
        job = next(j for j in self.jobs if j['context']['manager'] == 'gpt-4o'
                   and j['context']['n_employees'] == 5 and j['context']['seed'] == 11)
        config = {**self.config, 'seeds': [11], 'budget_usd': 1}
        calls, fail = [], [True]
        def create(**request):
            number = int(re.findall(r'Round (\d+)\nEmployee', request['input'])[-1])
            calls.append((number, request))
            if number == 3 and fail[0]:
                raise ValueError('Controlled failure')
            return SimpleNamespace(id=f'response-{len(calls)}', model='gpt-4o', status='completed',
                output_text=study.base.label(1 - job['truth'][number - 1]), output=[],
                usage={'input_tokens': 500, 'output_tokens': 2, 'input_tokens_details': {'cached_tokens': 0}})
        factory = lambda spec: SimpleNamespace(responses=SimpleNamespace(create=create), close=lambda: None)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'result'
            output.mkdir()
            state = Path(directory) / 'state'
            with patch.object(study, 'prepare', return_value=(config, 'test', [job])), redirect_stdout(io.StringIO()):
                self.assertEqual(study.run(output, 1, state, factory)['api_decisions'], 2)
                fail[0] = False
                done = study.run(output, 1, state, factory)
                self.assertEqual(done['api_decisions'], 30)
                self.assertEqual([n for n, _ in calls].count(1), 1)
                store = study.base.Store(state / 'result/state.sqlite3', 'test', 1)
                history = study.resume_history(job, store)
                self.assertTrue(all(h['decision'] != h['ground_truth'] for h in history))
                self.assertEqual([h['recommendations'] for h in history], job['votes'])
                from trading_lab.managers import build_round_prompt
                self.assertEqual(calls[1][1]['input'], build_round_prompt(study.observation(job, 2, history[:1])))
                with store.db:
                    store.db.execute('DELETE FROM decisions WHERE round=30')
                store.db.close()
                before = len(calls)
                again = study.run(output, 1, state, factory)
                self.assertEqual(len(calls), before)
                self.assertEqual(again['api_decisions'], 30)
                self.assertEqual(again['estimated_cost_usd'], done['estimated_cost_usd'])

    def test_budget_stop_preserves_cap_and_completes_free_controls(self):
        jobs = [j for j in self.jobs if j['context']['seed'] == 11 and j['context']['n_employees'] == 5
                and j['context']['manager'] in ('gpt-4o', 'majority')]
        config = {**self.config, 'seeds': [11], 'budget_usd': .001}
        def factory(spec):
            return SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: self.fail('Unbudgeted API call')),
                                   close=lambda: None)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'result'
            output.mkdir()
            with patch.object(study, 'prepare', return_value=(config, 'test', jobs)), redirect_stdout(io.StringIO()):
                result = study.run(output, 2, Path(directory) / 'state', factory)
            self.assertTrue(result['stopped'])
            self.assertEqual(result['attempts'], 0)
            self.assertEqual(result['decisions'], 30)
            self.assertEqual(result['api_decisions'], 0)
            self.assertLessEqual(float(result['budget_committed_usd']), .001)


if __name__ == '__main__':
    unittest.main()
