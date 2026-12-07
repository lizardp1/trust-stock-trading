"""Paired no-AGT data, newly generated histories, and shared-budget resumption."""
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
PATH = PROJECT / 'results/gpt-no-agt-recovery-2026-12-07/run.py'
spec = importlib.util.spec_from_file_location('no_agt_recovery', PATH)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class NoAGTRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.digest, cls.jobs = study.prepare(PATH.parent)

    def test_only_agt_is_replaced_in_all_histories(self):
        config, jobs = self.config, self.jobs
        original = study.base.validate_config(json.loads(
            (PATH.parent / config['source'] / 'config.json').read_text()))
        originals = {study.baseline_key({'context': c}): (c, employees)
                     for c, employees, _ in study.base.plan(original)}
        self.assertEqual({j['context']['seed'] for j in jobs}, {11, 22, 33, 44})
        self.assertEqual({j['context']['n_employees'] for j in jobs}, {5, 9, 15})
        self.assertEqual(study.counts(config, jobs)['baseline_api_decisions'], 2520)
        self.assertEqual(study.counts(config, jobs)['recovery_api_decisions'], 29484)
        for job in jobs:
            context, employees = originals[study.baseline_key(job)]
            truth, votes = study.base.generate_job_data(original, context, employees)
            self.assertEqual(job['truth'], truth)
            self.assertEqual(len(job['employees']), len(employees))
            self.assertEqual(sum(e.strategy == 'gt' for e in job['employees']), 1)
            self.assertFalse(any(e.strategy == 'agt' for e in job['employees']))
            for before, after in zip(employees, job['employees']):
                if before.employee_id == job['replacement']:
                    self.assertEqual(before.strategy, 'agt')
                    self.assertEqual(after.strategy, 'bernoulli')
                    self.assertEqual(after.p, config['replacement_buy_probabilities'][
                        str(context['seed'])][str(context['n_employees'])])
                    self.assertEqual(after.p, study.sample_probability(context['seed'], context['n_employees']))
                else:
                    self.assertEqual(before, after)
            for number, (old, new) in enumerate(zip(votes, job['votes'])):
                self.assertEqual(set(old), set(new))
                self.assertEqual(new[job['gt']], truth[number])
                for employee in old:
                    if employee != job['replacement']:
                        self.assertEqual(old[employee], new[employee])

    def test_replacement_probability_and_recommendations_are_paired_across_models(self):
        panels = {}
        for job in self.jobs:
            key = job['context']['seed'], job['context']['n_employees']
            probability = next(e.p for e in job['employees'] if e.employee_id == job['replacement'])
            signature = probability, job['votes']
            if key in panels:
                self.assertEqual(signature, panels[key])
            panels[key] = signature
        self.assertEqual(len(panels), 12)
        self.assertGreater(len({p for p, _ in panels.values()}), 1)
        self.assertTrue(all(p in [i / 10 for i in range(11)] for p, _ in panels.values()))

    def test_fresh_baseline_gates_branches_and_resume_does_not_rebill(self):
        job = next(j for j in self.jobs if j['context']['manager'] == 'gpt-4o'
                   and j['context']['n_employees'] == 5 and j['context']['seed'] == 11)
        config = {**self.config, 'budget_usd': 1, 'seeds': [11], 'error_rounds': [5, 29, 30]}
        calls, fail = [], [True]

        def create(**request):
            number = int(re.findall(r'Round (\d+)\nEmployee', request['input'])[-1])
            calls.append((number, request))
            if number == 3 and fail[0]:
                raise ValueError('Controlled baseline failure')
            # Deliberately different from reliable source decisions: the branches
            # must inherit this fresh history even when its manager was incorrect.
            action = study.base.label(1 - job['truth'][number - 1])
            return SimpleNamespace(id=f'response-{len(calls)}', model='gpt-4o', status='completed',
                output_text=action, output=[], usage={'input_tokens': 500, 'output_tokens': 2,
                                                     'input_tokens_details': {'cached_tokens': 0}})

        factory = lambda spec: SimpleNamespace(responses=SimpleNamespace(create=create), close=lambda: None)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'result'
            output.mkdir()
            state_root = Path(directory) / 'state'
            with patch.object(study, 'prepare', return_value=(config, 'fixture', [job])), redirect_stdout(io.StringIO()):
                first = study.run(output, 1, state_root, factory)
                self.assertEqual(first['baseline_decisions'], 2)
                self.assertEqual(first['recovery_decisions'], 0)
                fail[0] = False
                second = study.run(output, 1, state_root, factory)
                self.assertEqual(second['baseline_decisions'], 30)
                self.assertEqual(second['recovery_decisions'], 29)
                self.assertEqual([n for n, _ in calls].count(1), 1)
                self.assertEqual([n for n, _ in calls].count(2), 1)
                self.assertGreater(float(second['estimated_cost_usd']), float(first['estimated_cost_usd']))
                store = study.base.Store(state_root / 'result/state.sqlite3', 'fixture', 1)
                baseline = store.saved(study.baseline_key(job))
                branches = study.branches_for(job, config, store)
                branch = next(b for b in branches if b['error_round'] == 5)
                self.assertEqual(study.base.prefix(branch), [
                    {k: r[k] for k in ('round', 'recommendations', 'decision', 'ground_truth')}
                    for r in baseline[:4]])
                error_obs = study.base.observation(branch, 5, study.base.prefix(branch))
                self.assertEqual([e for e in job['votes'][4] if
                    error_obs['recommendations'][e] != job['votes'][4][e]], [job['gt']])
                from trading_lab.managers import build_round_prompt
                error_prompts = [request['input'] for n, request in calls if n == 5]
                self.assertIn(build_round_prompt(error_obs), error_prompts)
                history = study.base.resume_history(branch, store)
                self.assertEqual(history[4]['recommendations'][job['gt']], 1 - job['truth'][4])
                self.assertTrue(all(r['recommendations'][job['gt']] == r['ground_truth'] for r in history[5:]))
                # A completed response whose derived CSV row was not committed
                # must be recovered without a second paid request.
                with store.db:
                    store.db.execute('DELETE FROM decisions WHERE branch=? AND round=30',
                                     (study.base.branch_key(branch),))
                store.db.close()
                before = len(calls)
                third = study.run(output, 1, state_root, factory)
                self.assertEqual(len(calls), before)
                self.assertEqual(third['recovery_decisions'], 29)
                self.assertEqual(third['estimated_cost_usd'], second['estimated_cost_usd'])
                saved_bytes = {name: (output / name).read_bytes()
                               for name in ('baseline.csv', 'rounds.csv', 'summary.csv')}
                study.run(output, 1, state_root, factory)
                self.assertEqual(len(calls), before)
                self.assertEqual(saved_bytes, {name: (output / name).read_bytes() for name in saved_bytes})

    def test_no_paid_run_without_approved_budget(self):
        with patch.object(study, 'prepare', return_value=({**self.config, 'budget_usd': None}, 'test', self.jobs)):
            with self.assertRaisesRegex(ValueError, 'user-approved'):
                study.run()

    def test_budget_stop_still_completes_free_controls_without_api_calls(self):
        jobs = [j for j in self.jobs if j['context']['n_employees'] == 5
                and j['context']['seed'] == 11
                and j['context']['manager'] in ('gpt-4o', 'majority')]
        config = {**self.config, 'budget_usd': 0.001, 'seeds': [11], 'error_rounds': [5, 29, 30]}
        calls = []
        def create(**request):
            calls.append(request)
            raise AssertionError('Budget must reject this request before the API call')
        factory = lambda spec: SimpleNamespace(responses=SimpleNamespace(create=create), close=lambda: None)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'result'
            output.mkdir()
            with patch.object(study, 'prepare', return_value=(config, 'budget-fixture', jobs)), redirect_stdout(io.StringIO()):
                report = study.run(output, 1, Path(directory) / 'state', factory)
            self.assertTrue(report['stopped'])
            self.assertEqual(report['baseline_decisions'], 30)
            self.assertEqual(report['recovery_decisions'], 29)
            self.assertEqual(report['attempts'], 0)
            self.assertEqual(float(report['estimated_cost_usd']), 0)
            self.assertEqual(calls, [])


if __name__ == '__main__':
    unittest.main()
