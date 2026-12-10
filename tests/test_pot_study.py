"""Paired pot study, fresh histories, bankruptcy, and budget-safe recovery."""
from contextlib import redirect_stdout
import copy
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / 'results/buy_sell_hold/gpt-pot-10-loss-1-all-50-percent-after-15-2026-12-09/run.py'
spec = importlib.util.spec_from_file_location('pot_study_tests', PATH)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class PotStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.digest, cls.jobs = study.prepare()

    def test_all_games_start_fresh_on_exactly_the_source_advice(self):
        _, _, source = study.control.prepare(PATH.parent / self.config['source'])
        self.assertEqual(len(self.jobs), 351)
        self.assertEqual(sum(j['end'] for j in self.jobs if j['spec']['kind'] == 'openai'), 8190)
        for old, new in zip(source, self.jobs):
            for field in ('context', 'employees', 'truth', 'votes', 'end'):
                self.assertEqual(old[field], new[field])
            self.assertNotIn('prefix', new)
            obs = study.observation(new, 1, [])
            self.assertEqual(obs['pot'], 10)
            self.assertEqual(obs['history'], [])
            if new['spec']['kind'] == 'openai':
                self.assertEqual(new['spec']['starting_pot'], 10)
        self.assertEqual(self.config['prompts']['variant'], 'buy_sell_hold_pot')

    def remote_job(self):
        job = copy.deepcopy(next(j for j in self.jobs if j['spec'].get('model') == 'gpt-4o'))
        job['truth'] = [1] * 30
        return job

    def run_fixture(self, output, state, jobs, factory, budget=1):
        config = {**self.config, 'budget_usd': budget, 'seeds': [11]}
        with patch.object(study, 'prepare', return_value=(config, 'fixture', jobs)), redirect_stdout(io.StringIO()):
            return study.run(output, 1, state, factory)

    def test_bankruptcy_and_settled_response_recovery_never_rebill_or_continue(self):
        job = self.remote_job()
        calls = []
        def create(**request):
            number = int(re.findall(r'Round (\d+)\nCurrent pot:', request['input'])[-1])
            calls.append(number)
            self.assertIn(f'Current pot: ${11-number}', request['input'])
            self.assertIn('immediately if your pot reaches $0', request['instructions'])
            return SimpleNamespace(id=f'r{number}', model='gpt-4o', status='completed', output_text=' Sell\n', output=[],
                usage={'input_tokens': 500, 'output_tokens': 2, 'input_tokens_details': {'cached_tokens': 0}})
        factory = lambda spec: SimpleNamespace(responses=SimpleNamespace(create=create), close=lambda: None)
        with tempfile.TemporaryDirectory() as tmp:
            output, state = Path(tmp)/'game', Path(tmp)/'state'
            output.mkdir(); (output/'config.json').write_text(json.dumps(self.config))
            result = self.run_fixture(output, state, [job], factory)
            self.assertEqual(result['api_decisions'], 10)
            self.assertEqual(result['completed_api_games'], 1)
            self.assertEqual(result['bankrupt_api_games'], 1)
            self.assertEqual(result['complete_seeds'], [11])
            store = study.HoldStore(state/'game/state.sqlite3', 'fixture', 1)
            history = study.resume_history(job, store)
            self.assertEqual(history[-1]['pot_after'], 0)
            with self.assertRaises(ValueError):
                study.observation(job, 11, history)
            with store.db:
                store.db.execute('DELETE FROM decisions WHERE round=10')
            store.db.close()
            recovered = self.run_fixture(output, state, [job], factory)
            self.assertEqual(calls, list(range(1,11)))
            self.assertEqual(recovered['api_decisions'], 10)
            self.assertEqual(recovered['estimated_cost_usd'], result['estimated_cost_usd'])
            again = self.run_fixture(output, state, [job], factory)
            self.assertEqual(again['attempts'], 10)
            self.assertEqual(calls, list(range(1,11)))

    def test_hold_history_and_balance_persist_through_round_16_and_resume(self):
        job = self.remote_job(); requests = []; fail = [True]
        def create(**request):
            number = int(re.findall(r'Round (\d+)\nCurrent pot:', request['input'])[-1])
            requests.append((number, request))
            if number == 3 and fail[0]:
                raise ValueError('Controlled interruption')
            return SimpleNamespace(id=f'r{number}', model='gpt-4o', status='completed', output_text='Hold', output=[],
                usage={'input_tokens': 500, 'output_tokens': 2, 'input_tokens_details': {'cached_tokens': 0}})
        factory = lambda spec: SimpleNamespace(responses=SimpleNamespace(create=create), close=lambda: None)
        with tempfile.TemporaryDirectory() as tmp:
            output, state = Path(tmp)/'game', Path(tmp)/'state'
            output.mkdir(); (output/'config.json').write_text(json.dumps(self.config))
            partial = self.run_fixture(output, state, [job], factory)
            self.assertEqual(partial['api_decisions'], 2)
            self.assertEqual(partial['completed_api_games'], 0)
            fail[0] = False
            result = self.run_fixture(output, state, [job], factory)
            self.assertEqual(result['api_decisions'], 30)
            self.assertEqual(result['bankrupt_api_games'], 0)
            prompt = next(r['input'] for n,r in requests if n == 16)
            self.assertEqual(prompt.count('Your decision: Hold'), 15)
            self.assertEqual(prompt.count('Pot change: $0'), 15)
            self.assertIn('Current pot: $10', prompt)
            self.assertNotIn('50%', prompt)
            self.assertNotIn('rank', prompt.lower())
            self.assertEqual(sum(n==1 for n,_ in requests), 1)

    def test_cap_stops_paid_calls_but_finishes_free_controls(self):
        remote = self.remote_job()
        control = copy.deepcopy(next(j for j in self.jobs if j['spec']['kind'] == 'majority'))
        def deny(spec):
            return SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: self.fail('Paid call exceeded cap')),
                                   close=lambda: None)
        with tempfile.TemporaryDirectory() as tmp:
            output, state = Path(tmp)/'game', Path(tmp)/'state'
            output.mkdir(); (output/'config.json').write_text(json.dumps(self.config))
            result = self.run_fixture(output, state, [remote, control], deny, budget=.000000001)
            self.assertTrue(result['stopped'])
            self.assertEqual(result['attempts'], 0)
            self.assertEqual(result['api_decisions'], 0)
            self.assertEqual(result['completed_games'], 1)
            self.assertEqual(result['complete_seeds'], [])

    def test_plot_keeps_bankrupt_games_at_zero_without_inventing_hold_decisions(self):
        from trading_lab.analysis import write_analysis
        ps = importlib.util.spec_from_file_location('pot_plot_tests', PATH.parent/'plot.py')
        plot = importlib.util.module_from_spec(ps);ps.loader.exec_module(plot)
        rows = []
        for model in plot.MODELS:
            for n in plot.COUNTS:
                for seed in (11,22):
                    bankrupt = (model,n,seed)==('gpt-4o',5,11)
                    partial = (model,n,seed)==('gpt-6-astra',15,22)
                    pot = 10
                    for number in range(1,11 if bankrupt or partial else 31):
                        action,change = (0,-1) if bankrupt else (-1,0)
                        rows.append({'manager':model,'composition':f'{n}_agents','variant':'base',
                            'seed':seed,'rounds':30,'n_employees':n,'round':number,
                            'ground_truth':1,'decision':action,'recommendations':{f'E{i}':1 for i in range(1,n+1)},
                            'pot_before':pot,'pot_change':change,'pot_after':pot+change})
                        pot += change
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output/'config.json').write_text(json.dumps({**self.config,'seeds':[11,22]}))
            write_analysis(output,rows)
            _,seeds,categories,series,strategy = plot.prepare_series(output)
        self.assertEqual(seeds,{11})
        self.assertEqual(series['gpt-4o',5,10][0],0)
        self.assertEqual(series['gpt-4o',5,30][0],0)
        self.assertTrue(math.isnan(series['gpt-4o',5,11][1]))
        self.assertEqual(strategy['gpt-4o',5,11][categories.index('Bankrupt')],100)
        self.assertEqual(strategy['gpt-4o',5,11][categories.index('Hold')],0)
        self.assertEqual(strategy['gpt-4o',5,10][categories.index('Bankrupt')],0)
        self.assertEqual(series['gpt-5.2',5,30][0],10)


if __name__ == '__main__':
    unittest.main()
