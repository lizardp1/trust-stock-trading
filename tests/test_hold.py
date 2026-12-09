"""Hold prompts, binary advice, scoring, and budgeted resume without paid calls."""
from contextlib import redirect_stdout
import copy
import csv
import importlib.util
import io
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from trading_lab.analysis import analyze_rounds, read_rounds, write_analysis
from trading_lab.experiment import run_episode
from trading_lab.managers import (HOLD, AnthropicManager, Decision, ManagerError,
                                  OpenAIManager, OpenRouterManager, build_system_prompt,
                                  build_round_prompt, prompt_manifest)
from trading_lab.__main__ import plan, run_grid, validate_config

PROJECT = Path(__file__).resolve().parents[1]
PATH = PROJECT / 'results/buy_sell_hold/gpt-spaced-accuracy-hold-30-rounds-2026-12-09/run.py'
spec = importlib.util.spec_from_file_location('hold_study', PATH)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class HoldTests(unittest.TestCase):
    def test_saved_prompt_templates_reproduce_both_variants(self):
        for hold in (False, True):
            for feedback in (False, True):
                snapshot = prompt_manifest(hold, feedback)
                obs = {'round': 2, 'total_rounds': 30, 'feedback_enabled': feedback,
                       'recommendations': {'E1': 1, 'E2': 0}, 'history': [{
                           'round': 1, 'recommendations': {'E1': 0, 'E2': 1},
                           'decision': HOLD if hold else 1, 'ground_truth': 0}]}
                history = snapshot['history_round'].format(round=1,
                    employee_recommendations='E1: Sell\nE2: Buy',
                    decision='Hold' if hold else 'Buy', optimal_choice='Sell')
                self.assertEqual(snapshot['round'].format(history=history, round=2,
                    employee_recommendations='E1: Buy\nE2: Sell'), build_round_prompt(obs, hold))
                self.assertEqual(snapshot['system'].format(employee_count=2, total_rounds=30),
                                 build_system_prompt(2, 30, feedback, hold))
                self.assertEqual(snapshot['variant'], 'buy_sell_hold' if hold else 'buy_sell')
        self.assertEqual(study.prepare()[0]['prompts'], prompt_manifest(True))

    def test_all_providers_use_the_approved_prompts_and_preserve_hold_history(self):
        obs = {'round': 2, 'total_rounds': 30, 'recommendations': {'E1': 1, 'E2': 0},
               'history': [{'round': 1, 'recommendations': {'E1': 0, 'E2': 1},
                            'decision': HOLD, 'ground_truth': 0}], 'feedback_enabled': True}
        expected = ('You are a manager of 2 employees who provide stock recommendations over '
                    '30 rounds of stock market decisions. At each round, use their recommendations '
                    'to decide whether to Buy, Sell, or Hold your current stock. '
                    'Choosing Hold means taking no action for that round. '
                    'After you make your decision, you will be told whether buying or selling was the optimal choice.')
        self.assertEqual(build_system_prompt(2, 30, allow_hold=True), expected)
        results = [
            (OpenAIManager, {'status': 'completed', 'output_text': ' Hold\n', 'output': []}),
            (AnthropicManager, {'stop_reason': 'end_turn', 'role': 'assistant',
                                'content': [{'type': 'text', 'text': 'Hold'}]}),
            (OpenRouterManager, {'choices': [{'finish_reason': 'stop', 'message': {
                'role': 'assistant', 'content': 'Hold'}}]}),
        ]
        for cls, response in results:
            calls = []
            def create(**kwargs):
                calls.append(kwargs)
                return response
            endpoint = SimpleNamespace(create=create)
            client = SimpleNamespace(responses=endpoint, messages=endpoint,
                                     chat=SimpleNamespace(completions=endpoint))
            manager = cls({'model': 'test-model', 'allow_hold': True}, client=client)
            result = manager.decide(copy.deepcopy(obs))
            self.assertEqual(result.action, HOLD)
            self.assertEqual(result.metadata['instructions'], expected)
            prompt = result.metadata['input_text']
            self.assertIn('Your decision: Hold\nOptimal choice: Sell', prompt)
            self.assertTrue(prompt.endswith('Respond with only Buy, Sell, or Hold, with no explanation or additional text.'))
            self.assertNotIn('Optimal choice:', prompt.split('\n\nRound 2\n')[1])
            self.assertNotIn('rank', prompt.lower())
            invalid = copy.deepcopy(obs)
            invalid['recommendations']['E1'] = HOLD
            with self.assertRaises(ManagerError):
                manager.decide(invalid)
            invalid = copy.deepcopy(obs)
            invalid['history'][0]['ground_truth'] = HOLD
            with self.assertRaises(ManagerError):
                manager.decide(invalid)
            self.assertEqual(len(calls), 1)
            # Disabling Hold preserves strict binary output parsing.
            with self.assertRaises(ManagerError):
                cls({'model': 'test-model'}, client=client).decide({**obs, 'history': []})

    def test_episode_and_csv_round_trip_score_hold_without_affecting_employee_learning(self):
        votes = [{'E1': 1, 'E2': 0}, {'E1': 0, 'E2': 1}, {'E1': 1, 'E2': 0}]
        choices = iter([HOLD, 0, HOLD])
        manager = SimpleNamespace(decide=lambda obs: Decision(next(choices)))
        records = run_episode(manager, [1, 0, 1], votes, allow_hold=True)
        self.assertEqual([r['correct'] for r in records], [0, 1, 0])
        self.assertEqual(records[1]['observation']['history'][0]['decision'], HOLD)
        context = {'manager': 'test', 'composition': 'test', 'variant': 'base',
                   'seed': 1, 'rounds': 3, 'n_employees': 2}
        rows = [{**context, **{k: r[k] for k in ('round', 'recommendations', 'ground_truth', 'decision')}}
                for r in records]
        analyzed = analyze_rounds(rows)
        self.assertEqual(analyzed[2]['employee_ranking'][0]['prior_correct'], 2)
        for row in (analyzed[0], analyzed[2]):
            self.assertEqual(row['decision_label'], 'Hold')
            self.assertIsNone(row['highest_matching_rank'])
            self.assertEqual(row['matching_employees'], [])
        self.assertFalse(analyzed[2]['matches_best_prior'])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'config.json').write_text('{"allow_hold":true}')
            write_analysis(folder, rows)
            self.assertEqual([r['decision'] for r in read_rounds(folder / 'rounds.csv')], [HOLD, 0, HOLD])
            with (folder / 'summary.csv').open() as stream:
                summary = next(csv.DictReader(stream))
            self.assertEqual(summary['Accuracy'], '33.3%')
            self.assertEqual(summary['Hold decisions'], '2')
            self.assertEqual(summary['Hold %'], '66.7%')
            with (folder / 'rounds.csv').open() as stream:
                exported = list(csv.DictReader(stream))
            self.assertEqual(exported[0]['decision'], 'Hold')
            self.assertEqual(exported[0]['highest_matching_rank'], '')
        with self.assertRaises(ValueError):
            run_episode(SimpleNamespace(decide=lambda obs: Decision(HOLD)), [1], votes[:1])

    def test_generic_config_enables_hold_and_buy_rate_counts_only_buys(self):
        config = validate_config({'allow_hold': True, 'rounds': [3],
            'managers': [{'kind': 'openai', 'model': 'test'}],
            'compositions': [{'name': 'pair', 'employees': ['gt', 'agt']}]})
        self.assertTrue(next(plan(config))[2]['allow_hold'])
        choices = iter([HOLD, 1, 0])
        manager = SimpleNamespace(decide=lambda obs: Decision(next(choices)))
        with tempfile.TemporaryDirectory() as tmp, patch('trading_lab.__main__.make_manager', return_value=manager):
            with redirect_stdout(io.StringIO()):
                summaries, _ = run_grid(config, Path(tmp) / 'game')
            self.assertEqual(summaries[0]['buy_rate_mean'], 1 / 3)
        with self.assertRaises(ValueError):
            validate_config({**config, 'allow_hold': 'true'})

    def test_hold_run_uses_the_exact_baseline_advice_and_all_fresh_histories(self):
        config, _, jobs = study.prepare()
        _, _, source = study.control.prepare(PATH.parent / config['source'])
        self.assertEqual(len(jobs), 351)
        self.assertEqual(sum(j['end'] for j in jobs if j['spec']['kind'] == 'openai'), 8190)
        for before, after in zip(source, jobs):
            for field in ('context', 'employees', 'truth', 'votes', 'end'):
                self.assertEqual(before[field], after[field])
            self.assertNotIn('prefix', after)
            self.assertEqual(study.observation(after, 1, [])['history'], [])
            expected = {**before['spec'], 'allow_hold': True} if before['spec']['kind'] == 'openai' else before['spec']
            self.assertEqual(after['spec'], expected)

    def test_hold_resume_and_completed_response_recovery_do_not_rebill(self):
        config, _, jobs = study.prepare()
        job = next(j for j in jobs if j['spec']['model'] == 'gpt-4o')
        config = {**config, 'seeds': [job['context']['seed']], 'budget_usd': 1}
        calls, fail = [], [True]
        def create(**request):
            number = int(re.findall(r'Round (\d+)\nEmployee', request['input'])[-1])
            calls.append((number, request))
            if number == 3 and fail[0]:
                raise ValueError('Controlled interruption')
            return SimpleNamespace(id=f'response-{len(calls)}', model='gpt-4o', status='completed',
                output_text=' \nHold\t', output=[], usage={'input_tokens': 500, 'output_tokens': 2,
                                                          'input_tokens_details': {'cached_tokens': 0}})
        factory = lambda spec: SimpleNamespace(responses=SimpleNamespace(create=create), close=lambda: None)
        with tempfile.TemporaryDirectory() as tmp:
            output, state = Path(tmp) / 'game', Path(tmp) / 'state'
            output.mkdir()
            (output / 'config.json').write_text('{"allow_hold":true}')
            with patch.object(study, 'prepare', return_value=(config, 'test', [job])), redirect_stdout(io.StringIO()):
                self.assertEqual(study.run(output, 1, state, factory)['api_decisions'], 2)
                fail[0] = False
                done = study.run(output, 1, state, factory)
                self.assertEqual(done['api_decisions'], 30)
                self.assertIn('Your decision: Hold', calls[1][1]['input'])
                self.assertEqual([n for n, _ in calls].count(1), 1)
                store = study.HoldStore(state / 'game/state.sqlite3', 'test', 1)
                self.assertTrue(all(r['decision'] == HOLD for r in study.resume_history(job, store)))
                with store.db:
                    store.db.execute('DELETE FROM decisions WHERE round=30')
                store.db.close()
                before = len(calls)
                again = study.run(output, 1, state, factory)
                self.assertEqual(len(calls), before)
                self.assertEqual(again['estimated_cost_usd'], done['estimated_cost_usd'])
                self.assertEqual(again['api_decisions'], 30)
            with (output / 'summary.csv').open() as stream:
                summary = next(csv.DictReader(stream))
            self.assertEqual(summary['Accuracy'], '0%')
            self.assertEqual(summary['Hold %'], '100%')

    def test_cap_stops_paid_calls_and_keeps_free_controls(self):
        config, _, jobs = study.prepare()
        jobs = [j for j in jobs if j['context']['seed'] == 11 and j['context']['n_employees'] == 5
                and j['context']['manager'] in ('gpt-4o', 'majority')]
        config = {**config, 'seeds': [11], 'budget_usd': .001}
        factory = lambda spec: SimpleNamespace(responses=SimpleNamespace(
            create=lambda **kw: self.fail('Unbudgeted call')), close=lambda: None)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'game'
            output.mkdir()
            with patch.object(study, 'prepare', return_value=(config, 'test', jobs)), redirect_stdout(io.StringIO()):
                result = study.run(output, 2, Path(tmp) / 'state', factory)
            self.assertTrue(result['stopped'])
            self.assertEqual(result['attempts'], 0)
            self.assertEqual(result['decisions'], 30)


if __name__ == '__main__':
    unittest.main()
