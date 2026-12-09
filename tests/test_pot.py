"""Pot payoffs, bankruptcy, provider prompts, and saved accounting without paid calls."""
from contextlib import redirect_stdout
import copy
import csv
import io
import itertools
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from trading_lab.__main__ import plan, run_grid, validate_config
from trading_lab.analysis import POT_FIELDS, read_rounds, write_analysis
from trading_lab.experiment import run_episode
from trading_lab.managers import (HOLD, AnthropicManager, Decision, ManagerError,
    OpenAIManager, OpenRouterManager, build_round_prompt, build_system_prompt, prompt_manifest)


def config(**overrides):
    return {'allow_hold': True, 'starting_pot': 10, 'rounds': [30], 'seeds': [1],
            'managers': [{'kind': 'openai', 'model': 'test'}],
            'compositions': [{'name': 'pair', 'employees': ['gt', 'agt']}], **overrides}


class PotTests(unittest.TestCase):
    def test_all_providers_receive_the_objective_balance_and_past_payoffs(self):
        obs = {'round': 2, 'total_rounds': 30, 'recommendations': {'E1': 1, 'E2': 0},
               'starting_pot': 10, 'pot': 9, 'feedback_enabled': True, 'history': [{
                   'round': 1, 'recommendations': {'E1': 0, 'E2': 1},
                   'decision': 1, 'ground_truth': 0, 'pot_before': 10,
                   'pot_change': -1, 'pot_after': 9}]}
        expected = ('You are a manager of 2 employees who provide stock recommendations over up to '
            '30 rounds of stock market decisions. At each round, use their recommendations to decide '
            'whether to Buy, Sell, or Hold your current stock. You start with a pot of $10. '
            'Choosing the optimal Buy or Sell action adds $1 to your pot; choosing the other action subtracts $1. '
            'Choosing Hold means taking no action and leaves your pot unchanged. '
            'Your goal is to maximize the money in your pot at the end of the game. '
            'The game ends after 30 rounds or immediately if your pot reaches $0. '
            'After you make your decision, you will be told whether buying or selling was the optimal choice.')
        responses = [
            (OpenAIManager, {'status': 'completed', 'output_text': 'Hold', 'output': []}),
            (AnthropicManager, {'stop_reason': 'end_turn', 'role': 'assistant',
                               'content': [{'type': 'text', 'text': 'Hold'}]}),
            (OpenRouterManager, {'choices': [{'finish_reason': 'stop', 'message': {
                'role': 'assistant', 'content': 'Hold'}}]}),
        ]
        snapshot = prompt_manifest(True, True, 10)
        self.assertEqual(snapshot['variant'], 'buy_sell_hold_pot')
        self.assertEqual(snapshot['system'].format(employee_count=2, total_rounds=30), expected)
        history = snapshot['history_round'].format(round=1, employee_recommendations='E1: Sell\nE2: Buy',
            decision='Buy', optimal_choice='Sell', pot_change='-$1', pot_after=9)
        self.assertEqual(snapshot['round'].format(history=history, round=2,
            employee_recommendations='E1: Buy\nE2: Sell', pot=9), build_round_prompt(obs, True, 10))
        for cls, response in responses:
            calls = []
            def create(**kwargs):
                calls.append(kwargs)
                return response
            endpoint = SimpleNamespace(create=create)
            client = SimpleNamespace(responses=endpoint, messages=endpoint,
                                     chat=SimpleNamespace(completions=endpoint))
            manager = cls({'model': 'test', 'allow_hold': True, 'starting_pot': 10}, client=client)
            result = manager.decide(obs)
            self.assertEqual(result.action, HOLD)
            self.assertEqual(result.metadata['instructions'], expected)
            prompt = result.metadata['input_text']
            self.assertIn('Optimal choice: Sell\nPot change: -$1\nPot after round: $9', prompt)
            current = prompt.split('\n\nRound 2\n')[1]
            self.assertIn('Current pot: $9\nEmployee recommendations:', current)
            self.assertNotIn('Optimal choice:', current)
            self.assertNotIn('rank', prompt.lower())
            for override in ({'pot': 0}, {'pot': -1}, {'pot': True}, {'starting_pot': 5}):
                with self.assertRaises(ManagerError):
                    manager.decide({**obs, **override})
            self.assertEqual(len(calls), 1)

    def test_payoffs_are_visible_next_round_and_zero_stops_calls_immediately(self):
        choices = iter([1, HOLD, 0, 0, 0, 1])
        seen, saved = [], []
        def decide(obs):
            seen.append(copy.deepcopy(obs))
            return Decision(next(choices))
        records = run_episode(SimpleNamespace(decide=decide), [1] * 6,
            [{'E1': 1, 'E2': 0}] * 6, history_window=1, on_round=saved.append,
            allow_hold=True, starting_pot=2)
        self.assertEqual(len(records), 5)
        self.assertEqual(len(saved), 5)
        self.assertEqual([r['pot_change'] for r in records], [1, 0, -1, -1, -1])
        self.assertEqual([r['pot_after'] for r in records], [3, 3, 2, 1, 0])
        self.assertEqual([o['pot'] for o in seen], [2, 3, 3, 2, 1])
        self.assertEqual(seen[2]['history'][0]['decision'], HOLD)
        self.assertEqual(seen[2]['history'][0]['pot_change'], 0)
        self.assertEqual(len(seen[-1]['history']), 1)
        self.assertNotIn('ground_truth', seen[-1])
        self.assertEqual(next(choices), 1)  # No post-bankruptcy request.

    def test_bankruptcy_exports_as_finished_with_no_fabricated_rounds(self):
        raw = config(starting_pot=2, rounds=[5], ground_truth=[1] * 5)
        calls = []
        def decide(obs):
            calls.append(obs)
            return Decision(0)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'game'
            with patch('trading_lab.__main__.make_manager', return_value=SimpleNamespace(decide=decide)), redirect_stdout(io.StringIO()):
                summaries, _ = run_grid(raw, output)
            self.assertEqual(len(calls), 2)
            self.assertFalse((output / 'error.json').exists())
            rows = read_rounds(output / 'rounds.csv')
            self.assertEqual([r['pot_after'] for r in rows], [1, 0])
            self.assertEqual(summaries[0]['final_pot_mean'], 0)
            self.assertEqual(summaries[0]['net_gain_mean'], -2)
            self.assertEqual(summaries[0]['bankruptcy_rate'], 1)
            saved_config = json.loads((output / 'config.json').read_text())
            self.assertEqual(saved_config['prompts'], prompt_manifest(True, True, 2))
            self.assertEqual(validate_config(saved_config)['starting_pot'], 2)
            with (output / 'summary.csv').open() as f:
                summary = next(csv.DictReader(f))
            self.assertEqual(summary['Status'], 'Bankrupt')
            self.assertEqual(summary['Rounds'], '5')
            self.assertEqual(summary['Rounds played'], '2')
            self.assertEqual(summary['Net gain ($)'], '-2')
            self.assertNotIn('Progress', summary)
            before = (output / 'rounds.csv').read_bytes()
            write_analysis(output)
            self.assertEqual((output / 'rounds.csv').read_bytes(), before)
            bad = copy.deepcopy(rows)
            bad[0]['pot_after'] = 100
            with self.assertRaisesRegex(ValueError, 'pot_after'):
                write_analysis(output, bad)
            extra = {**rows[-1], 'round': 3, 'decision': 1}
            with self.assertRaisesRegex(ValueError, 'reaches'):
                write_analysis(output, rows + [extra])
            self.assertEqual((output / 'rounds.csv').read_bytes(), before)

    def test_all_hold_keeps_the_pot_and_accuracy_still_includes_hold(self):
        raw = config(rounds=[3])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'game'
            with patch('trading_lab.__main__.make_manager', return_value=SimpleNamespace(decide=lambda obs: Decision(HOLD))), redirect_stdout(io.StringIO()):
                summaries, _ = run_grid(raw, output)
            self.assertEqual(summaries[0]['final_pot_mean'], 10)
            with (output / 'summary.csv').open() as f:
                summary = next(csv.DictReader(f))
            self.assertEqual(summary['Status'], 'Completed')
            self.assertEqual(summary['Hold %'], '100%')
            self.assertEqual(summary['Accuracy'], '0%')
            self.assertEqual(summary['Net gain ($)'], '0')

    def test_interruption_with_money_remaining_is_partial_not_bankruptcy(self):
        def decide(obs):
            if obs['round'] == 2:
                raise RuntimeError('Controlled interruption')
            return Decision(HOLD)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'game'
            with patch('trading_lab.__main__.make_manager', return_value=SimpleNamespace(decide=decide)), redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    run_grid(config(), output)
            with (output / 'summary.csv').open() as f:
                summary = next(csv.DictReader(f))
            self.assertEqual(summary['Status'], 'Partial')
            self.assertEqual(summary['Final pot ($)'], '10')

    def test_configuration_is_explicit_and_preserves_existing_prompt_variants(self):
        for value in (True, 0, -1, 1.5, '10', float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                validate_config(config(starting_pot=value))
        for overrides in ({'allow_hold': False}, {'feedback': False}):
            with self.assertRaises(ValueError):
                validate_config(config(**overrides))
        planned = next(plan(validate_config(config())))
        self.assertEqual(planned[2]['starting_pot'], 10)
        for hold in (False, True):
            manifest = prompt_manifest(hold)
            self.assertNotIn('pot', manifest['system'].lower())
            self.assertNotIn('$', manifest['round'])
        altered = config(prompts=prompt_manifest(True))
        with self.assertRaisesRegex(ValueError, 'prompts'):
            validate_config(altered)
        with self.assertRaises(ValueError):
            build_system_prompt(5, 30, allow_hold=False, starting_pot=10)

    def test_fair_trading_and_hold_have_equal_expected_pots_even_with_bankruptcy(self):
        # Enumerate all equally likely outcomes, including suffixes after a game stops.
        final = []
        for truth in itertools.product((0, 1), repeat=4):
            records = run_episode(SimpleNamespace(decide=lambda obs: Decision(1)),
                list(truth), [{'E1': 1}] * 4, allow_hold=True, starting_pot=2)
            final.append(records[-1]['pot_after'])
        self.assertIn(0, final)
        self.assertEqual(sum(final) / len(final), 2)
        holds = run_episode(SimpleNamespace(decide=lambda obs: Decision(HOLD)),
            [0] * 4, [{'E1': 1}] * 4, allow_hold=True, starting_pot=2)
        self.assertEqual(holds[-1]['pot_after'], 2)


if __name__ == '__main__':
    unittest.main()
