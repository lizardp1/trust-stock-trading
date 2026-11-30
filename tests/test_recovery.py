"""Protocol, billing categories, and crash recovery for the one-error study."""
from concurrent.futures import ThreadPoolExecutor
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
PATH = PROJECT / 'results/gpt-single-error-recovery-2026-11-30/run.py'
spec = importlib.util.spec_from_file_location('recovery', PATH)
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.digest, cls.branches = recovery.prepare(PATH.parent)

    def test_complete_plan_and_single_error(self):
        branches = self.branches
        self.assertEqual(len(branches), 2808)
        self.assertEqual({b['context']['seed'] for b in branches}, {11, 22, 33, 44})
        self.assertEqual(sum(b['end'] - b['error_round'] + 1 for b in branches
                             if b['spec']['kind'] == 'openai'), 29484)
        for branch in branches:
            error = branch['error_round']
            history = recovery.prefix(branch)
            self.assertEqual(len(history), error - 1)
            changed = recovery.observation(branch, error, history)
            original = branch['episode'][error - 1]['recommendations']
            self.assertEqual([e for e in original if original[e] != changed['recommendations'][e]], [branch['gt']])
            self.assertNotIn('ground_truth', changed)
            if error < 30:
                restored = recovery.observation(branch, error + 1, history)
                self.assertEqual(restored['recommendations'], branch['episode'][error]['recommendations'])
            if history:
                history[0]['recommendations'][branch['gt']] ^= 1
                self.assertNotEqual(history, recovery.prefix(branch))

    def test_cache_costs_are_disjoint(self):
        usage = {'input_tokens': 12000, 'output_tokens': 100,
                 'input_tokens_details': {'cached_tokens': 4000, 'cache_write_tokens': 7000,
                    'cache_write_tokens_details': {'ttl_30m_tokens': 3000, 'ttl_12h_tokens': 4000}}}
        # $2 input / $.2 cached / $10 output: .0303 input + .001 output.
        self.assertEqual(recovery.usage_cost('gpt-6-sol', usage), 31_300_000)
        ordinary = {'input_tokens': 2000, 'output_tokens': 2,
                    'input_tokens_details': {'cached_tokens': 1280}}
        self.assertEqual(recovery.usage_cost('gpt-4o', ordinary), 3_420_000)
        with self.assertRaises(ValueError):
            recovery.usage_cost('gpt-6-sol', ordinary)

    def test_concurrent_budget_and_uncertain_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'state.sqlite3'
            store = recovery.Store(path, 'test', '.1')
            request = {'model': 'gpt-4o', 'instructions': 'x', 'input': 'y', 'max_output_tokens': 2048}
            def reserve(i):
                try:
                    store.reserve(request, str(i), 5)
                except recovery.BudgetStopped:
                    pass
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(reserve, range(10)))
            before = store.total
            self.assertLessEqual(before, store.cap)
            self.assertTrue(store.stop.is_set())
            store.db.close()
            restored = recovery.Store(path, 'test', '.1')
            self.assertEqual(restored.total, before)
            self.assertEqual(restored.db.execute("SELECT count(*) FROM attempts WHERE status='pending'").fetchone()[0], 0)
            restored.db.close()

    def test_failed_round_resume_and_response_commit_recovery(self):
        branch = next(b for b in self.branches if b['context']['manager'] == 'gpt-4o'
                      and b['context']['n_employees'] == 5 and b['context']['seed'] == 11 and b['error_round'] == 5)
        calls, fail = [], [True]
        def create(**request):
            number = int(re.findall(r'Round (\d+)\nEmployee', request['input'])[-1])
            calls.append((number, request))
            if number == 8 and fail[0]:
                raise ValueError('Controlled failure')
            return SimpleNamespace(id=f'response-{len(calls)}', model='gpt-4o', status='completed',
                output_text='Buy', output=[], usage={'input_tokens': 500, 'output_tokens': 2,
                                                     'input_tokens_details': {'cached_tokens': 0}})
        factory = lambda spec: SimpleNamespace(responses=SimpleNamespace(create=create), close=lambda: None)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'results'
            output.mkdir()
            state_root = Path(directory) / 'state'
            with patch.object(recovery, 'prepare', return_value=(self.config, self.digest, [branch])), redirect_stdout(io.StringIO()):
                first = recovery.run(output, workers=1, state_root=state_root, client_factory=factory)
                self.assertEqual(first['decisions'], 3)
                fail[0] = False
                second = recovery.run(output, workers=1, state_root=state_root, client_factory=factory)
                self.assertEqual(second['decisions'], 26)
                self.assertEqual([r for r, _ in calls].count(5), 1)
                round6 = next(req for n, req in calls if n == 6)['input']
                self.assertIn('Your decision: Buy', round6.split('Round 5:')[1])
                store = recovery.Store(state_root / 'results/state.sqlite3', self.digest, 500)
                history = recovery.resume_history(branch, store)
                self.assertEqual(history[4]['recommendations'][branch['gt']], 1 - history[4]['ground_truth'])
                self.assertTrue(all(p['recommendations'][branch['gt']] == p['ground_truth'] for p in history[5:]))
                # Completed response survives a crash before saving its derived row.
                with store.db:
                    store.db.execute('DELETE FROM decisions WHERE round=30')
                store.db.close()
                n = len(calls)
                third = recovery.run(output, workers=1, state_root=state_root, client_factory=factory)
                self.assertEqual(len(calls), n)
                self.assertEqual(third['decisions'], 26)
                self.assertEqual(third['estimated_cost_usd'], second['estimated_cost_usd'])


if __name__ == '__main__':
    unittest.main()
