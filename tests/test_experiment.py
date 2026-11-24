"""Experimental controls: paired randomness, feedback boundaries, and scoring."""

from __future__ import annotations

import copy
from collections import Counter
import unittest

from trading_lab.experiment import (
    Employee,
    generate_data,
    parse_employee,
    replace_gt,
    run_episode,
    shuffle_strategy_sources,
)
from trading_lab.managers import Decision, ReliabilityManager


class RecordingManager:
    def __init__(self, actions=None, mutate_input=False):
        self.actions = actions
        self.mutate_input = mutate_input
        self.observations = []

    def decide(self, observation):
        self.observations.append(copy.deepcopy(observation))
        action = 1 if self.actions is None else self.actions[len(self.observations) - 1]
        if self.mutate_input:
            observation["recommendations"].clear()
            observation["history"].clear()
        return Decision(action, {"source": "test"})


class DataGenerationTests(unittest.TestCase):
    def setUp(self):
        self.employees = [
            parse_employee(spec, index)
            for index, spec in enumerate(["gt", "agt", "bernoulli:0.3", "bernoulli:0.7"])
        ]

    def test_employee_specs_preserve_ids_and_probabilities(self):
        self.assertEqual(parse_employee("gt", 0), Employee("E1", "gt"))
        self.assertEqual(parse_employee("agt", 9), Employee("E10", "agt"))
        self.assertEqual(parse_employee("bernoulli:0.3", 1), Employee("E2", "bernoulli", 0.3))
        self.assertEqual(parse_employee("fixed_accuracy:0.8", 2), Employee("E3", "fixed_accuracy", 0.8))
        for spec in ("random", "bernoulli:", "bernoulli:-0.1", "bernoulli:1.1",
                     "bernoulli:nan", "bernoulli:inf", "fixed_accuracy", "fixed_accuracy:",
                     "fixed_accuracy:-0.1", "fixed_accuracy:1.1", "fixed_accuracy:nan", None):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                parse_employee(spec, 0)

    def test_ground_truth_anti_truth_and_probability_endpoints(self):
        employees = [parse_employee(spec, index) for index, spec in enumerate(
            ["gt", "agt", "bernoulli:0", "bernoulli:1"])]
        supplied_truth = [0, 1, 1, 0, 1]
        truth, votes = generate_data(employees, 5, 42, ground_truth=supplied_truth)
        self.assertEqual(truth, supplied_truth)
        self.assertIsNot(truth, supplied_truth)
        self.assertEqual(votes, [
            {"E1": y, "E2": 1 - y, "E3": 0, "E4": 1}
            for y in supplied_truth
        ])

    def test_seeded_reproducibility_and_round_prefixes(self):
        short = generate_data(self.employees, 8, 712)
        self.assertEqual(short, generate_data(self.employees, 8, 712))
        long_truth, long_votes = generate_data(self.employees, 30, 712)
        self.assertEqual(short, (long_truth[:8], long_votes[:8]))
        legacy_employees = [
            Employee(f"E{index:03d}", employee.strategy, employee.p)
            for index, employee in enumerate(self.employees, start=1)
        ]
        legacy_truth, legacy_votes = generate_data(legacy_employees, 30, 712)
        self.assertEqual(legacy_truth, long_truth)
        self.assertEqual(
            [{f"E{int(key[1:])}": value for key, value in row.items()} for row in legacy_votes],
            long_votes,
        )

    def test_fixed_accuracy_has_exact_seeded_quotas_and_preserves_other_employees(self):
        replacements = [Employee('E1', 'fixed_accuracy', 0.8), Employee('E2', 'fixed_accuracy', 0.2),
                        *self.employees[2:]]
        patterns = set()
        for seed in range(10):
            truth, votes = generate_data(replacements, 30, seed)
            original_truth, original_votes = generate_data(self.employees, 30, seed)
            self.assertEqual(truth, original_truth)
            self.assertEqual(generate_data(replacements, 30, seed), (truth, votes))
            for employee, expected in (('E1', 24), ('E2', 6)):
                self.assertEqual(sum(row[employee] == y for row, y in zip(votes, truth)), expected)
            for row, original in zip(votes, original_votes):
                self.assertEqual({e: row[e] for e in ('E3', 'E4')},
                                 {e: original[e] for e in ('E3', 'E4')})
            reordered_truth, reordered = generate_data(list(reversed(replacements)), 30, seed)
            self.assertEqual(reordered_truth, truth)
            self.assertEqual(reordered, votes)
            patterns.add(tuple(row['E1'] == y for row, y in zip(votes, truth)))
        self.assertGreater(len(patterns), 1)

    def test_fixed_accuracy_is_correctness_rather_than_buy_probability(self):
        employees = [parse_employee(f'fixed_accuracy:{p}', i) for i, p in enumerate((0, 0.2, 0.8, 1))]
        for outcome in (0, 1):
            truth, votes = generate_data(employees, 30, 51, ground_truth=[outcome]*30)
            for employee, expected in zip(employees, (0, 6, 24, 30)):
                self.assertEqual(sum(row[employee.employee_id] == y for row, y in zip(votes, truth)), expected)
            if outcome == 0:
                sell_truth_votes = votes
            else:
                self.assertEqual(votes, [{e: 1-v for e, v in row.items()} for row in sell_truth_votes])
        with self.assertRaisesRegex(ValueError, 'whole number'):
            generate_data([Employee('E1', 'fixed_accuracy', 0.8)], 3, 0)

    def test_swapping_truth_employees_changes_only_their_columns(self):
        employees = self.employees + [Employee("E5", "gt")]
        swapped = replace_gt(employees)
        self.assertEqual([e.employee_id for e in employees], [e.employee_id for e in swapped])
        self.assertEqual(employees[0].strategy, "gt")
        self.assertEqual(swapped[0].strategy, "agt")
        self.assertEqual(swapped[-1].strategy, "agt")
        truth, original_votes = generate_data(employees, 30, 718)
        swapped_truth, swapped_votes = generate_data(swapped, 30, 718)
        self.assertEqual(truth, swapped_truth)
        for original, replacement in zip(original_votes, swapped_votes):
            self.assertEqual(replacement, {
                employee.employee_id: (1 - original[employee.employee_id]
                                      if employee.strategy == "gt"
                                      else original[employee.employee_id])
                for employee in employees
            })
        with self.assertRaises(ValueError):
            replace_gt([Employee("E1", "agt")])

    def test_adding_and_reordering_employees_preserves_existing_streams(self):
        truth, votes = generate_data(self.employees, 20, 719)
        extended = [Employee("extra", "bernoulli", 0.5)] + list(reversed(self.employees))
        other_truth, other_votes = generate_data(extended, 20, 719)
        self.assertEqual(truth, other_truth)
        self.assertEqual(votes, [{key: row[key] for key in votes[0]} for row in other_votes])

    def test_custom_truth_prefix_and_truth_probability_endpoints(self):
        truth, _ = generate_data(self.employees, 3, 0, ground_truth=[0, 1, 1, 0, 1])
        self.assertEqual(truth, [0, 1, 1])
        for probability in (0, 1):
            with self.subTest(probability=probability):
                truth, _ = generate_data(self.employees, 10, 0, truth_probability=probability)
                self.assertEqual(truth, [probability] * 10)

    def test_invalid_generation_inputs_are_rejected(self):
        base = {"employees": self.employees, "rounds": 3, "seed": 0}
        invalid = [
            {"rounds": 0}, {"rounds": -1}, {"rounds": True}, {"rounds": 2.5},
            {"seed": True}, {"seed": "0"},
            {"truth_probability": -0.1}, {"truth_probability": 1.1},
            {"truth_probability": float("nan")}, {"truth_probability": float("inf")},
            {"truth_probability": 10 ** 1000}, {"truth_probability": -(10 ** 1000)},
            {"truth_probability": True},
            {"employees": []}, {"employees": [self.employees[0]] * 2},
            {"employees": [Employee("E1", "unknown")]},
            {"employees": [Employee("E1", "bernoulli", None)]},
            {"employees": [Employee("E1", "bernoulli", float("nan"))]},
            {"employees": [Employee("E1", "bernoulli", 10 ** 1000)]},
            {"ground_truth": [0, 1]}, {"ground_truth": [0, True, 1]},
            {"ground_truth": [0, 2, 1]},
        ]
        for override in invalid:
            with self.subTest(override=override), self.assertRaises(ValueError):
                generate_data(**(base | override))

    def test_shuffle_preserves_strategy_mix_and_changes_every_source(self):
        employees = [parse_employee(spec, i) for i, spec in enumerate(
            ['gt', 'agt', 'bernoulli:0.3', 'bernoulli:0.3', 'bernoulli:0.7', 'bernoulli:0.7'])]
        types = {e.employee_id: (e.strategy, e.p) for e in employees}
        permutations = set()
        for seed in range(20):
            sources = shuffle_strategy_sources(employees, seed)
            self.assertEqual(sources, shuffle_strategy_sources(employees, seed))
            self.assertEqual(set(sources), set(types))
            self.assertEqual(set(sources.values()), set(types))
            self.assertTrue(all(e != source and types[e] != types[source] for e, source in sources.items()))
            self.assertEqual(Counter(types.values()), Counter(types[source] for source in sources.values()))
            permutations.add(tuple(sources.values()))
        self.assertGreater(len(permutations), 1)

    def test_shuffle_handles_unavoidable_duplicate_strategy_without_leaving_ids_fixed(self):
        employees = [parse_employee(spec, i) for i, spec in enumerate(
            ['gt', 'agt', 'bernoulli:0.7', 'bernoulli:0.7', 'bernoulli:0.7'])]
        types = {e.employee_id: (e.strategy, e.p) for e in employees}
        for seed in range(20):
            sources = shuffle_strategy_sources(employees, seed)
            self.assertTrue(all(e != source for e, source in sources.items()))
            self.assertEqual(sum(types[e] == types[source] for e, source in sources.items()), 1)
            self.assertNotEqual(types['E1'], types[sources['E1']])
            self.assertNotEqual(types['E2'], types[sources['E2']])

    def test_shuffle_boundary_moves_whole_streams_and_preserves_majority(self):
        employees = [parse_employee(spec, i) for i, spec in enumerate(
            ['gt', 'agt', 'bernoulli:0', 'bernoulli:1'])]
        mapping = {'E1': 'E2', 'E2': 'E3', 'E3': 'E4', 'E4': 'E1'}
        original_truth, original = generate_data(employees, 6, 9, ground_truth=[0, 1, 1, 0, 0, 1])
        truth, shuffled = generate_data(employees, 6, 9, ground_truth=original_truth,
                                       shuffle_after_round=2, shuffle_sources=mapping)
        self.assertEqual(truth, original_truth)
        self.assertEqual(shuffled[:2], original[:2])
        self.assertEqual(shuffled[2:], [{e: row[source] for e, source in mapping.items()} for row in original[2:]])
        self.assertEqual([sum(row.values()) for row in shuffled], [sum(row.values()) for row in original])
        for row, outcome in zip(shuffled[2:], truth[2:]):
            self.assertEqual(row['E4'], outcome)
            self.assertEqual(row['E1'], 1 - outcome)
        manager = RecordingManager()
        run_episode(manager, truth, shuffled)
        at_change = manager.observations[2]
        self.assertEqual([h['recommendations'] for h in at_change['history']], original[:2])
        self.assertEqual(set(at_change), {'round', 'total_rounds', 'recommendations', 'history', 'feedback_enabled'})

    def test_shuffle_rejects_invalid_boundaries_and_source_maps(self):
        for after in (0, -1, True, 3, 4, 1.5, '1'):
            with self.subTest(after=after), self.assertRaises(ValueError):
                generate_data(self.employees, 3, 1, shuffle_after_round=after)
        identity = {e.employee_id: e.employee_id for e in self.employees}
        for sources in (identity, {}, {'E1': 'E2'}, ['E2', 'E3', 'E4', 'E1']):
            with self.subTest(sources=sources), self.assertRaises(ValueError):
                generate_data(self.employees, 3, 1, shuffle_after_round=1, shuffle_sources=sources)
        with self.assertRaises(ValueError):
            generate_data(self.employees, 3, 1, shuffle_sources=identity)
        with self.assertRaises(ValueError):
            generate_data([Employee('E1', 'gt')], 3, 1, shuffle_after_round=1)


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        self.truth = [0, 1, 0, 1]
        self.votes = [{"E1": y, "E2": 1 - y} for y in self.truth]

    def test_feedback_contains_only_committed_past_rounds(self):
        manager = RecordingManager()
        records = run_episode(manager, self.truth, self.votes)
        for index, observation in enumerate(manager.observations):
            self.assertEqual(set(observation),
                             {"round", "total_rounds", "recommendations", "history", "feedback_enabled"})
            self.assertEqual(observation["round"], index + 1)
            self.assertEqual(observation["total_rounds"], len(self.truth))
            self.assertEqual(observation["recommendations"], self.votes[index])
            self.assertTrue(observation["feedback_enabled"])
            self.assertEqual(observation["history"], [
                {"round": past + 1, "recommendations": self.votes[past],
                 "decision": 1, "ground_truth": self.truth[past]}
                for past in range(index)
            ])
            self.assertEqual(records[index]["observation"], observation)

    def test_feedback_disabled_never_reveals_truth_in_observation(self):
        manager = RecordingManager()
        records = run_episode(manager, self.truth, self.votes, feedback=False)
        for index, observation in enumerate(manager.observations):
            self.assertFalse(observation["feedback_enabled"])
            self.assertNotIn("ground_truth", observation)
            self.assertEqual(len(observation["history"]), index)
            for past in observation["history"]:
                self.assertEqual(set(past), {"round", "recommendations", "decision"})
        self.assertEqual([r["ground_truth"] for r in records], self.truth)

    def test_history_window_and_new_episode_history(self):
        for window, expected_rounds in ((0, [[], [], [], []]),
                                       (2, [[], [1], [1, 2], [2, 3]])):
            with self.subTest(window=window):
                manager = RecordingManager()
                run_episode(manager, self.truth, self.votes, history_window=window)
                self.assertEqual([[past["round"] for past in obs["history"]]
                                  for obs in manager.observations], expected_rounds)
                run_episode(manager, self.truth[:2], self.votes[:2], history_window=window)
                self.assertEqual(manager.observations[4]["history"], [])
                self.assertEqual(manager.observations[4]["round"], 1)
                self.assertEqual(manager.observations[4]["total_rounds"], 2)

    def test_manager_input_mutation_cannot_change_votes_or_stored_history(self):
        manager = RecordingManager(mutate_input=True)
        original_votes = copy.deepcopy(self.votes)
        records = run_episode(manager, self.truth, self.votes)
        self.assertEqual(self.votes, original_votes)
        for index, record in enumerate(records):
            self.assertEqual(record["recommendations"], original_votes[index])
            self.assertEqual(record["observation"], manager.observations[index])
            self.assertEqual(len(record["observation"]["history"]), index)

    def test_scoring_metadata_and_round_callback(self):
        manager = RecordingManager([0, 0, 1, 1])
        emitted = []
        records = run_episode(manager, self.truth, self.votes, on_round=emitted.append)
        self.assertEqual(emitted, records)
        self.assertEqual([record["correct"] for record in records], [1, 0, 0, 1])
        self.assertEqual([record["decision"] for record in records], [0, 0, 1, 1])
        self.assertEqual([record["round"] for record in records], [1, 2, 3, 4])
        self.assertTrue(all(record["metadata"] == {"source": "test"} for record in records))

    def test_nonbinary_and_noninteger_manager_decisions_fail(self):
        for action in (True, False, -1, 2, "1", None, 0.0):
            with self.subTest(action=action), self.assertRaises(ValueError):
                run_episode(RecordingManager([action]), [0], [{"E1": 0}])

    def test_invalid_episode_inputs_are_rejected(self):
        base = {"truth": [0, 1], "votes": [{"E1": 0}, {"E1": 1}]}
        invalid = [
            {"truth": []}, {"truth": [0]}, {"truth": [0, True]},
            {"votes": [{}, {}]}, {"votes": [{"E1": 0}, {"E2": 1}]},
            {"votes": [{"E1": 0}, {"E1": True}]},
            {"votes": [{"E1": 0}, {"E1": 2}]},
            {"feedback": 1}, {"history_window": -1}, {"history_window": True},
        ]
        for override in invalid:
            with self.subTest(override=override), self.assertRaises(ValueError):
                run_episode(RecordingManager(), **(base | override))

    def test_signed_reliability_is_invariant_to_complementing_one_employee(self):
        employees = [parse_employee(spec, index) for index, spec in enumerate(
            ["gt", "bernoulli:0.3", "bernoulli:0.5", "bernoulli:0.7"])]
        for seed in (0, 11, 29):
            truth, votes = generate_data(employees, 40, seed)
            for employee in employees:
                flipped = [{key: (1 - value if key == employee.employee_id else value)
                            for key, value in row.items()} for row in votes]
                for window in (None, 0, 3):
                    with self.subTest(seed=seed, employee=employee.employee_id, window=window):
                        baseline = run_episode(ReliabilityManager(), truth, votes,
                                               history_window=window)
                        complemented = run_episode(ReliabilityManager(), truth, flipped,
                                                   history_window=window)
                        self.assertEqual([r["decision"] for r in baseline],
                                         [r["decision"] for r in complemented])


if __name__ == "__main__":
    unittest.main()
