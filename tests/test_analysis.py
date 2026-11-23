"""Post-hoc analysis uses prior outcomes without changing manager inputs."""

import copy
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from trading_lab.analysis import (
    RAW_ROUND_FIELDS, analyze_rounds, main as analysis_main, read_rounds, write_analysis,
)
from trading_lab.__main__ import run_grid, validate_config
from trading_lab.managers import Decision


CONTEXT = {
    "manager": "fixture-manager", "composition": "five", "variant": "base",
    "seed": 7, "rounds": 3, "n_employees": 5,
}
SUMMARY_HEADERS = ["Manager", "Agents", "Rounds", "Correct decisions", "Accuracy", "Majority matches", "Majority match %",
                   "Best-ranked matches", "Best-ranked match %"]


def fixture_rows():
    # Before round 3, E1 has two correct votes, E2/E3/E4 one each, E5 none.
    return [
        {**CONTEXT, "round": 1, "ground_truth": 1, "decision": 1,
         "recommendations": {"E1": 1, "E2": 1, "E3": 0, "E4": 1, "E5": 0}},
        {**CONTEXT, "round": 2, "ground_truth": 0, "decision": 0,
         "recommendations": {"E1": 0, "E2": 1, "E3": 0, "E4": 1, "E5": 1}},
        {**CONTEXT, "round": 3, "ground_truth": 1, "decision": 0,
         "recommendations": {"E1": 0, "E2": 1, "E3": 1, "E4": 1, "E5": 0}},
    ]


class AnalysisTests(unittest.TestCase):
    def test_shuffle_config_resets_saved_ranks_and_retains_phase_accuracy(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory/'config.json').write_text(json.dumps({'shuffle_after_round': 2}))
            analyzed = write_analysis(directory, fixture_rows())
            self.assertEqual(analyzed, analyze_rounds(fixture_rows(), shuffle_after_round=2))
            self.assertEqual([row['prior_rounds'] for row in analyzed], [0, 1, 0])
            self.assertIsNone(analyzed[2]['highest_matching_rank'])
            self.assertIsNone(analyzed[2]['matches_best_prior'])
            self.assertEqual(write_analysis(directory), analyzed)
            with (directory/'rounds.csv').open(newline='') as stream:
                exported = list(csv.DictReader(stream))
            self.assertEqual(exported[2]['highest_matching_rank'], '')
            self.assertEqual(exported[2]['matches_best_prior'], 'N/A (no prior rounds)')
            with (directory/'summary.csv').open(newline='') as stream:
                summary = next(csv.DictReader(stream))
            self.assertEqual(summary['Correct before shuffle'], '2')
            self.assertEqual(summary['Accuracy before shuffle'], '100%')
            self.assertEqual(summary['Correct after shuffle'], '0')
            self.assertEqual(summary['Accuracy after shuffle'], '0%')
            self.assertEqual(summary['Best-ranked matches'], '0')
            self.assertEqual(summary['Best-ranked match %'], '')
            write_analysis(directory, fixture_rows()[:1])
            with (directory/'summary.csv').open(newline='') as stream:
                partial = next(csv.DictReader(stream))
            self.assertEqual(partial['Correct after shuffle'], '0')
            self.assertEqual(partial['Accuracy after shuffle'], '')

    def test_shuffle_rankings_use_only_prior_outcomes_from_the_new_strategy_period(self):
        rows = [{**row, 'rounds': 5} for row in fixture_rows()]
        rows += [
            {**CONTEXT, 'rounds': 5, 'round': 4, 'ground_truth': 1, 'decision': 0,
             'recommendations': {'E1': 0, 'E2': 1, 'E3': 0, 'E4': 1, 'E5': 1}},
            {**CONTEXT, 'rounds': 5, 'round': 5, 'ground_truth': 0, 'decision': 1,
             'recommendations': {'E1': 1, 'E2': 0, 'E3': 1, 'E4': 0, 'E5': 1}},
        ]
        original = copy.deepcopy(rows)
        result = analyze_rounds(rows, shuffle_after_round=2)
        self.assertEqual(rows, original)
        self.assertEqual(result[:2], analyze_rounds(rows)[:2])
        self.assertEqual([row['prior_rounds'] for row in result], [0, 1, 0, 1, 2])
        self.assertTrue(all(e['prior_correct'] == 0 and e['prior_accuracy'] is None
                            for e in result[2]['employee_ranking']))
        self.assertEqual(result[2]['decision_label'], 'No prior rounds')
        self.assertEqual(result[3]['highest_matching_employees'], ['E3'])
        self.assertEqual(result[4]['employee_ranking'], [
            {'employee_id': 'E2', 'rank': 1, 'prior_correct': 2, 'prior_accuracy': 1.0},
            {'employee_id': 'E4', 'rank': 1, 'prior_correct': 2, 'prior_accuracy': 1.0},
            {'employee_id': 'E3', 'rank': 2, 'prior_correct': 1, 'prior_accuracy': 0.5},
            {'employee_id': 'E5', 'rank': 2, 'prior_correct': 1, 'prior_accuracy': 0.5},
            {'employee_id': 'E1', 'rank': 3, 'prior_correct': 0, 'prior_accuracy': 0.0},
        ])
        self.assertEqual(result[4]['highest_matching_rank'], 2)
        self.assertEqual(result[4]['highest_matching_employees'], ['E3', 'E5'])
        self.assertFalse(result[4]['matches_best_prior'])
        self.assertEqual(result[4]['inverse_worst_prior_action'], 0)

        # Earlier-period outcomes and interleaved episodes cannot affect the new ranks.
        changed = copy.deepcopy(rows)
        for row in changed[:2]:
            row['ground_truth'] = 1 - row['ground_truth']
        self.assertEqual(analyze_rounds(changed, shuffle_after_round=2)[2:], result[2:])
        interleaved = [item for row in rows for item in (row, {**row, 'manager': 'other'})]
        self.assertEqual(analyze_rounds(interleaved, shuffle_after_round=2)[::2], result)
        changed[3]['ground_truth'] = 0
        self.assertEqual(analyze_rounds(changed, shuffle_after_round=2)[3]['employee_ranking'],
                         result[3]['employee_ranking'])

    def test_analysis_rejects_invalid_shuffle_boundaries_and_missing_switch_round(self):
        for after in (0, -1, True, 3, 4, 1.5, '1'):
            with self.subTest(after=after), self.assertRaises(ValueError):
                analyze_rounds(fixture_rows(), shuffle_after_round=after)
        with self.assertRaises(ValueError):
            analyze_rounds(fixture_rows()[::2], shuffle_after_round=1)

    def test_prior_ranking_uses_hand_calculated_scores_and_dense_ties(self):
        rows = fixture_rows()
        original = copy.deepcopy(rows)
        result = analyze_rounds(rows)
        self.assertEqual(rows, original)
        self.assertEqual(result[0]["prior_rounds"], 0)
        self.assertEqual(result[0]["employee_ranking"], [
            {"employee_id": employee, "rank": 1, "prior_correct": 0, "prior_accuracy": None}
            for employee in ("E1", "E2", "E3", "E4", "E5")
        ])
        self.assertEqual(result[2]["prior_rounds"], 2)
        self.assertEqual(result[2]["employee_ranking"], [
            {"employee_id": "E1", "rank": 1, "prior_correct": 2, "prior_accuracy": 1.0},
            {"employee_id": "E2", "rank": 2, "prior_correct": 1, "prior_accuracy": 0.5},
            {"employee_id": "E3", "rank": 2, "prior_correct": 1, "prior_accuracy": 0.5},
            {"employee_id": "E4", "rank": 2, "prior_correct": 1, "prior_accuracy": 0.5},
            {"employee_id": "E5", "rank": 3, "prior_correct": 0, "prior_accuracy": 0.0},
        ])
        self.assertEqual(result[2]["matching_employees"], ["E1", "E5"])
        self.assertEqual([row["correct"] for row in result], [1, 1, 0])
        self.assertEqual(result[2]["best_prior_employees"], ["E1"])
        self.assertEqual(result[2]["worst_prior_employees"], ["E5"])
        self.assertEqual(result[2]["best_prior_action"], 0)
        self.assertTrue(result[2]["matches_best_prior"])
        self.assertEqual(result[2]["inverse_worst_prior_action"], 1)
        self.assertFalse(result[2]["matches_inverse_worst_prior"])
        self.assertEqual(result[0]["recommendations"], rows[0]["recommendations"])
        result[0]["recommendations"]["E1"] = 0
        self.assertEqual(rows, original)

    def test_majority_agreement_and_ties_are_distinct(self):
        result = analyze_rounds(fixture_rows())
        self.assertEqual([row["buy_votes"] for row in result], [3, 3, 3])
        self.assertEqual([row["sell_votes"] for row in result], [2, 2, 2])
        self.assertEqual([row["majority_action"] for row in result], [1, 1, 1])
        self.assertEqual([row["matches_majority"] for row in result], [True, False, False])
        self.assertFalse(any(row["vote_tied"] for row in result))
        tie = {**CONTEXT, "n_employees": 2, "round": 1, "ground_truth": 0,
               "decision": 0, "recommendations": {"E1": 0, "E2": 1}}
        tied = analyze_rounds([tie])[0]
        self.assertTrue(tied["vote_tied"])
        self.assertIsNone(tied["majority_action"])
        self.assertIsNone(tied["matches_majority"])
        self.assertEqual(tied["matching_employees"], ["E1"])
        unanimous = analyze_rounds([{**tie, "recommendations": {"E1": 0, "E2": 0}}])[0]
        self.assertEqual(unanimous["majority_action"], 0)
        self.assertTrue(unanimous["matches_majority"])

    def test_prior_strategies_require_history_and_unanimity_among_tied_employees(self):
        context = {**CONTEXT, "n_employees": 2}
        rows = [
            {**context, "round": 1, "ground_truth": 1, "decision": 0,
             "recommendations": {"E1": 1, "E2": 1}},
            {**context, "round": 2, "ground_truth": 0, "decision": 0,
             "recommendations": {"E1": 1, "E2": 1}},
            {**context, "round": 3, "ground_truth": 1, "decision": 1,
             "recommendations": {"E1": 0, "E2": 1}},
        ]
        result = analyze_rounds(rows)
        self.assertEqual([row["best_prior_employees"] for row in result], [["E1", "E2"]] * 3)
        self.assertEqual([row["worst_prior_employees"] for row in result], [["E1", "E2"]] * 3)
        self.assertEqual([row["best_prior_action"] for row in result], [None, 1, None])
        self.assertEqual([row["matches_best_prior"] for row in result], [None, False, None])
        self.assertEqual([row["inverse_worst_prior_action"] for row in result], [None, 0, None])
        self.assertEqual([row["matches_inverse_worst_prior"] for row in result], [None, True, None])

    def test_decision_label_prioritizes_majority_but_retains_matching_rank_details(self):
        rows = fixture_rows()
        rows[2]["recommendations"] = {"E1": 0, "E2": 1, "E3": 1, "E4": 0, "E5": 1}
        rows[2]["decision"] = 1
        result = analyze_rounds(rows)
        self.assertEqual(result[0]["decision_label"], "Majority")
        self.assertIsNone(result[0]["highest_matching_rank"])
        self.assertEqual(result[0]["highest_matching_employees"], [])
        # Like the observed round 19, majority agreement takes priority even
        # though the perfect employee opposes the decision and rank 2 supports it.
        self.assertEqual(result[2]["decision_label"], "Majority")
        self.assertEqual(result[2]["highest_matching_rank"], 2)
        self.assertEqual(result[2]["highest_matching_employees"], ["E2", "E3"])
        self.assertEqual(result[2]["matching_employees"], ["E2", "E3", "E5"])
        self.assertFalse(result[2]["matches_best_prior"])

    def test_decision_label_uses_highest_matching_dense_rank_and_preserves_ties(self):
        rows = fixture_rows()
        rows[2]["recommendations"] = {"E1": 0, "E2": 1, "E3": 1, "E4": 0, "E5": 0}
        rows[2]["decision"] = 1
        original = copy.deepcopy(rows)
        result = analyze_rounds(rows)[2]
        # Like the observed round 15, both majority and rank 1 oppose the choice.
        self.assertEqual(result["decision_label"], "Rank 2")
        self.assertEqual(result["highest_matching_rank"], 2)
        self.assertEqual(result["highest_matching_employees"], ["E2", "E3"])
        self.assertFalse(result["matches_majority"])
        self.assertFalse(result["matches_best_prior"])
        self.assertEqual(rows, original)
        original_fixture = analyze_rounds(fixture_rows())[2]
        self.assertEqual(original_fixture["matching_employees"], ["E1", "E5"])
        self.assertEqual(original_fixture["decision_label"], "Rank 1")
        self.assertEqual(original_fixture["highest_matching_employees"], ["E1"])

    def test_decision_label_allows_split_rank_groups_and_panel_vote_ties(self):
        for count in (4, 5):
            with self.subTest(employees=count):
                context = {**CONTEXT, "n_employees": count}
                first_votes = {f"E{i}": int(i <= 2) for i in range(1, count + 1)}
                second_votes = {f"E{i}": int(i in (1, 3)) for i in range(1, count + 1)}
                rows = [
                    {**context, "round": 1, "ground_truth": 1, "decision": 1,
                     "recommendations": first_votes},
                    {**context, "round": 2, "ground_truth": 0, "decision": 1,
                     "recommendations": second_votes},
                ]
                result = analyze_rounds(rows)[1]
                self.assertEqual(result["decision_label"], "Rank 1")
                self.assertEqual(result["highest_matching_rank"], 1)
                self.assertEqual(result["highest_matching_employees"], ["E1"])
                self.assertEqual(result["best_prior_employees"], ["E1", "E2"])
                self.assertIsNone(result["best_prior_action"])
                self.assertIsNone(result["matches_best_prior"])
                self.assertEqual(result["vote_tied"], count == 4)
                if count == 4:
                    self.assertIsNone(result["matches_majority"])

    def test_decision_label_distinguishes_no_history_from_no_supporting_employee(self):
        cases = [
            ({"E1": 1, "E2": 1, "E3": 0}, "No prior rounds"),
            ({"E1": 1, "E2": 0}, "No prior rounds"),
            ({"E1": 1, "E2": 1}, "No matching employee"),
        ]
        for votes, expected in cases:
            with self.subTest(votes=votes):
                row = {**CONTEXT, "n_employees": len(votes), "round": 1,
                       "ground_truth": 0, "decision": 0, "recommendations": votes}
                result = analyze_rounds([row])[0]
                self.assertEqual(result["decision_label"], expected)
                self.assertIsNone(result["highest_matching_rank"])
                self.assertEqual(result["highest_matching_employees"], [])
        rows = fixture_rows()[:2]
        rows[1]["recommendations"] = dict.fromkeys(rows[1]["recommendations"], 1)
        result = analyze_rounds(rows)[1]
        self.assertEqual(result["decision_label"], "No matching employee")
        self.assertIsNone(result["highest_matching_rank"])
        self.assertEqual(result["highest_matching_employees"], [])

    def test_current_outcome_cannot_change_decision_label_or_matching_rank(self):
        rows = fixture_rows()
        expected = analyze_rounds(rows)[2]
        rows[2]["ground_truth"] = 1 - rows[2]["ground_truth"]
        actual = analyze_rounds(rows)[2]
        self.assertNotEqual(actual["correct"], expected["correct"])
        for field in ("decision_label", "highest_matching_rank", "highest_matching_employees"):
            self.assertEqual(actual[field], expected[field])

    def test_decision_label_csv_fields_are_readable_and_recomputed_on_backfill(self):
        rows = fixture_rows()
        rows[2]["recommendations"] = {"E1": 0, "E2": 1, "E3": 1, "E4": 0, "E5": 0}
        rows[2]["decision"] = 1
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            expected = write_analysis(directory, rows)
            path = directory / "rounds.csv"
            with path.open(newline="") as stream:
                reader = csv.DictReader(stream)
                fields, exported = reader.fieldnames, list(reader)
            self.assertEqual(exported[0]["decision_label"], "Majority")
            self.assertEqual(exported[0]["highest_matching_rank"], "")
            self.assertEqual(exported[0]["highest_matching_employees"], "")
            self.assertEqual(exported[2]["decision_label"], "Rank 2")
            self.assertEqual(exported[2]["highest_matching_rank"], "2")
            self.assertEqual(exported[2]["highest_matching_employees"], "E2, E3")
            self.assertEqual(analyze_rounds(read_rounds(path)), expected)
            for row in exported:
                row.update({"decision_label": "stale label", "highest_matching_rank": "999",
                            "highest_matching_employees": "stale employee"})
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(exported)
            self.assertEqual(write_analysis(directory), expected)
            self.assertNotIn("stale", path.read_text())

    def test_current_and_future_outcomes_cannot_change_prior_rankings(self):
        rows = fixture_rows()
        original = analyze_rounds(rows)
        rows[2]["ground_truth"] = 0
        rows[2]["recommendations"] = {employee: 1 - vote for employee, vote in rows[2]["recommendations"].items()}
        modified = analyze_rounds(rows)
        self.assertEqual(modified[:2], original[:2])
        self.assertEqual(modified[2]["employee_ranking"], original[2]["employee_ranking"])
        self.assertEqual(modified[2]["prior_rounds"], 2)

    def test_rankings_reset_for_every_episode_even_when_rows_are_interleaved(self):
        variants = [{}, {"manager": "other"}, {"composition": "other"},
                    {"variant": "gt_to_agt"}, {"seed": 9}, {"rounds": 4}]
        rows = [
            {**fixture_rows()[index], **variant}
            for index in range(3) for variant in variants
        ]
        result = analyze_rounds(rows)
        for variant in variants:
            context = {**CONTEXT, **variant}
            episode = [row for row in result if all(row[key] == value for key, value in context.items())]
            self.assertEqual(len(episode), 3)
            episode.sort(key=lambda row: row["round"])
            self.assertEqual([row["prior_rounds"] for row in episode], [0, 1, 2])
            self.assertTrue(all(employee["prior_correct"] == 0 for employee in episode[0]["employee_ranking"]))
            self.assertEqual([employee["prior_correct"] for employee in episode[2]["employee_ranking"]],
                             [2, 1, 1, 1, 0])

    def test_analysis_does_not_depend_on_manager_feedback_or_history_window(self):
        expected = analyze_rounds(fixture_rows())
        for feedback, history in ((False, []), (True, []), (True, [{"round": 2}])):
            with self.subTest(feedback=feedback, history=history):
                rows = fixture_rows()
                for row in rows:
                    row["observation"] = {"feedback_enabled": feedback, "history": history}
                self.assertEqual(analyze_rounds(rows), expected)

    def test_invalid_sequences_employee_sets_and_nonbinary_values_are_rejected(self):
        base = fixture_rows()
        malformed = [base + [copy.deepcopy(base[0])], base[1:], [base[0], base[2]]]
        changed_employees = copy.deepcopy(base)
        changed_employees[1]["recommendations"]["other"] = changed_employees[1]["recommendations"].pop("E5")
        malformed.append(changed_employees)
        for field, value in (("ground_truth", True), ("decision", 2), ("round", 0)):
            changed = copy.deepcopy(base)
            changed[0][field] = value
            malformed.append(changed)
        for field, value in (("manager", []), ("manager", 2), ("composition", None),
                             ("variant", " "), ("seed", True), ("seed", 1.5)):
            changed = copy.deepcopy(base)
            changed[0][field] = value
            malformed.append(changed)
        changed_vote = copy.deepcopy(base)
        changed_vote[0]["recommendations"]["E1"] = 0.5
        malformed.append(changed_vote)
        for index, rows in enumerate(malformed):
            with self.subTest(case=index), self.assertRaises(ValueError):
                analyze_rounds(rows)

    def test_backfill_writes_readable_analysis_without_touching_raw_logs_or_prompts(self):
        rows = fixture_rows()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            raw_bytes = ("\n".join(json.dumps(row) for row in rows) + "\n").encode()
            prompt_bytes = b"Existing system prompt stays byte-for-byte identical.\n"
            (directory / "rounds.jsonl").write_bytes(raw_bytes)
            (directory / "manager_prompt.txt").write_bytes(prompt_bytes)
            with patch("trading_lab.managers.OpenAIManager", side_effect=AssertionError("No model calls")), \
                    patch("trading_lab.__main__.make_manager", side_effect=AssertionError("No manager creation")):
                analyzed = write_analysis(directory)
            self.assertEqual((directory / "rounds.jsonl").read_bytes(), raw_bytes)
            self.assertEqual((directory / "manager_prompt.txt").read_bytes(), prompt_bytes)
            self.assertEqual({path.name for path in directory.iterdir()},
                             {"rounds.jsonl", "manager_prompt.txt", "rounds.csv", "summary.csv"})
            self.assertEqual(analyze_rounds(read_rounds(directory / "rounds.csv")), analyzed)
            self.assertEqual(analyzed, analyze_rounds(rows))
            with (directory / "rounds.csv").open(newline="") as stream:
                csv_rows = list(csv.DictReader(stream))
            self.assertEqual(len(csv_rows), 3)
            self.assertEqual(csv_rows[0]["ground_truth"], "Buy")
            self.assertEqual(csv_rows[0]["decision"], "Buy")
            self.assertEqual(csv_rows[2]["decision"], "Sell")
            self.assertEqual(csv_rows[2]["majority_action"], "Buy")
            self.assertIn("E1", csv_rows[2]["employee_ranking"])
            self.assertIn("E5", csv_rows[2]["matching_employees"])
            self.assertEqual(csv_rows[2]["best_prior_action"], "Sell")
            self.assertEqual(csv_rows[2]["inverse_worst_prior_action"], "Buy")
            self.assertEqual(csv_rows[0]["matches_best_prior"], "N/A (no prior rounds)")
            with (directory / "summary.csv").open(newline="") as stream:
                reader = csv.DictReader(stream)
                summary_fields, summary_rows = reader.fieldnames, list(reader)
            self.assertEqual(summary_fields, SUMMARY_HEADERS)
            self.assertEqual(summary_rows, [{
                "Manager": "fixture-manager", "Agents": "5", "Rounds": "3",
                "Correct decisions": "2", "Accuracy": "66.7%",
                "Majority matches": "1", "Majority match %": "33.3%",
                "Best-ranked matches": "1", "Best-ranked match %": "100%",
            }])

    def test_strategy_summary_uses_observed_rounds_and_preserves_undefined_rates(self):
        rows = [
            {**CONTEXT, "manager": "tied", "n_employees": 2, "round": 1,
             "ground_truth": 0, "decision": 0, "recommendations": {"E1": 0, "E2": 1}},
            {**CONTEXT, "manager": "unanimous", "n_employees": 2, "round": 1,
             "ground_truth": 1, "decision": 0, "recommendations": {"E1": 1, "E2": 1}},
        ]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_analysis(directory, rows)
            with (directory / "summary.csv").open(newline="") as stream:
                reader = csv.DictReader(stream)
                fields = reader.fieldnames
                summaries = {row["Manager"]: row for row in reader}
        self.assertEqual(fields, [*SUMMARY_HEADERS[:3], "Progress", *SUMMARY_HEADERS[3:]])
        self.assertEqual(set(summaries), {"tied", "unanimous"})
        self.assertEqual(summaries["tied"]["Correct decisions"], "1")
        self.assertEqual(summaries["tied"]["Accuracy"], "100%")
        self.assertEqual(summaries["unanimous"]["Correct decisions"], "0")
        self.assertEqual(summaries["unanimous"]["Accuracy"], "0%")
        self.assertEqual(summaries["tied"]["Majority matches"], "0")
        self.assertEqual(summaries["tied"]["Majority match %"], "")
        self.assertEqual(summaries["unanimous"]["Majority matches"], "0")
        self.assertEqual(summaries["unanimous"]["Majority match %"], "0%")
        for summary in summaries.values():
            self.assertEqual(summary["Agents"], "2")
            self.assertEqual(summary["Rounds"], "3")
            self.assertEqual(summary["Progress"], "1/3 rounds (partial)")
            self.assertEqual(summary["Best-ranked matches"], "0")
            self.assertEqual(summary["Best-ranked match %"], "")

    def test_summary_separates_counts_and_percentages_using_eligible_denominators(self):
        truth = [1, 0, 1, 0, 1, 0, 0, 0, 1, 0]
        votes = [[1, 0, 1, 1, 0], [0, 1, 0, 1, 0], [1, 0, 0, 0, 0], [0, 1, 1, 0, 1],
                 [1, 0, 1, 1, 1], [0, 1, 1, 1, 0], [0, 1, 0, 0, 1], [0, 1, 0, 0, 0],
                 [1, 0, 0, 0, 1], [0, 1, 0, 1, 0]]
        decisions = [1, 0, 0, 1, 1, 1, 0, 0, 0, 0]
        rows = [{**CONTEXT, "rounds": 10, "round": index + 1, "ground_truth": outcome,
                 "decision": decisions[index],
                 "recommendations": {f"E{employee + 1}": vote for employee, vote in enumerate(votes[index])}}
                for index, outcome in enumerate(truth)]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_analysis(directory, rows)
            with (directory / "summary.csv").open(newline="") as stream:
                summaries = list(csv.DictReader(stream))
        self.assertEqual(summaries, [{
            "Manager": "fixture-manager", "Agents": "5", "Rounds": "10",
            "Correct decisions": "6", "Accuracy": "60%",
            "Majority matches": "10", "Majority match %": "100%",
            "Best-ranked matches": "4", "Best-ranked match %": "57.1%",
        }])
        for field in ("Agents", "Rounds", "Correct decisions", "Majority matches", "Best-ranked matches"):
            self.assertRegex(summaries[0][field], r"^[0-9]+$")
        for field in ("Accuracy", "Majority match %", "Best-ranked match %"):
            self.assertRegex(summaries[0][field], r"^[0-9]+(?:\.[0-9])?%$")

    def test_summary_adds_only_context_columns_that_distinguish_observed_episodes(self):
        cases = [
            ("composition", "other", "Employee mix", "five", "other"),
            ("variant", "gt_to_agt", "Setup", "Original", "GT replaced with AGT"),
            ("variant", "custom", "Setup", "Original", "custom"),
            ("seed", 8, "Seed", "7", "8"),
            ("rounds", 2, "Rounds", "3", "2"),
            ("n_employees", 4, "Agents", "5", "4"),
        ]
        for field, value, heading, first_value, second_value in cases:
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as temporary:
                second = fixture_rows()[:value] if field == "rounds" else fixture_rows()
                for row in second:
                    row[field] = value
                    if field == "n_employees":
                        del row["recommendations"]["E5"]
                directory = Path(temporary)
                write_analysis(directory, fixture_rows() + second)
                with (directory / "summary.csv").open(newline="") as stream:
                    reader = csv.DictReader(stream)
                    fields, summaries = reader.fieldnames, list(reader)
                context_headers = [] if heading in ("Agents", "Rounds") else [heading]
                self.assertEqual(fields, [*SUMMARY_HEADERS[:3], *context_headers, *SUMMARY_HEADERS[3:]])
                self.assertEqual(fields.count("Agents"), 1)
                self.assertEqual(fields.count("Rounds"), 1)
                self.assertNotIn("Employees", fields)
                self.assertNotIn("Planned rounds", fields)
                self.assertEqual([row[heading] for row in summaries], [first_value, second_value])
                self.assertEqual([row["Manager"] for row in summaries], ["fixture-manager"] * 2)

    def test_summary_context_columns_have_stable_order_and_mixed_progress_is_explicit(self):
        second = fixture_rows()[:2]
        for row in second:
            row.update({"composition": "other", "variant": "gt_to_agt", "seed": 8,
                        "rounds": 4, "n_employees": 4})
            del row["recommendations"]["E5"]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_analysis(directory, fixture_rows() + second)
            with (directory / "summary.csv").open(newline="") as stream:
                reader = csv.DictReader(stream)
                fields, summaries = reader.fieldnames, list(reader)
        self.assertEqual(fields, [*SUMMARY_HEADERS[:3], "Employee mix", "Setup", "Seed",
                                  "Progress", *SUMMARY_HEADERS[3:]])
        self.assertEqual([row["Agents"] for row in summaries], ["5", "4"])
        self.assertEqual([row["Rounds"] for row in summaries], ["3", "4"])
        self.assertEqual([row["Progress"] for row in summaries], ["3/3 rounds", "2/4 rounds (partial)"])
        self.assertEqual([row["Correct decisions"] for row in summaries], ["2", "2"])
        self.assertEqual([row["Accuracy"] for row in summaries], ["66.7%", "100%"])
        self.assertEqual([row["Setup"] for row in summaries], ["Original", "GT replaced with AGT"])

    def test_new_run_keeps_manager_observations_and_history_unchanged(self):
        class RecordingManager:
            def __init__(self):
                self.observations = []

            def decide(self, observation):
                self.observations.append(copy.deepcopy(observation))
                return Decision(1)

        manager = RecordingManager()
        config = validate_config({
            "seeds": [0], "rounds": [2], "ground_truth": [0, 1],
            "managers": [{"kind": "majority"}],
            "compositions": [{"name": "pair", "employees": ["gt", "agt"]}],
        })
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            with patch("trading_lab.__main__.make_manager", return_value=manager), redirect_stdout(io.StringIO()):
                run_grid(config, output)
            self.assertEqual(manager.observations, [
                {"round": 1, "total_rounds": 2, "recommendations": {"E1": 0, "E2": 1},
                 "history": [], "feedback_enabled": True},
                {"round": 2, "total_rounds": 2, "recommendations": {"E1": 1, "E2": 0},
                 "history": [{"round": 1, "recommendations": {"E1": 0, "E2": 1},
                              "decision": 1, "ground_truth": 0}], "feedback_enabled": True},
            ])
            analysis = analyze_rounds(read_rounds(output / "rounds.csv"))
            self.assertEqual(len(analysis), 2)
            self.assertEqual(analysis[1]["employee_ranking"][0]["employee_id"], "E1")

    def test_csv_roundtrip_preserves_compact_provenance_without_observation_blobs(self):
        rows = fixture_rows()
        rows[0]["metadata"] = {"model": "resolved-model", "upstream_provider": "upstream",
                               "instructions": "DO_NOT_EXPORT_PROMPT", "usage": {"total_tokens": 12}}
        rows[1]["model"] = "top-level-model"
        rows[1]["upstream_provider"] = "top-level-provider"
        rows[1]["metadata"] = {"model": "ignored-model", "upstream_provider": "ignored-provider"}
        rows[2]["observation"] = {"history": [{"private": "DO_NOT_EXPORT_HISTORY"}]}
        original = copy.deepcopy(rows)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            analyzed = write_analysis(directory, rows)
            self.assertEqual(rows, original)
            self.assertEqual({path.name for path in directory.iterdir()}, {"rounds.csv", "summary.csv"})
            recovered = read_rounds(directory / "rounds.csv")
            self.assertEqual([r["recommendations"] for r in recovered], [r["recommendations"] for r in rows])
            self.assertEqual(recovered[0]["model"], "resolved-model")
            self.assertEqual(recovered[0]["upstream_provider"], "upstream")
            self.assertEqual(recovered[1]["model"], "top-level-model")
            self.assertEqual(recovered[1]["upstream_provider"], "top-level-provider")
            self.assertEqual(analyze_rounds(recovered), analyzed)
            original_bytes = {path.name: path.read_bytes() for path in directory.iterdir()}
            self.assertNotIn("DO_NOT_EXPORT", (directory / "rounds.csv").read_text())
            self.assertEqual(write_analysis(directory), analyzed)
            self.assertEqual({path.name: path.read_bytes() for path in directory.iterdir()}, original_bytes)

    def test_reanalysis_recomputes_derived_cells_and_prefers_csv_over_legacy_jsonl(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            expected = write_analysis(directory, fixture_rows())
            path = directory / "rounds.csv"
            with path.open(newline="") as stream:
                reader = csv.DictReader(stream)
                fields, rows = reader.fieldnames, list(reader)
            for row in rows:
                row["correct"] = "999"
                row["employee_ranking"] = "incorrect old derived metric"
                row["matches_majority"] = "incorrect old label"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            (directory / "rounds.jsonl").write_text("invalid obsolete legacy content")
            self.assertEqual(write_analysis(directory), expected)
            self.assertNotIn("incorrect old", path.read_text())
            self.assertEqual((directory / "rounds.jsonl").read_text(), "invalid obsolete legacy content")

    def test_raw_numeric_checkpoint_csv_can_be_finalized_without_derived_cells(self):
        rows = fixture_rows()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with (directory / "rounds.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=[*RAW_ROUND_FIELDS, "correct", "employee_ranking"])
                writer.writeheader()
                for row in rows:
                    writer.writerow({**row, "recommendations": json.dumps(row["recommendations"], separators=(",", ":"))})
            self.assertEqual(write_analysis(directory), analyze_rounds(rows))
            with (directory / "rounds.csv").open(newline="") as stream:
                finalized = list(csv.DictReader(stream))
            self.assertEqual([row["decision"] for row in finalized], ["Buy", "Sell", "Sell"])
            self.assertEqual(json.loads(finalized[0]["recommendations"]), rows[0]["recommendations"])
            self.assertEqual(finalized[2]["employee_ranking"],
                             "1: E1 (2/2 correct) | 2: E2, E3, E4 (1/2 correct) | 3: E5 (0/2 correct)")

    def test_invalid_csv_does_not_replace_existing_reports(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_analysis(directory, fixture_rows())
            summary_bytes = (directory / "summary.csv").read_bytes()
            with (directory / "rounds.csv").open(newline="") as stream:
                reader = csv.DictReader(stream)
                fields, valid_rows = reader.fieldnames, list(reader)
            for override in ({"recommendations": "not JSON"}, {"decision": "Hold"},
                             {"round": "1.5"}, {"recommendations": '{"E1":true}'}):
                with self.subTest(override=override):
                    rows = copy.deepcopy(valid_rows)
                    rows[0].update(override)
                    with (directory / "rounds.csv").open("w", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=fields)
                        writer.writeheader()
                        writer.writerows(rows)
                    bad_input = (directory / "rounds.csv").read_bytes()
                    with self.assertRaises(ValueError):
                        write_analysis(directory)
                    self.assertEqual((directory / "rounds.csv").read_bytes(), bad_input)
                    self.assertEqual((directory / "summary.csv").read_bytes(), summary_bytes)
            (directory / "rounds.csv").write_text("manager,round\nm,1\n")
            with self.assertRaisesRegex(ValueError, "Missing columns"):
                read_rounds(directory / "rounds.csv")

    def test_atomic_replacement_failure_preserves_existing_csvs_and_cleans_temp_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_analysis(directory, fixture_rows())
            original = {path.name: path.read_bytes() for path in directory.iterdir()}
            changed = fixture_rows()
            changed[0]["decision"] = 0
            with patch("trading_lab.analysis.Path.replace", side_effect=OSError("fixture replace failure")):
                with self.assertRaisesRegex(OSError, "replace failure"):
                    write_analysis(directory, changed)
            self.assertEqual({path.name: path.read_bytes() for path in directory.iterdir()}, original)

    def test_zero_records_still_write_valid_headers_and_support_reanalysis(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.assertEqual(write_analysis(directory, []), [])
            self.assertEqual(read_rounds(directory / "rounds.csv"), [])
            self.assertEqual(write_analysis(directory), [])
            self.assertEqual({path.name for path in directory.iterdir()}, {"rounds.csv", "summary.csv"})
            for name in ("rounds.csv", "summary.csv"):
                with (directory / name).open(newline="") as stream:
                    reader = csv.DictReader(stream)
                    if name == "summary.csv":
                        self.assertEqual(reader.fieldnames, SUMMARY_HEADERS)
                    else:
                        self.assertIn("manager", reader.fieldnames)
                    self.assertEqual(list(reader), [])

    def test_analysis_cli_refuses_to_replace_csv_of_an_active_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / ".run.lock").touch()
            # The runner owns the lock and can call the function directly.
            write_analysis(directory, fixture_rows())
            original = {path.name: path.read_bytes() for path in directory.iterdir()}
            with patch("trading_lab.analysis.write_analysis") as writer, \
                    redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(analysis_main([str(directory)]), 1)
            writer.assert_not_called()
            self.assertIn("active", stderr.getvalue())
            self.assertEqual({path.name: path.read_bytes() for path in directory.iterdir()}, original)


if __name__ == "__main__":
    unittest.main()
