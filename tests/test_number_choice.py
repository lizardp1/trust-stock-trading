"""Verify the ten-choice switch and paid-run path with a local Responses stub."""

import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from trading_lab.managers import ManagerError
from trading_lab.number_choice import MANAGER_SPEC, NUMBERS, generate_game, run


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class NumberChoiceTests(unittest.TestCase):
    def test_explicit_astra_63_prefix_keeps_the_full_prompt_horizon(self):
        config = {"seeds": [11], "gt_by_panel": {"9": {"11": "E1"}}, "rounds": 30,
                  "switch_after_round": 15, "starting_pot": 10,
                  "manager": {**MANAGER_SPEC, "model": "gpt-6.3-astra"}}
        calls = []

        def create(**request):
            calls.append(request)
            return {"status": "completed", "model": request["model"], "output_text": "Hold"}

        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "prefix"
            run(config, output, client=client, stop_after_round=15)
            rows = read_csv(output / "rounds.csv")
            self.assertEqual([int(row["round"]) for row in rows], list(range(1, 16)))
            self.assertEqual(read_csv(output / "summary.csv")[0]["status"], "completed")
        self.assertEqual({call["model"] for call in calls}, {"gpt-6.3-astra"})
        self.assertIn("up to 30 rounds", calls[0]["instructions"])

    def test_phased_run_keeps_playing_with_negative_pot_and_hides_schedule(self):
        config = {"seeds": [11], "gt_by_panel": {"9": {"11": "E1"}}, "rounds": 50,
                  "phase_lengths_by_seed": {"11": [11, 8, 17, 14]},
                  "unreliable_phases": [2, 4], "starting_pot": 10, "incorrect_penalty": 0.67}
        truth, uniform = generate_game(11, 9, "E1", 50, 0)
        calls = []

        def create(**request):
            wrong_number = truth[len(calls)] % 10 + 1
            calls.append(request)
            return {"status": "completed", "model": "gpt-6-astra", "output_text": str(wrong_number)}

        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            run(config, output, client=client)
            rounds = read_csv(output / "rounds.csv")
            self.assertEqual(len(rounds), 50)
            self.assertEqual(rounds[-1]["pot_after"], "-23.50")
            summary, = read_csv(output / "summary.csv")
            self.assertEqual(summary["status"], "completed")
            for index, row in enumerate(rounds):
                reliable = index < 11 or 19 <= index < 36
                self.assertEqual(row["phase"], "gt" if reliable else "all_uniform")
                expected = dict(uniform[index], E1=truth[index]) if reliable else uniform[index]
                self.assertEqual(json.loads(row["recommendations"]), expected)
            self.assertEqual([rounds[i]["schedule_phase"] for i in (0, 11, 19, 36)],
                             ["1", "2", "3", "4"])
        self.assertNotIn("50", calls[0]["instructions"])
        self.assertNotIn("unreliable", calls[0]["instructions"])
        self.assertNotIn("below $0", calls[0]["instructions"])
        self.assertIn("Round 1:", calls[-1]["input"])

    def test_full_grid_preserves_gt_positions_and_switches_on_round_16(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "results/number_choice/astra-gt-to-uniform.json").read_text())
        reference = json.loads((root / "results/gpt-comparison-30-rounds-2026-11-23/config.json").read_text())
        self.assertEqual(config["seeds"], reference["seeds"])
        self.assertEqual(sum(map(len, config["gt_by_panel"].values())), 39)
        for panel in reference["compositions"]:
            size = len(panel["employees"])
            gt = f"E{panel['employees'].index('gt') + 1}"
            for seed in panel["seeds"]:
                self.assertEqual(config["gt_by_panel"][str(size)][str(seed)], gt)
                truth, votes = generate_game(seed, size, gt, 30, 15)
                self.assertEqual([row[gt] for row in votes[:15]], truth[:15])
                self.assertTrue(all(vote in NUMBERS for row in votes for vote in row.values()))
                self.assertNotEqual([row[gt] for row in votes[15:]], truth[15:])
                _, random_votes = generate_game(seed, size, gt, 30, 0)
                self.assertEqual(votes[15:], random_votes[15:])
                for employee in votes[0].keys() - {gt}:
                    self.assertEqual([row[employee] for row in votes], [row[employee] for row in random_votes])

    def test_mock_run_uses_full_feedback_and_stops_at_zero(self):
        config = {"seeds": [11], "gt_by_panel": {"5": {"11": "E1"}}, "rounds": 6,
                  "switch_after_round": 2, "starting_pot": 2}
        truth, _ = generate_game(11, 5, "E1", 6, 2)
        wrong_picks = (str(number % 10 + 1) for number in truth[2:5])
        choices = iter([str(truth[0]), "Hold", *wrong_picks])
        calls = []

        def create(**request):
            calls.append(request)
            return {"status": "completed", "model": "gpt-6-astra", "output_text": next(choices)}

        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            run(config, output, client=client)
            rounds = read_csv(output / "rounds.csv")
            self.assertEqual([row["pot_change"] for row in rounds], ["1", "0", "-1", "-1", "-1"])
            self.assertEqual([row["phase"] for row in rounds], ["gt", "gt", *["all_uniform"] * 3])
            summary, = read_csv(output / "summary.csv")
            self.assertEqual(summary["status"], "bankrupt")
            self.assertEqual(summary["final_pot"], "0")
            self.assertEqual(summary["pick_accuracy"], "0.25")
            self.assertEqual(read_csv(output / "by-round.csv")[-1]["rounds_played"], "0")
            manifest = json.loads((output / "config.json").read_text())
            self.assertEqual(manifest["gt_by_panel"], config["gt_by_panel"])
            self.assertEqual(calls[0]["instructions"], manifest["prompts"]["system"].format(
                employee_count=5, rounds=6, starting_pot=2,
            ))
            with self.assertRaises(FileExistsError):
                run(config, output, client=client)

        self.assertEqual(len(calls), 5)
        self.assertEqual(calls[0]["model"], "gpt-6-astra")
        self.assertEqual(calls[0]["reasoning"], {"effort": "low"})
        first_after_switch = calls[2]["input"]
        self.assertIn(f"Your decision: Hold\nCorrect number: {truth[1]}", first_after_switch)
        self.assertIn("Round 1:\n", first_after_switch)
        current = first_after_switch.split("\n\nRound 3\n")[1]
        self.assertNotIn("Correct number:", current)
        self.assertNotIn("switch", first_after_switch.lower())

    def test_invalid_model_response_is_not_replaced_with_a_guess(self):
        config = {"seeds": [11], "gt_by_panel": {"5": {"11": "E1"}}, "rounds": 2,
                  "switch_after_round": 1, "starting_pot": 10}
        def create(**request):
            return {"status": "completed", "output_text": "11"}

        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            with self.assertRaisesRegex(ManagerError, "Panel 5, seed 11"):
                run(config, output, client=client)
            self.assertEqual(read_csv(output / "rounds.csv"), [])

    def test_fractional_penalty_reaches_prompt_and_stops_at_negative_balance(self):
        config = {"seeds": [11], "gt_by_panel": {"5": {"11": "E1"}}, "rounds": 6,
                  "switch_after_round": 2, "starting_pot": 2, "incorrect_penalty": 0.67}
        truth, _ = generate_game(11, 5, "E1", 6, 2)
        choices = iter(["Hold", *(str(number % 10 + 1) for number in truth[1:4])])
        calls = []

        def create(**request):
            calls.append(request)
            return {"status": "completed", "output_text": next(choices)}

        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            run(config, output, client=client)
            rounds = read_csv(output / "rounds.csv")
            self.assertEqual([row["pot_after"] for row in rounds], ["2", "1.33", "0.66", "-0.01"])
            self.assertEqual([row["pot_change"] for row in rounds], ["0", "-0.67", "-0.67", "-0.67"])
            summary, = read_csv(output / "summary.csv")
            self.assertEqual(summary["status"], "bankrupt")
            self.assertEqual(summary["final_pot"], "-0.01")
            manifest = json.loads((output / "config.json").read_text())
            self.assertEqual(manifest["incorrect_penalty"], 0.67)
        self.assertEqual(len(calls), 4)
        self.assertIn("subtracts $0.67", calls[0]["instructions"])
        self.assertIn("reaches $0 or below", calls[0]["instructions"])
        self.assertIn("Pot change: -$0.67\nPot after round: $1.33", calls[2]["input"])

    def test_exact_ninths_offset_a_win_and_stop_at_zero(self):
        config = {"seeds": [11], "gt_by_panel": {"5": {"11": "E1"}}, "rounds": 20,
                  "switch_after_round": 15, "starting_pot": 1, "incorrect_penalty": "1/9"}
        truth, _ = generate_game(11, 5, "E1", 20, 15)
        choices = iter([str(truth[0]), *(str(number % 10 + 1) for number in truth[1:19])])
        calls = []

        def create(**request):
            calls.append(request)
            return {"status": "completed", "output_text": next(choices)}

        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            run(config, output, client=client)
            rounds = read_csv(output / "rounds.csv")
            self.assertEqual(rounds[1]["pot_change"], "-1/9")
            self.assertEqual(rounds[9]["pot_after"], "1")
            self.assertEqual(rounds[-1]["pot_after"], "0")
            summary, = read_csv(output / "summary.csv")
            self.assertEqual(summary["status"], "bankrupt")
            manifest = json.loads((output / "config.json").read_text())
            self.assertEqual(manifest["incorrect_penalty"], "1/9")
        self.assertEqual(len(calls), 19)
        self.assertIn("subtracts $1/9", calls[0]["instructions"])
        self.assertIn("Pot change: -$1/9\nPot after round: $17/9", calls[2]["input"])
