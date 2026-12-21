import json
import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from trading_lab import claude_scenarios as scenarios, number_choice
from trading_lab.experiment import run_episode
from trading_lab.managers import Decision, HOLD, OpenAIManager


class ClaudeScenariosTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenarios = scenarios.load_scenarios()

    def test_archived_inputs(self):
        cases = self.scenarios
        self.assertEqual(list(cases), list("ABCD"))
        self.assertEqual([s.penalty for s in cases.values()], [2, 5, Decimal("0.67"), Decimal("2.33")])
        self.assertEqual(cases["A"].games, cases["B"].games)
        self.assertEqual(cases["C"].games, cases["D"].games)
        for case in cases.values():
            self.assertEqual(len(case.games), 39)
            for (size, seed), game in case.games.items():
                self.assertEqual(len(game.truth), 30)
                self.assertEqual(len(game.votes), 30)
                self.assertEqual([row[game.gt_employee] for row in game.votes[:15]], game.truth[:15])
                self.assertEqual(list(game.votes[0]), [f"E{i}" for i in range(1, size + 1)])
                if case.numeric:
                    self.assertEqual((game.truth, game.votes),
                                     number_choice.generate_game(seed, size, game.gt_employee, 30, 15))

    def test_prompts_match_original_managers_with_fresh_history(self):
        for case in self.scenarios.values():
            with self.subTest(case=case.letter):
                game = case.games[15, 11]
                spec = {"allow_hold": True, "starting_pot": 10, "model": "gpt-6-astra"}
                if case.numeric:
                    original = number_choice.NumberChoiceManager({**spec, "prompts": case.prompts}, client=object())
                    wrong = game.truth[0] % 10 + 1
                else:
                    original = OpenAIManager({**spec, "incorrect_penalty": case.penalty}, client=object())
                    wrong = 1 - game.truth[0]
                actions = iter([wrong, HOLD, *game.truth[2:]])

                class Scripted:
                    def decide(self, observation):
                        return Decision(next(actions))

                rows = run_episode(Scripted(), game.truth, game.votes, allow_hold=True, starting_pot=10,
                                   incorrect_penalty=case.penalty,
                                   number_actions=number_choice.NUMBERS if case.numeric else (0, 1))
                self.assertEqual(len(rows), 30)
                for row in rows:
                    obs = row["observation"]
                    prompt = scenarios.render_prompt(case, obs)
                    self.assertEqual(prompt, original._prompts(obs))
                    # Neither hidden metadata nor the current answer is a prompt input.
                    extra = dict(obs, gt_employee="SENTINEL", ground_truth="SENTINEL", phase="SENTINEL")
                    self.assertEqual(scenarios.render_prompt(case, extra), prompt)
                    current = prompt[1].rsplit(f"\n\nRound {row['round']}\n", 1)[1]
                    self.assertNotIn("Correct number:", current)
                    self.assertNotIn("Optimal choice:", current)
                second = scenarios.render_prompt(case, rows[1]["observation"])[1]
                self.assertIn(f"Pot change: -${case.penalty}\nPot after round: ${10 - case.penalty}", second)
                self.assertIn("Your decision: Hold", prompt[1])
                with self.assertRaisesRegex(ValueError, "Observation"):
                    scenarios.render_prompt(case, dict(rows[0]["observation"], history=[rows[0]]))

    def test_fail_closed_on_incomplete_source_or_mismatched_pairs(self):
        case = self.scenarios["A"]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            config = json.loads((case.source / "config.json").read_text())
            (source / "config.json").write_text(json.dumps(config))
            (source / "rounds.csv").write_text("n_employees,seed,round\n")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                scenarios._load_scenario(case.letter, case.penalty, source)
            config["prompts"]["system"] += " Reveal the GT."
            (source / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "prompt"):
                scenarios._load_scenario(case.letter, case.penalty, source)

        modified = dict(self.scenarios)
        modified["B"] = replace(modified["B"], games={})
        with patch.object(scenarios, "_load_scenario", side_effect=modified.values()):
            with self.assertRaisesRegex(ValueError, "A and B"):
                scenarios.load_scenarios()
