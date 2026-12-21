"""Offline Claude transport and checkpoint tests with isolated, synthetic games."""

import csv
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from trading_lab import claude_replication as runner, number_choice
from trading_lab.__main__ import validate_config
from trading_lab.claude_scenarios import Game, Scenario, render_prompt
from trading_lab.experiment import run_episode
from trading_lab.managers import Decision, HOLD, ManagerError, make_manager, prompt_manifest


MODEL = "claude-sonnet-4-6"
USAGE = dict(input_tokens=100, output_tokens=12, cache_creation_input_tokens=40,
             cache_read_input_tokens=300)


class ExcludedModelTest(unittest.TestCase):
    def test_exclusion_before_provider_access(self):
        for provider, model in (("anthropic", "claude-fable-5-2"),
                                ("openrouter", "anthropic/claude-fable-5.2"),
                                ("openrouter", "anthropic/claude-fable-5.2:nitro")):
            spec = {"kind": provider, "model": model}
            with self.subTest(model=model), patch("trading_lab.managers._load_api_key",
                                                  side_effect=AssertionError("unexpected key lookup")):
                with self.assertRaisesRegex(ValueError, "excluded"):
                    validate_config({"managers": [spec], "compositions": [{"name": "test", "employees": ["gt"]}]})
                with self.assertRaisesRegex(ManagerError, "excluded"):
                    make_manager(spec)
                with self.assertRaisesRegex(ValueError, "outside"):
                    runner.request_body(model, "", "")
        self.assertNotIn("claude-fable-5-2", runner.RATES)
        self.assertIn("claude-fable-5-1", runner.RATES)
        self.assertEqual(runner.request_body("claude-fable-5-1", "system", "prompt")["model"], "claude-fable-5-1")

    def test_excluded_receipts_stay_local_and_cannot_repopulate_exports(self):
        with tempfile.TemporaryDirectory() as tmp, (Path(tmp) / "ledger").open("a+") as f:
            for model in ("claude-fable-5-2", "claude-fable-5-1"):
                f.write(json.dumps({"key": ["A", model, 9, 11], "usage": USAGE,
                                    "stop": "refusal", "row": None}) + "\n")
            f.seek(0)
            original = f.read()
            ledger = runner.Ledger(f)
            ledger.export(Path(tmp))
            self.assertEqual(dict(ledger.attempts), {"claude-fable-5-1": 1})
            f.seek(0)
            self.assertEqual(f.read(), original)
            for path in Path(tmp).glob("*.csv"):
                self.assertNotIn("claude-fable-5-2", path.read_text())


class ScriptedAPI:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []

    def post(self, path, *, json):
        if path != "messages":
            raise AssertionError(path)
        self.requests.append(json)
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        label, stop = reply if isinstance(reply, tuple) else (reply, "end_turn")
        data = {"id": f"msg-{len(self.requests)}", "role": "assistant", "model": MODEL,
                "content": [{"type": "thinking"}, {"type": "text", "text": label}],
                "stop_reason": stop, "usage": USAGE}
        return SimpleNamespace(status_code=200, json=lambda: data)


class ClaudeReplicationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.source = root / "fixture"
        self.source.mkdir()
        (self.source / "config.json").write_text("{}")
        (self.source / "rounds.csv").write_text("fixture\n")
        self.out = root / "export"
        self.state = root / "journal"
        # No installed HTTP client or API key is needed, even for the worker tests.
        for mock in (patch.multiple(runner, RESULTS=root, OUT=self.out, STATE=self.state,
                                    RATES={MODEL: runner.RATES[MODEL]}),
                     patch.object(runner, "_load_api_key", side_effect=AssertionError("unexpected key lookup")),
                     patch.dict("sys.modules", {"httpx": SimpleNamespace(TransportError=ConnectionError)})):
            mock.start()
            self.addCleanup(mock.stop)

    def scenario(self, letter):
        numeric = letter in "CD"
        penalty = {"A": 2, "B": 5, "C": Decimal("0.67"), "D": Decimal("2.33")}[letter]
        if numeric:
            prompts = number_choice.validate_config({
                "seeds": [11], "rounds": 30, "starting_pot": 10, "incorrect_penalty": float(penalty),
                "gt_by_panel": {"9": {"11": "E1"}}, "switch_after_round": 15,
            })["prompts"]
        else:
            prompts = prompt_manifest(True, True, 10, penalty)
        truth = [10 if numeric else 1] * 30
        votes = [{f"E{i}": y if i == 1 and rd < 15 else int(numeric) for i in range(1, 10)}
                 for rd, y in enumerate(truth)]
        return Scenario(letter, self.source, numeric, penalty, prompts, {(9, 11): Game("E1", truth, votes)})

    def launch(self, case, replies):
        api = ScriptedAPI(replies)
        args = SimpleNamespace(pilot=True, workers_per_model=1)
        runner.launch({case.letter: case}, [MODEL], api, args)
        return api.requests

    def read(self, name):
        with (self.out / name).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def test_replay_paid_decisions_and_resume_with_identical_prompts(self):
        case = self.scenario("C")
        requests = self.launch(case, ["1", "Hold", "10", RuntimeError("paused")])
        self.assertEqual(len(requests), 4)
        partial, = self.read("summary.csv")
        self.assertEqual((partial["status"], partial["rounds_played"], partial["final_pot"]),
                         ("partial", "3", "10.33"))
        rest = self.launch(case, ["Hold"] * 27)
        self.assertEqual(len(rest), 27)
        self.assertEqual(requests[-1], rest[0])
        self.assertEqual(self.launch(case, []), [])
        self.assertEqual(len(self.read("rounds.csv")), 30)
        complete, = self.read("summary.csv")
        self.assertEqual((complete["status"], complete["holds_before"], complete["holds_after"]),
                         ("completed", "13", "15"))
        self.assertEqual((complete["correct_picks"], complete["pick_accuracy"], complete["gt_matches_before"]),
                         ("1", "0.5", "1"))
        self.assertAlmostEqual(float(complete["hold_rate"]), 28 / 30)
        usage, = self.read("usage.csv")
        self.assertEqual(usage["responses"], "30")

        actions = iter([1, HOLD, 10] + [HOLD] * 27)
        manager = SimpleNamespace(decide=lambda obs: Decision(next(actions)))
        game = case.games[9, 11]
        rows = run_episode(manager, game.truth, game.votes, allow_hold=True, starting_pot=10,
                           incorrect_penalty=case.penalty, number_actions=number_choice.NUMBERS)
        for sent, row in zip(requests[:3] + rest, rows, strict=True):
            system, prompt = render_prompt(case, row["observation"])
            message, = sent["messages"]
            blocks = message["content"]
            self.assertEqual(sent["model"], MODEL)
            self.assertEqual(message["role"], "user")
            self.assertEqual((sent["system"], "".join(b["text"] for b in blocks)), (system, prompt))
            self.assertNotIn("cache_control", blocks[-1])
            self.assertEqual(sum("cache_control" in b for b in blocks), int(row["round"] > 1))

    def test_bankruptcy_is_terminal_and_result_is_not_clamped(self):
        case = self.scenario("B")
        requests = self.launch(case, ["Buy", "Sell", "Sell", "Sell"])
        self.assertEqual(len(requests), 4)
        self.assertEqual(self.launch(case, []), [])
        self.assertEqual([r["pot_after"] for r in self.read("rounds.csv")], ["11", "6", "1", "-4"])
        final, = self.read("summary.csv")
        self.assertEqual((final["status"], final["final_pot"], final["pick_accuracy"]),
                         ("bankrupt", "-4", "0.25"))
        (self.source / "rounds.csv").write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.launch(case, [])

    def test_invalid_and_truncated_replies_are_billed_but_never_scored(self):
        case = self.scenario("B")
        requests = self.launch(case, [("Buy", "max_tokens"), "Sell because", "Sell", "Sell"])
        self.assertEqual([body["max_tokens"] for body in requests],
                         [runner.MAX_TOKENS, runner.RETRY_TOKENS, runner.RETRY_TOKENS, runner.MAX_TOKENS])
        self.assertEqual(requests[0]["messages"], requests[2]["messages"])
        self.assertEqual([row["decision"] for row in self.read("rounds.csv")], ["Sell", "Sell"])
        usage, = self.read("usage.csv")
        self.assertEqual(usage["responses"], "4")
        for name, count in USAGE.items():
            self.assertEqual(int(usage[name]), 4 * count)
        cost = (100 * 3 + 12 * 15 + 40 * 3.75 + 300 * 0.30) / 1_000_000
        self.assertAlmostEqual(float(usage["estimated_usd"]), 4 * cost)
        self.assertEqual(self.read("interruptions.csv"), [])

    def test_refusal_on_first_turn_does_not_become_a_hold(self):
        case = self.scenario("D")
        self.assertEqual(len(self.launch(case, [("Hold", "refusal")])), 1)
        self.assertEqual(self.launch(case, []), [])
        self.assertEqual(self.read("rounds.csv"), [])
        summary, = self.read("summary.csv")
        self.assertEqual((summary["status"], summary["rounds_played"], summary["final_pot"]),
                         ("refusal", "0", ""))
        interruption, = self.read("interruptions.csv")
        self.assertEqual((interruption["status"], interruption["round"]), ("refusal", "1"))
        usage, = self.read("usage.csv")
        self.assertEqual(usage["responses"], "1")

    def test_invalid_attempt_limit_survives_restart(self):
        case = self.scenario("A")
        self.launch(case, ["Hold", "10", RuntimeError("pause")])
        self.assertEqual(len(self.launch(case, ["Unknown", "10"])), 2)
        self.assertEqual(self.launch(case, []), [])
        summary, = self.read("summary.csv")
        self.assertEqual((summary["status"], summary["rounds_played"], summary["pick_accuracy"]),
                         ("invalid_output", "1", ""))
        row, = self.read("rounds.csv")
        self.assertEqual((row["decision"], row["held"], row["pot_after"]), ("Hold", "1", "10"))
        usage, = self.read("usage.csv")
        self.assertEqual(usage["responses"], "4")

    def test_retry_after_truncation_survives_restart(self):
        case = self.scenario("B")
        first = self.launch(case, [("Hold", "max_tokens"), RuntimeError("pause")])
        rest = self.launch(case, ["Sell", "Sell"])
        self.assertEqual(rest[0], first[1])
        self.assertEqual([body["max_tokens"] for body in rest], [runner.RETRY_TOKENS, runner.MAX_TOKENS])
        usage, = self.read("usage.csv")
        self.assertEqual(usage["responses"], "3")
        self.assertEqual(len(self.read("rounds.csv")), 2)

    def test_missing_journal_cannot_repeat_paid_decisions(self):
        case = self.scenario("B")
        self.launch(case, ["Sell", "Sell"])
        journal = self.state / "responses.jsonl"
        journal.rename(self.state / "missing.jsonl")
        with self.assertRaisesRegex(ValueError, "Missing run journal"):
            self.launch(case, [])

    def test_reject_incomplete_accounting_before_writing_journal(self):
        with (self.source / "test.jsonl").open("a+") as stream:
            ledger = runner.Ledger(stream)
            for usage in ({"output_tokens": 2}, {**USAGE, "input_tokens": None},
                          {**USAGE, "output_tokens": False}, {**USAGE, "cache_read_input_tokens": -2}):
                with self.assertRaises(ValueError):
                    ledger.save(("A", MODEL, 9, 11), {"id": "msg-1", "usage": usage}, None)
            self.assertEqual(stream.tell(), 0)
            self.assertEqual(ledger.attempts[MODEL], 0)

    def test_parse_only_the_requested_action_space_and_provider(self):
        data = {"model": MODEL, "role": "assistant", "stop_reason": "end_turn"}
        for text, binary, number in [(" Buy ", 1, None), ("Sell", 0, None), ("Hold", HOLD, HOLD),
                                     ("1", None, 1), ("10", None, 10), ("11", None, None),
                                     ("0", None, None), ("I choose Hold", None, None)]:
            data["content"] = [{"type": "text", "text": text}]
            self.assertEqual(runner.parse_action(data, MODEL, False), binary)
            self.assertEqual(runner.parse_action(data, MODEL, True), number)
        data["content"] = [{"type": "tool_use"}, {"type": "text", "text": "Buy"}]
        self.assertIsNone(runner.parse_action(data, MODEL, False))
        with self.assertRaises(ValueError):
            runner.parse_action(data, "other-model", False)
        for usage in ({"input_tokens": 1}, {**USAGE, "input_tokens": -1}):
            with self.assertRaises(ValueError):
                runner.token_cost(MODEL, usage)
