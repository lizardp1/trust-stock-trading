"""Runner checks using tiny offline grids and hand-calculated summaries."""

from __future__ import annotations

import copy
import csv
import io
import json
import math
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from trading_lab.__main__ import main, plan, run_grid, summarize, validate_config
from trading_lab.managers import Decision


SUMMARY_METRICS = ["Correct decisions", "Accuracy", "Majority matches", "Majority match %",
                   "Best-ranked matches", "Best-ranked match %"]


def minimal_config():
    return {
        "managers": [{"kind": "majority"}],
        "compositions": [{"name": "single", "employees": ["gt"]}],
    }


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class RunnerTests(unittest.TestCase):
    def test_fixed_accuracy_config_rejects_inexact_quotas_before_running(self):
        raw = {'seeds': [11], 'rounds': [30], 'managers': [{'kind': 'majority'}],
               'compositions': [{'name': 'mixed', 'employees': ['fixed_accuracy:0.8', 'fixed_accuracy:0.2', 'bernoulli:0.5']}]}
        config = validate_config(raw)
        with self.assertRaisesRegex(ValueError, 'whole number'):
            validate_config(raw | {'rounds': [30, 3]})
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'fixed-accuracy'
            with redirect_stdout(io.StringIO()):
                run_grid(config, output)
            rows = read_csv(output/'rounds.csv')
            for employee, correct in (('E1', 24), ('E2', 6)):
                self.assertEqual(sum(json.loads(row['recommendations'])[employee] == (row['ground_truth'] == 'Buy')
                                     for row in rows), correct)

    def test_shuffle_config_saves_replayable_assignments_and_phase_accuracy(self):
        raw = {'seeds': [11, 22], 'rounds': [4], 'shuffle_after_round': 2,
               'managers': [{'kind': 'majority'}],
               'compositions': [{'name': 'mixed', 'employees': ['gt', 'agt', 'bernoulli:0.7']}]}
        original = copy.deepcopy(raw)
        config = validate_config(raw)
        self.assertEqual(raw, original)
        self.assertEqual(set(config['compositions'][0]['shuffle_sources']), {'11', '22'})
        self.assertEqual(validate_config(json.loads(json.dumps(config))), config)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'shuffle'
            with redirect_stdout(io.StringIO()):
                run_grid(config, output)
            self.assertEqual(json.loads((output/'config.json').read_text()), config)
            rounds = read_csv(output/'rounds.csv')
            for summary in read_csv(output/'summary.csv'):
                episode = [r for r in rounds if r['seed'] == summary['Seed']]
                for label, phase in (('before', episode[:2]), ('after', episode[2:])):
                    correct = sum(int(r['correct']) for r in phase)
                    self.assertEqual(summary[f'Correct {label} shuffle'], str(correct))
                    self.assertEqual(summary[f'Accuracy {label} shuffle'], f'{50 * correct}%')

    def test_invalid_shuffle_configs_fail_before_api_calls(self):
        base = {'seeds': [11], 'rounds': [4], 'managers': [{'kind': 'openai', 'model': 'fixture'}],
                'compositions': [{'name': 'mixed', 'employees': ['gt', 'agt']}]}
        for after in (0, True, 4, 5, '2', 2.5):
            with self.subTest(after=after), self.assertRaises(ValueError):
                validate_config(base | {'shuffle_after_round': after})
        for changes in ({'shuffle_sources': {}}, {'shuffle_sources': {'11': {'E1': 'E1', 'E2': 'E2'}}},
                        {'swap_gt_for_agt': True}):
            raw = base | {'shuffle_after_round': 2,
                          'compositions': [base['compositions'][0] | changes]}
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_config(raw)
        with self.assertRaises(ValueError):
            validate_config(base | {'compositions': [base['compositions'][0] | {'shuffle_sources': {}}]})

    def test_normalized_config_is_replayable_and_preserves_input(self):
        for explicit_truth in (False, True):
            with self.subTest(explicit_truth=explicit_truth):
                raw = minimal_config()
                raw["rounds"] = [2]
                if explicit_truth:
                    raw["ground_truth"] = [0, 1]
                original = copy.deepcopy(raw)
                config = validate_config(raw)
                self.assertEqual(raw, original)
                self.assertEqual(config["seeds"], [0])
                self.assertTrue(config["feedback"])
                self.assertIsNone(config["history_window"])
                self.assertEqual(config["managers"][0]["name"], "majority")
                self.assertEqual(validate_config(json.loads(json.dumps(config))), config)

    def test_composition_seed_restrictions_keep_counterbalanced_plan_within_call_budget(self):
        seeds = [11, 22, 33]
        raw = {
            "seeds": seeds, "rounds": [30],
            "managers": [*({"kind": "openai", "model": f"fixture-model-{index}"} for index in range(7)),
                         {"kind": "majority"}, {"kind": "reliability"}],
            "compositions": [
                {"name": f"N{n}_seed{seed}", "employees": ["gt", "agt"] + ["bernoulli:0.5"] * (n - 2),
                 "seeds": [seed]}
                for n in (5, 9, 15) for seed in seeds
            ],
        }
        original = copy.deepcopy(raw)
        config = validate_config(raw)
        self.assertEqual(raw, original)
        self.assertEqual(validate_config(json.loads(json.dumps(config))), config)
        jobs = list(plan(config))
        self.assertEqual(len(jobs), 81)
        remote = [job for job in jobs if job[2]["kind"] == "openai"]
        self.assertEqual(len(remote), 63)
        self.assertEqual(sum(context["rounds"] for context, _, _ in remote), 1890)
        identities = {(context["manager"], context["composition"], context["seed"], context["rounds"],
                       context["variant"]) for context, _, _ in jobs}
        self.assertEqual(len(identities), len(jobs))
        for context, _, _ in jobs:
            self.assertEqual(context["composition"], f"N{context['n_employees']}_seed{context['seed']}")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            path.write_text(json.dumps(raw))
            output = Path(temporary) / "results"
            stdout = io.StringIO()
            with patch("trading_lab.__main__.make_manager") as factory, \
                    patch("trading_lab.__main__.run_grid") as grid, redirect_stdout(stdout):
                code = main(["--config", str(path), "--output", str(output), "--dry-run"])
            self.assertEqual(code, 0)
            self.assertIn("81 episodes; 2430 decisions; 1890 planned API calls", stdout.getvalue())
            factory.assert_not_called()
            grid.assert_not_called()
            self.assertFalse(output.exists())

    def test_missing_composition_seeds_preserve_cartesian_grid_and_subset_order(self):
        raw = {
            "seeds": [11, 22, 33], "rounds": [2, 4], "managers": [{"kind": "majority"}],
            "compositions": [
                {"name": "all-seeds", "employees": ["gt"]},
                {"name": "restricted", "employees": ["gt"], "seeds": [33, 11], "swap_gt_for_agt": True},
            ],
        }
        original = copy.deepcopy(raw)
        jobs = list(plan(validate_config(raw)))
        self.assertEqual(raw, original)
        self.assertEqual(len(jobs), 14)
        unrestricted = [context for context, _, _ in jobs if context["composition"] == "all-seeds"]
        restricted = [context for context, _, _ in jobs if context["composition"] == "restricted"]
        self.assertEqual([(row["rounds"], row["seed"]) for row in unrestricted],
                         [(rounds, seed) for rounds in (2, 4) for seed in (11, 22, 33)])
        self.assertEqual([(row["rounds"], row["seed"], row["variant"]) for row in restricted],
                         [(rounds, seed, variant) for rounds in (2, 4) for seed in (33, 11)
                          for variant in ("base", "gt_to_agt")])

    def test_invalid_composition_seed_lists_are_rejected(self):
        for seeds in ([], [11, 11], [True], [11.0], "11", None, (11,), [44], [11, 44]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                validate_config(minimal_config() | {
                    "seeds": [11, 22, 33],
                    "compositions": [{"name": "restricted", "employees": ["gt"], "seeds": seeds}],
                })
        with self.assertRaisesRegex(ValueError, "subset of the global seeds"):
            validate_config(minimal_config() | {
                "compositions": [{"name": "restricted", "employees": ["gt"], "seeds": [11]}],
            })

    def test_summary_and_paired_differences_match_hand_calculation(self):
        common = {"manager": "m", "composition": "panel", "n_employees": 3, "rounds": 4}
        runs = [
            {**common, "seed": 0, "variant": "base", "accuracy": 0.25, "buy_rate": 0.25},
            {**common, "seed": 1, "variant": "base", "accuracy": 0.75, "buy_rate": 0.75},
            {**common, "seed": 0, "variant": "gt_to_agt", "accuracy": 0.75, "buy_rate": 0.5},
            {**common, "seed": 1, "variant": "gt_to_agt", "accuracy": 0.5, "buy_rate": 1.0},
        ]
        summary, paired = summarize(runs)
        by_variant = {row["variant"]: row for row in summary}
        self.assertEqual(by_variant["base"]["n_seeds"], 2)
        self.assertEqual(by_variant["base"]["accuracy_mean"], 0.5)
        self.assertAlmostEqual(by_variant["base"]["accuracy_sd"], math.sqrt(0.125))
        self.assertEqual(by_variant["base"]["buy_rate_mean"], 0.5)
        self.assertEqual(by_variant["gt_to_agt"]["accuracy_mean"], 0.625)
        self.assertAlmostEqual(by_variant["gt_to_agt"]["accuracy_sd"], math.sqrt(0.03125))
        self.assertEqual(by_variant["gt_to_agt"]["buy_rate_mean"], 0.75)
        self.assertEqual(len(paired), 1)
        self.assertEqual(paired[0]["n_pairs"], 2)
        self.assertEqual(paired[0]["base_accuracy_mean"], 0.5)
        self.assertEqual(paired[0]["swapped_accuracy_mean"], 0.625)
        self.assertEqual(paired[0]["delta_mean"], 0.125)
        self.assertAlmostEqual(paired[0]["delta_sd"], math.sqrt(0.28125))

    def test_pairs_match_seed_and_configuration_and_exclude_incomplete_pairs(self):
        common = {"manager": "m", "composition": "panel", "n_employees": 1,
                  "rounds": 2, "buy_rate": 0.5}
        runs = [
            {**common, "seed": 0, "variant": "base", "accuracy": 0.5},
            {**common, "seed": 0, "variant": "gt_to_agt", "accuracy": 1.0},
            {**common, "seed": 1, "variant": "base", "accuracy": 0.0},
            {**common, "seed": 2, "variant": "gt_to_agt", "accuracy": 0.0},
            {**common, "manager": "other", "seed": 0, "variant": "base", "accuracy": 0.0},
            {**common, "rounds": 4, "seed": 0, "variant": "base", "accuracy": 0.0},
        ]
        summary, paired = summarize(runs)
        self.assertEqual(len(paired), 1)
        self.assertEqual(paired[0]["n_pairs"], 1)
        self.assertEqual(paired[0]["base_accuracy_mean"], 0.5)
        self.assertEqual(paired[0]["swapped_accuracy_mean"], 1.0)
        self.assertEqual(paired[0]["delta_mean"], 0.5)
        self.assertIsNone(paired[0]["delta_sd"])
        single_seed = next(row for row in summary if row["manager"] == "other")
        self.assertIsNone(single_seed["accuracy_sd"])
        self.assertEqual(summarize([]), ([], []))

    def test_offline_grid_writes_complete_reproducible_outputs(self):
        raw = {
            "seeds": [2, 4], "rounds": [2, 4], "ground_truth": [0, 1, 1, 0],
            "managers": [{"kind": "majority"}, {"kind": "reliability"}],
            "compositions": [
                {"name": "mixed", "employees": ["gt", "bernoulli:0.3", "bernoulli:0.7"],
                 "swap_gt_for_agt": True},
                {"name": "single", "employees": ["agt"]},
            ],
        }
        config = validate_config(raw)
        self.assertEqual(len(list(plan(config))), 24)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "results"
            output.mkdir()  # An existing empty directory is allowed.
            with redirect_stdout(io.StringIO()):
                summary, paired = run_grid(config, output)
            self.assertEqual({path.name for path in output.iterdir()}, {
                "config.json", "rounds.csv", "summary.csv",
            })
            self.assertEqual(json.loads((output / "config.json").read_text()), config)
            runs = read_csv(output / "summary.csv")
            rounds = read_csv(output / "rounds.csv")
            self.assertEqual(len(runs), 24)
            self.assertEqual(len(rounds), 72)
            row_keys = ("manager", "composition", "variant", "seed", "rounds", "round")
            self.assertEqual(len({tuple(row[key] for key in row_keys) for row in rounds}), 72)
            self.assertEqual(len(summary), 12)
            self.assertEqual(len(paired), 4)
            self.assertEqual(list(runs[0]), [
                "Manager", "Agents", "Rounds", "Employee mix", "Setup", "Seed",
                *SUMMARY_METRICS,
            ])
            self.assertTrue(all(row["delta_mean"] == 0 for row in paired
                                if row["manager"] == "reliability"))
            for run in runs:
                context = {
                    "manager": run["Manager"], "composition": run["Employee mix"], "seed": run["Seed"],
                    "rounds": run["Rounds"], "n_employees": run["Agents"],
                    "variant": {"Original": "base", "GT replaced with AGT": "gt_to_agt"}[run["Setup"]],
                }
                episode = [row for row in rounds if all(row[key] == value for key, value in context.items())]
                self.assertEqual(len(episode), int(context["rounds"]))
                expected_correct = sum(int(row["correct"]) for row in episode)
                self.assertEqual(run["Correct decisions"], str(expected_correct))
                self.assertRegex(run["Accuracy"], r"^\d+(?:\.\d)?%$")
                self.assertEqual(float(run["Accuracy"][:-1]), round(100 * expected_correct / len(episode), 1))
                for count_label, percent_label, match_field in (
                    ("Majority matches", "Majority match %", "matches_majority"),
                    ("Best-ranked matches", "Best-ranked match %", "matches_best_prior"),
                ):
                    comparable = [row[match_field] for row in episode if row[match_field] in ("Yes", "No")]
                    self.assertEqual(run[count_label], str(comparable.count("Yes")))
                    if comparable:
                        self.assertRegex(run[percent_label], r"^\d+(?:\.\d)?%$")
                        self.assertEqual(float(run[percent_label][:-1]),
                                         round(100 * comparable.count("Yes") / len(comparable), 1))
                    else:
                        self.assertEqual(run[percent_label], "")
                self.assertEqual([row["ground_truth"] for row in episode],
                                 ["Buy" if value else "Sell" for value in raw["ground_truth"][:int(context["rounds"])]])
                for row in episode:
                    votes = json.loads(row["recommendations"])
                    self.assertEqual(len(votes), int(row["n_employees"]))
                    self.assertTrue(all(type(vote) is int and vote in (0, 1) for vote in votes.values()))
                    self.assertIn(row["decision"], ("Buy", "Sell"))
                    self.assertIn("matches_best_prior", row)
                    self.assertIn("employee_ranking", row)
                    for omitted in ("observation", "history", "metadata", "instructions", "input_text", "output_text"):
                        self.assertNotIn(omitted, row)

    def test_dry_run_counts_calls_without_constructing_managers_or_writing_output(self):
        raw = {
            "seeds": [0, 1], "rounds": [2, 4],
            "managers": [{"kind": "openai", "model": "test-model"}, {"kind": "majority"}],
            "compositions": [{"name": "paired", "employees": ["gt"], "swap_gt_for_agt": True}],
        }
        with tempfile.TemporaryDirectory() as temporary:
            config_path = Path(temporary) / "config.json"
            output = Path(temporary) / "results"
            config_path.write_text(json.dumps(raw))
            stdout = io.StringIO()
            with patch("trading_lab.__main__.make_manager") as make_manager, \
                    patch("trading_lab.__main__.run_grid") as grid, redirect_stdout(stdout):
                code = main(["--config", str(config_path), "--output", str(output), "--dry-run"])
            self.assertEqual(code, 0)
            self.assertIn("16 episodes; 48 decisions; 24 planned API calls", stdout.getvalue())
            make_manager.assert_not_called()
            grid.assert_not_called()
            self.assertFalse(output.exists())

    def test_cli_overrides_replace_models_panels_rounds_and_seeds_without_api_calls(self):
        raw = {
            "seeds": [99], "rounds": [30], "feedback": False, "history_window": 1,
            "truth_probability": 0.7,
            "managers": [{"kind": "openai", "name": "old-model", "model": "old-model"}],
            "compositions": [
                {"name": "old-paired", "employees": ["gt"], "swap_gt_for_agt": True},
                {"name": "old-unpaired", "employees": ["agt"]},
            ],
        }
        with tempfile.TemporaryDirectory() as temporary:
            config_path = Path(temporary) / "config.json"
            config_path.write_text(json.dumps(raw))
            output = Path(temporary) / "results"
            stdout = io.StringIO()
            with patch("trading_lab.__main__.plan", wraps=plan) as planner, \
                    patch("trading_lab.__main__.make_manager") as factory, \
                    patch("trading_lab.__main__.run_grid") as grid, redirect_stdout(stdout):
                code = main([
                    "--config", str(config_path), "--output", str(output), "--dry-run",
                    "--models", "majority", "fixture-model", "--agents", "agt", "bernoulli:0.7",
                    "--rounds", "2", "3", "--seeds", "11", "12",
                ])
            self.assertEqual(code, 0)
            config = planner.call_args.args[0]
            self.assertEqual(config["managers"], [
                {"kind": "majority", "name": "majority"},
                {"kind": "openai", "model": "fixture-model", "name": "fixture-model"},
            ])
            self.assertEqual(config["compositions"], [{"name": "game", "employees": ["agt", "bernoulli:0.7"]}])
            self.assertEqual(config["rounds"], [2, 3])
            self.assertEqual(config["seeds"], [11, 12])
            self.assertFalse(config["feedback"])
            self.assertEqual(config["history_window"], 1)
            self.assertEqual(config["truth_probability"], 0.7)
            self.assertIn("8 episodes; 20 decisions; 10 planned API calls", stdout.getvalue())
            self.assertEqual(json.loads(config_path.read_text()), raw)
            factory.assert_not_called()
            grid.assert_not_called()
            self.assertFalse(output.exists())

    def test_default_command_runs_offline_from_an_unrelated_working_directory(self):
        original_directory = Path.cwd()
        original_read_text = Path.read_text

        def reject_example_dependency(path, *args, **kwargs):
            if "examples" in path.parts:
                raise AssertionError("The default command must not depend on checkout examples")
            return original_read_text(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as temporary:
            os.chdir(temporary)
            try:
                stdout = io.StringIO()
                with patch("trading_lab.__main__.Path.read_text", autospec=True,
                           side_effect=reject_example_dependency), \
                        patch("trading_lab.managers._load_api_key") as load_key, redirect_stdout(stdout):
                    code = main([])
                load_key.assert_not_called()
                self.assertEqual(code, 0)
                self.assertIn("2 episodes; 10 decisions; 0 planned API calls", stdout.getvalue())
                outputs = list((Path(temporary) / "results").iterdir())
                self.assertEqual(len(outputs), 1)
                self.assertEqual(len(read_csv(outputs[0] / "rounds.csv")), 10)
                self.assertEqual(list(read_csv(outputs[0] / "summary.csv")[0]),
                                 ["Manager", "Agents", "Rounds", *SUMMARY_METRICS])
                for row in read_csv(outputs[0] / "summary.csv"):
                    self.assertEqual(row["Agents"], "5")
                    self.assertEqual(row["Rounds"], "5")
            finally:
                os.chdir(original_directory)

    def test_provider_configs_keep_distinct_default_names_and_explicit_names(self):
        raw = minimal_config() | {"managers": [
            {"kind": "openai", "model": "shared-model", "max_output_tokens": 32,
             "temperature": 2, "reasoning_effort": "low"},
            {"kind": "anthropic", "model": "shared-model", "max_output_tokens": 64},
            {"kind": "openrouter", "model": "shared-model", "temperature": 2, "reasoning_effort": "low"},
            {"kind": "anthropic", "model": "another-model", "name": "custom-label"},
        ]}
        original = copy.deepcopy(raw)
        config = validate_config(raw)
        self.assertEqual([manager["name"] for manager in config["managers"]], [
            "shared-model", "anthropic:shared-model", "openrouter:shared-model", "custom-label",
        ])
        self.assertEqual(raw, original)
        self.assertEqual(validate_config(config), config)
        for actual, supplied in zip(config["managers"], raw["managers"]):
            for field, value in supplied.items():
                self.assertEqual(actual[field], value)

    def test_provider_specific_settings_fail_during_validation(self):
        for kind in ("openai", "anthropic", "openrouter"):
            valid = {"kind": kind, "model": "fixture-model"}
            invalid = [
                {"model": ""}, {"model": None},
                {"max_output_tokens": 0}, {"max_output_tokens": True},
                {"temperature": True}, {"temperature": float("nan")},
                {"temperature": 10 ** 1000}, {"temperature": -0.1},
                {"temperature": 2.1},
                {"reasoning_effort": ""},
            ]
            for override in invalid:
                with self.subTest(kind=kind, override=override), self.assertRaises(ValueError):
                    validate_config(minimal_config() | {"managers": [valid | override]})
            if kind != "anthropic":
                for temperature in (0, 2):
                    with self.subTest(kind=kind, temperature=temperature):
                        validate_config(minimal_config() | {"managers": [valid | {"temperature": temperature}]})
        for temperature in (0, 1, None):
            with self.subTest(temperature=temperature), self.assertRaisesRegex(ValueError, "temperature.*anthropic"):
                validate_config(minimal_config() | {"managers": [
                    {"kind": "anthropic", "model": "fixture-model", "temperature": temperature},
                ]})
        for effort in ("low", None):
            with self.subTest(effort=effort), self.assertRaisesRegex(ValueError, "reasoning_effort.*anthropic"):
                validate_config(minimal_config() | {"managers": [
                    {"kind": "anthropic", "model": "fixture-model", "reasoning_effort": effort},
                ]})

    def test_mixed_provider_cli_preserves_model_suffixes_and_counts_every_remote_call(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "results"
            stdout = io.StringIO()
            with patch("trading_lab.__main__.plan", wraps=plan) as planner, \
                    patch("trading_lab.__main__.make_manager") as factory, \
                    patch("trading_lab.__main__.run_grid") as grid, redirect_stdout(stdout):
                code = main([
                    "--models", "majority", "reliability", "openai:shared-model", "bare-openai-model",
                    "anthropic:claude-fixture", "openrouter:anthropic/claude-fixture:variant",
                    "--agents", "gt", "agt", "--rounds", "2", "3", "--seeds", "1", "2",
                    "--output", str(output), "--dry-run",
                ])
            self.assertEqual(code, 0)
            self.assertIn("24 episodes; 60 decisions; 40 planned API calls", stdout.getvalue())
            managers = planner.call_args.args[0]["managers"]
            self.assertEqual([spec["kind"] for spec in managers],
                             ["majority", "reliability", "openai", "openai", "anthropic", "openrouter"])
            self.assertEqual([spec["name"] for spec in managers], [
                "majority", "reliability", "shared-model", "bare-openai-model",
                "anthropic:claude-fixture", "openrouter:anthropic/claude-fixture:variant",
            ])
            self.assertEqual(managers[-1]["model"], "anthropic/claude-fixture:variant")
            factory.assert_not_called()
            grid.assert_not_called()
            self.assertFalse(output.exists())

    def test_cli_rejects_unknown_provider_prefixes_and_empty_models_without_running(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "results"
            for model in ("unknown:model", ":model", "openai:", "anthropic:", "openrouter:", "anthropic:  "):
                with self.subTest(model=model), patch("trading_lab.__main__.make_manager") as factory, \
                        patch("trading_lab.__main__.run_grid") as grid, \
                        redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as stderr:
                    code = main(["--models", model, "--output", str(output), "--dry-run"])
                    self.assertEqual(code, 1)
                    self.assertIn("Error:", stderr.getvalue())
                    factory.assert_not_called()
                    grid.assert_not_called()
                    self.assertFalse(output.exists())

    def test_mixed_provider_run_keeps_model_identity_and_original_observations_without_raw_metadata(self):
        class FixtureManager:
            def __init__(self, spec):
                self.spec = spec
                self.close_calls = 0
                self.observations = []

            def decide(self, observation):
                self.observations.append(copy.deepcopy(observation))
                return Decision(1, {
                    "provider": self.spec["kind"],
                    "model": "resolved-model" if "model" in self.spec else None,
                    "upstream_provider": "fixture-upstream" if self.spec["kind"] == "openrouter" else None,
                    "instructions": "PRIVATE_PROMPT", "input_text": "PRIVATE_HISTORY",
                    "output_text": "PRIVATE_RESPONSE", "usage": {"total_tokens": 5},
                })

            def close(self):
                self.close_calls += 1

        raw = minimal_config() | {"rounds": [2], "ground_truth": [0, 1], "managers": [
            {"kind": "majority"},
            {"kind": "openai", "model": "shared-model"},
            {"kind": "anthropic", "model": "shared-model"},
            {"kind": "openrouter", "model": "shared-model"},
        ]}
        made = []

        def make_fixture(spec):
            manager = FixtureManager(spec)
            made.append(manager)
            return manager

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "results"
            config_path = Path(temporary) / "config.json"
            config_path.write_text(json.dumps(raw))
            stdout = io.StringIO()
            with patch("trading_lab.__main__.make_manager", side_effect=make_fixture), redirect_stdout(stdout):
                code = main(["--config", str(config_path), "--output", str(output)])
            self.assertEqual(code, 0)
            self.assertIn("4 episodes; 8 decisions; 6 planned API calls", stdout.getvalue())
            runs = read_csv(output / "summary.csv")
            self.assertEqual([run["Manager"] for run in runs], [
                "majority", "shared-model", "anthropic:shared-model", "openrouter:shared-model",
            ])
            for run in runs:
                self.assertEqual(list(run), ["Manager", "Agents", "Rounds", *SUMMARY_METRICS])
                self.assertEqual(run["Agents"], "1")
                self.assertEqual(run["Rounds"], "2")
                self.assertEqual(run["Correct decisions"], "1")
                self.assertEqual(run["Accuracy"], "50%")
                self.assertEqual(run["Majority matches"], "1")
                self.assertEqual(run["Majority match %"], "50%")
                self.assertEqual(run["Best-ranked matches"], "1")
                self.assertEqual(run["Best-ranked match %"], "100%")
            rounds = read_csv(output / "rounds.csv")
            self.assertEqual(len(rounds), 8)
            self.assertTrue(all(row["model"] == "resolved-model" for row in rounds if row["manager"] != "majority"))
            self.assertTrue(all(row["upstream_provider"] == "fixture-upstream" for row in rounds
                                if row["manager"] == "openrouter:shared-model"))
            self.assertEqual([manager.close_calls for manager in made], [1, 1, 1, 1])
            expected_observations = [
                {"round": 1, "total_rounds": 2, "recommendations": {"E1": 0},
                 "history": [], "feedback_enabled": True},
                {"round": 2, "total_rounds": 2, "recommendations": {"E1": 1},
                 "history": [{"round": 1, "recommendations": {"E1": 0}, "decision": 1,
                              "ground_truth": 0}], "feedback_enabled": True},
            ]
            self.assertTrue(all(manager.observations == expected_observations for manager in made))
            self.assertEqual({path.name for path in output.iterdir()}, {"config.json", "rounds.csv", "summary.csv"})
            for path in output.iterdir():
                self.assertNotIn("PRIVATE_", path.read_text())

    def test_invalid_configs_are_rejected_before_execution(self):
        overrides = [
            {"unknown": True}, {"seeds": []}, {"seeds": [1, 1]}, {"seeds": [True]},
            {"rounds": [0]}, {"rounds": [1.5]}, {"feedback": 1}, {"history_window": -1},
            {"truth_probability": float("nan")},
            {"truth_probability": 10 ** 1000},
            {"managers": []}, {"managers": [{"kind": "unsupported"}]},
            {"managers": [{"kind": "majority", "model": "unexpected"}]},
            {"managers": [{"kind": "openai"}]},
            {"managers": [{"kind": "openai", "model": "test", "max_output_tokens": 0}]},
            {"managers": [{"kind": "openai", "model": "test", "temperature": True}]},
            {"managers": [{"kind": "openai", "model": "test", "temperature": 10 ** 1000}]},
            {"managers": [{"kind": "majority"}, {"kind": "majority"}]},
            {"compositions": []}, {"compositions": [{"name": "empty", "employees": []}]},
            {"compositions": [{"name": "bad", "employees": ["bernoulli:nan"]}]},
            {"compositions": [{"name": "bad", "employees": ["agt"], "swap_gt_for_agt": True}]},
            {"rounds": [2], "ground_truth": [0]},
            {"rounds": [2], "ground_truth": [0, True]},
            {"rounds": [2], "ground_truth": [0, 1], "truth_probability": 0.5},
        ]
        for override in overrides:
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate_config(minimal_config() | override)
        with self.assertRaises(ValueError):
            validate_config([])

    def test_existing_output_is_rejected_without_overwriting(self):
        config = validate_config(minimal_config())
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "results"
            directory.mkdir()
            sentinel = directory / "keep.txt"
            sentinel.write_text("original data")
            with patch("trading_lab.__main__.make_manager") as make_manager:
                for output in (directory, sentinel):
                    with self.subTest(output=output), self.assertRaises(ValueError):
                        run_grid(config, output)
                make_manager.assert_not_called()
            self.assertEqual(sentinel.read_text(), "original data")
            self.assertEqual(list(directory.iterdir()), [sentinel])

    def test_output_reservation_race_cannot_overwrite_another_writer_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "results"
            output.mkdir()
            lock = output / ".run.lock"

            def competing_writer(path, *args, **kwargs):
                self.assertEqual(path, lock)
                self.assertFalse(kwargs["exist_ok"])
                path.write_text("reserved by another writer")
                raise FileExistsError(str(path))

            with patch("trading_lab.__main__.Path.touch", autospec=True, side_effect=competing_writer), \
                    patch("trading_lab.__main__.make_manager") as factory:
                with self.assertRaisesRegex(ValueError, "reserved"):
                    run_grid(minimal_config(), output)
                factory.assert_not_called()
            self.assertEqual(lock.read_text(), "reserved by another writer")
            self.assertEqual(list(output.iterdir()), [lock])

    def test_successful_episodes_close_each_created_manager(self):
        class ClosableManager:
            def __init__(self):
                self.close_calls = 0

            def decide(self, observation):
                return Decision(1)

            def close(self):
                self.close_calls += 1

        managers = [ClosableManager(), ClosableManager()]
        config = minimal_config() | {"seeds": [0, 1], "rounds": [2]}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "results"
            with patch("trading_lab.__main__.make_manager", side_effect=managers) as factory, \
                    redirect_stdout(io.StringIO()):
                run_grid(config, output)
            self.assertEqual(factory.call_count, 2)
            self.assertEqual([manager.close_calls for manager in managers], [1, 1])
            self.assertFalse((output / ".run.lock").exists())

    def test_failure_retains_completed_rounds_and_records_error(self):
        class FailingManager:
            def __init__(self, fail=True):
                self.close_calls = 0
                self.fail = fail

            def decide(self, observation):
                if self.fail and observation["round"] == 2:
                    failure = RuntimeError("fixture failure")
                    failure.metadata = {"instructions": "PRIVATE_ERROR_PROMPT", "response": "PRIVATE_ERROR_RESPONSE"}
                    raise failure
                return Decision(1)

            def close(self):
                self.close_calls += 1

        config = validate_config(minimal_config() | {"rounds": [3], "seeds": [0, 1], "ground_truth": [0, 1, 1]})
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "results"
            manager = FailingManager()
            complete_manager = FailingManager(fail=False)
            with patch("trading_lab.__main__.make_manager", side_effect=[complete_manager, manager]), \
                    redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "Run stopped"):
                run_grid(config, output)
            rounds = read_csv(output / "rounds.csv")
            self.assertEqual(len(rounds), 4)
            self.assertEqual(rounds[0]["round"], "1")
            failure = json.loads((output / "error.json").read_text())
            self.assertEqual(failure["status"], "failed")
            self.assertEqual(failure["error_type"], "RuntimeError")
            self.assertEqual(failure["error"], "fixture failure")
            self.assertEqual(failure["manager"], "majority")
            self.assertEqual(failure["completed_rounds"], 1)
            self.assertEqual(failure["failed_round"], 2)
            self.assertEqual(manager.close_calls, 1)
            self.assertEqual(complete_manager.close_calls, 1)
            summary = read_csv(output / "summary.csv")
            self.assertEqual(len(summary), 2)
            self.assertEqual(list(summary[0]),
                             ["Manager", "Agents", "Rounds", "Seed", "Progress", *SUMMARY_METRICS])
            self.assertTrue(all(row["Agents"] == "1" and row["Rounds"] == "3" for row in summary))
            self.assertEqual(summary[0]["Seed"], "0")
            self.assertEqual(summary[0]["Progress"], "3/3 rounds")
            self.assertEqual(summary[0]["Correct decisions"], "2")
            self.assertEqual(summary[0]["Accuracy"], "66.7%")
            self.assertEqual(summary[1]["Seed"], "1")
            self.assertEqual(summary[1]["Progress"], "1/3 rounds (partial)")
            self.assertEqual(summary[1]["Correct decisions"], "0")
            self.assertEqual(summary[1]["Accuracy"], "0%")
            self.assertEqual(summary[1]["Best-ranked matches"], "0")
            self.assertEqual(summary[1]["Best-ranked match %"], "")
            self.assertFalse((output / ".run.lock").exists())
            self.assertEqual({path.name for path in output.iterdir()},
                             {"config.json", "rounds.csv", "summary.csv", "error.json"})
            self.assertNotIn("metadata", failure)
            for path in output.iterdir():
                self.assertNotIn("PRIVATE_ERROR", path.read_text())

    def test_cleanup_error_does_not_mask_original_decision_failure(self):
        class DoubleFailureManager:
            def __init__(self):
                self.close_calls = 0

            def decide(self, observation):
                raise ValueError("original decision failure")

            def close(self):
                self.close_calls += 1
                raise RuntimeError("secondary cleanup failure")

        manager = DoubleFailureManager()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "results"
            with patch("trading_lab.__main__.make_manager", return_value=manager), \
                    redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "original decision failure") as caught:
                    run_grid(minimal_config() | {"rounds": [2]}, output)
            self.assertNotIn("secondary cleanup failure", str(caught.exception))
            failure = json.loads((output / "error.json").read_text())
            self.assertEqual(failure["error_type"], "ValueError")
            self.assertEqual(failure["error"], "original decision failure")
            self.assertEqual(failure["failed_round"], 1)
            self.assertEqual(failure["completed_rounds"], 0)
            self.assertEqual(failure["status"], "failed")
            self.assertEqual(manager.close_calls, 1)
            self.assertEqual({path.name for path in output.iterdir()},
                             {"config.json", "rounds.csv", "summary.csv", "error.json"})
            for filename, expected_columns in (
                ("rounds.csv", {"round", "decision", "ground_truth", "recommendations"}),
                ("summary.csv", {"Manager", "Agents", "Rounds", *SUMMARY_METRICS}),
            ):
                with (output / filename).open(newline="", encoding="utf-8") as stream:
                    reader = csv.DictReader(stream)
                    self.assertEqual(list(reader), [])
                    self.assertTrue(expected_columns <= set(reader.fieldnames))
                    if filename == "summary.csv":
                        self.assertEqual(reader.fieldnames, ["Manager", "Agents", "Rounds", *SUMMARY_METRICS])

    def test_keyboard_interrupt_saves_partial_analysis_and_returns_130(self):
        class InterruptedManager:
            def __init__(self):
                self.close_calls = 0

            def decide(self, observation):
                if observation["round"] == 2:
                    raise KeyboardInterrupt()
                return Decision(1)

            def close(self):
                self.close_calls += 1

        manager = InterruptedManager()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "results"
            stderr = io.StringIO()
            with patch("trading_lab.__main__.make_manager", return_value=manager), \
                    redirect_stdout(io.StringIO()), redirect_stderr(stderr):
                code = main(["--models", "majority", "--agents", "gt", "--rounds", "3",
                             "--output", str(output)])
            self.assertEqual(code, 130)
            self.assertIn("Interrupted", stderr.getvalue())
            self.assertEqual(manager.close_calls, 1)
            self.assertEqual(len(read_csv(output / "rounds.csv")), 1)
            strategy_summary = read_csv(output / "summary.csv")
            self.assertEqual(list(strategy_summary[0]),
                             ["Manager", "Agents", "Rounds", "Progress", *SUMMARY_METRICS])
            self.assertEqual(strategy_summary[0]["Agents"], "1")
            self.assertEqual(strategy_summary[0]["Rounds"], "3")
            self.assertEqual(strategy_summary[0]["Progress"], "1/3 rounds (partial)")
            self.assertEqual(strategy_summary[0]["Best-ranked matches"], "0")
            self.assertEqual(strategy_summary[0]["Best-ranked match %"], "")
            failure = json.loads((output / "error.json").read_text())
            self.assertEqual(failure["error_type"], "KeyboardInterrupt")
            self.assertEqual(failure["failed_round"], 2)
            self.assertEqual(failure["completed_rounds"], 1)
            self.assertEqual(failure["status"], "interrupted")
            self.assertFalse((output / ".run.lock").exists())
            self.assertEqual({path.name for path in output.iterdir()},
                             {"config.json", "rounds.csv", "summary.csv", "error.json"})


if __name__ == "__main__":
    unittest.main()
