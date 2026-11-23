"""Offline contract tests for the LLM boundary; no SDK or API key required."""

import copy
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from trading_lab.managers import (
    AnthropicManager, ManagerError, OpenAIManager, OpenRouterManager,
    _load_api_key, build_round_prompt, build_system_prompt, make_manager,
)


def response(**overrides):
    fields = {
        "status": "completed",
        "id": "resp_test",
        "model": "resolved-model-snapshot",
        "output_text": "Buy",
        "output": [],
        "usage": SimpleNamespace(input_tokens=100, output_tokens=5, total_tokens=105),
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


class FakeResponses:
    def __init__(self, result=None, error=None):
        self.result = result if result is not None else response()
        self.error = error
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        if self.error is not None:
            raise self.error
        return self.result


class OpenAIManagerTests(unittest.TestCase):
    def setUp(self):
        self.observation = {
            "round": 2,
            "total_rounds": 10,
            "recommendations": {"E1": 0, "E2": 1},
            "history": [
                {
                    "round": 1,
                    "recommendations": {"E1": 1, "E2": 0},
                    "decision": 1,
                    "ground_truth": 0,
                }
            ],
            "feedback_enabled": True,
        }

    def manager(self, result=None, error=None, **spec):
        responses = FakeResponses(result, error)
        manager = OpenAIManager(
            {"kind": "openai", "model": "requested-model", **spec},
            client=SimpleNamespace(responses=responses),
        )
        return manager, responses

    def test_request_contains_only_supplied_observation_and_generic_instructions(self):
        manager, responses = self.manager(name="private_gt_composition")
        original = copy.deepcopy(self.observation)
        decision = manager.decide(self.observation)
        request = responses.requests[0]
        prompt = request["input"]
        self.assertEqual(decision.metadata["input_text"], prompt)
        self.assertEqual(decision.metadata["instructions"], request["instructions"])
        self.assertIn(
            "Previous rounds:\nRound 1:\nEmployee recommendations:\n"
            "E1: Buy\nE2: Sell\nYour decision: Buy\nOptimal choice: Sell",
            prompt,
        )
        past, current = prompt.split("\n\nRound 2\n", 1)
        self.assertIn("Optimal choice: Sell", past)
        self.assertEqual(
            current,
            "Employee recommendations:\nE1: Sell\nE2: Buy\n\n"
            "Respond with only Buy or Sell, with no explanation or additional text.",
        )
        self.assertNotIn("Optimal choice:", current)
        self.assertNotIn("ground_truth", prompt)
        self.assertNotIn("private_gt_composition", json.dumps(request))
        self.assertEqual(request["instructions"], build_system_prompt(2, 10))
        self.assertIn(
            "You are a manager of 2 employees who provide stock recommendations over 10 rounds of stock market decisions.",
            request["instructions"],
        )
        for round_content in ("E1", "Employee recommendations:", "Previous rounds:", "Your decision:"):
            self.assertNotIn(round_content, request["instructions"])
        self.assertEqual(self.observation, original)
        self.assertFalse(request["store"])
        self.assertNotIn("text", request)

    def test_feedback_off_does_not_introduce_truth_into_input(self):
        for include_historical_truth in (False, True):
            with self.subTest(include_historical_truth=include_historical_truth):
                observation = copy.deepcopy(self.observation)
                observation["feedback_enabled"] = False
                if not include_historical_truth:
                    del observation["history"][0]["ground_truth"]
                manager, responses = self.manager()
                manager.decide(observation)
                prompt = responses.requests[0]["input"]
                self.assertNotIn("Optimal choice:", prompt)
                self.assertNotIn("ground_truth", prompt)
                self.assertIn("E1: Buy\nE2: Sell\nYour decision: Buy", prompt)
                self.assertIn("You will not be told", responses.requests[0]["instructions"])

    def test_first_round_has_explicit_employee_recommendations_and_no_outcome(self):
        observation = copy.deepcopy(self.observation)
        observation["round"] = 1
        observation["history"] = []
        manager, responses = self.manager()
        manager.decide(observation)
        prompt = responses.requests[0]["input"]
        self.assertIn("Previous rounds:\nNo previous rounds available.", prompt)
        self.assertIn("Round 1\nEmployee recommendations:\nE1: Sell\nE2: Buy", prompt)
        self.assertNotIn("Optimal choice:", prompt)
        self.assertNotIn("Your decision:", prompt)

    def test_accepts_both_binary_actions_and_retains_response_metadata(self):
        for output, action in (("Sell", 0), ("Buy", 1), (" \nBuy\t ", 1), ("\tSell\n", 0)):
            with self.subTest(output=output):
                manager, _ = self.manager(response(output_text=output))
                decision = manager.decide(self.observation)
                self.assertIs(type(decision.action), int)
                self.assertEqual(decision.action, action)
                self.assertEqual(decision.metadata["response_id"], "resp_test")
                self.assertEqual(decision.metadata["model"], "resolved-model-snapshot")
                self.assertEqual(decision.metadata["usage"]["total_tokens"], 105)
                self.assertEqual(decision.metadata["output_text"], output)

    def test_malformed_decisions_raise_with_response_metadata(self):
        malformed = [
            "", " \n\t", None, "null", "[]", "{}", "0", "1", 0, 1,
            "buy", "sell", "BUY", "SELL", "Buy.", '"Buy"', "'Sell'",
            "I recommend Buy", "Sell because the employees recommend it.",
            "Buy\nSell", "```\nBuy\n```", '{"action":1}', '{"action":"Buy"}',
        ]
        for output in malformed:
            with self.subTest(output=output):
                manager, responses = self.manager(response(output_text=output))
                with self.assertRaises(ManagerError) as caught:
                    manager.decide(self.observation)
                self.assertEqual(caught.exception.metadata["response_id"], "resp_test")
                self.assertEqual(caught.exception.metadata["output_text"], output)
                self.assertEqual(caught.exception.metadata["input_text"], responses.requests[0]["input"])

    def test_refusal_raises_even_if_output_text_contains_a_valid_action(self):
        result = response(output=[SimpleNamespace(content=[SimpleNamespace(type="refusal")])])
        manager, _ = self.manager(result)
        with self.assertRaisesRegex(ManagerError, "refused") as caught:
            manager.decide(self.observation)
        self.assertEqual(caught.exception.metadata["response_id"], "resp_test")

    def test_incomplete_response_cannot_be_counted_as_a_decision(self):
        manager, endpoint = self.manager(response(
            status="incomplete", incomplete_details=SimpleNamespace(reason="max_output_tokens")
        ))
        with self.assertRaisesRegex(ManagerError, "not completed") as caught:
            manager.decide(self.observation)
        self.assertEqual(caught.exception.metadata["status"], "incomplete")
        self.assertEqual(caught.exception.metadata["incomplete_reason"], "max_output_tokens")
        self.assertEqual(caught.exception.metadata["usage"]["input_tokens"], 100)
        self.assertEqual(len(endpoint.requests), 1)

    def test_output_cap_retry_preserves_every_other_request_setting(self):
        manager, endpoint = self.manager(max_output_tokens=2048, retry_max_output_tokens=8192,
                                         reasoning_effort="low", temperature=0)
        endpoint.create = Mock(side_effect=[
            response(status="incomplete", incomplete_details={"reason": "max_output_tokens"}),
            response(id="resp_retry", output_text="Sell"),
        ])
        original = copy.deepcopy(self.observation)
        decision = manager.decide(self.observation)
        first, second = [call.kwargs for call in endpoint.create.call_args_list]
        self.assertEqual(first["max_output_tokens"], 2048)
        self.assertEqual(second, {**first, "max_output_tokens": 8192})
        self.assertNotIn("retry_max_output_tokens", first)
        self.assertEqual(decision.action, 0)
        self.assertTrue(decision.metadata["output_retry"])
        self.assertEqual(decision.metadata["response_id"], "resp_retry")
        self.assertEqual(self.observation, original)

    def test_output_cap_retry_ignores_completed_refused_other_incomplete_and_errors(self):
        refusal = [{"content": [{"type": "refusal"}]}]
        cases = [
            (response(), None, True),
            (response(output_text="Buy because..."), None, False),
            (response(output=refusal), None, False),
            (response(status="incomplete", incomplete_details={"reason": "max_output_tokens"},
                      output=refusal), None, False),
            (response(status="incomplete", incomplete_details={"reason": "content_filter"}), None, False),
            (response(status="failed", incomplete_details={"reason": "max_output_tokens"}), None, False),
            (None, RuntimeError("fixture failure"), False),
        ]
        for index, (result, error, valid) in enumerate(cases):
            with self.subTest(case=index):
                manager, endpoint = self.manager(result, error=error, retry_max_output_tokens=8192)
                if valid:
                    decision = manager.decide(self.observation)
                    self.assertNotIn("output_retry", decision.metadata)
                else:
                    with self.assertRaises(ManagerError):
                        manager.decide(self.observation)
                self.assertEqual(len(endpoint.requests), 1)

    def test_output_cap_retry_is_bounded_even_when_second_attempt_fails(self):
        exhausted = response(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
        for second in (exhausted, response(output=[{"content": [{"type": "refusal"}]}]),
                       response(output_text="invalid"), RuntimeError("fixture failure")):
            with self.subTest(second=type(second).__name__):
                manager, endpoint = self.manager(retry_max_output_tokens=8192)
                endpoint.create = Mock(side_effect=[exhausted, second, response()])
                with self.assertRaises(ManagerError):
                    manager.decide(self.observation)
                self.assertEqual(endpoint.create.call_count, 2)

    def test_output_retry_configuration_is_openai_only_and_strictly_larger(self):
        from trading_lab.__main__ import validate_config

        def configured(spec):
            return validate_config({"managers": [spec],
                                    "compositions": [{"name": "fixture", "employees": ["gt"]}]})

        for cap in (None, True, 8192.0, "8192", -1, 0, 2048):
            spec = {"kind": "openai", "model": "requested-model", "max_output_tokens": 2048,
                    "retry_max_output_tokens": cap}
            with self.subTest(cap=cap), patch("trading_lab.managers._load_api_key") as load_key:
                with self.assertRaisesRegex(ManagerError, "retry_max_output_tokens"):
                    OpenAIManager(spec)
                with self.assertRaisesRegex(ValueError, "retry_max_output_tokens"):
                    configured(spec)
                load_key.assert_not_called()
        for kind, manager_class in (("anthropic", AnthropicManager), ("openrouter", OpenRouterManager),
                                    ("majority", None), ("reliability", None)):
            spec = {"kind": kind, "retry_max_output_tokens": 8192}
            if manager_class:
                spec["model"] = "requested-model"
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(ValueError, "only supported for openai"):
                    configured(spec)
                if manager_class:
                    with self.assertRaisesRegex(ManagerError, "only supported for OpenAI"):
                        manager_class(spec, client=Mock())
        accepted = configured({"kind": "openai", "model": "requested-model", "retry_max_output_tokens": 8192})
        self.assertEqual(accepted["managers"][0]["retry_max_output_tokens"], 8192)
        with self.assertRaisesRegex(ValueError, "greater than max_output_tokens"):
            configured({"kind": "openai", "model": "requested-model", "retry_max_output_tokens": 4096})

    def test_api_exception_is_explicit_and_does_not_copy_raw_error_text(self):
        error = RuntimeError("sensitive raw HTTP body")
        error.status_code = 429
        manager, _ = self.manager(error=error)
        with self.assertRaisesRegex(ManagerError, "OpenAI request failed") as caught:
            manager.decide(self.observation)
        self.assertEqual(caught.exception.metadata["error_type"], "RuntimeError")
        self.assertEqual(caught.exception.metadata["status_code"], 429)
        self.assertEqual(caught.exception.metadata["provider"], "openai")
        self.assertEqual(caught.exception.metadata["input_text"], build_round_prompt(self.observation))
        self.assertNotIn("sensitive", str(caught.exception))
        self.assertNotIn("sensitive", json.dumps(caught.exception.metadata))

    def test_explicit_options_are_forwarded_including_zero_temperature(self):
        manager, responses = self.manager(
            max_output_tokens=2000, reasoning_effort="low", temperature=0
        )
        manager.decide(self.observation)
        request = responses.requests[0]
        self.assertEqual(request["max_output_tokens"], 2000)
        self.assertEqual(request["reasoning"], {"effort": "low"})
        self.assertEqual(request["temperature"], 0)

    def test_defaults_omit_optional_settings_and_do_not_chain_responses(self):
        manager, responses = self.manager()
        manager.decide(self.observation)
        manager.decide(self.observation)
        self.assertEqual(responses.requests[0], responses.requests[1])
        request = responses.requests[0]
        self.assertEqual(request["max_output_tokens"], 4096)
        for setting in ("reasoning", "temperature", "previous_response_id"):
            self.assertNotIn(setting, request)
        longer_horizon = {**self.observation, "total_rounds": 20}
        manager.decide(longer_horizon)
        updated_request = responses.requests[2]
        self.assertEqual(updated_request["input"], request["input"])
        self.assertNotEqual(updated_request["instructions"], request["instructions"])
        self.assertEqual(updated_request["instructions"], build_system_prompt(2, 20))
        self.assertIn("over 20 rounds of stock market decisions.", updated_request["instructions"])

    def test_missing_api_key_fails_before_sdk_initialization(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": " "}), \
                patch("trading_lab.managers.Path.read_text", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(ManagerError, "Set OPENAI_API_KEY"):
                OpenAIManager({"model": "requested-model"})

    def test_environment_key_takes_precedence_without_reading_dotenv(self):
        factory = Mock()
        with patch.dict(os.environ, {"OPENAI_API_KEY": "environment-test-key"}), \
                patch("trading_lab.managers.Path.read_text") as read_text, \
                patch.dict("sys.modules", {"openai": SimpleNamespace(OpenAI=factory)}):
            OpenAIManager({"model": "requested-model"})
        read_text.assert_not_called()
        factory.assert_called_once_with(api_key="environment-test-key", timeout=60.0, max_retries=2)

    def test_working_directory_dotenv_supports_quotes_and_comments_without_expansion(self):
        cases = [
            ("fixture-test-key", "fixture-test-key"),
            ('"fixture-test-key" # comment', "fixture-test-key"),
            ("'fixture-test-key'", "fixture-test-key"),
            ("'$(no-shell-execution)'", "$(no-shell-execution)"),
        ]
        for value, expected_key in cases:
            with self.subTest(value=value):
                factory = Mock()
                contents = f"OTHER_VARIABLE=ignored\n# ignored\nOPENAI_API_KEY={value}\n"
                working_directory = Path("/fixture/experiment-run")
                with patch.dict(os.environ, {"OPENAI_API_KEY": ""}), \
                        patch("trading_lab.managers.Path.cwd", return_value=working_directory), \
                        patch("trading_lab.managers.Path.read_text", autospec=True, return_value=contents) as read_text, \
                        patch.dict("sys.modules", {"openai": SimpleNamespace(OpenAI=factory)}):
                    OpenAIManager({"model": "requested-model"})
                read_text.assert_called_once_with(working_directory / ".env", encoding="utf-8")
                factory.assert_called_once_with(api_key=expected_key, timeout=60.0, max_retries=2)

    def test_malformed_dotenv_values_fail_without_exposing_contents(self):
        for value in ('"sensitive-test-key', "sensitive-test-key extra", '""', "# empty"):
            with self.subTest(value=value), patch.dict(os.environ, {"OPENAI_API_KEY": ""}), \
                    patch("trading_lab.managers.Path.read_text", return_value=f"OPENAI_API_KEY={value}\n"):
                with self.assertRaisesRegex(ManagerError, "Malformed OPENAI_API_KEY") as caught:
                    OpenAIManager({"model": "requested-model"})
                self.assertNotIn("sensitive-test-key", str(caught.exception))
                self.assertEqual(caught.exception.metadata, {})

    def test_injected_client_does_not_load_credentials(self):
        with patch("trading_lab.managers._load_api_key") as load_key:
            manager, _ = self.manager()
            manager.decide(self.observation)
        load_key.assert_not_called()

    def test_missing_sdk_identifies_project_extra(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-test-key"}):
            with patch.dict("sys.modules", {"openai": None}):
                with self.assertRaises(ManagerError) as caught:
                    OpenAIManager({"model": "requested-model"})
                self.assertIn("python3 -m pip install '.[openai]'", str(caught.exception))

    def test_invalid_temperatures_fail_before_loading_credentials(self):
        for temperature in (10 ** 1000, -(10 ** 1000), float("nan"), float("inf"), True):
            with self.subTest(temperature=temperature), \
                    patch("trading_lab.managers._load_api_key") as load_key:
                with self.assertRaisesRegex(ManagerError, "temperature"):
                    OpenAIManager({"model": "requested-model", "temperature": temperature})
                load_key.assert_not_called()

    def test_close_releases_owned_client_once(self):
        client = Mock()
        factory = Mock(return_value=client)
        with patch("trading_lab.managers._load_api_key", return_value="fixture-key"), \
                patch.dict("sys.modules", {"openai": SimpleNamespace(OpenAI=factory)}):
            manager = OpenAIManager({"model": "requested-model"})
        manager.close()
        manager.close()
        client.close.assert_called_once_with()

    def test_close_does_not_close_injected_client(self):
        client = Mock()
        manager = OpenAIManager({"model": "requested-model"}, client=client)
        manager.close()
        manager.close()
        client.close.assert_not_called()


def anthropic_response(text="Buy", **overrides):
    return {"id": "msg_fixture", "type": "message", "role": "assistant", "model": "resolved-model",
            "stop_reason": "end_turn", "stop_sequence": None,
            "content": [{"type": "text", "text": text}],
            "usage": {"input_tokens": 90, "output_tokens": 5,
                      "cache_creation_input_tokens": 5, "cache_read_input_tokens": 5}, **overrides}


def router_response(text="Buy", **overrides):
    return {"id": "gen_fixture", "object": "chat.completion", "created": 0, "model": "resolved-model",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}, **overrides}


class ProviderManagerTests(unittest.TestCase):
    def setUp(self):
        self.observation = {
            "round": 2, "total_rounds": 5, "feedback_enabled": True,
            "recommendations": {"E1": 1, "E2": 0},
            "history": [{"round": 1, "recommendations": {"E1": 0, "E2": 1},
                         "decision": 1, "ground_truth": 0}],
        }

    def manager(self, provider, result=None, error=None, **spec):
        factory = anthropic_response if provider == "anthropic" else router_response
        endpoint = FakeResponses(result if result is not None else factory(), error)
        client = (SimpleNamespace(messages=endpoint) if provider == "anthropic"
                  else SimpleNamespace(chat=SimpleNamespace(completions=endpoint)))
        manager_class = AnthropicManager if provider == "anthropic" else OpenRouterManager
        return manager_class({"model": "requested-model", **spec}, client=client), endpoint

    def test_all_providers_send_identical_prompt_text_and_normalize_metadata(self):
        openai_endpoint = FakeResponses()
        OpenAIManager({"model": "requested-model"}, client=SimpleNamespace(responses=openai_endpoint)).decide(self.observation)
        expected = openai_endpoint.requests[0]
        for provider in ("anthropic", "openrouter"):
            with self.subTest(provider=provider):
                result = router_response(provider="fixture-upstream") if provider == "openrouter" else None
                manager, endpoint = self.manager(provider, result)
                decision = manager.decide(self.observation)
                request = endpoint.requests[0]
                if provider == "anthropic":
                    self.assertEqual(request["system"], expected["instructions"])
                    self.assertEqual(request["messages"], [{"role": "user", "content": expected["input"]}])
                else:
                    self.assertEqual(request["messages"], [
                        {"role": "system", "content": expected["instructions"]},
                        {"role": "user", "content": expected["input"]},
                    ])
                self.assertEqual(decision.metadata["instructions"], expected["instructions"])
                self.assertEqual(decision.metadata["input_text"], expected["input"])
                self.assertEqual(decision.metadata["provider"], provider)
                self.assertEqual(decision.metadata["model"], "resolved-model")
                self.assertEqual(decision.metadata["usage"]["input_tokens"], 100)
                self.assertEqual(decision.metadata["usage"]["total_tokens"], 105)
                if provider == "openrouter":
                    self.assertEqual(decision.metadata["upstream_provider"], "fixture-upstream")
                self.assertNotIn("temperature", request)
                self.assertNotIn("extra_body", request)

    def test_provider_decisions_accept_only_literal_buy_or_sell(self):
        for provider, factory in (("anthropic", anthropic_response), ("openrouter", router_response)):
            for text, action in (("Buy", 1), ("Sell", 0), (" \nSell\t", 0)):
                with self.subTest(provider=provider, text=text):
                    manager, _ = self.manager(provider, factory(text))
                    self.assertEqual(manager.decide(self.observation).action, action)
            for text in (None, "buy", "Buy.", "I choose Buy", '{"action":1}', 1):
                with self.subTest(provider=provider, invalid=text):
                    manager, _ = self.manager(provider, factory(text))
                    with self.assertRaises(ManagerError) as caught:
                        manager.decide(self.observation)
                    self.assertEqual(caught.exception.metadata["provider"], provider)

    def test_incomplete_refused_and_tool_responses_never_become_decisions(self):
        cases = [("anthropic", anthropic_response(stop_reason=reason)) for reason in
                 (None, "max_tokens", "tool_use", "refusal", "pause_turn", "stop_sequence", "model_context_window_exceeded")]
        cases += [("anthropic", anthropic_response(content=[{"type": "text", "text": "Buy"}, {"type": "tool_use"}]))]
        for reason in (None, "length", "tool_calls", "content_filter", "error"):
            result = router_response()
            result["choices"][0]["finish_reason"] = reason
            cases.append(("openrouter", result))
        for field, value in (("refusal", "refused"), ("tool_calls", [{"type": "function"}]),
                             ("function_call", {"name": "tool"}), ("role", "user")):
            result = router_response()
            result["choices"][0]["message"][field] = value
            cases.append(("openrouter", result))
        cases += [("openrouter", router_response(choices=[])),
                  ("openrouter", router_response(choices=router_response()["choices"] * 2)),
                  ("openrouter", router_response(error={"message": "sensitive-upstream-message"}))]
        for provider, result in cases:
            with self.subTest(provider=provider, result=result):
                manager, _ = self.manager(provider, result)
                with self.assertRaises(ManagerError) as caught:
                    manager.decide(self.observation)
                self.assertEqual(caught.exception.metadata["provider"], provider)
                self.assertEqual(caught.exception.metadata["input_text"], build_round_prompt(self.observation))
                self.assertNotIn("sensitive-upstream-message", str(caught.exception))

    def test_provider_settings_are_mapped_or_rejected_before_credentials(self):
        manager, endpoint = self.manager("openrouter", temperature=0, reasoning_effort="low", max_output_tokens=2000)
        manager.decide(self.observation)
        self.assertEqual(endpoint.requests[0]["extra_body"], {"reasoning": {"effort": "low"}})
        self.assertEqual(endpoint.requests[0]["max_tokens"], 2000)
        self.assertEqual(endpoint.requests[0]["temperature"], 0)
        for setting in ({"temperature": 0}, {"temperature": None},
                        {"reasoning_effort": "low"}, {"reasoning_effort": None}):
            with self.subTest(setting=setting), patch("trading_lab.managers._load_api_key") as load_key:
                with self.assertRaises(ManagerError):
                    AnthropicManager({"model": "requested-model", **setting})
                load_key.assert_not_called()

    def test_provider_keys_are_isolated_in_environment_and_dotenv(self):
        variables = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY")
        keys = dict(zip(variables, ("openai-fixture", "anthropic-fixture", "router-fixture")))
        for variable in variables:
            with self.subTest(variable=variable), patch.dict(os.environ, keys):
                with patch("trading_lab.managers.Path.read_text") as reader:
                    self.assertEqual(_load_api_key(variable), keys[variable])
                    reader.assert_not_called()
                with patch.dict(os.environ, {variable: ""}), \
                        patch("trading_lab.managers.Path.read_text", return_value=f'{variable}="file-fixture" # comment\n'):
                    self.assertEqual(_load_api_key(variable), "file-fixture")
                with patch.dict(os.environ, {variable: ""}), \
                        patch("trading_lab.managers.Path.read_text", return_value="\n".join(
                            f"{other}={value}" for other, value in keys.items() if other != variable)):
                    with self.assertRaisesRegex(ManagerError, variable):
                        _load_api_key(variable)

    def test_provider_factories_use_correct_keys_endpoint_and_owned_client_cleanup(self):
        for kind, manager_class, module, factory_name, variable in (
            ("anthropic", AnthropicManager, "anthropic", "Anthropic", "ANTHROPIC_API_KEY"),
            ("openrouter", OpenRouterManager, "openai", "OpenAI", "OPENROUTER_API_KEY"),
        ):
            with self.subTest(kind=kind):
                client = Mock()
                factory = Mock(return_value=client)
                with patch("trading_lab.managers._load_api_key", return_value="fixture-key") as load_key, \
                        patch.dict("sys.modules", {module: SimpleNamespace(**{factory_name: factory})}):
                    manager = make_manager({"kind": kind, "model": "requested-model"})
                self.assertIsInstance(manager, manager_class)
                load_key.assert_called_once_with(variable)
                expected = {"api_key": "fixture-key", "timeout": 60.0, "max_retries": 2}
                if kind == "openrouter":
                    expected["base_url"] = "https://openrouter.ai/api/v1"
                factory.assert_called_once_with(**expected)
                manager.close()
                manager.close()
                client.close.assert_called_once_with()
                injected = Mock()
                with patch("trading_lab.managers._load_api_key") as load_key:
                    manager_class({"model": "requested-model"}, client=injected).close()
                    load_key.assert_not_called()
                injected.close.assert_not_called()

    def test_provider_api_errors_are_sanitized_and_missing_sdks_identify_extra(self):
        for provider, manager_class, module in (("anthropic", AnthropicManager, "anthropic"),
                                                 ("openrouter", OpenRouterManager, "openai")):
            with self.subTest(provider=provider):
                error = RuntimeError("sensitive HTTP body")
                error.status_code = 401
                manager, _ = self.manager(provider, error=error)
                with self.assertRaises(ManagerError) as caught:
                    manager.decide(self.observation)
                self.assertEqual(caught.exception.metadata["status_code"], 401)
                self.assertNotIn("sensitive", str(caught.exception))
                self.assertNotIn("sensitive", json.dumps(caught.exception.metadata))
                with patch("trading_lab.managers._load_api_key", return_value="fixture-key"), \
                        patch.dict("sys.modules", {module: None}):
                    with self.assertRaises(ManagerError) as missing:
                        manager_class({"model": "requested-model"})
                self.assertIn(f".[{provider}]", str(missing.exception))

    def test_actual_sdk_requests_use_expected_transport_without_network(self):
        for provider in ("anthropic", "openrouter"):
            with self.subTest(provider=provider):
                try:
                    sdk = importlib.import_module("anthropic" if provider == "anthropic" else "openai")
                    if provider == "anthropic":
                        base = importlib.import_module("anthropic._base_client")
                        transport = getattr(base, "httpx2", None) or getattr(base, "httpx")
                    else:
                        transport = importlib.import_module("httpx")
                except ImportError:
                    continue  # Optional dependencies are absent in baseline-only installations.
                requests = []

                def handler(request):
                    requests.append(request)
                    payload = anthropic_response("Sell") if provider == "anthropic" else router_response("Sell")
                    return transport.Response(200, json=payload)

                http_client = transport.Client(transport=transport.MockTransport(handler))
                if provider == "anthropic":
                    client = sdk.Anthropic(api_key="fixture-key", http_client=http_client, max_retries=0)
                    manager = AnthropicManager({"model": "claude-test", "max_output_tokens": 123}, client=client)
                else:
                    client = sdk.OpenAI(api_key="fixture-key", base_url="https://openrouter.ai/api/v1",
                                        http_client=http_client, max_retries=0)
                    manager = OpenRouterManager({"model": "vendor/test", "max_output_tokens": 123,
                                                 "reasoning_effort": "low"}, client=client)
                try:
                    self.assertEqual(manager.decide(self.observation).action, 0)
                finally:
                    client.close()
                self.assertEqual(len(requests), 1)
                request = requests[0]
                body = json.loads(request.content)
                self.assertEqual(body["max_tokens"], 123)
                if provider == "anthropic":
                    self.assertEqual(request.url.path, "/v1/messages")
                    if int(sdk.__version__.split(".")[0]) >= 2:
                        self.assertEqual(request.headers["authorization"], "Bearer fixture-key")
                    else:
                        self.assertEqual(request.headers["x-api-key"], "fixture-key")
                    self.assertNotIn("temperature", body)
                    self.assertEqual(body["system"], build_system_prompt(2, 5))
                else:
                    self.assertEqual(str(request.url), "https://openrouter.ai/api/v1/chat/completions")
                    self.assertEqual(request.headers["authorization"], "Bearer fixture-key")
                    self.assertEqual(body["reasoning"], {"effort": "low"})


if __name__ == "__main__":
    unittest.main()
