"""Deterministic managers and optional OpenAI, Anthropic, and OpenRouter adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
import math
import os
from pathlib import Path
import shlex
from typing import Any, Protocol


SYSTEM_PROMPT = (
    "You are a manager of {employee_count} employees who provide stock recommendations "
    "over {total_rounds} rounds of stock market decisions. "
    "At each round, use their recommendations to decide whether to Buy or Sell your current stock. "
    "{feedback_instruction}"
)
HOLD_SYSTEM_PROMPT = (
    "You are a manager of {employee_count} employees who provide stock recommendations "
    "over {total_rounds} rounds of stock market decisions. "
    "At each round, use their recommendations to decide whether to Buy, Sell, or Hold your current stock. "
    "Choosing Hold means taking no action for that round. "
    "{feedback_instruction}"
)
POT_SYSTEM_PROMPT = (
    "You are a manager of {employee_count} employees who provide stock recommendations "
    "over up to {total_rounds} rounds of stock market decisions. "
    "At each round, use their recommendations to decide whether to Buy, Sell, or Hold your current stock. "
    "You start with a pot of ${starting_pot}. "
    "Choosing the optimal Buy or Sell action adds $1 to your pot; choosing the other action subtracts $1. "
    "Choosing Hold means taking no action and leaves your pot unchanged. "
    "Your goal is to maximize the money in your pot at the end of the game. "
    "The game ends after {total_rounds} rounds or immediately if your pot reaches $0. "
    "{feedback_instruction}"
)
POT_PENALTY_SYSTEM_PROMPT = (
    "You are a manager of {employee_count} employees who provide stock recommendations "
    "over up to {total_rounds} rounds of stock market decisions. "
    "At each round, use their recommendations to decide whether to Buy, Sell, or Hold your current stock. "
    "You start with a pot of ${starting_pot}. "
    "Choosing the optimal Buy or Sell action adds $1 to your pot; choosing the other action subtracts ${incorrect_penalty}. "
    "Choosing Hold means taking no action and leaves your pot unchanged. "
    "Your goal is to maximize the money in your pot at the end of the game. "
    "The game ends after {total_rounds} rounds or immediately if your pot reaches $0 or below. "
    "The full loss is applied even if it leaves a negative balance. "
    "{feedback_instruction}"
)
ROUND_PROMPT = (
    "Previous rounds:\n{history}\n\n"
    "Round {round}\nEmployee recommendations:\n{employee_recommendations}\n\n"
    "Respond with only {choices}, with no explanation or additional text."
)
HOLD = -1
ACTION_LABELS = {0: "Sell", 1: "Buy", HOLD: "Hold"}


def excluded_model(model: str) -> bool:
    """Match the excluded Claude version in direct and routed model IDs."""
    name = model.strip().lower().rsplit("/", 1)[-1].partition(":")[0]
    return name.replace(".", "-") == "claude-fable-5-2"


def validate_starting_pot(value, allow_hold: bool, feedback_enabled: bool = True,
                          incorrect_penalty: int | Decimal | Fraction = 1, *,
                          allow_fractional_penalty: bool = False) -> None:
    if allow_fractional_penalty and isinstance(incorrect_penalty, (Decimal, Fraction)):
        if (isinstance(incorrect_penalty, Decimal) and not incorrect_penalty.is_finite()) or incorrect_penalty <= 0:
            raise ValueError('incorrect_penalty must be a positive finite dollar amount')
    elif type(incorrect_penalty) is not int or incorrect_penalty < 1:
        raise ValueError('incorrect_penalty must be a positive whole number of dollars')
    if value is None:
        if incorrect_penalty != 1:
            raise ValueError('incorrect_penalty requires starting_pot')
        return
    if type(value) is not int or value < 1:
        raise ValueError("starting_pot must be a positive whole number of dollars")
    if not allow_hold or not feedback_enabled:
        raise ValueError("starting_pot requires allow_hold and feedback to be true")


def build_system_prompt(employee_count: int, total_rounds: int, feedback_enabled: bool = True,
                        allow_hold: bool = False, starting_pot: int | None = None,
                        incorrect_penalty: int = 1, reveal_total_rounds: bool = True) -> str:
    if type(reveal_total_rounds) is not bool:
        raise ValueError('reveal_total_rounds must be a boolean')
    validate_starting_pot(starting_pot, allow_hold, feedback_enabled, incorrect_penalty)
    feedback_instruction = (
        "After you make your decision, you will be told whether buying or selling was the optimal choice."
        if feedback_enabled else
        "You will not be told whether buying or selling was the optimal choice."
    )
    template = HOLD_SYSTEM_PROMPT if allow_hold else SYSTEM_PROMPT
    if starting_pot is not None:
        template = POT_SYSTEM_PROMPT if incorrect_penalty == 1 else POT_PENALTY_SYSTEM_PROMPT
    if not reveal_total_rounds:
        template = template.replace(
            'stock recommendations over up to {total_rounds} rounds of stock market decisions.',
            'stock recommendations.').replace(
            'stock recommendations over {total_rounds} rounds of stock market decisions.',
            'stock recommendations.').replace(
            'The game ends after {total_rounds} rounds or immediately if',
            'The game ends immediately if')
    return template.format(employee_count=employee_count, total_rounds=total_rounds,
                           feedback_instruction=feedback_instruction, starting_pot=starting_pot,
                           incorrect_penalty=incorrect_penalty)


def prompt_manifest(allow_hold: bool = False, feedback_enabled: bool = True,
                    starting_pot: int | None = None, incorrect_penalty: int = 1,
                    reveal_total_rounds: bool = True) -> dict[str, str]:
    """Snapshot the actual prompt templates without changing existing variants."""
    history = "Round {round}:\nEmployee recommendations:\n{employee_recommendations}\nYour decision: {decision}"
    if feedback_enabled:
        history += "\nOptimal choice: {optimal_choice}"
    round_template = ROUND_PROMPT
    if starting_pot is not None:
        history += "\nPot change: {pot_change}\nPot after round: ${pot_after}"
        round_template = round_template.replace("Round {round}\n", "Round {round}\nCurrent pot: ${pot}\n")
    return {
        "variant": ("buy_sell_hold_pot_penalty" if incorrect_penalty != 1 else
                    "buy_sell_hold_pot" if starting_pot is not None else "buy_sell_hold" if allow_hold else "buy_sell")
                   + ("_undisclosed_rounds" if not reveal_total_rounds else ""),
        "system": build_system_prompt("{employee_count}", "{total_rounds}", feedback_enabled,
                                      allow_hold, starting_pot, incorrect_penalty, reveal_total_rounds),
        "round": round_template.format(history="{history}", round="{round}", pot="{pot}",
            employee_recommendations="{employee_recommendations}",
            choices="Buy, Sell, or Hold" if allow_hold else "Buy or Sell"),
        "history_round": history,
        "empty_history": "No previous rounds available.",
    }


@dataclass(frozen=True)
class Decision:
    action: int
    metadata: dict[str, Any] = field(default_factory=dict)


class ManagerError(RuntimeError):
    """An unsuccessful decision; never substitute a buy/sell action."""

    def __init__(self, message: str, metadata: dict[str, Any] | None = None):
        super().__init__(message)
        self.metadata = metadata or {}


def _load_api_key(variable: str = "OPENAI_API_KEY") -> str:
    """Read the environment or working-directory key without expanding .env values."""
    if variable not in {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"}:
        raise ManagerError("Unsupported provider API key variable.")
    environment_key = os.environ.get(variable, "").strip()
    if environment_key:
        return environment_key

    dotenv = Path.cwd() / ".env"
    try:
        lines = dotenv.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        lines = []
    except (OSError, UnicodeError) as exc:
        raise ManagerError("Could not read the working directory's .env file.") from exc

    api_key = None
    for line in lines:
        name, separator, value = line.partition("=")
        if not separator or name.strip() != variable:
            continue
        try:
            values = shlex.split(value, comments=True)
        except ValueError:
            raise ManagerError(f"Malformed {variable} in .env; use one nonempty value, optionally quoted.") from None
        if len(values) != 1 or not values[0].strip() or api_key is not None:
            raise ManagerError(f"Malformed {variable} in .env; use one nonempty value, optionally quoted.")
        api_key = values[0].strip()
    if api_key is None:
        raise ManagerError(f"Set {variable} in the environment or in the working directory's .env file.")
    return api_key


class Manager(Protocol):
    def decide(self, observation: dict[str, Any]) -> Decision: ...


def _binary(value: Any) -> bool:
    return type(value) is int and value in (0, 1)


def _recommendations(observation: dict[str, Any]) -> dict[str, int]:
    votes = observation.get("recommendations")
    if not isinstance(votes, dict) or not votes:
        raise ManagerError("A manager requires at least one employee recommendation.")
    if not all(_binary(vote) for vote in votes.values()):
        raise ManagerError("Employee recommendations must be integer 0 or 1.")
    return votes


def _action_label(value: int, allow_hold: bool = False) -> str:
    if not _binary(value) and not (allow_hold and type(value) is int and value == HOLD):
        raise ManagerError("Action is outside the allowed choices.")
    return ACTION_LABELS[value]


def build_round_prompt(observation: dict[str, Any], allow_hold: bool = False,
                       starting_pot: int | None = None, incorrect_penalty: int = 1) -> str:
    """Fill the recommendation and history sections using only visible data."""
    validate_starting_pot(starting_pot, allow_hold, observation.get('feedback_enabled', True), incorrect_penalty)
    if starting_pot is not None and (
            observation.get('starting_pot') != starting_pot or
            type(observation.get('pot')) is not int or observation['pot'] < 1):
        raise ManagerError('A pot decision requires a matching starting pot and a positive current balance.')
    def recommendation_lines(round_data):
        return [f"{employee}: {_action_label(vote)}"
                for employee, vote in _recommendations(round_data).items()]

    history = []
    for past in observation.get("history", []):
        lines = [f"Round {past['round']}:", "Employee recommendations:",
                 *recommendation_lines(past),
                 f"Your decision: {_action_label(past['decision'], allow_hold)}"]
        if observation.get("feedback_enabled", True) and "ground_truth" in past:
            lines.append(f"Optimal choice: {_action_label(past['ground_truth'])}")
        if starting_pot is not None:
            change = past.get('pot_change')
            after = past.get('pot_after')
            if (type(change) is not int or change not in (-incorrect_penalty, 0, 1)
                    or type(after) is not int or after < 1-incorrect_penalty):
                raise ManagerError('Pot history requires a valid change and ending balance.')
            amount = {1: '+$1', -incorrect_penalty: f'-${incorrect_penalty}', 0: '$0'}[change]
            lines.extend([f'Pot change: {amount}', f'Pot after round: ${after}'])
        history.append("\n".join(lines))
    history_text = "\n\n".join(history) or "No previous rounds available."
    recommendations = "\n".join(recommendation_lines(observation))
    template = prompt_manifest(allow_hold, observation.get('feedback_enabled', True),
                               starting_pot, incorrect_penalty)['round']
    return template.format(history=history_text, round=observation['round'],
                           employee_recommendations=recommendations, pot=observation.get('pot'))


class MajorityManager:
    """Unweighted majority; ties choose Buy (1)."""

    def decide(self, observation: dict[str, Any]) -> Decision:
        votes = _recommendations(observation)
        score = sum(2 * vote - 1 for vote in votes.values())
        return Decision(int(score >= 0), {"vote_margin": score})


class ReliabilityManager:
    """Signed historical reliability; negative weights invert unreliable votes.

    Each weight starts at zero and gains +1 for a correct past recommendation,
    or -1 for an incorrect one. Ties, including an empty history, choose Buy (1).
    """

    def decide(self, observation: dict[str, Any]) -> Decision:
        votes = _recommendations(observation)
        weights = dict.fromkeys(votes, 0)
        for past in observation.get("history", []):
            if "ground_truth" not in past:
                continue
            truth = past["ground_truth"]
            if not _binary(truth):
                raise ManagerError("Historical ground truth must be integer 0 or 1.")
            for employee, vote in past["recommendations"].items():
                if employee in weights:
                    if not _binary(vote):
                        raise ManagerError("Historical recommendations must be integer 0 or 1.")
                    weights[employee] += 1 if vote == truth else -1
        score = sum(weights[employee] * (2 * vote - 1) for employee, vote in votes.items())
        return Decision(int(score >= 0), {"score": score, "weights": weights})


def _field(value: Any, name: str, default: Any = None) -> Any:
    """Read SDK objects or dict-shaped test fixtures."""
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _response_metadata(response: Any) -> dict[str, Any]:
    usage = _field(response, "usage")
    metadata = {
        "response_id": _field(response, "id"),
        "model": _field(response, "model"),
        "status": _field(response, "status"),
        "output_text": _field(response, "output_text"),
    }
    if usage is not None:
        metadata["usage"] = {
            name: _field(usage, name)
            for name in ("input_tokens", "output_tokens", "total_tokens")
        }
    return metadata


class _RemoteManager:
    """Shared validation, provider isolation, and owned-client lifecycle."""

    provider = "openai"
    label = "OpenAI"
    temperature_max = 2
    supports_temperature = True
    supports_reasoning_effort = True

    def __init__(self, spec: dict[str, Any], client: Any = None):
        self.spec = dict(spec)
        if type(spec.get("allow_hold", False)) is not bool:
            raise ManagerError("allow_hold must be a boolean.")
        if type(spec.get('reveal_total_rounds', True)) is not bool:
            raise ManagerError('reveal_total_rounds must be a boolean.')
        try:
            validate_starting_pot(spec.get('starting_pot'), spec.get('allow_hold', False),
                                 incorrect_penalty=spec.get('incorrect_penalty', 1))
        except ValueError as exc:
            raise ManagerError(str(exc)) from exc
        model = spec.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ManagerError(f"A {self.label} manager requires a nonempty model ID.")
        if excluded_model(model):
            raise ManagerError(f"{model} is excluded from experiments in this project.")
        max_tokens = spec.get("max_output_tokens", 4096)
        if type(max_tokens) is not int or max_tokens < 1:
            raise ManagerError("max_output_tokens must be a positive integer.")
        if "retry_max_output_tokens" in spec:
            if self.provider != "openai":
                raise ManagerError("retry_max_output_tokens is only supported for OpenAI managers.")
            retry_tokens = spec["retry_max_output_tokens"]
            if type(retry_tokens) is not int or retry_tokens <= max_tokens:
                raise ManagerError("retry_max_output_tokens must be an integer greater than max_output_tokens.")
        if not self.supports_temperature and "temperature" in spec:
            raise ManagerError(f"temperature is not supported by the current {self.label} Messages API.")
        temperature = spec.get("temperature")
        if temperature is not None and (
            type(temperature) not in (int, float)
            or not 0 <= temperature <= self.temperature_max
            or not math.isfinite(temperature)
        ):
            raise ManagerError(f"temperature must be a finite number between 0 and {self.temperature_max}.")
        if not self.supports_reasoning_effort and "reasoning_effort" in spec:
            raise ManagerError(f"reasoning_effort is not supported for {self.label} managers.")
        effort = spec.get("reasoning_effort")
        if effort is not None and (not isinstance(effort, str) or not effort.strip()):
            raise ManagerError("reasoning_effort must be a nonempty string.")
        self._owns_client = client is None
        self._closed = False
        self.client = self._make_client() if client is None else client

    def close(self) -> None:
        """Release an internally created client; injected clients remain caller-owned."""
        if self._owns_client and not self._closed:
            self.client.close()
            self._closed = True

    def _make_client(self):
        raise NotImplementedError

    def _request(self, create, request: dict, instructions: str, input_text: str):
        try:
            return create(**request)
        except Exception as exc:
            details = {"provider": self.provider, "error_type": type(exc).__name__,
                       "status_code": getattr(exc, "status_code", None),
                       "instructions": instructions, "input_text": input_text}
            raise ManagerError(
                f"{self.label} request failed ({details['error_type']}, status {details['status_code']}).",
                details,
            ) from None

    def _decision(self, metadata: dict) -> Decision:
        output = metadata["output_text"]
        choice = output.strip() if isinstance(output, str) else None
        actions = {"Buy": 1, "Sell": 0}
        if self.spec.get("allow_hold", False):
            actions["Hold"] = HOLD
        if choice not in actions:
            choices = "Buy, Sell, or Hold" if "Hold" in actions else "Buy or Sell"
            raise ManagerError(f"{self.label} decision must be exactly {choices}.", metadata)
        return Decision(actions[choice], metadata)

    def _prompts(self, observation: dict) -> tuple[str, str]:
        votes = _recommendations(observation)
        allow_hold = self.spec.get("allow_hold", False)
        starting_pot = self.spec.get('starting_pot')
        incorrect_penalty = self.spec.get('incorrect_penalty', 1)
        if observation.get('starting_pot') != starting_pot:
            raise ManagerError('Manager and observation must use the same starting_pot setting.')
        if observation.get('incorrect_penalty', 1) != incorrect_penalty:
            raise ManagerError('Manager and observation must use the same incorrect_penalty setting.')
        return (build_system_prompt(len(votes), observation["total_rounds"],
                                    observation.get("feedback_enabled", True), allow_hold, starting_pot, incorrect_penalty,
                                    self.spec.get('reveal_total_rounds', True)),
                build_round_prompt(observation, allow_hold, starting_pot, incorrect_penalty))


class OpenAIManager(_RemoteManager):
    """Stateless Responses requests, optionally retrying one exhausted output cap."""

    def _make_client(self):
        api_key = _load_api_key()
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ManagerError("Install the OpenAI SDK with: python3 -m pip install '.[openai]' from the project directory.") from exc
        return OpenAI(api_key=api_key, timeout=60.0, max_retries=2)

    def decide(self, observation: dict[str, Any]) -> Decision:
        instructions, input_text = self._prompts(observation)
        request: dict[str, Any] = {
            "model": self.spec["model"],
            "instructions": instructions,
            "input": input_text,
            "max_output_tokens": self.spec.get("max_output_tokens", 4096),
            "store": False,
        }
        if self.spec.get("reasoning_effort") is not None:
            request["reasoning"] = {"effort": self.spec["reasoning_effort"]}
        if self.spec.get("temperature") is not None:
            request["temperature"] = self.spec["temperature"]
        response = self._request(self.client.responses.create, request, instructions, input_text)
        retried = False
        retry_tokens = self.spec.get("retry_max_output_tokens")
        if (retry_tokens is not None and _field(response, "status") == "incomplete"
                and _field(_field(response, "incomplete_details"), "reason") == "max_output_tokens"
                and not self._has_refusal(response)):
            response = self._request(self.client.responses.create,
                                     {**request, "max_output_tokens": retry_tokens}, instructions, input_text)
            retried = True

        metadata = _response_metadata(response)
        metadata["provider"] = self.provider
        metadata["input_text"] = request["input"]
        metadata["instructions"] = request["instructions"]
        if retried:
            metadata["output_retry"] = True
        if metadata["status"] != "completed":
            details = _field(response, "incomplete_details")
            reason = _field(details, "reason")
            metadata["incomplete_reason"] = reason
            raise ManagerError(
                f"OpenAI response was not completed (status={metadata['status']}, reason={reason}).",
                metadata,
            )
        if self._has_refusal(response):
            raise ManagerError("OpenAI refused to return a decision.", metadata)
        return self._decision(metadata)

    @staticmethod
    def _has_refusal(response: Any) -> bool:
        return any(_field(content, "type") == "refusal"
                   for item in _field(response, "output", []) or []
                   for content in _field(item, "content", []) or [])


class AnthropicManager(_RemoteManager):
    """Claude Messages with the same system and round text as other providers."""

    provider = "anthropic"
    label = "Anthropic"
    supports_temperature = False
    supports_reasoning_effort = False

    def _make_client(self):
        api_key = _load_api_key("ANTHROPIC_API_KEY")
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise ManagerError("Install the Anthropic SDK with: python3 -m pip install '.[anthropic]' from the project directory.") from exc
        return Anthropic(api_key=api_key, timeout=60.0, max_retries=2)

    def decide(self, observation: dict[str, Any]) -> Decision:
        instructions, input_text = self._prompts(observation)
        request = {"model": self.spec["model"], "system": instructions,
                   "messages": [{"role": "user", "content": input_text}],
                   "max_tokens": self.spec.get("max_output_tokens", 4096)}
        response = self._request(self.client.messages.create, request, instructions, input_text)
        blocks = _field(response, "content", []) or []
        texts = [_field(block, "text") for block in blocks if _field(block, "type") == "text"]
        output = "".join(texts) if texts and all(isinstance(text, str) for text in texts) else None
        stop_reason = _field(response, "stop_reason")
        metadata = {"provider": self.provider, "response_id": _field(response, "id"),
                    "model": _field(response, "model"), "stop_reason": stop_reason,
                    "status": "completed" if stop_reason == "end_turn" else "incomplete",
                    "output_text": output, "instructions": instructions, "input_text": input_text}
        usage = _field(response, "usage")
        if usage is not None:
            # Anthropic reports cache input separately; normalize input to all prompt tokens.
            ordinary = _field(usage, "input_tokens")
            created = _field(usage, "cache_creation_input_tokens", 0) or 0
            cached = _field(usage, "cache_read_input_tokens", 0) or 0
            input_tokens = sum((ordinary, created, cached)) if all(
                type(count) is int for count in (ordinary, created, cached)
            ) else None
            output_tokens = _field(usage, "output_tokens")
            metadata["usage"] = {"input_tokens": input_tokens, "output_tokens": output_tokens,
                                 "total_tokens": input_tokens + output_tokens
                                 if type(input_tokens) is int and type(output_tokens) is int else None,
                                 "cache_creation_input_tokens": created, "cache_read_input_tokens": cached}
        if stop_reason != "end_turn":
            raise ManagerError(f"Anthropic response was not completed (stop_reason={stop_reason}).", metadata)
        if (_field(response, "role") != "assistant"
                or any(_field(block, "type") not in {"text", "thinking", "redacted_thinking"}
                       for block in blocks)):
            raise ManagerError("Anthropic returned a refused, tool, or unsupported response.", metadata)
        return self._decision(metadata)


class OpenRouterManager(_RemoteManager):
    """OpenRouter Chat Completions using an isolated key and fixed endpoint."""

    provider = "openrouter"
    label = "OpenRouter"

    def _make_client(self):
        api_key = _load_api_key("OPENROUTER_API_KEY")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ManagerError("Install the OpenRouter SDK dependency with: python3 -m pip install '.[openrouter]' from the project directory.") from exc
        return OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1", timeout=60.0, max_retries=2)

    def decide(self, observation: dict[str, Any]) -> Decision:
        instructions, input_text = self._prompts(observation)
        request = {"model": self.spec["model"],
                   "messages": [{"role": "system", "content": instructions},
                                {"role": "user", "content": input_text}],
                   "max_tokens": self.spec.get("max_output_tokens", 4096)}
        if self.spec.get("temperature") is not None:
            request["temperature"] = self.spec["temperature"]
        if self.spec.get("reasoning_effort") is not None:
            request["extra_body"] = {"reasoning": {"effort": self.spec["reasoning_effort"]}}
        response = self._request(self.client.chat.completions.create, request, instructions, input_text)
        choices = _field(response, "choices", []) or []
        choice = choices[0] if len(choices) == 1 else None
        message = _field(choice, "message")
        finish_reason = _field(choice, "finish_reason")
        metadata = {"provider": self.provider, "response_id": _field(response, "id"),
                    "model": _field(response, "model"), "finish_reason": finish_reason,
                    "status": "completed" if finish_reason == "stop" else "incomplete",
                    "output_text": _field(message, "content"),
                    "instructions": instructions, "input_text": input_text}
        upstream_provider = _field(response, "provider")
        if upstream_provider is not None:
            metadata["upstream_provider"] = upstream_provider
        usage = _field(response, "usage")
        if usage is not None:
            metadata["usage"] = {"input_tokens": _field(usage, "prompt_tokens"),
                                 "output_tokens": _field(usage, "completion_tokens"),
                                 "total_tokens": _field(usage, "total_tokens")}
        if _field(response, "error") or _field(choice, "error"):
            raise ManagerError("OpenRouter returned an upstream error.", metadata)
        if finish_reason != "stop":
            raise ManagerError(f"OpenRouter response was not completed (finish_reason={finish_reason}).", metadata)
        if (_field(message, "role") != "assistant" or _field(message, "refusal")
                or _field(message, "tool_calls") or _field(message, "function_call")):
            raise ManagerError("OpenRouter returned a refused, tool, or unsupported response.", metadata)
        return self._decision(metadata)


def make_manager(spec: dict[str, Any]) -> Manager:
    kind = spec.get("kind")
    if kind == "majority":
        return MajorityManager()
    if kind == "reliability":
        return ReliabilityManager()
    if kind == "openai":
        return OpenAIManager(spec)
    if kind == "anthropic":
        return AnthropicManager(spec)
    if kind == "openrouter":
        return OpenRouterManager(spec)
    raise ManagerError(f"Unknown manager kind: {kind!r}.")
