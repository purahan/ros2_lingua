"""
ros2_lingua_core.backends
--------------------------
Concrete LLM backend implementations with robust error handling.

Each backend wraps its underlying client with:
- Specific exception types (LLMTimeoutError, LLMRateLimitError, etc.)
- Retry logic with exponential backoff (via RetryConfig)
- Consistent error messages

Available backends:
- OpenAIBackend     : OpenAI chat completion API
- AnthropicBackend  : Anthropic Claude API
- OllamaBackend     : Local Ollama instance (no API key needed)
- MockBackend       : Deterministic mock for testing

OpenAI, Anthropic and Ollama also implement complete_structured(), which asks
the provider for a reply that follows the plan schema (OpenAI Structured
Outputs, Anthropic tool use, Ollama's `format`). Pass structured_output=False
to a backend to use plain JSON replies instead.
"""

import json
import logging
import time
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from .errors import (
    LLMAuthError,
    LLMBackendError,
    LLMModelNotFoundError,
    LLMRateLimitError,
    LLMTimeoutError,
    StructuredOutputError,
)
from .plan_schema import PlanSchema

logger = logging.getLogger(__name__)


def _matches_sdk_error(error: Exception, sdk: ModuleType, *names: str) -> bool:
    error_types: list[type[BaseException]] = []
    for name in names:
        error_type = getattr(sdk, name, None)
        if isinstance(error_type, type) and issubclass(error_type, BaseException):
            error_types.append(error_type)
    return bool(error_types) and isinstance(error, tuple(error_types))


def _classify_sdk_error(
    error: Exception, sdk: ModuleType, backend_name: str, model: str
) -> LLMBackendError:
    if _matches_sdk_error(error, sdk, "AuthenticationError", "PermissionDeniedError"):
        return LLMAuthError(f"{backend_name} authentication failed: {error}", original=error)
    if _matches_sdk_error(error, sdk, "RateLimitError", "OverloadedError"):
        return LLMRateLimitError(f"{backend_name} rate limit: {error}", original=error)
    if _matches_sdk_error(error, sdk, "APITimeoutError"):
        return LLMTimeoutError(f"{backend_name} timeout: {error}", original=error)
    if _matches_sdk_error(error, sdk, "NotFoundError"):
        return LLMModelNotFoundError(f"{backend_name} model '{model}' not found.", original=error)
    return LLMBackendError(f"{backend_name} error: {error}", original=error)


# ------------------------------------------------------------------
# Retry configuration
# ------------------------------------------------------------------


@dataclass
class RetryConfig:
    """
    Controls retry behavior for LLM backend calls.

    Attributes:
        max_retries:    Maximum number of retry attempts (0 = no retries)
        base_delay_sec: Initial wait between retries in seconds
        backoff_factor: Multiplier applied to delay on each retry
                        e.g. base=1.0, factor=2.0 -> waits 1s, 2s, 4s
        retry_on_timeout: Whether to retry on timeout errors
        retry_on_rate_limit: Whether to retry on rate limit errors
    """

    max_retries: int = 3
    base_delay_sec: float = 1.0
    backoff_factor: float = 2.0
    retry_on_timeout: bool = True
    retry_on_rate_limit: bool = True

    @classmethod
    def no_retry(cls) -> "RetryConfig":
        """Convenience constructor for disabling retries entirely."""
        return cls(max_retries=0)

    @classmethod
    def aggressive(cls) -> "RetryConfig":
        """More retries with longer backoff — for production use."""
        return cls(max_retries=5, base_delay_sec=2.0, backoff_factor=2.0)


def _with_retry(fn, retry_config: RetryConfig, backend_name: str):
    """
    Execute fn() with retry logic based on retry_config.
    Raises the last exception if all retries are exhausted.
    """
    last_error: Exception | None = None
    delay = retry_config.base_delay_sec

    for attempt in range(retry_config.max_retries + 1):
        try:
            return fn()
        except LLMRateLimitError as e:
            last_error = e
            if not retry_config.retry_on_rate_limit or attempt == retry_config.max_retries:
                raise
            logger.warning(
                f"[{backend_name}] Rate limit hit. "
                f"Retrying in {delay:.1f}s (attempt {attempt + 1}/{retry_config.max_retries})..."
            )
        except LLMTimeoutError as e:
            last_error = e
            if not retry_config.retry_on_timeout or attempt == retry_config.max_retries:
                raise
            logger.warning(
                f"[{backend_name}] Timeout. "
                f"Retrying in {delay:.1f}s (attempt {attempt + 1}/{retry_config.max_retries})..."
            )
        except LLMModelNotFoundError:
            # Never retry model-not-found — it won't fix itself
            raise
        except LLMAuthError:
            # Credential and permission failures are permanent until configuration changes.
            raise
        except StructuredOutputError:
            # The provider rejected the request itself; the engine falls back instead.
            raise
        except LLMBackendError as e:
            last_error = e
            if attempt == retry_config.max_retries:
                raise
            logger.warning(
                f"[{backend_name}] Error: {e}. "
                f"Retrying in {delay:.1f}s (attempt {attempt + 1}/{retry_config.max_retries})..."
            )

        time.sleep(delay)
        delay *= retry_config.backoff_factor

    raise last_error


# ------------------------------------------------------------------
# OpenAI Backend
# ------------------------------------------------------------------


class OpenAIBackend:
    """
    LLM backend using OpenAI's API.

    Requires: pip install openai

    Usage:
        backend = OpenAIBackend(api_key="sk-...", model="gpt-6.2-sol")
        backend = OpenAIBackend(api_key="sk-...", retry=RetryConfig.aggressive())
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-6.2-sol",
        timeout_sec: float = 30.0,
        retry: RetryConfig = None,
        structured_output: bool = True,
    ):
        try:
            import openai
        except ImportError:
            raise ImportError(
                "openai package is required for OpenAIBackend. Install with: pip install openai"
            ) from None
        self._openai = openai
        self._client = openai.OpenAI(api_key=api_key, timeout=timeout_sec, max_retries=0)
        self._model = model
        self._retry = retry or RetryConfig()
        self.structured_output = structured_output

    def complete(self, messages: list[dict[str, str]]) -> str:
        def _call():
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,  # type: ignore
                )
                return response.choices[0].message.content or ""
            except Exception as e:
                raise _classify_sdk_error(e, self._openai, "OpenAI", self._model) from e

        return _with_retry(_call, self._retry, "OpenAI")

    def complete_structured(self, messages: list[dict[str, str]], schema: PlanSchema) -> Any:
        """Ask for a reply that follows the plan schema (OpenAI Structured Outputs)."""

        def _call():
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,  # type: ignore
                    response_format={  # type: ignore
                        "type": "json_schema",
                        "json_schema": {
                            "name": "action_plan",
                            "schema": schema.schema,
                            "strict": schema.strict,
                        },
                    },
                )
            except Exception as e:
                if _matches_sdk_error(
                    e, self._openai, "BadRequestError", "UnprocessableEntityError"
                ):
                    raise StructuredOutputError(
                        f"OpenAI rejected the structured request for model '{self._model}': {e}",
                        original=e,
                    ) from e
                raise _classify_sdk_error(e, self._openai, "OpenAI", self._model) from e
            message = response.choices[0].message
            refusal = getattr(message, "refusal", None)
            if refusal:
                return {"feasible": False, "reason": f"The model refused: {refusal}", "steps": []}
            return message.content or ""

        return _with_retry(_call, self._retry, "OpenAI")


# ------------------------------------------------------------------
# Anthropic Backend
# ------------------------------------------------------------------


def _without_limits(schema: Any) -> Any:
    """
    A copy of a plan schema without what Anthropic's structured outputs reject.

    minimum and maximum move to the description, and a nullable enum becomes an
    anyOf. The parameter validator still checks the limits on every plan.
    """
    if isinstance(schema, list):
        return [_without_limits(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    if not isinstance(schema.get("type"), (str, list)):
        return {key: _without_limits(value) for key, value in schema.items()}

    result = {
        key: _without_limits(value)
        for key, value in schema.items()
        if key not in ("minimum", "maximum")
    }
    limits = [f"{key}: {schema[key]}" for key in ("minimum", "maximum") if key in schema]
    if limits:
        description = schema.get("description", "")
        result["description"] = f"{description} ({', '.join(limits)})".strip()
    if "enum" in schema and isinstance(schema["type"], list):
        value_type = next(t for t in schema["type"] if t != "null")
        values = [value for value in schema["enum"] if value is not None]
        del result["type"], result["enum"]
        result["anyOf"] = [{"type": value_type, "enum": values}, {"type": "null"}]
    return result


class AnthropicBackend:
    """
    LLM backend using Anthropic's Claude API.

    Requires: pip install anthropic

    Usage:
        backend = AnthropicBackend(api_key="sk-ant-...", model="claude-sonnet-5-6")
    """

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-5-6",
        max_tokens: int = 16000,  # includes the thinking of models that think
        timeout_sec: float = 30.0,
        retry: RetryConfig = None,
        structured_output: bool = True,
    ):
        try:
            import anthropic
        except ImportError:
            raise ImportError(
                "anthropic package is required for AnthropicBackend. "
                "Install with: pip install anthropic"
            ) from None
        self._anthropic = anthropic
        self._client = anthropic.Anthropic(api_key=api_key, timeout=timeout_sec, max_retries=0)
        self._model = model
        self._max_tokens = max_tokens
        self._timeout_sec = timeout_sec
        self._retry = retry or RetryConfig()
        self.structured_output = structured_output

    @staticmethod
    def _split_system(messages: list[dict[str, str]]) -> tuple[str, list[dict[str, str]]]:
        system_content = ""
        chat_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_content = msg["content"]
            else:
                chat_messages.append(msg)
        return system_content, chat_messages

    def complete(self, messages: list[dict[str, str]]) -> str:
        def _call():
            try:
                system_content, chat_messages = self._split_system(messages)

                response = self._client.messages.create(
                    model=self._model,
                    max_tokens=self._max_tokens,
                    system=system_content,
                    messages=chat_messages,  # type: ignore
                )
                return self._text(response)
            except Exception as e:
                raise _classify_sdk_error(e, self._anthropic, "Anthropic", self._model) from e

        return _with_retry(_call, self._retry, "Anthropic")

    @staticmethod
    def _text(response: Any) -> str:
        """The reply's text. Models that think put thinking blocks before it."""
        return "".join(b.text for b in response.content if getattr(b, "type", None) == "text")

    def complete_structured(self, messages: list[dict[str, str]], schema: PlanSchema) -> Any:
        """Ask for a reply that follows the plan schema (Anthropic structured outputs)."""
        if not schema.strict:
            raise StructuredOutputError(
                "Anthropic structured outputs need a fixed JSON type for every parameter, and a "
                "capability has a list or ROS message parameter"
            )
        output_format = {"type": "json_schema", "schema": _without_limits(schema.schema)}

        def _call():
            system_content, chat_messages = self._split_system(messages)
            try:
                response = self._client.messages.create(
                    model=self._model,
                    max_tokens=self._max_tokens,
                    system=system_content,
                    messages=chat_messages,  # type: ignore
                    output_config={"format": output_format},  # type: ignore
                )
            except TypeError as e:
                raise StructuredOutputError(
                    f"The installed anthropic package has no structured outputs "
                    f"(upgrade it with: pip install -U anthropic): {e}",
                    original=e,
                ) from e
            except Exception as e:
                if _matches_sdk_error(e, self._anthropic, "BadRequestError"):
                    raise StructuredOutputError(
                        f"Anthropic rejected the structured request for model '{self._model}': {e}",
                        original=e,
                    ) from e
                raise _classify_sdk_error(e, self._anthropic, "Anthropic", self._model) from e
            if getattr(response, "stop_reason", None) == "refusal":
                return {"feasible": False, "reason": "The model refused", "steps": []}
            # A reply cut short is not valid JSON, so the engine asks again
            return self._text(response)

        return _with_retry(_call, self._retry, "Anthropic")


# ------------------------------------------------------------------
# Ollama Backend
# ------------------------------------------------------------------


class OllamaBackend:
    """
    LLM backend using a locally running Ollama instance.
    No API key required.

    Requires: pip install ollama + Ollama running locally

    Usage:
        backend = OllamaBackend(model="granite4.1:8b")
    """

    def __init__(
        self,
        model: str = "granite4.1:8b",
        host: str = "http://localhost:11434",
        timeout_sec: float = 60.0,
        retry: RetryConfig = None,
        structured_output: bool = True,
    ):
        try:
            import ollama as _ollama

            self._ollama = _ollama
        except ImportError:
            raise ImportError(
                "ollama package is required for OllamaBackend. Install with: pip install ollama"
            ) from None
        self._client = _ollama.Client(host=host, timeout=timeout_sec)
        self._model = model
        self._host = host
        self._timeout_sec = timeout_sec
        self._retry = retry or RetryConfig()
        self.structured_output = structured_output

    def complete(self, messages: list[dict[str, str]]) -> str:
        def _call():
            try:
                response = self._client.chat(
                    model=self._model,
                    messages=messages,
                    options={"temperature": 0.0},
                )
                return response["message"]["content"]
            except Exception as e:
                raise self._classify(e) from e

        return _with_retry(_call, self._retry, "Ollama")

    def complete_structured(self, messages: list[dict[str, str]], schema: PlanSchema) -> Any:
        """Ask for a reply that follows the plan schema (Ollama's `format`, Ollama 0.5+)."""

        def _call():
            try:
                response = self._client.chat(
                    model=self._model,
                    messages=messages,
                    format=schema.schema,
                    options={"temperature": 0.0},
                )
                return response["message"]["content"]
            except Exception as e:
                if (
                    _matches_sdk_error(e, self._ollama, "ResponseError")
                    and getattr(e, "status_code", None) == 400
                ):
                    raise StructuredOutputError(
                        f"Ollama rejected the structured request for model '{self._model}' "
                        f"(structured output needs Ollama 0.5 or later): {e}",
                        original=e,
                    ) from e
                raise self._classify(e) from e

        return _with_retry(_call, self._retry, "Ollama")

    def _classify(self, e: Exception) -> LLMBackendError:
        """Map an Ollama client error to the LLMBackendError hierarchy."""
        if _matches_sdk_error(e, self._ollama, "ResponseError"):
            status_code = getattr(e, "status_code", None)
            if status_code in (401, 403):
                return LLMAuthError(f"Ollama authentication failed: {e}", original=e)
            if status_code == 404:
                return LLMModelNotFoundError(
                    f"Ollama model '{self._model}' not found. "
                    f"Pull it with: ollama pull {self._model}",
                    original=e,
                )
            if status_code == 408:
                return LLMTimeoutError(f"Ollama request timed out: {e}", original=e)
            if status_code == 429:
                return LLMRateLimitError(f"Ollama rate limit exceeded: {e}", original=e)
        if isinstance(e, TimeoutError):
            return LLMTimeoutError(f"Ollama timeout: {e}", original=e)
        if isinstance(e, ConnectionError):
            return LLMBackendError(
                f"Cannot connect to Ollama at {self._host}. Is Ollama running? Try: ollama serve",
                original=e,
            )
        return LLMBackendError(f"Ollama error: {e}", original=e)


# ------------------------------------------------------------------
# Mock Backend
# ------------------------------------------------------------------


class MockBackend:
    """
    Deterministic mock backend for testing and CI.

    Can be configured to simulate failures for robustness testing.

    Usage:
        # Normal use
        backend = MockBackend('{"feasible": true, "steps": [...]}')

        # Simulate failures
        backend = MockBackend.failing(LLMTimeoutError("timed out"), retries_before_success=2)

        # Structured output: GroundingEngine calls complete_structured() with the
        # plan schema, kept in last_schema; the reply is returned as a parsed object.
        backend = MockBackend('{"feasible": true, "steps": [...]}', structured=True)
    """

    def __init__(self, fixed_response: str = "", structured: bool = False):
        self._response = fixed_response
        self._fail_with: Exception | None = None
        self._retries_before_success = 0
        self._call_count = 0
        # GroundingEngine uses complete_structured() only when this is True.
        self.structured_output = structured
        self.last_messages: list[dict[str, str]] | None = None
        self.last_schema: PlanSchema | None = None

    @classmethod
    def failing(
        cls,
        error: Exception,
        retries_before_success: int = 999,
        success_response: str = "",
    ) -> "MockBackend":
        """
        Create a MockBackend that raises an error for the first
        N calls, then returns success_response.

        Useful for testing retry logic.
        """
        instance = cls(success_response)
        instance._fail_with = error
        instance._retries_before_success = retries_before_success
        return instance

    def complete(self, messages: list[dict[str, str]]) -> str:
        self._call_count += 1
        self.last_messages = messages
        if self._fail_with and self._call_count <= self._retries_before_success:
            raise self._fail_with

        if self._response:
            return self._response

        last_msg = messages[-1]["content"].lower() if messages else ""
        if "impossible" in last_msg or "cannot do this" in last_msg or "infeasible" in last_msg:
            return json.dumps({"feasible": False, "steps": [], "reason": "I cannot do this."})

        return json.dumps(
            {
                "feasible": True,
                "steps": [{"capability_name": "say", "parameters": {}}],
                "reason": "OK",
            }
        )

    def complete_structured(self, messages: list[dict[str, str]], schema: PlanSchema) -> Any:
        """The same replies as complete(), parsed; a reply that isn't JSON is returned as text."""
        self.last_schema = schema
        reply = self.complete(messages)
        try:
            return json.loads(reply)
        except json.JSONDecodeError:
            return reply
