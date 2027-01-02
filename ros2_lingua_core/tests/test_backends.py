"""Unit tests for ros2_lingua_core.backends."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from conftest import _plan_json, _structured_registry

from ros2_lingua_core import ErrorCode, GroundingEngine


class TestBackendErrorHandling:
    """Test SDK error classification and retry logic in backends."""

    def test_openai_missing_import_raises(self):
        """Test that missing openai package raises ImportError."""
        from unittest.mock import patch

        from ros2_lingua_core import OpenAIBackend

        with (
            patch.dict("sys.modules", {"openai": None}),
            pytest.raises(ImportError, match="openai package is required"),
        ):
            OpenAIBackend(api_key="test")

    def test_anthropic_missing_import_raises(self):
        """Test that missing anthropic package raises ImportError."""
        from unittest.mock import patch

        from ros2_lingua_core import AnthropicBackend

        with (
            patch.dict("sys.modules", {"anthropic": None}),
            pytest.raises(ImportError, match="anthropic package is required"),
        ):
            AnthropicBackend(api_key="test")

    def test_ollama_missing_import_raises(self):
        """Test that missing ollama package raises ImportError."""
        from unittest.mock import patch

        from ros2_lingua_core import OllamaBackend

        with (
            patch.dict("sys.modules", {"ollama": None}),
            pytest.raises(ImportError, match="ollama package is required"),
        ):
            OllamaBackend()

    def test_mock_backend_fixed_response(self):
        """Test MockBackend returns fixed response."""
        from ros2_lingua_core import MockBackend

        response = '{"feasible": true, "steps": []}'
        backend = MockBackend(response)
        result = backend.complete([])
        assert result == response

    def test_mock_backend_infeasible_keyword_detection(self):
        """Test MockBackend detects infeasibility keywords."""
        import json

        from ros2_lingua_core import MockBackend

        backend = MockBackend()
        result = backend.complete([{"role": "user", "content": "this is impossible"}])
        parsed = json.loads(result)
        assert not parsed["feasible"]

    def test_mock_backend_failing_before_success(self):
        """Test MockBackend.failing() raises then succeeds."""
        from ros2_lingua_core import LLMTimeoutError, MockBackend

        backend = MockBackend.failing(
            LLMTimeoutError("timeout"), retries_before_success=1, success_response="OK"
        )
        # First call fails
        with pytest.raises(LLMTimeoutError):
            backend.complete([])
        # Second call succeeds
        result = backend.complete([])
        assert result == "OK"

    def test_retry_config_aggressive(self):
        """Test RetryConfig.aggressive() creates appropriate config."""
        from ros2_lingua_core import RetryConfig

        r = RetryConfig.aggressive()
        assert r.max_retries == 5
        assert r.base_delay_sec == 2.0

    def test_with_retry_no_retries_when_disabled(self):
        """Test _with_retry when max_retries=0."""

        from ros2_lingua_core import LLMTimeoutError
        from ros2_lingua_core.backends import RetryConfig, _with_retry

        def failing_fn():
            raise LLMTimeoutError("timeout")

        retry_config = RetryConfig.no_retry()
        with pytest.raises(LLMTimeoutError):
            _with_retry(failing_fn, retry_config, "test")

    def test_with_retry_respects_retry_on_timeout_flag(self):
        """Test _with_retry skips retry when retry_on_timeout=False."""

        from ros2_lingua_core import LLMTimeoutError
        from ros2_lingua_core.backends import RetryConfig, _with_retry

        call_count = 0

        def failing_fn():
            nonlocal call_count
            call_count += 1
            raise LLMTimeoutError("timeout")

        retry_config = RetryConfig(max_retries=5, retry_on_timeout=False)
        with pytest.raises(LLMTimeoutError):
            _with_retry(failing_fn, retry_config, "test")
        assert call_count == 1  # Should not retry

    def test_with_retry_respects_retry_on_rate_limit_flag(self):
        """Test _with_retry skips retry when retry_on_rate_limit=False."""
        from ros2_lingua_core import LLMRateLimitError
        from ros2_lingua_core.backends import RetryConfig, _with_retry

        call_count = 0

        def failing_fn():
            nonlocal call_count
            call_count += 1
            raise LLMRateLimitError("rate limit")

        retry_config = RetryConfig(max_retries=5, retry_on_rate_limit=False)
        with pytest.raises(LLMRateLimitError):
            _with_retry(failing_fn, retry_config, "test")
        assert call_count == 1  # Should not retry

    def test_with_retry_never_retries_auth_error(self):
        """Test _with_retry never retries LLMAuthError."""
        from ros2_lingua_core import LLMAuthError
        from ros2_lingua_core.backends import RetryConfig, _with_retry

        call_count = 0

        def failing_fn():
            nonlocal call_count
            call_count += 1
            raise LLMAuthError("auth failed")

        retry_config = RetryConfig(max_retries=5)
        with pytest.raises(LLMAuthError):
            _with_retry(failing_fn, retry_config, "test")
        assert call_count == 1  # Should not retry

    def test_with_retry_never_retries_model_not_found(self):
        """Test _with_retry never retries LLMModelNotFoundError."""
        from ros2_lingua_core import LLMModelNotFoundError
        from ros2_lingua_core.backends import RetryConfig, _with_retry

        call_count = 0

        def failing_fn():
            nonlocal call_count
            call_count += 1
            raise LLMModelNotFoundError("model not found")

        retry_config = RetryConfig(max_retries=5)
        with pytest.raises(LLMModelNotFoundError):
            _with_retry(failing_fn, retry_config, "test")
        assert call_count == 1  # Should not retry

    def test_with_retry_succeeds_after_transient_errors(self):
        """Test _with_retry succeeds after transient backend errors."""
        from ros2_lingua_core import LLMBackendError
        from ros2_lingua_core.backends import RetryConfig, _with_retry

        call_count = 0

        def failing_then_succeeding_fn():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise LLMBackendError("transient error")
            return "success"

        retry_config = RetryConfig(max_retries=5)
        result = _with_retry(failing_then_succeeding_fn, retry_config, "test")
        assert result == "success"
        assert call_count == 3  # Should retry twice then succeed


class TestStructuredBackends:
    """Each provider gets the schema in its own form, and rejections fall back."""

    @staticmethod
    def _fake_openai(monkeypatch, create):
        from types import ModuleType

        class BadRequestError(Exception):
            pass

        class FakeOpenAI:
            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))

        sdk = ModuleType("openai")
        sdk.OpenAI = FakeOpenAI
        sdk.BadRequestError = BadRequestError
        monkeypatch.setitem(sys.modules, "openai", sdk)
        return sdk

    @staticmethod
    def _openai_reply(content=None, refusal=None):
        message = SimpleNamespace(content=content, refusal=refusal)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    def test_openai_sends_json_schema(self, monkeypatch):
        from ros2_lingua_core import OpenAIBackend, RetryConfig

        requests = []

        def create(**kwargs):
            requests.append(kwargs)
            return self._openai_reply(_plan_json(("say", {"message": "hi"})))

        self._fake_openai(monkeypatch, create)
        backend = OpenAIBackend(api_key="test", retry=RetryConfig.no_retry())
        plan = GroundingEngine(_structured_registry(), backend).ground("say hi")

        assert plan.feasible
        response_format = requests[0]["response_format"]
        assert response_format["type"] == "json_schema"
        assert response_format["json_schema"]["name"] == "action_plan"
        assert response_format["json_schema"]["strict"] is True
        assert response_format["json_schema"]["schema"]["required"] == [
            "feasible",
            "reason",
            "steps",
        ]

    def test_openai_refusal_is_a_declined_plan(self, monkeypatch):
        from ros2_lingua_core import OpenAIBackend, RetryConfig

        self._fake_openai(monkeypatch, lambda **kw: self._openai_reply(refusal="Not allowed"))
        backend = OpenAIBackend(api_key="test", retry=RetryConfig.no_retry())
        plan = GroundingEngine(_structured_registry(), backend).ground("say hi")

        assert plan.error_code == ErrorCode.LLM_DECLINED
        assert "Not allowed" in plan.reason

    def test_openai_bad_request_falls_back_to_text(self, monkeypatch):
        from ros2_lingua_core import OpenAIBackend, RetryConfig

        requests = []

        def create(**kwargs):
            requests.append(kwargs)
            if "response_format" in kwargs:
                raise sdk.BadRequestError("response_format json_schema is not supported")
            return self._openai_reply(_plan_json(("say", {"message": "hi"})))

        sdk = self._fake_openai(monkeypatch, create)
        backend = OpenAIBackend(api_key="test", retry=RetryConfig(max_retries=3, base_delay_sec=0))
        plan = GroundingEngine(_structured_registry(), backend).ground("say hi")

        assert plan.feasible
        assert ["response_format" in r for r in requests] == [True, False]
        assert not any("temperature" in r for r in requests)  # current models reject it

    def test_openai_backend_option_turns_structured_output_off(self, monkeypatch):
        from ros2_lingua_core import OpenAIBackend, RetryConfig

        requests = []

        def create(**kwargs):
            requests.append(kwargs)
            return self._openai_reply(_plan_json(("say", {"message": "hi"})))

        self._fake_openai(monkeypatch, create)
        backend = OpenAIBackend(
            api_key="test", retry=RetryConfig.no_retry(), structured_output=False
        )
        assert GroundingEngine(_structured_registry(), backend).ground("say hi").feasible
        assert "response_format" not in requests[0]

    @staticmethod
    def _fake_anthropic(monkeypatch, *content, stop_reason="end_turn"):
        client = Mock()
        client.messages.create.return_value = SimpleNamespace(
            content=list(content), stop_reason=stop_reason
        )
        sdk = SimpleNamespace(Anthropic=Mock(return_value=client))
        monkeypatch.setitem(sys.modules, "anthropic", sdk)
        return client.messages.create

    def test_anthropic_sends_schema_as_output_format(self, monkeypatch):
        from ros2_lingua_core import AnthropicBackend, RetryConfig

        create = self._fake_anthropic(
            monkeypatch,
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=_plan_json(("say", {"message": "hi"}))),
        )
        backend = AnthropicBackend(api_key="test", retry=RetryConfig.no_retry())
        plan = GroundingEngine(_structured_registry(), backend).ground("say hi")

        assert plan.feasible
        kwargs = create.call_args.kwargs
        assert kwargs["output_config"]["format"]["type"] == "json_schema"
        schema = kwargs["output_config"]["format"]["schema"]
        assert schema["required"] == ["feasible", "reason", "steps"]
        assert "use null" in kwargs["system"]
        # Current models reject these
        assert not {"temperature", "tool_choice"} & set(kwargs)

    def test_anthropic_schema_has_no_unsupported_keywords(self):
        from ros2_lingua_core.backends import _without_limits

        schema = {
            "type": "object",
            "properties": {
                # Parameters may be called like a keyword
                "type": {"type": "string"},
                "minimum": {"type": "integer", "minimum": 1},
                "speed": {"type": ["number", "null"], "description": "Speed", "maximum": 2.5},
                "gait": {"type": ["string", "null"], "enum": ["walk", "trot", None]},
            },
        }
        original = json.dumps(schema)
        assert _without_limits(schema)["properties"] == {
            "type": {"type": "string"},
            "minimum": {"type": "integer", "description": "(minimum: 1)"},
            "speed": {"type": ["number", "null"], "description": "Speed (maximum: 2.5)"},
            "gait": {"anyOf": [{"type": "string", "enum": ["walk", "trot"]}, {"type": "null"}]},
        }
        assert json.dumps(schema) == original

    def test_anthropic_open_parameter_falls_back_to_plain_json(self, monkeypatch):
        from ros2_lingua_core import AnthropicBackend, PlanSchema, StructuredOutputError

        create = self._fake_anthropic(monkeypatch)
        with pytest.raises(StructuredOutputError, match="list or ROS message"):
            AnthropicBackend(api_key="test").complete_structured([], PlanSchema({}, strict=False))
        create.assert_not_called()

    def test_anthropic_refusal_is_infeasible(self, monkeypatch):
        from ros2_lingua_core import AnthropicBackend, RetryConfig

        create = self._fake_anthropic(monkeypatch, stop_reason="refusal")
        backend = AnthropicBackend(api_key="test", retry=RetryConfig.no_retry())
        plan = GroundingEngine(_structured_registry(), backend).ground("say hi")
        assert not plan.feasible
        assert "refused" in plan.reason
        assert create.call_count == 1

    def test_anthropic_bad_request_is_a_structured_output_error(self, monkeypatch):
        from types import ModuleType

        from ros2_lingua_core import AnthropicBackend, RetryConfig, StructuredOutputError

        class BadRequestError(Exception):
            pass

        client = Mock()
        client.messages.create.side_effect = BadRequestError("tools not supported")
        sdk = ModuleType("anthropic")
        sdk.Anthropic = Mock(return_value=client)
        sdk.BadRequestError = BadRequestError
        monkeypatch.setitem(sys.modules, "anthropic", sdk)

        backend = AnthropicBackend(
            api_key="test", retry=RetryConfig(max_retries=3, base_delay_sec=0)
        )
        schema = _structured_registry().to_plan_schema()
        with pytest.raises(StructuredOutputError):
            backend.complete_structured([{"role": "user", "content": "hi"}], schema)
        assert client.messages.create.call_count == 1

    def test_ollama_sends_schema_as_format(self, monkeypatch):
        from ros2_lingua_core import OllamaBackend, RetryConfig

        client = Mock()
        client.chat.return_value = {"message": {"content": _plan_json(("say", {"message": "hi"}))}}
        sdk = SimpleNamespace(Client=Mock(return_value=client))
        monkeypatch.setitem(sys.modules, "ollama", sdk)

        backend = OllamaBackend(retry=RetryConfig.no_retry())
        plan = GroundingEngine(_structured_registry(), backend).ground("say hi")

        assert plan.feasible
        fmt = client.chat.call_args.kwargs["format"]
        assert fmt["required"] == ["feasible", "reason", "steps"]

    def test_ollama_400_is_a_structured_output_error(self, monkeypatch):
        from types import ModuleType

        from ros2_lingua_core import (
            LLMModelNotFoundError,
            OllamaBackend,
            RetryConfig,
            StructuredOutputError,
        )

        class ResponseError(Exception):
            def __init__(self, message, status_code):
                super().__init__(message)
                self.status_code = status_code

        status = 400

        def chat(**kwargs):
            raise ResponseError("invalid format", status)

        sdk = ModuleType("ollama")
        sdk.ResponseError = ResponseError
        sdk.Client = Mock(return_value=SimpleNamespace(chat=chat))
        monkeypatch.setitem(sys.modules, "ollama", sdk)

        backend = OllamaBackend(retry=RetryConfig.no_retry())
        schema = _structured_registry().to_plan_schema()
        messages = [{"role": "user", "content": "hi"}]
        with pytest.raises(StructuredOutputError, match="Ollama 0.5"):
            backend.complete_structured(messages, schema)
        status = 404
        with pytest.raises(LLMModelNotFoundError):
            backend.complete_structured(messages, schema)

    def test_old_anthropic_sdk_falls_back_to_plain_json(self, monkeypatch):
        """Older SDKs have no output_config argument."""
        from ros2_lingua_core import AnthropicBackend, RetryConfig

        def create(*, model, max_tokens, messages, system=None):
            text = _plan_json(("say", {"message": "hi"}))
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])

        client = SimpleNamespace(messages=SimpleNamespace(create=create))
        sdk = SimpleNamespace(Anthropic=Mock(return_value=client))
        monkeypatch.setitem(sys.modules, "anthropic", sdk)

        backend = AnthropicBackend(api_key="test", retry=RetryConfig.no_retry())
        assert GroundingEngine(_structured_registry(), backend).ground("say hi").feasible


class TestBackendRobustness:
    def test_retry_config_defaults(self):
        from ros2_lingua_core import RetryConfig

        r = RetryConfig()
        assert r.max_retries == 3
        assert r.base_delay_sec == 1.0
        assert r.backoff_factor == 2.0

    def test_retry_config_no_retry(self):
        from ros2_lingua_core import RetryConfig

        r = RetryConfig.no_retry()
        assert r.max_retries == 0

    def test_mock_backend_failing_then_succeeds(self):
        import json

        from ros2_lingua_core import LLMTimeoutError, MockBackend

        success_response = json.dumps({"feasible": True, "reason": "", "steps": []})
        backend = MockBackend.failing(
            LLMTimeoutError("timed out"),
            retries_before_success=2,
            success_response=success_response,
        )
        import contextlib

        # First 2 calls raise, 3rd succeeds
        for _ in range(2):
            with contextlib.suppress(LLMTimeoutError):
                backend.complete([])
        result = backend.complete([])
        assert "feasible" in result

    def test_openai_authentication_failure_is_not_retried(self, monkeypatch, registry):
        import sys
        import time
        from types import ModuleType, SimpleNamespace

        from ros2_lingua_core import OpenAIBackend, RetryConfig

        class AuthenticationError(Exception):
            pass

        calls = 0
        client_options = {}

        class FakeOpenAI:
            def __init__(self, **kwargs):
                client_options.update(kwargs)
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self.create_completion)
                )

            def create_completion(self, **kwargs):
                nonlocal calls
                calls += 1
                raise AuthenticationError("invalid API key")

        sdk = ModuleType("openai")
        sdk.OpenAI = FakeOpenAI
        sdk.AuthenticationError = AuthenticationError
        monkeypatch.setitem(sys.modules, "openai", sdk)
        monkeypatch.setattr(time, "sleep", lambda _: None)

        backend = OpenAIBackend(
            api_key="invalid",
            retry=RetryConfig(max_retries=3, base_delay_sec=0),
        )
        engine = GroundingEngine(registry, backend, auto_chain=False, max_retries=3, retry_delay=0)

        plan = engine.ground("go to the table")

        assert not plan.feasible
        assert calls == 1
        assert client_options["max_retries"] == 0
        assert "invalid API key" in plan.reason

    def test_openai_retries_transient_backend_errors(self, monkeypatch):
        import sys
        import time
        from types import ModuleType, SimpleNamespace

        from ros2_lingua_core import OpenAIBackend, RetryConfig

        class APIConnectionError(Exception):
            pass

        calls = 0
        client_options = {}

        class FakeOpenAI:
            def __init__(self, **kwargs):
                client_options.update(kwargs)
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self.create_completion)
                )

            def create_completion(self, **kwargs):
                nonlocal calls
                calls += 1
                if calls < 3:
                    raise APIConnectionError("connection reset")
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
                )

        sdk = ModuleType("openai")
        sdk.OpenAI = FakeOpenAI
        sdk.APIConnectionError = APIConnectionError
        monkeypatch.setitem(sys.modules, "openai", sdk)
        monkeypatch.setattr(time, "sleep", lambda _: None)

        backend = OpenAIBackend(
            api_key="test",
            retry=RetryConfig(max_retries=2, base_delay_sec=0),
        )

        assert backend.complete([]) == "ok"
        assert calls == 3
        assert client_options["max_retries"] == 0

    def test_openai_model_not_found_is_not_retried(self, monkeypatch):
        import sys
        import time
        from types import ModuleType, SimpleNamespace

        import pytest

        from ros2_lingua_core import LLMModelNotFoundError, OpenAIBackend, RetryConfig

        class NotFoundError(Exception):
            pass

        calls = 0

        class FakeOpenAI:
            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self.create_completion)
                )

            def create_completion(self, **kwargs):
                nonlocal calls
                calls += 1
                raise NotFoundError("model not found")

        sdk = ModuleType("openai")
        sdk.OpenAI = FakeOpenAI
        sdk.NotFoundError = NotFoundError
        monkeypatch.setitem(sys.modules, "openai", sdk)
        monkeypatch.setattr(time, "sleep", lambda _: None)

        backend = OpenAIBackend(
            api_key="test",
            model="missing-model",
            retry=RetryConfig(max_retries=3, base_delay_sec=0),
        )

        with pytest.raises(LLMModelNotFoundError, match="missing-model.*not found"):
            backend.complete([])

        assert calls == 1

    def test_anthropic_authentication_failure_is_not_retried(self, monkeypatch):
        import sys
        import time
        from types import ModuleType, SimpleNamespace

        import pytest

        from ros2_lingua_core import AnthropicBackend, LLMAuthError, RetryConfig

        class AuthenticationError(Exception):
            pass

        calls = 0
        client_options = {}

        class FakeAnthropic:
            def __init__(self, **kwargs):
                client_options.update(kwargs)
                self.messages = SimpleNamespace(create=self.create_message)

            def create_message(self, **kwargs):
                nonlocal calls
                calls += 1
                raise AuthenticationError("invalid API key")

        sdk = ModuleType("anthropic")
        sdk.Anthropic = FakeAnthropic
        sdk.AuthenticationError = AuthenticationError
        monkeypatch.setitem(sys.modules, "anthropic", sdk)
        monkeypatch.setattr(time, "sleep", lambda _: None)

        backend = AnthropicBackend(
            api_key="invalid",
            retry=RetryConfig(max_retries=3, base_delay_sec=0),
        )

        with pytest.raises(LLMAuthError, match="authentication failed"):
            backend.complete([])

        assert calls == 1
        assert client_options["max_retries"] == 0

    def test_anthropic_overloaded_error_respects_rate_limit_policy(self, monkeypatch):
        import sys
        import time
        from types import ModuleType, SimpleNamespace

        import pytest

        from ros2_lingua_core import AnthropicBackend, LLMRateLimitError, RetryConfig

        class OverloadedError(Exception):
            pass

        calls = 0

        class FakeAnthropic:
            def __init__(self, **kwargs):
                self.messages = SimpleNamespace(create=self.create_message)

            def create_message(self, **kwargs):
                nonlocal calls
                calls += 1
                raise OverloadedError("temporarily overloaded")

        sdk = ModuleType("anthropic")
        sdk.Anthropic = FakeAnthropic
        sdk.OverloadedError = OverloadedError
        monkeypatch.setitem(sys.modules, "anthropic", sdk)
        monkeypatch.setattr(time, "sleep", lambda _: None)

        backend = AnthropicBackend(
            api_key="test",
            retry=RetryConfig(max_retries=3, retry_on_rate_limit=False),
        )

        with pytest.raises(LLMRateLimitError, match="rate limit"):
            backend.complete([])

        assert calls == 1

    def test_ollama_uses_client_bound_to_host_and_timeout(self, monkeypatch):
        from ros2_lingua_core import OllamaBackend, RetryConfig

        client = Mock()
        client.chat.return_value = {"message": {"content": "ok"}}
        sdk = SimpleNamespace(Client=Mock(return_value=client), chat=client.chat)
        monkeypatch.setitem(sys.modules, "ollama", sdk)

        backend = OllamaBackend(
            model="test-model",
            host="http://ollama.internal:11434",
            timeout_sec=12.5,
            retry=RetryConfig.no_retry(),
        )
        messages = [{"role": "user", "content": "hi"}]
        assert backend.complete(messages) == "ok"
        sdk.Client.assert_called_once_with(host="http://ollama.internal:11434", timeout=12.5)
        client.chat.assert_called_once_with(
            model="test-model", messages=messages, options={"temperature": 0.0}
        )

    def test_anthropic_passes_timeout(self, monkeypatch):
        from ros2_lingua_core import AnthropicBackend, RetryConfig

        client = Mock()
        client.messages.create.return_value = SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text="ok"),
            ]
        )
        sdk = SimpleNamespace(Anthropic=Mock(return_value=client))
        monkeypatch.setitem(sys.modules, "anthropic", sdk)

        backend = AnthropicBackend(
            api_key="test", model="test-model", timeout_sec=9.0, retry=RetryConfig.no_retry()
        )
        messages = [{"role": "user", "content": "hi"}]
        assert backend.complete([{"role": "system", "content": "be brief"}, *messages]) == "ok"
        sdk.Anthropic.assert_called_once_with(api_key="test", timeout=9.0, max_retries=0)
        client.messages.create.assert_called_once_with(
            model="test-model",
            max_tokens=16000,
            system="be brief",
            messages=messages,
        )

    def test_ollama_response_errors_use_typed_status_codes(self, monkeypatch):
        import sys
        from types import ModuleType

        import pytest

        from ros2_lingua_core import (
            LLMAuthError,
            LLMModelNotFoundError,
            LLMRateLimitError,
            LLMTimeoutError,
            OllamaBackend,
            RetryConfig,
        )

        class ResponseError(Exception):
            def __init__(self, message, status_code):
                super().__init__(message)
                self.status_code = status_code

        calls = 0
        current_status = 401

        def chat(**kwargs):
            nonlocal calls
            calls += 1
            raise ResponseError("request failed", current_status)

        sdk = ModuleType("ollama")
        sdk.ResponseError = ResponseError
        sdk.Client = Mock(return_value=SimpleNamespace(chat=chat))
        monkeypatch.setitem(sys.modules, "ollama", sdk)

        cases = [
            (401, LLMAuthError),
            (403, LLMAuthError),
            (404, LLMModelNotFoundError),
            (408, LLMTimeoutError),
            (429, LLMRateLimitError),
        ]
        for status_code, expected_error in cases:
            current_status = status_code
            calls = 0
            backend = OllamaBackend(
                retry=RetryConfig(
                    max_retries=3,
                    retry_on_rate_limit=False,
                    retry_on_timeout=False,
                )
            )

            with pytest.raises(expected_error):
                backend.complete([])

            assert calls == 1
