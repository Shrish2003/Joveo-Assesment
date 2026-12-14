"""Unit tests for Gemini LLM retry and fallback behavior in integrations/llm.py (AUD-006 / T-25)."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from pydantic import ValidationError

from talent_scout.config import Settings
from talent_scout.integrations import llm as llm_module
from talent_scout.schemas import ClarityAssessment, NormalizedRequest


class _FakeChatModel:
    """Fake LangChain chat model supporting with_structured_output and bind_tools."""

    def __init__(self, structured_fn: Any = None, tool_fn: Any = None) -> None:
        self._structured_fn = structured_fn
        self._tool_fn = tool_fn
        self.calls = 0

    def with_structured_output(self, _schema: type) -> RunnableLambda:
        def _invoke(messages: Any) -> Any:
            self.calls += 1
            return self._structured_fn(self.calls, messages)

        return RunnableLambda(_invoke)

    def bind_tools(self, _tools: Any) -> RunnableLambda:
        def _invoke(messages: Any) -> Any:
            self.calls += 1
            return self._tool_fn(self.calls, messages)

        return RunnableLambda(_invoke)


def _clear_assessment() -> ClarityAssessment:
    return ClarityAssessment(
        is_clear=True,
        normalized=NormalizedRequest(
            role_title="Data Analyst",
            city="Bangalore",
            country_code="in",
            location_label="Bangalore, India",
        ),
    )


def test_aud006_primary_succeeds_without_retry_or_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenario A: primary succeeds on attempt 1; fallback is not called."""
    primary = _FakeChatModel(structured_fn=lambda _n, _m: _clear_assessment())
    fallback = _FakeChatModel(structured_fn=lambda _n, _m: _clear_assessment())
    monkeypatch.setattr(llm_module, "_build_models", lambda: (primary, fallback))

    res = llm_module.structured(ClarityAssessment).invoke("test")
    assert isinstance(res, ClarityAssessment)
    assert primary.calls == 1
    assert fallback.calls == 0


@pytest.mark.parametrize(
    "transient_exc",
    [
        RuntimeError("503 UNAVAILABLE"),
        TimeoutError("request timed out"),
        RuntimeError("429 RESOURCE_EXHAUSTED"),
    ],
)
def test_aud006_transient_failure_retries_and_succeeds_on_primary(
    monkeypatch: pytest.MonkeyPatch, transient_exc: Exception
) -> None:
    """Scenario B: transient 503/timeout/429 on attempt 1 retries and succeeds on attempt 2."""
    def _flaky(attempt: int, _m: Any) -> ClarityAssessment:
        if attempt == 1:
            raise transient_exc
        return _clear_assessment()

    primary = _FakeChatModel(structured_fn=_flaky)
    fallback = _FakeChatModel(structured_fn=lambda _n, _m: _clear_assessment())
    monkeypatch.setattr(llm_module, "_build_models", lambda: (primary, fallback))

    res = llm_module.structured(ClarityAssessment).invoke("test")
    assert res.normalized is not None
    assert primary.calls == 2
    assert fallback.calls == 0


def test_aud006_retry_exhaustion_triggers_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenario C & F: primary exhausts 2 attempts -> fallback succeeds on 1 attempt."""
    def _always_503(_attempt: int, _m: Any) -> ClarityAssessment:
        raise RuntimeError("503 UNAVAILABLE")

    primary = _FakeChatModel(structured_fn=_always_503)
    fallback = _FakeChatModel(structured_fn=lambda _n, _m: _clear_assessment())
    monkeypatch.setattr(llm_module, "_build_models", lambda: (primary, fallback))

    res = llm_module.structured(ClarityAssessment).invoke("test")
    assert res.is_clear is True
    assert primary.calls == 2
    assert fallback.calls == 1


def test_aud006_all_retries_and_fallback_exhausted_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenario D & F: when both primary (2 attempts) and fallback (1 attempt) fail, error propagates."""
    def _auth_fail(_attempt: int, _m: Any) -> ClarityAssessment:
        raise PermissionError("401 INVALID_API_KEY")

    primary = _FakeChatModel(structured_fn=_auth_fail)
    fallback = _FakeChatModel(structured_fn=_auth_fail)
    monkeypatch.setattr(llm_module, "_build_models", lambda: (primary, fallback))

    with pytest.raises(PermissionError, match="401"):
        llm_module.structured(ClarityAssessment).invoke("test")
    assert primary.calls == 2  # LangChain with_retry(stop_after_attempt=2) retries any Exception
    assert fallback.calls == 1


def test_aud006_malformed_structured_output_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenario E: Pydantic ValidationError on primary retries once then falls back to fallback model."""
    def _malformed(_attempt: int, _m: Any) -> ClarityAssessment:
        # Triggers real Pydantic ValidationError (missing required 'normalized' when is_clear=True)
        return ClarityAssessment.model_validate({"is_clear": True})

    primary = _FakeChatModel(structured_fn=_malformed)
    fallback = _FakeChatModel(structured_fn=lambda _n, _m: _clear_assessment())
    monkeypatch.setattr(llm_module, "_build_models", lambda: (primary, fallback))

    res = llm_module.structured(ClarityAssessment).invoke("test")
    assert res.is_clear is True
    assert primary.calls == 2
    assert fallback.calls == 1


def test_aud006_tool_model_fallback_and_missing_key_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenario F: tool_model falls back when primary fails; missing GOOGLE_API_KEY fails at startup."""
    @tool
    def dummy_tool(q: str) -> str:
        """Dummy tool."""
        return q

    def _fail_tool(_n: int, _m: Any) -> AIMessage:
        raise RuntimeError("503 UNAVAILABLE")

    primary = _FakeChatModel(tool_fn=_fail_tool)
    fallback = _FakeChatModel(tool_fn=lambda _n, _m: AIMessage(content="fallback ok"))
    monkeypatch.setattr(llm_module, "_build_models", lambda: (primary, fallback))

    msg = llm_module.tool_model([dummy_tool]).invoke("test")
    assert msg.content == "fallback ok"
    assert primary.calls == 1
    assert fallback.calls == 1

    # Missing GOOGLE_API_KEY raises ValueError naming the variable
    bad_settings = Settings(
        ADZUNA_APP_ID="ok_id",
        ADZUNA_APP_KEY="ok_key",
        GOOGLE_API_KEY="your_google_api_key_here",
    )
    monkeypatch.undo()
    monkeypatch.setattr(llm_module, "get_settings", lambda: bad_settings)
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        llm_module._build_models()
