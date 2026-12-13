"""Gemini LLM integration via LangChain with retry and fallback (API §9)."""

from __future__ import annotations

from typing import Any, Sequence

from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from talent_scout.config import get_settings, validate_required_keys


def _build_models() -> tuple[ChatGoogleGenerativeAI, ChatGoogleGenerativeAI]:
    """Instantiate primary and fallback Gemini chat models from Settings."""
    settings = get_settings()
    validate_required_keys(settings)
    primary = ChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=settings.google_api_key,
        timeout=60,
        max_retries=2,
    )
    fallback = ChatGoogleGenerativeAI(
        model=settings.llm_fallback_model,
        google_api_key=settings.google_api_key,
        timeout=60,
        max_retries=2,
    )
    return primary, fallback


def structured(schema: type[BaseModel], llm: Any = None) -> Runnable:
    """Return a structured-output runnable for `schema` with retry and fallback.

    If `llm` is provided (e.g. a fake model in tests), bind `schema` directly to it.
    """
    if llm is not None:
        return llm.with_structured_output(schema)

    primary, fallback = _build_models()
    return (
        primary.with_structured_output(schema)
        .with_retry(stop_after_attempt=2)
        .with_fallbacks([fallback.with_structured_output(schema)])
    )


def tool_model(tools: Sequence[BaseTool], llm: Any = None) -> Runnable:
    """Return a tool-bound chat model runnable with fallback.

    If `llm` is provided (e.g. a fake model in tests), bind `tools` directly to it.
    """
    tool_list = list(tools)
    if llm is not None:
        return llm.bind_tools(tool_list)

    primary, fallback = _build_models()
    return primary.bind_tools(tool_list).with_fallbacks([fallback.bind_tools(tool_list)])
