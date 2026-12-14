"""LLM factory: Groq (`openai/gpt-oss-120b`) primary + Gemini Flash fallback."""

from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from src.config import Settings, get_settings

DEFAULT_REQUEST_TIMEOUT_SEC = 30.0
# Keep Groq retries at 0 so 429 Retry-After sleeps don't stall fallback to Gemini.
DEFAULT_PRIMARY_RETRIES = 0
DEFAULT_FALLBACK_RETRIES = 2


def build_primary_llm(
    temperature: float = 0.0,
    settings: Settings | None = None,
) -> ChatGroq:
    """Create the primary Groq chat model configured via `.env`."""
    cfg = settings or get_settings()
    return ChatGroq(
        model_name=cfg.groq_model,
        groq_api_key=cfg.groq_api_key.get_secret_value(),
        temperature=temperature,
        request_timeout=DEFAULT_REQUEST_TIMEOUT_SEC,
        max_retries=DEFAULT_PRIMARY_RETRIES,
    )


def build_fallback_llm(
    temperature: float = 0.0,
    settings: Settings | None = None,
) -> ChatGoogleGenerativeAI:
    """Create the Gemini Flash fallback model configured via `.env`."""
    cfg = settings or get_settings()
    return ChatGoogleGenerativeAI(
        model=cfg.gemini_fallback_model,
        google_api_key=cfg.gemini_api_key.get_secret_value(),
        temperature=temperature,
        timeout=DEFAULT_REQUEST_TIMEOUT_SEC,
        max_retries=DEFAULT_FALLBACK_RETRIES,
    )


def build_secondary_groq_llm(
    temperature: float = 0.0,
    settings: Settings | None = None,
) -> ChatGroq:
    """Secondary Groq model (`qwen/qwen3.8-27b`) with an independent 8k TPM quota bucket."""
    cfg = settings or get_settings()
    return ChatGroq(
        model_name="qwen/qwen3.8-27b",
        groq_api_key=cfg.groq_api_key.get_secret_value(),
        temperature=temperature,
        request_timeout=DEFAULT_REQUEST_TIMEOUT_SEC,
        max_retries=DEFAULT_PRIMARY_RETRIES,
    )


def build_llm(
    tools: Sequence[BaseTool] | None = None,
    temperature: float = 0.0,
    settings: Settings | None = None,
) -> Runnable:
    """Return a Groq -> Gemini Flash -> Secondary Groq fallback runnable.

    Tools are bound to each provider *before* attaching `.with_fallbacks()` because
    `RunnableWithFallbacks` does not propagate `.bind_tools()` to inner models.
    """
    primary: BaseChatModel = build_primary_llm(temperature=temperature, settings=settings)
    fallback_gemini: BaseChatModel = build_fallback_llm(temperature=temperature, settings=settings)
    fallback_qwen: BaseChatModel = build_secondary_groq_llm(temperature=temperature, settings=settings)

    if tools:
        tool_list = list(tools)
        return primary.bind_tools(tool_list).with_fallbacks(
            [
                fallback_gemini.bind_tools(tool_list),
                fallback_qwen.bind_tools(tool_list),
            ]
        )

    return primary.with_fallbacks([fallback_gemini, fallback_qwen])
