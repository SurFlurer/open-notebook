import asyncio
import os
from typing import Any, Optional

from esperanto import LanguageModel
from langchain_core.language_models.chat_models import BaseChatModel
from loguru import logger

from open_notebook.ai.models import model_manager
from open_notebook.utils import token_count
from open_notebook.utils.rate_limiter import build_limiter_from_env, run_limited


_LLM_LIMITER = None


def _get_llm_limiter():
    """Global (process-local) limiter for LLM calls.

    Defaults to max_concurrency=1 when the env var is not set, because many
    OpenAI-compatible providers either don't support concurrency or behave
    poorly under concurrent chat requests.
    """

    global _LLM_LIMITER
    if _LLM_LIMITER is not None:
        return _LLM_LIMITER

    # If user didn't specify explicit concurrency, default to 1.
    if os.environ.get("OPEN_NOTEBOOK_LLM_MAX_CONCURRENT_REQUESTS") is None:
        os.environ["OPEN_NOTEBOOK_LLM_MAX_CONCURRENT_REQUESTS"] = "1"

    _LLM_LIMITER = build_limiter_from_env(
        rpm_env="OPEN_NOTEBOOK_LLM_REQUESTS_PER_MINUTE",
        concurrency_env="OPEN_NOTEBOOK_LLM_MAX_CONCURRENT_REQUESTS",
    )
    return _LLM_LIMITER


class _RateLimitedChatModel:
    """Duck-typed proxy that rate-limits invoke/ainvoke to an underlying chat model.

    We intentionally do NOT subclass BaseChatModel because it's abstract and
    requires implementing internal generation methods. LangGraph/LangChain usage
    in this repo only requires the Runnable interface: invoke/ainvoke.
    """

    def __init__(self, inner: BaseChatModel):
        self._inner = inner

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    async def ainvoke(self, input: Any, config: Optional[dict] = None, **kwargs: Any):
        limiter = _get_llm_limiter()

        async def _call():
            return await self._inner.ainvoke(input, config=config, **kwargs)

        return await run_limited(limiter, _call)

    def invoke(self, input: Any, config: Optional[dict] = None, **kwargs: Any):
        limiter = _get_llm_limiter()
        if limiter is None:
            return self._inner.invoke(input, config=config, **kwargs)

        async def _call():
            async with limiter.limit():
                return await asyncio.to_thread(
                    self._inner.invoke, input, config=config, **kwargs
                )

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None:
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(lambda: asyncio.run(_call()))
                return future.result()

        return asyncio.run(_call())


async def provision_langchain_model(
    content, model_id, default_type, **kwargs
) -> BaseChatModel:
    """
    Returns the best model to use based on the context size and on whether there is a specific model being requested in Config.
    If context > 105_000, returns the large_context_model
    If model_id is specified in Config, returns that model
    Otherwise, returns the default model for the given type
    """
    tokens = token_count(content)
    model = None
    selection_reason = ""

    if tokens > 105_000:
        selection_reason = f"large_context (content has {tokens} tokens)"
        logger.debug(
            f"Using large context model because the content has {tokens} tokens"
        )
        model = await model_manager.get_default_model("large_context", **kwargs)
    elif model_id:
        selection_reason = f"explicit model_id={model_id}"
        model = await model_manager.get_model(model_id, **kwargs)
    else:
        selection_reason = f"default for type={default_type}"
        model = await model_manager.get_default_model(default_type, **kwargs)

    logger.debug(f"Using model: {model}")

    if model is None:
        logger.error(
            f"Model provisioning failed: No model found. "
            f"Selection reason: {selection_reason}. "
            f"model_id={model_id}, default_type={default_type}. "
            f"Please check Settings → Models and ensure a default model is configured for '{default_type}'."
        )
        raise ValueError(
            f"No model configured for {selection_reason}. "
            f"Please go to Settings → Models and configure a default model for '{default_type}'."
        )

    if not isinstance(model, LanguageModel):
        logger.error(
            f"Model type mismatch: Expected LanguageModel but got {type(model).__name__}. "
            f"Selection reason: {selection_reason}. "
            f"model_id={model_id}, default_type={default_type}."
        )
        raise ValueError(
            f"Model is not a LanguageModel: {model}. "
            f"Please check that the model configured for '{default_type}' is a language model, not an embedding or speech model."
        )

    chain = model.to_langchain()
    # Wrap with limiter (no-op if env vars are not set; concurrency defaults to 1).
    return _RateLimitedChatModel(chain)
