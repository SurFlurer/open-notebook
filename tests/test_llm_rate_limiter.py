import asyncio

import pytest


@pytest.mark.asyncio
async def test_llm_limiter_serializes_ainvoke(monkeypatch):
    """When OPEN_NOTEBOOK_LLM_MAX_CONCURRENT_REQUESTS=1, concurrent ainvoke calls are serialized."""

    # Configure limiter
    monkeypatch.setenv("OPEN_NOTEBOOK_LLM_MAX_CONCURRENT_REQUESTS", "1")
    monkeypatch.delenv("OPEN_NOTEBOOK_LLM_REQUESTS_PER_MINUTE", raising=False)

    # Reset module-level cache by reloading
    import importlib
    import open_notebook.ai.provision as provision

    importlib.reload(provision)

    active = 0
    max_active = 0
    lock = asyncio.Lock()

    class FakeInner:
        async def ainvoke(self, _input, config=None, **kwargs):
            nonlocal active, max_active
            async with lock:
                active += 1
                max_active = max(max_active, active)
            await asyncio.sleep(0.03)
            async with lock:
                active -= 1
            return {"ok": True}

        def invoke(self, _input, config=None, **kwargs):  # pragma: no cover
            return {"ok": True}

    wrapped = provision._RateLimitedChatModel(FakeInner())

    await asyncio.gather(
        wrapped.ainvoke("a"),
        wrapped.ainvoke("b"),
        wrapped.ainvoke("c"),
    )

    assert max_active == 1
