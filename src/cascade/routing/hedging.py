"""Tail-latency hedging: race a secondary after the TTFT budget expires."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any


async def hedge_await[T](
    primary: Callable[[], Coroutine[Any, Any, T]],
    secondary: Callable[[], Coroutine[Any, Any, T]] | None,
    *,
    hedge_after_s: float,
) -> tuple[T, str, bool]:
    """Return (result, winner, hedged). Cancels the loser cleanly.

    If the primary fails before the hedge timer, the secondary is started
    immediately so failover still happens on hedged routes.
    """
    if secondary is None or hedge_after_s <= 0:
        return await primary(), "primary", False

    primary_task: asyncio.Task[T] = asyncio.create_task(primary())
    secondary_task: asyncio.Task[T] | None = None
    hedged = False
    try:
        done, _pending = await asyncio.wait({primary_task}, timeout=hedge_after_s)
        if primary_task in done:
            try:
                return primary_task.result(), "primary", False
            except Exception:
                secondary_task = asyncio.create_task(secondary())
                return await secondary_task, "secondary", False

        hedged = True
        secondary_task = asyncio.create_task(secondary())
        pending: set[asyncio.Task[T]] = {primary_task, secondary_task}
        last_error: BaseException | None = None
        while pending:
            finished, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in finished:
                try:
                    result = task.result()
                except Exception as exc:
                    last_error = exc
                    continue
                for leftover in pending:
                    leftover.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                label = "primary" if task is primary_task else "secondary"
                return result, label, True
        if last_error is not None:
            raise last_error
        raise RuntimeError("hedged calls produced no result")
    finally:
        tasks = [primary_task]
        if secondary_task is not None:
            tasks.append(secondary_task)
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        del hedged
