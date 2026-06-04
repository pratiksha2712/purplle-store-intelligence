"""
sse.py — Server-Sent Events bus for live dashboard updates.
"""
from __future__ import annotations
import asyncio
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class EventBus:
    """Simple in-process pub/sub for SSE subscribers."""

    def __init__(self) -> None:
        self._queues: list[tuple[Optional[str], asyncio.Queue]] = []

    async def subscribe(self, store_id: Optional[str] = None) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=100)
        self._queues.append((store_id, q))
        return q

    async def unsubscribe(self, q: asyncio.Queue) -> None:
        self._queues = [(sid, queue) for sid, queue in self._queues if queue is not q]

    async def publish(self, store_id: str, event: dict) -> None:
        dead = []
        for sid, q in self._queues:
            if sid is None or sid == store_id:
                try:
                    q.put_nowait(event)
                except asyncio.QueueFull:
                    dead.append(q)
        for q in dead:
            await self.unsubscribe(q)


event_bus = EventBus()
