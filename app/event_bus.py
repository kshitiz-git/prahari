from __future__ import annotations

import asyncio
import contextlib
from typing import AsyncIterator, Dict, Set

MAX_QUEUED_PER_CLIENT = 200


class EventBus:
    """Fan-out of pipeline events to every connected WebSocket client."""

    def __init__(self) -> None:
        self.connections: Set[asyncio.Queue] = set()

    @property
    def client_count(self) -> int:
        return len(self.connections)

    @contextlib.asynccontextmanager
    async def subscription(self) -> AsyncIterator[asyncio.Queue]:
        queue: asyncio.Queue = asyncio.Queue()
        self.connections.add(queue)
        try:
            yield queue
        finally:
            self.connections.discard(queue)

    async def broadcast(self, message: Dict) -> None:
        for queue in list(self.connections):
            if queue.qsize() >= MAX_QUEUED_PER_CLIENT:
                # a client that cannot keep up loses its oldest event, never the newest
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            queue.put_nowait(message)
