"""Minimal aiohttp app hosting: run an app in-process on a loop-local port."""

from __future__ import annotations

from aiohttp import web


class AppServer:
    """Owns an aiohttp application and its runner lifecycle.

    Subclasses build routes in ``__init__``; ``start`` returns the loop-local
    base URL agents should use. Meant for in-process use (one server beside the
    runner in the same asyncio loop).
    """

    def __init__(self, app: web.Application) -> None:
        self.app = app
        self._runner: web.AppRunner | None = None
        self.base_url: str | None = None

    async def start(self, host: str = "127.0.0.1", port: int = 0) -> str:
        if self._runner is not None:
            raise RuntimeError("server already started")
        self._runner = web.AppRunner(self.app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, host, port)
        await site.start()
        bound_host, bound_port = self._runner.addresses[0][:2]
        if bound_host in ("::", "0.0.0.0"):
            bound_host = "127.0.0.1"
        self.base_url = f"http://{bound_host}:{bound_port}"
        return self.base_url

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
            self.base_url = None
