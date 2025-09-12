from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Dict

import httpx


def _normalize_endpoint(ep: str) -> str:
    if not ep.startswith("/"):
        ep = "/" + ep
    return ep


class UpstreamClient:
    """Small helper for building URLs and streaming POSTs to the upstream model server."""

    def __init__(self, base_url: str, timeout: httpx.Timeout | float | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def build_url(self, endpoint: str) -> str:
        ep = _normalize_endpoint(endpoint)
        base = self.base_url.rstrip("/")
        # If base already ends with /v1, avoid duplicating it when ep also starts with /v1
        if base.endswith("/v1"):
            if ep.startswith("/v1/"):
                ep = ep[3:]  # strip leading '/v1'
            return f"{base}{ep}"
        # Otherwise, ensure /v1 is present exactly once
        if ep.startswith("/v1/"):
            return f"{base}{ep}"
        return f"{base}/v1{ep}"

    @asynccontextmanager
    async def stream_post(self, endpoint: str, headers: Dict[str, str], json: Dict[str, Any]):
        url = self.build_url(endpoint)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream("POST", url, headers=headers, json=json) as r:
                yield r

    async def post(self, endpoint: str, headers: Dict[str, str], json: Dict[str, Any]):
        url = self.build_url(endpoint)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            return await client.post(url, headers=headers, json=json)
