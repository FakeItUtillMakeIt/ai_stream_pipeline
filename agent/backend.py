"""Async HTTP client for the existing Sevnce C++ backend API.

Tools use this client to call the C++ service on behalf of the current user,
always forwarding that user's bearer token. Failures are normalised into
:class:`BackendError` so callers never have to translate ``httpx`` exceptions
and can safely surface the error text without leaking credentials.
"""

from __future__ import annotations

from contextlib import asynccontextmanager, nullcontext
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

_REDACTED = "[redacted]"


class BackendError(Exception):
    """A failed backend request with a stable status/code/message shape."""

    status: int
    code: str
    message: str

    def __init__(self, status: int, code: str, message: str) -> None:
        self.status = status
        self.code = code
        self.message = message
        super().__init__(f"backend error {status} ({code}): {message}")


def _redact_token(text: str, token: str) -> str:
    """Remove the caller's token (raw or URL-encoded) from backend text."""

    if not token:
        return text
    for variant in {token, quote(token, safe="")}:
        if variant:
            text = text.replace(variant, _REDACTED)
    return text


def _error_from_response(response: httpx.Response, token: str) -> BackendError:
    """Build a :class:`BackendError` from a non-2xx backend response.

    The C++ service currently returns two shapes:
    ``{"error": {"code": "...", "message": "..."}}`` for newer endpoints and
    ``{"error": "text"}`` for most legacy ones. Both are accepted; when no code
    is supplied, ``http_<status>`` is used.
    """

    status = response.status_code
    code = f"http_{status}"
    message = response.reason_phrase or f"HTTP {status}"

    try:
        payload: Any = response.json()
    except ValueError:
        text = response.text.strip()
        if text:
            message = text
    else:
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                raw_code = error.get("code")
                if isinstance(raw_code, str) and raw_code.strip():
                    code = raw_code.strip()
                raw_message = error.get("message")
                if isinstance(raw_message, str) and raw_message.strip():
                    message = raw_message.strip()
            elif isinstance(error, str) and error.strip():
                message = error.strip()
            else:
                raw_code = payload.get("code")
                if isinstance(raw_code, str) and raw_code.strip():
                    code = raw_code.strip()
                raw_message = payload.get("message")
                if isinstance(raw_message, str) and raw_message.strip():
                    message = raw_message.strip()

    return BackendError(
        status,
        _redact_token(code, token),
        _redact_token(message, token),
    )


class BackendClient:
    """Small JSON-over-HTTP client for the C++ backend."""

    def __init__(
        self,
        base_url: str,
        timeout_s: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._transport = transport
        self._pool: httpx.AsyncClient | None = None

    def _client(self) -> httpx.AsyncClient:
        # The proxy may interpret loopback as its own host. Keep local bearer
        # requests on this machine, even if the shell omitted NO_PROXY.
        local = urlsplit(self.base_url).hostname in {"localhost", "127.0.0.1", "::1"}
        return httpx.AsyncClient(transport=self._transport, trust_env=not local)

    @asynccontextmanager
    async def pooled(self):
        """Bind the pool to the ASGI lifespan and its event loop."""
        async with self._client() as client:
            self._pool = client
            try:
                yield
            finally:
                self._pool = None

    async def get_json(
        self,
        path: str,
        token: str,
        params: dict | None = None,
        timeout_s: float | None = None,
    ) -> dict:
        """GET ``path`` and return its JSON object body."""

        return await self._request_json(
            "GET", path, token, params=params, timeout_s=timeout_s
        )

    async def post_json(
        self,
        path: str,
        token: str,
        body: dict,
        timeout_s: float | None = None,
    ) -> dict:
        """POST ``body`` as JSON to ``path`` and return its JSON object body."""

        return await self._request_json(
            "POST", path, token, json_body=body, timeout_s=timeout_s
        )

    async def _request_json(
        self,
        method: str,
        path: str,
        token: str,
        *,
        params: dict | None = None,
        json_body: dict | None = None,
        timeout_s: float | None = None,
    ) -> dict:
        timeout = self.timeout_s if timeout_s is None else timeout_s
        url = f"{self.base_url}/{path.lstrip('/')}"
        query = None
        if params is not None:
            query = {key: value for key, value in params.items() if value is not None}
        headers: dict[str, str] = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        try:
            scope = nullcontext(self._pool) if self._pool else self._client()
            async with scope as client:
                request = client.build_request(
                    method, url, params=query, json=json_body, headers=headers, timeout=timeout,
                )
                # Connection reuse must never forward another caller's cookies.
                request.headers.pop("cookie", None)
                response = await client.send(request)
        except httpx.TimeoutException:
            raise BackendError(
                503,
                "timeout",
                f"backend request timed out after {timeout:g}s",
            ) from None
        except httpx.TransportError:
            raise BackendError(
                503, "backend_unreachable", "backend request failed"
            ) from None

        if not response.is_success:
            raise _error_from_response(response, token)

        try:
            payload: Any = response.json()
        except ValueError:
            raise BackendError(
                502, "bad_json", "backend returned invalid JSON"
            ) from None
        if not isinstance(payload, dict):
            raise BackendError(
                502, "bad_json", "backend returned a non-object JSON payload"
            )
        return payload
