"""Tests for the HTTP client that talks to the existing C++ backend API."""

from __future__ import annotations

import json

import httpx
import pytest

from agent.backend import BackendClient, BackendError

BASE_URL = "http://backend.test:8080"
TOKEN = "tok-SUPER-SECRET-0123456789"


def client_with(handler, *, base_url: str = BASE_URL, timeout_s: float = 5.0) -> BackendClient:
    return BackendClient(
        base_url, timeout_s=timeout_s, transport=httpx.MockTransport(handler)
    )


async def test_get_json_returns_object_and_sends_auth_and_query_params() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers.get("Authorization")
        seen["params"] = dict(request.url.params)
        return httpx.Response(200, json={"status": "ok", "value": 42})

    client = client_with(handler)

    body = await client.get_json(
        "/api/v1/pipeline/status", TOKEN, params={"id": "p1", "verbose": "1"}
    )

    assert body == {"status": "ok", "value": 42}
    assert seen["method"] == "GET"
    assert seen["url"] == f"{BASE_URL}/api/v1/pipeline/status?id=p1&verbose=1"
    assert seen["authorization"] == f"Bearer {TOKEN}"
    assert seen["params"] == {"id": "p1", "verbose": "1"}


async def test_empty_token_omits_authorization_for_anonymous_probe() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["authorization"] = request.headers.get("Authorization")
        return httpx.Response(200, json={"status": "healthy"})

    client = client_with(handler)

    body = await client.get_json("/health", "")

    assert body == {"status": "healthy"}
    # httpx rejects "Bearer " (empty credential) as an illegal header, which
    # used to make /agent/health report the backend as unreachable.
    assert seen["authorization"] is None


async def test_get_json_skips_none_query_params() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, json={})

    client = client_with(handler)

    await client.get_json(
        "/api/v1/logs", TOKEN, params={"pipeline": "p1", "q": None, "limit": 10}
    )

    assert seen["url"] == f"{BASE_URL}/api/v1/logs?pipeline=p1&limit=10"


async def test_post_json_sends_json_body_and_returns_object() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["authorization"] = request.headers.get("Authorization")
        seen["content_type"] = request.headers.get("Content-Type")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"ok": True})

    client = client_with(handler)

    body = await client.post_json(
        "/api/v1/pipeline/stop", TOKEN, {"id": "p1", "force": False}
    )

    assert body == {"ok": True}
    assert seen == {
        "method": "POST",
        "authorization": f"Bearer {TOKEN}",
        "content_type": "application/json",
        "body": {"id": "p1", "force": False},
    }


async def test_base_url_and_path_joining_tolerates_extra_slashes() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, json={})

    client = client_with(handler, base_url=BASE_URL + "/")

    await client.get_json("api/v1/whoami", TOKEN)

    assert seen["url"] == f"{BASE_URL}/api/v1/whoami"


async def test_error_response_raises_backend_error_with_backend_code() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={
                "error": {"code": "forbidden", "message": "需要研发权限"},
                "debug": {"authorization": f"Bearer {TOKEN}"},
            },
        )

    client = client_with(handler)

    with pytest.raises(BackendError) as caught:
        await client.get_json("/api/v1/pipeline/list", TOKEN)

    exc = caught.value
    assert exc.status == 403
    assert exc.code == "forbidden"
    assert exc.message == "需要研发权限"
    assert TOKEN not in str(exc)
    assert TOKEN not in repr(exc)


async def test_error_response_supports_legacy_string_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "Unauthorized"})

    client = client_with(handler)

    with pytest.raises(BackendError) as caught:
        await client.get_json("/api/v1/whoami", TOKEN)

    exc = caught.value
    assert exc.status == 401
    assert exc.code == "http_401"
    assert exc.message == "Unauthorized"
    assert TOKEN not in str(exc)


async def test_server_error_raises_backend_error_even_for_non_json_body() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal boom")

    client = client_with(handler)

    with pytest.raises(BackendError) as caught:
        await client.post_json("/api/v1/pipeline/start", TOKEN, {"id": "p1"})

    exc = caught.value
    assert exc.status == 500
    assert exc.code == "http_500"
    assert exc.message == "internal boom"


async def test_error_message_never_leaks_token_when_backend_echoes_it() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={
                "error": {
                    "code": f"auth_{TOKEN}",
                    "message": f"bad Authorization: Bearer {TOKEN}",
                }
            },
        )

    client = client_with(handler)

    with pytest.raises(BackendError) as caught:
        await client.get_json("/api/v1/whoami", TOKEN)

    exc = caught.value
    assert TOKEN not in str(exc)
    assert TOKEN not in exc.message
    assert TOKEN not in exc.code
    assert "[redacted]" in exc.message


async def test_timeout_raises_backend_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out", request=request)

    client = client_with(handler, timeout_s=0.01)

    with pytest.raises(BackendError) as caught:
        await client.get_json("/api/v1/pipeline/list", TOKEN)

    exc = caught.value
    assert exc.status == 503
    assert exc.code == "timeout"
    assert TOKEN not in str(exc)


async def test_timeout_override_is_applied_to_that_request() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["timeout"] = request.extensions.get("timeout")
        return httpx.Response(200, json={})

    client = client_with(handler, timeout_s=5.0)

    await client.get_json("/api/v1/pipeline/list", TOKEN, timeout_s=1.25)

    assert seen["timeout"] is not None
    assert seen["timeout"]["read"] == 1.25


async def test_connection_error_raises_backend_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = client_with(handler)

    with pytest.raises(BackendError) as caught:
        await client.get_json("/api/v1/pipeline/list", TOKEN)

    exc = caught.value
    assert exc.status == 503
    assert exc.code == "backend_unreachable"
    assert TOKEN not in str(exc)


async def test_invalid_json_response_maps_to_bad_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    client = client_with(handler)

    with pytest.raises(BackendError) as caught:
        await client.get_json("/api/v1/pipeline/list", TOKEN)

    exc = caught.value
    assert exc.status == 502
    assert exc.code == "bad_json"
    assert TOKEN not in str(exc)


async def test_non_object_json_response_maps_to_bad_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=["not", "an", "object"])

    client = client_with(handler)

    with pytest.raises(BackendError) as caught:
        await client.get_json("/api/v1/pipeline/list", TOKEN)

    exc = caught.value
    assert exc.status == 502
    assert exc.code == "bad_json"


async def test_pooled_requests_keep_credentials_and_timeouts_separate() -> None:
    seen = []

    def handler(request):
        seen.append((request.headers.get("authorization"), request.headers.get("cookie"),
                     request.extensions["timeout"]["read"]))
        return httpx.Response(200, json={}, headers={"set-cookie": "session=private"})

    backend = client_with(handler)
    async with backend.pooled():
        await backend.get_json("/one", "first", timeout_s=1)
        await backend.get_json("/two", "second")
        await backend.get_json("/health", "")
    assert seen == [("Bearer first", None, 1), ("Bearer second", None, 5), (None, None, 5)]


@pytest.mark.parametrize("host, trust_env", [
    ("127.0.0.1", False), ("localhost", False), ("[::1]", False), ("backend.test", True),
])
async def test_local_backend_bypasses_proxy_in_both_client_modes(
    host: str, trust_env: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []
    original = httpx.AsyncClient

    def make_client(**kwargs):
        client = original(**kwargs)
        seen.append(client.trust_env)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", make_client)
    backend = client_with(lambda request: httpx.Response(200, json={"ok": True}),
                          base_url=f"http://{host}:8080")
    await backend.get_json("/health", "")
    async with backend.pooled():
        await backend.get_json("/health", "")
    assert seen == [trust_env, trust_env]
