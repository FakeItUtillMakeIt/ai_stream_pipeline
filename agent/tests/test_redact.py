"""Direct tests for the centralized credential redaction helpers.

The helpers live in ``agent.redact`` and are shared by every tool module; no
tool may carry a second sanitizer implementation of its own.
"""

from __future__ import annotations

from agent.redact import redact_obj, redact_text, sanitize_url


def test_redact_text_masks_required_secret_shapes() -> None:
    raw = (
        "Authorization: Bearer abc.def.ghi "
        "api_key=sk-abc password=hunter2 token=tok-123 "
        "connect rtsp://admin:cam-pass@10.0.0.5:554/live"
        "?token=query-secret&t=media-signature&mode=1 failed"
    )

    text = redact_text(raw)

    for secret in (
        "abc.def.ghi",
        "sk-abc",
        "hunter2",
        "tok-123",
        "cam-pass",
        "query-secret",
        "media-signature",
    ):
        assert secret not in text
    assert "Bearer [redacted]" in text
    assert "password=[redacted]" in text
    assert "token=[redacted]" in text
    assert "rtsp://***@10.0.0.5:554/live" in text
    assert "mode=1" in text


def test_redact_text_masks_scheme_less_userinfo() -> None:
    text = redact_text("login failed for pushuser:pushpass@live.example")
    assert "pushpass" not in text
    assert "pushuser" not in text
    assert "***@live.example" in text


def test_redact_text_is_safe_for_non_strings() -> None:
    assert redact_text(None) == ""
    assert redact_text(7) == ""


def test_redact_obj_recurses_drops_secret_keys_and_redacts_strings() -> None:
    payload = {
        "api_key": "sk-raw-secret",
        "pipeline": "p1",
        "nested": {
            "password": "hunter2",
            "note": "Authorization: Bearer abc.def",
            "keep": 3,
        },
        "items": [
            "token=abc123",
            {"secret": "gone", "safe": "rtsp://u:p@host/live"},
            7,
        ],
        "enabled": True,
    }

    result = redact_obj(payload)

    assert "api_key" not in result
    assert result["pipeline"] == "p1"
    assert result["enabled"] is True
    assert result["nested"]["keep"] == 3
    assert "password" not in result["nested"]
    assert "abc.def" not in result["nested"]["note"]
    assert result["items"][0] == "token=[redacted]"
    assert result["items"][1] == {"safe": "rtsp://***@host/live"}
    assert result["items"][2] == 7


def test_redact_obj_drops_secret_shaped_dict_keys() -> None:
    result = redact_obj(
        {
            "sk-live-key-SECRET-0123456789": "leaked",
            "Bearer abc.def.ghi": "leaked",
            "safe": "ok",
        }
    )

    assert result == {"safe": "ok"}


def test_sanitize_url_masks_userinfo_and_query_secrets() -> None:
    url = sanitize_url(
        "rtsp://admin:pw@cam.local:554/live?token=abc&t=media-token&mode=1"
    )
    assert url == "rtsp://***@cam.local:554/live?token=***&t=***&mode=1"
