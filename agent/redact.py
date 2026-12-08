"""Central redaction helpers shared by every agent tool.

No credential may leave a tool result, card, log line, or error message. The
tool modules import these helpers instead of carrying their own sanitizer
copies so coverage and behavior stay in one place.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_SECRET_KEY_RE = re.compile(
    r"(?i)^(?:.*[_-])?(?:api[_-]?key|apikey|access[_-]?token|auth[_-]?token|"
    r"token|password|passwd|secret)$"
)
_URL_USERINFO_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)[^/\s@]+@")
_BARE_USERINFO_RE = re.compile(
    r"(?<![\w@:])([A-Za-z0-9._~%+-]+):([^\s/@]+)@"
)
_BEARER_RE = re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/-]+=*")
_SK_RE = re.compile(r"sk-[A-Za-z0-9_-]{3,}")
_URL_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&])(t|sig|signature|apikey|api[_-]?key|access[_-]?token|"
    r"auth[_-]?token|token|password|passwd|secret)=([^&\s]+)"
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|apikey|access[_-]?token|auth[_-]?token|token|"
    r"password|passwd|secret)\s*([=:])\s*([^\s&,;]+)"
)

#: Longest tool name echoed to the model or audit log.
TOOL_NAME_MAX = 64


def is_secret_key(key: str) -> bool:
    """Return whether a dict key names a credential."""

    return bool(_SECRET_KEY_RE.match(key.strip()))


def redact_text(text: str) -> str:
    """Mask bearer tokens, API keys, query credentials, and URL userinfo."""

    if not isinstance(text, str):
        return ""
    text = _BEARER_RE.sub("Bearer [redacted]", text)
    text = _SK_RE.sub("[redacted]", text)
    text = _URL_USERINFO_RE.sub(r"\1***@", text)
    text = _BARE_USERINFO_RE.sub("***@", text)
    text = _URL_QUERY_SECRET_RE.sub(
        lambda match: f"{match.group(1)}{match.group(2)}=[redacted]", text
    )
    text = _KV_SECRET_RE.sub(
        lambda match: f"{match.group(1)}{match.group(2)}[redacted]", text
    )
    return text


def redact_tool_name(name: Any, max_length: int = TOOL_NAME_MAX) -> str:
    """Return a redacted, bounded tool name for messages/trace/audit.

    Tool names are normally static and safe, but a model can invent one and a
    fake/custom registry could echo a credential-shaped string. Never let that
    reach the LLM or audit unredacted.
    """

    if isinstance(name, str):
        text = name
    elif name is None:
        text = ""
    else:
        text = str(name)
    return redact_text(text.strip())[:max_length]


def sanitize_url(url: Any) -> str:
    """Return a URL with userinfo and secret query values masked."""

    if not isinstance(url, str) or not url.strip():
        return ""
    text = url.strip()
    try:
        parts = urlsplit(text)
    except ValueError:
        return redact_text(text)
    if not parts.scheme and not parts.netloc:
        return redact_text(text)

    host = parts.hostname
    if host:
        try:
            port = parts.port
        except ValueError:
            port = None
        host_text = f"[{host}]" if ":" in host and not host.startswith("[") else host
        if parts.username is not None or parts.password is not None:
            host_text = "***@" + host_text
        if port is not None:
            host_text += f":{port}"
        netloc = host_text
    else:
        netloc = redact_text(parts.netloc)

    pairs = parse_qsl(parts.query, keep_blank_values=True)
    query = urlencode(
        [
            (
                key,
                "***"
                if is_secret_key(key)
                or key.strip().lower() in {"t", "sig", "signature"}
                else value,
            )
            for key, value in pairs
        ],
        doseq=True,
        safe="*",
    )
    return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))


def redact_obj(obj: Any) -> Any:
    """Recursively drop secret dict keys and redact string values.

    Keys are checked both by credential name (``is_secret_key``) and by the
    text redactor. A key whose redacted form differs is dropped rather than
    renamed, so ``{"sk-live-...": value}`` cannot reach the LLM/audit and
    multiple poisoned keys cannot collide on one redacted name.
    """

    if isinstance(obj, dict):
        cleaned: dict[Any, Any] = {}
        for key, item in obj.items():
            if not isinstance(key, str):
                continue
            if is_secret_key(key) or redact_text(key) != key:
                continue
            cleaned[key] = redact_obj(item)
        return cleaned
    if isinstance(obj, (list, tuple)):
        return [redact_obj(item) for item in obj]
    if isinstance(obj, str):
        return redact_text(obj)
    return obj
