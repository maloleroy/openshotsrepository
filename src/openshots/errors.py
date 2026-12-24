"""What a server refused, and why. A key never appears in these messages."""

import re

import httpx

MAX_MESSAGE = 1000
"""Number of characters shown of what a server answers."""
KEY_PREFIX = "osr_key_"


class OSRError(httpx.HTTPStatusError):
    """The server refused a request. `response` is its answer."""


class AuthenticationError(OSRError):
    """The API key is missing or wrong, or was revoked."""


class NotAllowedError(OSRError):
    """The account of the API key does not have this right."""


class WithdrawnError(OSRError):
    """The record was public, and a moderator withdrew it."""

    @property
    def reason(self) -> str:
        return _field(self.response, "reason")


ERRORS = {401: AuthenticationError, 403: NotAllowedError, 410: WithdrawnError}


def error_of(response: httpx.Response, hint: str = "") -> OSRError:
    """Describe an answer that is not a success. The message says nothing of the key."""
    if response.is_redirect:
        text = (
            f"the server is at another address, {response.headers['location']}. Use "
            "that address if you trust it: redirections are never followed"
        )
    else:
        text = _field(response, "error") or response.text or response.reason_phrase
    # A proxy can answer with a page, or repeat what it received.
    text = " ".join(re.sub(rf"{KEY_PREFIX}\w*", "[API key]", text).split())
    if len(text) > MAX_MESSAGE:
        text = f"{text[:MAX_MESSAGE]}..."
    request = response.request
    message = f"{request.method} {request.url.path}: {response.status_code} {text}"
    kind = ERRORS.get(response.status_code, OSRError)
    return kind(message + hint, request=request, response=response)


def _field(response: httpx.Response, name: str) -> str:
    """Read a text in the JSON of an error, or return nothing."""
    if response.headers.get("content-type", "").split(";")[0] != "application/json":
        return ""
    body = response.json()
    value = body.get(name) if isinstance(body, dict) else None
    return value if isinstance(value, str) else ""
