"""Sending an API key to its server, and to nobody else."""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.request import getproxies, proxy_bypass
from uuid import UUID

import httpx

from openshots.errors import KEY_PREFIX

KEY = re.compile(rf"{KEY_PREFIX}([0-9a-f]{{32}})_[0-9a-f]{{32}}_[0-9a-f]{{64}}")


def account_of(key: str) -> str:
    """ID of the account that a key belongs to, which is a part of the key."""
    found = KEY.fullmatch(key)
    if found is None:
        # Do not show it: it can be a real key with a typing error.
        raise ValueError(
            f"this is not an API key: it must be the whole text {KEY_PREFIX}..."
        )
    return str(UUID(found[1]))


def origin(url: httpx.URL) -> tuple[str, str, int | None]:
    """What identifies a server: the scheme, the host and the port."""
    return url.scheme, url.host, url.port or {"http": 80, "https": 443}.get(url.scheme)


def without_password(address: str) -> str:
    """The address of a server, without the user name and password that it can have."""
    return str(httpx.URL(address).copy_with(userinfo=b""))


def is_this_machine(host: str) -> bool:
    return host in ("localhost", "::1") or bool(
        re.fullmatch(r"127(\.\d{1,3}){3}", host)
    )


def check_address(url: httpx.URL) -> None:
    """Refuse to send a key where others could read it."""
    if url.scheme != "https" and not (
        url.scheme == "http" and is_this_machine(url.host)
    ):
        raise ValueError(
            f"an API key is only sent over https, or to this machine, not to "
            f"{url.scheme}://{url.host}. Use an https address, or api_key='' to read "
            "public data without a key"
        )
    if url.userinfo:
        raise ValueError(
            "a server address with a user name cannot be used with an API key: both "
            "are sent in the same header"
        )


@dataclass
class KeyTransport(httpx.BaseTransport):
    """Add the key to the requests for its server, at the last moment.

    The key is added to a copy of the request. It is therefore not in the requests that
    responses, exceptions and logs refer to.
    """

    key: Callable[[], str | None] = field(repr=False)
    """Gives the key of the moment, so that it is never that of another account."""
    server: httpx.URL
    _transport: httpx.BaseTransport | None = field(default=None, repr=False)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        headers = httpx.Headers(request.headers)
        headers.pop("Authorization", None)
        key = self.key()
        if key is not None and origin(request.url) == origin(self.server):
            check_address(request.url)
            headers["Authorization"] = f"Bearer {key}"
        if self._transport is None:
            self._transport = httpx.HTTPTransport(proxy=find_proxy(self.server))
        return self._transport.handle_request(
            httpx.Request(
                request.method,
                request.url,
                headers=headers,
                stream=request.stream,
                extensions=request.extensions,
            )
        )

    def close(self) -> None:
        if self._transport is not None:
            self._transport.close()


def find_proxy(url: httpx.URL) -> str | None:
    """The proxy set by the environment, unless it could read the key.

    An https request goes through a proxy without being readable. An http one is only
    allowed to this machine, and must stay on it.
    """
    if url.scheme != "https" or proxy_bypass(url.host):
        return None
    proxies = getproxies()
    proxy = proxies.get("https") or proxies.get("all")
    return f"http://{proxy}" if proxy and "://" not in proxy else proxy
