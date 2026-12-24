"""Where an API key can be found: in requests to its server, and nowhere else."""

import logging
import traceback
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import httpx
import pytest

from openshots import (
    AuthenticationError,
    LocalStore,
    NewKey,
    NotAllowedError,
    OSRClient,
    OSRError,
    WithdrawnError,
)
from openshots.keys import find_proxy, without_password
from tests.stand_ins import ACCOUNT, KEY

SECRET = KEY[-64:]


@dataclass
class Listener:
    """A real server on this machine, which records what it receives."""

    status: int = 200
    location: str | None = None
    body: bytes = b'{"items": [], "next_cursor": null}'
    received: list[tuple[str, str | None]] = field(default_factory=list)
    address: str = ""

    def start(self) -> ThreadingHTTPServer:
        listener = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                authorization = self.headers["Authorization"]
                listener.received.append((self.path, authorization))
                self.send_response(listener.status)
                if listener.location is not None:
                    self.send_header("Location", listener.location)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(listener.body)))
                self.end_headers()
                self.wfile.write(listener.body)

            do_CONNECT = do_GET

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = f"http://127.0.0.1:{server.server_port}"
        Thread(target=server.serve_forever, daemon=True).start()
        return server


@pytest.fixture
def listeners() -> Iterator[tuple[Listener, Listener]]:
    pair = Listener(), Listener()
    servers = [listener.start() for listener in pair]
    yield pair
    for server in servers:
        server.shutdown()
        server.server_close()


def test_the_key_goes_to_its_server_only(listeners):
    ours, other = listeners
    with OSRClient(ours.address, api_key=KEY) as client:
        assert list(client.iter_collections()) == []
        assert ours.received == [("/collections?limit=100", f"Bearer {KEY}")]
        # Neither by a redirection to another server, nor by a path that is a whole URL.
        ours.status, ours.location = 307, f"{other.address}/collections"
        with pytest.raises(OSRError, match=f"at another address, {other.address}"):
            list(client.iter_collections())
        assert other.received == []
        client.client.get("/collections", follow_redirects=True)
        client.client.get(f"{other.address}/x", headers={"Authorization": "Bearer x"})
        assert other.received == [("/collections", None), ("/x", None)]
    with OSRClient(ours.address) as client:
        with pytest.raises(OSRError):
            client.account()
        assert ours.received[-1] == ("/account", None)


def test_a_proxy_does_not_receive_the_key(listeners, monkeypatch):
    ours, proxy = listeners
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, proxy.address)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    with OSRClient(ours.address, api_key=KEY) as client:
        list(client.iter_collections())
    assert proxy.received == [] and len(ours.received) == 1
    # An encrypted connection can go through it, without showing its content.
    assert find_proxy(httpx.URL("https://server.example")) == proxy.address
    proxy.status = 502
    with (
        OSRClient("https://server.example", api_key=KEY) as client,
        pytest.raises(httpx.ProxyError),
    ):
        client.account()
    assert proxy.received == [("server.example:443", None)]
    monkeypatch.setenv("NO_PROXY", "server.example")
    assert find_proxy(httpx.URL("https://server.example")) is None
    monkeypatch.delenv("NO_PROXY")
    monkeypatch.setenv("HTTPS_PROXY", "proxy.example:3128")
    monkeypatch.setenv("https_proxy", "proxy.example:3128")
    proxied = find_proxy(httpx.URL("https://server.example"))
    assert proxied == "http://proxy.example:3128"


@pytest.mark.parametrize(
    "address",
    [
        "http://server.example",
        "http://192.168.1.2:8000",
        "http://localhost.example",
        "http://127.0.0.1.example",
        "http://user@127.0.0.1.example",
        "http://[::2]:8000",
        "ftp://localhost",
        "https://user:password@server.example",
        "http://user:password@localhost",
    ],
)
def test_the_key_is_not_sent_where_others_can_read_it(address, monkeypatch, httpx_mock):
    with pytest.raises(ValueError) as error:
        OSRClient(address, api_key=KEY)
    assert "password@" not in str(error.value) and SECRET not in str(error.value)
    monkeypatch.setenv("OSR_API_KEY", KEY)
    with pytest.raises(ValueError):
        OSRClient(address)
    # Without a key, any address can be read. It can change after the checks.
    client = OSRClient(address, api_key="")
    assert client.api_key is None
    client.api_key = KEY
    with pytest.raises(ValueError):
        client.account()
    assert httpx_mock.get_requests() == []


def test_the_account_is_always_that_of_the_key_that_is_sent(httpx_mock):
    client = OSRClient(api_key=KEY)
    httpx_mock.add_response(json={}, is_reusable=True)
    client.account()
    other = KEY.replace("1", "4")
    client.api_key = other
    client.account()
    sent = [r.headers["Authorization"] for r in httpx_mock.get_requests()]
    assert sent == [f"Bearer {KEY}", f"Bearer {other}"]
    assert client.account_id == ACCOUNT.replace("1", "4")


def test_addresses_on_this_machine():
    for address in ("http://localhost:8000", "http://127.0.0.1", "http://[::1]:8000"):
        assert OSRClient(address, api_key=KEY).account_id == ACCOUNT
    assert OSRClient(api_key=KEY).account_id == ACCOUNT


def test_the_key_of_the_environment_is_for_the_server_of_the_environment(
    monkeypatch, httpx_mock
):
    monkeypatch.setenv("OSR_API_KEY", f"{KEY}\n")
    assert OSRClient("https://one.example").api_key == KEY
    monkeypatch.setenv("OSR_SERVER_URL", "https://one.example")
    assert OSRClient().api_key == KEY
    assert OSRClient("https://one.example:443/").api_key == KEY
    other = OSRClient("https://two.example")
    assert other.api_key is None and other.account_id is None
    httpx_mock.add_response(status_code=401, json={"error": "no key"})
    with pytest.raises(AuthenticationError, match="OSR_API_KEY was not sent"):
        other.account()
    given = f"{KEY[:-1]}4"
    assert OSRClient("https://one.example", api_key=given).api_key == given


def test_a_wrong_text_is_refused_without_showing_it():
    for text in (KEY[:-1], f"{KEY}0", KEY.upper(), f"{KEY} {KEY}", "password"):
        with pytest.raises(ValueError, match="not an API key") as error:
            OSRClient(api_key=text)
        assert text not in str(error.value) and SECRET not in repr(error.value)


def test_errors_say_what_is_wrong_and_never_show_the_key(httpx_mock, caplog):
    caplog.set_level(logging.DEBUG)
    client = OSRClient(api_key=KEY)
    cases = [
        (401, {"error": "invalid API key"}, AuthenticationError, "api_key= or OSR_AP"),
        (403, {"error": "for moderators"}, NotAllowedError, "for moderators"),
        (404, {"error": "resource not found"}, OSRError, "404 resource not found"),
        (409, {"error": f"you sent {KEY}!"}, OSRError, r"you sent \[API key\]!"),
        (410, {"error": "gone", "reason": "wrong"}, WithdrawnError, "410 gone"),
        (500, ["?"], OSRError, "500"),
    ]
    for status, body, kind, message in cases:
        httpx_mock.add_response(status_code=status, json=body)
        with pytest.raises(kind, match=message) as error:
            client.get_collection("x")
        assert isinstance(error.value, httpx.HTTPStatusError)
        assert error.value.response.status_code == status
        if isinstance(error.value, WithdrawnError):
            assert error.value.reason == "wrong"
        shown = "".join(traceback.format_exception(error.value))
        for text in (shown, repr(error.value), str(vars(error.value))):
            assert SECRET not in text
        # Not even in what an error reporter could look into.
        request = error.value.request
        assert "Authorization" not in request.headers
        assert "Authorization" not in error.value.response.request.headers
    httpx_mock.add_response(status_code=502, text="<html>" + "x" * 10**6 + KEY)
    with pytest.raises(OSRError) as error:
        client.get_collection("x")
    assert len(str(error.value)) < 1200
    httpx_mock.add_exception(httpx.ConnectError("no route"))
    with pytest.raises(httpx.ConnectError) as failure:
        client.get_collection("x")
    assert "Authorization" not in failure.value.request.headers
    assert len(httpx_mock.get_requests()) == len(cases) + 2
    assert all(
        request.headers["Authorization"] == f"Bearer {KEY}"
        for request in httpx_mock.get_requests()
    )
    assert "collections/x" in caplog.text and SECRET not in caplog.text


def test_the_key_is_not_in_texts_nor_in_the_local_file(tmp_path: Path):
    client = OSRClient(api_key=KEY)
    http = client.client
    store = LocalStore(tmp_path / "runs.sqlite3")
    for text in (repr(client), str(client), repr(http), repr(vars(http))):
        assert SECRET not in text
    assert "api_key" not in repr(client)
    new = NewKey("id", "laptop", None, KEY)
    assert SECRET not in repr(new) and new.key == KEY
    assert not store.path.exists()
    client.close()


def test_a_wrong_key_is_not_reported_as_a_bad_server(httpx_mock):
    httpx_mock.add_response(status_code=401, json={"error": "invalid API key"})
    with pytest.raises(AuthenticationError):
        OSRClient(api_key=KEY).health_check()
    httpx_mock.add_exception(httpx.ConnectError("down"))
    assert not OSRClient(api_key=KEY).health_check()


def test_passwords_are_removed_from_addresses():
    assert without_password("https://a:b@c.example/x") == "https://c.example/x"
