import pytest
from utils import *
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# These tests run against a router (no model): the checks under test happen before a request reaches a model.

server: ServerProcess

TEST_API_KEY = "sk-this-is-the-secret-key"


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.router()


def _get(path: str, headers: dict) -> requests.Response:
    return requests.get(server.make_url(path), headers=headers, timeout=DEFAULT_REQUEST_TIMEOUT)


def test_access_public_endpoint():
    global server
    server.api_key = TEST_API_KEY
    server.start()
    res = server.make_request("GET", "/health")
    assert res.status_code == 200
    assert "error" not in res.body


@pytest.mark.parametrize("api_key", [None, "invalid-key"])
def test_incorrect_api_key(api_key: str):
    global server
    server.api_key = TEST_API_KEY
    server.start()
    res = server.make_request("GET", "/v1/models", headers={
        "Authorization": f"Bearer {api_key}" if api_key else None,
    })
    assert res.status_code == 401
    assert "error" in res.body
    assert res.body["error"]["type"] == "authentication_error"


@pytest.mark.parametrize("header", ["Authorization", "X-Api-Key"])
def test_correct_api_key(header: str):
    global server
    server.api_key = TEST_API_KEY
    server.start()
    res = server.make_request("GET", "/v1/models", headers={
        header: f"Bearer {TEST_API_KEY}" if header == "Authorization" else TEST_API_KEY,
    })
    assert res.status_code == 200
    assert "error" not in res.body


@pytest.mark.parametrize("cors_origins,cors_credentials,origin,cors_header,cors_header_value", [
    (None, None, "localhost", "Access-Control-Allow-Origin", "localhost"),
    (None, None, "web.mydomain.fr", "Access-Control-Allow-Origin", "web.mydomain.fr"),
    (None, None, "origin", "Access-Control-Allow-Credentials", "true"),
    (None, None, "web.mydomain.fr", "Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"),
    (None, None, "web.mydomain.fr", "Access-Control-Allow-Headers", "*"),
    ("*", False, "web.mydomain.fr", "Access-Control-Allow-Origin", "*"),
    ("https://a.example, https://b.example", None, "https://a.example", "Access-Control-Allow-Origin", "https://a.example"),
    ("https://a.example, https://b.example", None, "https://b.example", "Access-Control-Allow-Origin", "https://b.example"),
    ("https://a.example, https://b.example", None, "https://c.example", "Access-Control-Allow-Origin", None),
])
def test_cors_options(cors_origins: str | None, cors_credentials: bool | None, origin: str, cors_header: str, cors_header_value: str | None):
    global server
    server.cors_origins = cors_origins
    server.cors_credentials = cors_credentials
    server.start()
    res = server.make_request("OPTIONS", "/completions", headers={
        "Origin": origin,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "Authorization",
    })
    assert res.status_code == 200
    if cors_header_value is None:
        assert cors_header not in res.headers
    else:
        assert res.headers[cors_header] == cors_header_value


# --cors-origins localhost means same-origin only: no origin is echoed back, not even another localhost port
@pytest.mark.parametrize("origin", [
    "http://localhost",
    "http://localhost:8080",
    "http://127.0.0.1:3000",
    "http://[::1]:3000",
    "http://evil.com",
    "http://localhost.evil.com",
])
def test_cors_origins_localhost_no_cross_origin_header(origin: str):
    global server
    server.cors_origins = "localhost"
    server.start()
    res = server.make_request("OPTIONS", "/completions", headers={
        "Origin": origin,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "Authorization",
    })
    assert res.status_code == 200
    assert "Access-Control-Allow-Origin" not in res.headers


@pytest.mark.parametrize("feature", ["server_tools", "ui_mcp_proxy"])
def test_cors_origins_defaults_to_localhost(feature: str):
    global server
    if feature == "server_tools":
        server.server_tools = "all"
    else:
        server.ui_mcp_proxy = True
    server.start()
    res = server.make_request("GET", "/props", headers={"Origin": f"http://127.0.0.1:{server.server_port}"})
    assert res.status_code == 200
    res = server.make_request("GET", "/props", headers={"Origin": "http://localhost:5173"})
    assert res.status_code == 403


@pytest.mark.parametrize("headers,expected_status", [
    ({}, 200),                                                    # non-browser client
    ({"Origin": "http://127.0.0.1:{port}"}, 200),                 # same-origin
    ({"Origin": "http://localhost:3000"}, 403),                   # other localhost app
    ({"Origin": "http://evil.com"}, 403),                         # cross-origin request
    ({"Origin": "http://localhost.evil.com"}, 403),
    ({"Origin": "null"}, 403),                                    # sandboxed iframe / file://
    ({"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors"}, 403),
])
def test_cors_origins_localhost_blocks_cross_origin_requests(headers: dict, expected_status: int):
    global server
    server.cors_origins = "localhost"
    server.start()
    headers = {k: v.format(port=server.server_port) for k, v in headers.items()}
    assert _get("/props", headers).status_code == expected_status


@pytest.mark.parametrize("host,headers,expected_status", [
    ("localhost",       {}, 200),
    ("127.0.0.1",       {}, 200),
    ("127.0.0.2",       {}, 200),
    ("[::1]",           {}, 200),
    ("0.0.0.0",         {}, 200),
    ("evil.com",        {"Origin": "http://evil.com:{port}"}, 403),     # rebinding, Origin matches Host
    ("evil.com",        {"Sec-Fetch-Site": "same-origin"}, 403),        # rebinding, same-origin GET has no Origin
    ("127.0.0.1.evil.com", {}, 403),
    ("localhost.evil.com", {}, 403),
])
def test_cors_origins_localhost_blocks_dns_rebinding(host: str, headers: dict, expected_status: int):
    global server
    server.cors_origins = "localhost"
    server.start()
    port = server.server_port
    headers = {k: v.format(port=port) for k, v in headers.items()}
    assert _get("/props", {"Host": f"{host}:{port}", **headers}).status_code == expected_status


def test_cors_origins_explicit_list_allows_its_hosts():
    global server
    server.cors_origins = "https://ia.example.com"
    server.start()
    # reverse proxy that keeps the Host of the public name
    for host, expected_status in [
        ("ia.example.com", 200),
        ("evil.com", 403),
    ]:
        assert _get("/props", {"Host": host, "Origin": f"https://{host}"}).status_code == expected_status, host


def test_cors_origins_explicit_list_blocks_other_origins():
    global server
    server.cors_origins = "https://a.example, https://b.example"
    server.start()
    for origin, expected_status in [
        ("https://a.example", 200),
        ("https://b.example", 200),
        ("https://c.example", 403),
    ]:
        assert _get("/props", {"Origin": origin}).status_code == expected_status, origin


def test_cors_origins_wildcard_keeps_allowing_all():
    global server
    server.cors_origins = "*"
    server.start()
    assert _get("/props", {"Origin": "http://evil.com"}).status_code == 200


def test_cors_cross_site_navigation_to_ui_allowed():
    global server
    server.cors_origins = "localhost"
    server.start()
    nav = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"}
    # UI may not be built in tests, only check it is not refused
    assert _get("/", nav).status_code != 403
    assert _get("/props", nav).status_code == 403


@pytest.mark.parametrize("server_host,api_key,allow_unauth,should_start", [
    ("127.0.0.1", None, False, True),
    ("0.0.0.0", None, False, False),
    ("0.0.0.0", TEST_API_KEY, False, True),
    ("0.0.0.0", None, True, True),
])
def test_tools_refuse_unauthenticated_network_bind(server_host: str, api_key: str | None, allow_unauth: bool, should_start: bool):
    global server
    server.server_tools = "all"
    server.server_host = server_host
    server.api_key = api_key
    server.allow_unauthenticated_tools = allow_unauth
    if should_start:
        server.start()
    else:
        with pytest.raises(RuntimeError):
            server.start()


def test_cors_proxy_only_forwards_explicit_proxy_headers():
    class CaptureHeadersHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.server.captured_headers = dict(self.headers)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, format, *args):
            pass

    target = ThreadingHTTPServer(("127.0.0.1", 0), CaptureHeadersHandler)
    target.captured_headers = {}
    target_thread = threading.Thread(target=target.serve_forever, daemon=True)
    target_thread.start()

    try:
        global server
        server.api_key = TEST_API_KEY
        server.ui_mcp_proxy = True
        server.ui_mcp_proxy_allow_private_urls = True
        server.start()

        res = server.make_request("GET", f"/cors-proxy?url=http://127.0.0.1:{target.server_port}/capture", headers={
            "Authorization": f"Bearer {TEST_API_KEY}",
            "Proxy-Authorization": "Basic secret",
            "X-Api-Key": TEST_API_KEY,
            "Cookie": "session=secret",
            "x-llama-server-proxy-header-accept": "application/json",
            "x-llama-server-proxy-header-authorization": "Bearer explicit",
        })

        assert res.status_code == 200
        captured = {key.lower(): value for key, value in target.captured_headers.items()}
        assert captured["accept"] == "application/json"
        assert captured["authorization"] == "Bearer explicit"
        assert "proxy-authorization" not in captured
        assert "x-api-key" not in captured
        assert "cookie" not in captured
    finally:
        target.shutdown()
        target.server_close()
