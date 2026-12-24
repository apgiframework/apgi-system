"""Every route of the real application, called without a token."""

import re

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.compliance.consent_validation import get_consent_validator
from api.main import app
from api.middleware.compliance import SENSITIVE_ENDPOINT_PATTERNS
from api.middleware.https_redirect import HTTPSRedirectMiddleware
from api.middleware.rate_limiting import RateLimitingMiddleware

#: Routes that answer without a token on purpose. Adding one is a security decision.
PUBLIC = {
    ("GET", "/"),
    ("GET", "/v1/version"),
    ("GET", "/v1/health"),  # the status word only; details need an administrator
    ("GET", "/v1/health/live"),
    ("GET", "/v1/health/ready"),
    ("POST", "/v1/auth/login"),
    ("POST", "/v1/auth/refresh"),
}
ROUTES = sorted(
    (method.upper(), path)
    for path, methods in app.openapi()["paths"].items()
    for method in methods
    if method in {"get", "post", "put", "patch", "delete"}
)


@pytest.fixture
def client(monkeypatch):
    async def unlimited(self, request, call_next):
        return await call_next(request)

    monkeypatch.setattr(RateLimitingMiddleware, "dispatch", unlimited)
    return TestClient(app, base_url="https://testserver", raise_server_exceptions=False)


def test_public_list_has_no_stale_entries():
    assert PUBLIC <= set(ROUTES)


@pytest.mark.parametrize("method,path", [r for r in ROUTES if r not in PUBLIC])
def test_route_refuses_anonymous_requests(client, method, path):
    url = re.sub(r"\{[^}]+\}", "00000000-0000-0000-0000-000000000000", path)
    response = client.request(method, url, json=None if method == "GET" else {})
    # 422: the request is refused before the handler runs, for a malformed parameter
    assert response.status_code in {401, 403, 422}, response.text[:200]


def test_compliance_export_requires_authentication(client):
    response = client.get("/v1/compliance/export")
    assert response.status_code == 401
    assert "evidence_pack" not in response.text


def test_https_redirect_keeps_the_method_and_body():
    inner = FastAPI()
    inner.add_middleware(HTTPSRedirectMiddleware, https_enabled=True)

    @inner.post("/echo")
    async def echo(body: dict):
        return body

    response = TestClient(inner, base_url="http://testserver").post("/echo", json={"a": 1})
    assert [r.status_code for r in response.history] == [308]
    assert response.json() == {"a": 1}


def test_sensitive_patterns_exist():
    assert SENSITIVE_ENDPOINT_PATTERNS and get_consent_validator()
