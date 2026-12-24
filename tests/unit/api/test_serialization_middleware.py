"""Content types survive the serialization middleware."""

import pytest
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.testclient import TestClient

from api.middleware.serialization import OptimizedSerializationMiddleware


@pytest.fixture
def client():
    app = FastAPI()
    app.add_middleware(OptimizedSerializationMiddleware)

    @app.get("/json")
    async def as_json():
        return {"a": [1, 2.5, None]}

    @app.get("/csv")
    async def as_csv():
        return PlainTextResponse("a\n1\n", media_type="text/csv")

    @app.get("/html")
    async def as_html():
        return HTMLResponse("<p>x</p>")

    return TestClient(app)


@pytest.mark.parametrize("accept", ["*/*", "application/msgpack"])
@pytest.mark.parametrize("path,kind", [("/csv", "text/csv"), ("/html", "text/html")])
def test_other_types_are_untouched(client, path, kind, accept):
    response = client.get(path, headers={"Accept": accept})
    assert response.headers["content-type"].startswith(kind)
    assert response.text


def test_json_by_default(client):
    response = client.get("/json")
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {"a": [1, 2.5, None]}


def test_msgpack_body_matches_its_label(client):
    msgpack = pytest.importorskip("msgpack")
    response = client.get("/json", headers={"Accept": "application/msgpack"})
    assert response.headers["content-type"] == "application/msgpack"
    assert msgpack.unpackb(response.content) == {"a": [1, 2.5, None]}
