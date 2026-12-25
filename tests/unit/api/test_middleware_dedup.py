import asyncio
import time

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.testclient import TestClient

from api.middleware.request_deduplication import RequestDeduplicationMiddleware

app = FastAPI()

app.add_middleware(
    RequestDeduplicationMiddleware,
    max_size=100,
    default_ttl_seconds=10,
)

request_counts = {}


@app.get("/slow-endpoint/{path:path}")
async def slow_endpoint(req: Request, sleep_time: float = 0.5):
    """An endpoint that is deliberately slow to test concurrent requests."""
    # Since we dedup on method, path, query
    path = req.url.path
    if path not in request_counts:
        request_counts[path] = 0
    request_counts[path] += 1

    await asyncio.sleep(sleep_time)

    return JSONResponse(content={"status": "success", "count": request_counts[path]})


@pytest.mark.asyncio
async def test_dedup_concurrency():
    """Test that concurrent duplicate requests are deduplicated and only executed once."""
    request_counts.clear()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # Fire multiple concurrent requests to the same endpoint
        # Use a path that is unique for this test run
        path = f"/slow-endpoint/{time.time()}"
        tasks = []
        for _ in range(5):
            tasks.append(client.get(f"{path}?sleep_time=0.5"))

        start_time = time.time()
        responses = await asyncio.gather(*tasks)
        duration = time.time() - start_time

        # All responses should be successful
        assert all(r.status_code == 200 for r in responses)

        # Verify that the handler was only called once (request collapsing)
        # The request_counts key should have value 1
        # Find the key that matches our path
        actual_path = None
        for k in request_counts.keys():
            if k.startswith(path):
                actual_path = k
                break

        assert actual_path is not None
        assert request_counts[actual_path] == 1

        # Verify that all responses have the same count in their body
        for r in responses:
            assert r.json()["count"] == 1

        # Verify timing: it should take roughly sleep_time, not sleep_time * 5
        assert duration < 1.0  # 0.5s sleep + overhead

    # Verify that a subsequent request is also cached
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        res = await client.get(f"{path}?sleep_time=0.5")
        assert res.status_code == 200
        assert res.json()["count"] == 1
        # Handler count should still be 1
        assert request_counts[actual_path] == 1


@pytest.fixture
def dedup_client():
    app = FastAPI()
    app.add_middleware(RequestDeduplicationMiddleware)
    calls = []

    @app.get("/v1/users/me")
    async def me(request: Request):
        return {"caller": request.headers.get("Authorization") or request.headers.get("Cookie")}

    @app.get("/v1/health/ready")
    @app.get("/v1/version")
    async def counted(request: Request):
        calls.append(request.url.path)
        return {"calls": len(calls)}

    @app.get("/v1/export")
    async def export():
        return PlainTextResponse("a,b\n1,2\n", media_type="text/csv")

    return TestClient(app)


@pytest.mark.parametrize("header", ["Authorization", "Cookie"])
def test_one_caller_never_sees_the_answer_to_another(dedup_client, header):
    answers = [
        dedup_client.get("/v1/users/me", headers={header: value}).json()["caller"]
        for value in ("a=alice", "b=bob")
    ]
    assert answers == ["a=alice", "b=bob"]
    assert dedup_client.get("/v1/users/me").json() == {"caller": None}


def test_anonymous_json_is_cached(dedup_client):
    first, second = (dedup_client.get("/v1/version") for _ in range(2))
    assert first.json() == second.json() == {"calls": 1}
    assert first.headers["X-Deduplicated"] == "false"
    assert second.headers["X-Deduplicated"] == "true"


def test_health_is_always_fresh(dedup_client):
    assert [dedup_client.get("/v1/health/ready").json()["calls"] for _ in range(2)] == [1, 2]


def test_other_content_types_pass_through(dedup_client):
    for _ in range(2):
        response = dedup_client.get("/v1/export")
        assert response.headers["content-type"].startswith("text/csv")
        assert response.text == "a,b\n1,2\n"
