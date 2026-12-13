"""Raw-dict app API (POST /api/brain and per-app aliases) and latency recording."""
import time

from fastapi.testclient import TestClient

import brain.providers as providers_pkg
import main
from evaluation import get_latency_statistics, reset_latency_statistics


class _FakeProvider:
    name = "openai"

    async def initialize(self):
        return True

    async def close(self):
        pass

    async def health_check(self):
        return {"healthy": True}

    async def generate_response(self, messages, **kwargs):
        return {"success": True, "content": "A calm and helpful reply to your question.", "metadata": {}}


def test_app_endpoints_reach_cortex(monkeypatch):
    monkeypatch.setattr(providers_pkg, "create_provider", lambda t, c: _FakeProvider())
    with TestClient(main.app) as client:
        for path in ("/api/brain", "/api/compliance"):
            body = {"message": "hello", "application": "compliance"}
            assert client.post(path, json=body).status_code == 200, path


def test_chat_request_records_latency_once(monkeypatch):
    monkeypatch.setattr(providers_pkg, "create_provider", lambda t, c: _FakeProvider())
    reset_latency_statistics()
    with TestClient(main.app) as client:
        assert client.post("/api/zoe/chat", json={"message": "hello"}).json()["success"]
        time.sleep(0.2)  # let the background worker drain
    assert get_latency_statistics()["total_evaluations"] == 1
