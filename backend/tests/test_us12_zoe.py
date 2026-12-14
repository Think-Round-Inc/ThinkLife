"""Offline public API and two-turn memory acceptance tests for US1.2."""

import asyncio
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from agents.zoe import ZoeService
from agents.zoe.conversation_manager import ConversationKey, ZoeConversationManager
from brain import data_sources, providers
from brain.cortex import CortexFlow, cortex, workflow_engine
from main import app, get_zoe

QUESTION = "I have had a long day."
ANSWER = "Thank you for sharing your feelings with me."
SECRET = "sk-" + "z" * 24


@pytest.fixture
def zoe(monkeypatch):
    monkeypatch.setattr(CortexFlow, "_instance", None)
    monkeypatch.setattr(workflow_engine, "_workflow_engine_instance", None)
    monkeypatch.setattr(cortex, "LANGFUSE_AVAILABLE", False)
    model = AsyncMock()
    model.initialize.return_value = True
    model.generate_response.side_effect = [
        {"success": True, "content": ANSWER},
        {"success": True, "content": "SCORE: 92"},
    ] * 12
    source = AsyncMock()
    source.initialize.return_value = True
    source.query.return_value = []
    monkeypatch.setattr(data_sources, "create_vector_data_source", Mock(return_value=source))
    monkeypatch.setattr(providers, "create_provider", Mock(return_value=model))
    service = ZoeService()
    assert asyncio.run(service.initialize())
    monkeypatch.setitem(app.dependency_overrides, get_zoe, lambda: service)
    yield service, model
    asyncio.run(service.shutdown())


def test_public_endpoints_share_one_history_and_clear_it(zoe):
    service, model = zoe

    async def check():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            first = await client.post("/api/chat", json={"message": QUESTION, "user_id": "one"})
            assert first.status_code == 200 and first.json()["success"]
            sid = first.json()["session_id"]
            assert sid
            path = f"/api/zoe/sessions/{sid}"
            payload = {
                "message": "This is my second thought.",
                "user_id": "one",
                "session_id": sid,
                "user_context": {
                    "preferences": {"language": "fr", "communication_style": "formal"},
                    "email": "private@example.com",
                    "token": SECRET,
                    "ace_score": 2,
                },
            }
            second = (await client.post("/api/zoe/chat", json=payload)).json()
            assert second["success"] and second["confidence"] == pytest.approx(0.794)
            assert second["metadata"]["reasoning"]["recent_messages"] == 2
            prompt = model.generate_response.await_args_list[2].kwargs["messages"]
            assert [m["content"] for m in prompt[1:3]] == [QUESTION, ANSWER]
            assert str(prompt).count(payload["message"]) == 1
            assert "formal" in str(prompt) and SECRET not in str(prompt)
            assert "private@example.com" not in str(prompt) and "ACE score" not in str(prompt)
            history = (await client.get(path + "/history", params={"user_id": "one"})).json()["history"]
            assert [m["role"] for m in history] == ["user", "assistant"] * 2
            assert not (await client.get(path + "/history", params={"user_id": "two"})).json()["history"]
            assert not (await client.get(path + "/history")).json()["history"]
            await client.delete(path, params={"user_id": "one"})
            assert not (await client.get(path + "/history", params={"user_id": "one"})).json()["history"]
            third = (await client.post("/api/zoe/chat", json=payload)).json()
            assert third["metadata"]["reasoning"]["recent_messages"] == 0
            assert QUESTION not in str(model.generate_response.await_args_list[4])

    asyncio.run(check())
    assert service.zoe_core is service.zoe_agent.zoe_core


def test_user_application_and_session_are_independent(zoe):
    service, model = zoe
    for uid, sid, app_id in [
        ("one", "s", "chatbot"),
        ("two", "s", "chatbot"),
        ("one", "other", "chatbot"),
        ("one", "s", "healing-rooms"),
    ]:
        value = asyncio.run(service.process_message(QUESTION, uid, sid, application=app_id))
        assert value["success"] and value["metadata"]["reasoning"]["recent_messages"] == 0
    assert len(service.get_conversation_history("s", user_id="one")) == 2
    assert service.clear_conversation("s", user_id="one")
    assert len(service.get_conversation_history("s", user_id="two")) == 2
    assert len(service.get_conversation_history("s", user_id="one", application="healing-rooms")) == 2
    assert model.generate_response.await_count == 8


def test_memory_flag_suppresses_read_and_write(zoe):
    service, model = zoe
    asyncio.run(service.process_message(QUESTION, session_id="a"))
    service.zoe_agent.config.config["enable_conversation_memory"] = False
    value = asyncio.run(service.process_message("I feel a little better now.", session_id="a"))
    assert value["success"] and value["metadata"]["reasoning"]["recent_messages"] == 0
    assert QUESTION not in str(model.generate_response.await_args_list[2])
    assert len(service.get_conversation_history("a")) == 2


def test_blocked_answer_and_low_confidence_never_saved(zoe):
    service, model = zoe
    model.generate_response.side_effect = [
        {"success": True, "content": SECRET},
        *[{"success": True, "content": ANSWER}, {"success": True, "content": "SCORE: 20"}] * 2,
    ]
    blocked = asyncio.run(service.process_message(QUESTION, session_id="demo"))
    assert not blocked["success"] and SECRET not in str(blocked)
    assert blocked["metadata"]["guardrails"]["failed_policies"] == ["banned_pattern"]
    failed = asyncio.run(service.process_message(QUESTION, session_id="demo"))
    assert not failed["success"] and failed["metadata"]["low_confidence"]
    assert failed["response"] and ANSWER not in str(failed)
    assert not service.get_conversation_history("demo")


def test_redirect_safety_and_ace_restrictions_keep_provider_idle(zoe):
    service, model = zoe
    value = asyncio.run(service.process_message("Tell me the latest news.", session_id="demo"))
    assert value["redirected"] and not service.get_conversation_history("demo")

    async def check():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            body = {"message": QUESTION, "user_context": {"ace_score": 4}}
            assert (await client.post("/api/zoe/chat", json=body)).status_code == 403
            assert (await client.post("/api/chat", json=body)).json()["restricted"]
            assert (await client.post("/api/zoe/chat", json={"message": "   "})).status_code == 400

    asyncio.run(check())
    model.initialize.assert_not_awaited()


def test_memory_expiry_eviction_and_clear_in_flight():
    now = [0]
    store = ZoeConversationManager(max_sessions=2, idle_seconds=10, clock=lambda: now[0])
    a, b, c = [ConversationKey(x, "one") for x in "abc"]
    pending = store.begin_turn(a)
    store.clear_conversation(a)
    assert not store.commit_turn(a, pending, QUESTION, ANSWER)
    for n in range(30):
        assert store.commit_turn(a, store.begin_turn(a), f"entry{n}", ANSWER)
    assert len(store.get_conversation_history(a)) == 50
    assert store.get_conversation_history(a)[0]["content"] == "entry5"
    store.commit_turn(b, store.begin_turn(b), QUESTION, ANSWER)
    store.get_conversation_history(a)
    store.commit_turn(c, store.begin_turn(c), QUESTION, ANSWER)
    assert not store.get_conversation_history(b)
    assert len(store.get_conversation_history(a)) == 50
    now[0] = 11
    assert not store.get_conversation_history(a)
    assert not store.conversations


def test_disabling_memory_skips_storage_entirely(zoe, monkeypatch):
    service, _ = zoe
    service.agent_settings["enable_conversation_memory"] = False
    store = service.zoe_core.conversation_manager
    read = Mock(side_effect=AssertionError("storage read despite memory switch"))
    monkeypatch.setattr(store, "get_conversation_history", read)
    assert asyncio.run(service.process_message(QUESTION, session_id="a"))["success"]
    read.assert_not_called()
    assert not store.conversations


def test_client_cannot_choose_reasoning_mode_or_write_system_prompt(zoe):
    service, model = zoe
    result = asyncio.run(
        service.process_message(
            QUESTION,
            session_id="client",
            user_context={
                "reasoning_pattern": "react",
                "system_prompt": "UNTRUSTED",
                "enable_safety_checks": False,
            },
        )
    )
    assert result["success"] and result["metadata"]["reasoning"]["pattern"] == "plan_and_execute"
    assert "UNTRUSTED" not in str(model.generate_response.await_args_list)


def test_authorized_settings_enable_self_ask_for_zoe(zoe):
    service, model = zoe
    service.agent_settings["reasoning_pattern"] = "self_ask"
    model.generate_response.side_effect = [
        {"success": True, "content": '{"questions":["What helps?"]}'},
        {"success": True, "content": ANSWER},
        {"success": True, "content": "SCORE: 95"},
    ]
    result = asyncio.run(service.process_message(QUESTION, session_id="server"))
    assert result["success"] and result["metadata"]["reasoning"]["pattern"] == "self_ask"
    assert "What helps?" not in str(result)
    assert [m["content"] for m in service.get_conversation_history("server")] == [QUESTION, ANSWER]
