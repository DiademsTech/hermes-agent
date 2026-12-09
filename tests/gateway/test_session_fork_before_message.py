"""POST /api/sessions/{id}/fork with ``before_message_id``: a new conversation from one turn back.

The fork holds the history as it stood just before the chosen user turn (the prefix ``/undo`` keeps),
with its tool calls; the original is neither ended nor changed. Pinned for the Diadems patch
``api-session-fork-before-message``."""

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_constants import get_hermes_home
from persistence.conversation.messages import ConversationRequest, NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope


@pytest.fixture
def store(tmp_path, api_store):
    db = open_persistence(profile_scope(home=tmp_path))
    api_store(db)
    try:
        yield db
    finally:
        close = getattr(db, "close", None)
        if callable(close):
            close()


@pytest.fixture
def adapter(store):
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._home_stores[str(get_hermes_home())] = store
    return adapter


def _app(adapter):
    app = web.Application()
    app.router.add_get("/v1/capabilities", adapter._handle_capabilities)
    app.router.add_post("/api/sessions/{session_id}/fork", adapter._handle_fork_session)
    return app


CALL = [{"id": "call_1", "type": "function", "function": {"name": "web_search", "arguments": "{\"q\": \"x\"}"}}]


def _append(store, session_id, *messages):
    return [store.messages.append(session_id, NewMessage.from_live(m)) for m in messages]


def _conversation(store, session_id="source"):
    store.sessions.create(NewSession(session_id=session_id, source="api_server", system_prompt="You are Ice."))
    ids = _append(store, session_id,
                  {"role": "user", "content": "Cherche le prix"},
                  {"role": "assistant", "content": "", "tool_calls": CALL},
                  {"role": "tool", "tool_call_id": "call_1", "content": "12 €"},
                  {"role": "assistant", "content": "Il coûte 12 €."},
                  {"role": "user", "content": "Et en Belgique ?"},
                  {"role": "assistant", "content": "14 €."})
    return {"Cherche le prix": int(ids[0]), "tool": int(ids[2]), "Et en Belgique ?": int(ids[4])}


def _messages(store, session_id):
    return [m.as_openai_message() for m in store.messages.read_conversation(session_id, ConversationRequest())]


@pytest.mark.asyncio
async def test_fork_before_a_turn_keeps_the_history_before_it_and_leaves_the_source(adapter, store):
    ids = _conversation(store)
    async with TestClient(TestServer(_app(adapter))) as cli:
        resp = await cli.post("/api/sessions/source/fork",
                              json={"id": "child", "before_message_id": ids["Et en Belgique ?"], "title": "Ailleurs"})
        assert resp.status == 201, await resp.text()
        assert (await resp.json())["session"]["id"] == "child"

    copied = _messages(store, "child")
    assert [m["role"] for m in copied] == ["user", "assistant", "tool", "assistant"]
    assert copied[1]["tool_calls"][0]["function"]["name"] == "web_search"
    assert copied[-1]["content"] == "Il coûte 12 €."
    child = store.sessions.get("child")
    assert child.parent_session_id == "source"
    assert child.system_prompt == "You are Ice."
    assert child.branched_from == "source"
    # The source goes on unchanged: not ended, every row still active.
    source = store.sessions.get("source")
    assert source.end_reason is None and source.ended_at is None
    assert len(_messages(store, "source")) == 6


@pytest.mark.asyncio
async def test_a_fork_point_must_be_an_active_user_turn_with_history_before_it(adapter, store):
    ids = _conversation(store)
    async with TestClient(TestServer(_app(adapter))) as cli:
        for point in (ids["tool"], ids["Cherche le prix"], 999_999):
            resp = await cli.post("/api/sessions/source/fork", json={"id": f"c{point}", "before_message_id": point})
            assert resp.status == 409, point
            assert (await resp.json())["error"]["code"] == "fork_point_unavailable"
            assert store.sessions.get(f"c{point}") is None
        for bad in ("12", True, -1):
            resp = await cli.post("/api/sessions/source/fork", json={"id": "bad", "before_message_id": bad})
            assert resp.status == 400
    assert store.sessions.get("source").end_reason is None


@pytest.mark.asyncio
async def test_keep_source_copies_everything_without_ending_it(adapter, store):
    _conversation(store)
    async with TestClient(TestServer(_app(adapter))) as cli:
        resp = await cli.post("/api/sessions/source/fork", json={"id": "all", "keep_source": True})
        assert resp.status == 201
        caps = await (await cli.get("/v1/capabilities")).json()
    assert caps["features"]["session_fork_before_message"] is True
    assert len(_messages(store, "all")) == 6
    assert store.sessions.get("source").end_reason is None


@pytest.mark.asyncio
async def test_a_plain_fork_still_ends_its_source_as_branched(adapter, store):
    _conversation(store)
    async with TestClient(TestServer(_app(adapter))) as cli:
        assert (await cli.post("/api/sessions/source/fork", json={"id": "plain"})).status == 201
    assert store.sessions.get("source").end_reason == "branched"


@pytest.mark.asyncio
async def test_a_turn_before_a_compression_forks_with_its_own_segment(adapter, store):
    """A row shown from an ancestor segment forks with that segment's history, never the tip's summary."""
    ids = _conversation(store, "root")
    store.sessions.end("root", "compression")
    store.sessions.create(NewSession(session_id="tip", source="api_server", parent_session_id="root"))
    _append(store, "tip",
            {"role": "user", "content": "[CONTEXT COMPACTION] Résumé : prix 12 € puis 14 €."},
            {"role": "assistant", "content": "Bien noté."},
            {"role": "user", "content": "Et en Suisse ?"},
            {"role": "assistant", "content": "16 €."})
    assert set(store.lineage.resume_lineage_ids("tip")) == {"root", "tip"}
    async with TestClient(TestServer(_app(adapter))) as cli:
        resp = await cli.post("/api/sessions/tip/fork",
                              json={"id": "back", "before_message_id": ids["Et en Belgique ?"]})
        assert resp.status == 201, await resp.text()
    copied = _messages(store, "back")
    assert copied[0]["content"] == "Cherche le prix"
    assert copied[-1]["content"] == "Il coûte 12 €."
    assert store.sessions.get("tip").end_reason is None
