"""A provider's resend is recognized by its delivery id, never by what the agent would read today.

The admitted prompt embeds the route's skills and template. An agent that edits its own skill between a
delivery and its retry (the first answer timed out) must not see its provider refused until it gives up."""
import hashlib
import hmac
import json
import logging

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.webhook import WebhookAdapter
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.fixtures.webhook_route_authority import mount_authority

_SECRET = 'owned-secret'


def _route_app(**route):
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={'secret': _SECRET, 'routes': {
        'orders': {'prompt': 'Order {order}', 'deliver': 'log', **route}}}))
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    return adapter, app


async def _send(client, payload, delivery='orders:7:1'):
    body = json.dumps(payload).encode()
    signature = 'sha256=' + hmac.new(_SECRET.encode(), body, hashlib.sha256).hexdigest()
    response = await client.post('/webhooks/orders', data=body, headers={
        'X-GitHub-Delivery': delivery, 'X-Hub-Signature-256': signature})
    return response.status, await response.json()


def _admissions(adapter):
    authority = adapter._message_handler.__self__.session_authority
    return raw_holder(authority.persistence)._read_all('SELECT payload_json FROM session_admissions')


@pytest.mark.asyncio
async def test_retry_after_the_agent_edited_the_route_skill_is_a_duplicate(monkeypatch):
    skill = {'text': 'Check the margin.'}
    monkeypatch.setattr(WebhookAdapter, '_apply_skills',
                        staticmethod(lambda prompt, skills: f"{skill['text']}\n\n{prompt}"))
    adapter, app = _route_app(skills=['orders'])
    async with TestClient(TestServer(app)) as client:
        assert (await _send(client, {'order': 7}))[0] == 202
        committed = _admissions(adapter)
        skill['text'] = 'Check the margin, then the carrier.'
        for _ in range(2):
            status, answer = await _send(client, {'order': 7})
            assert (status, answer) == (200, {'status': 'duplicate', 'delivery_id': 'orders:7:1'})
        # The first delivery is the one that runs, exactly as it was committed.
        assert [row['payload_json'] for row in _admissions(adapter)] == [row['payload_json'] for row in committed]
        assert len(committed) == 1 and 'then the carrier' not in committed[0]['payload_json']


@pytest.mark.asyncio
async def test_retry_with_a_rebuilt_body_is_a_duplicate_and_says_so_in_the_log(caplog):
    adapter, app = _route_app()
    async with TestClient(TestServer(app)) as client:
        assert (await _send(client, {'order': 7, 'sent_at': '11:01'}))[0] == 202
        with caplog.at_level(logging.WARNING, logger='gateway.platforms.webhook_ingress'):
            status, answer = await _send(client, {'order': 8, 'sent_at': '11:07'})
        assert (status, answer['status']) == (200, 'duplicate')
        rows = _admissions(adapter)
        assert len(rows) == 1 and 'Order 7' in rows[0]['payload_json'] and 'Order 8' not in rows[0]['payload_json']
        assert 'orders:7:1' in caplog.text and 'Order 8' not in caplog.text


@pytest.mark.asyncio
async def test_exact_retry_is_a_silent_duplicate_and_another_id_is_new_work(caplog):
    adapter, app = _route_app()
    async with TestClient(TestServer(app)) as client:
        assert (await _send(client, {'order': 7}))[0] == 202
        with caplog.at_level(logging.WARNING, logger='gateway.platforms.webhook_ingress'):
            assert (await _send(client, {'order': 7}))[0] == 200
        assert caplog.text == ''
        assert (await _send(client, {'order': 7}, delivery='orders:7:2'))[0] == 202
        assert len(_admissions(adapter)) == 2


@pytest.mark.asyncio
async def test_unsigned_reuse_of_a_known_id_learns_nothing():
    adapter, app = _route_app()
    async with TestClient(TestServer(app)) as client:
        assert (await _send(client, {'order': 7}))[0] == 202
        response = await client.post('/webhooks/orders', data=b'{"order": 7}', headers={
            'X-GitHub-Delivery': 'orders:7:1', 'X-Hub-Signature-256': 'sha256=' + '0' * 64})
        assert response.status == 404
        assert len(_admissions(adapter)) == 1
