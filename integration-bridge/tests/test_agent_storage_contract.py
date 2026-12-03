"""Durable registry contracts: HTTP restart behavior and transactional concurrency."""
import asyncio
import sqlite3

import pytest
from fastapi.testclient import TestClient

from opencode_lrs_bridge.api.endpoints import IntegrationBridgeAPI
from opencode_lrs_bridge.models.schemas import AgentState, AgentStatus, AgentType, AgentUpdateRequest
from opencode_lrs_bridge.utils.agent_store import (
    AgentAlreadyExists, AgentNotFound, SQLiteAgentStore, StateStoreUnavailable,
)


def new_agent(agent_id="agent-one"):
    return AgentState(agent_id=agent_id, agent_type=AgentType.LRS, status=AgentStatus.IDLE)


def test_persistent_http_crud_survives_application_restart(test_config, tmp_path):
    test_config.security.enable_auth = False
    test_config.database.agent_state_path = str(tmp_path / "agents.sqlite3")
    with TestClient(IntegrationBridgeAPI(test_config).app) as client:
        assert client.get("/ready").json()["services"]["agent_storage"] == "sqlite"
        response = client.post("/agents", json={"agent_id": "one", "agent_type": "lrs"})
        assert response.status_code == 200
        assert client.put("/agents/one", json={"status": "active", "belief_state": {"goal": "persist"}}).status_code == 200
        assert client.get("/system/info").json()["active_agents"] == 1

    with TestClient(IntegrationBridgeAPI(test_config).app) as client:
        record = client.get("/agents/one")
        assert record.status_code == 200
        assert record.json()["belief_state"] == {"goal": "persist"}
        assert record.json()["status"] == "active"
        assert len(client.get("/agents?status=active").json()) == 1
        assert client.post("/agents", json={"agent_id": "one", "agent_type": "lrs"}).status_code == 409
        assert client.delete("/agents/one").status_code == 200
        assert client.get("/agents/one").status_code == 404

    with TestClient(IntegrationBridgeAPI(test_config).app) as client:
        assert client.get("/agents").json() == []


@pytest.mark.asyncio
async def test_concurrent_creates_have_one_winner(tmp_path):
    path = str(tmp_path / "agents.sqlite3")
    a, b = SQLiteAgentStore(path), SQLiteAgentStore(path)
    await a.initialize()
    await b.initialize()
    results = await asyncio.gather(
        *((a if i % 2 else b).create(new_agent()) for i in range(16)),
        return_exceptions=True,
    )
    assert sum(isinstance(result, AgentState) for result in results) == 1
    assert sum(isinstance(result, AgentAlreadyExists) for result in results) == 15
    assert await b.count() == 1


@pytest.mark.asyncio
async def test_serialized_updates_preserve_disjoint_fields(tmp_path):
    path = str(tmp_path / "agents.sqlite3")
    a, b = SQLiteAgentStore(path), SQLiteAgentStore(path)
    await a.initialize()
    await a.create(new_agent())
    await asyncio.gather(*(
        (a if i % 2 else b).update("agent-one", AgentUpdateRequest(belief_state={str(i): i}))
        for i in range(24)
    ))
    state = await b.get("agent-one")
    assert state.belief_state == {str(i): i for i in range(24)}


@pytest.mark.asyncio
async def test_missing_records_are_not_recreated(tmp_path):
    store = SQLiteAgentStore(str(tmp_path / "agents.sqlite3"))
    await store.initialize()
    await store.create(new_agent())
    await store.delete("agent-one")
    with pytest.raises(AgentNotFound):
        await store.update("agent-one", AgentUpdateRequest(status=AgentStatus.ACTIVE))
    assert await store.count() == 0


def test_storage_unavailable_does_not_fall_back_to_memory(test_config, tmp_path):
    test_config.security.enable_auth = False
    path = tmp_path / "agents.sqlite3"
    test_config.database.agent_state_path = str(path)
    with TestClient(IntegrationBridgeAPI(test_config).app) as client:
        with sqlite3.connect(path) as connection:
            connection.execute("DROP TABLE bridge_agents_v1")
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.get("/agents").status_code == 503
        assert client.post("/agents", json={"agent_id": "one", "agent_type": "lrs"}).status_code == 503


@pytest.mark.asyncio
async def test_missing_parent_directory_fails_closed(tmp_path):
    store = SQLiteAgentStore(str(tmp_path / "missing" / "agents.sqlite3"))
    with pytest.raises(StateStoreUnavailable):
        await store.initialize()
