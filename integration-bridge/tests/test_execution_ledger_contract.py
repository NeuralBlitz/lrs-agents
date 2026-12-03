"""Execution ledger regression contracts, including abrupt process termination."""
import asyncio
import subprocess
import sys
import time
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from opencode_lrs_bridge.api import endpoints
from opencode_lrs_bridge.api.endpoints import IntegrationBridgeAPI
from opencode_lrs_bridge.models.schemas import ToolExecutionRequest, ToolExecutionStatus
from opencode_lrs_bridge.utils.execution_store import (
    SQLiteExecutionStore, ExecutionStoreUnavailable, IdempotencyConflict,
    InvalidExecutionTransition,
)


@pytest.mark.asyncio
async def test_duplicate_admission_race_and_conflicting_payload(tmp_path):
    store = SQLiteExecutionStore(str(tmp_path / "executions.db"))
    await store.initialize()
    try:
        request = ToolExecutionRequest(tool_name="read", parameters={"b": 2, "a": 1})
        submissions = await asyncio.gather(*(
            store.submit(request, "principal", "key") for _ in range(16)
        ))
        assert sum(created for _, created in submissions) == 1
        assert len({record.execution_id for record, _ in submissions}) == 1
        equivalent = ToolExecutionRequest(tool_name="read", parameters={"a": 1, "b": 2})
        _, created = await store.submit(equivalent, "principal", "key")
        assert not created
        with pytest.raises(IdempotencyConflict):
            await store.submit(ToolExecutionRequest(tool_name="other"), "principal", "key")
        _, created = await store.submit(request, "different-principal", "key")
        assert created
        assert await store.count() == 2
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_owner_exclusion_and_compare_and_set(tmp_path):
    path = str(tmp_path / "executions.db")
    a, b = SQLiteExecutionStore(path), SQLiteExecutionStore(path)
    await a.initialize()
    try:
        with pytest.raises(ExecutionStoreUnavailable):
            await b.initialize()
        record, _ = await a.submit(ToolExecutionRequest(tool_name="read"), "p", "k")
        record.status = ToolExecutionStatus.RUNNING
        await a.transition(record, ToolExecutionStatus.PENDING)
        with pytest.raises(InvalidExecutionTransition):
            await a.transition(record, ToolExecutionStatus.PENDING)
        record.status = ToolExecutionStatus.COMPLETED
        await a.transition(record, ToolExecutionStatus.RUNNING)
    finally:
        await a.close()
    await b.initialize()
    try:
        assert (await b.get(record.execution_id)).status == ToolExecutionStatus.COMPLETED
    finally:
        await b.close()


@pytest.mark.asyncio
async def test_abrupt_process_exit_recovers_without_replay(tmp_path):
    path = str(tmp_path / "executions.db")
    code = """
import asyncio, os, sys
from opencode_lrs_bridge.models.schemas import ToolExecutionRequest, ToolExecutionStatus
from opencode_lrs_bridge.utils.execution_store import SQLiteExecutionStore
async def run():
    store = SQLiteExecutionStore(sys.argv[1])
    await store.initialize()
    pending, _ = await store.submit(ToolExecutionRequest(tool_name="read"), "p", "pending")
    running, _ = await store.submit(ToolExecutionRequest(tool_name="read"), "p", "running")
    running.status = ToolExecutionStatus.RUNNING
    await store.transition(running, ToolExecutionStatus.PENDING)
    os._exit(0)
asyncio.run(run())
"""
    await asyncio.to_thread(subprocess.run, [sys.executable, "-c", code, path], check=True, timeout=20)
    store = SQLiteExecutionStore(path)
    await store.initialize()
    try:
        for key in ("pending", "running"):
            record, created = await store.submit(ToolExecutionRequest(tool_name="read"), "p", key)
            assert not created
            assert record.status == ToolExecutionStatus.UNKNOWN
        assert await store.count() == 2
    finally:
        await store.close()


def test_http_retry_does_not_dispatch_twice_and_survives_restart(test_config, tmp_path, monkeypatch):
    test_config.security.enable_auth = False
    test_config.database.execution_state_path = str(tmp_path / "executions.db")
    response = Mock()
    response.json.return_value = {"result": {"ok": True}}
    upstream = AsyncMock()
    upstream.post.return_value = response
    transport = Mock()
    transport.__aenter__ = AsyncMock(return_value=upstream)
    transport.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(endpoints.httpx, "AsyncClient", Mock(return_value=transport))
    body = {"tool_name": "read", "parameters": {"value": 1}}
    headers = {"Idempotency-Key": "stable-key"}
    with TestClient(IntegrationBridgeAPI(test_config).app) as client:
        assert client.get("/ready").json()["services"]["execution_storage"] == "sqlite"
        first = client.post("/tools/execute", json=body, headers=headers)
        assert first.status_code == 200
        execution_id = first.json()["execution_id"]
        second = client.post("/tools/execute", json=body, headers=headers)
        assert second.json()["execution_id"] == execution_id
        assert client.post("/tools/execute", json={"tool_name": "other"}, headers=headers).status_code == 409
        for _ in range(100):
            result = client.get(f"/tools/executions/{execution_id}").json()
            if result["status"] == "completed":
                break
            time.sleep(0.02)
        assert result["status"] == "completed"
        assert result["result"] == {"ok": True}
    with TestClient(IntegrationBridgeAPI(test_config).app) as client:
        assert client.get(f"/tools/executions/{execution_id}").json()["status"] == "completed"
        assert client.post("/tools/execute", json=body, headers=headers).json()["execution_id"] == execution_id
        assert client.get("/system/info").json()["total_executions"] == 1
    upstream.post.assert_awaited_once()


def test_ambiguous_upstream_failure_is_not_replayed(test_config, tmp_path, monkeypatch):
    test_config.security.enable_auth = False
    test_config.database.execution_state_path = str(tmp_path / "executions.db")
    upstream = AsyncMock()
    upstream.post.side_effect = httpx.ReadTimeout("ambiguous")
    transport = Mock()
    transport.__aenter__ = AsyncMock(return_value=upstream)
    transport.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(endpoints.httpx, "AsyncClient", Mock(return_value=transport))
    with TestClient(IntegrationBridgeAPI(test_config).app) as client:
        first = client.post("/tools/execute", json={"tool_name": "act"}, headers={"Idempotency-Key": "k"})
        execution_id = first.json()["execution_id"]
        for _ in range(100):
            result = client.get(f"/tools/executions/{execution_id}").json()
            if result["status"] == "unknown":
                break
            time.sleep(0.02)
        assert result["status"] == "unknown"
        assert client.post("/tools/execute", json={"tool_name": "act"}, headers={"Idempotency-Key": "k"}).json()["status"] == "unknown"
    upstream.post.assert_awaited_once()


def test_volatile_mode_rejects_idempotency_promise(test_config):
    test_config.security.enable_auth = False
    with TestClient(IntegrationBridgeAPI(test_config).app) as client:
        assert client.post("/tools/execute", json={"tool_name": "read"}, headers={"Idempotency-Key": "k"}).status_code == 400


def test_invalid_upstream_metadata_remains_readable_unknown(test_config, tmp_path, monkeypatch):
    test_config.security.enable_auth = False
    test_config.database.execution_state_path = str(tmp_path / "executions.db")
    response = Mock()
    response.json.return_value = {"result": "untrusted", "prediction_error": [1, 2]}
    upstream = AsyncMock()
    upstream.post.return_value = response
    transport = Mock()
    transport.__aenter__ = AsyncMock(return_value=upstream)
    transport.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(endpoints.httpx, "AsyncClient", Mock(return_value=transport))
    body = {"tool_name": "read"}
    headers = {"Idempotency-Key": "bad-metadata"}
    with TestClient(IntegrationBridgeAPI(test_config).app) as client:
        execution_id = client.post("/tools/execute", json=body, headers=headers).json()["execution_id"]
        for _ in range(100):
            result = client.get(f"/tools/executions/{execution_id}")
            assert result.status_code == 200
            if result.json()["status"] == "unknown":
                break
            time.sleep(0.02)
        assert result.json()["status"] == "unknown"
        assert result.json()["prediction_error"] is None
        assert client.post("/tools/execute", json=body, headers=headers).json()["execution_id"] == execution_id
    upstream.post.assert_awaited_once()
