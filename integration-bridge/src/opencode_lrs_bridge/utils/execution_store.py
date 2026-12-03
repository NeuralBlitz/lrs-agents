"""Durable execution records; never replay an uncertain external action."""

import asyncio
import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Tuple, TypeVar
from uuid import uuid4

from ..models.schemas import ToolExecutionRequest, ToolExecutionResult, ToolExecutionStatus

T = TypeVar("T")


class ExecutionStoreUnavailable(Exception):
    """Durable execution state is unavailable."""


class ExecutionNotFound(Exception):
    """Execution identifier does not exist."""


class IdempotencyConflict(Exception):
    """A principal reused an idempotency key for a different request."""


class InvalidExecutionTransition(Exception):
    """A record is no longer in the required predecessor state."""


class SQLiteExecutionStore:
    """Single-owner execution ledger, with separate short-lived writer connections."""

    def __init__(self, path: str):
        if not path or path == ":memory:" or path.startswith("file:"):
            raise ValueError("Execution ledger requires a persistent SQLite file path")
        self.path = str(Path(path).expanduser().resolve())
        self._owner = None

    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=5.0)
        try:
            connection.execute("PRAGMA synchronous=FULL")
        except BaseException:
            connection.close()
            raise
        return connection

    async def _run(self, operation: Callable[[], T]) -> T:
        # Drain a started SQLite operation on cancellation before releasing the
        # process ownership lock. Cancellation cannot undo a committed write.
        task = asyncio.create_task(asyncio.to_thread(operation))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.gather(task, return_exceptions=True)
            raise
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise ExecutionStoreUnavailable("Execution ledger unavailable") from exc

    async def initialize(self) -> None:
        if self._owner is not None:
            raise ExecutionStoreUnavailable("Execution ledger is already open")

        def operation():
            # A distinct local SQLite file holds a writer lock for the entire
            # service lifetime, excluding concurrent owners even across processes.
            owner = sqlite3.connect(
                self.path + ".owner", timeout=0, check_same_thread=False
            )
            try:
                owner.execute("BEGIN IMMEDIATE")
                with closing(self._connect()) as connection, connection:
                    mode = connection.execute("PRAGMA journal_mode=WAL").fetchone()[0]
                    if mode.lower() != "wal":
                        raise ExecutionStoreUnavailable("Execution ledger WAL unavailable")
                    connection.execute(
                        """CREATE TABLE IF NOT EXISTS bridge_executions_v1 (
                            execution_id TEXT PRIMARY KEY NOT NULL,
                            principal TEXT NOT NULL,
                            idem_hash TEXT,
                            request_hash TEXT NOT NULL,
                            status TEXT NOT NULL,
                            payload TEXT NOT NULL,
                            UNIQUE(principal, idem_hash)
                        )"""
                    )
                    connection.execute("BEGIN IMMEDIATE")
                    rows = connection.execute(
                        "SELECT execution_id, payload FROM bridge_executions_v1 "
                        "WHERE status IN ('pending', 'running')"
                    ).fetchall()
                    for execution_id, payload in rows:
                        record = ToolExecutionResult.model_validate_json(payload)
                        record.status = ToolExecutionStatus.UNKNOWN
                        record.error = "Interrupted execution; external outcome not confirmed"
                        record.timestamp = datetime.now(timezone.utc)
                        connection.execute(
                            "UPDATE bridge_executions_v1 SET status=?, payload=? WHERE execution_id=?",
                            (record.status.value, record.model_dump_json(), execution_id),
                        )
                self._owner = owner
            except BaseException:
                owner.close()
                raise

        try:
            await self._run(operation)
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        owner = self._owner
        self._owner = None
        if owner is not None:
            await self._run(owner.close)

    def _require_owner(self):
        if self._owner is None:
            raise ExecutionStoreUnavailable("Execution ledger is not initialized")

    async def ready(self) -> bool:
        self._require_owner()
        def operation():
            with closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    connection.execute("SELECT execution_id FROM bridge_executions_v1 LIMIT 1")
                finally:
                    connection.rollback()
            return True
        return await self._run(operation)

    async def submit(
        self, request: ToolExecutionRequest, principal: str, idempotency_key: Optional[str]
    ) -> Tuple[ToolExecutionResult, bool]:
        self._require_owner()
        fingerprint = hashlib.sha256(
            json.dumps(request.model_dump(mode="json"), sort_keys=True,
                       separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        idem_hash = (
            hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()
            if idempotency_key is not None else None
        )

        def operation():
            with closing(self._connect()) as connection, connection:
                connection.execute("BEGIN IMMEDIATE")
                if idem_hash is not None:
                    row = connection.execute(
                        "SELECT request_hash, payload FROM bridge_executions_v1 "
                        "WHERE principal=? AND idem_hash=?", (principal, idem_hash)
                    ).fetchone()
                    if row is not None:
                        if row[0] != fingerprint:
                            raise IdempotencyConflict()
                        return ToolExecutionResult.model_validate_json(row[1]), False
                record = ToolExecutionResult(
                    execution_id="exec_" + uuid4().hex, tool_name=request.tool_name,
                    status=ToolExecutionStatus.PENDING, execution_time=0.0,
                )
                connection.execute(
                    "INSERT INTO bridge_executions_v1 VALUES (?, ?, ?, ?, ?, ?)",
                    (record.execution_id, principal, idem_hash, fingerprint,
                     record.status.value, record.model_dump_json()),
                )
                return record, True
        return await self._run(operation)

    async def transition(
        self, record: ToolExecutionResult, expected: ToolExecutionStatus
    ) -> None:
        self._require_owner()
        allowed = {
            ToolExecutionStatus.PENDING: {ToolExecutionStatus.RUNNING, ToolExecutionStatus.UNKNOWN},
            ToolExecutionStatus.RUNNING: {ToolExecutionStatus.COMPLETED, ToolExecutionStatus.UNKNOWN},
        }
        if record.status not in allowed.get(expected, set()):
            raise InvalidExecutionTransition()
        payload = record.model_dump_json()

        def operation():
            with closing(self._connect()) as connection, connection:
                cursor = connection.execute(
                    "UPDATE bridge_executions_v1 SET status=?, payload=? "
                    "WHERE execution_id=? AND status=?",
                    (record.status.value, payload, record.execution_id, expected.value),
                )
                if cursor.rowcount != 1:
                    raise InvalidExecutionTransition()
        await self._run(operation)

    async def get(self, execution_id: str) -> ToolExecutionResult:
        self._require_owner()
        def operation():
            with closing(self._connect()) as connection:
                row = connection.execute(
                    "SELECT payload FROM bridge_executions_v1 WHERE execution_id=?",
                    (execution_id,)
                ).fetchone()
            if row is None:
                raise ExecutionNotFound()
            return ToolExecutionResult.model_validate_json(row[0])
        return await self._run(operation)

    async def count(self) -> int:
        self._require_owner()
        def operation():
            with closing(self._connect()) as connection:
                return connection.execute("SELECT COUNT(*) FROM bridge_executions_v1").fetchone()[0]
        return await self._run(operation)
