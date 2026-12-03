"""Single-host transactional storage for the bridge's local agent registry."""

import asyncio
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, TypeVar

from ..models.schemas import AgentState, AgentUpdateRequest

T = TypeVar("T")


class StateStoreUnavailable(Exception):
    """The durable registry cannot safely perform the requested operation."""


class AgentAlreadyExists(Exception):
    """An agent with this identifier is already registered."""


class AgentNotFound(Exception):
    """No durable agent record matches the identifier."""


class SQLiteAgentStore:
    """Open a separate SQLite connection per operation.

    Write transactions acquire the database writer lock before reading state.
    No network calls or asyncio awaits occur inside transactions. The file
    must reside on a local filesystem with reliable SQLite locking.
    """

    def __init__(self, path: str, busy_timeout: float = 5.0):
        if not path or path == ":memory:" or path.startswith("file:"):
            raise ValueError("SQLite agent storage requires a persistent file path")
        self.path = str(Path(path).expanduser().resolve())
        self.bus_timeout = busy_timeout

    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=self.bus_timeout)
        try:
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("PRAGMA foreign_keys=ON")
        except BaseException:
            connection.close()
            raise
        return connection

    async def _run(self, operation: Callable[[], T]) -> T:
        try:
            return await asyncio.to_thread(operation)
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise StateStoreUnavailable("Agent storage unavailable") from exc

    async def initialize(self) -> None:
        def operation():
            with closing(self._connect()) as connection, connection:
                mode = connection.execute("PRAGMA journal_mode=WAL").fetchone()[0]
                if mode.lower() != "wal":
                    raise StateStoreUnavailable("SQLite WAL mode unavailable")
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS bridge_agents_v1 (
                        agent_id TEXT PRIMARY KEY NOT NULL,
                        payload TEXT NOT NULL
                    )"""
                )
        await self._run(operation)

    async def ready(self) -> bool:
        """Verify the schema and ability to acquire a writer lock without mutation."""
        def operation():
            with closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    connection.execute("SELECT agent_id, payload FROM bridge_agents_v1 LIMIT 1").fetchone()
                finally:
                    connection.rollback()
            return True
        try:
            return await self._run(operation)
        except StateStoreUnavailable:
            return False

    async def create(self, agent: AgentState) -> AgentState:
        payload = agent.model_dump_json()
        def operation():
            with closing(self._connect()) as connection, connection:
                try:
                    connection.execute(
                        "INSERT INTO bridge_agents_v1 (agent_id, payload) VALUES (?, ?)",
                        (agent.agent_id, payload),
                    )
                except sqlite3.IntegrityError as exc:
                    raise AgentAlreadyExists(agent.agent_id) from exc
            return AgentState.model_validate_json(payload)
        return await self._run(operation)

    async def get(self, agent_id: str) -> AgentState:
        def operation():
            with closing(self._connect()) as connection:
                row = connection.execute(
                    "SELECT payload FROM bridge_agents_v1 WHERE agent_id = ?", (agent_id,)
                ).fetchone()
            if row is None:
                raise AgentNotFound(agent_id)
            return AgentState.model_validate_json(row[0])
        return await self._run(operation)

    async def update(self, agent_id: str, request: AgentUpdateRequest) -> AgentState:
        def operation():
            with closing(self._connect()) as connection, connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT payload FROM bridge_agents_v1 WHERE agent_id = ?", (agent_id,)
                ).fetchone()
                if row is None:
                    raise AgentNotFound(agent_id)
                agent = AgentState.model_validate_json(row[0])
                if request.status is not None:
                    agent.status = request.status
                if request.config:
                    agent.belief_state.update(request.config)
                if request.belief_state:
                    agent.belief_state.update(request.belief_state)
                agent.last_activity = datetime.utcnow()
                connection.execute(
                    "UPDATE bridge_agents_v1 SET payload = ? WHERE agent_id = ?",
                    (agent.model_dump_json(), agent_id),
                )
            return agent
        return await self._run(operation)

    async def delete(self, agent_id: str) -> None:
        def operation():
            with closing(self._connect()) as connection, connection:
                result = connection.execute(
                    "DELETE FROM bridge_agents_v1 WHERE agent_id = ?", (agent_id,)
                )
                if result.rowcount != 1:
                    raise AgentNotFound(agent_id)
        await self._run(operation)

    async def list(self) -> List[AgentState]:
        def operation():
            with closing(self._connect()) as connection:
                rows = connection.execute(
                    "SELECT payload FROM bridge_agents_v1 ORDER BY agent_id"
                ).fetchall()
            return [AgentState.model_validate_json(row[0]) for row in rows]
        return await self._run(operation)

    async def count(self) -> int:
        def operation():
            with closing(self._connect()) as connection:
                return connection.execute("SELECT COUNT(*) FROM bridge_agents_v1").fetchone()[0]
        return await self._run(operation)
