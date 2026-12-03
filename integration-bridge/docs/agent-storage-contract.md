# Optional local durable agent registry

Set DATABASE__AGENT_STATE_PATH to an absolute SQLite file path in a private, writable directory on a local filesystem. The application initializes a versioned table at startup, requires WAL mode, uses synchronous=FULL, and opens a fresh connection per operation. A missing parent directory or an inaccessible database fails initialization rather than falling back silently. Use a filesystem with reliable SQLite locking; do not use a network filesystem or share this file across hosts.

Agent creation uses a primary-key constraint; duplicate identifiers return HTTP 409. Updates acquire BEGIN IMMEDIATE before reading the prior record and commit the resulting state atomically. Missing records return 404; database errors return 503. Readiness checks the schema and ability to acquire the writer lock without changing state. Existing volatile mode remains the default and is reported explicitly.

SQLite mode treats the local registry as authoritative for agent CRUD. It does not execute the legacy best-effort upstream read synchronization or update/delete propagation. This is an intentional opt-in behavioral boundary, not a distributed synchronization implementation. Belief-state updates merge top-level keys; concurrent updates to the same key follow serialized last-writer semantics, not optimistic version checks. Preferences and upstream registration remain outside the persisted AgentState schema.

The API does not automatically migrate earlier in-memory state. Persisted records may contain sensitive application data; restrict filesystem permissions, configure backups and retention, and protect the database and WAL files. No database encryption is supplied. A cancelled request may still finish its already-started SQLite operation; clients must inspect state before retrying ambiguous writes.

The current Compose baseline remains one worker and does not automatically enable this optional store. Configure a properly owned persistent volume before enabling it in a container. Tool execution records and background tasks remain volatile. Exactly-once execution, idempotency keys, durable outbox, recovery of uncertain external side effects, PostgreSQL integration, multi-host consistency and multi-worker readiness are not claimed.

The regression suite tests restart persistence, duplicate insertion races, concurrent disjoint-key updates, deletion, failed storage, and invalid storage paths. CI results are required before claiming validation.
