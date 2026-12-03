# OpenCode ↔ LRS-Agents Integration Bridge

The Integration Bridge is an alpha Python/FastAPI service in the NeuralBlitz/lrs-agents repository. It provides HTTP endpoints for agent state and tool operations, authentication/authorization components, Redis-backed request budgets, and prototype synchronization and WebSocket components. Implementation and test evidence should be distinguished from production capabilities.

## Quick start

### Supported Docker Compose baseline

From the repository's integration-bridge directory:

```bash
cp .env.compose.example .env.compose
# Set a unique BRIDGE_REDIS_PASSWORD and API-key digest or JWT verifier
# in .env.compose before continuing. See docs/compose-contract.md.
docker compose --env-file .env.compose config --quiet
docker compose --env-file .env.compose up --build -d --wait
curl --fail http://127.0.0.1:9000/health
curl --fail http://127.0.0.1:9000/ready
```

The supported stack consists of one HTTP worker and authenticated Redis. The HTTP port binds to loopback by default; Redis is not published on the host. Configure actual upstream URLs and an independently secured TLS ingress before connecting external clients. No PostgreSQL, monitoring dashboard, Kubernetes deployment or separate WebSocket listener is supplied by this Compose baseline.

See [the Compose contract](docs/compose-contract.md) for configuration, migration, test evidence requirements and limitations.

### Local development

```bash
python -m pip install -e '.[dev]'
cp .env.example .env
# Configure authentication, or disable it only for isolated development.
opencode-lrs-bridge --host 127.0.0.1 --port 9000 --workers 1
pytest -v
```

The console entrypoint launches the synchronous FastAPI application factory. The direct Uvicorn equivalent is:

```bash
uvicorn opencode_lrs_bridge.main:create_bridge_application --factory --host 127.0.0.1 --port 9000
```

Use Python 3.11 for the dedicated container and CI baseline. The package metadata declares Python 3.9 or later; that declaration is not a verified cross-version test matrix for this component.

## Authentication and configuration

The application uses double-underscore nested settings, including SECURITY__ENABLE_AUTH, RATE_LIMIT__BACKEND, REDIS__URL, OPENCODE__BASE_URL and LRS__BASE_URL. Use .env.example for a local application process and .env.compose.example for Compose. CLI binding options are separate from nested API settings.

### API keys

Provision a unique high-entropy key through a secret manager and set SECURITY__API_KEY_SHA256 to its 64-character hexadecimal SHA-256 digest. Send the original only in the X-API-Key header over trusted TLS. Keys are disabled unless a digest is configured; there are no built-in accepted keys. The API-key principal has read_state and write_state permissions, not manage_agents or execute_tools.

### Verified JWT access tokens

Configure SECURITY__JWT_PUBLIC_KEY (trusted RSA PEM of at least 2048 bits), SECURITY__JWT_ISSUER and SECURITY__JWT_AUDIENCE. RS256 is supported. Access tokens must contain a valid signature, integer exp, matching iss and aud, type: access, nonempty user_id and an array of permission strings. Optional local signing requires a separately configured matching SECURITY__JWT_PRIVATE_KEY; verification-only deployments should not provision a private key. OAuth client secrets are not signing keys. JWKS discovery and rotation are not implemented.

The OAuth client is an integration component, not a hosted OAuth token-issuing endpoint. Provision an appropriate external issuer and migrate clients to the documented claim contract.

### Production restrictions

Production requires authentication and shared Redis admission. The application rejects unsupported mTLS configuration; certificate-chain and peer-identity integration remain unfinished. WebSocket handler authentication requires verified access tokens when auth is enabled, but the HTTP application does not currently mount a public WebSocket route. Per-agent grants are not fabricated; global scopes remain global. Full tenant isolation and credential lifecycle are separate work.

## Implemented HTTP routes

| Method | Path | Required scope |
|---|---|---|
| GET | /health | None; liveness only |
| GET | /ready | None; HTTP prerequisite readiness |
| GET | /system/info | read_state |
| GET | /agents | read_state |
| GET | /agents/{agent_id} | read_state |
| POST | /agents | manage_agents |
| PUT | /agents/{agent_id} | write_state |
| DELETE | /agents/{agent_id} | manage_agents |
| POST | /tools/execute | execute_tools |
| GET | /tools/executions/{execution_id} | read_state |
| GET | /metrics | read_state |

The routes are mounted at the paths above, not /api/v1. Authentication-disabled non-production mode is intended only for isolated development. State and execution records are process-local by default, unless their optional SQLite stores are configured; upstream registration, actual tool execution, system information and metric values must not be treated as fully validated distributed services. The /metrics response is application JSON, not a Prometheus scrape endpoint.

For an authenticated local read request, provide an API key through your environment and use:

```bash
curl --fail -H "X-API-Key: $BRIDGE_API_KEY" http://127.0.0.1:9000/agents
```

Use HTTPS for non-local requests. See the FastAPI OpenAPI documentation on the running application for request schemas.

## Rate limiting and readiness

See [rate-limiting contract](docs/rate-limiting-contract.md). Operational HTTP requests consume a peer-IP budget before authentication; GET /health and GET /ready are exempt. Redis admission is atomic. Exhaustion returns 429 and backend unavailability returns 503. Production does not silently fall back to local budgets. Clients behind a shared peer or NAT may share a budget.

GET /health indicates process liveness. GET /ready checks rate-limit availability and authentication configuration; database and upstream connectivity are explicitly not checked. Neither endpoint certifies full distributed readiness.

## Validation and known gaps

Run the Integration Bridge workflow to verify package installation, regression tests including real Redis concurrency, container startup and the Compose outage contract. A committed test is not evidence of a successful execution. Local tests requiring Redis skip when BRIDGE_TEST_REDIS_URL is unset.

The current service is not a certified high-availability or production-secure release. Outstanding work includes verified mTLS, upstream connectivity/readiness, mounted WebSocket transport and quotas, persistence, actual telemetry, ingress policy, secret rotation and production release governance. See [issue #106](https://github.com/NeuralBlitz/lrs-agents/issues/106) and [repository issues](https://github.com/NeuralBlitz/lrs-agents/issues).

Contributions should include scoped regression tests and evidence of successful checks before merging.

## Optional durable local agent registry

Set `DATABASE__AGENT_STATE_PATH` to a writable SQLite file on a local filesystem to opt into transactional, restart-persistent agent CRUD. See [agent storage contract](docs/agent-storage-contract.md). The default remains volatile. SQLite mode deliberately does not perform the legacy best-effort upstream synchronization or propagation on CRUD; the local registry is authoritative for those operations. Execution results remain volatile unless DATABASE__EXECUTION_STATE_PATH is configured; the single-worker deployment constraint remains in effect.

## Optional durable execution records

Set `DATABASE__EXECUTION_STATE_PATH` to an existing writable local directory's SQLite file. Durable execution admission is persisted before dispatch, optional `Idempotency-Key` is scoped to the authenticated principal, and interrupted or ambiguous outcomes become `unknown` without replay. See [execution ledger contract](docs/execution-ledger-contract.md). Volatile mode remains default; the ledger intentionally excludes concurrent service owners and is not a distributed worker queue.
