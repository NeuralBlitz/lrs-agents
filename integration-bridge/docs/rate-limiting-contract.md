# Rate limiting contract

The rate limiter enforces a per-identity rolling 60-second request budget, not a token bucket or a separate burst budget. The existing burst_size setting is not enforced by this component.

With a Redis client, admission, pruning and counting are one server-side Lua operation using the Redis clock. Multiple workers must use the same Redis database and namespace for shared enforcement. Redis outages deny admission and return an unavailable status; do not interpret this as a normal quota exhaustion. Read-only quota queries do not consume requests.

The in-memory fallback is per process and per event loop, not distributed. It retains at most 10,000 active client queues, prunes expired queues when capacity is reached, and denies new identities when full rather than evicting active budgets. It does not silently truncate queues at 1,000 requests.

SecurityMiddleware now fails closed on unexpected validation errors, uses the ASGI server-provided peer address instead of raw forwarding headers, and does not use unverified API-key headers to create quota identities. A trusted authenticated identity may be supplied through request.state.user_id. Configure ASGI trusted-proxy handling explicitly before deploying behind an ingress.

## Integration limits

HTTP admission is enforced before route handlers and authentication, using the server-provided peer IP. All HTTP paths except GET /health and GET /ready consume the same peer budget. Rejected quota requests return 429 with Retry-After; backend failures or local capacity exhaustion return 503. Admitted responses expose remaining quota. The /health endpoint is process liveness only. /ready exercises the selected quota backend without consuming quota and checks whether authentication is configured; it returns 503 when either prerequisite is unavailable. Neither endpoint certifies upstream or database connectivity.

RATE_LIMIT__BACKEND=auto selects Redis in production and a local budget elsewhere. RATE_LIMIT__BACKEND=redis selects Redis explicitly (including development); production rejects local mode. REDIS__URL supplies the connection URL. The application owns and closes its Redis client at shutdown; injected clients remain caller-owned. Configure server/proxy trust explicitly: shared NAT or proxy IPs share a budget. Do not expose the bridge directly without an ingress policy. No automatic fallback to local quotas is permitted during a Redis outage.

Agent creation requires manage_agents, and system information requires read_state. The separate WebSocket quotas, certificate identity, authenticated-user budgets, burst-size semantics, ingress deployment configuration and full upstream readiness remain unfinished. The legacy Compose environment names are not migrated by this patch.

The Integration Bridge CI job provisions Redis 7 and runs a cross-client concurrency regression test. Local runs without BRIDGE_TEST_REDIS_URL skip only that Redis integration test.
