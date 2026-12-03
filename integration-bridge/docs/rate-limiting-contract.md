# Rate limiting contract

The rate limiter enforces a per-identity rolling 60-second request budget, not a token bucket or a separate burst budget. The existing burst_size setting is not enforced by this component.

With a Redis client, admission, pruning and counting are one server-side Lua operation using the Redis clock. Multiple workers must use the same Redis database and namespace for shared enforcement. Redis outages deny admission and return an unavailable status; do not interpret this as a normal quota exhaustion. Read-only quota queries do not consume requests.

The in-memory fallback is per process and per event loop, not distributed. It retains at most 10,000 active client queues, prunes expired queues when capacity is reached, and denies new identities when full rather than evicting active budgets. It does not silently truncate queues at 1,000 requests.

SecurityMiddleware now fails closed on unexpected validation errors, uses the ASGI server-provided peer address instead of raw forwarding headers, and does not use unverified API-key headers to create quota identities. A trusted authenticated identity may be supplied through request.state.user_id. Configure ASGI trusted-proxy handling explicitly before deploying behind an ingress.

## Integration limits

This change hardens the rate-limiting component; it does not wire it into every HTTP or WebSocket request path, configure a production Redis client, or implement certificate identity. Production enforcement, HTTP 429/503 mapping, WebSocket quotas, and end-to-end ingress trust validation remain separate integration work.

The Integration Bridge CI job provisions Redis 7 and runs a cross-client concurrency regression test. Local runs without BRIDGE_TEST_REDIS_URL skip only that Redis integration test.
