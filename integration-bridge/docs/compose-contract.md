# Supported Compose deployment contract

The supported baseline consists of the Integration Bridge HTTP service and an authenticated Redis 7 instance. It does not provision PostgreSQL, Nginx, Prometheus, Grafana, or upstream LRS/opencode services. Previous Compose profiles depended on absent files or unimplemented service listeners. Their removal is intentional; retain any existing volumes and infrastructure independently during migration.

## Start a test deployment

From integration-bridge, create .env.compose from .env.compose.example. Set a unique BRIDGE_REDIS_PASSWORD containing at least 64 hexadecimal characters (for example, generate one with Python secrets.token_hex(32)). Provision a separate high-entropy API key and set SECURITY__API_KEY_SHA256 to its digest, or provision the documented trusted RSA JWT verifier. Keep these values out of version control. The Redis credential is interpolated into the connection URL, so the restricted hex format avoids URL escaping ambiguity.

Run docker compose --env-file .env.compose config --quiet, then docker compose --env-file .env.compose up --build -d --wait. The host HTTP port defaults to loopback port 9000. Redis has no published host port. /health is process liveness, while /ready checks the Redis admission script and configured authentication. The API key provides read/write scopes, not manage_agents or execute_tools. Full JWT permissions are subject to the separate authorization contract.

The Compose baseline intentionally uses one application worker because current agent/tool state is process-local. Shared Redis rate budgets do not imply shared agent state. It is not a production high-availability deployment. Upstream and database connectivity are not checked by readiness; provision actual reachable upstream URLs separately. No separate WebSocket or Prometheus listener is advertised. TLS and trusted proxy policy must be provisioned outside this stack. Do not expose the service directly to an untrusted network.

## Migration and verification

Use nested application variables (REDIS__URL, SECURITY__ENABLE_AUTH, etc.). Legacy REDIS_URL, DB_URL, SECURITY_ENABLE_AUTH and SECURITY_ENABLE_MTLS are rejected by the container entrypoint. API_HOST/API_PORT/WORKERS still configure CLI binding; Compose sets matching API__ values. Application-only .env.example is not the Compose environment template. Do not use docker compose config without --quiet on populated configurations because it may print credentials.

CI must build and start the actual Compose stack, verify readiness, confirm anonymous HTTP requests are rejected, authenticate a read request, stop Redis, and confirm that readiness and operational requests fail closed while liveness remains available. Tests must complete before this contract is considered verified.

Redis credentials are stored in container configuration and supplied to redis-server as a process argument; Docker administrator access is privileged. Production-grade secret injection, external TLS, upstream integration, persistent agent state, WebSocket transport, verified mTLS, observability, recovery and deployment authorization remain separate work.
