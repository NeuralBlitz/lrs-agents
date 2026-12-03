#!/bin/sh
set -eu

echo "Starting opencode ↔ LRS-Agents Integration Bridge..."
echo "Environment: ${ENVIRONMENT:-development}"
echo "Debug mode: ${DEBUG:-false}"

# Dependency and auth readiness are evaluated by the application /ready probe.
# Reject obsolete environment settings rather than silently ignoring them.
for legacy in REDIS_URL DB_URL SECURITY_ENABLE_AUTH SECURITY_ENABLE_MTLS; do
    if printenv "$legacy" >/dev/null 2>&1; then
        echo "Unsupported legacy setting $legacy; use the documented nested configuration." >&2
        exit 1
    fi
done

# Build arguments for the installed console command. The package script and
# Docker image now use the same, tested application factory.
set -- --host "${API_HOST:-0.0.0.0}" \
    --port "${API_PORT:-9000}" \
    --workers "${WORKERS:-4}" \
    --log-level "${LOG_LEVEL:-info}"

if [ -n "${CONFIG_FILE:-}" ]; then
    set -- "$@" --config "${CONFIG_FILE}"
fi

if [ "${ENVIRONMENT:-development}" = "development" ] && [ "${DEBUG:-false}" = "true" ]; then
    set -- "$@" --reload
fi

# Application-level mTLS is not implemented; the factory rejects it.
# TLS termination is handled by an independently provisioned trusted ingress.
exec opencode-lrs-bridge "$@"
