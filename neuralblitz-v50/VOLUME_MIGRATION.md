# Runtime storage migration

The default Compose stack uses named volumes for API logs/data, Prometheus and Grafana state. Existing bind-mounted directories are not copied or removed. Before switching an existing deployment, stop it, back up its files and explicitly migrate into the correct named volumes with service-specific ownership. Verify restoration before deleting old storage. The reverse proxy now binds loopback; provision an external trusted TLS ingress separately. No production migration was executed.
