# Security policy

## Scope and support

This repository includes the LRS Python package, the Integration Bridge, and NeuralBlitz v50 experiments. Their deployment and validation maturity differs. No version-wide production security certification or guaranteed support period is established.

## Reporting a vulnerability

Use the repository's [Security advisories](https://github.com/NeuralBlitz/lrs-agents/security/advisories) interface if private reporting is enabled. If it is unavailable, open an issue requesting a private contact channel without disclosing the exploit or sensitive details.

Include the affected component, exact revision, reproduction steps, impact, and relevant sanitized logs. Do not post working credentials, personal records, private keys, or weaponized proof-of-concept details publicly. No response-time SLA is promised.

## Handling exposed credentials

Treat exposed credentials as compromised. Revoke or rotate them at their issuer; removing them from Git does not invalidate them. Review logs, deployment configuration, forks and cached objects as appropriate. Never include original credentials in remediation commits.

## Deployment boundaries

Authentication, TLS ingress, secret storage, persistence, dependency updates and CI are separate controls. Review the component-specific deployment contracts and known limitations before production use. A merged change or passing CI alone is not certification.

Maintainers should preserve exact-revision evidence and coordinate disclosure through an appropriate private channel.
