# Security Policy

## Supported versions

Security reports should include the affected commit, release, or artifact revision. The project is currently in research-definition stage and does not yet publish a supported binary runtime release.

## Reporting a vulnerability

Please use GitHub's private vulnerability reporting feature when available. Do not post secrets, access tokens, private prompt data, or exploit payloads in a public issue.

If private reporting is unavailable, open a minimal public issue that asks maintainers for a private reporting route without including sensitive details.

## Security-sensitive areas

The project will treat the following as security-relevant:

- untrusted model archive parsing and decompression limits;
- path traversal and unsafe checkpoint loading;
- arbitrary code execution through model outputs or tool handlers;
- unsafe pickle/deserialization behavior;
- dependency and build supply-chain risks;
- cross-session fast-memory leakage;
- accidental logging of private prompts or data;
- malicious or license-incompatible training datasets.

## Required engineering controls

- Prefer non-executable tensor/array formats and strict schema validation.
- Enforce maximum archive, tensor, and decompressed sizes.
- Verify checksums before tensor allocation.
- Reject unknown archive versions and malformed offsets.
- Never execute model-produced code or commands inside the inference runtime.
- Keep fast state session-local and reset it on new sessions.
- Redact prompts and credentials from diagnostic logs.
- Pin dependencies and review security advisories before releases.
