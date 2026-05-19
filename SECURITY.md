# Security Policy

## Supported versions

loqui is pre-1.0; security fixes are applied to the latest release on the `main`
branch.

| Version | Supported |
| ------- | --------- |
| 0.1.x   | ✅        |

## Reporting a vulnerability

Please report security issues privately rather than opening a public issue.

- Use GitHub's **Report a vulnerability** button (Security → Advisories) on this
  repository, or
- email the maintainer listed on the GitHub profile.

Include a description, reproduction steps, and the affected version. You can
expect an initial response within a few days. Once a fix is available it will be
released and the advisory published.

## Scope

loqui processes audio files and loads model configs. When running with the
optional `hf` extra it will download and execute third-party model code from the
Hugging Face Hub — only load models you trust.
