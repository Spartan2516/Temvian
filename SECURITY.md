# Security policy

## Reporting a vulnerability

Please report security problems privately through
[GitHub's vulnerability form](https://github.com/Spartan2516/Temvian/security/advisories/new).
Do not open a public issue. Include the version, a small configuration or dataset that shows the
problem, and what an attacker could gain.

This is a personal project, so there is no guaranteed response time. I aim to reply within a week.

## Supported versions

Fixes go into the latest release.

## What Temvian does with your data

- Audits run inside your own process. Temvian makes no network requests, and it turns off DuckDB's
  automatic extension downloads.
- Configuration is read with YAML's safe loader. Column names, paths and filter values are quoted
  before they reach SQL, and the format has no field for custom SQL.
- Reports contain values from your data, including ids and source records. Treat them with the
  same care as the dataset itself.
- The HTML report inserts data as text and blocks network requests with a content security policy.

A configuration can point to any file the current user can read. Do not run configurations from
people you do not trust.
