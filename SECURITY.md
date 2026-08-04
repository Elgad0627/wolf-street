# Security Policy

## Reporting a vulnerability

Do not open a public issue for a suspected security vulnerability or an exposed credential. Contact the repository owner privately and include a concise reproduction path, affected files or endpoints, and the potential impact.

## Handling credentials

- Keep credentials in a local `.env` file only; it is intentionally ignored by Git.
- Start with paper trading (`LIVE_TRADING=0`) or an exchange testnet.
- If an exchange key may have been exposed, revoke it immediately and replace it with a least-privilege key with withdrawals disabled.
- Never add keys, tokens, private URLs, session files, databases, logs, or raw market captures to commits.
