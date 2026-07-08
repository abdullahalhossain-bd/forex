# Security

## Threat model

Forex AI runs on a single host (typically a Windows VPS for MT5 access, or
a Linux box for paper mode). It holds:

- MT5 credentials (live trading account)
- Telegram bot token (full control of the bot)
- Optional LLM API keys (OpenAI / OpenRouter / Ollama)

If any of these leak, an attacker can place real-money trades or impersonate
the bot. The system is designed assuming the host itself is trusted; the
threat surface is **secrets at rest** and **secrets in transit**.

## Secrets at rest

- `.env` is gitignored (see `.gitignore`).
- `.env.example` contains only keys with placeholder values — never real
  secrets. Reviewers: never put a real value in `.env.example`.
- The Docker image does NOT bake `.env` in (`.dockerignore` excludes it).
  Use `docker run --env-file .env ...` or `docker-compose` env_file.
- MT5 password is held in memory only; never logged. The `broker/mt5_connection.py`
  module reads `MT5_PASSWORD` from env at startup, passes it to `mt5.login()`,
  and does not retain it on the instance.
- Telegram bot token is held by `alerts/telegram_bot.py`; never logged.
- For production MT5 live, prefer a VPS with full-disk encryption (LUKS on
  Linux, BitLocker on Windows).

## Secrets in transit

- Telegram → Telegram API: HTTPS (enforced by `python-telegram-bot`).
- MT5 → broker: MT5 protocol over TLS (enforced by the terminal).
- LLM calls (optional): HTTPS to provider (OpenAI / OpenRouter). For
  self-hosted Ollama, ensure the Ollama endpoint is on localhost or behind
  a VPN.
- Dashboard (Streamlit): listens on `0.0.0.0:8501` by default. For
  production, either bind to `127.0.0.1` + SSH tunnel, or put behind a
  reverse proxy with auth. Set `DASHBOARD_PASSWORD` env var to enable
  basic auth.

## Trading safety

- **Paper mode by default** — `EXECUTION_MODE=paper` is the safe default;
  live MT5 requires explicit `mt5_live`.
- **Human override** — `orchestrator/human_override.py` provides STOP_ALL,
  CLOSE_ALL, PAUSE, RESUME via file or Telegram. See
  [`docs/trading-as-git.md`](trading-as-git.md) for the approval-gated
  workflow.
- **Kill switch** — `risk/kill_switch.py` auto-closes all positions and
  halts trading if daily drawdown exceeds `MAX_DAILY_DRAWDOWN_PCT` (default
  3%).
- **Circuit breaker** — `risk/circuit_breaker.py` pauses trading after N
  consecutive losing trades (default: 5).
- **Magic number** — All MT5 orders use magic number 424242
  (`core/constants.py:MT5_MAGIC_NUMBER`). The broker module only manages
  orders with this magic — your manual trades in the same terminal are
  untouched.

## CI security

- `.github/workflows/ci.yml` runs `pip-audit` on every PR (added in this
  update). Fails on high-severity CVEs in pinned deps.
- No `GITHUB_TOKEN` permissions beyond `contents: read`.
- No third-party Actions without SHA-pinning. (TODO: pin third-party
  actions by SHA — currently using `@v4` / `@v5` major tags.)

## Reporting a vulnerability

Email the maintainer directly. Do NOT open a public GitHub issue for
security bugs. See `SECURITY.md` for the disclosure policy.

## What this project is NOT

- Not a wallet, exchange, or custody solution. MT5 holds the funds; this
  software only places orders.
- Not audited. The risk modules are best-effort and have not been reviewed
  by a third party. Use at your own risk.
- Not responsible for broker-side failures (slippage, requotes, margin
  calls). Those are between you and your broker.
