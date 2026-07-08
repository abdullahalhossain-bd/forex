# Contributing to Forex AI

Thanks for your interest in contributing! This is an experimental trading
system — contributions that improve **safety, observability, and testability**
are valued over raw feature additions.

## Before you write code

1. **Read [`AGENTS.md`](AGENTS.md)** — it explains the module map and
   load-bearing wiring. Skipping this is the #1 cause of broken PRs.
2. **Read [`docs/architecture.md`](docs/architecture.md)** for the system
   overview.
3. **Open an issue first** for non-trivial changes. A 30-min discussion
   saves a 3-hour rewrite.

## Development setup

```bash
git clone <your-fork-url>
cd forex_ai
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install ruff mypy pytest coverage pip-audit
cp .env.example .env          # fill in test values
python main.py --mode paper   # smoke test
```

## Pre-commit checklist

Run ALL of these before opening a PR. CI runs the same set.

```bash
# 1) Lint (non-blocking, but should be clean for new code)
ruff check --select=E,F,W --ignore=E501,F841,F401 .

# 2) Type-check the modules you touched
mypy risk/ orchestrator/ broker/ --ignore-missing-imports

# 3) Run the test suites
python tests/test_odd_enhancers.py
python tests/test_flip_zones.py
python tests/test_cci_state_machine.py
python tests/test_curve_mtf.py
python tests/test_risk_management.py
python tests/test_adaptive_backtest_system.py
python tests/test_production_integration.py

# 4) If you touched dependencies
pip-audit                      # fail on high-severity CVEs

# 5) If you touched Docker
docker build -t forex-ai-pr .
```

## Commit message conventions

We use a small subset of Conventional Commits:

```
<type>(<scope>): <subject>

<body — what & why, not how>
```

- **type**: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`,
  `risk`, `safety`
- **scope**: module name (`risk`, `broker`, `orchestrator`, `analysis`,
  `intel`, `agents`, `exec`, `alerts`, `docs`, `ci`, etc.)
- **subject**: imperative, lowercase, ≤72 chars

Examples:

```
feat(risk): add correlation-aware position sizer
fix(broker): handle MT5 requote on partial fills
docs(orchestrator): document trading-as-git workflow
safety(risk): tighten daily drawdown default to 3%
```

`risk` and `safety` types require a body explaining the threat model and
the chosen mitigation.

## Pull request template

When opening a PR, the template (`.github/PULL_REQUEST_TEMPLATE.md`) will
prompt you for:

- Summary of changes
- Risk impact (does this change trading behavior?)
- Test impact (which suites did you run?)
- Backward compatibility (does this break existing `memory/` state?)
- Rollback plan

## Code review criteria

Reviewers will check:

- [ ] No new direct MT5 calls outside `broker/`
- [ ] No new direct agent-to-agent imports (use the bus)
- [ ] All paths via `core/constants.py` (no hardcoded `Path("memory")`)
- [ ] All env vars via `config.py` with a default
- [ ] All timestamps UTC with explicit tz
- [ ] No `# TODO` comments (open an issue instead)
- [ ] No secrets in code, logs, or examples
- [ ] Risk changes include a test case demonstrating the failure mode
- [ ] New modules export their public API via `__init__.py`
- [ ] If touching `orchestrator/trading_orchestrator.py` or
      `risk/risk_engine.py`, request review from a maintainer

## Adding a new analysis module

1. Create `analysis/<your_module>.py` with a `compute(df: DataFrame) -> DataFrame` function.
2. Add a test in `tests/test_<your_module>.py`.
3. Register in `intelligence/confluence_engine.py` with a weight.
4. Update `docs/architecture.md` if the module introduces a new concept.
5. Run the full test suite — confluence engine tests should still pass.

## Adding a new risk check

1. Subclass `RiskCheck` in `risk/risk_engine.py`.
2. Implement `check(intention: TradeIntention, context: RiskContext) -> RiskResult`.
3. Register in `RISK_CHECKS` tuple.
4. Add a test in `tests/test_risk_management.py` demonstrating the failure
   mode the check prevents.
5. Document the threshold in `config.py` with an env var override.

## Adding a new broker

The current code has an implicit broker protocol (only MT5 is implemented).
If you add a new broker:

1. Create `broker/<your_broker>/` with `connection.py`, `order_manager.py`,
   `position_manager.py`.
2. Implement the same public methods as `broker/mt5_*.py`.
3. Add a branch in `execution/execution_router.py`.
4. Add a `EXECUTION_MODE=<your_broker>` option in `config.py`.
5. Test in paper-equivalent mode first (most brokers offer a demo).

## Licensing

By contributing, you agree that your contributions are licensed under the
project's license (see `LICENSE` or, if absent, the default MIT license
applied to the existing code).
