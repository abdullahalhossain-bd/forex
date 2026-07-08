# Operations Runbook

> Day-to-day operations for a Forex AI deployment. Read this if you're
> running the system live.

## Daily checks (5 min)

1. **Audit trail scan**
   ```bash
   python -c "from orchestrator.audit_trail import AuditTrail; \
              a = AuditTrail(); \
              [print(e) for e in a.entries[-50:] if e['event_type'] in ('error','warning','safety_trigger','human_override')]"
   ```
   Look for repeated errors, safety triggers, or human override events.

2. **Risk state**
   ```bash
   cat memory/drawdown_state.json | jq .
   cat memory/capital_allocation_state.json | jq .
   ```
   Daily drawdown should be within `MAX_DAILY_DRAWDOWN_PCT`. If kill switch
   triggered, investigate before RESUME.

3. **Trading-as-Git journal** (if enabled)
   ```bash
   python -m orchestrator.trading_as_git status
   ```
   Staged or committed entries should not linger beyond their TTL.

4. **Open positions**
   ```bash
   python -c "from broker.position_manager import PositionManager; \
              pm = PositionManager(); [print(p) for p in pm.open_positions()]"
   ```
   Reconcile against MT5 terminal manually.

5. **Log tail**
   ```bash
   tail -200 logs/forex_ai.log
   ```

## Weekly checks (30 min)

1. **Backup verification**
   ```bash
   ls -lh backups/    # should have 7 daily snapshots
   tar -tzf backups/$(ls -t backups/ | head -1) | head   # spot-check
   ```

2. **Strategy performance**
   - Run `python run_backtest.py --since 7d` and compare to live P&L.
   - Divergence > 10% suggests slippage or stale data.

3. **Dependency updates**
   ```bash
   pip list --outdated
   pip-audit
   ```
   Apply security patches; pin in `requirements.txt`.

4. **Disk space**
   ```bash
   du -sh memory/ logs/ backups/ data/backtest_cache/
   ```
   Trim `data/backtest_cache/` if > 5GB. Rotate `backups/` past 30 days.

## Monthly checks (1 hour)

1. **Risk parameter review**
   - Review `MAX_DAILY_DRAWDOWN_PCT`, `MAX_POSITION_SIZE`, `MAX_CONCURRENT_TRADES`.
   - Adjust based on account growth / drawdown history.

2. **Model retraining**
   - `python -m ai.automated_retraining` triggers a full retrain.
   - Compare new model metrics in `reports/model_performance_<date>.json`.

3. **Agent health**
   - `python -c "from orchestrator.system_state import SystemStateManager; s=SystemStateManager(); print(s.state)"`.
   - Restart counts > 10/month indicate a deeper issue.

## Incident response

### Kill switch triggered

1. Verify drawdown in `memory/drawdown_state.json`.
2. Check open positions in MT5 terminal — kill switch should have closed them.
3. Investigate root cause: bad signal? Slippage? News event?
4. Once resolved, `/resume` via Telegram or `echo '{"command":"RESUME"}' > memory/human_override_cmd.json`.

### MT5 connection lost

1. Check MT5 terminal on the host — is it running? Logged in?
2. `broker/health_monitor.py` will auto-pause trading after 60s.
3. Restart MT5 terminal; system reconnects automatically.
4. If persistent, switch to `EXECUTION_MODE=paper` to keep analysis running.

### Telegram bot unresponsive

1. Check `ps aux | grep telegram` — is the bot process alive?
2. Check `logs/telegram.log` for errors.
3. Restart: `python -m alerts.telegram_bot &`.
4. While down, file-based override still works:
   `echo '{"command":"STOP_ALL"}' > memory/human_override_cmd.json`

### Suspicious trade

1. **STOP** the trade via Trading-as-Git:
   ```bash
   python -m orchestrator.trading_as_git reject <id> "investigating"
   ```
2. If already pushed, close manually in MT5 terminal.
3. Review audit trail for the trade:
   ```bash
   python -c "from orchestrator.audit_trail import AuditTrail; \
              a = AuditTrail(); \
              [print(e) for e in a.entries if e.get('data',{}).get('trade_id')=='<id>']"
   ```
4. If pattern repeats, disable the strategy via `memory/disabled_patterns.json`.

## Backup and restore

### Backup (automatic, daily)

```bash
# Crontab entry (already in scripts/install_cron.sh)
0 2 * * * cd /path/to/forex_ai && tar -czf backups/$(date +\%Y\%m\%d).tar.gz \
    memory/ database/ config.py .env
```

### Restore

```bash
# 1. Stop the system
echo '{"command":"STOP_ALL"}' > memory/human_override_cmd.json
sleep 10

# 2. Restore backup
tar -xzf backups/20260706.tar.gz -C /tmp/restore
cp /tmp/restore/memory/*.json memory/
cp /tmp/restore/database/trader.db database/  # if used

# 3. Verify state
python -c "from orchestrator.system_state import SystemStateManager; \
           print(SystemStateManager().state)"

# 4. Resume
echo '{"command":"RESUME"}' > memory/human_override_cmd.json
```

## Performance tuning

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| High CPU | Too many symbols in universe | Reduce `SYMBOLS` in config |
| High memory | `data/backtest_cache/` bloated | Clear cache, reduce `BACKTEST_CACHE_DAYS` |
| Slow cycle | LLM calls blocking decision | Reduce LLM call frequency, or disable `MasterAnalyst` |
| Slippage | Trading outside London/NY overlap | Tighten `SESSION_FILTER` |
| Missed signals | Cycle interval too long | Reduce `CYCLE_INTERVAL_SECONDS` (default 60) |
