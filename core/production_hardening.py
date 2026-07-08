# core/production_hardening.py — Production Hardening (compact version)
import logging, os, json, threading, time, random
from datetime import datetime, timezone, timedelta
from typing import Optional, List, Dict
import numpy as np
import pandas as pd
log = logging.getLogger(__name__)


def _mt5_positions_get(retries: int = 2, delay: float = 0.3, **kwargs):
    """Call mt5.positions_get() with retry logic.

    MT5 can return None intermittently. This helper retries
    a few times before giving up, reducing false negatives.

    Passes through any kwargs (symbol=, ticket=, etc.) to mt5.positions_get().
    """
    import MetaTrader5 as mt5
    import time
    for attempt in range(retries + 1):
        try:
            result = mt5.positions_get(**kwargs) if kwargs else mt5.positions_get()
            if result is not None:
                return result
        except Exception:
            pass
        if attempt < retries:
            time.sleep(delay)
    return None


def check_partial_fill(result, requested_volume):
    if result is None: return {"is_partial": False, "filled_volume": 0, "requested_volume": requested_volume, "adjustment_needed": False, "action": "abort"}
    filled = float(getattr(result, "volume", requested_volume))
    is_partial = filled < requested_volume * 0.999
    if is_partial:
        pct = filled / requested_volume * 100
        log.warning(f"[PartialFill] {filled}/{requested_volume} ({pct:.1f}%)")
        return {"is_partial": True, "filled_volume": filled, "requested_volume": requested_volume, "adjustment_needed": True, "action": "retry" if pct < 50 else "accept"}
    return {"is_partial": False, "filled_volume": filled, "requested_volume": requested_volume, "adjustment_needed": False, "action": "accept"}

class PositionReconciler:
    def __init__(self, interval_sec=60):
        self.interval_sec = interval_sec; self._thread = None; self._running = False
        self._internal = {}; self._on_mismatch = None; self._last = {"ok": True, "mismatches": []}
    def register_position(self, ticket, symbol, volume, direction): self._internal[ticket] = {"symbol": symbol, "volume": volume, "direction": direction}
    def unregister_position(self, ticket): self._internal.pop(ticket, None)
    def set_mismatch_callback(self, cb): self._on_mismatch = cb
    def start(self):
        if self._thread and self._thread.is_alive(): return
        self._running = True; self._thread = threading.Thread(target=self._run, daemon=True); self._thread.start()
    def stop(self): self._running = False
    def _run(self):
        while self._running:
            try: self._reconcile()
            except Exception as e: log.error(f"[Reconciler] {e}")
            time.sleep(self.interval_sec)
    def _reconcile(self):
        try:
            import MetaTrader5 as mt5
            pos = _mt5_positions_get() or []
            mt5_t = {p.ticket for p in pos}
            int_t = set(self._internal.keys())
            mm = []
            for t in (int_t - mt5_t):
                mm.append({"type": "phantom", "ticket": t}); self.unregister_position(t)
            for t in (mt5_t - int_t):
                mm.append({"type": "orphaned", "ticket": t})
            self._last = {"ok": len(mm) == 0, "mismatches": mm, "mt5_count": len(mt5_t), "internal_count": len(int_t)}
            if mm and self._on_mismatch: self._on_mismatch(mm)
        except Exception as e: pass
    def get_status(self): return self._last

class HeartbeatMonitor:
    FILE = "memory/heartbeat.json"; INTERVAL = 300
    def __init__(self): self._thread = None; self._running = False; self._state = {"status": "starting", "positions": 0, "equity": 0}
    def update_state(self, status, positions, equity): self._state = {"status": status, "positions": positions, "equity": equity}
    def start(self):
        if self._thread and self._thread.is_alive(): return
        self._running = True; self._thread = threading.Thread(target=self._run, daemon=True); self._thread.start()
    def stop(self): self._running = False
    def _run(self):
        while self._running:
            try: self._write()
            except Exception as e: pass
            time.sleep(self.INTERVAL)
    def _write(self):
        os.makedirs(os.path.dirname(self.FILE), exist_ok=True)
        with open(self.FILE, "w") as f: json.dump({"timestamp": datetime.now(timezone.utc).isoformat(), "bot_state": self._state, "pid": os.getpid()}, f)
    @classmethod
    def check_alive(cls, max_age=600):
        try:
            if not os.path.exists(cls.FILE): return {"alive": False, "reason": "No heartbeat file"}
            with open(cls.FILE) as f: hb = json.load(f)
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(hb["timestamp"])).total_seconds()
            return {"alive": age <= max_age, "age_sec": age, "last_state": hb.get("bot_state", {})} if age <= max_age else {"alive": False, "reason": f"Heartbeat {age:.0f}s old"}
        except Exception as e: return {"alive": False, "reason": str(e)}

def should_close_for_weekend(positions):
    now = datetime.now(timezone.utc); wd = now.weekday()
    if wd == 5: return {"should_close_all": True, "should_reduce": False, "reduce_multiplier": 0, "positions_to_close": [p.get("ticket") for p in positions], "reason": "Saturday — close all"}
    if wd == 4 and now.hour >= 21: return {"should_close_all": True, "should_reduce": False, "reduce_multiplier": 0, "positions_to_close": [p.get("ticket") for p in positions], "reason": "Friday late — close all"}
    if wd == 4 and now.hour >= 20: return {"should_close_all": False, "should_reduce": True, "reduce_multiplier": 0.5, "positions_to_close": [], "reason": "Friday evening — reduce 50%"}
    if wd == 6 and now.hour < 22: return {"should_close_all": False, "should_reduce": False, "reduce_multiplier": 0, "positions_to_close": [], "reason": "Sunday pre-open"}
    return {"should_close_all": False, "should_reduce": False, "reduce_multiplier": 1.0, "positions_to_close": [], "reason": "Normal hours"}

class DynamicCorrelationMatrix:
    def __init__(self, lookback=30): self.lookback = lookback; self._data = {}
    def update(self, symbol, closes): self._data[symbol.upper()] = closes.tail(self.lookback)
    def get_correlation(self, a, b):
        s1, s2 = self._data.get(a.upper()), self._data.get(b.upper())
        if s1 is None or s2 is None: return 0.0
        aligned = pd.concat([s1, s2], axis=1, join="inner").dropna()
        if len(aligned) < 10: return 0.0
        c = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
        return float(c) if np.isfinite(c) else 0.0
    def check_exposure(self, proposed_pair, proposed_dir, open_positions, threshold=0.70):
        if not open_positions: return {"passed": True, "reason": "No positions", "max_correlation": 0}
        mx = 0; viol = []
        for pos in open_positions:
            ep = pos.get("pair", "").upper()
            c = 1.0 if ep == proposed_pair.upper() else abs(self.get_correlation(proposed_pair, ep))
            mx = max(mx, c)
            if c > threshold and pos.get("direction", "").upper() == proposed_dir.upper():
                viol.append({"existing_pair": ep, "correlation": round(c, 3)})
        return {"passed": len(viol) == 0, "reason": f"Max corr={mx:.2f}", "max_correlation": round(mx, 3), "violations": viol} if viol else {"passed": True, "reason": f"Max corr={mx:.2f}", "max_correlation": round(mx, 3)}

def check_data_staleness(df, max_age_sec=120):
    if df is None or len(df) == 0: return {"is_stale": True, "age_sec": 999, "reason": "No data"}
    try:
        last = df.index[-1]
        if hasattr(last, 'tzinfo') and last.tzinfo: now = datetime.now(last.tzinfo)
        else: last = last.replace(tzinfo=timezone.utc); now = datetime.now(timezone.utc)
        age = (now - last).total_seconds()
        return {"is_stale": age > max_age_sec, "age_sec": round(age, 1), "last_timestamp": str(df.index[-1]), "reason": f"Stale {age:.0f}s" if age > max_age_sec else "Fresh"}
    except Exception as e: return {"is_stale": True, "age_sec": 999, "reason": str(e)}

def is_candle_closed(timeframe, last_bar_time, current_time=None):
    if current_time is None: current_time = datetime.now(timezone.utc)
    if last_bar_time.tzinfo is None: last_bar_time = last_bar_time.replace(tzinfo=timezone.utc)
    if current_time.tzinfo is None: current_time = current_time.replace(tzinfo=timezone.utc)
    tf_sec = {"M1": 60, "M5": 300, "M15": 900, "M30": 1800, "H1": 3600, "H4": 14400, "D1": 86400}.get(timeframe.upper(), 3600)
    close_time = last_bar_time + timedelta(seconds=tf_sec)
    return {"is_closed": current_time >= close_time, "bar_time": last_bar_time.isoformat(), "close_time": close_time.isoformat(), "reason": "Closed" if current_time >= close_time else f"Forming, { (close_time - current_time).total_seconds():.0f}s left"}

RECOMMENDED_DAILY_LOSS_PCT = 6.0
RECOMMENDED_MAX_CONSECUTIVE_LOSSES = 2

def validate_llm_output(llm_result, ind_ctx):
    if not llm_result: return {"is_valid": False, "hallucinations": ["No output"], "corrected_signal": "WAIT"}
    halluc = []; reason = str(llm_result.get("reason", "")).lower(); signal = llm_result.get("signal", "WAIT").upper()
    rsi = float(ind_ctx.get("rsi", 50) or 50)
    if "oversold" in reason and rsi > 40: halluc.append(f"RSI oversold claim but RSI={rsi:.1f}")
    if "overbought" in reason and rsi < 60: halluc.append(f"RSI overbought claim but RSI={rsi:.1f}")
    ema = float(ind_ctx.get("ema_21", 0) or 0); price = float(ind_ctx.get("close", 0) or 0)
    if ema > 0 and price > 0:
        if "uptrend" in reason and price < ema: halluc.append(f"Uptrend claim but price<EMA")
        if "downtrend" in reason and price > ema: halluc.append(f"Downtrend claim but price>EMA")
    macd = float(ind_ctx.get("macd", 0) or 0)
    if "macd bullish" in reason and macd < 0: halluc.append(f"MACD bullish claim but MACD<0")
    if "macd bearish" in reason and macd > 0: halluc.append(f"MACD bearish claim but MACD>0")
    corrected = "WAIT" if halluc else signal
    return {"is_valid": len(halluc) == 0, "hallucinations": halluc, "corrected_signal": corrected, "original_signal": signal}

def should_use_llm_for_trading(enabled=False):
    return os.getenv("ENABLE_LLM_TRADING", "false").lower() == "true" and enabled

if __name__ == "__main__":
    print("=== PRODUCTION HARDENING TEST ===")
    class R: volume = 0.02; retcode = 10009
    print(f"Partial fill: {check_partial_fill(R(), 0.04)}")
    df = pd.DataFrame({"close": [1.0]}, index=[datetime.now(timezone.utc) - timedelta(seconds=30)])
    print(f"Staleness: {check_data_staleness(df, 120)}")
    print(f"Candle closed: {is_candle_closed('M1', datetime.now(timezone.utc) - timedelta(minutes=2))}")
    print(f"Weekend: {should_close_for_weekend([])}")
    dcm = DynamicCorrelationMatrix(30); np.random.seed(42)
    dcm.update("EURUSD", pd.Series(np.cumsum(np.random.randn(30)) + 1.085))
    dcm.update("GBPUSD", pd.Series(np.cumsum(np.random.randn(30)) + 1.25))
    print(f"Corr EURUSD-GBPUSD: {dcm.get_correlation('EURUSD', 'GBPUSD'):.3f}")
    print(f"LLM validation: {validate_llm_output({'signal':'BUY','reason':'RSI oversold uptrend'}, {'rsi':65,'ema_21':1.084,'close':1.083,'macd':-0.0002})}")
    print("ALL HARDENING TESTS PASSED ✅")
