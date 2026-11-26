"""
yfinance data service with in-memory + SQLite caching.
All public methods are async-friendly (run blocking yfinance in thread pool).
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
from datetime import datetime, timezone, timedelta
from functools import partial
from typing import Optional

import yfinance as yf
from sqlalchemy.orm import Session

from config import get_settings
from database.db import SessionLocal
from database.models import StockCache
from services.indicators import (
    calc_ma, calc_ema, calc_rsi, calc_macd, calc_bollinger,
    macd_signal_label, compute_score, compute_swing_score, compute_performance_metrics,
)

logger = logging.getLogger(__name__)
settings = get_settings()
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

# In-memory layer on top of SQLite cache
_mem_cache: dict[str, dict] = {}

# Enriched-quote field-contract version. Bump when the MEANING of a field
# changes so previously-cached quotes are re-fetched instead of silently
# serving old semantics.
#   1 -> original
#   2 -> p52w limited to 252 bars; gc/dc are crossover EVENTS (+ gc_event/
#        dc_event/ma_state); ann_ret is full-history (ann_ret_1m added);
#        vol_r is today-vs-prior-20 (+ vol_r_5d); earn_beat removed.
#   3 -> next_earnings_date + overnight_bias added. Both are None when the
#        data is unavailable — missing is unknown, never 0 or guessed.
QUOTE_SCHEMA_VERSION = 3


def _quote_schema_ok(data: dict | None) -> bool:
    """True only when a cached quote was produced by the CURRENT field contract.

    Cached rows written before a semantics change carry the old meanings under
    the same key names, so a timestamp check alone is not enough.
    """
    return isinstance(data, dict) and data.get("schema_v") == QUOTE_SCHEMA_VERSION


def _last_market_close() -> datetime:
    """Return the most recent NYSE market close (4:00 PM ET, weekdays) as UTC.

    Data cached after this time is considered fresh; data cached before is stale.
    Ensures a single daily refresh after market close, not a rolling 24-hour timer.
    """
    try:
        from zoneinfo import ZoneInfo
        now_et = datetime.now(ZoneInfo("America/New_York"))
        use_tz = True
    except Exception:
        m = datetime.now(timezone.utc).month
        now_et = (datetime.now(timezone.utc) + timedelta(hours=-4 if 4 <= m <= 10 else -5)).replace(tzinfo=None)
        use_tz = False

    for days_back in range(8):
        day = now_et - timedelta(days=days_back)
        if day.weekday() >= 5:          # skip Saturday (5) and Sunday (6)
            continue
        close = day.replace(hour=16, minute=0, second=0, microsecond=0)
        now_cmp   = now_et.replace(tzinfo=None) if use_tz else now_et
        close_cmp = close.replace(tzinfo=None)  if use_tz else close
        if days_back == 0 and now_cmp < close_cmp:
            continue                    # today's close hasn't happened yet
        if use_tz:
            return close.astimezone(timezone.utc)
        offset_h = 4 if 4 <= close.month <= 10 else 5
        return close.replace(tzinfo=timezone.utc) + timedelta(hours=offset_h)

    return datetime.now(timezone.utc) - timedelta(hours=25)   # safety fallback


def _is_fresh(cached_at: datetime) -> bool:
    """Data is fresh if cached after the most recent NYSE market close (4pm ET).

    Refreshes once per day after market close — not on a rolling 24-hour timer.
    Manual refresh (force=True) bypasses this check.
    """
    if cached_at.tzinfo is None:
        cached_at = cached_at.replace(tzinfo=timezone.utc)
    return cached_at >= _last_market_close()


def _format_cached_at(cached_at: datetime | None) -> str | None:
    if not cached_at:
        return None
    try:
        if cached_at.tzinfo is None:
            cached_at = cached_at.replace(tzinfo=timezone.utc)
        local_dt = cached_at.astimezone()
        tz_name = local_dt.strftime("%Z")
        return local_dt.strftime("%b %d, %I:%M %p").lstrip("0") + f" {tz_name}"
    except Exception:
        return cached_at.strftime("%b %d, %I:%M %p").lstrip("0")


def _attach_cache_metadata(data: dict, cached_at: datetime | None) -> dict:
    enriched = dict(data)
    enriched["last_updated"] = _format_cached_at(cached_at)
    enriched["last_updated_iso"] = cached_at.isoformat() if cached_at else None
    return enriched


# ── Raw yfinance helpers (blocking — run in thread pool) ──────────────────

def _earnings_date_from_info(full_info: dict) -> Optional[str]:
    """Best-effort next-earnings date as an ISO ``YYYY-MM-DD`` string, or None.

    yfinance coverage is spotty and the shape varies by version and ticker:
    ``earningsDate`` / ``earningsTimestamp`` / ``earningsTimestampStart`` may
    be an epoch int/float, a list of epochs or datetimes, a date-like object,
    or a string. Anything that cannot be turned into a clean date is treated
    as unknown — never guessed, never raises.
    """
    try:
        for key in ("earningsDate", "earningsTimestampStart",
                    "earningsTimestamp", "earningsCallTimestampStart"):
            v = full_info.get(key)
            if v is None:
                continue
            if isinstance(v, (list, tuple)):
                v = v[0] if v else None
            if v is None:
                continue
            if isinstance(v, (int, float)) and math.isfinite(v):
                return datetime.fromtimestamp(v, tz=timezone.utc).date().isoformat()
            if isinstance(v, str):
                s = v.strip()[:10]
                if len(s) == 10 and s[4] == "-" and s[7] == "-":
                    return s
                continue
            # datetime / date / pandas Timestamp — anything date-like
            try:
                d = v.date() if callable(getattr(v, "date", None)) else v
                iso = d.isoformat() if callable(getattr(d, "isoformat", None)) else ""
            except Exception:
                continue
            if len(iso) >= 10:
                return iso[:10]
        return None
    except Exception:
        return None


def _fetch_quote_sync(ticker: str) -> dict:
    """Fetch quote + fundamentals synchronously via yfinance."""
    t = yf.Ticker(ticker)
    info = None
    full_info = {}
    try:
        info = t.fast_info
    except Exception as e:
        logger.debug("t.fast_info failed for %s: %s", ticker, e)
    try:
        full_info = t.info or {}
    except Exception as e:
        logger.debug("t.info failed for %s: %s", ticker, e)

    # fast_info fields (always available)
    def fast_attr(name: str):
        if info is None:
            return None
        try:
            return getattr(info, name, None)
        except Exception:
            return None

    price = fast_attr("last_price") or full_info.get("currentPrice")
    prev_close = fast_attr("previous_close") or full_info.get("previousClose")
    mkt_cap = fast_attr("market_cap") or full_info.get("marketCap")

    if price is None and not full_info:
        raise ValueError("Yahoo returned no quote data")

    chg_pct = None
    if price and prev_close and prev_close != 0:
        chg_pct = ((price - prev_close) / prev_close) * 100

    pe = full_info.get("trailingPE")
    fwd_pe = full_info.get("forwardPE")
    eps_grw = full_info.get("earningsGrowth")
    rev_grw = full_info.get("revenueGrowth")
    pm = full_info.get("profitMargins")
    debt_eq = full_info.get("debtToEquity")
    beta = full_info.get("beta")
    div_yield = full_info.get("dividendYield")
    fcf = full_info.get("freeCashflow")
    name = full_info.get("shortName") or full_info.get("longName") or ticker
    sector = full_info.get("sector") or "Unknown"
    industry = full_info.get("industry") or ""
    description = full_info.get("longBusinessSummary") or full_info.get("description") or ""
    if not description:
        try:
            description = t.get_info().get("longBusinessSummary") or ""
        except Exception:
            pass

    # Convert units
    if mkt_cap:
        mkt_cap = mkt_cap / 1e9  # → $B
    if pm is not None:
        pm = pm * 100  # → %
    if eps_grw is not None:
        eps_grw = eps_grw * 100
    if rev_grw is not None:
        rev_grw = rev_grw * 100
    if div_yield is not None:
        # yfinance changed units mid-flight: older releases returned a fraction
        # (0.0132 = 1.32%), recent ones already return a percent (1.32). Treat
        # anything <= 1.0 as a fraction and scale it; take larger values as
        # already-percent. A genuine yield > 100% doesn't exist, and a real
        # sub-1% yield reported as a percent (e.g. 0.6) is only mis-scaled to
        # 60 in the rare ambiguous band — far better than a blanket 100x error.
        div_yield = div_yield * 100 if div_yield <= 1.0 else div_yield
    if debt_eq is not None:
        debt_eq = debt_eq / 100  # yfinance returns e.g. 152 for 1.52

    quote_type = full_info.get("quoteType", "EQUITY")  # EQUITY | ETF | MUTUALFUND

    return {
        "ticker": ticker.upper(),
        "name": name,
        "sector": sector,
        "industry": industry,
        "description": description,
        "quote_type": quote_type,
        "price": price,
        "prev_close": prev_close,
        "chg_pct": round(chg_pct, 2) if chg_pct is not None else None,
        "mkt_cap": round(mkt_cap, 2) if mkt_cap else None,
        "pe": round(pe, 2) if pe else None,
        "fwd_pe": round(fwd_pe, 2) if fwd_pe else None,
        "eps_grw": round(eps_grw, 2) if eps_grw is not None else None,
        "rev_grw": round(rev_grw, 2) if rev_grw is not None else None,
        "pm": round(pm, 2) if pm is not None else None,
        "debt_eq": round(debt_eq, 3) if debt_eq is not None else None,
        "beta": round(beta, 2) if beta is not None else None,
        "div": round(div_yield, 2) if div_yield is not None else None,
        "fcf_pos": fcf is not None and fcf > 0,
        "next_earnings_date": _earnings_date_from_info(full_info),
        # NOTE: no "earn_beat" — yfinance exposes no earnings-beat field at all,
        # so it was always False and its compute_score point was unreachable.
        "earn_soon": False,  # not reliably in yfinance free tier
    }


def _fetch_history_sync(ticker: str, period: str = "5y") -> list[dict]:
    """Fetch OHLCV history synchronously."""
    t = yf.Ticker(ticker)
    hist = t.history(period=period, interval="1d", auto_adjust=True)
    if hist.empty:
        return []
    bars = []
    for i, (dt, row) in enumerate(hist.iterrows()):
        bars.append({
            "i": i,
            "date": dt.strftime("%Y-%m-%d"),
            "open": round(float(row["Open"]), 4),
            "high": round(float(row["High"]), 4),
            "low": round(float(row["Low"]), 4),
            "close": round(float(row["Close"]), 4),
            "vol": int(row["Volume"]),
        })
    return bars


def _overnight_bias(history: list[dict]) -> Optional[float]:
    """Mean overnight gap ``open[i] / close[i-1] - 1`` over the last 20 bars.

    None when fewer than 2 bars exist or no usable open/prev-close pairs —
    unknown is reported as None, never 0. Never raises.
    """
    try:
        gaps = []
        for i in range(max(1, len(history) - 20), len(history)):
            bar = history[i] if isinstance(history[i], dict) else {}
            prev = history[i - 1] if isinstance(history[i - 1], dict) else {}
            o = bar.get("open")
            pc = prev.get("close")
            if (isinstance(o, (int, float)) and isinstance(pc, (int, float))
                    and math.isfinite(o) and math.isfinite(pc) and pc > 0):
                gaps.append(o / pc - 1.0)
        return sum(gaps) / len(gaps) if gaps else None
    except Exception:
        return None


def _enrich_with_technicals(quote: dict, history: list[dict]) -> dict:
    """Compute all technical indicators and attach to quote dict."""
    if not history:
        return {**quote, "overnight_bias": None}

    closes = [b["close"] for b in history]
    highs = [b["high"] for b in history]
    lows = [b["low"] for b in history]
    vols = [b["vol"] for b in history]

    rsi_series = calc_rsi(closes, 14)
    rsi_val = next((v for v in reversed(rsi_series) if v is not None), None)

    macd_data = calc_macd(closes)
    macd_sig = macd_signal_label(macd_data["macd_line"], macd_data["signal"])

    ma50 = calc_ma(closes, 50)
    ma200 = calc_ma(closes, 200)
    ma50_val = next((v for v in reversed(ma50) if v is not None), None)
    ma200_val = next((v for v in reversed(ma200) if v is not None), None)

    price = quote.get("price") or closes[-1]
    vs_ma200 = ((price - ma200_val) / ma200_val * 100) if ma200_val else None
    vs_ma50 = ((price - ma50_val) / ma50_val * 100) if ma50_val else None

    # Golden / Death Cross — an EVENT (a cross in the last 5 bars) is reported
    # separately from the STATE (which MA is on top right now). The two MA
    # series have different None-padding lengths, so compare the CLEANED lists
    # from the end: index -1 is the same bar in both, and so is -1-k.
    CROSS_LOOKBACK = 5
    gc_event = dc_event = False
    ma_state: str | None = None
    ma50_clean = [v for v in ma50 if v is not None]
    ma200_clean = [v for v in ma200 if v is not None]
    min_len = min(len(ma50_clean), len(ma200_clean))
    if min_len >= 1:
        ma_state = "bull" if ma50_clean[-1] > ma200_clean[-1] else "bear"
    if min_len >= 2:
        # Walk the last CROSS_LOOKBACK bar-pairs looking for a sign flip.
        for k in range(min(CROSS_LOOKBACK, min_len - 1)):
            now_above = ma50_clean[-1 - k] > ma200_clean[-1 - k]
            prev_above = ma50_clean[-2 - k] > ma200_clean[-2 - k]
            if now_above and not prev_above:
                gc_event = True
                break
            if not now_above and prev_above:
                dc_event = True
                break

    # 52-week position — the LAST 252 bars only (history is now 5y; using the
    # whole cache made this a 5-year range position). Mirrors BreakoutVolume.
    if len(closes) >= 2:
        highs_52 = highs[-252:] if len(highs) >= 252 else highs
        lows_52 = lows[-252:] if len(lows) >= 252 else lows
        high52 = max(highs_52)
        low52 = min(lows_52)
        p52w = ((price - low52) / (high52 - low52) * 100) if high52 != low52 else 50
    else:
        p52w = None

    # Volume ratios. `vol_r` is the conventional single-bar confirmation figure
    # (today vs the PRIOR 20-day average, today excluded) — that's how every
    # consumer's 1.15/1.5/2.5 thresholds are meant to read. `vol_r_5d` keeps the
    # old 5-day-vs-20-day smoothed ratio for anything that wants a trend.
    prior20 = vols[-21:-1] if len(vols) >= 21 else vols[:-1]
    avg_prior_20 = (sum(prior20) / len(prior20)) if prior20 else 0
    vol_r = (vols[-1] / avg_prior_20) if (vols and avg_prior_20 > 0) else 1.0

    avg_vol_20 = sum(vols[-20:]) / min(20, len(vols)) if vols else 0
    avg_vol_5 = sum(vols[-5:]) / min(5, len(vols)) if vols else 0
    vol_r_5d = (avg_vol_5 / avg_vol_20) if avg_vol_20 > 0 else 1.0
    avg_dollar_vol_m = (avg_vol_20 * price / 1_000_000) if avg_vol_20 and price else None

    def period_return(series: list[float] | None, bars: int) -> float | None:
        if not series or len(series) <= bars:
            return None
        base = series[-bars - 1]
        if not base:
            return None
        return ((series[-1] - base) / base) * 100

    # SPY closes from memory cache (for Info Ratio) — best-effort
    spy_closes = None
    spy_entry = _mem_cache.get("history:SPY")
    if spy_entry and spy_entry.get("data"):
        spy_closes = [b["close"] for b in spy_entry["data"]]

    # Beta from yfinance (for Treynor)
    beta = quote.get("beta")

    perf = compute_performance_metrics(closes, spy_closes=spy_closes, beta=beta)
    ret_5d = period_return(closes, 5)
    ret_21d = period_return(closes, 21)
    ret_63d = period_return(closes, 63)
    spy_ret_21d = period_return(spy_closes, 21)
    spy_ret_63d = period_return(spy_closes, 63)
    rel_spy_21d = (ret_21d - spy_ret_21d) if ret_21d is not None and spy_ret_21d is not None else None
    rel_spy_63d = (ret_63d - spy_ret_63d) if ret_63d is not None and spy_ret_63d is not None else None

    # Sparkline: last 7 closes for in-table mini trend chart
    spark = [round(v, 2) for v in closes[-7:]]

    # Overnight bias: mean overnight gap over the last 20 bars (None = unknown)
    overnight_bias = _overnight_bias(history)

    enriched = {
        **quote,
        # Field-contract version. Bump whenever the MEANING of an enriched field
        # changes — cached quotes below this version are treated as stale and
        # re-enriched regardless of their timestamp (see _quote_schema_ok).
        "schema_v": QUOTE_SCHEMA_VERSION,
        "spark": spark,
        "rsi": round(rsi_val, 1) if rsi_val is not None else None,
        "macd_sig": macd_sig,
        "vs_ma50": round(vs_ma50, 1) if vs_ma50 is not None else None,
        "vs_ma200": round(vs_ma200, 1) if vs_ma200 is not None else None,
        "gc_event": gc_event,
        "dc_event": dc_event,
        "ma_state": ma_state,
        "gc": gc_event,   # legacy alias of gc_event
        "dc": dc_event,   # legacy alias of dc_event
        "p52w": round(p52w, 1) if p52w is not None else None,
        # Mean overnight gap over the last 20 bars (schema v3). 6 decimals so
        # small-but-real means don't round-collapse to a misleading 0.0.
        "overnight_bias": round(overnight_bias, 6) if overnight_bias is not None else None,
        "vol_r": round(vol_r, 2),
        "vol_r_5d": round(vol_r_5d, 2),
        "avg_dollar_vol_m": round(avg_dollar_vol_m, 1) if avg_dollar_vol_m is not None else None,
        "ret_5d": round(ret_5d, 2) if ret_5d is not None else None,
        "ret_21d": round(ret_21d, 2) if ret_21d is not None else None,
        "ret_63d": round(ret_63d, 2) if ret_63d is not None else None,
        "rel_spy_21d": round(rel_spy_21d, 2) if rel_spy_21d is not None else None,
        "rel_spy_63d": round(rel_spy_63d, 2) if rel_spy_63d is not None else None,
        **perf,
    }
    enriched["score"] = compute_score(enriched)
    swing = compute_swing_score(enriched)
    enriched["swing_score"] = swing["score"]
    enriched["swing_grade"] = swing["grade"]
    enriched["swing_components"] = swing["components"]
    enriched["swing_reasons"] = swing["reasons"]

    # Final NaN/Inf guard — prevents JSON serialisation failures from bad yfinance data
    def _safe_val(v):
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
        return v

    return {k: _safe_val(v) for k, v in enriched.items()}


# ── Public async interface ─────────────────────────────────────────────────

async def get_quote(ticker: str, db: Session, force_refresh: bool = False) -> Optional[dict]:
    """Return enriched quote dict, using cache."""
    ticker = ticker.upper()
    cache_key = f"quote:{ticker}"

    # 1. Check memory cache
    if not force_refresh and cache_key in _mem_cache:
        entry = _mem_cache[cache_key]
        # Old-contract quotes are stale no matter how recently they were cached.
        if _is_fresh(entry["cached_at"]) and _quote_schema_ok(entry.get("data")):
            return _attach_cache_metadata(entry["data"], entry["cached_at"])

    # 2. Check SQLite cache
    row: Optional[StockCache] = db.query(StockCache).filter(StockCache.ticker == ticker).first()
    quote_cached_at = row.quote_cached_at or row.cached_at if row else None
    if not force_refresh and row and row.quote_json and quote_cached_at and _is_fresh(quote_cached_at):
        data = json.loads(row.quote_json)
        if _quote_schema_ok(data):
            _mem_cache[cache_key] = {"data": data, "cached_at": quote_cached_at}
            return _attach_cache_metadata(data, quote_cached_at)
        # else: behind-current schema — fall through to a fresh fetch + re-enrich.

    # 3. Fetch from yfinance
    try:
        loop = asyncio.get_event_loop()
        quote = await loop.run_in_executor(None, _fetch_quote_sync, ticker)
        history = await get_history(ticker, db)
        if not history:
            history = []
        enriched = _enrich_with_technicals(quote, history)
    except Exception as e:
        logger.warning("Skipping %s: %s", ticker, e)
        # Write a failure marker so we don't retry until after next market close.
        # quote_json stays None so the ticker won't appear in screener results,
        # but cached_at is set so _is_fresh() treats it as "done for today".
        try:
            now = datetime.now(timezone.utc)
            fail_row = db.query(StockCache).filter(StockCache.ticker == ticker).first()
            if fail_row:
                fail_row.quote_cached_at = now   # refresh timestamp, leave quote_json as-is
                fail_row.cached_at = now
            else:
                db.add(StockCache(ticker=ticker, quote_json=None, cached_at=now, quote_cached_at=now))
            db.commit()
        except Exception:
            db.rollback()
        return None

    # 4. Persist to cache (re-query row — get_history may have inserted it)
    now = datetime.now(timezone.utc)
    quote_json = json.dumps(enriched)
    row = db.query(StockCache).filter(StockCache.ticker == ticker).first()
    if row:
        row.quote_json = quote_json
        row.quote_cached_at = now
        row.cached_at = now
    else:
        row = StockCache(ticker=ticker, quote_json=quote_json, cached_at=now, quote_cached_at=now)
        db.add(row)
    db.commit()

    _mem_cache[cache_key] = {"data": enriched, "cached_at": now}
    return _attach_cache_metadata(enriched, now)


def _cached_bars(row) -> list[dict]:
    """The row's stored bars, from the columnar BLOB or legacy JSON
    (services/bar_store.py — the only reader of those columns)."""
    if not row:
        return []
    from services import bar_store
    return bar_store.read_bars(getattr(row, "history_blob", None), row.history_json)


# A refetch returning fewer than this share of the cached bars is treated as a
# bad response, not as the truth. Real history only grows (5y window rolls
# forward ~1 bar a day), so a legitimate refetch is never much shorter.
MIN_REFETCH_RATIO = 0.9


def history_fetch_rejection(cached: list[dict], fetched: list[dict]) -> str | None:
    """Why a freshly fetched history must NOT replace the cached one, or None.

    Yahoo occasionally answers with an empty or truncated series (a handful of
    bars, or the last few weeks only). Accepting that silently deleted years
    of good history and the ticker then vanished from every backtest. Pure."""
    if not cached:
        return None                        # nothing to protect
    if not fetched:
        return f"fetch returned no bars (cache has {len(cached)})"
    if len(fetched) < len(cached) * MIN_REFETCH_RATIO:
        return (f"fetch returned {len(fetched)} bars vs {len(cached)} cached "
                f"(< {int(MIN_REFETCH_RATIO * 100)}%) — looks truncated")
    try:
        if str(fetched[-1].get("date")) < str(cached[-1].get("date")):
            return (f"fetch ends {fetched[-1].get('date')}, before the cache's "
                    f"{cached[-1].get('date')}")
    except (AttributeError, IndexError):
        return "fetch returned malformed bars"
    return None


async def get_history(ticker: str, db: Session, period: str = "5y", force_refresh: bool = False) -> list[dict]:
    """Return OHLCV history list, using cache."""
    ticker = ticker.upper()
    cache_key = f"history:{ticker}"

    if not force_refresh and cache_key in _mem_cache:
        entry = _mem_cache[cache_key]
        if _is_fresh(entry["cached_at"]):
            return entry["data"]

    row: Optional[StockCache] = db.query(StockCache).filter(StockCache.ticker == ticker).first()
    history_cached_at = row.history_cached_at or row.cached_at if row else None
    if (not force_refresh and row and (row.history_blob or row.history_json)
            and history_cached_at and _is_fresh(history_cached_at)):
        data = _cached_bars(row)
        _mem_cache[cache_key] = {"data": data, "cached_at": history_cached_at}
        return data

    try:
        loop = asyncio.get_event_loop()
        history = await loop.run_in_executor(None, partial(_fetch_history_sync, ticker, period))
    except Exception as e:
        logger.error(f"Failed to fetch history for {ticker}: {e}")
        return []

    cached_bars = _cached_bars(row)
    rejected = history_fetch_rejection(cached_bars, history)
    if rejected:
        # Keep the good cache and do NOT mark it fresh, so the next refresh
        # cycle retries. Overwriting here is how BK/HOLX/MMC/SEE lost five
        # years of bars to a single empty Yahoo response.
        logger.warning(f"Kept cached history for {ticker}: {rejected}")
        return cached_bars

    # Columnar BLOB + content version (ML4T gap 9, services/bar_store.py). A
    # refetch that materially changes bars already stored (a new dividend or
    # split adjustment, corrected values) keeps the previous series as a
    # revision first — in the same commit — so old results stay reproducible.
    from services import bar_store
    now = datetime.now(timezone.utc)
    blob, text, version = bar_store.payload_for(history)
    if row:
        if cached_bars:
            prev_version = bar_store.row_version(row.history_blob, row.history_json, row.history_version)
            bar_store.note_rewrite(db, ticker, "cache", cached_bars, history, prev_version, version)
        row.history_blob, row.history_json, row.history_version = blob, text, version
        row.history_cached_at = now
        row.cached_at = now
    else:
        row = StockCache(ticker=ticker, history_blob=blob, history_json=text, history_version=version,
                         cached_at=now, history_cached_at=now)
        db.add(row)
    db.commit()

    _mem_cache[cache_key] = {"data": history, "cached_at": now}
    return history


async def get_batch(tickers: list[str], db: Session, force_refresh: bool = False) -> list[dict]:
    """Fetch multiple quotes concurrently."""
    async def fetch_one(ticker: str):
        local_db = SessionLocal()
        try:
            return await get_quote(ticker, local_db, force_refresh)
        finally:
            local_db.close()

    tasks = [fetch_one(t) for t in tickers]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    return [r for r in results if isinstance(r, dict)]


def get_macd_series(history: list[dict]) -> dict:
    """Return full MACD series for charting."""
    closes = [b["close"] for b in history]
    return calc_macd(closes)


def get_rsi_series(history: list[dict]) -> list:
    closes = [b["close"] for b in history]
    return calc_rsi(closes, 14)


def get_ma_series(history: list[dict], period: int) -> list:
    closes = [b["close"] for b in history]
    return calc_ma(closes, period)


def get_bb_series(history: list[dict]) -> list:
    closes = [b["close"] for b in history]
    return calc_bollinger(closes)


# ── Rate Limiting & Tracking ───────────────────────────────────────────────

class APIRateLimiter:
    def __init__(self, limit_per_hour: int = 2000):
        self.limit = limit_per_hour
        self.count = 0
        self.current_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        self.lock = asyncio.Lock()

    async def increment(self) -> bool:
        """Increments the counter. Returns True if successful, False if limit reached."""
        now_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        async with self.lock:
            if now_hour > self.current_hour:
                self.current_hour = now_hour
                self.count = 0
            
            if self.count >= self.limit:
                return False
            self.count += 1
            return True

    def get_status(self) -> dict:
        """Returns current usage dictionary"""
        now_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        if now_hour > self.current_hour:
            return {"used": 0, "limit": self.limit, "reset": (now_hour + timedelta(hours=1)).isoformat()}
        return {"used": self.count, "limit": self.limit, "reset": (self.current_hour + timedelta(hours=1)).isoformat()}

# Global rate limiter instance
limiter = APIRateLimiter(limit_per_hour=2000)

def is_market_open() -> bool:
    """Returns True if the US market is currently open"""
    try:
        from zoneinfo import ZoneInfo
        now_et = datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        # Fallback if zoneinfo isn't available
        m = datetime.now(timezone.utc).month
        now_et = (datetime.now(timezone.utc) + timedelta(hours=-4 if 4 <= m <= 10 else -5)).replace(tzinfo=None)
        
    if now_et.weekday() >= 5: # Weekend
        return False
    
    current_time = now_et.time()
    market_open = current_time.replace(hour=9, minute=30, second=0, microsecond=0)
    market_close = current_time.replace(hour=16, minute=0, second=0, microsecond=0)
    
    return market_open <= current_time <= market_close


# ── Universe background refresh ────────────────────────────────────────────

def cleanup_old_entries(db: Session) -> int:
    """Delete StockCache rows not updated in the last max_age_days days."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=settings.cache_max_age_days)
    deleted = db.query(StockCache).filter(StockCache.cached_at < cutoff).delete()
    db.commit()
    if deleted:
        logger.info(f"Cleaned up {deleted} stale cache entries (> {settings.cache_max_age_days} days old)")
    return deleted


def invalidate_legacy_cache(db: Session) -> int:
    """Reset cached_at for entries that pre-date performance metrics (missing 'sharpe' field).

    This forces refresh_universe to re-fetch those tickers so risk ratio fields
    (sharpe, sortino, calmar, etc.) get computed and stored. Safe to call on every
    startup — once entries are refreshed they will have the field and be skipped.
    """
    epoch = datetime(2000, 1, 1, tzinfo=timezone.utc)
    rows = db.query(StockCache).filter(StockCache.quote_json.isnot(None)).all()
    count = 0
    for row in rows:
        try:
            data = json.loads(row.quote_json)
            if "sharpe" not in data:
                row.cached_at = epoch
                count += 1
        except Exception:
            pass
    if count:
        db.commit()
        logger.info(f"Invalidated {count} legacy cache entries missing performance metrics — will re-fetch")
    return count


def invalidate_short_history_cache(db: Session, min_bars: int = 420) -> int:
    """Force refresh for histories shorter than `min_bars`.

    Older installs cached 6 months or 1 year of bars — not enough for the
    200-day MA regime gate plus a meaningful walk-forward backtest window.
    The fetch window is now 5y; existing 2y caches (~501 bars) stay above this
    threshold and upgrade to 5y naturally on the next post-close refresh (or
    immediately via a manual screener refresh), avoiding repeated refetches of
    genuinely short-history (recent-IPO) tickers.
    """
    from sqlalchemy import or_
    from services import bar_store
    epoch = datetime(2000, 1, 1, tzinfo=timezone.utc)
    rows = db.query(StockCache).filter(or_(StockCache.history_json.isnot(None),
                                           StockCache.history_blob.isnot(None))).all()
    count = 0
    for row in rows:
        # bar_count reads a BLOB's header only — no decode of 5 years of bars.
        if bar_store.bar_count(row.history_blob, row.history_json) < min_bars:
            row.history_cached_at = epoch
            row.quote_cached_at = epoch
            row.cached_at = epoch
            count += 1
    if count:
        db.commit()
        logger.info(
            "Invalidated %s short history cache entries (<%s bars) so MA200 breadth can refresh",
            count,
            min_bars,
        )
    return count


def invalidate_legacy_schema_cache(db: Session) -> int:
    """Force quote refresh for rows written under an older field contract.

    `get_quote` already refuses to serve a quote whose `schema_v` is behind
    QUOTE_SCHEMA_VERSION, but the background refresher (`refresh_universe`)
    picks stale tickers by timestamp alone. Back-dating those rows at startup
    lets the sweep re-fetch them instead of waiting for an on-demand hit.
    """
    epoch = datetime(2000, 1, 1, tzinfo=timezone.utc)
    rows = db.query(StockCache).filter(StockCache.quote_json.isnot(None)).all()
    count = 0
    for row in rows:
        try:
            data = json.loads(row.quote_json or "{}")
        except Exception:
            data = {}
        if not _quote_schema_ok(data):
            row.quote_cached_at = epoch
            row.cached_at = epoch
            count += 1
    if count:
        db.commit()
        logger.info(
            "Invalidated %s cache entries below quote schema v%s — will re-enrich",
            count, QUOTE_SCHEMA_VERSION,
        )
    return count


def invalidate_missing_swing_score_cache(db: Session) -> int:
    """Force quote refresh for cache rows created before swing_score existed."""
    epoch = datetime(2000, 1, 1, tzinfo=timezone.utc)
    rows = db.query(StockCache).filter(StockCache.quote_json.isnot(None)).all()
    count = 0
    for row in rows:
        try:
            data = json.loads(row.quote_json or "{}")
        except Exception:
            data = {}
        if "swing_score" not in data:
            row.quote_cached_at = epoch
            row.cached_at = epoch
            count += 1
    if count:
        db.commit()
        logger.info("Invalidated %s cache entries missing swing_score — will re-score", count)
    return count


def get_universe_status(db: Session, universe: list[str]) -> dict:
    """Return how many universe tickers have been attempted (loaded) and have fresh data."""
    total = len(universe)
    universe_set = set(universe)
    # Count ALL rows including failure markers (quote_json=None) as "attempted/loaded"
    rows = db.query(StockCache).all()
    loaded = sum(1 for r in rows if r.ticker in universe_set)
    fresh  = sum(
        1 for r in rows
        if r.ticker in universe_set
        and r.quote_json
        and _is_fresh(r.quote_cached_at or r.cached_at)
    )
                 
    last_updated_time = None
    latest = max((r.cached_at for r in rows if r.ticker in universe_set and r.cached_at), default=None)
    if latest:
        try:
            from datetime import timezone as _tz
            dt = latest.replace(tzinfo=_tz.utc) if latest.tzinfo is None else latest
            local_dt = dt.astimezone()
            tz_name = local_dt.strftime("%Z")
            last_updated_time = local_dt.strftime("%b %d, %I:%M %p").lstrip('0') + f" {tz_name}"
        except Exception:
            last_updated_time = latest.strftime("%b %d, %I:%M %p").lstrip('0')
                 
    # Append the rate limiter status
    limit_status = limiter.get_status()
    return {"total": total, "loaded": loaded, "fresh": fresh, "rate_limit": limit_status, "last_updated_time": last_updated_time}


async def refresh_universe_once(universe: list[str], db_factory, force: bool = True) -> dict:
    """Refresh the universe once, respecting the yfinance rate limiter."""
    worker_count = 8
    refreshed = skipped = 0

    async def fetch_one(ticker: str) -> bool:
        if not await limiter.increment():
            return False
        db = db_factory()
        try:
            await get_quote(ticker, db, force_refresh=force)
            return True
        except Exception as e:
            logger.debug("Scheduled refresh skipped %s: %s", ticker, e)
            return True
        finally:
            db.close()

    queue = asyncio.Queue()
    for ticker in universe:
        queue.put_nowait(ticker)

    hit_limit = False

    async def worker():
        nonlocal refreshed, skipped, hit_limit
        while not queue.empty() and not hit_limit:
            ticker = await queue.get()
            try:
                ok = await fetch_one(ticker)
                if ok:
                    refreshed += 1
                else:
                    skipped += queue.qsize() + 1
                    hit_limit = True
            finally:
                queue.task_done()
            await asyncio.sleep(0.2)

    workers = [asyncio.create_task(worker()) for _ in range(min(worker_count, len(universe)))]
    await asyncio.gather(*workers)
    return {"refreshed": refreshed, "skipped": skipped, "hit_limit": hit_limit}


async def refresh_universe(universe: list[str], db_factory, force: bool = False) -> None:
    """
    Background continuous loop that polls the API while respecting rate limits.
    If market is open, it will query across the hour avoiding limits.
    If market is closed, it sweeps once and then waits.
    """
    worker_count = 8

    async def fetch_one(ticker: str, force_flag: bool):
        # Stop and wait if rate limit is hit
        if not await limiter.increment():
            return False
            
        db = db_factory()
        try:
            await get_quote(ticker, db, force_refresh=force_flag)
        except Exception as e:
            logger.debug(f"Background fetch skipped {ticker}: {e}")
        finally:
            db.close()
        await asyncio.sleep(0.2)
        return True

    while True:
        db = db_factory()
        try:
            existing = {
                r.ticker: (r.quote_cached_at or r.cached_at)
                for r in db.query(StockCache).all()
            }
        finally:
            db.close()

        # Re-check stale tickers
        stale = universe if force else [
            t for t in universe
            if t not in existing or not _is_fresh(existing[t])
        ]

        if not stale:
            # Everything is fresh. Sleep a bit then check again.
            await asyncio.sleep(60)
            force = False # clear force flag after one loop
            continue
            
        logger.info(f"Background universe loop: {len(stale)}/{len(universe)} tickers need updating")
        
        queue = asyncio.Queue()
        for ticker in stale:
            queue.put_nowait(ticker)

        hit_limit = False

        async def worker():
            nonlocal hit_limit
            while not queue.empty() and not hit_limit:
                ticker = await queue.get()
                try:
                    res = await fetch_one(ticker, force)
                    if not res:
                        hit_limit = True
                finally:
                    queue.task_done()

        workers = [asyncio.create_task(worker()) for _ in range(min(worker_count, len(stale)))]
        await asyncio.gather(*workers)

        if hit_limit:
            logger.warning(f"Hourly API rate limit reached ({limiter.limit}). Pausing background polling until next window.")
            now = datetime.now(timezone.utc)
            next_hour = (now + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
            await asyncio.sleep((next_hour - now).total_seconds())
        
        # If the market was closed, we do not want to constantly run. 
        # By definition, if stale was empty, it skips above. 
        # So we just wait 5 minutes before the next stale check.
        await asyncio.sleep(300)
        force = False
