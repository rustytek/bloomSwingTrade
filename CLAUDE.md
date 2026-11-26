# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SwingTrader is a self-hosted swing trading screener — a FastAPI backend + vanilla JS frontend deployed via Docker or as a Home Assistant OS (HAOS) native add-on. It screens S&P 500 and ETF tickers with technical indicators (RSI, MACD, Bollinger Bands, MA50/200 trend state, Golden/Death Cross events), per-user watchlists/portfolios, and optional AI analysis via Anthropic Claude, OpenAI, or LiteLLM (the local/self-hosted path — see aiProxy's `CLAUDE.md`). LiteLLM is the only AI backend this app talks to — it never calls a model runtime directly. **`AI_MODEL`/`REPORT_MODEL` must always be a LiteLLM tier alias** (e.g. `tooling_high`), never a raw provider model name, so the physical model behind an alias can change without a config edit here. No model name is hardcoded anywhere in the codebase; `services/ai_service.py::looks_like_raw_model_name()` flags a raw name at startup, and `test_passes.py` fails the build if one is reintroduced.

## Common Commands

```bash
# Run locally (dev)
pip install -r requirements.txt
python main.py

# Docker (recommended)
docker-compose up --build -d
docker-compose logs -f swingtrader

# Run test suites
python test_passes.py            # core logic: trade plans, strategies, backtest math, journal
python test_indicators.py        # calculation regressions: indicators / market_data / strategies
python test_portfolio_risk.py    # correlation, open risk, concentration, edge-weighted sizing
python test_backtest.py          # backtest engine, exit rules, no-look-ahead, Wilson CI
python test_edge.py              # edge matrix verdicts (holdout + BH), evidence override safety, scorecard, stats, trial log / Deflated Sharpe
python test_plan_persistence.py  # plan-intent columns, notes backfill, entry_chasing honesty
python test_jobs.py              # background jobs: worker subprocess, dedupe, stale reaping
python test_weekly_plan.py       # weekly-plan decisions, risk-aware buy pick, strategy rationale coverage
python test_broker.py            # Robinhood OAuth/MCP (mocked), order validation, paper safety, fill sync
python test_fixes.py             # layering (no services->api imports), AI provider fail-loud, CORS, stub hygiene, AI output validation
python test_history.py           # 20-year archive: splice/rebase, yfinance→Tiingo fallback, backfill, 20y engine path, real-VIX regimes, API
```

**359 tests across eleven suites** (`python test_broker.py` covers the Robinhood/Trade layer, fully mocked). All are self-contained (no network) except
`test_jobs.py`, which deliberately **launches a real worker subprocess** against a
throwaway SQLite file in a temp dir — mocking the subprocess would let the very
layer it guards break while the test still passed. `test_passes.py`
installs permissive import stubs for `fastapi`, `jose`, `passlib` and `bcrypt` (appended to the
**end** of `sys.meta_path`, so a real install always wins, and **removed again — finder and stub modules — right after
the imports**, so a stub can never leak into another suite sharing the process) purely so the pure helper functions
living in `api/*.py` can be imported without the full web stack.

> **Counting routes:** this FastAPI version stores `_IncludedRouter` lazy references, so
> `len(app.routes)` UNDERCOUNTS and filtering on `hasattr(r, "path")` silently omits every
> router-mounted endpoint. Always verify through `app.openapi()["paths"]` (currently 88; the OAuth callback is excluded from the schema).

The app runs on HTTPS at `https://localhost:8443`. Swagger docs at `/api/docs`.

## Architecture

### Entry Points
- `haos_entry.py` — Used by Docker/HAOS; reads `/data/options.json` (HA config) or falls back to env vars
- `main.py` — FastAPI app: registers routers, initializes DB, generates SSL cert, starts uvicorn + APScheduler

### Request Flow
```
React SPA (static/*.html) → FastAPI (main.py)
  → auth/ (JWT login/register)
  → api/ (stocks, screener, watchlist, portfolio, ai, charts, today, weekly_plan, broker,
          settings, journal, backtest, scorecard, jobs, risk)
  → services/ (market_data, indicators, ai_service, chart_service, report_service,
               strategies, strategy_rationale, regime, trade_plan, today, weekly_plan,
               broker_service, brokers/robinhood_mcp, secrets_box, circuit_breaker)
  → SQLite via SQLAlchemy (database/)
```

### Page Routes
- `/` — the **Playbook** (`static/today.html`). Three-cell regime band (quadrant/ADX/SPY/VIX + sizing-stance line + "day N of regime" counter · the `transition.reason` "time to change strategy" signal · the risk budget from `GET /api/portfolio/risk`, with `unstopped_warning` shown loudly in red). Below the band sits the **AI Guide** panel — the latest `GuideCache` briefing loads on page open (the 05:45 weekday `daily_guide` job writes it), with a model dropdown + Regenerate via `POST /api/ai/guide`; claim-checked markdown that narrates the page's own numbers. Main column: setups **grouped by strategy**, each group header carrying that strategy's tested edge in the *current* quadrant from `GET /api/edge-matrix`, verdict-coloured (confirmed green / unproven amber / mis-tagged red). A collapsed "standing down" strip explains every off-regime strategy. Right rail: positions sorted by urgency with their `actions[]` verbatim, book exposure, and the morning checklist. The **Plan-a-Trade modal** wraps `POST /api/portfolio/assess` and commits through `POST /api/portfolio`; its commit button is disabled while any warning is `block` level. (Also the 404 catch-all fallback.)
- `/plan` — the **Weekly Plan** (`static/plan.html`), the second tab: a five-step walkthrough (read the market → strategies in play and *why* → what to do with each holding → new trades → review) built on `GET /api/weekly-plan`. Every recommendation carries a plain-English `why[]`. Recommended orders are pre-ticked; the ticks are saved to localStorage `st_trade_selection` (a JSON array of order ids) **plus** `st_trade_selection_week` (= the plan's `week_of`), so a selection never carries into a new week. "Continue to Trade" hands the selection to `/trade`. Nothing is placed from this page.
- `/trade` — the **Trade** page (`static/trade.html`), deliberately the **last** tab: connect Robinhood → paper/live → pick orders from `/api/weekly-plan` (honouring the week-scoped selection keys) → preview → place, plus a **Robinhood holdings** panel and an order-history panel. See "Trade / Robinhood" below.
- `/screener` — the screener (`static/index.html`, formerly served at `/`).
- `/backtest` — the **Strategy Lab** (`static/backtest.html`). Headlined by the strategy × regime edge matrix, a **20-year price history** panel (coverage from `GET /api/history/status`, admin-only download button), then a single-strategy walk-forward with a rotation/trade_plan mode toggle, sortable trade log with exit-kind distribution, and a severity-sorted caveats panel.
- `/scorecard` — the **Scorecard** (`static/scorecard.html`): realized expectancy vs the backtest's expected R, per-strategy drift with a sample-size guard, and execution-quality leaks ranked by realized R cost. Metrics the app cannot compute get their own "Not Measurable Yet" panel — never `0`, never `--` — each naming the field that must be persisted first.
- `/journal` — trade journal (`static/journal.html`).
- `/charts` — chart dashboard (`static/charts.html`).
- `/admin` — user management (`static/admin.html`), admin-only. Create/edit/delete users, reset passwords, toggle admin, and set/clear each user's per-user LiteLLM key. The header "Users" link (in `common.js`) is shown only to admins.
- Shared page chrome is centralized in **`static/js/common.js`** (auth/fetch helpers, `NAV_LINKS`, `buildTopbar`/`initHeader`, the ticker-detail modal) and **`static/css/common.css`** (`.topbar`, `.brand`, `.btn*`, `.hint` tooltips, `.ticker-link`, `.modal*`, and the `.muted`/`.mono`/`.up`/`.down`/`.error` text primitives), both served via the `/static` StaticFiles mount. **Every page links `common.css` and loads `common.js` before its own inline script**, and builds its bar with `<div id="topbar" class="topbar"></div>` + `initHeader('<path>', leftExtraHtml)`. Never hand-write nav markup or re-inline the palette — both drifted badly in the past (pages stuck on "Today"/"Backtest" with no Scorecard link, and journal/admin quietly using a different green for P&L). Page-specific bar controls go through `leftExtraHtml`; because `initHeader` injects them with `innerHTML`, **their listeners must be attached after the returned promise settles**.
- **Never redeclare a `common.js` top-level name in a page script.** A page `const`/`let` that reuses one is a `SyntaxError` that blanks the whole page — including over one of its `function`s, because a global function declaration creates a non-configurable global property. This bit twice during the refactor (`_tdChart` in charts.html, `fmtPct` in index.html). Note `token` is a **function**, and `authHdr()` returns only `Authorization` — any request with a JSON body must add `Content-Type` itself (see `jsonHdr()` in report.html, `jsonAuthHdr()` in index.html). `charts.html` deliberately overrides `openTickerDetail`/`closeTickerModal` with its richer tabbed modal, naming its chart handle `_tdLwChart` to avoid the clash.
- `static/index.html` is React + in-browser Babel, so it reads `NAV_LINKS` as data and renders it with JSX; it must **not** call `initHeader()`, which would fight React's DOM. Babel standalone appends the transpiled code as a real `<script>`, so its top-level bindings share global scope with `common.js` just like any other page.
- `test_passes.py` guards all of this: shared-chrome usage, NAV_LINKS as the only nav source, every nav href having a route, the palette living only in `common.css`, and — via `node --check` on `common.js` + each page's inline script — that they actually compile together.

### Key Files
| File | Purpose |
|---|---|
| `config.py` | Pydantic Settings — all env vars with defaults |
| `database/models.py` | ORM models: User, WatchlistItem, PortfolioPosition, StockCache, AICache, ReportCache, ClosedTrade, HistoryArchive, HistoryRevision, BacktestRun, EquitySnapshot, BreakerState |
| `database/db.py` | SQLAlchemy engine, `get_db()` FastAPI dependency |
| `auth/deps.py` | `get_current_user` / `get_current_admin` JWT dependencies |
| `services/market_data.py` | yfinance wrapper, dual-layer cache (in-memory dict + SQLite), indicator calculation; emits the `schema_v: 3` quote contract (see "Quote Field Contract" below) |
| `services/universe.py` | ~530 tickers: S&P 500 constituents (curated 2025-01; BK→BNY and MMC→MRSH renamed, HOLX/SEE/EA/EQR/AVB removed 2026-09-24 after the backfill found no data) + ETF lists |
| `services/ai_validation.py` | Checks LLM output against the numbers the app put in the prompt (ML4T gap 10) — see "AI Output Validation" below |
| `services/ai_service.py` | Abstract `AIService` base + Mock/LiteLLM implementations. `get_ai_service()` returns the mock **only** for `AI_PROVIDER=none`; `anthropic`/`openai` (not implemented) and unknown providers **raise** rather than silently serving mock output |
| `services/indicators.py` | Technical indicators; includes `calc_atr(highs, lows, closes, period=14)` (Wilder-smoothed) and `calc_adx(highs, lows, closes, period=14)` (Wilder ADX/+DI/-DI — trend-strength gauge behind `services/regime.py`; **the DI series is offset by `period`, not 1** — getting that wrong silently yields look-ahead values). `compute_performance_metrics` returns **both** `ann_ret` (full-history annualized %, the figure Sharpe/Sortino/Calmar/Info Ratio/Treynor are computed from) and `ann_ret_1m` (21-bar annualized %); both annualize over `n-1` return periods |
| `services/regime.py` | ADX + 200MA + VIX/realized-vol market regime classifier — see "Market Regime" below |
| `services/regime_risk.py` | Regimes as a **risk lens** (ML4T gap 4): continuous `market_risk()` multiplier (0.5–1.0), fuzzy `quadrant_memberships()`, per-strategy `strategy_fit()`, and `sizing_multiplier()` shared by the Playbook and the backtest — see "Market Regime" below |
| `services/strategies.py` | 9-strategy framework; registry `STRATEGIES` (see below) |
| `services/trade_plan.py` | `build_trade_plan(...)`: ATR entry zone, stop, fixed-fractional sizing, R-multiple target (see below) |
| `services/portfolio_risk.py` | Portfolio-level risk: returns-based correlation matrix (date-aligned, 30-bar minimum overlap), open R / unstopped-position detection, sector + weighted-beta concentration, portfolio heat, and `assess_new_position()` pre-trade block/warn checks |
| `services/exits.py` | Pluggable exit rules — `FixedStopTarget`, `AtrTrailingStop` (chandelier), `TimeStop`, `PartialProfitTaking`, `RegimeExit` — plus the priority-ordered `resolve_exit()` resolver. Stop fills are assumed to precede target fills within a bar. `build_exit_rules(..., strategy_id=…)` resolves the time stop's `max_bars` as: explicit caller value > the strategy's numeric `horizon_days` > `DEFAULT_TIME_STOP_BARS` (20). `strategy_horizon_days()` reads only the numeric attribute — `details["horizon"]` is prose and is never parsed |
| `api/portfolio.py` | Positions CRUD/close/CSV-import, plus `GET /api/portfolio/risk` (heat, open risk, concentration, correlation matrix) and `POST /api/portfolio/assess` (pre-trade check). The `GET /api/portfolio` summary carries `open_r` and `portfolio_heat` |
| `services/today.py` | Builds the `/api/today` payload; exposes `position_flags()` helper (see below) |
| `services/strategy_rationale.py` | Written **why** for every strategy: `why_it_works`, `best_when`, `fails_when`, and a `regime_fit` sentence per quadrant. `rationale_for(id, quadrant)` adds `fit_now`. Surfaced in `/api/today`'s `strategy_regime_status[].rationale`, the Strategy Lab catalog, and the Weekly Plan. It is opinion, not evidence — the UI always labels it as such next to the edge-matrix verdict. `test_weekly_plan.py` fails if a registered strategy or quadrant has no text |
| `services/weekly_plan.py` / `api/weekly_plan.py` | `GET /api/weekly-plan` — the decision layer on top of `build_today` (so the two pages can never disagree). See "Weekly Plan" below |
| `services/edge_matrix.py` | Strategy × regime EVIDENCE matrix — one walk-forward per actionable strategy, bucketed by the `quadrant` already stamped on each rebalance period. Per-cell Wilson CI + `confidence`, and a `verdict` (`confirmed`/`unproven`/`mis-tagged`/`untagged-edge`) saying whether the hand-written `Strategy.regimes` tag is actually supported. 12h per-user cache |
| `services/stats.py` | Pure-stdlib inference (no scipy in the image): Student-t p-values, AR(1) effective n (ρ clipped to [0, 0.9] — dependence never makes a sample look bigger), regime-episode ids + cluster-robust SE (`episode_ids`, `cluster_se`), Benjamini-Hochberg q-values, Sharpe standard error / PSR / expected-max-Sharpe / Deflated Sharpe |
| `services/trial_log.py` | Strategy Lab trial log (`backtest_runs`) and the per-run `selection_bias` (Deflated Sharpe) block — see Backtesting |
| `services/scorecard.py` | Realized (journal) vs expected (edge matrix) per strategy — `drift` plus a sample-size-guarded recommendation — and `execution_quality()` (entry chasing / stop loosening / overstayed horizon / off-regime entries), which returns any metric it cannot compute as explicitly UNAVAILABLE with the field it needs |
| `api/scorecard.py` | `GET /api/scorecard`, `GET /api/edge-matrix` (cold call returns "not computed yet"; `?refresh=true` builds), `POST /api/edge-matrix/invalidate` |
| `api/today.py` | `GET /api/today` — daily dashboard |
| `api/settings.py` | `GET`/`PUT /api/settings` — account_size, risk_pct, max_positions, atr_stop_mult, r_multiple, max_open_r, use_evidence_regimes, regime_sizing, plus the four `breaker_*` thresholds (null = default; `breaker_effective` = what is in force; a halt drawdown not above the size-down drawdown is a 422) |
| `services/circuit_breaker.py` | Account-level kill switch (ML4T gap 7) — equity snapshots, graduated warn/reduce/halt, the halt latch and its acknowledgement. See "Account Circuit Breaker" below |
| `api/risk.py` | `GET /api/risk/breaker` (state + last 60 snapshots; records today's intraday snapshot) and `POST /api/risk/breaker/acknowledge` (409 when there is no halt) |
| `api/journal.py` | `GET /api/journal` — `trades` is the LIMIT-ed display page, while `stats`, `by_strategy` and `equity_curve` are all computed from **every** closed trade. `_stats` splits `scratch` (pnl == 0) out of `losses`, so `win_rate = wins/(wins+losses)`, and reports `r_sample` (how many trades actually carry an `r_multiple`) because `avg_r`/`expectancy_r` use that subset while `win_rate` spans all decided trades. `DELETE /api/journal/{id}` |
| `services/long_history.py` | The 20-year archive: `splice()` joins archive bars (older) onto the StockCache (recent) and **rebases** the archive onto the cache's adjustment basis using shared dates (a split/dividend after the backfill would otherwise be a fake jump; inconsistent ratios → archive not used, reported). `run_backfill()` (job worker only) downloads SPY and ^VIX first, then the universe + watchlists; resumable, never shrinks a stored series, retries problem tickers at most daily, refreshes ^VIX whenever it falls behind (it is not in the daily cache). `status()` feeds the Strategy Lab panel |
| `services/history_sources.py` | Fetchers for the backfill: `fetch_yfinance` (primary) and `fetch_tiingo` (fallback; ADJUSTED fields; `brk-b` symbols; no indices; 429 → `TiingoRateLimited`, and the run stops using Tiingo — free tier is 50 requests/hour). `assess()` rejects empty / truncated (starts later than the ticker's known 5-year cache start) / stale / >2%-holed downloads; `better()` picks between sources |
| `api/history.py` | `GET /api/history/status` (coverage, sources, problems, last run, plus a `storage` block: columnar progress, revision count/bytes), `POST /api/history/backfill` (**admin only** — the archive is shared; one download at a time across all users), `POST /api/history/storage/migrate?vacuum=` (**admin only** — the JSON → columnar conversion, below) |
| `services/bar_store.py` | Price-bar storage (ML4T gap 9): the columnar codec, data versions, the revision history and the one-time migration — see "Price Storage" below. **The only code that reads or writes `StockCache.history_blob/history_json` and `HistoryArchive.bars_blob/bars_json`** is `read_bars()` / `payload_for()` here |
| `api/backtest.py` | Walk-forward backtest; `GET /api/backtest/strategies` returns each strategy's `details` (horizon/how/rules/scoring/parameters) plus a `backtestable` flag, rendered as a detail panel on the backtest page. Only **actionable** strategies are accepted by `/walk-forward` (`BACKTESTABLE_STRATEGIES`) — the engine is long-only, so watchlist-only signals like `bear_reversal_watch` are rejected there while staying visible in the catalog |

### Caching Strategy
Two-layer cache: in-memory Python dict (`_mem_cache`) → SQLite `StockCache` table. Data is considered "fresh" if cached **after the most recent NYSE market close (4pm ET)** — not a rolling TTL. Quote and history TTLs are configurable via env vars but default to daily refresh.

**A refetch can never shrink the cache.** `get_history` is the only writer of `StockCache.history_json`; before writing it runs `history_fetch_rejection(cached, fetched)` and keeps the cached bars (without marking them fresh, so the next cycle retries) when Yahoo returns nothing, fewer than `MIN_REFETCH_RATIO` (90%) of the cached bars, or a series that ends earlier than the cache. A single empty Yahoo answer used to overwrite five years of bars — BK, HOLX, MMC and SEE were found with 0 bars, EA/EQR with 1, and silently dropped out of every backtest.

### Price Storage — Columnar, Versioned, Revisioned (`services/bar_store.py`, ML4T gap 9)

- **Format.** A series is one BLOB — `b"SBR1"` + a small JSON header (bar count, each field's name/kind/width in the series' own key order) + zlib of byte-shuffled columns (float64 / int64 / fixed-width ASCII, with a null mask where needed). It decodes to **exactly** the dicts that were encoded (same keys, order, types; NaN/inf/-0.0/None intact), so nothing downstream changed. A series the codec can't hold exactly (bools, mixed int/float columns, differing keys, non-ASCII) stays JSON — `payload_for()` falls back automatically. numpy + zlib only: pyarrow/Parquet would add 100+ MB to the image for one table. Measured on the real 20-year DB: see the gap 9 note in `ML4T_GAPS.md` / the commit message.
- **Columns.** `StockCache.history_blob` + `history_version`; `HistoryArchive.bars_blob` + `data_version` (`bars_json` is NOT NULL in existing databases, so a converted archive row keeps `""`). Always read through `bar_store.read_bars(blob, json)` — BLOB first, JSON fallback (unmigrated rows, and a BLOB that fails to decode). `read_bars(..., since=, keep_before=)` builds only the bars a trimmed backtest needs.
- **Data versions.** `bars_version(bars)` = SHA-1 of `json.dumps(bars)` (16 hex). A JSON row's version is the hash of its text, so it is **identical before and after migration**. Every walk-forward response carries a top-level `data_versions` block (`fingerprint` over every ticker's cache/archive version, per-ticker `versions`, `sources`), deliberately **outside `metrics`** so the frozen rotation digest is untouched, and `data_quality.sources` + a `data_sources` caveat say where each ticker's prices came from (`cache` or `archive:<yfinance|tiingo>+cache`) and that point-in-time index membership is not available from free data.
- **Revisions.** When a refetch materially changes bars already stored — any of O/H/L/C beyond `REVISION_REL_TOL` (5 bps) on a date both versions cover, excluding the old series' last bar (may have been an in-progress session) and volume (revised routinely) — the previous series is written to `history_revisions` (`HistoryRevision`: kind `adjustment`/`split`/`correction`, reason, diff summary, prev/new version, the encoded old series) **in the same commit** as the new data. A longer or rolled-forward series is not a revision. Writers: `market_data.get_history` (cache), `long_history._store` (backfill), `history_archive.ensure_archive` (arbitrary-era mode); all go through `note_rewrite()`, which never raises. Retention: `REVISIONS_PER_SERIES` (3) per ticker+store and `REVISIONS_MAX_BYTES` (64 MB) overall, oldest pruned first. `revision_bars(rev)` reconstructs an old series.
- **Migration.** New writes are columnar immediately. Existing JSON rows are converted by the `bar_storage_migration` job (`bar_store.migrate`), which `main.py::_kick_bar_storage_migration()` enqueues at startup **only while rows are pending** (owned by the configured admin), and which admins can start from `POST /api/history/storage/migrate`. Each row is re-decoded and must serialize to exactly its stored JSON before the JSON is cleared; the UPDATE is conditional on the row still holding that JSON, because the web process keeps refreshing cache rows meanwhile (a raced row is left for the next run). Batches commit separately, so it is resumable. SQLite reuses the freed pages but doesn't shrink the file: `?vacuum=true` compacts it afterwards (locks the DB for the duration — tens of seconds on the HA box). **Downgrade caveat:** a version older than this change reads an empty `history_json` after migration.

History cache window is **5 years** in `services/market_data.py` (`get_history`/`_fetch_history_sync` defaults, and the `api/stocks.py` `/history` endpoint default — keep these in sync so a detail-view refetch can't shrink the shared cache). Existing shorter caches upgrade to 5y on the next post-close refresh (or a manual screener refresh). For backtests over **arbitrary historical eras** beyond the rolling window, see `services/history_archive.py` (below).

### Quote Field Contract (`schema_v: 3`)

Enriched quotes carry `"schema_v": QUOTE_SCHEMA_VERSION` (currently `3`, defined in
`services/market_data.py`). **Both** quote cache-read paths in `get_quote` — the in-memory
`_mem_cache` and the SQLite `StockCache.quote_json` row — treat a cached quote whose `schema_v`
is behind the current version as **stale regardless of its timestamp** and re-fetch/re-enrich
it. `invalidate_legacy_schema_cache()` runs at startup so the background universe sweep picks
old rows up too (it selects stale tickers by timestamp alone and would otherwise miss them).

**Bump `QUOTE_SCHEMA_VERSION` whenever the *meaning* of an enriched field changes** — not
merely when a field is added. The front end must also fall back to `--` on any new key rather
than rendering `undefined`/`NaN`, since a stale row can still arrive mid-refresh.

| Field | Meaning |
|---|---|
| `p52w` | Position within the true 252-bar (52-week) range. **Was** computed over the full 5-year cache, which made a stock at its 52-week low report ~60%. |
| `gc` / `dc` | Golden/Death **crossover EVENT** within the last 5 bars — *not* a standing state. Previously one of the two was always true, so every uptrending stock was badged "Golden Cross". |
| `gc_event` / `dc_event` | Explicit aliases of `gc`/`dc`. Prefer these in new code. |
| `ma_state` | `"bull"` \| `"bear"` \| `None` — whether MA50 is currently above/below MA200. This is the state `gc`/`dc` used to carry; anything that wants trend state (scoring, ranking, filters) must read this. |
| `ann_ret` | **Full-history** annualized %. Consistent with `sharpe`/`sortino`/`calmar`, which are computed from the same series. |
| `ann_ret_1m` | 21-bar (1-month) annualized %. This is what the old `ann_ret` key actually held. |
| `vol_r` | Today's volume ÷ the prior 20-day average (conventional single-bar volume confirmation). |
| `vol_r_5d` | The former 5-day ÷ 20-day average ratio, preserved. |
| `earn_beat` | **Removed** — it read a yfinance field (`earningsBeat`) that does not exist, so it was always false and its `compute_score` point could never be earned. |
| `schema_v` | Internal marker, value `3`. Never displayed. |
| `next_earnings_date` | ISO date of the next earnings report when yfinance exposes one (`earningsDate`/`earningsTimestamp*`); **often `None`** — coverage is spotty and an absent value means "unknown", never "safe". Warns at <=7 days in `portfolio_risk.assess_new_position` (`earnings_proximity`, never blocks) and flags held positions in `today.py::position_flags`. |
| `overnight_bias` | Mean of `open[i]/close[i-1] - 1` over the last 20 bars (Lou-Polk-Skouras: momentum profits accrue overnight). `None` with <2 usable bars. Also a factor input to `multi_factor_ranker`. |

**Consumers of this contract.** Anything reading a quote must pick the right half of each pair:
- `api/screener.py` — the `gc`/`dc` filters mean a **cross event in the last 5 bars** (the UI labels them "Golden/Death Cross (last 5d)"); the `ma_state` filter (`""`/`"bull"`/`"bear"`) is how to filter on the standing MA50-vs-MA200 trend. `vol_r_min` filters the single-bar ratio, `vol_r_5d_min` the smoothed one.
- `api/watchlist.py::composite_rank` (module-level, so it is unit-testable) — the 0.5 trend bonus keys off `ma_state == "bull"`; a fresh `gc_event` adds a separate 0.25. Keying the state bonus off `gc` made it effectively never fire and silently reordered the watchlist.
- `api/ai.py` — the technicals whitelist passed to the LLM sends `ma_state` **and** `gc`/`dc`, plus `ann_ret_1m` **and** `ann_ret`, so the model cannot conflate a fresh cross with an established trend, or a 1-month pace with a long-run rate. `services/ai_service.py::generate_signals`' docstring is the written-down version of the same contract.
- `services/backtest.py::build_decision_cockpit` uses `gc_event`/`dc_event` and says "crossed"; `services/today.py::position_flags` uses `ann_ret_1m`.

> **Gotcha:** `ScreenerFilters` is a plain `BaseModel`, so pydantic v2's default `extra="ignore"` applies — a filter key the front end sends but the model does not declare is **silently dropped, not rejected**. A new filter must be added to the model *and* to `_passes()`, or the control will appear to work and quietly do nothing.

`div_yield` is unit-autodetected: yfinance changed `dividendYield` from a fraction to a
percent across versions, so a raw value `<= 1.0` is multiplied by 100 and anything larger is
taken as already-percent.

### Strategy Framework (`services/strategies.py`)
Registry `STRATEGIES` maps ids to `Strategy` instances:
- `momentum_rotation` — Clenow-style 90-bar exponential regression slope × R².
- `pullback_50ma` — buy dips to the 50MA in an uptrend.
- `breakout_volume` — 60-day-high breakout on >=1.5x volume.
- `mean_reversion` — Connors-style RSI(2) < 10 washout above the 200MA (lower Bollinger touch confirms); short 3–10 day snap-back holds.
- `dual_momentum` — Antonacci-style: 12-1 month absolute momentum gate (must beat cash) ranked by risk-adjusted score — the return divided by its volatility over that **same** 252→21 bar span (the skipped last month is excluded from the volatility too).
- `volatility_breakout` — Donchian 20-day-high breakout confirmed by ATR expansion: current ATR(14) above the average of the **prior** 20 ATR readings, today excluded (vs. `breakout_volume`'s share-volume confirmation, which excludes today the same way).
- `sector_rotation` — same regression-slope×R² approach as `momentum_rotation`, restricted to the 11 SPDR sector ETFs via `applies_to()`.
- `bear_reversal_watch` — RSI(2) > 90 inside a confirmed downtrend; `actionable = False` (watchlist-only, never gets a trade plan — this is a long-only app).
- `low_vol_trend` — uptrend names ranked by lowest realized volatility; defensive tilt for choppy/volatile regimes.
- `multi_factor_ranker` — a fixed-weight blend of the best-documented cross-sectional factors: 12-1 momentum (0.35), nearness to the 52-week high (0.25), inverse 60-day volatility (0.15), 20-day overnight-return bias (0.15), and 60-day trend R-squared (0.10). The honest version of an ML ranker — no training, no lookahead; the edge matrix measures whether the blend pays.

Each `Strategy` exposes `candidate(bars, idx)` (backtest hook, uses `bars[:idx+1]`) and `scan(ticker, bars, quote)` (live hook returning a `Setup`). Two additional class attributes drive regime awareness and safety: `regimes: list[str]` (which `services/regime.py` quadrants a strategy is built for) and `actionable: bool` (whether it should ever get a live trade plan). `applies_to(ticker)` restricts a strategy to a ticker sub-universe (used by `sector_rotation`); it's checked by both `scan()` and the walk-forward backtest.

### Market Regime (`services/regime.py`)
Two independent axes classify the market into one of four quadrants (`QUADRANTS`): **direction** (SPY above/below its 200-day MA) and **trend strength**, measured by `calc_adx` (ADX(14) on SPY — the "when to change strategies" indicator: ADX >= 25 is trending, < 20 is choppy, 20–25 is a transition band), plus a VIX-based (or, for historical backtests without a per-date VIX, SPY's own realized-volatility proxy) crisis overlay:
- `trending_bull` / `trending_bear` — ADX >= ~20 and above/below the 200MA.
- `choppy_calm` / `choppy_volatile` — ADX < 25 with normal/elevated volatility.

`classify_regime()` also returns a `transition` event (e.g. "ADX fell below 20 — trend exhausted, favor mean-reversion") whenever a threshold was crossed in the last few sessions — this is what `today.html`'s regime banner surfaces as the "time to change strategy" signal. `services/today.py::build_today` routes through `_resolve_active_strategies()`, which uses `strategies_for_regime_with_evidence` + `services/edge_matrix.get_cached_matrix(user_id)` when the per-user `User.use_evidence_regimes` setting (or the module-level `set_evidence_override`) is on. Three invariants: it **never builds** the matrix (a cold build is minutes — a cache miss means "no evidence", not "wait"); a missing, stale or malformed matrix degrades to **exactly** the hand-written-tag behaviour; and it **ships OFF**. Each `strategy_regime_status[]` entry carries an `evidence` sub-object (`effect`: excluded/promoted/unchanged, `verdict`, `n`) and the payload a top-level `evidence_regimes` summary, so the UI can explain why a strategy was stood down or promoted.

**Regimes as a risk lens, not only a switch (ML4T gap 4, `services/regime_risk.py`).** The hard quadrant still decides which strategies are *active* (unchanged). On top of it, `classify_regime()` now returns `risk` = `{score, multiplier, floor, components{direction, volatility, trend}, memberships, explanation}` computed from the **same** inputs through logistic ramps, so nothing steps at ADX 20/25, the 200-day MA or VIX 25 (pinned by `test_regime_multiplier_has_no_step_at_any_threshold`). `multiplier` ∈ [0.5, 1.0] and is monotone in every input — **regime can only cut risk, never lever up**: bear weight 0.45 (SPY vs 200MA, ±1% ramp), volatility 0.40 (VIX vs 25, or realized vol vs 22), no-trend 0.10 (ADX vs 25), combined multiplicatively. `memberships` is a fuzzy `classify_quadrant` (sums to 1; equals the hard tree far from every threshold), and `strategy_fit(regimes, memberships)` → `{weight, label: full|fading_out|fading_in|out}` is carried on every `strategy_regime_status[].regime_fit` (with a `note` sentence) and in the Weekly Plan's `strategies_running/standing_down[].regime_fit` and buy `why[]`. **Sizing only changes when the per-user `User.regime_sizing` is on (ships OFF)**: `services/today.py::_regime_sizing()` then hands `build_trade_plan` a per-strategy `regime_multiplier = sizing_multiplier(market, fit) = market × (0.5 + 0.5 × fit)`, clamped to [0.5, 1.0]. With it off, `_build_setups` makes exactly the old `build_trade_plan` call (pinned byte-for-byte). The payload carries a top-level `regime_sizing` summary and the regime band shows "Regime risk ×0.xx · sizing ON/off". The backtest can measure it: `run_walk_forward_backtest(..., regime_sizing=True)` (trade_plan only; `GET /api/backtest/walk-forward?regime_sizing=true`, the Strategy Lab "Regime sizing" checkbox) applies the same multiplier at each decision date; off, `parameters` and results are unchanged.

`strategies_for_regime(quadrant)` returns the strategy ids tagged for a quadrant; `services/today.py::build_today` uses it to mark each strategy active/inactive for the live setups list, and `services/backtest.py::run_walk_forward_backtest` uses the same `classify_quadrant`/`trend_strength_label` helpers to tag every historical rebalance period, producing a `regime_breakdown` (per-quadrant CAGR/win-rate) in the walk-forward response — the Backtest page's Strategy Comparison and single-strategy results both surface this.

### Long Builds Are Background Jobs — Never HTTP Requests

**This rule exists because breaking it took the whole add-on down (2026-09-23).**
`/api/edge-matrix?refresh=true` ran one full walk-forward per strategy inside the
request. It was already offloaded to a worker thread with `anyio.to_thread`, which
stops the build *blocking* the event loop but does nothing about **GIL contention**:
sustained CPU left uvicorn too few cycles to complete a TLS handshake, so cloudflared
logged `net/http: TLS handshake timeout` against **every** endpoint — `/auth/me` and
`/api/today` included — and Cloudflare returned 502 for the entire app. The Supervisor
watchdog then restarted the container, which killed the in-flight build, wiped the
in-memory chart cache, and left the user retrying into the same wall.

The diagnostic tell: **uvicorn's access log only prints on response completion**, so
the requests that hung are invisible in the add-on log. An app log that looks healthy
while cloudflared logs handshake timeouts means a starved loop, not a slow endpoint.

| File | Purpose |
|---|---|
| `database/models.py::BackgroundJob` | `background_jobs` table: status, `progress` 0–1, `progress_detail`, `heartbeat_at`, `result_json`, `params_key` |
| `services/jobs.py` | API-side registry. `enqueue()` **reuses an in-flight job with the same `(user, kind, params_key)`** — the outage log shows `?refresh=true` arriving twice concurrently, doubling the load. `reap_stale()` fails a job whose heartbeat is older than `STALE_AFTER` (12 min), so a killed worker can't block the feature forever. `to_dict()` deliberately omits the result payload; polls must stay cheap |
| `services/job_worker.py` | `python -m services.job_worker <job_id>` — a **fresh interpreter with its own GIL**. Must have no import side effects (it runs per job) and must never import `main.py`. Every path ends in a terminal status. Kinds: `edge_matrix`, `daily_report`, `history_backfill` (the 20-year download), and a `selftest` kind that exercises the whole pipeline in seconds |
| `api/jobs.py` | `GET /api/jobs`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`. Cancel marks the row inactive so a rebuild can start; it does **not** kill the detached worker, and says so |
| `main.py::orphan_background_jobs()` | Runs at startup. Workers die with the container, so anything still `queued`/`running` is dead — resetting it immediately avoids a 12-minute window where no rebuild can start after every restart |

`subprocess.Popen` with `-m`, not `fork` (inherits locks from a process already running
an asyncio loop plus threads) and not `spawn` (re-imports `main.py` and would start a
second web app). `build_edge_matrix(..., progress=cb)` drives the heartbeat; a failing
callback is swallowed so progress reporting can never sink a finished build.

`GET /api/edge-matrix?refresh=true` returns `{status:"building", job:{...}}` in
milliseconds. **Three states, not two** — `not_computed` / `building` / `cached`; a UI
that renders `building` as `not_computed` invites a second build onto a loaded box.
Cached reads consult the **job table first**, because `edge_matrix._cache` is in-memory
and empties on every restart.

`services/chart_service.py`'s cache is also memory-only, so `main.py::_warm_chart_cache()`
fills it in the background at startup rather than making the first `/charts` visitor pay
for the cold fetch inside their own request.

**The daily AI report is a job too (second outage, 2026-09-24 05:31).** The 05:30
scheduler ran `generate_daily_report` for every user on the web event loop. Per-ticker
quote enrichment (`_enrich_with_technicals`) and 5-year history parsing
(`_closes_from_cache`) are synchronous there, and the chart cache (6 h TTL, warmed at the
previous deploy) had expired, so yfinance threads were refilling it on the same GIL. The
add-on stopped answering its `GET /` health check, the Supervisor logged `Watchdog found
app SwingTrader is unhealthy`, and killed it (`exit code 137` — the SIGKILL after the stop
timeout, **not** OOM). The add-on log shows the report starting and then `Started server
process` with **no shutdown line and no traceback** — that signature means "killed from
outside", so read `ha_get_logs(source="system_service", slug="supervisor")` for why.
Now: `services/report_service.py::run_daily_report_job()` enqueues a `daily_report` job
(handler in `job_worker.py`, own session, a 60 s heartbeat coroutine because the LLM call
may run up to its 900 s timeout, longer than `STALE_AFTER`) and awaits it with
`services/jobs.py::wait_for()` — `asyncio.sleep` polls of one row, zero work on the loop.
Both the scheduler (users one at a time) and `POST /api/ai/daily-report` use it; the
endpoint's response shape and its RuntimeError→503 behaviour are unchanged. The user's
LiteLLM key is read from the `users` row inside the worker and is **never** put in
`params_json`. `test_jobs.py::test_daily_report_never_runs_on_the_web_event_loop` guards
the regression.

### Evidence Layer (`services/edge_matrix.py`, `services/scorecard.py`, `api/scorecard.py`)

`Strategy.regimes` is a hand-written literal — an opinion. The edge matrix turns the backtest into evidence about whether that opinion holds, per quadrant, and the scorecard compares what a strategy was *supposed* to deliver against what the journal says it *did*.

- `GET /api/edge-matrix` — **a cold call deliberately does NOT build**: it returns `{status:"not_computed", matrix:null, message, last_error, strategies[], quadrants[], thresholds{}}` so the page paints instantly. `?refresh=true` **enqueues a background job and returns at once** with `{status:"building", job:{...}}` — it does not build inline (see "Long Builds Are Background Jobs" above; doing so 502'd the whole app). **The payload is NESTED under `matrix`** — `matrix.strategies[id].cells[quadrant]` carries `{n, avg_period_return, win_rate, win_rate_ci_low/high, cum_return, confidence, tagged, verdict, verdict_detail}`, plus `matrix.strategies[id].overall`, `matrix.evidence_regimes` and `matrix.caveats`. Assigning the whole envelope to a variable and reading `.strategies` off it silently returns nothing — that exact bug once made the Playbook's evidence chips invisible even with a fully built matrix.
- **How cells are measured (`METHOD_VERSION = 5`; 3 = next-session fills, see Backtesting; 4 = holdout + multiple-testing gates, below; 5 = regime-episode clustering with hysteresis, below).** Builds run with `spy_regime=False`: the SPY>200MA entry filter blocks every entry whenever SPY is below its 200-day MA — which is how `trending_bear` and most of `choppy_volatile` are *defined* — so with it on (v1) those cells were ~100% cash periods scored as 0% results. A period that held nothing and exited nothing is excluded from its cell and reported as `idle_periods`. `is_current(matrix)` rejects any matrix without the current `method_version`; `GET /api/edge-matrix` reports such a job-table result as `not_computed` with `outdated: true` and a rebuild message instead of serving it. **Bump `METHOD_VERSION` whenever cell measurement changes.**
- **`get_cached_matrix(user_id)` falls back to the job table.** Builds run in the worker process, so they never land in the web process's `_cache`; before this fallback the Playbook evidence override, the Weekly Plan verdicts and the Scorecard's expected R never saw a built matrix (only the Strategy Lab, which reads the job table, did).
- The matrix carries `data_quality` (from the first strategy's run) and its caveats, plus a `no_regime_filter` caveat.
- Verdicts: `confirmed` / `unproven` / `mis-tagged` / `untagged-edge`. **A thin cell never produces a confident verdict** — a low-`n` losing cell is `unproven`, not `mis-tagged`. **Since v4 (ML4T gap 2a) the sign of a cell is only a candidate** (`judge_cell` → `(verdict, verdict_reason)`): it stands only if (1) its mean is significant after a **Benjamini-Hochberg** correction across every judged cell (`FDR_Q` 0.10; `apply_verdicts()` sets `q_value`; the t-test in `services/stats.py::mean_test` uses an **effective n**, reported as `n_effective` — see the v5 episode note below), and (2) both the **discovery** segment (before `HOLDOUT_START`, 2019-01-01) and the **holdout** segment (2019+) have ≥ `MIN_SEGMENT_PERIODS` periods with a mean of the same sign. Each side of the split holds a bear market (2008/2011/2015-16/2018 vs 2020/2022). Without the 20-year archive there is no discovery segment, every cell is `unproven`, and a high-severity `no_discovery_segment` caveat says so. Measured on the real 20-year DB when introduced: see the note in `ML4T_GAPS.md`. The holdout is only out-of-sample while the hand-written `Strategy.regimes` tags are **not edited because of it** (`holdout_integrity` caveat) — don't "fix" a tag from a matrix number without telling the user it spends the holdout. **Regime episodes (v5, ML4T gap 3).** A cell's weekly periods are not independent: they come in stays in the regime (`episodes`, from `stats.episode_ids(labels, EPISODE_MERGE_GAP_PERIODS)` over the FULL run's quadrant sequence — an idle week inside a stay does not split it). **Hysteresis:** two runs of the same quadrant separated by ≤ `EPISODE_MERGE_GAP_PERIODS` (4 rebalance periods ≈ one month) of other quadrants are one episode, because ADX wobbling across 20/25 otherwise cut 19 years of trending_bull into ~87 "episodes"; the interrupting blip stays its own short episode of its own quadrant. Cells report both `episodes` (merged, used for the statistics) and `episodes_raw` (one per flip). `mean_test(rets, episodes)` computes a cluster-robust (CR1) standard error by episode and the AR(1) one, keeps the **larger**, and uses df = min(AR(1) n_eff − 1, episodes − 1); **a single-episode cell is never significant** (p = 1). `n_effective` is the sample size the winning SE implies, and the cell's **Wilson interval is computed on it** (wins and n both scaled by n_eff/n — rate unchanged, interval honest). Cells carry `episodes`; the Strategy Lab shows "k episodes · n_eff". `evidence_regimes` carries only `confirmed` and `untagged-edge` cells forward: it answers "what has the data shown", not "what do we still believe".
- `GET /api/scorecard` — `{scorecard, execution_quality}`. Only a **trade_plan-mode** matrix yields a per-trade expectancy; a rotation-mode matrix returns no `expected_r` rather than converting a period return into a pseudo-R.
- `execution_quality` splits into `ranked[]` (computable, sorted by `r_cost` descending) and `unavailable[]` (each with `reason` + `needs`). **UI contract: an unavailable metric must never render as `0` or as a dash.** "Not measurable yet" and "measured, found nothing" have to be visually distinct — see `static/scorecard.html`. A missing field is not a clean bill of health.

Safety invariant for the regime override: a stale, empty or malformed matrix falls back to the hand tags and **can never return an empty strategy set**. Pinned by `test_edge.py`.

### Trade Plans (`services/trade_plan.py`)
`build_trade_plan(...)` produces an ATR-based entry zone, a stop (`entry − atr_mult×ATR`), a fixed-fractional position size from account size + risk %, and an R-multiple target. The returned plan also carries `initial_stop` (same value as `stop`) — the value that must be persisted to `PortfolioPosition.initial_stop` at entry, since it is the R denominator and must never be rewritten when the live stop is trailed up.

Optional `edge_multiplier` (default `1.0`) scales the risk budget (`risk_dollars = account_size × risk_pct/100 × edge_multiplier`) so a setup with a tested edge can be sized up and a marginal one down. It is clamped to **[0.5, 1.5]** (`clamp_edge_multiplier`, `EDGE_MULTIPLIER_MIN/MAX`) so a bad edge estimate cannot blow up sizing; non-numeric/NaN falls back to 1.0. The default reproduces the un-weighted sizing exactly (pinned by a test).

Optional `regime_multiplier` (default `None` = off) is the regime-sizing factor from `services/regime_risk.py`, clamped to **[0.5, 1.0]** (`clamp_regime_multiplier`, `REGIME_MULTIPLIER_MIN/MAX` — it can only shrink risk) and multiplied onto the clamped edge multiplier, so the combined risk scale is bounded to **[0.25, 1.5]** of the base budget. When passed, the plan also carries `regime_multiplier` and `risk_dollars_before_regime`; when `None` the plan dict is exactly what it was before (no extra keys) — pinned by `test_regime_multiplier_off_reproduces_sizing_byte_for_byte`.

Optional `evidence_multiplier` (default `None` = off) is the justified-Kelly de-rating from `services/edge_matrix.kelly_multiplier` — t^2/(t^2+1) of the current quadrant's evidence cell — clamped to **[0, 1.0]** (`clamp_evidence_multiplier`). Unlike `edge_multiplier` it may take a plan to zero (measured-negative evidence means no justified risk), and it applies on top of both other multipliers. When passed, the plan carries `evidence_multiplier` and `risk_dollars_before_evidence`; when `None` the plan is exactly what it was before.

### Portfolio Risk (`services/portfolio_risk.py`)
Portfolio-level risk, all pure functions (no DB, no network — covered by `test_portfolio_risk.py`):
- `correlation_matrix(histories, window=90)` — Pearson on **DAILY RETURNS, never price levels**. This matters: two *independent* rising random walks measure −0.07 on returns but **0.77 on levels**, so a levels-based matrix would call every uptrending pair the same trade. Series are aligned by **DATE, not list index** — tickers have different listing dates, and zipping raw lists silently misaligns them. A pair with fewer than `MIN_OVERLAP` (30) shared observations returns `None`, not a number.
- `open_risk(positions, quotes)` — `shares × (price − stop)` floored at 0 (a stop above price is a free roll). A position with **no stop has unbounded risk**: it is never counted as zero, it is reported via `positions_without_stop` / `unstopped_warning`.
- `concentration(...)` — sector weights of market value plus MV-weighted beta, threshold-flagged, with `beta_coverage_pct` so a book of beta-less quotes is not silently reported as beta 1.
- `portfolio_heat(...)` — open R vs budget, slots vs `max_positions`.
- `assess_new_position(...)` — the pre-trade check behind the Plan-a-Trade screen. Returns `{level: "block"|"warn"|"info", code, message}` warnings plus the projected before → after state. Thresholds: correlation 0.70 warn / 0.85 block, sector weight 30% warn / 40% block, open R ≥80% of budget warn / over budget block, book at `max_positions` blocks, **earnings within 7 calendar days warns** (`earnings_proximity` — never blocks; unknown earnings dates stay silent).
- **Risk budget:** `max_open_r` is the user's CHOSEN ceiling when `User.max_open_r` is set, and otherwise falls back to the derived `max_positions × risk_pct` (`implied_max_open_r` — every slot at full risk). `services/portfolio_risk.py::resolve_max_open_r(user) -> (budget, basis)` decides which (duck-typed on `user`, so the module stays DB-free; `api/settings.py` re-exports it), and `api/portfolio.py::_with_basis()` stamps the resulting `budget_basis` over the derived note this pure module emits, so **a derived number is never presented as a deliberate decision**. The rest of `services/portfolio_risk.py` always emits the derived note; the real value is passed in.

### Account Circuit Breaker (`services/circuit_breaker.py`, ML4T gap 7)
Every other check is per trade; this one watches the **account**. It never places or cancels anything — it changes what the app recommends and refuses live BUYs.
- **Equity** (the app does not track cash): `account_size + Σ journal pnl + Σ open shares × (last cached price − avg_cost)`. Prices come from `StockCache` only — **never a network fetch** — so it is safe inside `build_today` and the scheduler. A position with no cached price adds 0 unrealized and is listed in `metrics.unpriced_positions`. Changing `account_size` is treated as a deposit/withdrawal: `rebase_snapshots()` shifts every stored snapshot by (current account size − the snapshot's own `account_size`) before the peak/daily-loss math, so a Settings edit can never trip (or clear) the breaker — pinned by `test_breaker_treats_an_account_size_change_as_a_deposit_not_a_drawdown`.
- **Snapshots** — `EquitySnapshot`, unique per (user, US-Eastern session date; weekends → Friday). `main.py::_scheduled_equity_snapshot_job` writes a `close` row at **16:20 ET Mon–Fri** (in a thread, cached prices = the 15:45 refresh); `current_state(record=True)` (Playbook load, `GET /api/risk/breaker`) writes an `intraday` row. **A `close` row is never overwritten by `intraday`.** When evaluating, today's row is superseded by the live equity; the peak is the max over `SNAPSHOT_LOOKBACK_DAYS` (~3 y) plus the live value.
- **Levels** (most severe wins; thresholds are `User.breaker_*`, NULL = `DEFAULT_THRESHOLDS`): `warn` — daily loss ≥ 2 % (informational); `reduce` — drawdown from peak ≥ 8 % **or** ≥ 5 consecutive losing closed trades (scratches skipped, a win ends it) → new plans sized at `REDUCE_RISK_MULTIPLIER` (0.5); `halt` — drawdown ≥ 12 % → **no new entries**.
- **Halt latch** (`BreakerState`) — a halt persists until the drawdown recovers **below the reduce threshold** (auto re-arm), or the user acknowledges it (`acknowledge()` → `ack_at`/`ack_by`/`ack_drawdown_pct`). Acknowledging resumes at **reduce, never full size**, and re-halts if the drawdown deepens `REHALT_STEP_PCT` (3) points past the acknowledged level (the ack is then spent).
- **Where it bites:** `build_today` sizes setups with `risk_pct × plan_risk_multiplier()` (0.5 at reduce **and** halt, so plans stay visible) and reports `settings_used.plan_risk_pct` + a top-level `circuit_breaker`; `weekly_plan._buy_orders` reads `today["circuit_breaker"]` — HALT un-ticks every buy with a skip reason, REDUCE adds a `why` line; `POST /api/portfolio/assess` adds a `block` warning at halt (disables Plan-a-Trade's commit) and a `warn` at reduce, and sizes the plan down. **`POST /api/portfolio` itself is not gated** — a trade made elsewhere can always be recorded. `broker_service._validate(..., db, user)` → `gate_orders()`: at halt **live BUY rows are errors**, paper BUYs get a "would be refused live" warning; **sell rows are never touched** (cutting risk is always allowed). `totals.circuit_breaker` carries the level.
- **Failure mode:** `current_state()` never raises; on any error it returns level `unknown` (multiplier 1.0, blocks nothing) with the error shown — a broken safety layer must be visible, not silently freeze trading.
- **UI:** `common.js::breakerBannerHtml(cb)` (+ `acknowledgeBreaker()`, `.cb-*` styles in `common.css`) renders a loud banner on the Playbook, Weekly Plan and Trade pages whenever the level isn't `ok`, with the acknowledge button at halt. The Playbook's Settings modal edits the four thresholds (blank = default).
- Pinned by `test_portfolio_risk.py` (pure logic: escalation, streak, latch/re-arm, ack/re-halt, gating), `test_weekly_plan.py` (halt un-ticks buys, sells unaffected) and `test_broker.py` (live buy refused / sell allowed / paper flagged, snapshot upsert, never-raises).

### Today Dashboard (`services/today.py`)
Builds the `/api/today` payload (regime light, position health, top setups with trade plans, checklist, capacity). Exposes the shared `position_flags()` helper, also reused by `build_decision_cockpit`. Per-user in-memory cache (15-min TTL), invalidated by the scheduler.

`position_flags()` reads `quote["ann_ret_1m"]` (the 21-bar annualized return) for its "weak 1M annualized return" flag — **not** `ann_ret`, which is now the full-history annualized figure that Sharpe/Sortino/Calmar are built from.

### Weekly Plan (`services/weekly_plan.py`)
`build_weekly_plan(db, user)` turns the Playbook payload into decisions:
- **Position reviews** (`_review_position`) — `stop_hit` → recommended full **sell**; `target_hit` → recommended **trim** (half); `trend_break` → optional sell; held past the user's own `time_stop_days` with < 0.5R → recommended sell (past only the *strategy's* `horizon_days` → optional); otherwise **raise_stop** when the ATR trail is above the current stop, **watch** near the stop, or **hold**. Sell limits are the last price − 1% (`SELL_LIMIT_CUSHION`).
- **Buys** (`_buy_orders`) — a circuit-breaker HALT (`today["circuit_breaker"]`) un-ticks every buy first; otherwise setups walked in Playbook order through `portfolio_risk.assess_new_position` against a **hypothetical book** that already contains every buy picked before it (and excludes recommended full sells). So the second of two highly-correlated names, a sector pile-up, or a blown open-R budget is blocked even though each would pass alone. Also not pre-selected: `forming` setups, strategies the cached edge matrix marks `mis-tagged` in this regime, and anything past `MAX_NEW_BUYS_PER_WEEK` (4). Buy limit = top of the ATR entry zone (no chasing).
- **Order contract** (consumed by the Trade page): `{id: "buy:T"|"sell:T"|"trim:T", kind, side, ticker, shares:int, limit_price, est_value, recommended, skip_reason, headline, why[], strategy, strategy_name, plan:{stop, target, strategy, strategy_name, planned_entry, planned_entry_high, thesis, invalidation, time_stop_days}}`; buys also carry `trade_plan`, `risk_warnings[]`, `evidence_verdict`, `state`. The `plan` block is what gets persisted to `PortfolioPosition` on fill.
- The edge matrix is read from **cache only**, never built (same rule as the Playbook).

`/api/today` setups now also carry `rank` / `pool_size` ("ranked #2 of 31 that passed the rules"), the strategy's `metrics`, and `price`; the payload has a top-level `selection` block (scanned count, per-strategy pass counts, the cut-offs, and a prose `method`). `regime.above_200ma` is now included.

**Sector concentration is measured against max(book, account_size)** in `assess_new_position`. It used to be the invested book alone, so the first trade into an empty book was "100% of the book" and **blocked**, and a second name in a new sector (~50%) blocked too — a new or small account could never open a position through Plan-a-Trade. Pinned by `test_first_position_in_empty_book_is_not_a_sector_block`.

### Trade / Robinhood (`services/broker_service.py`, `services/brokers/robinhood_mcp.py`, `api/broker.py`)
Live trading goes through **Robinhood's official Agentic Trading MCP server** (`https://agent.robinhood.com/mcp/trading`), not the private app API and not `robin_stocks` (global session, `input()` prompts, unbounded polling, pickled tokens — unusable in a multi-user server). Verified 2026-09-24 by probing: unauthenticated → 401 with `resource_metadata`; the AS metadata at `/.well-known/oauth-authorization-server/mcp/trading` gives authorize `https://robinhood.com/oauth`, token `https://api.robinhood.com/oauth2/token/`, **RFC 7591 dynamic registration**, public client (`none`), PKCE S256, scope `internal`. The app is the MCP client:
- `POST /api/broker/connect` discovers metadata, registers a client once per redirect URI, stores a PKCE verifier + single-use `state` (10 min, user-bound) and returns `authorize_url`. `GET /api/broker/oauth/callback` takes **no bearer token** — `state` is the auth. Redirect URI = `PUBLIC_URL` (config / add-on option `public_url`) or the request origin via `X-Forwarded-*`. Tokens are Fernet-encrypted (`services/secrets_box.py`; key from `BROKER_ENCRYPTION_KEY` or `broker.key` next to the DB — **losing it means reconnecting**, not data loss).
- Tool names/schemas are **not public**: the client calls `tools/list` and `map_arguments()` maps our order fields onto each tool's `inputSchema` (synonyms, enum aliases, coercion). An unmappable **required** property fails the order with the schema in the error — never a silent guess. `GET /api/broker/tools` exposes what was discovered.
- **Safety invariants** (pinned in `test_broker.py`): paper mode makes no network call and never touches the portfolio; live mode needs a connected account + `confirm` to switch **and** `confirm:true` per submit; `review_equity_order` runs before every `place_equity_order` and a failed review places nothing; limit orders, whole shares, ≤20 per batch, limit within ±15% of the cached quote; a fill is applied to the portfolio exactly once (`applied_to_portfolio`), full sells journal through `services/journal.py::journal_close()` (the close endpoint's body, shared; `api/portfolio.py` re-exports it and `compute_r_multiple`). **`services/` never imports from `api/`** — `test_fixes.py` pins this. No response ever carries a token. Paper buying power (Settings account size − holdings cost) only **warns**; live buying power blocks.
- **Holdings panel** — `GET /api/broker/holdings` compares the Agentic account's positions with the SwingTrader portfolio per ticker (`match` / `shares_differ` / `robinhood_only` / `swingtrader_only`; `BRK.B` and `BRK-B` are the same key). It is **read-only and allowed in paper mode** (reading sends no order). `POST /api/broker/holdings/import {tickers}` is the only write: it **re-reads Robinhood server-side** (never trusts share counts from the request), adds only `robinhood_only` tickers that have an average cost, and **never edits an existing position** — a `shares_differ` row is shown, not fixed. Imported rows get no stop/plan, so the Playbook flags them as unstopped. `swingtrader_only` is expected for holdings kept at another broker (e.g. the Fidelity import). The positions call is always scoped to the resolved **Agentic** account number, including on the very first call (it used to go out unscoped then).
- **Only mock-tested.** Discovery/registration (incl. whether Robinhood accepts our redirect host), the OAuth round trip, every MCP tool call and the result parsing (order id/state/fill field names are best guesses) have never run against the real service. Also unverified: whether the place tool exposes an idempotency field at all (and honours it), and whether any order tool can list orders so `sync` can reconcile an `unknown` order. Robinhood may hold an order for in-app approval (`pending_approval`, text shown verbatim). When there's no order-status tool, `POST /orders/{id}/resolve` lets the user mark fills by hand.
- **Live-order robustness (ML4T gap 8)** — all in `services/broker_service.py`, pinned by `test_broker.py`:
  - *Idempotency.* `place()` writes every live `BrokerOrder` row **before** any network call, status `sending`, with a `client_order_id` (UUID4) and a `dedupe_key` (`user|side|ticker|qty|limit|plan_item_id`). The UUID goes to the **place** tool only, through `robinhood_mcp.map_arguments`' `client_order_id` synonyms (`ref_id` — what Robinhood's own order API calls its idempotency key — `client_order_id`, `idempotency_key`, …); if the discovered schema has no such field it is simply not sent. `robinhood_mcp.OutcomeUnknown` (a `BrokerError` subclass) is raised for read/write timeouts, broken connections after connect, gateway 5xx and unreadable replies — i.e. "the request may have been acted on"; connect errors/connect timeouts stay plain `BrokerError` ("not sent"). An `OutcomeUnknown` on the place call leaves the row `unknown`; a crash mid-batch leaves the in-flight row `unknown` and the untried rows `failed` ("Not sent"). `UNRESOLVED = {sending, unknown}` is non-terminal. `duplicate_blocks()` (preview and place, live only) refuses an order when the same user+ticker+side has an unresolved order, any still-open order, or an identical `dedupe_key` order **filled today** (UTC date); failed/rejected/cancelled/expired never block. `cancel()` refuses an unresolved order that has no broker id (it may exist — cancel in the app, then Mark cancelled). `sync()` tries to reconcile unresolved orders by client id (`_reconcile_by_client_id`) — only possible when the order tool can **list** orders without a required order id; "not found" is not proof of absence (lists may page), so it stays unresolved with a note. `resolve_manually` settles any non-terminal order.
  - *Holdings gate.* In live mode `_context()` runs `compare_holdings()` against the Robinhood snapshot. `validate_orders(..., holdings=, holdings_unknown=)`: a **sell** of a `shares_differ`/`swingtrader_only` ticker is an **error** (`HOLDINGS_SELL_BLOCK`); **buys** while any ticker is `shares_differ`/`robinhood_only` (`HOLDINGS_BUY_ACK`), and **every** order when positions are unreadable, carry `needs_ack` items (`totals.needs_ack` / `totals.ack_items`). `place(..., acknowledge=False)` places **nothing** while `needs_ack` is set (returns `needs_ack: true`, no rows written); `POST /api/broker/orders` takes `acknowledge`. `swingtrader_only` deliberately does not require an ack for buys — holdings at another broker (the Fidelity import) are expected and only overstate risk. Paper mode: no comparison (it makes no Robinhood calls); a note says so.
  - *Quote freshness.* `QUOTE_SOURCE(tickers, db, refresh=False)` now returns `{T: {"price", "as_of"}}` (`as_of` = the quote's `last_updated_iso`); `_split_quotes` also accepts bare floats. `quote_staleness(as_of, now, market_open, last_close)` → reason or None: market open ⇒ ≤ `QUOTE_MAX_AGE_OPEN_S` (20 min); shut ⇒ at/after `market_data._last_market_close()`; no timestamp ⇒ stale. Live **preview** re-fetches stale quotes (`get_quote(force_refresh=True)`, ≤20 tickers) and notes it; live **place** never refreshes and errors on a stale quote ("press Preview to refresh"). The daily cache is last night's close during market hours, so in practice the preview is what refreshes prices. Paper: not enforced.
- Models: `BrokerAccount` (one per user; client_id, redirect_uri, encrypted tokens, mode, tools cache) and `BrokerOrder` (the order log, with the plan intent in `plan_json`, plus `client_order_id` / `dedupe_key`). New tables → `create_all`; the two `broker_orders` columns added for gap 8 go through `main.py::_ensure_columns`.

### Backtesting (`api/backtest.py`)
Walk-forward backtest takes a `strategy` param — one of the **actionable** strategy ids (`BACKTESTABLE_STRATEGIES`); non-actionable, watchlist-only strategies such as `bear_reversal_watch` are rejected by the query pattern and again defensively inside `run_walk_forward_backtest`, which returns an explanatory `notes` payload rather than a 500. `source` can be `universe` (the whole cached universe). `GET /api/backtest/strategies` lists all strategies with a `backtestable` flag. The backtest also accepts `period` (1Y/2Y/all), `start_date`, `end_date`, and `archive` params to bound the test window.

**Two simulation modes (`mode`, default `rotation`).**
- `rotation` — the original equal-weight top-N rotation with a turnover cost, marked to market only on rebalance dates. It is a **frozen regression surface**: `test_backtest.py` pins its output to a recorded digest that was diffed against the pre-change engine. Do not change it without re-recording that digest deliberately. (Re-recorded once, 2026-09-25, for the next-session fill convention — the per-period picks were verified identical on real data; only fill prices changed. The history is in the comment above `_ROTATION_BASELINE_DIGEST`.)
- `trade_plan` — simulates what the user actually does live: each entry is sized by `services/trade_plan.py::build_trade_plan` (fixed-fractional risk + max-position-value cap), the book is capped at `max_positions` slots (rejected signals counted in `signals_skipped_full_book`), cash is tracked explicitly and **earns nothing**, and **exits are evaluated bar-by-bar between rebalances** by `services/exits.py`. Accepts `account_size` / `risk_pct` / `max_positions` / `atr_stop_mult` / `r_multiple` / `exit_rules` overrides, each falling back to the user's saved settings then to the same defaults `services/today.py::build_today` uses (10000, 1%, 8, 2.5, 2.0). Adds a `trade_log` (per-trade entry/exit, R-multiple, exit reason, bars held) and the metrics `avg_r`, `expectancy_r`, `win_rate_trades`, `trades_taken`, `signals_skipped_full_book`, `avg_bars_held`.

This distinction is the point: **`rotation` measures a different system than the one you trade**, so its CAGR never predicted live results. `trade_plan` is the mode to trust for sizing and strategy-selection decisions.

**Trades fill in the session AFTER the decision (ML4T 3e §16.2 — same-bar execution "fuses past and future").** Decisions read a bar's close; nothing trades at that close. trade_plan entries are day limit orders at `plan["entry_zone"][1]` (the top of the ATR zone — the same limit the Weekly Plan tells you to place) for the next session: `next_day_limit_fill()` fills at `min(open, limit)`, and returns no fill on a gap above the limit (`entries_missed_gap`) or a fill at/below the planned stop (`entries_missed_through_stop`); orders from the last decision date never fill (`entries_missed_no_session`). If the fill session trades through the stop, the position is stopped out that day with no same-day target credit. Time-stop and regime exits (`DEFER_TO_NEXT_OPEN`) are decided at a close and sell at the next open (`OpenPosition.pending_exit`); stops, targets and partials remain resting intrabar orders. Rotation buys and sells at the open of the session after each decision (`_next_open`), SPY benchmark likewise; the final period is marked at its close. The SPY regime gate is a decision and still reads the close. Every run carries a `fill_convention` caveat (plus `entries_missed` when orders went unfilled). Measured on the real DB when introduced: momentum trade_plan CAGR 13.6→9.5 %, breakout rotation 2.2→0.1 %, pullback slightly up — i.e. the old same-close fills flattered the breakout/momentum family most.

**No look-ahead is the cardinal rule.** Entries evaluate `strategy.candidate(bars, idx)` (which reads only `bars[:idx+1]`) and fill in the next session (above); exit rules are handed one enriched bar at a time and never the series. `test_backtest.py` asserts that truncating the series immediately after a decision bar does not change the decision made at that bar. Never relax this.

**Data coverage is reported, never hidden.** Every walk-forward response (including the "not enough data" early return) carries `data_quality` from `services/backtest.py::data_coverage()`: cache and test windows (`test_years`), `dropped` tickers (fewer than `warmup` bars — a broken cache looks exactly like this), `missing_bars` / `missing_on_rebalance_dates` (days SPY traded but a ticker has no bar *inside its own span*; nothing is filled in, the ticker is just skipped for entry that period), and `ends_early` tickers. `data_quality_caveats()` turns these into structured caveats (`history_window`, `tickers_dropped`, `missing_bars`, `history_ends_early`) that the Strategy Lab renders with the rest. The window matters: with a 5-year cache and ~220–265 warm-up bars, tests start mid/late 2022 — after most of the 2022 bear market — so bear-regime cells are thin by construction.

**Selection bias — trial log + Deflated Sharpe (ML4T gap 2b).** Every run carries `sharpe_inference` (`services/backtest.py::sharpe_inference`: per-period and annualized Sharpe, a skew/kurtosis-aware 95% CI, `psr_vs_zero`) — a top-level key, deliberately **outside `metrics`** so the frozen rotation digest is untouched. `GET /api/backtest/walk-forward` then calls `services/trial_log.py::annotate()`, which upserts the run into `backtest_runs` (`BacktestRun`, unique per user × strategy × md5 of the parameters — an identical re-run bumps `runs`, a different window or setting is a new trial) and attaches `selection_bias` (`trials`, `luck_hurdle_sharpe_annual` = expected max Sharpe of that many skill-less trials, `deflated_sharpe`, `label` likely_real ≥ 0.95 / inconclusive / likely_luck < 0.50) plus a `selection_bias` caveat unless likely_real. `annotate` never raises into the request. `GET /api/backtest/trials` lists them; **there is intentionally no delete** — hiding tries defeats the correction. Edge-matrix builds are not trials (fixed method).

**Same-universe baseline and cost sensitivity (ML4T gaps 5 and 6).** Every run (both modes) carries four NEW top-level keys — never folded into `metrics`, so the frozen rotation digest is untouched:
- `baseline` / `baseline_metrics` / `baseline_comparison` — an **equal-weight portfolio of every name the strategy could have picked** on each rebalance date: a bar ON the date, `idx >= strategy.min_bars - 1`, inside `applies_to()`, and a next session to buy at. Always invested (no SPY gate — timing is part of what the strategy is credited for), rebalanced on the strategy's schedule, **next-open → next-open** like the strategy. Cost: `cost_bps` per side on the names entering or leaving the eligible set, as a fraction of max(names now, names before) — the same formula `turnover_cost()` applies to the strategy; the drift trades that restore equal weight are NOT charged, which flatters the baseline slightly (errs against the strategy). It is accumulated **inside the existing one-ticker-at-a-time scan** as per-date sums/counts (`base_sum`/`base_n`/`base_moves`), so it costs no extra load. `baseline_comparison` has `cagr_excess`, `total_return_excess`, `sharpe_excess`, `beats_baseline`, `avg_names`, `min_names`; a high-severity `baseline_beats_strategy` caveat fires when the strategy loses to it. The equity chart draws it as a third line and a stat card shows "vs Equal-Weight Universe".
- `cost_analysis` (`services/backtest.py::cost_analysis`, pure) — gross vs net CAGR, cost drag, total cost paid as % of starting equity, one-way turnover (per rebalance and annualized), **break-even cost** vs cash (CAGR = 0) and vs the baseline (strategy CAGR = baseline CAGR at the same cost), found by bisection (`solve_breakeven`, up to 1000 bps), and a sweep at `COST_SWEEP_BPS` (0/5/10/25/50) plus the run's own cost. Derived from ONE run, never a re-run. **Rotation is exact** — `rot_gross`/`rot_turnover` are recorded per period and `compound_net()` re-compounds them (pinned: the sweep's 25 bps row equals a real 25 bps run). **trade_plan is first-order**: costs are charged per side on every fill in dollars; `tp_notional` (value traded that hit cash) shifts the final equity by notional × Δcost with position sizes held at the run's values (exact at the run's own cost). Its `per_trade` block reports avg R gross/net (`r_multiple` in the trade log is GROSS of costs) and the per-side cost at which the average trade breaks even. A medium `cost_fragile` caveat fires when break-even is under twice the assumed cost.

**Sample-size honesty.** Every `regime_breakdown` row carries a Wilson 95% interval (`win_rate_ci_low`/`win_rate_ci_high`) and a `confidence` label from the module constants `MIN_PERIODS_LOW_CONFIDENCE` (30) / `MIN_PERIODS_HIGH_CONFIDENCE` (100). Every response carries a structured top-level `caveats` list (`{id, severity, title, detail}`) covering survivorship bias (the universe is *today's* S&P 500 constituents, which inflates every result), which mode produced the result, and — in rotation mode — that stops/targets are not simulated. These are structured for the UI to render, not prose buried in `notes`.

**Cost & risk-free conventions.** Turnover cost is charged via `services/backtest.py::turnover_cost()`: `symmetric_difference` counts both sells and buys, so the round-trip charge is `(len(sym_diff) / top_n) * cost`, **uncapped** — a full rotation costs `2 × cost`, twice a 50% rotation. (It was previously clipped at `1.0 × cost`, which charged a complete rotation the same as a half one.) Sharpe and Sortino in `_metrics` subtract the module constant `RISK_FREE_RATE = 0.05`, de-annualized to the rebalance period as `(1 + rf)**(1/ppy) - 1`. **This must stay in sync with the same 5% rate in `services/indicators.py::compute_performance_metrics`**, or cross-page Sharpe comparisons become meaningless.

**Data depth vs test window — the database keeps 20 years, a Strategy Lab run tests at most 5.** `run_walk_forward_backtest(..., history="5y"|"20y", progress=None, max_window_years=MAX_WINDOW_YEARS)`. `history` is which DATA the run may draw on: `5y` = the StockCache only; `20y` = `services/long_history.py` per ticker (archive + cache, rebased), falling back to the cache for any ticker without an archive. The TEST WINDOW is capped at `MAX_WINDOW_YEARS` (5): with a `start_date` the window is start → start + min(period, 5y) (an explicit `end_date` cannot exceed it); without one it is the most recent 5 years. `GET /api/backtest/walk-forward` always passes `history="20y"`, so a user picks *which* 5 years by start date (e.g. 2007-01-01 to test through 2008) and the run still answers in the request: `_BarLoader.trim_before` loads each ticker only from `warmup + _PRE_WINDOW_EXTRA_BARS` (400) bars before the window — pinned by a test to give results identical to loading everything. Period presets are `1Y`/`2Y`/`5Y`/`all` (= 5 years). **The edge matrix passes `max_window_years=None`** — it measures every regime across all 20 years and runs in the job worker. The window cap is the user's decision (2026-09-24): do not lift it for interactive runs without asking; an uncapped 20-year run is minutes of CPU and would have to move to the worker.

**The engine scans one ticker at a time.** 20 years × ~540 tickers as Python dicts is ~1.25 GB (460 B/bar measured) — too much for the HA host (8 GB shared with Whisper, Omada, HA). So the run first loads each ticker alone, computes `strategy.candidate()` for every rebalance date (it only reads that ticker's `bars[:idx+1]`, so this is exactly equivalent), keeps only the top `k_keep` per date via `_keep_top()` (stable sort — identical tie order), then simulates; only tickers actually bought are reloaded, through a 24-entry LRU (`_BarLoader`). Verified identical to the previous all-in-memory engine for every actionable strategy in both modes on real data, and the frozen rotation digest still matches. Date lookups (`_value_on_or_before` etc.) are `bisect`-based (the old linear scan was ~25% of a 5-year run).

**Real VIX in regime tagging.** When the archive has ^VIX for a date, the crisis flag is `VIX >= regime.VIX_CRISIS` (25, the live rule); otherwise the 20-day realized-volatility proxy (≥ 22) as before. No archive → identical to before.

**Arbitrary-era backtests (`archive=true`)** route through `services/history_archive.py` / the `history_archive` table instead of the rolling StockCache: it fetches the requested `start_date`→`end_date` span (plus a ~480-day warmup buffer) from yfinance once, stores the widest range per ticker, and reuses it. Best with Watchlist/Portfolio sources (Full Universe = many on-demand fetches). Requires both dates.

### Database / Migrations
- New `ClosedTrade` model (`closed_trades` table) backs the trade journal — records realized `pnl`, `pnl_pct`, and `r_multiple` (when a stop was set).
- `User` gained trading-settings columns: `account_size`, `risk_pct`, `max_positions`, `atr_stop_mult`, `r_multiple`.
- `User.litellm_api_key` (nullable) gives each user their own LiteLLM virtual key so AI token usage is separate. **Stored Fernet-encrypted** via `User.set_litellm_key()` / `get_litellm_key()` (`services/secrets_box`, same protection as broker tokens); pre-encryption plaintext rows still decrypt transparently. The AI path (`api/ai.py` `llm_headers`/`call_chat_model`, `services/ai_service.py` `LiteLLMAIService`/`ai_service` dependency, `services/report_service.py` `_call_llm`/`generate_daily_report`) takes an optional `api_key` and falls back to the global config key when a user has none. The auth API never returns the raw key — only a `has_litellm_key` boolean. The 05:30 scheduler now generates a report for every user with their own key.
- `PortfolioPosition` gained `stop_loss`, `target`, `entry_date`, `strategy`.
- `PortfolioPosition` and `ClosedTrade` both gained the trade plan's INTENT, previously packed into `notes` as `THESIS:` / `INVALIDATION:` / `TIME STOP:` / `PLAN: entry <x>` prefixed lines: `planned_entry`, `planned_entry_high`, `thesis`, `invalidation`, `time_stop_days` (all nullable). `planned_entry`/`planned_entry_high` are **write-once** like `initial_stop` — they are the reference the fill is judged against by `services/scorecard.py`'s `entry_chasing` metric, so an edit must never rewrite them. `services/trade_plan.py::parse_plan_notes()` is the one decoder of the legacy prefixed-notes shape, and `main.py::backfill_plan_fields_from_notes()` runs it once inside `ensure_schema_migrations()`: it fills only NULL columns, **never touches `notes`** (the only free-form copy of a trade's reasoning), and is therefore idempotent.
- `User.max_open_r` (Float, nullable) — the CHOSEN open-R ceiling. NULL is meaningful and is deliberately **not** repaired to a default: it means "not chosen", and consumers fall back to the derived `max_positions × risk_pct`.
- `User.breaker_daily_loss_pct` / `breaker_drawdown_reduce_pct` / `breaker_drawdown_halt_pct` / `breaker_loss_streak` (all nullable, NULL = default) and the new `equity_snapshots` / `breaker_state` tables — see "Account Circuit Breaker".
- `User.use_evidence_regimes` (Boolean, default False) — per-user opt-in for the edge-matrix regime override on the Playbook. See "Market Regime".
- `User.regime_sizing` (Boolean, default False, `_ensure_columns`) — per-user opt-in to scale new-position risk by the continuous regime multiplier (0.5–1.0). Ships OFF because it changes real position sizes; toggled in the Playbook's Trading Settings modal. See "Market Regime".
- `PortfolioPosition` and `ClosedTrade` both gained `initial_stop` (nullable) — the stop the position was **opened** with. It is written once (on creation, or the first time a stop is supplied) and never overwritten, so trailing a stop up cannot inflate the recorded R. `services/journal.py::compute_r_multiple(avg_cost, exit_price, initial_stop, stop_loss)` (re-exported by `api/portfolio.py`) is the single source of that math and falls back to `stop_loss` for legacy rows where `initial_stop` is NULL.
- Closing a position (`POST /api/portfolio/{ticker}/close`) archives it to the journal and deletes it; `DELETE /api/portfolio/{ticker}` remains a non-journaled hard delete for correcting mistaken entries.
- Lightweight SQLite `ALTER` migrations are handled by `ensure_schema_migrations()` in `main.py` (renamed from `ensure_cache_columns`, now with a generic `_ensure_columns` helper).

### Frontend
Vanilla JS + Fetch API in `static/` — no build step. Files are served directly by FastAPI as static assets. Edit `.html` files directly; changes are live when using Docker volume mount (`./static:/app/static`).

### Ticker Symbols — Universal Rule
**Every ticker symbol displayed anywhere in the UI must be clickable and open a full detail view.** This is a hard requirement across all pages and all contexts (tables, charts, legends, correlation matrices, etc.).

- **`index.html` (screener):** Clicking a screener row opens the `StockDetail` React component (panel slide-in). Tickers in Portfolio/Watchlist panels call `handleSelectByTicker(ticker)`. Never render a bare ticker string in a table row without an `onClick` handler.
- **`charts.html`:** All ticker symbols call `openTickerDetail(ticker)` — a vanilla JS modal that fetches `/api/stocks/{ticker}` (quote) + `/api/stocks/{ticker}/history` (OHLCV + indicators) and renders a tabbed detail view (Chart, Metrics, Signals). The modal HTML lives at `#tdModal`, and `closeTickerModal()` tears it down.
- **New pages:** Must implement an equivalent detail trigger — either reuse the `openTickerDetail()` function from `charts.html` or the React `StockDetail` component from `index.html`.
- **Styling:** Use CSS class `.ticker-link` (`color:#f0a500`, `cursor:pointer`, `font-family:JetBrains Mono`) on `<span onclick="openTickerDetail(...)">` elements in vanilla-JS pages. Never use bare `<a href="/?ticker=...">` navigation for tickers — that loses page context.

### Chart / ETF Data Caching (`services/chart_service.py`)
The in-memory cache `_cache` uses `_cache_get(key)` which returns `None` on miss. Always use **truthy** checks (`if cached:`) — not `if cached is not None` — for list-typed caches (VIX, sectors, ETF groups). An empty `[]` from a failed previous fetch will otherwise block re-fetches until the 6-hour TTL expires. Macro data uses a dict so `if cached is not None` is acceptable there.

Sector ETF data (`get_sector_data`) uses individual `yf.Ticker().history()` calls via a `ThreadPoolExecutor`, not `yf.download()`. The bulk `yf.download()` approach was removed due to breaking changes in newer yfinance versions where MultiIndex column access patterns changed.

### ML4T Gap Tracker
`ML4T_GAPS.md` tracks the ten design gaps found against *Machine Learning for Trading* (3e). They are worked one at a time, in order, only when the user asks; update the status table there whenever one is started or shipped.

## Configuration

Copy `.env.example` to `.env`. `Settings` sets `extra = "ignore"`, so unknown keys left in a local `.env` — or in Home Assistant's **stored** add-on options after a setting is retired from `config.json` — are skipped instead of raising a pydantic `ValidationError` at import time, which previously prevented the app from starting at all. (HA keeps stored options that are no longer in the schema; they are inert, but they do linger in the add-on's config and are worth clearing.) Key variables:

| Variable | Default | Notes |
|---|---|---|
| `SECRET_KEY` | weak default | Change this — used for JWT signing |
| `ADMIN_USER` / `ADMIN_PASS` | `admin` / `changeme` | Synced to the configured admin account on startup |
| `AI_PROVIDER` | `litellm` | `litellm` \| `none` (mock). `anthropic`/`openai` are not implemented and raise |
| `AI_API_KEY` | — | Required when provider is `anthropic` or `openai` |
| `AI_MODEL` | `tooling_high` | LiteLLM tier alias — see aiProxy's `CLAUDE.md` Tier Aliases |
| `FRED_API_KEY` | — | Optional; enables macro chart data |
| `LITELLM_URL` | `http://192.168.0.21:4000` | LiteLLM proxy base URL |
| `REPORT_MODEL` | `tooling_high` | LiteLLM tier alias for daily report generation |
| `PUBLIC_URL` | *(empty)* | Public origin for the Robinhood OAuth redirect (`public_url` add-on option). Blank = derived from the request |
| `BROKER_ENCRYPTION_KEY` | *(empty)* | Fernet key for stored broker tokens (`broker_encryption_key` add-on option); blank = `broker.key` next to the DB |
| `TIINGO_API_KEY` | *(empty)* | Optional free Tiingo key (`tiingo_api_key` add-on option) — fallback source for the 20-year backfill when Yahoo's download is empty/truncated/holed |

For HAOS, config goes through the add-on UI (mapped to `/data/options.json`).

**Playbook AI Guide (`services/guide_service.py`).** `generate_guide()` builds context from `build_today()` (regime, positions, top-10 setups with plans, strategy evidence verdicts, capacity, circuit breaker) via `guide_context()` and narrates it with `GUIDE_SYSTEM_PROMPT` through `call_chat_model` (per-request model override, per-user LiteLLM key), validates with `safe_validate_text` like every other AI output, and **appends a `GuideCache` row**. `POST /api/ai/guide` generates on demand; `GET /api/ai/guide` returns the newest cached row (nulls, never a 404, when none exists) — the Playbook auto-loads it at zero cost. The **05:45 weekday `daily_guide` scheduler job** refreshes it for every user through the job worker (`job_worker._daily_guide`, kind `daily_guide`) — the LLM call never runs on the web event loop (the 2026-09-24 watchdog lesson). today.html renders through marked+DOMPurify with the claim-check panel; the model dropdown reads `/api/ai/models` and persists to `localStorage.st_guide_model`.

`classify_regime()` also returns `days_in_state` — trading days the current ADX trend-strength label (trending/transition/choppy) has held — surfaced on the Playbook band as "Day N of X regime".

**Model dropdowns (Report page + Playbook guide) are per-user and alias-only.** `GET /api/ai/models` calls LiteLLM `/v1/models` with the user's own virtual key (global key if none) — LiteLLM scopes that list to what the key may use, so **restricting a user's key to specific models in LiteLLM is how you assign models; the dropdown follows automatically**. An unrestricted key returns the whole catalog, so `services/ai_service.py::select_tier_aliases()` keeps only text-capable tier aliases (`tooling`, `tooling_local`, `coding`, `knowledge(_local)` × `high/med/low`; never `vision_*`/`embedding`) in family→tier order, and reports `hidden_count`. If a key offers no aliases at all the raw list is shown (`aliases_only: false`) rather than an empty dropdown. The response also carries `default` (REPORT_MODEL, then AI_MODEL, if offered) and `key_source` (`user`|`global`).

## Runs On Home Assistant — Test and Debug There

**Production AND testing both happen on Home Assistant.** SwingTrader runs as a Home Assistant
OS add-on (a Docker container HA builds locally from `Dockerfile`, `build: true`). There is no
separate staging environment: the local test suites prove the logic, but a change is only
*verified* once it is running in the add-on. "Push for testing" means: bump the version,
push to `rustytek/bloomSwingTrade`, let HA update the add-on, then check it there.

**Claude can reach Home Assistant directly through the Home Assistant MCP connection**
(`mcp__claude_ai_Home_Assistant__*` tools — load them with ToolSearch). Use it to debug this
program instead of asking the user to copy logs:
- **Add-on:** slug `bfe614ab_swingtrader`, update entity `update.swingtrader_update`.
  Reachable at `https://192.168.0.156:8443` and publicly as `https://invest.rustytek.net`
  via the Cloudflared add-on (`9074a9fa_cloudflared`). `watchdog: true`, `auto_update: true`
  — it can update itself between sessions, so check which version is actually running first.
- **App log:** `ha_get_logs(source="supervisor", slug="bfe614ab_swingtrader")`. Read the
  cloudflared add-on's log too — uvicorn only logs a request when it *completes*, so a hung
  request is invisible in the app log (see "Long Builds Are Background Jobs").
- **Why it restarted / did it update:** `ha_get_logs(source="system_service", slug="supervisor")`
  shows watchdog kills, `Build ...:<ver> done` and `successfully updated`. The `update.*`
  entity can report a stale `installed_version` right after an update — trust the Supervisor
  log, and don't replay an update on a stale reading.
- **Updating:** after a push, the add-on store picks the new version up on its own schedule
  (minutes); `ha_manage_updates` / `ha_manage_app` can then install it. Forcing a store
  refresh isn't possible through the MCP tools.
- Installing an update or restarting the add-on is outward-facing — confirm with the user
  first unless they already asked for it.

## Deployment Notes

- **Versioning before push**: Any push to the remote repo must include a Home Assistant-visible version bump so HA detects the update. Keep `config.json` (`version`), `build.json` (`io.hass.version`), and `main.py` (`FastAPI(... version=...)`) in sync. Do not push functional changes without updating these version fields. If HA still does not show the update after a normal patch bump, use a clearer next version bump (for example `1.5.9` -> `1.6.0`), push it, then tell the user to reload/check updates in the HA Add-on Store because HA can cache add-on repository metadata.
- **CORS**: with `PUBLIC_URL` set, only that origin is allowed, with credentials; without it, `*` **without** credentials (browsers reject `*` + credentials). Same-origin use of the app is unaffected either way.
- **SSL**: Auto-generated self-signed cert on first run, stored in `./ssl/` (or `/data/ssl/` in HAOS). Persists across restarts.
- **Database**: `./data/swingtrader.db` (SQLite, **WAL mode** since 1.23.1 — `database/db.py::configure_sqlite` sets `journal_mode=WAL`, `busy_timeout` 30 s, `synchronous=NORMAL` on every connection). Survives all restarts. Back up with the add-on stopped, or copy `swingtrader.db` **together with** `swingtrader.db-wal`/`-shm` — the newest commits can live in the `-wal` file until a checkpoint. WAL exists because the web app and several job-worker processes share the file: on 2026-09-26 the 20-year backfill held the write lock past SQLite's 5 s default and a daily-report worker got `database is locked` while recording its own failure, leaving job 15 stuck as `running` (pinned by `test_jobs.py::test_another_process_writing_does_not_lock_out_readers_or_writers`).
- **Scheduler**: APScheduler runs daily report generation at 05:30 local time using the configured AI provider, the Playbook guide refresh at **05:45 ET Mon–Fri** (`daily_guide` job), the market refresh every 15 min in trading hours, and the circuit breaker's `close` equity snapshot at 16:20 ET Mon–Fri.

## AI Output Validation (`services/ai_validation.py`)

The app computes every indicator and the model only narrates — but nothing used to check the narration. Every AI output is now **annotated, never rewritten**, with a `validation` block `{version, checked, verified, contradicted, unverifiable, score, pass, issues[{severity, kind, ticker, claim, expected}]}`:
- **Daily report** — `services/report_service.py::validate_report()` runs on the model's text (before the model stamp) with facts from `_gather_context`'s portfolio/watchlist rows; any ticker that appears anywhere in the prompt counts as known. Stored in `ReportCache.validation_json` (`_ensure_columns`; NULL = generated before validation — the UI says "claims not checked", never "clean"), passed through the `daily_report` job result, and returned by `POST /api/ai/daily-report`, `GET /api/ai/report/latest` and `/report/{id}`. `market-chat` and the per-ticker `/analysis`, `/signals` and `/chat` endpoints return one too. `/signals` **drops** malformed items (bad `type`/`strength` enum, missing text, not an object) instead of showing them; each drop is an `invalid_item` issue.
- **Checks:** tickers not in the prompt (`unknown_ticker`, warn); price ±2 %, RSI ±3 pts, day change / P&L % (±0.5 pt or 10 %), distance from the 50/200-day MA (±1.5 pt or 10 %) — in prose (claim attributed to the nearest preceding known ticker in the sentence, or the endpoint's ticker) and in markdown tables (row ticker × column header); "above/below the 50/200-day" vs the sign of `vs_ma50`/`vs_ma200`, and "oversold"/"overbought" vs RSI (`contradiction`). Negated/conditional phrasing ("needs to reclaim", "if it falls below", "not oversold") is skipped. A metric the prompt did not include is `unverifiable` (info), never "wrong". `pass` is false only when something **contradicts** the data (severity high).
- **Cannot catch:** opinions, forecasts and reasoning quality; numbers not attributable to one ticker; metrics the app never computed (support/resistance, most fundamentals); company names instead of symbols; common-word tickers (`ALL`, `IT`, `ON`, …) unless written `$ALL` or present in the prompt.
- **Never fails the caller:** every entry point used by the app is a `safe_*` wrapper; an internal error becomes a single `validator_error` issue (`pass: null`). Pinned by `test_fixes.py` (including a full `generate_daily_report` run with a crashing validator).
- **UI:** `static/report.html` shows a claim-check panel above the report (findings open by default when something contradicts the data) and on chat answers that have findings; the screener's AI panel (`static/index.html` `ClaimCheck`) does the same for the per-ticker analysis. Tickers in findings are clickable.

## Adding New AI Providers

Subclass `AIService` in `services/ai_service.py` and implement:
- `analyze_stock(ticker, data) -> dict`
- `generate_signals(ticker, technicals) -> list[dict]`
- `chat(ticker, question, context) -> str`
- `summarize_sector(sector, stocks) -> str`

Then register the new class in the provider factory in `api/ai.py`.
