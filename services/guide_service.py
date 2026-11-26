"""The Playbook AI guide — the "easy page" morning briefing.

A short briefing narrated from the app's own /api/today decision layer —
market regime, position alerts, ranked setups with trade plans, capacity,
and the circuit breaker — instead of a generic chat. The model narrates the
numbers the app already computed; it never sees a chart and never invents a
signal. Every generation is validated number-for-number (ai_validation) and
appended to GuideCache so the Playbook can show the latest one at zero cost.

Generation paths:
  * on demand — POST /api/ai/guide calls generate_guide() directly
  * weekday schedule — main.py enqueues a "daily_guide" job per user and the
    out-of-process worker (services/job_worker._daily_guide) calls
    generate_guide() there. The LLM call must never run on the web app's
    event loop (the 2026-09-24 watchdog SIGKILL — see _daily_report).
"""
import json
import logging

from sqlalchemy.orm import Session

from config import get_settings
from database.models import GuideCache, User
from services import ai_validation
from services.ai_service import call_chat_model

logger = logging.getLogger(__name__)

# Worst case for context build + a 180 s LLM call is well inside
# jobs.STALE_AFTER, so the worker needs no heartbeat coroutine.
GUIDE_JOB_TIMEOUT = 600

GUIDE_SYSTEM_PROMPT = (
    "You are the user's swing-trading guide. The JSON below is the app's own decision "
    "layer for today — market regime, position alerts, ranked setups with trade plans, "
    "capacity, and circuit-breaker state — all computed from real data.\n\n"
    "Write a morning briefing in markdown, in this order:\n"
    "1. **Permission** — one sentence: press risk, be selective, or sit out, and WHY in "
    "numbers (regime, ADX, VIX, breadth, circuit-breaker state).\n"
    "2. **Your positions first** — any position whose status is not 'ok', in priority "
    "order, with the suggested action.\n"
    "3. **Today's actions** — the top setups, one line each: TICKER — strategy — "
    "entry/stop/target from its plan — planned risk — and the evidence verdict if "
    "present. Say WHY in numbers, not adjectives.\n"
    "4. **Standing down** — anything suppressed by the regime or filtered out, briefly.\n"
    "5. **Watch for tomorrow** — one concrete if/then.\n\n"
    "Rules: use ONLY numbers present in the JSON — if a number is absent, say so rather "
    "than inventing it. R-multiples first, dollars second. If the circuit breaker blocks "
    "new entries, lead with that. Under ~350 words. Direct, second person, no hedging "
    "filler. End with one line: 'Decision support, not financial advice.'"
)


def guide_context(today: dict) -> dict:
    """Trim the /api/today payload to what the guide should narrate — keeps the
    prompt small and every citable number grounded in the decision layer."""
    regime = today.get("regime") or {}
    positions = [{
        "ticker": p.get("ticker"), "status": p.get("status"), "pnl_pct": p.get("pnl_pct"),
        "open_r": p.get("open_r"), "price": p.get("price"), "avg_cost": p.get("avg_cost"),
        "stop_loss": p.get("stop_loss"), "target": p.get("target"),
        "suggested_stop": p.get("suggested_stop"), "actions": p.get("actions"),
        "strategy": p.get("strategy"), "rsi": p.get("rsi"), "chg_pct": p.get("chg_pct"),
    } for p in (today.get("positions") or [])]
    setups = [{
        "ticker": s.get("ticker"), "sector": s.get("sector"),
        "strategy": s.get("strategy_name") or s.get("strategy"),
        "score": s.get("score"), "price": s.get("price"), "state": s.get("state"),
        "reasons": s.get("reasons"), "rank": s.get("rank"), "pool_size": s.get("pool_size"),
        "swing_score": s.get("swing_score"), "plan": s.get("plan"),
        "actionable": s.get("actionable"),
    } for s in (today.get("setups") or [])[:10]]
    strategies = [{
        "id": st.get("id"), "name": st.get("name"), "active": st.get("active"),
        "actionable": st.get("actionable"), "reason": st.get("reason"),
        "regime_fit": st.get("regime_fit"),
        "evidence": (st.get("evidence") or {}).get("verdict"),
        "evidence_n": (st.get("evidence") or {}).get("n"),
    } for st in (today.get("strategy_regime_status") or [])]
    return {
        "as_of": today.get("as_of"),
        "regime": {k: regime.get(k) for k in (
            "light", "quadrant", "quadrant_label", "quadrant_description", "adx",
            "adx_trend", "vix", "breadth", "spy", "transition", "days_in_state",
            "reasons", "risk")},
        "circuit_breaker": today.get("circuit_breaker"),
        "suppressed_by_regime": today.get("suppressed_by_regime"),
        "capacity": today.get("capacity"),
        "positions": positions,
        "setups": setups,
        "selection": today.get("selection"),
        "strategies": strategies,
        "checklist": today.get("checklist"),
        "settings_used": today.get("settings_used"),
    }


async def generate_guide(db: Session, user: User, model: str | None = None,
                         triggered_by: str = "user") -> dict:
    """Build the briefing, validate it, append a GuideCache row, return the
    payload the Playbook renders. Raises on build/LLM failure — callers turn
    that into a 503 (API) or a failed job (worker); nothing is cached then."""
    from services.today import build_today

    today = await build_today(db, user.id)
    context = guide_context(today)
    user_msg = "=== TODAY'S DECISION DATA ===\n" + json.dumps(context, indent=2, default=str)
    answer = await call_chat_model(GUIDE_SYSTEM_PROMPT, user_msg, model=model,
                                   timeout=180.0, api_key=user.get_litellm_key())

    facts = ai_validation.build_facts(context["positions"], context["setups"])
    validation = ai_validation.safe_validate_text(
        answer or "", facts,
        ai_validation.tickers_in_text(GUIDE_SYSTEM_PROMPT + "\n" + user_msg) | set(facts))

    resolved_model = model or get_settings().ai_model
    row = GuideCache(user_id=user.id, answer_markdown=answer or "",
                     triggered_by=triggered_by, model=resolved_model,
                     validation_json=json.dumps(validation, default=str))
    db.add(row)
    db.commit()
    db.refresh(row)
    return {"answer": answer, "validation": validation,
            "model": resolved_model, "generated_at": today.get("as_of"),
            "guide_id": row.id, "triggered_by": triggered_by}


def latest_guide(db: Session, user_id: int) -> GuideCache | None:
    """The newest cached guide for the user, or None when none exists yet."""
    return (db.query(GuideCache)
            .filter(GuideCache.user_id == user_id)
            .order_by(GuideCache.id.desc())
            .first())


def guide_payload(row: GuideCache | None) -> dict:
    """GET /api/ai/guide shape — nulls, not a 404, when nothing is cached."""
    if row is None:
        return {"answer": None, "generated_at": None, "model": None,
                "triggered_by": None, "validation": None, "guide_id": None}
    validation = None
    if row.validation_json:
        try:
            validation = json.loads(row.validation_json)
        except (ValueError, TypeError):
            validation = None
    return {"answer": row.answer_markdown,
            "generated_at": row.generated_at.isoformat() if row.generated_at else None,
            "model": row.model, "triggered_by": row.triggered_by,
            "validation": validation, "guide_id": row.id}


async def run_daily_guide_job(db: Session, user_id: int, triggered_by: str = "user",
                              model: str | None = None) -> dict:
    """Generate a guide in the job worker and wait for it — same shape as
    report_service.run_daily_report_job; raises RuntimeError on failure."""
    from services import jobs

    job, _created = jobs.enqueue(db, user_id, "daily_guide",
                                 {"triggered_by": triggered_by, "model": model or ""})
    outcome = await jobs.wait_for(job.id, timeout=GUIDE_JOB_TIMEOUT)
    if outcome["status"] == "done" and outcome["result"]:
        return outcome["result"]
    err = outcome.get("error") or f"guide job ended with status {outcome['status']}"
    # The worker records "ExcType: message"; strip the type so the UI reads cleanly.
    if ": " in err and err.split(": ", 1)[0].isidentifier():
        err = err.split(": ", 1)[1]
    raise RuntimeError(err)
