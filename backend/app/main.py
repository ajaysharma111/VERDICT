from __future__ import annotations

import asyncio
import logging
import math
import random
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from sqlalchemy import select

from .agents.llm import get_agents
from .agents.pipeline import run_trial
from .auth import (
    register_user, authenticate_user, create_session,
    get_user_from_token, invalidate_session,
    get_selected_stocks, toggle_selected_stock, set_selected_stocks,
)
from .backtesting.engine import run_backtest
from .config import load_settings
from .database.models import JournalEntry, RiskLog, User, UserSession, UserSelectedStock, make_session_factory
from .market.demo_data import WATCHLIST, demo_candles
from .market.indicators import indicator_frame
from .market.freshness import assess
from .market.news import get_news
from .market.provider import (AngelOneProvider, DemoProvider, LiveMarketProvider,
                            ProviderError, create_provider)
from .market.stream import MarketStreamHub
from .risk.engine import RiskEngine, RiskLimits, is_market_open
from .portfolio.stress import run_stress_test
from .trading.monitor import monitor_tick
from .trading.passport import verify_passport
from .trading.paper_broker import PaperBroker

settings = load_settings()  # raises if the env tries to enable live trading
log = logging.getLogger("verdict")

# Separate database files for DEMO and LIVE paper wallets so trades/cash do not cross over
if ":memory:" in settings.database_url:
    demo_db_url = "sqlite:///:memory:"
    live_db_url = "sqlite:///:memory:"
    auth_db_url = "sqlite:///:memory:"
elif settings.database_url.endswith(".db"):
    demo_db_url = settings.database_url.replace(".db", "_demo.db")
    live_db_url = settings.database_url.replace(".db", "_live.db")
    auth_db_url = settings.database_url.replace(".db", "_auth.db")
else:
    demo_db_url = f"{settings.database_url}_demo"
    live_db_url = f"{settings.database_url}_live"
    auth_db_url = f"{settings.database_url}_auth"

auth_session_factory = make_session_factory(auth_db_url)

def _seed_default_user():
    try:
        with auth_session_factory() as s:
            if not s.scalar(select(User).limit(1)):
                u = register_user(s, "trader", "trader@verdict.local", "verdict123")
                set_selected_stocks(s, u.id, ["RELIANCE", "TCS", "INFY", "HDFCBANK"])
                s.commit()
    except Exception as e:
        log.warning("Could not seed default user: %s", e)

_seed_default_user()

def get_current_user(request: Request) -> User | None:
    auth_hdr = request.headers.get("authorization", "")
    if auth_hdr.lower().startswith("bearer "):
        token = auth_hdr[7:].strip()
        with auth_session_factory() as s:
            return get_user_from_token(s, token)
    return None

broker_demo = PaperBroker(demo_db_url, settings.initial_capital, settings.slippage_bps)
broker_live = PaperBroker(live_db_url, settings.initial_capital, settings.slippage_bps)

risk = RiskEngine(RiskLimits(settings.risk_per_trade, settings.daily_loss_limit, settings.max_open_positions,
                             settings.max_stock_exposure))
current_mode = settings.market_data_mode.lower()
broker = broker_live if current_mode == "live" else broker_demo

_user_brokers: dict[tuple[int, str], PaperBroker] = {}


def get_user_broker(user_id: int, mode: str | None = None) -> PaperBroker:
    m = (mode or current_mode).lower()
    key = (user_id, m)
    if key not in _user_brokers:
        if ":memory:" in settings.database_url:
            db_url = "sqlite:///:memory:"
        elif settings.database_url.endswith(".db"):
            base = settings.database_url[:-3]
            db_url = f"{base}_user_{user_id}_{m}.db"
        else:
            db_url = f"{settings.database_url}_user_{user_id}_{m}"
        _user_brokers[key] = PaperBroker(db_url, settings.initial_capital, settings.slippage_bps)
    return _user_brokers[key]


def get_broker_for_request(request: Request | None = None) -> PaperBroker:
    if request:
        try:
            user = get_current_user(request)
            if user:
                return get_user_broker(user.id, current_mode)
        except Exception:
            pass
    return broker


# Historical database: read-only; never used by the active paper broker.
legacy_db_path = None
if settings.database_url.startswith("sqlite:///") and ":memory:" not in settings.database_url:
    legacy_db_path = Path(settings.database_url[len("sqlite:///"):]).resolve()


def read_legacy_journal_entry(entry_id=None):
    """Read historical journal data without creating or modifying its database."""
    if legacy_db_path is None or not legacy_db_path.is_file():
        return None if entry_id is not None else []

    uri = legacy_db_path.as_uri() + "?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True) as conn:
            conn.row_factory = sqlite3.Row
            if entry_id is None:
                rows = conn.execute(
                    """SELECT id, at, symbol, outcome, summary, process_score
                       FROM trading_journal ORDER BY id DESC"""
                ).fetchall()
                return [dict(row) for row in rows]
            return conn.execute(
                """SELECT id, at, symbol, outcome, summary,
                          transcript_json, process_score
                   FROM trading_journal WHERE id = ?""",
                (entry_id,),
            ).fetchone()
    except sqlite3.Error:
        log.exception("Could not read legacy journal database")
        raise HTTPException(500, "Historical journal could not be read")
provider = create_provider(current_mode)
stream_hub = MarketStreamHub()
# Latest market-data ticks are the single source used by portfolio valuation and exit monitoring.
# Values are updated by DEMO ticks or the live data loop / authenticated Angel One WebSocket callback.
latest_prices: dict[str, Decimal] = {}
latest_price_at: dict[str, datetime] = {}
MAX_TICK_AGE = timedelta(seconds=30)
_tick_lock: asyncio.Lock | None = None


def _fresh_prices(now: datetime | None = None) -> dict[str, Decimal]:
    """Only expose prices backed by a recent stream tick; never invent a risk price."""
    now = now or now_utc()
    return {symbol: price for symbol, price in latest_prices.items()
            if symbol in latest_price_at and timedelta(0) <= now - latest_price_at[symbol] <= MAX_TICK_AGE}


async def _run_market_monitor():
    """Serialize stream-triggered and periodic checks to prevent duplicate exit orders."""
    global _tick_lock
    if _tick_lock is None:
        _tick_lock = asyncio.Lock()
    async with _tick_lock:
        p = prices()
        now = now_utc()
        active_broker = broker_live if current_mode == "live" else broker_demo
        await asyncio.to_thread(monitor_tick, active_broker, risk, p, now)
        for (uid, m), ub in list(_user_brokers.items()):
            if m == current_mode:
                await asyncio.to_thread(monitor_tick, ub, risk, p, now)


async def _market_stream_loop():
    """Stream market ticks continuously in both DEMO and LIVE modes."""
    phase = 0.0
    rng = random.Random(42)
    while True:
        try:
            if current_mode == "demo":
                phase += 0.35
                for symbol in WATCHLIST:
                    base = float(provider.quote(symbol)["price"])
                    price = round(base * (1 + 0.0008 * math.sin(phase + sum(map(ord, symbol)))
                                          + rng.uniform(-0.00015, 0.00015)), 2)
                    chg = round(price - base, 2)
                    chg_pct = round((chg / base) * 100, 2) if base else 0.0
                    tick = {
                        "symbol": symbol,
                        "price": price,
                        "provider": "DEMO",
                        "freshness": "DEMO",
                        "change": chg,
                        "change_pct": chg_pct,
                        "high": round(base * 1.01, 2),
                        "low": round(base * 0.99, 2),
                    }
                    latest_prices[symbol] = Decimal(str(price))
                    latest_price_at[symbol] = now_utc()
                    await _run_market_monitor()
                    await stream_hub.publish(tick)
                await asyncio.sleep(1)
            elif isinstance(provider, LiveMarketProvider):
                for symbol in WATCHLIST:
                    try:
                        q = await asyncio.to_thread(provider.quote, symbol)
                        price = Decimal(str(q["price"]))
                        latest_prices[symbol] = price
                        latest_price_at[symbol] = now_utc()
                        tick = {
                            "symbol": symbol,
                            "price": float(price),
                            "provider": "LIVE",
                            "freshness": "LIVE",
                            "change": q.get("change", 0.0),
                            "change_pct": q.get("change_pct", 0.0),
                            "high": q.get("high"),
                            "low": q.get("low"),
                            "prev_close": q.get("prev_close"),
                        }
                        await _run_market_monitor()
                        await stream_hub.publish(tick)
                    except Exception as e:
                        log.debug("Live quote fetch error for %s: %s", symbol, e)
                await asyncio.sleep(3)
            else:
                await asyncio.sleep(2)
        except Exception:
            log.exception("Stream loop error")
            await asyncio.sleep(2)


async def _monitor_loop():
    while True:
        try:
            await _run_market_monitor()
        except Exception:  # a failed tick must never kill the monitor
            log.exception("monitor tick failed")
        await asyncio.sleep(5)


@asynccontextmanager
async def lifespan(_app):
    tasks = [asyncio.create_task(_monitor_loop()), asyncio.create_task(_market_stream_loop())]
    if current_mode == "demo":
        stream_hub.provider_status = "DEMO"
    elif isinstance(provider, LiveMarketProvider):
        stream_hub.provider_status = "LIVE"
    else:
        stream_hub.provider_status = "DISCONNECTED"
    yield
    for task in tasks:
        task.cancel()
    if isinstance(provider, AngelOneProvider):
        provider.stop_stream()


app = FastAPI(title="VERDICT - paper trading only", lifespan=lifespan)


def _request_hostname(value: str) -> str:
    """Extract a normalized hostname from a Host header or an Origin URL."""
    from urllib.parse import urlsplit

    try:
        parsed = urlsplit(value if "://" in value else f"//{value}")
        return (parsed.hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def _trusted_hostname(hostname: str) -> bool:
    return bool(hostname) and hostname in settings.allowed_hosts


@app.middleware("http")
async def local_only(request, call_next):
    """Allow only localhost and explicitly configured deployment hosts."""
    hostname = _request_hostname(request.headers.get("host", ""))
    if not _trusted_hostname(hostname):
        return JSONResponse({"detail": "Forbidden host"}, 403)
    if request.method not in ("GET", "HEAD") and request.headers.get("x-verdict-client") != "1":
        return JSONResponse({"detail": "Missing X-Verdict-Client header"}, 403)
    return await call_next(request)


@app.exception_handler(ProviderError)
async def provider_error(_request, exc):
    return JSONResponse({"detail": str(exc)}, 502)  # surfaced, never replaced by demo data


def now_utc() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def prices() -> dict[str, Decimal]:
    """Return only recent stream prices. Missing/stale prices are omitted so exits cannot
    trigger from stale REST quotes or silently use a historical close as current data."""
    return _fresh_prices()


def handle_live_tick(tick: dict) -> None:
    """Accept a validated provider tick, immediately run the paper exit monitor, then publish."""
    symbol = str(tick.get("symbol", "")).upper()
    raw_price = tick.get("price")
    if symbol and raw_price is not None:
        try:
            value = Decimal(str(raw_price))
            if value.is_finite() and value > 0:
                latest_prices[symbol] = value
                latest_price_at[symbol] = now_utc()
                async def process():
                    try:
                        await _run_market_monitor()
                    except Exception:
                        log.exception("stream-triggered monitor failed for %s", symbol)
                    await stream_hub.publish(tick)
                asyncio.create_task(process())
                return
        except Exception:
            log.warning("Ignoring invalid market tick for %s", symbol)
    asyncio.create_task(stream_hub.publish(tick))


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/watchlist")
def watchlist():
    return WATCHLIST


@app.get("/api/health")
def health():
    return {"ok": True, "execution_mode": "PAPER", "data_mode": current_mode.upper(),
            "market_open": is_market_open(datetime.now(timezone.utc))}


class MarketModeRequest(BaseModel):
    mode: str


@app.get("/api/market/mode")
def get_market_mode():
    return {"mode": current_mode, "provider": provider.name}


@app.post("/api/market/mode")
def set_market_mode(req: MarketModeRequest):
    global current_mode, provider, broker
    m = req.mode.lower().strip()
    if m not in ("demo", "live"):
        raise HTTPException(400, "Mode must be 'demo' or 'live'")

    new_provider = create_provider(m)
    current_mode = m
    provider = new_provider
    broker = broker_live if m == "live" else broker_demo

    # Clear cached prices so the newly selected mode cannot reuse stale ticks.
    latest_prices.clear()
    latest_price_at.clear()

    stream_hub.provider_status = "DEMO" if m == "demo" else ("LIVE" if isinstance(provider, LiveMarketProvider) else "DISCONNECTED")
    return {"mode": current_mode, "provider": provider.name, "execution_mode": "PAPER"}


@app.get("/api/market/stream/status")
async def market_stream_status():
    return await stream_hub.status()


@app.websocket("/ws/market")
async def market_stream(ws: WebSocket):
    hostname = _request_hostname(ws.headers.get("host", ""))
    origin = ws.headers.get("origin", "")
    if not _trusted_hostname(hostname):
        await ws.close(code=1008)
        return

    if origin:
        from urllib.parse import urlsplit

        try:
            parsed_origin = urlsplit(origin)
            origin_scheme = parsed_origin.scheme.lower()
            origin_host = (parsed_origin.hostname or "").lower().rstrip(".")
        except ValueError:
            await ws.close(code=1008)
            return

        if (
            origin_scheme not in ("http", "https")
            or not _trusted_hostname(origin_host)
            or origin_host != hostname
        ):
            await ws.close(code=1008)
            return

    await stream_hub.connect(ws)
    try:
        while True:
            # Keep the connection alive; clients may send a lightweight ping.
            await ws.receive_text()
    except WebSocketDisconnect:
        await stream_hub.disconnect(ws)
    except Exception:
        await stream_hub.disconnect(ws)


@app.get("/api/auth/angelone/status")
def angel_status():
    return provider.status()


@app.post("/api/auth/angelone/connect")
def angel_connect():
    global provider
    if current_mode == "demo":
        raise HTTPException(400, "Running in DEMO mode; set MARKET_DATA_MODE=live to use Angel One")
    provider = AngelOneProvider()
    try:
        provider.connect()
        loop = asyncio.get_running_loop()
        provider.start_stream(lambda tick: loop.call_soon_threadsafe(handle_live_tick, tick))
        stream_hub.provider_status = "ANGELONE_CONNECTING"
    except ProviderError as e:
        raise HTTPException(502, str(e))  # never silently falls back to demo data
    return {**provider.status(), "stream": "CONNECTING"}


@app.get("/api/market/historical/{symbol}")
def historical(symbol: str):
    df = provider.historical(symbol, "ONE_DAY", None, None).copy()
    df.index.name = "index"
    return {"source": df.attrs.get("source"), "candles": df.tail(250).reset_index().astype({"index": str}).to_dict("records")}


@app.get("/api/market/indicators/{symbol}")
def indicators(symbol: str):
    f = indicator_frame(provider.historical(symbol, "ONE_DAY", None, None)).dropna().tail(1).copy()
    f.index.name = "index"
    return f.reset_index().astype({"index": str}).to_dict("records")[0]


class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str


class LoginRequest(BaseModel):
    username_or_email: str
    password: str


class ToggleSelectedStockRequest(BaseModel):
    symbol: str


class SetSelectedStocksRequest(BaseModel):
    symbols: list[str]


@app.post("/api/auth/register")
def auth_register(req: RegisterRequest):
    with auth_session_factory() as s:
        try:
            user = register_user(s, req.username, req.email, req.password)
            default_stocks = WATCHLIST[:3] if len(WATCHLIST) >= 3 else list(WATCHLIST)
            set_selected_stocks(s, user.id, default_stocks)
            token = create_session(s, user.id)
            s.commit()
            return {
                "ok": True,
                "token": token,
                "user": {"id": user.id, "username": user.username, "email": user.email},
                "selected_stocks": default_stocks,
            }
        except ValueError as e:
            raise HTTPException(400, str(e))


@app.post("/api/auth/login")
def auth_login(req: LoginRequest):
    with auth_session_factory() as s:
        user = authenticate_user(s, req.username_or_email, req.password)
        if not user:
            raise HTTPException(401, "Invalid username/email or password")
        token = create_session(s, user.id)
        selected = get_selected_stocks(s, user.id)
        s.commit()
        return {
            "ok": True,
            "token": token,
            "user": {"id": user.id, "username": user.username, "email": user.email},
            "selected_stocks": selected,
        }


@app.post("/api/auth/logout")
def auth_logout(request: Request):
    auth_hdr = request.headers.get("authorization", "")
    if auth_hdr.lower().startswith("bearer "):
        token = auth_hdr[7:].strip()
        with auth_session_factory() as s:
            invalidate_session(s, token)
            s.commit()
    return {"ok": True, "message": "Logged out successfully"}


@app.get("/api/auth/me")
def auth_me(request: Request):
    user = get_current_user(request)
    if not user:
        return {"authenticated": False, "user": None, "selected_stocks": []}
    with auth_session_factory() as s:
        selected = get_selected_stocks(s, user.id)
        if not selected:
            default_stocks = WATCHLIST[:3] if len(WATCHLIST) >= 3 else list(WATCHLIST)
            selected = set_selected_stocks(s, user.id, default_stocks)
            s.commit()
    return {
        "authenticated": True,
        "user": {"id": user.id, "username": user.username, "email": user.email},
        "selected_stocks": selected,
    }


@app.get("/api/user/selected-stocks")
def user_selected_stocks(request: Request):
    user = get_current_user(request)
    if not user:
        return {"selected_stocks": ["RELIANCE", "TCS", "INFY"]}
    with auth_session_factory() as s:
        selected = get_selected_stocks(s, user.id)
        if not selected:
            default_stocks = WATCHLIST[:3] if len(WATCHLIST) >= 3 else list(WATCHLIST)
            selected = set_selected_stocks(s, user.id, default_stocks)
            s.commit()
        return {"selected_stocks": selected}


@app.post("/api/user/selected-stocks/toggle")
def user_toggle_selected_stock(req: ToggleSelectedStockRequest, request: Request):
    user = get_current_user(request)
    if not user:
        raise HTTPException(401, "Authentication required to select stocks for trading")
    with auth_session_factory() as s:
        is_selected, all_selected = toggle_selected_stock(s, user.id, req.symbol)
        s.commit()
        return {
            "symbol": req.symbol.upper().strip(),
            "selected": is_selected,
            "selected_stocks": all_selected,
        }


@app.post("/api/user/selected-stocks/set")
def user_set_selected_stocks(req: SetSelectedStocksRequest, request: Request):
    user = get_current_user(request)
    if not user:
        raise HTTPException(401, "Authentication required to select stocks for trading")
    with auth_session_factory() as s:
        all_selected = set_selected_stocks(s, user.id, req.symbols)
        s.commit()
        return {"selected_stocks": all_selected}


class TrialRequest(BaseModel):
    symbol: str = "RELIANCE"
    simulation_mode: bool = False
    trading_type: str = "INTRADAY"  # INTRADAY | OPTIONS | FUTURES | LONG_TERM
    selected_for_trading: bool | None = None


@app.post("/api/trial/start")
def trial_start(req: TrialRequest, request: Request = None):
    b = get_broker_for_request(request)
    df = provider.historical(req.symbol, "ONE_DAY", None, None)
    src = df.attrs.get("source", "UNKNOWN")
    now = now_utc()
    p = prices()
    monitor_tick(b, risk, p, now)  # stops/targets, day roll, daily-loss lock before any new entry
    status, fresh = assess(df, now)
    for x in b.positions():
        if x.symbol not in p:
            p[x.symbol] = x.avg_price
    all_priced = True
    p[req.symbol] = Decimal(str(df.close.iloc[-1]))
    tt = req.trading_type.upper().strip() if req.trading_type else "INTRADAY"

    sym = req.symbol.upper().strip()
    user = get_current_user(request) if request else None
    if user:
        with auth_session_factory() as s:
            user_stocks = get_selected_stocks(s, user.id)
            if not user_stocks:
                default_stocks = WATCHLIST[:3] if len(WATCHLIST) >= 3 else list(WATCHLIST)
                user_stocks = set_selected_stocks(s, user.id, default_stocks)
                s.commit()
            record_journal = sym in set(user_stocks)
    elif req.selected_for_trading is not None:
        record_journal = bool(req.selected_for_trading)
    else:
        record_journal = True

    is_sim = req.simulation_mode or src == "DEMO" or current_mode == "demo"
    if not is_market_open(now):
        is_sim = True

    return run_trial(req.symbol, df, src, b, risk, p, now, data_fresh=fresh and all_priced,
                     simulation_mode=is_sim,
                     news=get_news(req.symbol, current_mode), agents=get_agents(),
                     trading_type=tt, record_journal=record_journal)


@app.post("/api/positions/{symbol}/close")
def close_user_position(symbol: str, request: Request = None):
    b = get_broker_for_request(request)
    sym = symbol.upper().strip()
    p = prices()
    now = now_utc()
    ref_price = p.get(sym)
    if ref_price is None:
        try:
            df = provider.historical(sym, "ONE_DAY", None, None)
            ref_price = Decimal(str(df.close.iloc[-1]))
        except Exception:
            pos = next((x for x in b.positions() if x.symbol == sym), None)
            ref_price = pos.avg_price if pos else Decimal("100")
    order = b.close_position(sym, ref_price, now, "Manual square off by user")
    if not order:
        raise HTTPException(404, f"No open position found for {sym}")
    return {
        "success": True,
        "symbol": sym,
        "quantity": order.quantity,
        "fill_price": float(order.fill_price),
        "status": order.status,
    }


@app.get("/api/trial/history")
def trial_history(request: Request = None):
    return journal(request)


@app.get("/api/trial/{trial_id}")
def trial_get(trial_id: int, request: Request = None):
    return journal_entry(trial_id, request)


@app.get("/api/portfolio")
def portfolio(request: Request = None):
    b = get_broker_for_request(request)
    p, a = prices(), b.account()
    pos = b.positions()
    return {
        "execution_mode": "PAPER",
        "cash": a.cash,
        "equity": b.equity(p),
        "realized_pnl": a.realized_pnl,
        "price_freshness": {x.symbol: ("FRESH" if x.symbol in p else "STALE_OR_UNAVAILABLE")
                            for x in pos},
        "unrealized_pnl": b.unrealized(p),
        "halted": a.halted,
        "halt_reason": a.halt_reason,
        "positions": [
            {
                "symbol": x.symbol,
                "quantity": x.quantity,
                "avg_price": x.avg_price,
                "current_price": p.get(x.symbol, x.avg_price),
                "unrealized_pnl": (p.get(x.symbol, x.avg_price) - x.avg_price) * x.quantity,
                "unrealized_pnl_pct": round(float((p.get(x.symbol, x.avg_price) - x.avg_price) / x.avg_price) * 100, 2) if x.avg_price > 0 else 0.0,
                "stop": x.stop,
                "target": x.target,
                "i_am_wrong_if": x.thesis_invalidation,
            }
            for x in pos
        ],
    }


class StressScenarioRequest(BaseModel):
    name: str
    shock_pct: float


class StressTestRequest(BaseModel):
    scenarios: list[StressScenarioRequest]


@app.post("/api/portfolio/stress-test")
def portfolio_stress_test(req: StressTestRequest, request: Request = None):
    """Run hypothetical portfolio shocks. This endpoint never creates orders."""
    if not req.scenarios or len(req.scenarios) > 20:
        raise HTTPException(400, "Provide between 1 and 20 stress scenarios")
    b = get_broker_for_request(request)
    try:
        return run_stress_test(
            b.account().cash,
            b.positions(),
            prices(),
            [scenario.model_dump() for scenario in req.scenarios],
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/wallet/reset")
def reset_wallet(request: Request = None):
    b = get_broker_for_request(request)
    reset_balance = b.reset_wallet()
    latest_prices.clear()
    latest_price_at.clear()
    return {
        "success": True,
        "mode": current_mode.upper(),
        "execution_mode": "PAPER",
        "cash": reset_balance,
        "message": f"{current_mode.upper()} paper wallet reset successfully",
    }


@app.get("/api/orders")
def orders(request: Request = None):
    b = get_broker_for_request(request)
    return [{c.name: getattr(o, c.name) for c in o.__table__.columns} for o in b.orders()]


@app.get("/api/journal")
def journal(filter_mode: str = "selected", request: Request = None):
    b = get_broker_for_request(request)
    user = get_current_user(request) if request else None
    selected_filter = None
    if user and filter_mode == "selected":
        with auth_session_factory() as s_auth:
            user_stocks = get_selected_stocks(s_auth, user.id)
            if not user_stocks:
                default_stocks = WATCHLIST[:3] if len(WATCHLIST) >= 3 else list(WATCHLIST)
                user_stocks = set_selected_stocks(s_auth, user.id, default_stocks)
                s_auth.commit()
            selected_filter = set(user_stocks)

    with b.Session() as s:
        stmt = select(JournalEntry).order_by(JournalEntry.id.desc()).limit(100)
        all_j = s.scalars(stmt).all()
        if selected_filter is not None:
            # Strictly show ONLY journal entries for stocks selected for trading.
            all_j = [j for j in all_j if j.symbol in selected_filter]
        elif filter_mode == "executed":
            all_j = [j for j in all_j if j.outcome == "EXECUTED"]
        active = [
            {
                "id": j.id, "at": j.at, "symbol": j.symbol,
                "outcome": j.outcome, "summary": j.summary,
                "process_score": j.process_score, "source": "active",
            }
            for j in all_j
        ]

    legacy = []
    if not user:
        legacy = [
            {**row, "source": "legacy"}
            for row in read_legacy_journal_entry()
        ]
    return sorted(
        active + legacy,
        key=lambda item: str(item["at"]),
        reverse=True,
    )


@app.delete("/api/journal/{entry_id}")
@app.post("/api/journal/{entry_id}/delete")
def delete_journal(entry_id: int, request: Request = None, source: str = "active"):
    b = get_broker_for_request(request)
    if source == "active":
        with b.Session.begin() as s:
            j = s.get(JournalEntry, entry_id)
            if not j:
                raise HTTPException(404, "Journal entry not found")
            s.delete(j)
        return {"deleted": True, "id": entry_id}
    raise HTTPException(400, "Historical legacy entries cannot be deleted")


@app.get("/api/journal/{entry_id}")
def journal_entry(entry_id: int, request: Request = None, source: str = "active"):
    b = get_broker_for_request(request)
    if source == "legacy":
        j = read_legacy_journal_entry(entry_id)
        if j is None:
            raise HTTPException(404, "Historical journal entry not found")
        summary = j["summary"]
        transcript_json = j["transcript_json"]
        process_score = j["process_score"]
    elif source == "active":
        with b.Session() as s:
            j = s.get(JournalEntry, entry_id)
            if not j:
                raise HTTPException(404, "Journal entry not found")
            summary = j.summary
            transcript_json = j.transcript_json
            process_score = j.process_score
    else:
        raise HTTPException(400, "Invalid journal source")

    try:
        transcript = __import__("json").loads(transcript_json)
    except (TypeError, ValueError):
        transcript = {}

    passport = transcript.get("trade_passport")
    integrity = "NOT_AVAILABLE"
    if isinstance(passport, dict):
        integrity = "VERIFIED" if verify_passport(passport) else "FAILED"

    return {
        "summary": summary,
        "transcript": transcript_json,
        "process_score": process_score,
        "passport_integrity": integrity,
        "passport": passport,
        "source": source,
    }


@app.post("/api/backtest/run")
def backtest(symbol: str = "RELIANCE"):
    df = provider.historical(symbol, "ONE_DAY", None, None)
    return run_backtest(df, df.attrs.get("source", "UNKNOWN"))


@app.get("/api/risk/settings")
def risk_settings():
    return {"limits": risk.limits.__dict__, "execution_mode": "PAPER"}


@app.get("/api/risk/logs")
def risk_logs(request: Request = None):
    b = get_broker_for_request(request)
    with b.Session() as s:
        return [{"at": r.at, "event": r.event, "symbol": r.symbol, "detail": r.detail}
                for r in s.scalars(select(RiskLog).order_by(RiskLog.id.desc()).limit(200))]


@app.post("/api/system/stop")
def stop(request: Request = None):
    b = get_broker_for_request(request)
    ok = b.stop_trading(prices(), now_utc())
    return {"halted": True, "all_positions_flattened": ok}


@app.post("/api/system/resume")
def resume(request: Request = None):
    b = get_broker_for_request(request)
    b.resume(now_utc())
    return {"halted": False}


@app.post("/api/system/checkin")
def checkin(request: Request = None):
    b = get_broker_for_request(request)
    b.checkin(now_utc())
    return {"checked_in": True}
