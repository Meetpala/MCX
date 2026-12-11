"""Regression tests for the pre-deployment audit fixes.

Covers: capital/sizing reality at small account sizes, MCX session entry windows and trade
discipline, Zerodha<->Angel contract-name mapping, dashboard operator-token exposure, Angel token
caching, flatten timing, and a late-start (engine switched on at 09:52 IST) paper-mode entry.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, time, timedelta
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pytest

from apex3.broker.angel_data_provider import DEFAULT_ANGEL_TOKENS, AngelDataProvider
from apex3.broker.hybrid_adapter import HybridBrokerAdapter
from apex3.broker.paper import PaperBroker
from apex3.config import load_config
from apex3.dashboard.app import create_app
from apex3.journal.sqlite_journal import Journal
from apex3.models import (
    Candle,
    Decision,
    InstrumentInfo,
    MarginInfo,
    OrderRequest,
    OrderState,
    OrderStatus,
    OrderType,
    Quote,
    Side,
)
from apex3.reconciliation.state_machine import PositionPhase
from apex3.strategy.engine import StrategyEngine
from apex3.strategy.regime import get_active_mcx_session_windows
from apex3.strategy.sizer import size_position

IST = ZoneInfo("Asia/Kolkata")
SYM = "SILVERMIC26FEBFUT"


def _inst(symbol: str = SYM) -> InstrumentInfo:
    return InstrumentInfo(
        symbol=symbol, exchange="MCX", symbol_root="SILVERMIC", tick_size=1.0, lot_size=1,
        order_lot_size=1, lot_multiplier=1, upper_circuit=190000.0, lower_circuit=150000.0,
    )


def _engine(tmp_path, capital: float = 150_000.0) -> tuple[StrategyEngine, PaperBroker]:
    cfg = load_config()
    broker = PaperBroker(initial_margin=capital)
    broker.register_instrument(_inst())
    journal = Journal(db_path=str(tmp_path / "audit.db"))
    macro = MagicMock()
    macro.get_macro_state.side_effect = RuntimeError("offline")  # engine degrades to neutral macro state
    engine = StrategyEngine(
        config=cfg, broker=broker, journal=journal, session_tag="APXMC",
        trade_logger=MagicMock(), macro_provider=macro,
    )
    engine.set_manual_symbols([SYM])
    return engine, broker


# ---------------------------------------------------------------------------
# Sizing reality
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("capital", [30_000.0, 60_000.0])
def test_small_account_cannot_carry_one_silvermic_lot(capital):
    """At Rs 30k-60k a single 1 kg SILVERMIC lot (~Rs 1.7 lakh notional) is never sized."""
    cfg = load_config()
    margin = MarginInfo(equity_available=capital, net_value=capital)
    for stop_pct in (0.0018, 0.0030, 0.0045):
        entry = 171_000.0
        res = size_position(SYM, Side.BUY, entry, entry * (1 - stop_pct), 1, margin, _inst(), cfg.limits, cfg.risk)
        assert res.quantity == 0 and not res.is_valid
    # A stop tight enough for the risk budget is rejected for capital, and says so.
    res = size_position(SYM, Side.BUY, 171_000.0, 171_000.0 * (1 - 0.0010), 1, margin, _inst(), cfg.limits, cfg.risk)
    assert res.rejection_code == "INSUFFICIENT_CAPITAL_FOR_ONE_LOT"


def test_risk_cap_still_enforced_when_capital_is_sufficient():
    cfg = load_config()
    margin = MarginInfo(equity_available=150_000.0, net_value=150_000.0)
    ok = size_position(SYM, Side.BUY, 171_000.0, 171_000.0 * (1 - 0.0045), 1, margin, _inst(), cfg.limits, cfg.risk)
    assert ok.is_valid and ok.quantity == 1
    assert ok.trade_risk_rupees <= 150_000.0 * cfg.risk.risk_per_trade_pct / 100.0
    too_wide = size_position(SYM, Side.BUY, 171_000.0, 171_000.0 * (1 - 0.0120), 1, margin, _inst(), cfg.limits, cfg.risk)
    assert too_wide.quantity == 0 and too_wide.rejection_code == "EXCEEDED_NET_RISK_CAP"


# ---------------------------------------------------------------------------
# Session entry windows and per-session trade discipline
# ---------------------------------------------------------------------------

def _filled_entry(tag: str) -> OrderState:
    return OrderState(
        order_id=tag, status=OrderStatus.COMPLETE, filled_quantity=1,
        request=OrderRequest(symbol=SYM, side=Side.BUY, quantity=1, tag=tag),
    )


def test_entry_windows_block_midday_and_pre_data_comex(tmp_path):
    engine, _ = _engine(tmp_path)
    winter = date(2026, 12, 14)  # US standard time: COMEX session opens 18:00 IST

    def gate(hh, mm):
        return engine._mcx_entry_discipline_gate(datetime.combine(winter, time(hh, mm), tzinfo=IST), [])[0]

    assert gate(9, 50) == ""                                   # late start inside morning window
    assert gate(13, 45) == "OUTSIDE_SESSION_ENTRY_WINDOW"      # after morning_entry_end (13:30)
    assert gate(16, 0) == "OUTSIDE_SESSION_ENTRY_WINDOW"       # dead zone before COMEX
    assert gate(18, 40) == "OUTSIDE_SESSION_ENTRY_WINDOW"      # COMEX open but before 19:30 entry start
    assert gate(19, 45) == ""
    assert gate(22, 20) == "OUTSIDE_SESSION_ENTRY_WINDOW"      # after comex_entry_end_est (22:15)


def test_session_trade_limit_is_rebuilt_from_broker_order_tags(tmp_path):
    engine, _ = _engine(tmp_path)
    now = datetime(2026, 12, 14, 11, 0, tzinfo=IST)
    one = [_filled_entry("APXMCSLVMICE0935")]
    two = one + [_filled_entry("APXMCSLVMICE1010")]
    assert engine._mcx_entry_discipline_gate(now, one)[0] == ""
    assert engine._mcx_entry_discipline_gate(now, two)[0] == "SESSION_TRADE_LIMIT"
    # Morning entries do not consume the evening session's allowance; other bots' tags are ignored.
    evening = datetime(2026, 12, 14, 20, 0, tzinfo=IST)
    assert engine._mcx_entry_discipline_gate(evening, two + [_filled_entry("APEQSLVMICE1945")])[0] == ""
    # Unfilled/stop/exit orders never count as entries.
    noise = [replace(_filled_entry("APXMCSLVMICE0940"), filled_quantity=0), _filled_entry("APXMCSLVMICSL")]
    assert engine._mcx_entry_discipline_gate(now, one + noise)[0] == ""


def test_loss_limit_and_cooldown(tmp_path):
    engine, _ = _engine(tmp_path)
    t0 = datetime(2026, 12, 14, 10, 0, tzinfo=IST)
    pos = MagicMock(symbol=SYM, side=Side.BUY, quantity=1, average_entry=171_000.0, protective_order_id="")
    engine._on_position_closed(pos, 170_500.0, "STOP_LOSS_HIT", t0)
    assert engine._mcx_entry_discipline_gate(t0 + timedelta(minutes=4), [])[0] == "REENTRY_COOLDOWN"
    assert engine._mcx_entry_discipline_gate(t0 + timedelta(minutes=11), [])[0] == ""
    engine._on_position_closed(pos, 170_500.0, "STOP_LOSS_HIT", t0 + timedelta(minutes=30))
    assert engine._mcx_entry_discipline_gate(t0 + timedelta(minutes=60), [])[0] == "SESSION_LOSS_LIMIT"
    # Evening session starts with a clean loss count.
    assert engine._mcx_entry_discipline_gate(datetime(2026, 12, 14, 20, 0, tzinfo=IST), [])[0] == ""


def test_flatten_starts_30_minutes_before_close():
    for d, close_t in ((date(2026, 7, 15), time(23, 30)), (date(2026, 12, 14), time(23, 55))):
        w = get_active_mcx_session_windows(d)
        assert w["market_close"] == close_t
        gap = datetime.combine(d, w["market_close"]) - datetime.combine(d, w["intraday_flatten"])
        assert gap == timedelta(minutes=30)
        assert w["entry_cutoff"] < w["intraday_flatten"]


# ---------------------------------------------------------------------------
# Zerodha <-> Angel contract mapping
# ---------------------------------------------------------------------------

class _FakeData:
    """Angel-like provider that only knows Angel's own contract name."""

    ANGEL = "SILVERMIC27FEB26FUT"

    def __init__(self, expiry: date):
        self.expiry = expiry
        self.asked: list[str] = []

    def resolve_active_mcx_futures(self, roots, min_days_to_expiry=5, as_of=None):
        return {r: replace(_inst(self.ANGEL), expiry_date=self.expiry) for r in roots}

    def _quote(self, symbol):
        known = symbol == self.ANGEL
        return Quote(symbol=symbol, exchange="MCX", last_price=171000.0 if known else 0.0, bid=170990.0 if known else 0.0,
                     ask=171010.0 if known else 0.0, volume=1, timestamp=datetime.now(IST), is_fresh=known)

    def get_quote(self, symbol, exchange="MCX"):
        self.asked.append(symbol)
        return self._quote(symbol)

    def get_quotes_batch(self, symbols, exchange="MCX"):
        self.asked.extend(symbols)
        return {s: self._quote(s) for s in symbols}

    def get_historical(self, symbol, interval, from_dt, to_dt, exchange="MCX"):
        self.asked.append(symbol)
        return [Candle(datetime.now(IST), 1, 1, 1, 1, 1)] if symbol == self.ANGEL else []

    def get_instrument_info(self, symbol, exchange=None):
        return _inst(symbol)

    def resolve_token(self, symbol, exchange="MCX"):
        return "451669" if symbol == self.ANGEL else ""


def _hybrid(data_expiry: date) -> tuple[HybridBrokerAdapter, _FakeData]:
    exec_broker = MagicMock()
    exec_broker.resolve_active_mcx_futures.return_value = {
        "SILVERMIC": replace(_inst(SYM), expiry_date=date(2026, 2, 27))
    }
    data = _FakeData(data_expiry)
    return HybridBrokerAdapter(data_provider=data, execution_broker=exec_broker), data


def test_hybrid_translates_zerodha_symbol_to_angel_symbol_for_data():
    hybrid, data = _hybrid(date(2026, 2, 27))
    resolved = hybrid.resolve_active_mcx_futures(["SILVERMIC"])
    assert resolved["SILVERMIC"].symbol == SYM  # the engine and orders keep Zerodha's name

    q = hybrid.get_quote(SYM)
    assert q.is_fresh and q.symbol == SYM and q.ask == 171010.0
    batch = hybrid.get_quotes_batch([SYM])
    assert batch[SYM].is_fresh and batch[SYM].symbol == SYM
    assert len(hybrid.get_historical(SYM, "5minute", datetime.now(IST) - timedelta(days=1), datetime.now(IST))) == 1
    assert set(data.asked) == {_FakeData.ANGEL}  # Angel is never asked for Zerodha's name


def test_hybrid_refuses_symbol_when_contract_expiries_differ():
    hybrid, _ = _hybrid(date(2026, 4, 30))  # data feed resolved a different month
    assert hybrid.resolve_active_mcx_futures(["SILVERMIC"]) == {}
    assert hybrid._data_symbol_map == {}


def test_angel_dated_contract_token_is_cached_and_no_fake_defaults():
    assert not any(k.startswith(("SILVER", "GOLD")) for k in DEFAULT_ANGEL_TOKENS)
    prov = AngelDataProvider()
    prov._smart_api, prov._auth_token = MagicMock(), "jwt"
    prov._smart_api.searchScrip.return_value = {
        "status": True, "data": [{"tradingsymbol": "SILVERMIC27FEB26FUT", "symboltoken": "451669"}]
    }
    assert prov.resolve_token("SILVERMIC27FEB26FUT", "MCX") == "451669"
    assert prov.resolve_token("SILVERMIC27FEB26FUT", "MCX") == "451669"
    assert prov._smart_api.searchScrip.call_count == 1
    # An unknown contract fails closed instead of falling back to a placeholder token.
    prov._smart_api.searchScrip.return_value = {"status": True, "data": []}
    assert prov.resolve_token("SILVERMIC26FEBFUT", "MCX") == ""


# ---------------------------------------------------------------------------
# Dashboard operator token
# ---------------------------------------------------------------------------

def test_dashboard_does_not_leak_operator_token_to_remote_visitors(tmp_path):
    engine, _ = _engine(tmp_path)
    cfg = engine.config
    object.__setattr__(cfg.dashboard, "host", "0.0.0.0")
    client = create_app(engine, cfg, engine.journal).test_client()
    token = "apex3_secure_operator_token"  # value used by the app under pytest
    remote = {"REMOTE_ADDR": "203.0.113.9"}

    anon = client.get("/", environ_base=remote)
    assert anon.status_code == 200 and token not in anon.get_data(as_text=True)
    assert client.get("/?token=wrong", environ_base=remote).get_data(as_text=True).count(token) == 0
    assert token in client.get(f"/?token={token}", environ_base=remote).get_data(as_text=True)
    assert client.get("/api/status", environ_base=remote).status_code == 401
    assert client.post("/api/pause", json={"pause": False}, environ_base=remote).status_code == 401


def test_set_token_rejects_env_injection(tmp_path):
    engine, _ = _engine(tmp_path)
    client = create_app(engine, engine.config, engine.journal).test_client()
    r = client.post("/api/set_token", json={"access_token": "abc\nLIVE_TRADING_ENABLED=true"},
                    headers={"Origin": "http://127.0.0.1:5000"})
    assert r.status_code == 400


# ---------------------------------------------------------------------------
# Late start: engine switched on at 09:52 IST, paper mode, end to end
# ---------------------------------------------------------------------------

def _bar(ts, o, h, l, c, v=1000):
    return Candle(timestamp=ts, open=o, high=h, low=l, close=c, volume=v, is_complete=True)


def _late_start_candles(day: date) -> list[Candle]:
    candles: list[Candle] = []
    prev = datetime.combine(day - timedelta(days=1), time(18, 0), tzinfo=IST)
    for i in range(60):  # prior-evening context: quiet drift so ATR/EMA are defined
        base = 170_000.0 + (i % 5) * 10
        candles.append(_bar(prev + timedelta(minutes=5 * i), base, base + 120, base - 120, base + 5))
    t0 = datetime.combine(day, time(9, 0), tzinfo=IST)
    # Opening range 09:00-09:15: 170,000 - 170,300
    candles += [
        _bar(t0, 170_100, 170_300, 170_000, 170_200),
        _bar(t0 + timedelta(minutes=5), 170_200, 170_280, 170_050, 170_150),
        _bar(t0 + timedelta(minutes=10), 170_150, 170_290, 170_080, 170_250),
    ]
    # 09:15-09:45: grind higher inside/just above the range
    px = 170_250.0
    for k in range(3, 9):
        candles.append(_bar(t0 + timedelta(minutes=5 * k), px, px + 60, px - 60, px + 20))
        px += 20
    # 09:45-09:50 breakout bar: wide range, closes at the high, 3x volume
    candles.append(_bar(t0 + timedelta(minutes=45), px, 170_570, px - 20, 170_560, v=3500))
    return candles


def test_late_start_at_0952_takes_fresh_breakout_and_protects_it(tmp_path):
    engine, broker = _engine(tmp_path, capital=150_000.0)
    day = date(2026, 12, 14)
    now = datetime.combine(day, time(9, 52), tzinfo=IST)
    broker._fixture_candles[SYM] = _late_start_candles(day)
    broker._fixture_quotes[SYM] = Quote(
        symbol=SYM, exchange="MCX", last_price=170_570.0, bid=170_565.0, ask=170_575.0,
        volume=5000, timestamp=now, is_fresh=True,
    )

    backfill = engine.reconcile_and_backfill_late_start(now)
    assert SYM in backfill["rebuilt_opening_ranges"]
    assert engine.opening_ranges[SYM].high == 170_300.0 and engine.opening_ranges[SYM].low == 170_000.0

    decisions = engine.evaluate_step(now)
    entered = [d for d in decisions if "ENTRY_SUBMITTED" in d.reason_codes]
    assert entered, [(d.reason_codes, d.explanation) for d in decisions]
    assert entered[0].decision == Decision.PROPOSED_LONG

    pos = engine.state_machine.positions[SYM]
    assert pos.phase == PositionPhase.OPEN_PROTECTED and pos.quantity == 1
    # Entry is priced to cross the spread at the live ask, not parked inside it at close + 1 tick.
    entry_order = broker.get_order_status(pos.entry_order_id)
    assert entry_order.request.order_type == OrderType.LIMIT and entry_order.request.price == 170_575.0
    # A stop-limit order rests at the broker, below entry, for the filled quantity.
    sl = broker.get_order_status(pos.protective_order_id)
    assert sl.status == OrderStatus.TRIGGER_PENDING and sl.request.order_type == OrderType.SL
    assert sl.request.side == Side.SELL and sl.request.quantity == 1
    assert sl.request.price < sl.request.trigger_price < pos.average_entry
    # The same R multiple is used whether the entry fills instantly or after resting.
    r = pos.average_entry - pos.initial_stop_price
    assert pos.target_price == pytest.approx(pos.average_entry + 4.5 * r, abs=1.0)

    # Same bar, next loop tick: no second entry.
    orders_before = len(broker.get_orders())
    engine.evaluate_step(now + timedelta(seconds=3))
    assert len(broker.get_orders()) == orders_before


def test_late_start_skips_breakout_that_already_ran_away(tmp_path):
    engine, broker = _engine(tmp_path, capital=150_000.0)
    day = date(2026, 12, 14)
    now = datetime.combine(day, time(9, 52), tzinfo=IST)
    broker._fixture_candles[SYM] = _late_start_candles(day)
    # Price is already 0.4% above the signal close: beyond the 0.15% slippage cap.
    broker._fixture_quotes[SYM] = Quote(
        symbol=SYM, exchange="MCX", last_price=171_250.0, bid=171_245.0, ask=171_255.0,
        volume=5000, timestamp=now, is_fresh=True,
    )
    engine.reconcile_and_backfill_late_start(now)
    decisions = engine.evaluate_step(now)
    assert not [d for d in decisions if "ENTRY_SUBMITTED" in d.reason_codes]
    assert any("ENTRY_SLIPPAGE_EXCEEDED" in d.reason_codes for d in decisions)
    assert SYM not in engine.state_machine.positions or engine.state_machine.positions[SYM].quantity == 0
