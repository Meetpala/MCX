import pickle
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(".").resolve()
sys.path.insert(0, str(ROOT))

from apex3.config import SignalConfig, StopsConfig
from apex3.indicators.atr import compute_atr
from apex3.indicators.ema import compute_ema
from apex3.models import Candle, Decision, InstrumentInfo, PositionState, Quote, Side
from apex3.strategy.regime import MarketRegime, calculate_session_anchored_vwap
from apex3.strategy.risk import get_mcx_lot_multiplier
from apex3.strategy.signal import build_opening_range, evaluate_aurum_signal, is_us_dst
from apex3.strategy.sizer import calculate_mcx_intraday_charges
from apex3.strategy.trail import (
    calculate_initial_stop,
    calculate_target_price,
    evaluate_progressive_ratchet,
)

IST = ZoneInfo("Asia/Kolkata")
data = pickle.load(open("data/mcx_5m_cache.pkl", "rb"))
candles = [c for c in data["SILVERMIC"]["candles"] if getattr(c, "is_complete", True)]
sym = data["SILVERMIC"]["symbol"]
mult = get_mcx_lot_multiplier("SILVERMIC")
inst = InstrumentInfo(symbol=sym, exchange="MCX", tick_size=1.0, lot_multiplier=mult)
stops_cfg = StopsConfig(trail_enabled=True, target_r=4.5)
sig_cfg = SignalConfig(max_spread_bps=25.0)

by_day = defaultdict(list)
for c in candles:
    by_day[c.timestamp.astimezone(IST).date()].append(c)
days = sorted(by_day)

def run_sim(mode="A"):
    # mode A: Only SELL
    # mode B: SELL (all playbooks) + BUY (ONLY SWEEP_RECLAIM, no breakout top chasing)
    trades = []
    min_sp, max_sp = 0.0018, 0.0045
    
    for d in days:
        if d.weekday() >= 5:
            continue
        bars = by_day[d]
        if len(bars) < 15:
            continue
        
        # Dual session: Morning (09:00-16:40) and COMEX (17:00-23:10)
        sessions = [
            ("MORNING", time(9, 15), time(9, 45), time(11, 30), time(16, 40)),
            ("COMEX", time(17, 0), time(17, 30), time(22, 15), time(23, 10)),
        ]
        
        for sess_name, or_start, or_end, entry_deadline, sess_end in sessions:
            if mode == "A" and sess_name == "COMEX":
                # Option A uses primary morning focus
                pass
            
            # Build opening range for this session
            or_bars = [b for b in bars if or_start <= b.timestamp.astimezone(IST).time() <= or_end]
            if len(or_bars) < 3:
                continue
            or_high = max(b.high for b in or_bars)
            or_low = min(b.low for b in or_bars)
            
            active_pos = None
            sess_trades = 0
            
            for i, bar in enumerate(bars):
                bt = bar.timestamp.astimezone(IST).time()
                if bt < or_end or bt > sess_end:
                    continue
                
                # Update / check active position
                if active_pos is not None:
                    # In-bar stop/trail/target evaluation
                    # Check stop
                    hit_stop = False
                    hit_target = False
                    exit_px = 0.0
                    reason = ""
                    
                    side = active_pos["side"]
                    entry_px = active_pos["entry_px"]
                    stop_px = active_pos["stop_px"]
                    target_px = active_pos["target_px"]
                    r_rs = active_pos["r_rs"]
                    
                    # Evaluate progressive ratchet
                    # Check if high/low touched trailing levels
                    curr_quote = Quote(symbol=sym, exchange="MCX", last_price=bar.close, bid=bar.close-1, ask=bar.close+1, volume=bar.volume, timestamp=bar.timestamp)
                    pos_state = PositionState(
                        symbol=sym, side=Side.BUY if side == "BUY" else Side.SELL,
                        quantity=1, entry_price=entry_px, current_price=bar.close,
                        stop_loss=stop_px, target=target_px, initial_risk=r_rs,
                        highest_price=max(active_pos["highest"], bar.high),
                        lowest_price=min(active_pos["lowest"], bar.low),
                        r_multiple=(bar.close - entry_px)/r_rs if side == "BUY" else (entry_px - bar.close)/r_rs
                    )
                    active_pos["highest"] = pos_state.highest_price
                    active_pos["lowest"] = pos_state.lowest_price
                    
                    ratchet_dec, new_stop, r_mult = evaluate_progressive_ratchet(pos_state, curr_quote, stops_cfg)
                    if new_stop is not None:
                        if side == "BUY" and new_stop > active_pos["stop_px"]:
                            active_pos["stop_px"] = new_stop
                        elif side == "SELL" and new_stop < active_pos["stop_px"]:
                            active_pos["stop_px"] = new_stop
                    
                    # Now check bar extreme hit
                    if side == "BUY":
                        if bar.low <= active_pos["stop_px"]:
                            exit_px = active_pos["stop_px"]
                            reason = "TRAIL" if active_pos["stop_px"] > entry_px else "STOP"
                            hit_stop = True
                        elif bar.high >= target_px:
                            exit_px = target_px
                            reason = "TARGET"
                            hit_target = True
                    else:
                        if bar.high >= active_pos["stop_px"]:
                            exit_px = active_pos["stop_px"]
                            reason = "TRAIL" if active_pos["stop_px"] < entry_px else "STOP"
                            hit_stop = True
                        elif bar.low <= target_px:
                            exit_px = target_px
                            reason = "TARGET"
                            hit_target = True
                    
                    if hit_stop or hit_target or bt >= sess_end:
                        if not (hit_stop or hit_target):
                            exit_px = bar.close
                            reason = "FLAT"
                        
                        gross = (exit_px - entry_px)*mult if side == "BUY" else (entry_px - exit_px)*mult
                        chg = calculate_mcx_intraday_charges(entry_px, exit_px, 1, "SILVERMIC", mult)
                        trades.append({
                            "day": d, "sess": sess_name, "side": side,
                            "entry_px": entry_px, "exit_px": exit_px,
                            "gross": gross, "charges": chg, "net": gross - chg,
                            "reason": reason, "playbook": active_pos["playbook"]
                        })
                        active_pos = None
                        sess_trades += 1
                        if sess_trades >= 1:
                            break
                        continue
                
                # Check for entry if flat and before entry deadline
                if active_pos is None and sess_trades == 0 and bt <= entry_deadline and i + 1 < len(bars):
                    # compute indicators on bars up to i
                    sub_bars = bars[:i+1]
                    closes = [b.close for b in sub_bars]
                    vwap, _ = calculate_session_anchored_vwap(sub_bars)
                    
                    # Signal check
                    # Breakout Long
                    signal_side = None
                    playbook = None
                    
                    if bar.close > or_high and bar.close > vwap:
                        signal_side = "BUY"
                        playbook = "BREAKOUT"
                    elif bar.close < or_low and bar.close < vwap:
                        signal_side = "SELL"
                        playbook = "BREAKOUT"
                    elif bar.low < or_low and bar.close > or_low and bar.close > vwap:
                        signal_side = "BUY"
                        playbook = "SWEEP_RECLAIM"
                    elif bar.high > or_high and bar.close < or_high and bar.close < vwap:
                        signal_side = "SELL"
                        playbook = "SWEEP_RECLAIM"
                    
                    if signal_side is None:
                        continue
                    
                    # Filtering rules per mode
                    if mode == "A":
                        # Option A: SELL only
                        if signal_side != "SELL":
                            continue
                    elif mode == "B":
                        # Option B: SELL (all) + BUY (ONLY SWEEP_RECLAIM)
                        if signal_side == "BUY" and playbook != "SWEEP_RECLAIM":
                            continue
                    
                    # Check volume expansion
                    vols = [b.volume for b in sub_bars]
                    vol_sma = sum(vols[-20:]) / max(1, len(vols[-20:]))
                    if bar.volume < 1.1 * vol_sma:
                        continue
                    
                    # Stop sizing
                    next_bar = bars[i+1]
                    entry_px = next_bar.open
                    atrs = compute_atr([b.high for b in sub_bars], [b.low for b in sub_bars], [b.close for b in sub_bars], 14)
                    atr = atrs[-1] if atrs else entry_px * 0.003
                    stop_dist = max(entry_px * min_sp, min(entry_px * max_sp, 1.5 * atr))
                    
                    if signal_side == "BUY":
                        stop_px = entry_px - stop_dist
                        target_px = entry_px + (stop_dist * 4.5)
                    else:
                        stop_px = entry_px + stop_dist
                        target_px = entry_px - (stop_dist * 4.5)
                    
                    r_rs = abs(entry_px - stop_px) * mult
                    active_pos = {
                        "side": signal_side, "entry_px": entry_px, "stop_px": stop_px,
                        "target_px": target_px, "r_rs": r_rs, "playbook": playbook,
                        "highest": entry_px, "lowest": entry_px
                    }
    return trades

tr_a = run_sim("A")
tr_b = run_sim("B")

for name, trs in [("OPTION A: SELL ONLY", tr_a), ("OPTION B: SELL + BUY SWEEP & COMEX", tr_b)]:
    n = len(trs)
    if n == 0:
        continue
    wins = [t for t in trs if t["net"] > 0]
    gross = sum(t["gross"] for t in trs)
    fees = sum(t["charges"] for t in trs)
    net = sum(t["net"] for t in trs)
    win_rate = len(wins) / n * 100
    
    # max drawdown
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in trs:
        cum += t["net"]
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > max_dd:
            max_dd = dd
            
    gross_win = sum(t["gross"] for t in trs if t["gross"] > 0)
    gross_loss = abs(sum(t["gross"] for t in trs if t["gross"] < 0))
    pf = gross_win / gross_loss if gross_loss > 0 else 99.0
    
    print(f"=== {name} ===")
    print(f"Total Trades : {n} (Wins: {len(wins)}, Losses: {n - len(wins)}, WinRate: {win_rate:.1f}%)")
    print(f"Gross P&L    : Rs {gross:+,.2f}")
    print(f"Fees/Taxes   : Rs {fees:,.2f} ({fees/max(1, gross)*100:.1f}% friction)")
    print(f"Net Realized : Rs {net:+,.2f} (ROI on 30k: {net/30000*100:.1f}%)")
    print(f"Profit Factor: {pf:.2f}")
    print(f"Max Drawdown : Rs {max_dd:,.2f}")
    
    by_side = defaultdict(list)
    for t in trs:
        by_side[t["side"]].append(t)
    for s, st in by_side.items():
        s_net = sum(x["net"] for x in st)
        s_wins = len([x for x in st if x["net"] > 0])
        print(f"  {s}: n={len(st)} | Wins={s_wins} | Net=Rs {s_net:+,.2f}")
    print()
