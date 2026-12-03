"""AURIX - backtest

ตัวอย่าง:
  python backtest.py --synthetic                                   # ทดสอบว่าโค้ดทำงาน (ข้อมูลสังเคราะห์ ไม่ใช่ผลจริง)
  python backtest.py --exchange binance --symbol BTC/USDT --days 730
  python backtest.py --csv XAUUSD_M15.csv --server-offset 0 --spread 0.25 --fee-pct 0 --slip-pct 0.005
     (CSV: คอลัมน์แรกเป็นเวลา (ms หรือวันที่) ตามด้วย open,high,low,close)
"""
import argparse

import numpy as np
import pandas as pd

from smc import CFG, Engine, cost_r, flip, prep


# ------------------------------------------------------------------ data
def to_df(rows):
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df.index = pd.to_datetime(df.pop("ts"), unit="ms")
    return df


def fetch_ohlcv(exchange_id, symbol, timeframe, since_ms):
    """ดึงแท่งเทียนต่อเนื่องจนถึงปัจจุบัน (แต่ละเอ็กซ์เชนให้ต่อครั้งไม่เท่ากัน จึงไม่เดาจากขนาด batch)"""
    import ccxt
    ex = getattr(ccxt, exchange_id)({"enableRateLimit": True})
    tf_ms = int(ex.parse_timeframe(timeframe) * 1000)
    now_ms = int(ex.milliseconds())
    rows, since = [], since_ms
    while since < now_ms:
        batch = ex.fetch_ohlcv(symbol, timeframe, since=since)
        if not batch:
            break
        rows += batch
        nxt = batch[-1][0] + tf_ms
        if nxt <= since:
            break
        since = nxt
    df = to_df(rows)
    df = df[~df.index.duplicated()].sort_index()
    expect = max((now_ms - since_ms) // tf_ms, 1)
    cov = len(df) / expect
    print(f"[data] {exchange_id} {symbol} {timeframe}: {len(df)} แท่ง ({cov:.0%} ของที่ควรมี)"
          + (f" {df.index[0]} → {df.index[-1]}" if len(df) else ""))
    if cov < 0.9:
        print("⚠ ข้อมูลไม่ครบ ผลที่ได้ใช้ไม่ได้ ลองเปลี่ยนเอ็กซ์เชนหรือใช้ --csv")
    return df


def resample_h4(m15, server_offset=0):
    """รวมเป็น H4 ให้ขอบแท่งตรงกับกราฟโบรกเกอร์ (เริ่มที่ 00:00 เวลาเซิร์ฟเวอร์)"""
    return (m15.resample("4h", offset=pd.Timedelta(hours=(-server_offset) % 4))
            .agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna())


def make_synthetic(days=150, seed=7):
    rng = np.random.default_rng(seed)
    n = days * 1440
    drift = np.repeat(rng.normal(0, 0.00002, n // 2880 + 1), 2880)[:n]
    price = 30000 * np.exp(np.cumsum(drift + rng.normal(0, 0.0004, n)))
    p = price.reshape(-1, 15)
    idx = pd.date_range("2024-01-01", periods=len(p), freq="15min")
    return pd.DataFrame({"open": p[:, 0], "high": p.max(1), "low": p.min(1), "close": p[:, -1]}, index=idx)


def add_data_args(ap):
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--csv")
    ap.add_argument("--exchange", default="binance")
    ap.add_argument("--symbol", default="BTC/USDT")
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--server-offset", type=int, default=0,
                    help="เวลาเซิร์ฟเวอร์โบรกเกอร์ = UTC + ค่านี้ (XM ตอนนี้ +2, IUX/Exness 0) "
                         "ใช้ตัดวัน PDH/PDL; ถ้าใช้ --csv จาก MT5 จะใช้แปลงเวลาในไฟล์เป็น UTC ด้วย")
    ap.add_argument("--fee-pct", type=float, default=CFG["fee_pct"], help="ค่าธรรมเนียมต่อด้าน (%%)")
    ap.add_argument("--slip-pct", type=float, default=CFG["slip_pct"], help="slippage ต่อด้าน (%%)")
    ap.add_argument("--spread", type=float, default=CFG["spread"], help="สเปรดเป็นหน่วยราคา")
    ap.add_argument("--max-cost-r", type=float, default=None, help="ตัดสัญญาณที่ต้นทุน > ค่านี้ (หน่วย R)")


def read_csv_any(path):
    """อ่าน CSV ได้ 3 แบบ คืน DataFrame index=เวลา (ยังเป็นเวลาเซิร์ฟเวอร์) คอลัมน์ open/high/low/close
    1) MT5 Export Bars (tab, หัว <DATE> <TIME> <OPEN> ...)  2) MT4 History Center (comma, ไม่มีหัว, วันที่ 2024.01.02,เวลา 01:00)
    3) แบบเดิม: คอลัมน์แรกเป็นเวลา (ms หรือวันที่) ตามด้วย open,high,low,close"""
    raw = pd.read_csv(path, sep=None, engine="python")
    cols = [str(c).strip().strip("<>").lower() for c in raw.columns]
    if "date" in cols and "time" in cols:                                  # MT5
        raw.columns = cols
        ts = pd.to_datetime(raw["date"].astype(str).str.replace(".", "-", regex=False) + " " + raw["time"].astype(str))
        out = raw[["open", "high", "low", "close"]]
    elif len(raw.columns) >= 6 and str(raw.columns[0]).count(".") == 2:   # MT4 ไม่มีหัวตาราง (แถวแรกกลายเป็นหัว)
        raw = pd.read_csv(path, header=None)
        ts = pd.to_datetime(raw[0].astype(str).str.replace(".", "-", regex=False) + " " + raw[1].astype(str))
        out = raw[[2, 3, 4, 5]].set_axis(["open", "high", "low", "close"], axis=1)
    else:                                                                  # แบบเดิม
        raw.columns = cols
        t = raw.iloc[:, 0]
        ts = pd.to_datetime(t, unit="ms") if pd.api.types.is_numeric_dtype(t) else pd.to_datetime(t)
        out = raw[["open", "high", "low", "close"]]
    out = out.astype(float)
    out.index = pd.DatetimeIndex(ts)
    return out


def load(a):
    if a.synthetic:
        print("** ข้อมูลสังเคราะห์: ใช้ตรวจว่าโค้ดทำงาน ผลที่ได้ไม่ได้บอกอะไรเกี่ยวกับตลาดจริง **")
        m15 = make_synthetic()
        return m15, resample_h4(m15)
    if a.csv:
        raw = read_csv_any(a.csv)
        raw.index = raw.index - pd.Timedelta(hours=a.server_offset)      # เวลาเซิร์ฟเวอร์ -> UTC
        m15 = prep(raw)
        return m15, resample_h4(m15, a.server_offset)
    since = int((pd.Timestamp.now("UTC") - pd.Timedelta(days=a.days)).timestamp() * 1000)
    return (fetch_ohlcv(a.exchange, a.symbol, "15m", since),
            fetch_ohlcv(a.exchange, a.symbol, "4h", since - 30 * 86400 * 1000))


def cfg_from(a):
    return {"server_utc_offset": a.server_offset, "fee_pct": a.fee_pct, "slip_pct": a.slip_pct, "spread": a.spread,
            "max_cost_r": a.max_cost_r}


# ------------------------------------------------------------------ simulate
def simulate(mk, s, cfg):
    h, l, c, n = mk.h, mk.l, mk.c, mk.n
    risk = s.entry - s.sl
    fill = None
    for t in range(s.i + 1, min(s.valid_until + 1, n)):
        if l[t] <= s.entry:
            fill = t
            if l[t] <= s.sl:                       # เข้าแล้วโดน SL ในแท่งเดียว (ถือว่าแพ้)
                return dict(res="loss", R=-1.0, end=t, fill=t)
            break
    if fill is None:
        return dict(res="cancel", R=0.0, end=min(s.valid_until, n - 1), fill=None)
    last = min(fill + cfg["max_hold_bars"], n - 1)
    for t in range(fill + 1, last + 1):
        if l[t] <= s.sl:                           # SL ก่อน TP ถ้าแท่งเดียวชนทั้งคู่ (ระวังไว้ก่อน)
            return dict(res="loss", R=-1.0, end=t, fill=fill)
        if h[t] >= s.tp:
            return dict(res="win", R=s.rr, end=t, fill=fill)
    if last == n - 1 and fill + cfg["max_hold_bars"] > n - 1:
        return dict(res="open", R=0.0, end=n - 1, fill=fill)
    return dict(res="timeout", R=(c[last] - s.entry) / risk, end=last, fill=fill)


NEUTRAL = {"PDL": "PD", "ASIA-L": "ASIA", "EQL": "EQ", "SWL": "SW"}   # ไม่แยกฝั่ง BUY/SELL


def run(eng, start=100):
    """คืน (ตารางเทรด, รายละเอียด[(สัญญาณราคาจริง, ผลจำลอง)])"""
    trades, details, i, n = [], [], start, eng.buy.n
    while i < n - 1:
        r = eng.detect_raw(i)
        if not r:
            i += 1
            continue
        s, mk = r
        out = simulate(mk, s, eng.cfg)
        if out["res"] == "open":
            break
        out["R_gross"] = out["R"]
        out["cost_R"] = 0.0 if out["res"] == "cancel" else cost_r(s, eng.cfg)
        out["R"] = out["R_gross"] - out["cost_R"] if out["res"] != "cancel" else 0.0
        trades.append(dict(ts=s.ts, dir=s.dir, sweep=NEUTRAL.get(s.sweep_name, s.sweep_name), score=s.score,
                           fvg=s.checks["FVG∩OB"], rr_plan=round(s.rr, 2), res=out["res"],
                           R=out["R"], R_gross=out["R_gross"], hour=s.ts.hour))
        details.append((s if s.dir == "BUY" else flip(s), out))
        i = out["end"] + 1
    return pd.DataFrame(trades), details


# ------------------------------------------------------------------ report
def session(h):
    return "Asia 00-07" if h < 7 else "London 07-13" if h < 13 else "NewYork 13-21" if h < 21 else "Late 21-24"


def stats(df):
    w, lo = df[df.R > 0].R.sum(), -df[df.R < 0].R.sum()
    eq = df.R.cumsum()
    return pd.Series(dict(
        trades=len(df), win_rate=round((df.R > 0).mean() * 100, 1), avg_R=round(df.R.mean(), 2),
        profit_factor=round(w / lo, 2) if lo else np.inf, total_R=round(df.R.sum(), 1),
        max_dd_R=round((eq.cummax() - eq).max(), 1)))


def report(tr):
    t = tr[tr.res != "cancel"]
    print(f"\nสัญญาณทั้งหมด {len(tr)} | ไม่ถูกเติม(ยกเลิก) {len(tr) - len(t)} | เทรดจริงในแบ็คเทสต์ {len(t)}")
    if t.empty:
        return
    print(f"ก่อนหักต้นทุน total_R = {t.R_gross.sum():.1f} | หลังหักค่าธรรมเนียม+slippage+สเปรด total_R = {t.R.sum():.1f}")
    print("\n[ผลหลังหักต้นทุน]")
    print(stats(t).to_string())
    for col in ("dir", "sweep", "score"):
        print(f"\n--- แยกตาม {col}")
        print(t.groupby(col).apply(stats, include_groups=False).to_string())
    print("\n--- แยกตามเซสชัน (UTC)")
    print(t.groupby(t.hour.map(session)).apply(stats, include_groups=False).to_string())
    if len(t) < 30:
        print("\n⚠ ไม้น้อยกว่า 30 สถิติยังไม่น่าเชื่อถือ อย่าสรุปจากตัวเลขนี้")
    else:
        print("\nหมายเหตุ: กลุ่มย่อยที่มีไม้ไม่ถึงราว 100 ไม้ อย่าใช้ตัดสินใจ ตัวเลขแกว่งตามโชคได้มาก")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    add_data_args(ap)
    a = ap.parse_args()
    m15, h4 = load(a)
    tr, _ = run(Engine(m15, h4, cfg_from(a)))
    report(tr)
