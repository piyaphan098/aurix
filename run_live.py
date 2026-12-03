"""AURIX - รันทุก 15 นาที (เช่น GitHub Actions / cron): ตรวจสัญญาณจากแท่งที่เพิ่งปิด แล้วส่ง Telegram

ตัวแปรแวดล้อม:
  TELEGRAM_TOKEN, TELEGRAM_CHAT_ID   (จำเป็น ถ้าไม่ตั้งจะแค่พิมพ์ออกหน้าจอ)
  SYMBOL (BTC/USDT)  DISPLAY_NAME (BTCUSDT)  EXCHANGE (binance)
  SOURCE = ccxt (ค่าเริ่มต้น) | yfinance (ใช้กับทอง: SYMBOL=XAUUSD=X)
  SERVER_OFFSET (เวลาเซิร์ฟเวอร์โบรกเกอร์ = UTC + ค่านี้ ใช้ตัดวัน/ขอบแท่ง H4, IUX/Exness = 0)
"""
import json
import os
import pathlib

import pandas as pd

from backtest import fetch_ohlcv, resample_h4
from notify import message, render, send_telegram
from smc import Engine

SYMBOL = os.getenv("SYMBOL", "BTC/USDT")
DISPLAY = os.getenv("DISPLAY_NAME", SYMBOL.replace("/", ""))
EXCHANGE = os.getenv("EXCHANGE", "binance")
STATE = pathlib.Path(os.getenv("STATE_FILE", "state.json"))
SOURCE = os.getenv("SOURCE", "ccxt")
SERVER_OFFSET = int(os.getenv("SERVER_OFFSET", "0"))
NOTE = "⚠ กฎยังไม่ผ่านแบ็คเทสต์หลังหักต้นทุน ใช้ฝึกบนบัญชีเดโมเท่านั้น"
LOG_FILE = pathlib.Path(os.getenv("LOG_FILE", f"docs/data/{DISPLAY}.json"))   # หน้าเว็บ GitHub Pages อ่านไฟล์นี้
PAGES_URL = os.getenv("PAGES_URL", "")
LOG_KEEP = 300


def normalize_yf(df):
    """ผลของ yfinance -> DataFrame open/high/low/close เวลา UTC แบบไม่มี timezone"""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
    idx = pd.DatetimeIndex(df.index)
    df.index = (idx.tz_convert("UTC") if idx.tz is not None else idx).tz_localize(None)
    return df[~df.index.duplicated()].sort_index()


def fetch_yf(symbol):
    import yfinance as yf
    raw = yf.download(symbol, period="59d", interval="15m", progress=False, auto_adjust=False)
    df = normalize_yf(raw)
    print(f"[data] yfinance {symbol} 15m: {len(df)} แท่ง"
          + (f" แท่งล่าสุด {df.index[-1]} UTC" if len(df) else ""))
    if len(df) < 500:
        raise SystemExit("ข้อมูลจาก yfinance น้อยเกินไป (อาจโดนจำกัดหรือตลาดปิด) ข้ามรอบนี้")
    return df


def closed_only(df, minutes):
    now = pd.Timestamp.now("UTC").tz_localize(None)
    return df[df.index + pd.Timedelta(minutes=minutes) <= now]


def load_state():
    """รองรับไฟล์เก่า (list ของคีย์) และแบบใหม่ {"sent": [...], "pending": [...]}"""
    if not STATE.exists():
        return set(), []
    raw = json.loads(STATE.read_text())
    if isinstance(raw, list):
        return set(raw), []
    return set(raw.get("sent", [])), list(raw.get("pending", []))


def save_state(sent, pending):
    STATE.write_text(json.dumps({"sent": sorted(sent)[-50:], "pending": pending}))


def load_log():
    try:
        return json.loads(LOG_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def save_log(log):
    """เขียนเฉพาะเมื่อเนื้อหาเปลี่ยน (กัน commit ทุก 15 นาทีโดยไม่จำเป็น)"""
    text = json.dumps(log[-LOG_KEEP:], ensure_ascii=False, indent=1)
    if LOG_FILE.exists() and LOG_FILE.read_text(encoding="utf-8") == text:
        return
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    LOG_FILE.write_text(text, encoding="utf-8")


def log_signal(log, key, s, name):
    if any(e["key"] == key for e in log):
        return
    log.append(dict(key=key, name=name, ts=s.ts.isoformat(), dir=s.dir, sweep=s.sweep_name, score=int(s.score),
                    entry=round(float(s.entry), 2), sl=round(float(s.sl), 2), tp=round(float(s.tp), 2),
                    rr=round(float(s.rr), 1), status="pending", R_gross=None, resolved=None))


def log_result(log, key, res, r):
    for e in log:
        if e["key"] == key:
            e["status"], e["R_gross"] = res, round(float(r), 3)
            e["resolved"] = pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve(p, m15, valid_bars, max_hold=200):
    """ตัดสินผลของสัญญาณที่ส่งไปแล้ว จากแท่งที่ปิดแล้วเท่านั้น ใช้กติกาเดียวกับแบ็คเทสต์
    (รอเติมที่ Entry ภายใน valid_bars แท่ง, ถ้าแท่งเดียวชนทั้ง SL และ TP ถือว่า SL ก่อน)
    คืน None ถ้ายังไม่จบ มิฉะนั้น (res, R_gross) โดย res = win | loss | cancel | timeout
    R เป็นของแผนก่อนหักต้นทุน และคำนวณจากแท่งของแหล่งข้อมูลนี้ ไม่ใช่ออเดอร์จริง"""
    buy = p["dir"] == "BUY"
    bars = m15[m15.index >= pd.Timestamp(p["ts"])]
    entry, sl, tp = p["entry"], p["sl"], p["tp"]
    risk = abs(entry - sl)
    hit_sl = (lambda r: r.low <= sl) if buy else (lambda r: r.high >= sl)
    hit_tp = (lambda r: r.high >= tp) if buy else (lambda r: r.low <= tp)
    touch = (lambda r: r.low <= entry) if buy else (lambda r: r.high >= entry)
    fill = None
    for k in range(min(valid_bars, len(bars))):
        r = bars.iloc[k]
        if touch(r):
            if hit_sl(r):
                return "loss", -1.0
            fill = k
            break
    if fill is None:
        return ("cancel", 0.0) if len(bars) >= valid_bars else None
    after = bars.iloc[fill + 1: fill + 1 + max_hold]
    for _, r in after.iterrows():
        if hit_sl(r):
            return "loss", -1.0
        if hit_tp(r):
            return "win", float(p["rr"])
    if len(after) >= max_hold:
        last = after.close.iloc[-1]
        return "timeout", float((last - entry) / risk if buy else (entry - last) / risk)
    return None


def result_text(p, res, r):
    head = {"win": "✅ ชนะ", "loss": "❌ แพ้ (โดน SL)", "cancel": "⏹ ไม่ถูกเติม (ยกเลิก)", "timeout": "⌛ ครบเวลาถือ"}[res]
    body = f"AURIX ผลสัญญาณ | {p['name']} | {p['dir']} | {p['ts'][:16].replace('T', ' ')} UTC\n{head}"
    if res != "cancel":
        body += f" {r:+.2f}R (ก่อนหักต้นทุน)"
    return body + "\nคำนวณจากแท่งของแหล่งข้อมูลนี้ ไม่ใช่ออเดอร์จริงของคุณ\n" + NOTE


def main():
    now_ms = int(pd.Timestamp.now("UTC").timestamp() * 1000)
    if SOURCE == "yfinance":
        m15_all = fetch_yf(SYMBOL)
        m15 = closed_only(m15_all, 15)
        h4 = closed_only(resample_h4(m15_all, SERVER_OFFSET), 240)
    else:
        m15 = closed_only(fetch_ohlcv(EXCHANGE, SYMBOL, "15m", now_ms - 7 * 86400_000), 15)
        h4 = closed_only(fetch_ohlcv(EXCHANGE, SYMBOL, "4h", now_ms - 90 * 86400_000), 240)
    eng = Engine(m15, h4, {"server_utc_offset": SERVER_OFFSET})
    sent, pending = load_state()
    log = load_log()
    still = []
    for p in pending:                          # ตามผลสัญญาณที่เคยส่ง
        out = resolve(p, eng.m15, eng.cfg["valid_bars"])
        if out is None:
            if pd.Timestamp.now("UTC").tz_localize(None) - pd.Timestamp(p["ts"]) < pd.Timedelta(days=5):
                still.append(p)
            continue
        log_result(log, p["key"], *out)
        text = result_text(p, *out)
        print(text)
        if os.getenv("TELEGRAM_TOKEN"):
            send_telegram(text)
    pending = still
    n = eng.buy.n
    for i in range(max(n - 3, 0), n):          # ตรวจย้อน 3 แท่ง กันรอบที่ถูกหน่วงจนพลาด
        s = eng.detect(i)
        if not s:
            continue
        key = f"{SYMBOL}|{s.dir}|{s.ts.isoformat()}"
        if key in sent:
            continue
        text = message(s, DISPLAY, eng.cfg["valid_bars"]) + "\n" + NOTE
        if PAGES_URL:
            text += f"\nดูในเว็บ: {PAGES_URL}"
        img = render(eng.m15, s, DISPLAY, "signal.png")
        if os.getenv("TELEGRAM_TOKEN"):
            send_telegram(text, img)
        else:
            print(text)
        sent.add(key)
        log_signal(log, key, s, DISPLAY)
        pending.append(dict(key=key, name=DISPLAY, dir=s.dir, ts=s.ts.isoformat(), entry=float(s.entry),
                            sl=float(s.sl), tp=float(s.tp), rr=float(s.rr)))
    save_state(sent, pending)
    save_log(log)


if __name__ == "__main__":
    main()
