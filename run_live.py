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
    sent = set(json.loads(STATE.read_text())) if STATE.exists() else set()
    n = eng.buy.n
    for i in range(max(n - 3, 0), n):          # ตรวจย้อน 3 แท่ง กันรอบที่ถูกหน่วงจนพลาด
        s = eng.detect(i)
        if not s:
            continue
        key = f"{SYMBOL}|{s.dir}|{s.ts.isoformat()}"
        if key in sent:
            continue
        text = message(s, DISPLAY, eng.cfg["valid_bars"]) + "\n" + NOTE
        img = render(eng.m15, s, DISPLAY, "signal.png")
        if os.getenv("TELEGRAM_TOKEN"):
            send_telegram(text, img)
        else:
            print(text)
        sent.add(key)
    STATE.write_text(json.dumps(sorted(sent)[-50:]))


if __name__ == "__main__":
    main()
