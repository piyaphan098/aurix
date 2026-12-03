"""AURIX - รันทุก 15 นาที (เช่น GitHub Actions / cron): ตรวจสัญญาณจากแท่งที่เพิ่งปิด แล้วส่ง Telegram

ตัวแปรแวดล้อม:
  TELEGRAM_TOKEN, TELEGRAM_CHAT_ID   (จำเป็น ถ้าไม่ตั้งจะแค่พิมพ์ออกหน้าจอ)
  SYMBOL (BTC/USDT)  DISPLAY (BTCUSDT)  EXCHANGE (binance)
"""
import json
import os
import pathlib

import pandas as pd

from backtest import fetch_ohlcv
from notify import message, render, send_telegram
from smc import Engine

SYMBOL = os.getenv("SYMBOL", "BTC/USDT")
DISPLAY = os.getenv("DISPLAY_NAME", SYMBOL.replace("/", ""))
EXCHANGE = os.getenv("EXCHANGE", "binance")
STATE = pathlib.Path(os.getenv("STATE_FILE", "state.json"))


def closed_only(df, minutes):
    now = pd.Timestamp.now("UTC").tz_localize(None)
    return df[df.index + pd.Timedelta(minutes=minutes) <= now]


def main():
    now_ms = int(pd.Timestamp.now("UTC").timestamp() * 1000)
    m15 = closed_only(fetch_ohlcv(EXCHANGE, SYMBOL, "15m", now_ms - 7 * 86400_000), 15)
    h4 = closed_only(fetch_ohlcv(EXCHANGE, SYMBOL, "4h", now_ms - 90 * 86400_000), 240)
    eng = Engine(m15, h4)
    sent = set(json.loads(STATE.read_text())) if STATE.exists() else set()
    n = eng.buy.n
    for i in range(max(n - 3, 0), n):          # ตรวจย้อน 3 แท่ง กันรอบที่ถูกหน่วงจนพลาด
        s = eng.detect(i)
        if not s:
            continue
        key = f"{SYMBOL}|{s.dir}|{s.ts.isoformat()}"
        if key in sent:
            continue
        text = message(s, DISPLAY, eng.cfg["valid_bars"])
        img = render(eng.m15, s, DISPLAY, "signal.png")
        if os.getenv("TELEGRAM_TOKEN"):
            send_telegram(text, img)
        else:
            print(text)
        sent.add(key)
    STATE.write_text(json.dumps(sorted(sent)[-50:]))


if __name__ == "__main__":
    main()
