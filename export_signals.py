"""AURIX - export ภาพสัญญาณย้อนหลังเป็นโฟลเดอร์ + index.html ไว้เปิดไล่ดู

ภาพแต่ละใบวาดต่อจนจบไม้ (จุดเติม ● และจุดออก ✖) เพื่อเทียบกับสิ่งที่คุณมองเอง
  python export_signals.py --exchange binance --symbol BTC/USDT --days 365 --name BTCUSDT
  python export_signals.py --csv XAUUSD_M15.csv --server-offset 0 --name XAUUSD --spread 0.25
"""
import argparse
import html
import pathlib

import numpy as np

from backtest import add_data_args, cfg_from, load, run
from notify import render
from smc import Engine

ap = argparse.ArgumentParser()
add_data_args(ap)
ap.add_argument("--name", default="BTCUSDT", help="ชื่อที่ใช้บนภาพ")
ap.add_argument("--out", default="signals_review")
ap.add_argument("--limit", type=int, default=24, help="จำนวนภาพสูงสุด (เลือกกระจายตลอดช่วงเวลา)")
a = ap.parse_args()

m15, h4 = load(a)
eng = Engine(m15, h4, cfg_from(a))
tr, details = run(eng)
if not details:
    raise SystemExit("ไม่พบสัญญาณ")
pick = sorted(set(np.linspace(0, len(details) - 1, min(a.limit, len(details))).round().astype(int)))
out = pathlib.Path(a.out)
out.mkdir(exist_ok=True)
cards = []
for n, k in enumerate(pick, 1):
    sig, res = details[k]
    fn = f"{n:03d}_{sig.ts:%Y%m%d_%H%M}_{sig.dir}_{res['res']}.png"
    render(eng.m15, sig, a.name, out / fn, outcome=res)
    r_txt = "ไม่ถูกเติม" if res["res"] == "cancel" else f"{res['res'].upper()} {res['R']:+.2f}R"
    cards.append(f'<div class="c"><img src="{html.escape(fn)}"><p>#{n} {sig.ts:%Y-%m-%d %H:%M} UTC · {sig.dir} · '
                 f'{sig.sweep_name} · score {sig.score}/5 · {r_txt}</p></div>')
(out / "index.html").write_text(
    '<!doctype html><meta charset="utf-8"><title>AURIX review</title>'
    '<style>body{background:#0b0b0d;color:#d9d9d9;font-family:sans-serif;margin:0;padding:16px}'
    'h1{color:#f2b705}.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(480px,1fr));gap:16px}'
    'img{width:100%;border-radius:8px}p{margin:4px 0 0;font-size:14px}</style>'
    f'<h1>AURIX · ภาพสัญญาณ {a.name} ({len(cards)} จาก {len(details)})</h1><div class="g">{"".join(cards)}</div>',
    encoding="utf-8")
print(f"บันทึก {len(cards)} ภาพที่ {out.resolve()}  (เปิด index.html ดูได้เลย)")
