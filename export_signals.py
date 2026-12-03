"""AURIX - export ภาพสัญญาณย้อนหลังเป็นโฟลเดอร์ + index.html ไว้เปิดไล่ดู

หน้าเว็บ index.html มีปฏิทิน+การ์ดสัญญาณ+บันทึก ภาพแต่ละใบวาดต่อจนจบไม้ (จุดเติม ● และจุดออก ✖) เพื่อเทียบกับสิ่งที่คุณมองเอง
  python export_signals.py --exchange binance --symbol BTC/USDT --days 365 --name BTCUSDT
  python export_signals.py --csv XAUUSD_M15.csv --server-offset 0 --name XAUUSD --spread 0.25
"""
import argparse
import json
import pathlib
import shutil

import numpy as np

from backtest import add_data_args, cfg_from, load, run
from notify import render
from smc import Engine

ap = argparse.ArgumentParser()
add_data_args(ap)
ap.add_argument("--name", default="BTCUSDT", help="ชื่อที่ใช้บนภาพ")
ap.add_argument("--out", default="signals_review")
ap.add_argument("--limit", type=int, default=30, help="จำนวนภาพสูงสุด (เลือกกระจายตลอดช่วงเวลา)")
a = ap.parse_args()

m15, h4 = load(a)
eng = Engine(m15, h4, cfg_from(a))
tr, details = run(eng)
if not details:
    raise SystemExit("ไม่พบสัญญาณ")
pick = sorted(set(np.linspace(0, len(details) - 1, min(a.limit, len(details))).round().astype(int)))
out = pathlib.Path(a.out)
out.mkdir(exist_ok=True)
pick = set(pick)
rows = []
for k, (sig, res) in enumerate(details):
    img = None
    if k in pick:
        img = f"{len(rows) + 1:03d}_{sig.ts:%Y%m%d_%H%M}_{sig.dir}_{res['res']}.png"
        render(eng.m15, sig, a.name, out / img, outcome=res)
    rows.append(dict(
        id=f"{a.name}|{sig.dir}|{sig.ts:%Y%m%dT%H%M}", ts=f"{sig.ts:%Y-%m-%dT%H:%M:%S}Z", dir=sig.dir,
        sweep=sig.sweep_name, score=int(sig.score), res=res["res"], R=round(float(res["R"]), 3),
        R_gross=round(float(res.get("R_gross", res["R"])), 3), rr=round(float(sig.rr), 1),
        entry=round(float(sig.entry), 2), sl=round(float(sig.sl), 2), tp=round(float(sig.tp), 2), img=img))

logo = pathlib.Path(__file__).parent / "assets" / "logo_small.png"
if logo.exists():
    shutil.copy(logo, out / "logo_small.png")
tpl = (pathlib.Path(__file__).parent / "review_template.html").read_text(encoding="utf-8")
payload = json.dumps(dict(name=a.name, signals=rows), ensure_ascii=False).replace("</", "<\\/")
(out / "index.html").write_text(tpl.replace("/*DATA*/null", payload), encoding="utf-8")
print(f"บันทึกหน้าเว็บ {len(rows)} สัญญาณ ({len(pick)} มีภาพ) ที่ {out.resolve()}  (เปิด index.html ดูได้เลย)")
