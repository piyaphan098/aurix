"""AURIX - walk-forward: เลือกเกณฑ์กรองต้นทุนจากช่วงแรก (train) แล้ววัดผลช่วงหลัง (test) ที่ไม่เคยใช้ตัดสินใจ

หลักการ (กันหลอกตัวเอง):
  - ลองเฉพาะ max_cost_r ตัวเดียว ในรายการที่กำหนดไว้ล่วงหน้า (GRID) ไม่เพิ่มรายการหลังเห็นผล
  - เลือกจาก train เท่านั้น เงื่อนไข: ไม้ >= MIN_TRADES และ avg_R สูงสุด
  - รายงาน test ของตัวที่เลือก "ครั้งเดียว" ถ้า test ไม่เป็นบวก = กฎยังไม่ผ่าน ห้ามวนเลือกใหม่จาก test

ตัวอย่าง:
  python walkforward.py --exchange okx --symbol BTC/USDT --days 730
  python walkforward.py --csv XAUUSD_M15.csv --server-offset 0 --spread 0.25 --fee-pct 0 --slip-pct 0.005
"""
import argparse

import pandas as pd

from backtest import add_data_args, cfg_from, load, run, stats
from smc import Engine

GRID = [None, 0.5, 0.4, 0.3, 0.2]
MIN_TRADES = 30


def trades_for(m15, h4, cfg, thr):
    tr, _ = run(Engine(m15, h4, {**cfg, "max_cost_r": thr}))
    if tr.empty:
        return pd.DataFrame(columns=["ts", "res", "R", "R_gross"])
    return tr[tr.res != "cancel"].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    add_data_args(ap)
    ap.add_argument("--split", type=float, default=0.5, help="สัดส่วนช่วง train (ตามเวลา)")
    a = ap.parse_args()
    m15, h4 = load(a)
    cfg = cfg_from(a)
    cut = m15.index[int(len(m15) * a.split)]
    print(f"train: {m15.index[0]:%Y-%m-%d} → {cut:%Y-%m-%d} | test: {cut:%Y-%m-%d} → {m15.index[-1]:%Y-%m-%d}\n")

    rows, per = [], {}
    for thr in GRID:
        t = trades_for(m15, h4, cfg, thr)
        per[thr] = t
        for name, part in (("train", t[t.ts < cut]), ("test", t[t.ts >= cut])):
            if len(part):
                rows.append({"max_cost_r": "ไม่กรอง" if thr is None else thr, "ช่วง": name, **stats(part).to_dict()})
    print(pd.DataFrame(rows).to_string(index=False))

    ok = [(thr, stats(per[thr][per[thr].ts < cut])) for thr in GRID if (per[thr].ts < cut).sum() >= MIN_TRADES]
    if not ok:
        print(f"\nไม่มีเกณฑ์ไหนมีไม้ train >= {MIN_TRADES} สรุปไม่ได้")
        return
    thr, st = max(ok, key=lambda x: x[1].avg_R)
    te = per[thr][per[thr].ts >= cut]
    print(f"\nเลือกจาก train: max_cost_r = {thr} (avg_R train {st.avg_R:+.2f}, {int(st.trades)} ไม้)")
    if len(te) == 0:
        print("ช่วง test ไม่มีไม้")
        return
    s = stats(te)
    print(f"ผล test (ไม่เคยใช้เลือก): {int(s.trades)} ไม้ | avg_R {s.avg_R:+.2f} | PF {s.profit_factor} | total_R {s.total_R:+.1f}")
    err = te.R.std() / len(te) ** 0.5 if len(te) > 1 else float("nan")
    print(f"ความคลาดเคลื่อนของ avg_R ราว ±{err:.2f}")
    if len(te) < 100:
        print("⚠ ไม้ใน test < 100 ผลแกว่งตามโชคได้มาก ห้ามฟันธง")
    print("ผ่านเกณฑ์เบื้องต้น (avg_R test > 0)" if s.avg_R > 0 else "ไม่ผ่าน: avg_R test <= 0 อย่าวนเลือกเกณฑ์ใหม่จาก test")


if __name__ == "__main__":
    main()
