"""รัน: python -m pytest tests  (หรือ python tests/test_aurix.py)  ต้องรันซ้ำทุกครั้งที่แก้ตัวตรวจ"""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from backtest import make_synthetic, resample_h4  # noqa: E402
from smc import Engine  # noqa: E402

M15 = make_synthetic(150)
H4 = resample_h4(M15)


def sig_key(s):
    return None if s is None else (s.dir, round(s.entry, 6), round(s.sl, 6), round(s.tp, 6), s.score)


def test_no_lookahead():
    """ตัดข้อมูลหลังแท่ง i ทิ้ง สัญญาณที่แท่ง i ต้องเหมือนเดิม (25 สัญญาณแรก)"""
    full = Engine(M15, H4)
    idx = [i for i in range(300, full.buy.n) if full.detect(i)][:25]
    assert len(idx) >= 20
    for i in idx:
        end = M15.index[i] + pd.Timedelta(minutes=15)
        part = Engine(M15.iloc[:i + 1], H4[H4.index + pd.Timedelta(hours=4) <= end])
        assert sig_key(part.detect(i)) == sig_key(full.detect(i)), f"look-ahead ที่แท่ง {i}"


def test_cost_filter_only_removes():
    """ตัวกรองต้นทุนต้องตัดสัญญาณได้อย่างเดียว ไม่สร้างสัญญาณใหม่ และสัญญาณที่เหลือต้นทุนไม่เกินเพดาน"""
    from smc import cost_r
    base, filt = Engine(M15, H4), Engine(M15, H4, {"max_cost_r": 0.3})
    a = {i for i in range(300, base.buy.n) if base.detect(i)}
    b = {i for i in range(300, filt.buy.n) if filt.detect(i)}
    assert b <= a and len(b) < len(a)
    for i in b:
        s, _ = filt.detect_raw(i)
        assert cost_r(s, filt.cfg) <= 0.3


def test_h4_zone_no_lookahead_and_only_removes():
    """ตัวกรองโซน H4 ต้องตัดได้อย่างเดียว ไม่เพิ่มสัญญาณ และไม่มี look-ahead"""
    base, filt = Engine(M15, H4), Engine(M15, H4, {"h4_zone": True})
    a = {i for i in range(300, base.buy.n) if base.detect(i)}
    b = [i for i in range(300, filt.buy.n) if filt.detect(i)]
    assert set(b) <= a and len(b) < len(a), (len(a), len(b))
    assert len(b) >= 5, "ตัวอย่างน้อยเกินไปที่จะทดสอบ look-ahead"
    for i in b[:25]:
        end = M15.index[i] + pd.Timedelta(minutes=15)
        part = Engine(M15.iloc[:i + 1], H4[H4.index + pd.Timedelta(hours=4) <= end], {"h4_zone": True})
        assert sig_key(part.detect(i)) == sig_key(filt.detect(i)), f"look-ahead (h4_zone) ที่แท่ง {i}"


def test_h4_demand_zone_definition():
    """โซนต้องเป็นของแท่ง swing low ที่ยืนยันแล้ว และโซนที่ถูกปิดทะลุต้องหายไป"""
    mk = Engine(M15, H4).buy
    i = next(i for i in range(300, mk.n) if mk.h4_n[i] > 20)
    up = mk.h4_n[i] - 1
    for lo, hi in mk.h4_demand(i):
        assert lo < hi
        idx = int(np.argmin(np.abs(mk.h4l - lo)))
        assert idx + mk.cfg["h4_right"] <= up          # ยืนยันแล้วก่อนถึงแท่งนี้
        assert mk.h4c[idx + 1:up + 1].min(initial=np.inf) >= lo   # ยังไม่ถูกทะลุ


def _bars(rows, start="2026-01-01 00:00"):
    idx = pd.date_range(start, periods=len(rows), freq="15min")
    return pd.DataFrame([dict(open=r[0], high=r[1], low=r[2], close=r[3]) for r in rows], index=idx)


def test_live_resolve():
    """ตัวตามผลสัญญาณสด: ชนะ/แพ้/ยกเลิก/ยังไม่จบ ทั้งสองฝั่ง และแท่งเดียวชน SL+TP = SL ก่อน"""
    import run_live as rl
    buy = dict(dir="BUY", ts="2026-01-01T00:00:00", entry=100.0, sl=98.0, tp=106.0, rr=3.0)
    sell = dict(dir="SELL", ts="2026-01-01T00:00:00", entry=100.0, sl=102.0, tp=94.0, rr=3.0)
    flat = (103, 104, 102.5, 103)
    # BUY: เติมแท่งที่ 2 แล้วถึง TP
    assert rl.resolve(buy, _bars([flat, (101, 101.5, 99.9, 100.5), (100.5, 106.5, 100.4, 106)]), 12) == ("win", 3.0)
    # BUY: เติมแล้วโดน SL
    assert rl.resolve(buy, _bars([(101, 101.5, 99.9, 100), (100, 100.2, 97.5, 98)]), 12) == ("loss", -1.0)
    # เติมและโดน SL ในแท่งเดียว = แพ้
    assert rl.resolve(buy, _bars([(101, 101.5, 97.5, 98)]), 12) == ("loss", -1.0)
    # ชน SL และ TP พร้อมกันหลังเติม = SL ก่อน
    assert rl.resolve(buy, _bars([(101, 101.5, 99.9, 100.5), (100.5, 107, 97, 100)]), 12) == ("loss", -1.0)
    # ไม่เคยแตะ Entry ครบ 12 แท่ง = ยกเลิก / ยังไม่ครบ = None
    assert rl.resolve(buy, _bars([flat] * 12), 12) == ("cancel", 0.0)
    assert rl.resolve(buy, _bars([flat] * 5), 12) is None
    # เติมแล้วยังไม่ถึง SL/TP = ยังไม่จบ
    assert rl.resolve(buy, _bars([(101, 101.5, 99.9, 100.5), (100.5, 101, 100, 100.8)]), 12) is None
    # SELL ชนะ / แพ้
    assert rl.resolve(sell, _bars([(99, 100.2, 98.5, 99), (99, 99.5, 93.5, 94)]), 12) == ("win", 3.0)
    assert rl.resolve(sell, _bars([(99, 100.2, 98.5, 99), (99, 102.5, 98.9, 102)]), 12) == ("loss", -1.0)
    # แท่งก่อนเวลาสัญญาณต้องไม่ถูกนับ
    old = _bars([(101, 101.5, 97.0, 98)], start="2025-12-31 23:45")
    assert rl.resolve(buy, old, 12) is None


def test_live_main_offline():
    """รัน main() แบบออฟไลน์ด้วยข้อมูลสังเคราะห์ ไม่ส่ง Telegram: state เก่าแบบ list ต้องอ่านได้ และเขียนรูปแบบใหม่"""
    import json
    import os
    import tempfile
    os.environ.pop("TELEGRAM_TOKEN", None)
    import run_live as rl
    tmp = pathlib.Path(tempfile.mkdtemp()) / "st.json"
    tmp.write_text(json.dumps(["old|BUY|x"]))
    rl.STATE = tmp
    rl.LOG_FILE = tmp.parent / "data" / "log.json"
    full = Engine(M15, H4)
    i = [i for i in range(300, full.buy.n) if full.detect(i)][5]
    end = M15.index[i] + pd.Timedelta(minutes=15)
    rl.fetch_ohlcv = lambda ex, sym, tf, since: (M15.iloc[:i + 1] if tf == "15m" else H4[H4.index + pd.Timedelta(hours=4) <= end])
    rl.closed_only = lambda df, minutes: df
    rl.render = lambda *a, **k: "signal.png"
    rl.main()
    st = json.loads(tmp.read_text())
    assert isinstance(st, dict) and "old|BUY|x" in st["sent"] and len(st["pending"]) == 1
    p = st["pending"][0]
    assert p["ts"] and p["entry"] and p["sl"] and p["tp"]
    log = json.loads(rl.LOG_FILE.read_text(encoding="utf-8"))          # ไฟล์ที่หน้าเว็บอ่าน
    assert len(log) == 1 and log[0]["key"] == p["key"] and log[0]["status"] == "pending" and log[0]["R_gross"] is None
    mtime = rl.LOG_FILE.stat().st_mtime_ns
    rl.save_log(log)                                                    # เนื้อหาเดิม ต้องไม่เขียนทับ (กัน commit ซ้ำ)
    assert rl.LOG_FILE.stat().st_mtime_ns == mtime


def test_live_log_update():
    """ผลสัญญาณต้องอัปเดตแถวเดิมตาม key ไม่เพิ่มแถวใหม่ และสัญญาณซ้ำไม่ถูกบันทึกสองครั้ง"""
    import run_live as rl
    class S:
        ts = pd.Timestamp("2026-01-01 10:00"); dir = "BUY"; sweep_name = "SWL"; score = 4
        entry = 100.0; sl = 98.0; tp = 106.0; rr = 3.0
    log = []
    rl.log_signal(log, "k1", S, "XAUUSD")
    rl.log_signal(log, "k1", S, "XAUUSD")
    assert len(log) == 1 and log[0]["status"] == "pending"
    rl.log_result(log, "k1", "win", 3.0)
    assert len(log) == 1 and log[0]["status"] == "win" and log[0]["R_gross"] == 3.0 and log[0]["resolved"]
    rl.log_result(log, "ไม่มีคีย์นี้", "loss", -1.0)                   # คีย์ที่ไม่มีต้องไม่ทำอะไร
    assert len(log) == 1 and log[0]["status"] == "win"


class _FakeMk:
    """ตลาดจำลองเล็กๆ สำหรับทดสอบ simulate (ทิศ BUY)"""
    def __init__(self, rows, swings=()):
        self.o, self.h, self.l, self.c = (np.array([r[k] for r in rows], float) for k in range(4))
        self.n = len(rows)
        self.atr = np.full(self.n, 0.0)
        self.sw = [(i, "L", p, i + 3) for i, p in swings]
        self.sw_conf = [x[3] for x in self.sw]

    from smc import Market as _M
    _last = staticmethod(_M._last)


def _sig(entry=100.0, sl=98.0, tp=106.0):
    from types import SimpleNamespace
    return SimpleNamespace(entry=entry, sl=sl, tp=tp, rr=(tp - entry) / (entry - sl), i=0, valid_until=5)


def test_trail_simulation():
    """กันหน้าทุน/เลื่อน SL: ค่าเริ่มต้นต้องเหมือนเดิม และกติกาใหม่ทำงานถูกและไม่เหลื่อมเวลา"""
    from backtest import simulate
    on = dict(max_hold_bars=200, trail=True, trail_trigger_r=1.0, sl_buffer_atr=0.1)
    off = {**on, "trail": False}
    # แท่ง0=สัญญาณ แท่ง1 เติมที่ 100, แท่ง2 ไปถึง +1R (high 102.5) ปิด 102 -> SL ย้ายไป 100, แท่ง3 ย่อลง 99.9 -> ออกที่ 0R
    rows = [(101, 101, 100.5, 100.8), (100.5, 101, 99.9, 100.6), (100.6, 102.5, 100.4, 102), (102, 102.2, 99.9, 100.1)]
    mk = _FakeMk(rows)
    assert simulate(mk, _sig(), on)["res"] == "trail" and abs(simulate(mk, _sig(), on)["R"]) < 1e-9
    assert simulate(mk, _sig(), off)["res"] == "open"      # แบบเดิมไม่เลื่อน SL จึงยังถือค้างอยู่
    # เลื่อนตาม swing low: swing low 101.5 (แท่ง3) ยืนยันที่แท่ง6 จึงใช้ได้หลังแท่ง6 เท่านั้น
    # แท่ง4 ย่อลงถึง 100.6 ต้องไม่โดนออก (ถ้าใช้ swing ก่อนยืนยัน = look-ahead จะโดนออกที่แท่ง4)
    rows2 = [(101, 101, 100.5, 100.8), (100.5, 101, 99.9, 100.6), (100.6, 102.5, 100.4, 102), (102, 103, 101.5, 102.8),
             (102.8, 103.5, 100.6, 103.2), (103.2, 104, 102.9, 103.8), (103.8, 104, 102.5, 103), (103, 103.1, 101.4, 101.8)]
    mk2 = _FakeMk(rows2, swings=[(3, 101.5)])
    out = simulate(mk2, _sig(tp=110), on)
    assert out["res"] == "trail" and out["end"] == 7 and abs(out["R"] - 0.75) < 1e-9, out
    # ปิดโหมดเลื่อน SL: ผลต้องตรงกับ engine เดิมทุกไม้ (ไม่มี trail ในผลลัพธ์)
    base = Engine(M15, H4)
    from backtest import run
    tr, _ = run(base)
    assert "trail" not in set(tr.res)


if __name__ == "__main__":
    test_no_lookahead()
    test_cost_filter_only_removes()
    test_h4_zone_no_lookahead_and_only_removes()
    test_h4_demand_zone_definition()
    test_live_resolve()
    test_live_main_offline()
    test_live_log_update()
    test_trail_simulation()
    print("ผ่านทั้งหมด")
