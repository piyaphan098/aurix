"""รัน: python -m pytest tests  (หรือ python tests/test_aurix.py)  ต้องรันซ้ำทุกครั้งที่แก้ตัวตรวจ"""
import pathlib
import sys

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


if __name__ == "__main__":
    test_no_lookahead()
    test_cost_filter_only_removes()
    print("ผ่านทั้งหมด")
