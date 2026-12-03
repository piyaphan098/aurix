"""AURIX - core SMC detector.

กฎหลัก (ฝั่ง BUY; ฝั่ง SELL ใช้วิธีกลับกราฟเป็นกระจกแล้วรันกฎเดียวกัน):
  1. H4 เทรนขึ้น (HH + HL)
  2. M15 เกิด LQ sweep: ไส้เทียนทะลุแนว LQ ด้านล่างแล้วปิดกลับเหนือแนว
  3. หลัง sweep เกิด CHoCH: ปิดเหนือ swing high ล่าสุดก่อน sweep
  4. มี OB (แท่งแดงสุดท้ายก่อนพุ่ง) -> จุดเข้า / SL หลังไส้ sweep / TP ที่ LQ ด้านบน (RR >= min_rr)

ไม่มี look-ahead: ทุกอย่างที่ใช้ตัดสินใจที่แท่ง i ใช้ข้อมูลถึงแท่ง i ที่ปิดแล้วเท่านั้น
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np
import pandas as pd

CFG = dict(
    ltf_minutes=15,
    swing_left=3, swing_right=3,      # swing M15
    h4_left=2, h4_right=2,            # swing H4
    atr_n=14,
    eq_tol_atr=0.15,                  # ความใกล้ของ EQH/EQL (หน่วย ATR)
    sweep_lookback=16,                # sweep ต้องเกิดไม่เกินกี่แท่งก่อน CHoCH
    valid_bars=12,                    # สัญญาณมีอายุกี่แท่ง (รอ retest)
    sl_buffer_atr=0.1,
    min_rr=2.0,
    min_score=3,                      # ขั้นต่ำ 3 (บังคับ: trend, sweep, CHoCH+OB)
    server_utc_offset=0,              # เวลาเซิร์ฟเวอร์โบรกเกอร์ = UTC + ค่านี้ (XM ฤดูหนาว +2/ฤดูร้อน +3, IUX/Exness 0)
    asia=(0, 7),                      # กรอบเอเชีย เป็นชั่วโมง UTC (ไม่ขึ้นกับโบรกเกอร์)
    max_hold_bars=200,
    ob_entry="top",                   # top | mid
    fee_pct=0.05,                     # ค่าธรรมเนียมต่อด้าน (%) ใช้ในแบ็คเทสต์
    slip_pct=0.01,                    # slippage ต่อด้าน (%)
    spread=0.0,                       # สเปรดเป็นหน่วยราคา (เช่น ทอง 0.25) ใช้กับโบรกเกอร์ CFD
    max_cost_r=None,                  # ตัดสัญญาณที่ต้นทุนรอบเข้า-ออก > ค่านี้ (หน่วย R) None = ไม่กรอง
)


# ---------------------------------------------------------------- utilities
def prep(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["open", "high", "low", "close"]].astype(float).copy()
    out.index = pd.to_datetime(out.index, utc=True).tz_localize(None)
    out = out[~out.index.duplicated()].sort_index()
    return out


def mirror(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {"open": -df.open, "high": -df.low, "low": -df.high, "close": -df.close},
        index=df.index,
    )


def calc_atr(df: pd.DataFrame, n: int) -> np.ndarray:
    pc = df.close.shift(1)
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean().values


def find_swings(df: pd.DataFrame, left: int, right: int):
    """คืน list ของ (idx, 'H'/'L', price, conf_idx) เรียงตาม conf_idx
    conf_idx = แท่งที่ swing ถูกยืนยัน (idx + right) ใช้ก่อนหน้านั้นไม่ได้"""
    h, l, n = df.high.values, df.low.values, len(df)
    out = []
    for i in range(left, n - right):
        if h[i] > h[i - left:i].max() and h[i] >= h[i + 1:i + right + 1].max():
            out.append((i, "H", h[i], i + right))
        if l[i] < l[i - left:i].min() and l[i] <= l[i + 1:i + right + 1].min():
            out.append((i, "L", l[i], i + right))
    out.sort(key=lambda s: (s[3], s[0]))
    return out


@dataclass
class Sig:
    dir: str
    i: int
    ts: pd.Timestamp
    sweep_name: str
    sweep_level: float
    sweep_idx: int
    extreme: float
    choch_level: float
    ob: tuple
    ob_idx: int
    fvg: tuple | None
    entry: float
    sl: float
    tp: float
    rr: float
    score: int
    checks: dict
    valid_until: int


def flip(s: Sig) -> Sig:
    """แปลงสัญญาณจากกราฟกระจก (BUY) กลับเป็น SELL บนราคาจริง"""
    neg = lambda x: -x
    z = lambda t: None if t is None else (-t[1], -t[0])
    names = {"PDL": "PDH", "ASIA-L": "ASIA-H", "EQL": "EQH", "SWL": "SWH"}
    return replace(
        s, dir="SELL", sweep_name=names.get(s.sweep_name, s.sweep_name), sweep_level=neg(s.sweep_level), extreme=neg(s.extreme),
        choch_level=neg(s.choch_level), ob=z(s.ob), fvg=z(s.fvg),
        entry=neg(s.entry), sl=neg(s.sl), tp=neg(s.tp),
    )


# ---------------------------------------------------------------- market
class Market:
    """ข้อมูลที่คำนวณล่วงหน้า + ตัวตรวจฝั่ง BUY"""

    def __init__(self, m15: pd.DataFrame, h4: pd.DataFrame, cfg: dict):
        self.cfg = cfg
        self.df, self.h4 = m15, h4
        self.o, self.h, self.l, self.c = (m15[k].values for k in ("open", "high", "low", "close"))
        self.n = len(m15)
        self.atr = calc_atr(m15, cfg["atr_n"])
        self.sw = find_swings(m15, cfg["swing_left"], cfg["swing_right"])
        self.sw_conf = [s[3] for s in self.sw]
        self.sw4 = find_swings(h4, cfg["h4_left"], cfg["h4_right"])
        self.sw4_conf = [s[3] for s in self.sw4]
        step = pd.Timedelta(minutes=cfg["ltf_minutes"])
        self.bar_close = (m15.index + step).values
        h4_close = (h4.index + pd.Timedelta(hours=4)).values
        self.h4_n = np.searchsorted(h4_close, self.bar_close, side="right")  # จำนวน H4 ที่ปิดแล้ว ณ แต่ละแท่ง
        self._daily()

    def _daily(self):
        c = self.cfg
        # PDH/PDL: ตัดวันตามเวลาเซิร์ฟเวอร์ของโบรกเกอร์ (server = UTC + offset)
        server = self.df.index + pd.Timedelta(hours=c["server_utc_offset"])
        day = server.floor("D")
        g = self.df.groupby(day)
        dh, dl = g.high.max(), g.low.min()
        self.pdh = dh.shift(1).reindex(day).values
        self.pdl = dl.shift(1).reindex(day).values
        # กรอบเอเชีย: นิยามเป็นชั่วโมง UTC ใช้ได้เมื่อกรอบจบแล้วเท่านั้น (กัน look-ahead)
        a0, a1 = c["asia"]
        utc_day, hour = self.df.index.floor("D"), self.df.index.hour
        mask = (hour >= a0) & (hour < a1)
        al = self.df.low[mask].groupby(utc_day[mask]).min()
        self.asia_l = np.where(hour >= a1, al.reindex(utc_day).values, np.nan)

    @staticmethod
    def _last(sw, conf, kind, upto, k):
        out, p = [], bisect_right(conf, upto) - 1
        while p >= 0 and len(out) < k:
            if sw[p][1] == kind:
                out.append(sw[p])
            p -= 1
        return out  # ใหม่สุดก่อน

    def htf(self, i):
        up = self.h4_n[i] - 1
        hs = self._last(self.sw4, self.sw4_conf, "H", up, 2)
        ls = self._last(self.sw4, self.sw4_conf, "L", up, 2)
        if len(hs) < 2 or len(ls) < 2:
            return 0, None
        if hs[0][2] > hs[1][2] and ls[0][2] > ls[1][2]:
            return 1, (ls[0][2], hs[0][2])
        return 0, None  # (ฝั่งลงจะถูกตรวจในกราฟกระจก)

    def sweep_at(self, j):
        """แท่ง j กวาด LQ ด้านล่างแล้วปิดกลับหรือไม่"""
        a = self.atr[j - 1]
        if np.isnan(a):
            return None
        cands = []
        if not np.isnan(self.pdl[j]):
            cands.append(("PDL", self.pdl[j]))
        if not np.isnan(self.asia_l[j]):
            cands.append(("ASIA-L", self.asia_l[j]))
        lows = self._last(self.sw, self.sw_conf, "L", j - 1, 8)
        unswept = [s for s in lows if self.l[s[0] + 1:j].min(initial=np.inf) >= s[2]]
        tol = self.cfg["eq_tol_atr"] * a
        for s1, s2 in combinations(unswept, 2):
            if abs(s1[2] - s2[2]) <= tol:
                cands.append(("EQL", min(s1[2], s2[2])))
        for s in unswept[:3]:
            cands.append(("SWL", s[2]))
        for name, p in cands:
            if self.l[j] < p < self.c[j]:
                return name, p
        return None

    def detect(self, i):
        c = self.cfg
        if i < 40 or np.isnan(self.atr[i]):
            return None
        trend, rng = self.htf(i)
        if trend != 1:
            return None
        for j in range(i - 1, max(i - c["sweep_lookback"], 30) - 1, -1):
            sw = self.sweep_at(j)
            if not sw:
                continue
            hs = self._last(self.sw, self.sw_conf, "H", j, 1)
            if not hs:
                continue
            level = hs[0][2]
            seg = self.c[j + 1:i + 1]
            hit = np.nonzero(seg > level)[0]
            if len(hit) == 0 or hit[0] != len(seg) - 1:      # CHoCH ต้องเกิดที่แท่ง i พอดี
                continue
            m = j + int(np.argmin(self.l[j:i + 1]))
            ext = self.l[m]
            ob = ob_idx = None
            for t in range(m, max(m - 4, -1), -1):
                if self.c[t] < self.o[t]:
                    ob, ob_idx = (self.l[t], self.h[t]), t
                    break
            if ob is None:
                continue
            fvgs = [(self.h[t], self.l[t + 2]) for t in range(max(m - 1, 0), i - 1) if self.l[t + 2] > self.h[t]]
            overlap = [g for g in fvgs if g[0] <= ob[1] and g[1] >= ob[0]]
            fvg = overlap[-1] if overlap else (fvgs[-1] if fvgs else None)
            entry = ob[1] if c["ob_entry"] == "top" else (ob[0] + ob[1]) / 2
            if self.c[i] <= entry:
                continue
            sl = ext - c["sl_buffer_atr"] * self.atr[i]
            risk = entry - sl
            if risk <= 0:
                continue
            up = self.h4_n[i] - 1
            tps = [s[2] for s in self._last(self.sw, self.sw_conf, "H", i, 30)]
            tps += [s[2] for s in self._last(self.sw4, self.sw4_conf, "H", up, 10)]
            if not np.isnan(self.pdh[i]):
                tps.append(self.pdh[i])
            tp = next((p for p in sorted(x for x in tps if x > entry) if (p - entry) / risk >= c["min_rr"]), None)
            if tp is None:
                continue
            checks = {
                "H4 trend": True,
                "LQ sweep": True,
                "CHoCH+OB": True,
                "Discount": entry <= (rng[0] + rng[1]) / 2,
                "FVG∩OB": bool(overlap),
            }
            score = sum(checks.values())
            if score < c["min_score"]:
                continue
            return Sig("BUY", i, pd.Timestamp(self.bar_close[i]), sw[0], sw[1], j, ext, level, ob, ob_idx,
                       fvg, entry, sl, tp, (tp - entry) / risk, score, checks, i + c["valid_bars"])
        return None


# ---------------------------------------------------------------- engine
def cost_r(s, cfg):
    """ต้นทุนรอบเข้า-ออก เป็นหน่วย R (ใช้ข้อมูลที่รู้ตอนเกิดสัญญาณเท่านั้น: entry, sl)"""
    price_cost = abs(s.entry) * 2 * (cfg["fee_pct"] + cfg["slip_pct"]) / 100 + cfg["spread"]
    return price_cost / (s.entry - s.sl)


class Engine:
    def __init__(self, m15: pd.DataFrame, h4: pd.DataFrame, cfg: dict | None = None):
        self.cfg = {**CFG, **(cfg or {})}
        self.m15, self.h4 = prep(m15), prep(h4)
        self.buy = Market(self.m15, self.h4, self.cfg)
        self.sell = Market(mirror(self.m15), mirror(self.h4), self.cfg)

    def detect_raw(self, i):
        for mk, name in ((self.buy, "BUY"), (self.sell, "SELL")):
            s = mk.detect(i)
            if s:
                if self.cfg["max_cost_r"] is not None and cost_r(s, self.cfg) > self.cfg["max_cost_r"]:
                    continue
                s.dir = name
                return s, mk
        return None

    def detect(self, i):
        r = self.detect_raw(i)
        if not r:
            return None
        s, _ = r
        return s if s.dir == "BUY" else flip(s)
