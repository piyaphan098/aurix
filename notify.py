"""AURIX - วาดกราฟ M15 พร้อมมาร์ก + จัดข้อความ + ส่ง Telegram"""
import os
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

LOGO = pathlib.Path(__file__).parent / "assets" / "logo_small.png"
BG, FG, GOLD = "#0b0b0d", "#d9d9d9", "#f2b705"
UP, DN = "#2fb98d", "#e5575a"


def fmt(x):
    return f"{x:,.2f}"


def message(sig, symbol, valid_bars=12):
    buy = sig.dir == "BUY"
    ck = sig.checks
    pd_ok = ck["Discount"]
    pd_txt = ("Discount" if pd_ok else "Premium ⚠") if buy else ("Premium" if pd_ok else "Discount ⚠")
    trend = "HH/HL" if buy else "LH/LL"
    zone = f"OB{'+FVG' if ck['FVG∩OB'] else ''} {fmt(sig.ob[0])}-{fmt(sig.ob[1])}"
    return (
        f"AURIX | {symbol} | {sig.dir} | {sig.score}/5\n"
        f"H4: {trend} | {pd_txt}\n"
        f"LQ: sweep {sig.sweep_name} @{fmt(sig.sweep_level)}\n"
        f"M15: CHoCH {fmt(sig.choch_level)} → {zone}\n"
        f"Entry {fmt(sig.entry)} | SL {fmt(sig.sl)} | TP {fmt(sig.tp)} (RR 1:{sig.rr:.1f})\n"
        f"⏱ ยกเลิกถ้าไม่ retest ภายใน {valid_bars} แท่ง\n"
        f"ราคาจากเอ็กซ์เชนอาจต่างจากโบรกเกอร์ เช็กกราฟจริงและ SL ก่อนเข้า\n"
        f"เพื่อการศึกษา ไม่ใช่คำแนะนำลงทุน"
    )


def render(m15, sig, symbol, path, outcome=None, before=70, after=14):
    """outcome (จากแบ็คเทสต์) ถ้าใส่จะวาดต่อจนจบไม้ พร้อมจุดเติม/จุดออก ใช้ตอนรีวิวย้อนหลัง"""
    a = max(0, sig.i - before)
    last = sig.i if not outcome else min(len(m15) - 1, outcome["end"] + 3)
    df = m15.iloc[a:last + 1]
    x = lambda idx: idx - a
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.04, top=0.85)
    for k, (_, r) in enumerate(df.iterrows()):
        col = UP if r.close >= r.open else DN
        ax.vlines(k, r.low, r.high, color=col, lw=1)
        ax.bar(k, max(abs(r.close - r.open), 1e-9), bottom=min(r.open, r.close), color=col, width=0.7)
    right = len(df) + after
    ax.add_patch(Rectangle((x(sig.ob_idx), sig.ob[0]), right - x(sig.ob_idx), sig.ob[1] - sig.ob[0],
                           color="#3b82f6", alpha=0.28))
    ax.text(x(sig.ob_idx), sig.ob[1], "OB ", color="#6aa3ff", va="bottom", ha="right", fontsize=9)
    if sig.fvg:
        ax.add_patch(Rectangle((x(sig.sweep_idx), sig.fvg[0]), right - x(sig.sweep_idx), sig.fvg[1] - sig.fvg[0],
                               color="#a855f7", alpha=0.22))
        ax.text(x(sig.sweep_idx), sig.fvg[1], "FVG ", color="#c084fc", va="bottom", ha="right", fontsize=9)
    ax.hlines(sig.sweep_level, x(sig.sweep_idx) - 8, x(sig.sweep_idx) + 3, colors="#fb923c", linestyles="--")
    ax.annotate(f"sweep {sig.sweep_name}", (x(sig.sweep_idx), sig.sweep_level), color="#fb923c", fontsize=9,
                xytext=(-10, -16 if sig.dir == "BUY" else 16), textcoords="offset points")
    ax.hlines(sig.choch_level, x(sig.sweep_idx), x(sig.i), colors="#9ca3af", linestyles=":")
    ax.annotate("CHoCH", (x(sig.i), sig.choch_level), color=FG, fontsize=9, xytext=(-30, 6),
                textcoords="offset points")
    ax.axvline(x(sig.i), color="#555", lw=0.8, ls="--")
    for name, val, col in (("Entry", sig.entry, GOLD), ("SL", sig.sl, "#ff5c5c"), ("TP", sig.tp, "#3ddc97")):
        ax.hlines(val, x(sig.i), right, colors=col, lw=1.2)
        ax.text(right, val, f" {name} {fmt(val)}", color=col, va="center", fontsize=9)

    result = ""
    if outcome:
        res = outcome["res"]
        if outcome.get("fill") is not None:
            ax.plot(x(outcome["fill"]), sig.entry, "o", color=GOLD, ms=7, zorder=5)
            exit_price = {"win": sig.tp, "loss": sig.sl}.get(res, df.close.iloc[-1])
            ax.plot(x(outcome["end"]), exit_price, "X", color="#3ddc97" if res == "win" else "#ff5c5c",
                    ms=9, zorder=5)
        label = {"win": "WIN", "loss": "LOSS", "timeout": "TIMEOUT", "cancel": "NOT FILLED"}[res]
        result = f"  ·  {label}" + (f" {outcome['R']:+.2f}R" if res != "cancel" else "")

    ax.set_xlim(-1, right + 14)
    ax.set_xticks([])
    ax.tick_params(colors=FG)
    for sp in ax.spines.values():
        sp.set_color("#2a2a2e")
    ax.grid(alpha=0.08, color="#fff")
    fig.text(0.12, 0.915, f"AURIX · {symbol} M15 · {sig.dir} {sig.score}/5{result}",
             color=GOLD, fontsize=13, fontweight="bold", va="center")
    fig.text(0.12, 0.875, f"{sig.ts:%Y-%m-%d %H:%M} UTC · RR 1:{sig.rr:.1f}", color="#8b8b93", fontsize=9,
             va="center")
    if LOGO.exists():
        lax = fig.add_axes([0.01, 0.865, 0.095, 0.13])
        lax.imshow(plt.imread(LOGO))
        lax.axis("off")
    fig.savefig(path, dpi=130, facecolor=BG)
    plt.close(fig)
    return path


def send_telegram(text, photo=None):
    import requests
    token, chat = os.environ["TELEGRAM_TOKEN"], os.environ["TELEGRAM_CHAT_ID"]
    base = f"https://api.telegram.org/bot{token}"
    if photo:
        with open(photo, "rb") as f:
            r = requests.post(f"{base}/sendPhoto", data={"chat_id": chat, "caption": text[:1000]},
                              files={"photo": f}, timeout=30)
    else:
        r = requests.post(f"{base}/sendMessage", data={"chat_id": chat, "text": text}, timeout=30)
    r.raise_for_status()
