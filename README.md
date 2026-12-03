# AURIX — Trade smarter • Together

ตัวตรวจสัญญาณ SMC (H4 เทรน → M15 LQ sweep → CHoCH → OB/FVG) + แบ็คเทสต์ + ส่ง Telegram

## ติดตั้ง
    pip install -r requirements.txt

## แบ็คเทสต์ (ใส่ต้นทุนแล้ว)
    python backtest.py --exchange binance --symbol BTC/USDT --days 730
    python backtest.py --csv XAUUSD_M15.csv --server-offset 0 --spread 0.25 --fee-pct 0 --slip-pct 0.005

## หน้าเว็บรีวิว: ปฏิทิน + การ์ดสัญญาณ + บันทึก (เปิด signals_review/index.html)
บันทึกเก็บในเบราว์เซอร์ กด "ส่งออกบันทึก" ในหน้าเว็บเพื่อสำรอง
    python export_signals.py --exchange binance --symbol BTC/USDT --days 365 --name BTCUSDT

## ส่งสัญญาณเข้า Telegram (ตัวแปรแวดล้อม)
    TELEGRAM_TOKEN, TELEGRAM_CHAT_ID, SYMBOL=BTC/USDT, DISPLAY_NAME=BTCUSDT, EXCHANGE=binance
    python run_live.py

## เวลาเซิร์ฟเวอร์ (--server-offset)
IUX / Exness = 0, XM = +2 (ฤดูหนาว) / +3 (ฤดูร้อน)

ข้อมูลเพื่อการศึกษา ไม่ใช่คำแนะนำการลงทุน
