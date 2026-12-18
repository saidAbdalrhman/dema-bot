import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
CHAT_ID   = os.getenv("CHAT_ID")

if not BOT_TOKEN or not CHAT_ID:
    raise SystemExit("❌ لازم تحدد BOT_TOKEN و CHAT_ID")

DEMA_LEN = 50
ATR_LEN  = 14
MULT     = 1.7
INTERVAL_MINUTES = 5

PAIRS = [
    "EURUSD=X","GBPUSD=X","USDJPY=X","USDCHF=X","USDCAD=X",
    "AUDUSD=X","NZDUSD=X","EURGBP=X","EURJPY=X","EURCHF=X",
    "EURCAD=X","EURAUD=X","EURNZD=X","GBPJPY=X","GBPCHF=X",
    "GBPCAD=X","GBPAUD=X","GBPNZD=X","AUDJPY=X","AUDCHF=X",
    "AUDCAD=X","AUDNZD=X","NZDJPY=X","NZDCHF=X","NZDCAD=X",
    "CADJPY=X","CADCHF=X","CHFJPY=X","GC=F"
]

notified = set()

def send_telegram(msg):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    try:
        r = requests.post(url, data={"chat_id": CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=10)
        if r.status_code != 200:
            print("Telegram error:", r.text)
    except Exception as e:
        print("Telegram exception:", e)

def get_data(symbol):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1h&range=1mo"
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15).json()
    q = r["chart"]["result"][0]["indicators"]["quote"][0]
    return pd.DataFrame({
        "high": q["high"],
        "low":  q["low"],
        "close": q["close"],
    }).dropna().reset_index(drop=True)

def calc_dema(close, n):
    e1 = close.ewm(span=n, adjust=False).mean()
    e2 = e1.ewm(span=n, adjust=False).mean()
    return 2 * e1 - e2

def calc_atr(df, n):
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"]  - df["close"].shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()

def compute_trend(df, dema, atr):
    upper = dema + MULT * atr
    lower = dema - MULT * atr
    trend = 1
    trends = [1] * len(df)
    for i in range(1, len(df)):
        if trend == 1 and df["close"].iloc[i] < lower.iloc[i-1]:
            trend = -1
        elif trend == -1 and df["close"].iloc[i] > upper.iloc[i-1]:
            trend = 1
        trends[i] = trend
    return trends

def scan_once():
    print("🔍 بدء الفحص...")
    for sym in PAIRS:
        try:
            df = get_data(sym)
            if len(df) < DEMA_LEN * 2 + ATR_LEN:
                continue

            dema   = calc_dema(df["close"], DEMA_LEN)
            atr    = calc_atr(df, ATR_LEN)
            trends = compute_trend(df, dema, atr)

            prev_trend = trends[-2]
            curr_trend = trends[-1]
            price      = df["close"].iloc[-1]
            name       = sym.replace("=X", "").replace("GC=F", "XAUUSD")

            if prev_trend == -1 and curr_trend == 1:
                key = f"{name}_BUY_{len(df)}"
                if key not in notified:
                    notified.add(key)
                    send_telegram(
                        f"🟢 <b>BUY إشارة</b>\n"
                        f"الزوج: <b>{name}</b>\n"
                        f"السعر: <code>{price:.5f}</code>\n"
                        f"خط DEMA: <code>{dema.iloc[-1]:.5f}</code>"
                    )
                    print(f"✅ BUY {name}")

            elif prev_trend == 1 and curr_trend == -1:
                key = f"{name}_SELL_{len(df)}"
                if key not in notified:
                    notified.add(key)
                    send_telegram(
                        f"🔴 <b>SELL إشارة</b>\n"
                        f"الزوج: <b>{name}</b>\n"
                        f"السعر: <code>{price:.5f}</code>\n"
                        f"خط DEMA: <code>{dema.iloc[-1]:.5f}</code>"
                    )
                    print(f"✅ SELL {name}")

        except Exception as e:
            print(f"خطأ في {sym}: {e}")
        time.sleep(0.4)

    print("✔️ انتهى الفحص")

if __name__ == "__main__":
    send_telegram("🚀 بوت DEMA ATR اشتغل — بيفحص 28 زوج + الذهب على فريم الساعة.")
    scan_once()   # فحص واحد بس في كل تشغيل (لأن GitHub Actions هيشغله دورياً)
