import os
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
CHAT_ID   = os.getenv("CHAT_ID")

if not BOT_TOKEN or not CHAT_ID:
    raise SystemExit("❌ لازم تحدد BOT_TOKEN و CHAT_ID")

# ==========================================================
# إعدادات الاستراتيجية زي الشارت بالظبط:
# DEMA ATR [BackQuant] 7 close 14 1.7 Dema 50
# ==========================================================
ATR_SMOOTH_LEN = 7       # 7
SOURCE         = "close" # close
ATR_LEN        = 14      # 14
ATR_MULT       = 1.7     # 1.7
DEMA_LEN       = 50      # Dema 50
TIMEFRAME      = "1h"    # فريم الساعة

# ==========================================================
# تأكيد الانعكاس: ساعتين (شمعتين إغلاق كاملتين)
# ==========================================================
CONFIRM_CANDLES = 2

PAIRS = [
    "EURUSD=X","GBPUSD=X","USDJPY=X","USDCHF=X","USDCAD=X",
    "AUDUSD=X","NZDUSD=X","EURGBP=X","EURJPY=X","EURCHF=X",
    "EURCAD=X","EURAUD=X","EURNZD=X","GBPJPY=X","GBPCHF=X",
    "GBPCAD=X","GBPAUD=X","GBPNZD=X","AUDJPY=X","AUDCHF=X",
    "AUDCAD=X","AUDNZD=X","NZDJPY=X","NZDCHF=X","NZDCAD=X",
    "CADJPY=X","CADCHF=X","CHFJPY=X","GC=F"
]

CAIRO_TZ = ZoneInfo("Africa/Cairo")


def send_telegram(msg: str):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    try:
        r = requests.post(
            url,
            data={"chat_id": CHAT_ID, "text": msg, "parse_mode": "HTML"},
            timeout=10
        )
        if r.status_code != 200:
            print("Telegram error:", r.text)
    except Exception as e:
        print("Telegram exception:", e)


def is_forex_market_open(dt_utc: datetime) -> bool:
    """
    يفتح الأحد 22:00 UTC (الاثنين 00:00 القاهرة شتاءً)
    يقفل الجمعة 22:00 UTC (السبت 00:00 القاهرة شتاءً)
    """
    wd = dt_utc.weekday()
    hour = dt_utc.hour

    if wd == 5:
        return False
    if wd == 6 and hour < 22:
        return False
    if wd == 4 and hour >= 22:
        return False
    return True


def is_gold_daily_break(dt_utc: datetime) -> bool:
    return 21 <= dt_utc.hour < 23


def get_data(symbol: str) -> pd.DataFrame:
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{symbol}?interval={TIMEFRAME}&range=1mo"
    )
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15).json()
    res = r["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    timestamps = res["timestamp"]

    df = pd.DataFrame({
        "time": timestamps,
        "open": q["open"],
        "high": q["high"],
        "low": q["low"],
        "close": q["close"],
    }).dropna().reset_index(drop=True)
    return df


def calc_dema(series: pd.Series, length: int) -> pd.Series:
    ema1 = series.ewm(span=length, adjust=False).mean()
    ema2 = ema1.ewm(span=length, adjust=False).mean()
    return 2 * ema1 - ema2


def calc_atr_pine(df: pd.DataFrame, length: int) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / length, adjust=False).mean()


def compute_backquant_dema_atr(df: pd.DataFrame):
    src = df[SOURCE]

    dema = calc_dema(src, DEMA_LEN)
    atr_raw = calc_atr_pine(df, ATR_LEN)
    atr_smooth = atr_raw.ewm(span=ATR_SMOOTH_LEN, adjust=False).mean()

    n = len(df)
    trends = [1] * n
    trend = 1

    prev_final_upper = None
    prev_final_lower = None
    active_line = None

    for i in range(n):
        if pd.isna(dema.iloc[i]) or pd.isna(atr_smooth.iloc[i]):
            trends[i] = trend
            continue

        basic_upper = dema.iloc[i] + ATR_MULT * atr_smooth.iloc[i]
        basic_lower = dema.iloc[i] - ATR_MULT * atr_smooth.iloc[i]

        if prev_final_upper is None or prev_final_lower is None:
            final_upper = basic_upper
            final_lower = basic_lower
        else:
            prev_close = df["close"].iloc[i - 1]

            final_upper = (
                basic_upper
                if (basic_upper < prev_final_upper or prev_close > prev_final_upper)
                else prev_final_upper
            )
            final_lower = (
                basic_lower
                if (basic_lower > prev_final_lower or prev_close < prev_final_lower)
                else prev_final_lower
            )

        if i > 0:
            if trend == 1 and df["close"].iloc[i] < final_lower:
                trend = -1
            elif trend == -1 and df["close"].iloc[i] > final_upper:
                trend = 1

        trends[i] = trend
        active_line = final_lower if trend == 1 else final_upper

        prev_final_upper = final_upper
        prev_final_lower = final_lower

    return trends, active_line, dema


def check_confirmed_flip(trends):
    """
    يتأكد إن القلب حصل فعلاً واستمر لمدة CONFIRM_CANDLES (2 شمعة = ساعتين)
    بدون ما يرجع للاتجاه القديم.
    """
    total = len(trends)
    flip_idx = total - 1 - CONFIRM_CANDLES

    if flip_idx < 1:
        return None

    before_flip = trends[flip_idx - 1]
    flip_trend = trends[flip_idx]
    after = trends[flip_idx + 1:]

    if before_flip == flip_trend:
        return None

    if not all(t == flip_trend for t in after):
        return None

    if trends[-1] != flip_trend:
        return None

    return flip_trend


def scan_once():
    now_utc = datetime.now(timezone.utc)
    now_eg = now_utc.astimezone(CAIRO_TZ)

    print(f"🕒 القاهرة: {now_eg.strftime('%Y-%m-%d %H:%M')} | UTC: {now_utc.strftime('%Y-%m-%d %H:%M')}")

    if not is_forex_market_open(now_utc):
        print("⏸️ سوق الفوركس مغلق (عطلة نهاية الأسبوع) - لا توجد إشارات.")
        return

    print(f"🔍 بدء الفحص (تأكيد بـ {CONFIRM_CANDLES} شمعة إغلاق = {CONFIRM_CANDLES} ساعات)...")

    for sym in PAIRS:
        try:
            if sym == "GC=F" and is_gold_daily_break(now_utc):
                print("⏸️ الذهب في بريك الصيانة اليومي - تم تخطيه مؤقتاً.")
                continue

            df = get_data(sym)
            if len(df) < max(DEMA_LEN * 2, ATR_LEN + ATR_SMOOTH_LEN) + 15:
                continue

            now_ts = time.time()
            last_candle_open = df["time"].iloc[-1]

            if now_ts - last_candle_open < 3600:
                closed_df = df.iloc[:-1].copy()
                live_close = df["close"].iloc[-1]
                has_live = True
            else:
                closed_df = df.copy()
                live_close = None
                has_live = False

            if len(closed_df) < max(DEMA_LEN * 2, ATR_LEN + ATR_SMOOTH_LEN) + 5:
                continue

            last_closed_time = closed_df["time"].iloc[-1] + 3600
            if now_ts - last_closed_time > 3 * 3600:
                print(f"⚠️ بيانات {sym} قديمة - تخطي.")
                continue

            trends, active_line, dema = compute_backquant_dema_atr(closed_df)
            confirmed_trend = check_confirmed_flip(trends)

            name = sym.replace("=X", "").replace("GC=F", "XAUUSD")
            price = closed_df["close"].iloc[-1]

            if confirmed_trend is None:
                state = "BUY/صاعد 🟢" if trends[-1] == 1 else "SELL/هابط 🔴"
                print(f"ℹ️ {name}: {state} (لا يوجد قلب مؤكد بساعتين جديد)")
                continue

            # تأكيد إضافي: السعر الحالي أثناء الشمعة الجارية لازم يكون مع الاتجاه الجديد
            if has_live and pd.notna(live_close):
                if confirmed_trend == 1 and live_close < active_line:
                    print(f"⚠️ {name}: السعر الحالي رجع كسر خط الشراء - إلغاء الإشارة.")
                    continue
                if confirmed_trend == -1 and live_close > active_line:
                    print(f"⚠️ {name}: السعر الحالي رجع كسر خط البيع - إلغاء الإشارة.")
                    continue

            candle_time_eg = datetime.fromtimestamp(
                closed_df["time"].iloc[-1], tz=timezone.utc
            ).astimezone(CAIRO_TZ).strftime("%Y-%m-%d %H:%M")

            if confirmed_trend == 1:
                send_telegram(
                    f"🟢 <b>BUY إشارة مؤكدة (DEMA ATR)</b>\n"
                    f"الزوج: <b>{name}</b>\n"
                    f"السعر: <code>{price:.5f}</code>\n"
                    f"خط المؤشر: <code>{active_line:.5f}</code>\n"
                    f"التأكيد: <code>ساعتين ({CONFIRM_CANDLES} شمعة إغلاق) بدون انعكاس</code>\n"
                    f"شمعة التأكيد: <code>{candle_time_eg} (القاهرة)</code>"
                )
                print(f"✅ BUY مؤكد {name} @ {price:.5f}")

            elif confirmed_trend == -1:
                send_telegram(
                    f"🔴 <b>SELL إشارة مؤكدة (DEMA ATR)</b>\n"
                    f"الزوج: <b>{name}</b>\n"
                    f"السعر: <code>{price:.5f}</code>\n"
                    f"خط المؤشر: <code>{active_line:.5f}</code>\n"
                    f"التأكيد: <code>ساعتين ({CONFIRM_CANDLES} شمعة إغلاق) بدون انعكاس</code>\n"
                    f"شمعة التأكيد: <code>{candle_time_eg} (القاهرة)</code>"
                )
                print(f"✅ SELL مؤكد {name} @ {price:.5f}")

        except Exception as e:
            print(f"خطأ في {sym}: {e}")
        time.sleep(0.4)

    print("✔️ انتهى الفحص")


if __name__ == "__main__":
    scan_once()
