import os
import time
import numpy as np
import pandas as pd
import requests
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

load_dotenv()

BOT_TOKEN      = os.getenv("BOT_TOKEN")
CHAT_ID        = os.getenv("CHAT_ID")
TWELVE_API_KEY = os.getenv("TWELVE_API_KEY")

if not BOT_TOKEN or not CHAT_ID or not TWELVE_API_KEY:
    raise SystemExit("❌ لازم تحدد BOT_TOKEN و CHAT_ID و TWELVE_API_KEY")

# ==========================================================
# مطابق تماماً لكود Pine Script الأصلي:
# DEMA ATR [BackQuant]
# periodDema = 7 | source = close | periodAtr = 14 | factorAtr = 1.7
# ==========================================================
PERIOD_DEMA = 7
PERIOD_ATR  = 14
FACTOR_ATR  = 1.7
TIMEFRAME   = "1h"

# تأكيد الانعكاس: ساعتين (شمعة إغلاق إضافية × 2) زي ما طلبت
CONFIRM_CANDLES = 2

PAIRS = [
    "EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "USD/CAD",
    "AUD/USD", "NZD/USD", "EUR/GBP", "EUR/JPY", "EUR/CHF",
    "EUR/CAD", "EUR/AUD", "EUR/NZD", "GBP/JPY", "GBP/CHF",
    "GBP/CAD", "GBP/AUD", "GBP/NZD", "AUD/JPY", "AUD/CHF",
    "AUD/CAD", "AUD/NZD", "NZD/JPY", "NZD/CHF", "NZD/CAD",
    "CAD/JPY", "CAD/CHF", "CHF/JPY", "XAU/USD"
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
    wd = dt_utc.weekday()
    hour = dt_utc.hour
    if wd == 5:                  # السبت
        return False
    if wd == 6 and hour < 22:    # الأحد قبل فتح السوق
        return False
    if wd == 4 and hour >= 22:   # الجمعة بعد قفل السوق
        return False
    return True


def is_gold_daily_break(dt_utc: datetime) -> bool:
    return 21 <= dt_utc.hour < 23


def get_data_twelvedata(symbol: str) -> pd.DataFrame:
    url = (
        f"https://api.twelvedata.com/time_series"
        f"?symbol={symbol}&interval={TIMEFRAME}&outputsize=500"
        f"&timezone=UTC&apikey={TWELVE_API_KEY}"
    )
    r = requests.get(url, timeout=20).json()

    if "values" not in r:
        raise ValueError(f"TwelveData error for {symbol}: {r}")

    rows = list(reversed(r["values"]))
    data = []
    for row in rows:
        dt = datetime.strptime(row["datetime"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        data.append({
            "time": int(dt.timestamp()),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
        })
    return pd.DataFrame(data)


def pine_ema(series: pd.Series, length: int) -> pd.Series:
    # مطابق لـ ta.ema في Pine
    return series.ewm(span=length, adjust=False).mean()


def pine_atr(df: pd.DataFrame, length: int) -> pd.Series:
    # مطابق لـ ta.atr(length) = ta.rma(ta.tr(true), length)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    n = len(df)

    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1])
        )

    atr = np.full(n, np.nan)
    if n >= length:
        atr[length - 1] = np.mean(tr[:length])
        for i in range(length, n):
            atr[i] = (atr[i - 1] * (length - 1) + tr[i]) / length
    return pd.Series(atr, index=df.index)


def compute_backquant_exact(df: pd.DataFrame):
    """
    ترجمة مباشرة لكود Pine Script:
    - ema1 = ta.ema(source, 7)
    - ema2 = ta.ema(ema1, 7)
    - demaOut = 2 * ema1 - ema2
    - trueRange = ta.atr(14) * 1.7
    - DemaAtr ratchet بسطر واحد
    - Trend يقلب أخضر على crossover(DemaAtr, DemaAtr[1])
    - Trend يقلب أحمر على crossunder(DemaAtr, DemaAtr[1])
    """
    source = df["close"]

    ema1 = pine_ema(source, PERIOD_DEMA)
    ema2 = pine_ema(ema1, PERIOD_DEMA)
    dema_out = 2 * ema1 - ema2

    atr = pine_atr(df, PERIOD_ATR)
    true_range = atr * FACTOR_ATR

    true_upper = dema_out + true_range
    true_lower = dema_out - true_range

    n = len(df)
    dema_atr = np.full(n, np.nan)

    for i in range(n):
        if np.isnan(dema_out.iloc[i]) or np.isnan(atr.iloc[i]):
            continue

        val = dema_out.iloc[i] if (i == 0 or np.isnan(dema_atr[i - 1])) else dema_atr[i - 1]

        if true_lower.iloc[i] > val:
            val = true_lower.iloc[i]
        if true_upper.iloc[i] < val:
            val = true_upper.iloc[i]

        dema_atr[i] = val

    trend = np.zeros(n, dtype=int)  # 0=white, 1=green, -1=red

    for i in range(1, n):
        if np.isnan(dema_atr[i]) or np.isnan(dema_atr[i - 1]):
            trend[i] = trend[i - 1]
            continue

        prev2 = dema_atr[i - 2] if i >= 2 else dema_atr[i - 1]

        dema_long = (dema_atr[i] > dema_atr[i - 1]) and (i < 2 or dema_atr[i - 1] <= prev2)
        dema_short = (dema_atr[i] < dema_atr[i - 1]) and (i < 2 or dema_atr[i - 1] >= prev2)

        trend[i] = trend[i - 1]
        if dema_long:
            trend[i] = 1
        if dema_short:
            trend[i] = -1

    return pd.Series(dema_atr, index=df.index), pd.Series(trend, index=df.index)


def check_confirmed_flip(trend: pd.Series):
    """
    يتأكد إن القلب حصل من CONFIRM_CANDLES شمعات مقفولة (2 = ساعتين)
    وفضل بنفس اللون لحد آخر شمعة مقفولة بدون ما يرجع تاني.
    """
    n = len(trend)
    if n < CONFIRM_CANDLES + 3:
        return None

    flip_idx = n - 1 - CONFIRM_CANDLES
    flip_val = trend.iloc[flip_idx]

    if flip_val == 0:
        return None
    if flip_val == trend.iloc[flip_idx - 1]:
        return None

    for j in range(flip_idx + 1, n):
        if trend.iloc[j] != flip_val:
            return None

    return int(flip_val)  # 1 = BUY, -1 = SELL


def scan_once():
    now_utc = datetime.now(timezone.utc)
    now_eg = now_utc.astimezone(CAIRO_TZ)
    print(f"🕒 القاهرة: {now_eg.strftime('%Y-%m-%d %H:%M')} | UTC: {now_utc.strftime('%Y-%m-%d %H:%M')}")

    if not is_forex_market_open(now_utc):
        print("⏸️ سوق الفوركس مغلق (عطلة نهاية الأسبوع).")
        return

    print("🔍 بدء الفحص بمنطق BackQuant الأصلي (Dema 7 + ATR 14×1.7 + تأكيد ساعتين)...")

    for idx, sym in enumerate(PAIRS):
        try:
            if sym == "XAU/USD" and is_gold_daily_break(now_utc):
                print("⏸️ الذهب في بريك الصيانة اليومي - تخطي مؤقت.")
                continue

            df = get_data_twelvedata(sym)
            if len(df) < 200:
                print(f"⚠️ بيانات {sym} غير كافية.")
                continue

            now_ts = time.time()
            last_candle_open = df["time"].iloc[-1]

            # استبعاد الشمعة الجارية المفتوحة
            if now_ts - last_candle_open < 3600:
                closed_df = df.iloc[:-1].copy().reset_index(drop=True)
                live_close = df["close"].iloc[-1]
                has_live = True
            else:
                closed_df = df.copy().reset_index(drop=True)
                live_close = None
                has_live = False

            if len(closed_df) < 100:
                continue

            # التأكد إن آخر شمعة مقفولة حديثة
            last_closed_end = closed_df["time"].iloc[-1] + 3600
            if now_ts - last_closed_end > 3 * 3600:
                print(f"⚠️ بيانات {sym} قديمة (السوق/المصدر متوقف) - تخطي.")
                continue

            dema_atr, trend = compute_backquant_exact(closed_df)
            confirmed = check_confirmed_flip(trend)

            name = sym.replace("/", "")
            price = closed_df["close"].iloc[-1]
            line_val = dema_atr.iloc[-1]

            if confirmed is None:
                curr = "BUY/أخضر 🟢" if trend.iloc[-1] == 1 else ("SELL/أحمر 🔴" if trend.iloc[-1] == -1 else "أبيض ⚪")
                print(f"ℹ️ {name}: {curr} | DemaAtr={line_val:.5f}")
                continue

            # تأكيد لحظي: لو السعر الحالي كسر الخط عكس الإشارة نلغيها
            if has_live and pd.notna(live_close):
                if confirmed == 1 and live_close < line_val:
                    print(f"⚠️ {name}: رجع كسر الخط لحظياً - إلغاء BUY.")
                    continue
                if confirmed == -1 and live_close > line_val:
                    print(f"⚠️ {name}: رجع كسر الخط لحظياً - إلغاء SELL.")
                    continue

            candle_time_eg = datetime.fromtimestamp(
                closed_df["time"].iloc[-1], tz=timezone.utc
            ).astimezone(CAIRO_TZ).strftime("%Y-%m-%d %H:%M")

            if confirmed == 1:
                send_telegram(
                    f"🟢 <b>BUY إشارة مؤكدة (BackQuant DEMA ATR)</b>\n"
                    f"الزوج: <b>{name}</b>\n"
                    f"السعر: <code>{price:.5f}</code>\n"
                    f"خط DemaAtr: <code>{line_val:.5f}</code>\n"
                    f"التأكيد: <code>ساعتين ({CONFIRM_CANDLES} شمعة) بدون انعكاس</code>\n"
                    f"شمعة التأكيد: <code>{candle_time_eg} (القاهرة)</code>"
                )
                print(f"✅ BUY مؤكد {name} @ {price:.5f}")

            elif confirmed == -1:
                send_telegram(
                    f"🔴 <b>SELL إشارة مؤكدة (BackQuant DEMA ATR)</b>\n"
                    f"الزوج: <b>{name}</b>\n"
                    f"السعر: <code>{price:.5f}</code>\n"
                    f"خط DemaAtr: <code>{line_val:.5f}</code>\n"
                    f"التأكيد: <code>ساعتين ({CONFIRM_CANDLES} شمعة) بدون انعكاس</code>\n"
                    f"شمعة التأكيد: <code>{candle_time_eg} (القاهرة)</code>"
                )
                print(f"✅ SELL مؤكد {name} @ {price:.5f}")

        except Exception as e:
            print(f"❌ خطأ في {sym}: {e}")

        # احترام حد TwelveData المجاني (8 طلبات/دقيقة)
        if idx < len(PAIRS) - 1:
            time.sleep(8)

    print("✔️ انتهى الفحص")


if __name__ == "__main__":
    scan_once()
