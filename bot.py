import os
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

BOT_TOKEN      = os.getenv("BOT_TOKEN")
CHAT_ID        = os.getenv("CHAT_ID")
TWELVE_API_KEY = os.getenv("TWELVE_API_KEY")  # اختياري لكن يفضل بشدة

if not BOT_TOKEN or not CHAT_ID:
    raise SystemExit("❌ لازم تحدد BOT_TOKEN و CHAT_ID")

# ==========================================================
# إعدادات DEMA ATR [BackQuant] زي الشارت:
# 7 close 14 1.7 Dema 50
# ==========================================================
ATR_SMOOTH_LEN = 7
SOURCE         = "close"
ATR_LEN        = 14
ATR_MULT       = 1.7
DEMA_LEN       = 50
TIMEFRAME      = "1h"

# تأكيد الانعكاس: شمعة إغلاق واحدة (أسرع ومطابق للشارت)
# لو عايز ساعتين خليها 2
CONFIRM_CANDLES = 1

# الأزواج بصيغة TwelveData (مع الذهب الفوري XAU/USD بدل GC=F)
PAIRS_TWELVE = [
    "EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "USD/CAD",
    "AUD/USD", "NZD/USD", "EUR/GBP", "EUR/JPY", "EUR/CHF",
    "EUR/CAD", "EUR/AUD", "EUR/NZD", "GBP/JPY", "GBP/CHF",
    "GBP/CAD", "GBP/AUD", "GBP/NZD", "AUD/JPY", "AUD/CHF",
    "AUD/CAD", "AUD/NZD", "NZD/JPY", "NZD/CHF", "NZD/CAD",
    "CAD/JPY", "CAD/CHF", "CHF/JPY", "XAU/USD"
]

# الأزواج بصيغة Yahoo كاحتياطي
PAIRS_YAHOO = [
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
    wd = dt_utc.weekday()
    hour = dt_utc.hour
    if wd == 5:
        return False
    if wd == 6 and hour < 22:
        return False
    if wd == 4 and hour >= 22:
        return False
    return True


def get_data_twelvedata(symbol: str) -> pd.DataFrame:
    url = (
        f"https://api.twelvedata.com/time_series"
        f"?symbol={symbol}&interval={TIMEFRAME}&outputsize=200&apikey={TWELVE_API_KEY}"
    )
    r = requests.get(url, timeout=15).json()
    if "values" not in r:
        raise ValueError(f"TwelveData error: {r}")

    rows = r["values"]
    rows = list(reversed(rows))  # من الأقدم للأحدث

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


def get_data_yahoo(symbol: str) -> pd.DataFrame:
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

    final_upper = None
    final_lower = None
    active_line = None

    for i in range(n):
        if pd.isna(dema.iloc[i]) or pd.isna(atr_smooth.iloc[i]):
            trends[i] = trend
            continue

        basic_upper = dema.iloc[i] + ATR_MULT * atr_smooth.iloc[i]
        basic_lower = dema.iloc[i] - ATR_MULT * atr_smooth.iloc[i]
        close_price = df["close"].iloc[i]
        prev_close = df["close"].iloc[i - 1] if i > 0 else close_price

        if final_upper is None or final_lower is None:
            final_upper = basic_upper
            final_lower = basic_lower
        else:
            if trend == 1:
                # في الصعود: الخط السفلي بس يطلع لفوق ومينزلش
                if basic_lower > final_lower or prev_close < final_lower:
                    final_lower = basic_lower
                if close_price < final_lower:
                    trend = -1
                    final_upper = basic_upper
            else:
                # في الهبوط: الخط العلوي بس ينزل لتحت وميطلعش
                if basic_upper < final_upper or prev_close > final_upper:
                    final_upper = basic_upper
                if close_price > final_upper:
                    trend = 1
                    final_lower = basic_lower

        trends[i] = trend
        active_line = final_lower if trend == 1 else final_upper

    return trends, active_line, dema


def check_confirmed_flip(trends):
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
        print("⏸️ سوق الفوركس مغلق (عطلة نهاية الأسبوع).")
        return

    use_twelve = bool(TWELVE_API_KEY)
    print(f"🔍 بدء الفحص باستخدام {'TwelveData (دقيق)' if use_twelve else 'Yahoo (احتياطي)'}...")

    pairs = PAIRS_TWELVE if use_twelve else PAIRS_YAHOO

    for sym in pairs:
        try:
            try:
                df = get_data_twelvedata(sym) if use_twelve else get_data_yahoo(sym)
            except Exception as e:
                print(f"⚠️ فشل جلب {sym} من المصدر الأساسي: {e}")
                if use_twelve:
                    # fallback لـ Yahoo
                    y_sym = sym.replace("/", "") + "=X" if sym != "XAU/USD" else "GC=F"
                    df = get_data_yahoo(y_sym)
                else:
                    raise

            if len(df) < max(DEMA_LEN * 2, ATR_LEN + ATR_SMOOTH_LEN) + 10:
                continue

            now_ts = time.time()
            last_candle_open = df["time"].iloc[-1]

            # شمعة الساعة الحالية لسه مفتوحة؟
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

            name = sym.replace("/", "").replace("GC=F", "XAUUSD")
            price = closed_df["close"].iloc[-1]

            if confirmed_trend is None:
                state = "BUY/صاعد 🟢" if trends[-1] == 1 else "SELL/هابط 🔴"
                print(f"ℹ️ {name}: {state} | Line: {active_line:.5f}")
                continue

            # فحص لحظي: لو السعر الحالي رجع كسر الخط نلغي الإشارة
            if has_live and pd.notna(live_close):
                if confirmed_trend == 1 and live_close < active_line:
                    print(f"⚠️ {name}: السعر رجع كسر خط الشراء - إلغاء.")
                    continue
                if confirmed_trend == -1 and live_close > active_line:
                    print(f"⚠️ {name}: السعر رجع كسر خط البيع - إلغاء.")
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
                    f"شمعة الإغلاق: <code>{candle_time_eg} (القاهرة)</code>"
                )
                print(f"✅ BUY مؤكد {name} @ {price:.5f}")

            elif confirmed_trend == -1:
                send_telegram(
                    f"🔴 <b>SELL إشارة مؤكدة (DEMA ATR)</b>\n"
                    f"الزوج: <b>{name}</b>\n"
                    f"السعر: <code>{price:.5f}</code>\n"
                    f"خط المؤشر: <code>{active_line:.5f}</code>\n"
                    f"شمعة الإغلاق: <code>{candle_time_eg} (القاهرة)</code>"
                )
                print(f"✅ SELL مؤكد {name} @ {price:.5f}")

        except Exception as e:
            print(f"خطأ في {sym}: {e}")
        time.sleep(0.4)

    print("✔️ انتهى الفحص")


if __name__ == "__main__":
    scan_once()
