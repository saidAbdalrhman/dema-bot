import os
import json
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

if not BOT_TOKEN or not CHAT_ID:
    raise SystemExit("❌ لازم تحدد BOT_TOKEN و CHAT_ID")

# ==========================================================
# مطابق لكود Pine Script الأصلي: DEMA ATR [BackQuant]
# periodDema = 7 | source = close | periodAtr = 14 | factorAtr = 1.7
# ==========================================================
PERIOD_DEMA = 7
PERIOD_ATR  = 14
FACTOR_ATR  = 1.7
TIMEFRAME   = "1h"

# تأكيد الانعكاس: شمعة إغلاق واحدة
CONFIRM_CANDLES = 1

# فلاتر منع فخاخ السبايك / الدخول في القمم والقيعان
MAX_DIST_ATR_MULT   = 2.2   # أقصى بعد للسعر عن خط DemaAtr مقاس بالـ ATR
MAX_CANDLE_RANGE_ATR = 2.8  # أقصى طول لشمعة التأكيد مقاس بالـ ATR
MAX_CANDLE_BODY_ATR  = 2.2  # أقصى جسم لشمعة التأكيد مقاس بالـ ATR

STATE_FILE = "state.json"

# حطينا XAU/USD أول القائمة عشان ياخد من TwelveData قبل أي Rate Limit
PAIRS = [
    "XAU/USD",
    "EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "USD/CAD",
    "AUD/USD", "NZD/USD", "EUR/GBP", "EUR/JPY", "EUR/CHF",
    "EUR/CAD", "EUR/AUD", "EUR/NZD", "GBP/JPY", "GBP/CHF",
    "GBP/CAD", "GBP/AUD", "GBP/NZD", "AUD/JPY", "AUD/CHF",
    "AUD/CAD", "AUD/NZD", "NZD/JPY", "NZD/CHF", "NZD/CAD",
    "CAD/JPY", "CAD/CHF", "CHF/JPY"
]

CAIRO_TZ = ZoneInfo("Africa/Cairo")


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
                return set(data.get("notified", []))
        except Exception:
            return set()
    return set()


def save_state(notified: set):
    recent = list(notified)[-1000:]
    with open(STATE_FILE, "w") as f:
        json.dump({"notified": recent}, f, indent=2)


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


def sym_to_yahoo(sym: str) -> str:
    return sym.replace("/", "") + "=X"


def get_data_twelvedata(symbol: str) -> pd.DataFrame:
    if not TWELVE_API_KEY:
        raise ValueError("TWELVE_API_KEY غير موجود")

    url = (
        f"https://api.twelvedata.com/time_series"
        f"?symbol={symbol}&interval={TIMEFRAME}&outputsize=500"
        f"&timezone=UTC&apikey={TWELVE_API_KEY}"
    )
    r = requests.get(url, timeout=20).json()

    if "values" not in r or r.get("status") == "error":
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


def get_data_yahoo(symbol: str) -> pd.DataFrame:
    y_sym = sym_to_yahoo(symbol)
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{y_sym}?interval={TIMEFRAME}&range=1mo"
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


def pine_ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def pine_atr(df: pd.DataFrame, length: int) -> pd.Series:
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

    trend = np.zeros(n, dtype=int)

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

    return pd.Series(dema_atr, index=df.index), pd.Series(trend, index=df.index), atr


def check_confirmed_flip(trend: pd.Series):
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

    return int(flip_val)


def scan_once():
    now_utc = datetime.now(timezone.utc)
    now_eg = now_utc.astimezone(CAIRO_TZ)
    print(f"🕒 القاهرة: {now_eg.strftime('%Y-%m-%d %H:%M')} | UTC: {now_utc.strftime('%Y-%m-%d %H:%M')}")

    if not is_forex_market_open(now_utc):
        print("⏸️ سوق الفوركس مغلق (عطلة نهاية الأسبوع).")
        return

    notified = load_state()
    state_changed = False

    td_available = bool(TWELVE_API_KEY)
    print(f"🔍 بدء الفحص (Dema 7 + ATR 14×1.7 + تأكيد {CONFIRM_CANDLES} شمعة + فلتر سبايك)...")

    for idx, sym in enumerate(PAIRS):
        used_twelve = False
        try:
            if sym == "XAU/USD" and is_gold_daily_break(now_utc):
                print("⏸️ الذهب في بريك الصيانة اليومي - تخطي مؤقت.")
                continue

            df = None

            if td_available:
                try:
                    df = get_data_twelvedata(sym)
                    used_twelve = True
                except Exception as e_td:
                    err_str = str(e_td)
                    print(f"⚠️ TwelveData فشل مع {sym}: {err_str}")

                    if ("429" in err_str or "credits" in err_str.lower()
                            or "limit" in err_str.lower() or "api key" in err_str.lower()):
                        td_available = False
                        print("🚫 تم تعطيل TwelveData لبقية هذا التشغيل (حد الطلبات/الكرديت).")

            if df is None:
                # منع الرجوع لـ Yahoo في الذهب عشان GC=F مش مطابق لـ XAU/USD الفوري
                if sym == "XAU/USD":
                    print("⚠️ تخطي الذهب XAU/USD (مفيش بيانات دقيقة من TwelveData حالياً، ومش هنستخدم GC=F الغلط).")
                    continue
                try:
                    df = get_data_yahoo(sym)
                    print(f"🔄 تم جلب {sym} من Yahoo كاحتياطي.")
                except Exception as e_yh:
                    print(f"❌ فشل جلب {sym} من Yahoo أيضاً: {e_yh}")
                    continue

            if len(df) < 200:
                print(f"⚠️ بيانات {sym} غير كافية.")
                continue

            now_ts = time.time()
            last_candle_open = df["time"].iloc[-1]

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

            last_closed_end = closed_df["time"].iloc[-1] + 3600
            if now_ts - last_closed_end > 3 * 3600:
                print(f"⚠️ بيانات {sym} قديمة - تخطي.")
                continue

            dema_atr, trend, atr_series = compute_backquant_exact(closed_df)
            confirmed = check_confirmed_flip(trend)

            name = sym.replace("/", "")
            price = closed_df["close"].iloc[-1]
            line_val = dema_atr.iloc[-1]
            atr_val = atr_series.iloc[-1]
            last_ts = int(closed_df["time"].iloc[-1])

            if confirmed is None:
                curr = "BUY/أخضر 🟢" if trend.iloc[-1] == 1 else ("SELL/أحمر 🔴" if trend.iloc[-1] == -1 else "أبيض ⚪")
                print(f"ℹ️ {name}: {curr} | DemaAtr={line_val:.5f} | ATR={atr_val:.5f}")
                continue

            signal_key = f"{name}_{confirmed}_{last_ts}"
            if signal_key in notified:
                print(f"⏭️ {name}: الإشارة ({confirmed}) لهذه الشمعة تم إرسالها مسبقاً.")
                continue

            # ===== فلتر 1: البعد عن خط المؤشر (منع الدخول في قمة/قاع سبايك) =====
            if pd.notna(atr_val) and atr_val > 0:
                dist_atr = abs(price - line_val) / atr_val
                if dist_atr > MAX_DIST_ATR_MULT:
                    print(f"⚠️ {name}: السعر بعيد عن الخط ({dist_atr:.2f}x ATR > {MAX_DIST_ATR_MULT}x) - تشبع/سبايك، إلغاء الإشارة.")
                    continue

                # ===== فلتر 2: شمعة التأكيد عملاقة (سبايك) =====
                c_high = closed_df["high"].iloc[-1]
                c_low = closed_df["low"].iloc[-1]
                c_open = closed_df["open"].iloc[-1]
                c_close = closed_df["close"].iloc[-1]

                c_range_atr = (c_high - c_low) / atr_val
                c_body_atr = abs(c_close - c_open) / atr_val

                if c_range_atr > MAX_CANDLE_RANGE_ATR or c_body_atr > MAX_CANDLE_BODY_ATR:
                    print(f"⚠️ {name}: شمعة تأكيد عملاقة (Range={c_range_atr:.2f}x, Body={c_body_atr:.2f}x ATR) - إلغاء الإشارة.")
                    continue

            # ===== فلتر 3: السعر الحالي أثناء الشمعة الجارية لم يكسر الخط عكسياً =====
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

            source_note = "TwelveData" if used_twelve else "Yahoo"

            if confirmed == 1:
                send_telegram(
                    f"🟢 <b>BUY إشارة مؤكدة (BackQuant DEMA ATR)</b>\n"
                    f"الزوج: <b>{name}</b>\n"
                    f"السعر: <code>{price:.5f}</code>\n"
                    f"خط DemaAtr: <code>{line_val:.5f}</code>\n"
                    f"التأكيد: <code>{CONFIRM_CANDLES} شمعة إغلاق بدون انعكاس</code>\n"
                    f"شمعة التأكيد: <code>{candle_time_eg} (القاهرة)</code>\n"
                    f"المصدر: <code>{source_note}</code>"
                )
                print(f"✅ BUY مؤكد {name} @ {price:.5f}")

            elif confirmed == -1:
                send_telegram(
                    f"🔴 <b>SELL إشارة مؤكدة (BackQuant DEMA ATR)</b>\n"
                    f"الزوج: <b>{name}</b>\n"
                    f"السعر: <code>{price:.5f}</code>\n"
                    f"خط DemaAtr: <code>{line_val:.5f}</code>\n"
                    f"التأكيد: <code>{CONFIRM_CANDLES} شمعة إغلاق بدون انعكاس</code>\n"
                    f"شمعة التأكيد: <code>{candle_time_eg} (القاهرة)</code>\n"
                    f"المصدر: <code>{source_note}</code>"
                )
                print(f"✅ SELL مؤكد {name} @ {price:.5f}")

            notified.add(signal_key)
            state_changed = True

        except Exception as e:
            print(f"❌ خطأ في {sym}: {e}")

        if idx < len(PAIRS) - 1:
            if used_twelve and td_available:
                time.sleep(8)
            else:
                time.sleep(0.5)

    if state_changed:
        save_state(notified)
        print("💾 تم حفظ الإشارات المرسلة في state.json")

    print("✔️ انتهى الفحص")


if __name__ == "__main__":
    scan_once()
