import os
import json
import requests
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # ضروری برای اجرا روی سرور بدون مانیتور (GitHub Actions)
import matplotlib.pyplot as plt
from datetime import datetime, timezone
import warnings
warnings.filterwarnings("ignore")

# ==========================================
# ۱. تنظیمات از متغیرهای محیطی (GitHub Secrets)
# ==========================================
BOT_TOKEN       = os.environ.get("TELEGRAM_BOT_TOKEN")
CHAT_ID         = os.environ.get("TELEGRAM_CHAT_ID")
ACCOUNT_CAPITAL = float(os.environ.get("ACCOUNT_CAPITAL", "10000"))
RISK_PER_TRADE  = float(os.environ.get("RISK_PER_TRADE", "0.01"))
LEVERAGE        = 100
STATE_FILE      = "state.json"
CHART_FILE      = "gold_signal_chart.png"

# پارامترهای تاییدشده در بک‌تست ۱ ساله (+22.36% | PF: 1.73 | MaxDD: -5.18%)
ATR_SL_MULT     = 1.5
RR_RATIO        = 2.5
BE_TRIGGER_RR   = 1.0
TRAIL_ATR_MULT  = 1.5

def load_last_candle():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f).get("last_signal_candle", "")
        except Exception:
            return ""
    return ""

def save_last_candle(candle_time: str):
    with open(STATE_FILE, "w") as f:
        json.dump({"last_signal_candle": candle_time}, f)

def send_telegram_text(message: str):
    if not BOT_TOKEN or not CHAT_ID:
        print("خطا: TELEGRAM_BOT_TOKEN یا TELEGRAM_CHAT_ID تنظیم نشده است.")
        print(message)
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": message, "parse_mode": "HTML"}
    resp = requests.post(url, json=payload, timeout=15)
    print(f"Telegram text status: {resp.status_code}")

def send_telegram_photo(image_path: str, caption: str):
    if not BOT_TOKEN or not CHAT_ID:
        print("خطا: TELEGRAM_BOT_TOKEN یا TELEGRAM_CHAT_ID تنظیم نشده است.")
        print(caption)
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(image_path, "rb") as photo:
        files = {"photo": photo}
        data = {"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"}
        resp = requests.post(url, data=data, files=files, timeout=30)
    print(f"Telegram photo status: {resp.status_code}")

def generate_signal_chart(df_slice: pd.DataFrame, signal: int, entry: float, sl: float, be: float, tp: float, candle_time: str):
    """رسم نمودار کندلی ۴ ساعته طلا به همراه EMA50 و خطوط ورود، حد ضرر، ریسک‌فری و حد سود"""
    plot_df = df_slice.tail(55).reset_index()
    x = np.arange(len(plot_df))

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    # رسم کندل‌ها (بدنه و شدو)
    for i, row in plot_df.iterrows():
        color = "#22c55e" if row["Close"] >= row["Open"] else "#ef4444"
        ax.plot([i, i], [row["Low"], row["High"]], color=color, linewidth=1.1, zorder=2)
        body_bottom = min(row["Open"], row["Close"])
        body_height = max(abs(row["Close"] - row["Open"]), 0.2)
        ax.bar(i, body_height, bottom=body_bottom, width=0.6, color=color, edgecolor=color, zorder=3)

    # رسم EMA50
    ax.plot(x, plot_df["EMA50"], color="#38bdf8", linewidth=1.6, label="EMA 50", zorder=4)

    # خطوط افقی معامله (Entry, SL, BE, TP)
    ax.axhline(entry, color="#facc15", linestyle="-",  linewidth=1.5, label=f"Entry: ${entry:,.2f}")
    ax.axhline(sl,    color="#f43f5e", linestyle="--", linewidth=1.5, label=f"SL: ${sl:,.2f}")
    ax.axhline(be,    color="#a855f7", linestyle=":",  linewidth=1.4, label=f"BE (1:1): ${be:,.2f}")
    ax.axhline(tp,    color="#10b981", linestyle="--", linewidth=1.5, label=f"TP (1:2.5): ${tp:,.2f}")

    # علامت فلش روی کندل سیگنال (آخرین کندل بسته‌شده)
    sig_idx = len(plot_df) - 1
    if signal == 1:
        ax.scatter(sig_idx, plot_df.loc[sig_idx, "Low"] - 8, marker="^", color="#22c55e", s=140, zorder=5)
        title_dir = "BUY SIGNAL"
    else:
        ax.scatter(sig_idx, plot_df.loc[sig_idx, "High"] + 8, marker="v", color="#ef4444", s=140, zorder=5)
        title_dir = "SELL SIGNAL"

    # تنظیم محور افقی (تاریخ)
    tick_indices = np.linspace(0, len(plot_df) - 1, 7, dtype=int)
    tick_labels = [plot_df.loc[idx, "Datetime"].strftime("%m-%d %H:%M") if "Datetime" in plot_df.columns
                   else plot_df.iloc[idx, 0].strftime("%m-%d %H:%M") for idx in tick_indices]
    ax.set_xticks(tick_indices)
    ax.set_xticklabels(tick_labels, fontsize=9, color="#cbd5e1")

    ax.set_title(f"XAUUSD (4H) — {title_dir} | {candle_time}", fontsize=13, fontweight="bold", color="#f8fafc", pad=12)
    ax.set_ylabel("Price ($)", color="#cbd5e1")
    ax.grid(True, linestyle="--", alpha=0.18, color="#94a3b8")
    ax.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=9)

    plt.tight_layout()
    plt.savefig(CHART_FILE, facecolor=fig.get_facecolor())
    plt.close(fig)

def run_scanner():
    print("در حال دریافت داده‌های زنده طلا، DXY و US10Y...")
    gold = yf.download("GC=F", period="60d", interval="1h", progress=False)
    dxy  = yf.download("DX-Y.NYB", period="60d", interval="1d", progress=False)
    tnx  = yf.download("^TNX", period="60d", interval="1d", progress=False)

    for df_temp in [gold, dxy, tnx]:
        if isinstance(df_temp.columns, pd.MultiIndex):
            df_temp.columns = df_temp.columns.get_level_values(0)

    # تبدیل به تایم‌فریم ۴ ساعته
    df = gold.resample("4h").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna()

    # لایه کلان (Macro) با شیفت ۱ روزه
    macro = pd.DataFrame(index=dxy.index)
    macro["DXY_Close"] = dxy["Close"]
    macro["DXY_EMA20"] = dxy["Close"].ewm(span=20, adjust=False).mean()
    macro["TNX_Close"] = tnx["Close"]
    macro["TNX_EMA20"] = tnx["Close"].ewm(span=20, adjust=False).mean()

    macro["Macro_Score"] = np.where(
        (macro["DXY_Close"] < macro["DXY_EMA20"]) & (macro["TNX_Close"] < macro["TNX_EMA20"]), 1,
        np.where((macro["DXY_Close"] > macro["DXY_EMA20"]) & (macro["TNX_Close"] > macro["TNX_EMA20"]), -1, 0)
    )

    df.index = df.index.tz_localize(None)
    macro.index = macro.index.tz_localize(None)
    df["Date"] = df.index.normalize()
    macro_shifted = macro[["DXY_Close", "TNX_Close", "Macro_Score"]].shift(1)
    df = df.merge(macro_shifted, left_on="Date", right_index=True, how="left").ffill().dropna()

    # اندیکاتورها
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()

    tr = pd.concat([
        df["High"] - df["Low"],
        np.abs(df["High"] - df["Close"].shift(1)),
        np.abs(df["Low"] - df["Close"].shift(1))
    ], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()

    df["High_Break"] = df["High"].rolling(12).max().shift(1)
    df["Low_Break"]  = df["Low"].rolling(12).min().shift(1)
    df["Hour_UTC"]   = df.index.hour
    df["Active_Session"] = df["Hour_UTC"].between(7, 20)
    df.dropna(inplace=True)

    # شرط‌های ورود
    buy_cond  = df["Active_Session"] & (df["Close"] > df["EMA50"]) & (df["Close"] > df["High_Break"]) & (df["Macro_Score"] >= 0)
    sell_cond = df["Active_Session"] & (df["Close"] < df["EMA50"]) & (df["Close"] < df["Low_Break"])  & (df["Macro_Score"] <= 0)
    df["Signal"] = np.where(buy_cond, 1, np.where(sell_cond, -1, 0))

    # بررسی آخرین کندل بسته‌شده (iloc[-2])
    closed_df   = df.iloc[:-1]
    last        = closed_df.iloc[-1]
    candle_time = closed_df.index[-1].strftime("%Y-%m-%d %H:%M UTC")
    now_utc_hour = datetime.now(timezone.utc).hour
    is_manual   = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"

    price  = last["Close"]
    atr    = last["ATR"]
    r_dist = atr * ATR_SL_MULT
    signal = int(last["Signal"])

    # محاسبه حجم و مارجین برای اهرم 1:100
    risk_usd   = ACCOUNT_CAPITAL * RISK_PER_TRADE
    oz_size    = risk_usd / r_dist
    lot_size   = oz_size / 100.0
    margin_req = (price * oz_size) / LEVERAGE

    macro_str = "🟢 صعودی (دلار/اوراق ضعیف)" if last["Macro_Score"] == 1 else ("🔴 نزولی (دلار/اوراق قوی)" if last["Macro_Score"] == -1 else "🟡 خنثی")
    trend_str = "🟢 بالای EMA50" if price > last["EMA50"] else "🔴 زیر EMA50"

    last_sent = load_last_candle()

    # ارسال سیگنال جدید همراه با تصویر نمودار
    if signal != 0 and candle_time != last_sent:
        is_buy = (signal == 1)
        direction = "🚀 خرید (BUY)" if is_buy else "🔻 فروش (SELL)"
        sl_p = price - r_dist if is_buy else price + r_dist
        be_p = price + (r_dist * BE_TRIGGER_RR) if is_buy else price - (r_dist * BE_TRIGGER_RR)
        tp_p = price + (r_dist * RR_RATIO) if is_buy else price - (r_dist * RR_RATIO)
        trail_dist = atr * TRAIL_ATR_MULT

        generate_signal_chart(closed_df, signal, price, sl_p, be_p, tp_p, candle_time)

        caption = (
            f"<b>🔔 سیگنال جدید انس جهانی طلا (XAUUSD - 4H)</b>\n"
            f"🕒 کندل: <code>{candle_time}</code>\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"📌 جهت: <b>{direction}</b>\n"
            f"💰 قیمت ورود: <code>${price:,.2f}</code>\n"
            f"🛑 حد ضرر اولیه (SL): <code>${sl_p:,.2f}</code>\n"
            f"🛡 نقطه ریسک‌فری (1:1): <code>${be_p:,.2f}</code>\n"
            f"🎯 حد سود نهایی (TP): <code>${tp_p:,.2f}</code>\n"
            f"🔄 فاصله تریلینگ بعد از BE: <code>${trail_dist:.2f}</code>\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"⚖️ <b>مدیریت ریسک (اهرم 1:{LEVERAGE})</b>\n"
            f"• حجم مجاز ({RISK_PER_TRADE*100:.1f}% ریسک): <b>{lot_size:.2f} لات</b>\n"
            f"• مارجین درگیر: <code>${margin_req:,.2f}</code>\n"
            f"• وضعیت کلان: {macro_str}\n"
            f"• نوسان (ATR14): <code>${atr:.2f}</code>"
        )
        send_telegram_photo(CHART_FILE, caption)
        save_last_candle(candle_time)

        if os.path.exists(CHART_FILE):
            os.remove(CHART_FILE)

    # گزارش سلامت روزانه ساعت 12 UTC یا در اجرای دستی
    elif now_utc_hour == 12 or is_manual:
        msg = (
            f"<b>💓 گزارش وضعیت ربات طلا (4H Quant)</b>\n"
            f"🕒 کندل: <code>{candle_time}</code>\n"
            f"💰 قیمت انس: <code>${price:,.2f}</code>\n"
            f"🌍 وضعیت کلان: {macro_str}\n"
            f"📈 روند 4H: {trend_str}\n"
            f"📊 نوسان (ATR14): <code>${atr:.2f}</code>\n"
            f"⚖️ حجم مجاز فعلی: <b>{lot_size:.2f} لات</b> (مارجین: <code>${margin_req:,.2f}</code>)\n"
            f"⏳ سیگنال فعلی: <b>صبر (WAIT)</b>"
        )
        send_telegram_text(msg)
    else:
        print(f"[{candle_time}] No new signal. Price: ${price:,.2f}")

if __name__ == "__main__":
    run_scanner()
