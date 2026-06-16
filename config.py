"""
پیکربندی مرکزی پروژه پیش‌بینی قیمت برق سبز.
همه مسیرها، تنظیمات split، هایپرپارامترها و فلگ‌ها اینجاست.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"   # مدل‌های ذخیره‌شده
RESULTS_DIR = ROOT / "results"      # خروجی نتایج
for d in (ARTIFACT_DIR, RESULTS_DIR):
    d.mkdir(exist_ok=True)

# --- دو دیتاست ---
DATASETS = {
    "daily": {
        "file": DATA_DIR / "report_price_daily_features.xlsx",
        "sheet": "Sheet1",
        "date_col": "PersianDate",
        "target": "AverageGreen",
        "lstm_lookback": 60,
        "ret_lags": [1, 2, 7],            # وقفه‌های بازده برای مدل‌های ML
        "cyc": {"month": 12, "WeekDay": 7},
        "seasonal_period": 7,             # دوره فصلی: هفتگی
        "forecast_horizon": 7,            # افق پیش‌بینی مستقیم h-گام
    },
    "hourly": {
        "file": DATA_DIR / "DataSaatiPayanname_features.xlsx",
        "sheet": "Sheet1",
        "date_col": "date",
        "target": "Average final market price",
        "lstm_lookback": 168,
        "ret_lags": [1, 24, 168],
        "cyc": {"hour": 24, "month": 12, "WeekDay": 7},
        "seasonal_period": 24,            # دوره فصلی: روزانه (۲۴ ساعت)
        "forecast_horizon": 24,           # افق پیش‌بینی مستقیم h-گام
    },
}

# ستون‌های سیاستی مشترک (Pol_AnnualRegime عمداً حذف شده: هم‌خطی با Mada16/تورم)
POLICY_COLS = ["Pol_BoardLaunch", "Pol_Retailers", "Pol_FreeBoard",
               "Pol_TradeDirective", "Pol_Mada16_Pct"]

# نسبت تقسیم زمانی (بدون شافل)
TEST_SIZE = 0.20

# --- کنترل اجرا ---
FORCE_RETRAIN = True    # True => همه مدل‌ها دوباره train می‌شوند (کش نادیده گرفته می‌شود)
RANDOM_STATE = 42

# سقف نمونه برای TWSVR (دوگان QP در ابعاد m×m؛ برای داده ساعتی زیرنمونه می‌شود)
TWSVR_MAX_TRAIN = 3000

# هایپرپارامترها
XGB_PARAMS = dict(n_estimators=400, max_depth=5, learning_rate=0.05,
                  subsample=0.9, colsample_bytree=0.9, random_state=RANDOM_STATE)
RF_PARAMS = dict(n_estimators=400, max_depth=12, n_jobs=-1, random_state=RANDOM_STATE)
TWSVR_PARAMS = dict(C1=1.0, C2=1.0, eps1=0.1, eps2=0.1, kernel="linear", gamma=0.1)
LSTM_PARAMS = dict(units=64, layers=2, dropout=0.2, epochs=40, batch_size=32,
                   patience=6, learning_rate=1e-3)
# ترتیب ARIMA(p,d,q) روی لگاریتم قیمت؛ d=1 یعنی مدل‌سازی بازده لگاریتمی
ARIMA_ORDER = (2, 1, 2)
# فعال‌کردن SARIMA فصلی برای ساعتی (s=24)؛ پیش‌فرض غیرفعال — روی سری کامل ساعتی کُند است
SARIMA_SEASONAL = False
