"""
بارگذاری و آماده‌سازی داده.

استراتژی هدف: پیش‌بینی مستقیم h-گام‌جلو (direct multi-step)
    r_h(t) = log(p_{t+h}) - log(p_t)
بازسازی قیمت در افق:  p_hat_{t+h} = exp( log(p_t)_واقعی + r_hat_h(t) )
p_t (قیمت origin) در زمان t شناخته است — نشتی نیست.

وقتی h=1 همان رفتار یک‌گام‌جلوی قدیمی حفظ می‌شود.

تقسیم: بر اساس زمان هدف با فاصله embargo=h بین آخرین هدف آموزش و اولین هدف آزمون.
"""
import numpy as np
import pandas as pd
import config


def _cyclical(df, col, period):
    a = 2 * np.pi * (df[col] - 1) / period
    return np.sin(a), np.cos(a)


def load_dataset(name):
    """خروجی: دیکشنری شامل ماتریس‌های فیچر هر خانواده مدل + هدف h-گام + قیمت/تاریخ."""
    cfg = config.DATASETS[name]
    df = pd.read_excel(cfg["file"], sheet_name=cfg["sheet"]).reset_index(drop=True)
    target = cfg["target"]
    h = cfg.get("forecast_horizon", 1)

    # داده ساعتی بعد از پایان فایل روزانه (۱۴۰۴/۰۲/۱۹) تعطیلی ندارد؛
    # برای از‌دست‌نرفتن ~۵ ماه داده، تعطیلی نامعلوم را با اکتشاف جمعه پر می‌کنیم
    # (جمعه=۷ → تعطیل). توصیه: برای دقت بیشتر با تقویم رسمی تعطیلات جایگزین شود.
    if "WeekendOrHoliday" in df.columns and df["WeekendOrHoliday"].isna().any():
        mask = df["WeekendOrHoliday"].isna()
        df.loc[mask, "WeekendOrHoliday"] = np.where(df.loc[mask, "WeekDay"] == 7, 2, 0)
        for k in (0, 1, 2):
            if f"Hol_{k}" in df.columns:
                df[f"Hol_{k}"] = (df["WeekendOrHoliday"] == k).astype(int)

    # لگاریتم قیمت و بازده یک‌گام (برای ورودی LSTM و وقفه‌های فیچر)
    df["_logp"] = np.log(df[target].astype(float))
    df["_ret"]  = df["_logp"].diff()

    # هدف مستقیم h-گام: r_h(t) = log(p_{t+h}) - log(p_t)
    df["_ret_h"]   = df["_logp"].shift(-h) - df["_logp"]
    # قیمت و تاریخ در زمان هدف (t+h) — برای ارزیابی و رسم نمودار
    df["_price_h"] = df[target].astype(float).shift(-h)
    df["_date_h"]  = df[cfg["date_col"]].shift(-h)

    # وقفه‌های بازده (فیچر ماناِ مشترک)
    ret_lag_cols = []
    for L in cfg["ret_lags"]:
        c = f"ret_lag{L}"
        df[c] = df["_ret"].shift(L)
        ret_lag_cols.append(c)

    # ---- فیچرهای تقویمی ----
    ordinal_cal = [c for c in ["hour", "month", "WeekDay", "WeekendOrHoliday"] if c in df.columns]
    cyc_cols    = [c for c in ["hour_sin", "hour_cos", "month_sin", "month_cos",
                               "wday_sin", "wday_cos"] if c in df.columns]
    onehot_cols = [c for c in ["Hol_0", "Hol_1", "Hol_2"] if c in df.columns]
    policy      = [c for c in config.POLICY_COLS if c in df.columns]

    # ذخیره exog کامل برای ARIMA قبل از dropna (شامل سطرهای آخر که target ندارند)
    arima_exog_cols = [c for c in (policy + cyc_cols) if c in df.columns]
    exog_arima_full = df[arima_exog_cols].fillna(0).astype(float).values
    logp_full       = df["_logp"].fillna(method="ffill").values

    # حذف سطرهای ناقص (NaN ناشی از diff/lag و h سطر آخر بدون target آینده)
    needed = (["_ret", "_ret_h", "_price_h"] + ret_lag_cols +
              policy + ordinal_cal + cyc_cols + onehot_cols)
    df_valid    = df.dropna(subset=[c for c in needed if c in df.columns])
    orig_indices = df_valid.index.values          # اندیس اصلی هر سطر در df قبل از reset
    df_model    = df_valid.reset_index(drop=True)

    n = len(df_model)

    # تقسیم زمانی بر اساس زمان هدف با فاصله embargo = h
    # train origins: [0, train_end)   →  train targets: [h, train_end+h)
    # embargo: h سطر بین آخرین origin آموزش و اولین origin آزمون
    # test origins:  [test_start, n)  →  test targets:  [test_start+h, n+h)
    split_origin = int(n * (1 - config.TEST_SIZE))
    train_end    = split_origin          # آخرین origin آموزش (exclusive)
    test_start   = split_origin + h      # اولین origin آزمون (با فاصله embargo=h)

    s = cfg["seasonal_period"]
    lstm_lag_feats = [c for c in ["ret_lag1", f"ret_lag{s}"] if c in df_model.columns]

    feats = {
        # درخت‌ها: ترتیبی خام + وقفه‌های بازده + سیاست
        "tree": ordinal_cal + ret_lag_cols + policy,
        # TWSVR: چرخه‌ای + one-hot + وقفه‌ها + سیاست (مقیاس‌بندی داخل مدل)
        "svr": cyc_cols + onehot_cols + ret_lag_cols + policy,
        # LSTM: فیچرهای پیوسته‌ی پنجره‌ای + وقفه فصلی + lag-1 + سیاست
        "lstm": cyc_cols + onehot_cols + lstm_lag_feats + policy,
        # ARIMAX: دامی‌های مداخله + فیچرهای چرخه‌ای به‌عنوان exog
        "arimax_exog": arima_exog_cols,
    }

    return {
        "name":               name,
        "df":                 df_model,
        "target":             target,
        # --- کلیدهای تقسیم ---
        "split":              train_end,          # backward compat (= train_end)
        "train_end":          train_end,
        "test_start":         test_start,
        "horizon":            h,
        # --- سری‌های اصلی ---
        "ret":                df_model["_ret"].values,       # بازده یک‌گام (فیچر ورودی)
        "ret_h":              df_model["_ret_h"].values,     # هدف h-گام
        "logp":               df_model["_logp"].values,      # log قیمت در origin
        "price":              df_model[target].astype(float).values,  # قیمت در origin
        # --- داده‌های آزمون ---
        "price_test":         df_model["_price_h"].values[test_start:],  # قیمت واقعی t+h
        "price_origins_test": df_model[target].astype(float).values[test_start:],  # قیمت t
        "date":               df_model[cfg["date_col"]].astype(str).values,
        "date_test":          df_model["_date_h"].astype(str).values[test_start:],
        # --- فیچرها و تنظیمات ---
        "feats":              feats,
        "lookback":           cfg["lstm_lookback"],
        "seasonal_period":    s,
        # --- برای ARIMA: exog کامل از df اصلی (شامل h سطر آخر حذف‌شده) ---
        "exog_arima_full":    exog_arima_full,    # shape (n_df_orig, n_exog)
        "orig_indices":       orig_indices,        # اندیس هر سطر df_model در df اصلی
    }


def split_xy(data, family):
    """
    ماتریس X (در زمان origin) و بردار y = r_h(origin) برای مدل‌های غیر-LSTM.
    train: origins [0, train_end) | آزمون: origins [test_start, n)
    فاصله embargo بین دو بازه: train و test هیچ overlap‌ای ندارند.
    """
    df        = data["df"]
    cols      = data["feats"][family]
    train_end  = data["train_end"]
    test_start = data["test_start"]

    X   = df[cols].astype(float).values
    y   = data["ret_h"]

    Xtr = X[:train_end]
    ytr = y[:train_end]
    Xte = X[test_start:]
    yte = y[test_start:]

    return Xtr, ytr, Xte, yte, cols


def reconstruct_test_price(data, ret_h_pred_test):
    """
    بازسازی قیمت در افق h از بازده h-گام پیش‌بینی‌شده.
        p_hat_{t+h} = exp( log(p_t)_واقعی + r_hat_h(t) )
    قیمت origin (p_t) در زمان t شناخته است — نشتی نیست.
    """
    test_start     = data["test_start"]
    logp_origin    = data["logp"][test_start:]          # log قیمت در زمان origin
    ret_h_pred     = np.asarray(ret_h_pred_test).ravel()
    assert len(logp_origin) == len(ret_h_pred), (len(logp_origin), len(ret_h_pred))
    p_hat  = np.exp(logp_origin + ret_h_pred)
    p_true = data["price_test"]                         # قیمت واقعی t+h
    return p_true, p_hat
