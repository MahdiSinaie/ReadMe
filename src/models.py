"""
تعریف، آموزش، پیش‌بینی و کش‌کردن همه مدل‌ها.

هر تابع run_*(data) خروجی واحدی می‌دهد: بردار قیمت پیش‌بینی‌شده در افق h
برای origins آزمون (سطح قیمت، نه بازده) تا همه مدل‌ها با یک مقیاس مقایسه شوند.

کش‌کردن: اگر فایل مدل موجود باشد و config.FORCE_RETRAIN=False، مدل از دیسک خوانده
می‌شود. مدل‌های ساده (Naive_RW، Naive_Seasonal) نیاز به آموزش یا کش ندارند.
"""
import os, joblib, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

import config
from src import data as D
from src.twsvr import TWSVR

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def _path(name, model):
    return config.ARTIFACT_DIR / f"{name}__{model}"


def _cached(name, model, ext):
    p = config.ARTIFACT_DIR / f"{name}__{model}.{ext}"
    return p, (p.exists() and not config.FORCE_RETRAIN)


# ----------------------------- XGBoost -----------------------------
def run_xgb(data):
    Xtr, ytr, Xte, _, _ = D.split_xy(data, "tree")
    p, hit = _cached(data["name"], "xgb", "joblib")
    if hit:
        m = joblib.load(p)
    else:
        m = XGBRegressor(**config.XGB_PARAMS).fit(Xtr, ytr)
        joblib.dump(m, p)
    return D.reconstruct_test_price(data, m.predict(Xte))[1]


# -------------------------- Random Forest --------------------------
def run_rf(data):
    Xtr, ytr, Xte, _, _ = D.split_xy(data, "tree")
    p, hit = _cached(data["name"], "rf", "joblib")
    if hit:
        m = joblib.load(p)
    else:
        m = RandomForestRegressor(**config.RF_PARAMS).fit(Xtr, ytr)
        joblib.dump(m, p)
    return D.reconstruct_test_price(data, m.predict(Xte))[1]


# ------------------------------ TWSVR ------------------------------
def run_twsvr(data):
    Xtr, ytr, Xte, _, _ = D.split_xy(data, "svr")
    p, hit = _cached(data["name"], "twsvr", "joblib")
    if hit:
        bundle = joblib.load(p)
        sc, m = bundle["scaler"], bundle["model"]
    else:
        sc = StandardScaler().fit(Xtr)
        Xtr_s = sc.transform(Xtr)
        # زیرنمونه برای داده بزرگ (ابعاد QP = m×m)
        if len(Xtr_s) > config.TWSVR_MAX_TRAIN:
            rng = np.random.RandomState(config.RANDOM_STATE)
            idx = rng.choice(len(Xtr_s), config.TWSVR_MAX_TRAIN, replace=False)
            Xtr_s, ytr = Xtr_s[idx], ytr[idx]
        m = TWSVR(**config.TWSVR_PARAMS).fit(Xtr_s, ytr)
        joblib.dump({"scaler": sc, "model": m}, p)
    return D.reconstruct_test_price(data, m.predict(sc.transform(Xte)))[1]


# ------------------------------ ARIMA ------------------------------
def run_arima(data):
    """
    پیش‌بینی h-گام‌جلو ARIMAX به روش غلتکی:
    مدل یک‌بار روی train برازش می‌شود؛ سپس برای هر origin آزمون
    با داده واقعی (Kalman update, refit=False) تمدید و h گام پیش‌بینی می‌شود.
    توجه: این روش روی سری ساعتی به‌دلیل تعداد زیاد origins کندتر است.
    """
    import statsmodels.api as sm

    train_end  = data["train_end"]
    test_start = data["test_start"]
    h          = data["horizon"]
    logp       = data["logp"]
    n          = len(logp)

    exog_df      = data["df"][data["feats"]["arimax_exog"]].astype(float).values
    exog_full    = data["exog_arima_full"]   # exog از df کامل (شامل h سطر آخر)
    orig_indices = data["orig_indices"]       # اندیس هر سطر df_model در df اصلی
    n_exog       = exog_df.shape[1]

    p_path, hit = _cached(data["name"], "arima", "joblib")
    if hit:
        res = joblib.load(p_path)
    else:
        seasonal_order = (0, 0, 0, 0)
        if config.SARIMA_SEASONAL and data["name"] == "hourly":
            seasonal_order = (1, 0, 1, 24)
        exog_train = exog_df[:train_end] if n_exog > 0 else None
        res = sm.tsa.SARIMAX(
            logp[:train_end],
            exog=exog_train,
            order=config.ARIMA_ORDER,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        joblib.dump(res, p_path)

    # تمدید مدل با داده‌های embargo (بین train_end و test_start)
    if test_start > train_end:
        exog_emb = exog_df[train_end:test_start] if n_exog > 0 else None
        res_ext = res.append(logp[train_end:test_start], exog=exog_emb, refit=False)
    else:
        res_ext = res

    # پیش‌بینی h-گام‌جلو به صورت غلتکی روی origins آزمون
    n_test = n - test_start
    preds  = np.zeros(n_test)

    for k in range(n_test):
        t = test_start + k
        if k > 0:
            # الحاق مشاهده واقعی origin قبلی (Kalman update)
            exog_new = exog_df[t - 1 : t] if n_exog > 0 else None
            res_ext  = res_ext.append(logp[t - 1 : t], exog=exog_new, refit=False)

        # exog برای h گام آینده — فیچرهای تقویمی/سیاستی آینده در df اصلی موجودند
        orig_t = orig_indices[t]
        if n_exog > 0:
            future_exog = exog_full[orig_t + 1 : orig_t + h + 1]
            if len(future_exog) < h:
                # پدینگ با آخرین مقدار در صورت کمبود سطر
                future_exog = np.pad(
                    future_exog, ((0, h - len(future_exog)), (0, 0)), mode="edge"
                )
        else:
            future_exog = None

        fc = res_ext.get_forecast(steps=h, exog=future_exog)
        # مدل روی log-price برازش شده؛ exp برای برگشت به سطح قیمت
        pm = fc.predicted_mean
        preds[k] = np.exp(float(pm.iloc[-1] if hasattr(pm, "iloc") else pm[-1]))

    return preds


# ------------------------------ LSTM -------------------------------
def _build_sequences(data):
    """
    ساخت دنباله‌های LSTM برای پیش‌بینی مستقیم h-گام.
    پنجره ورودی (look_back نمونه) در زمان origin t → هدف r_h(t).
    مقیاس‌بندی فقط با آماره‌های train (بدون نشت).
    """
    feat_cols = data["feats"]["lstm"]
    df        = data["df"]
    ret       = data["ret"].reshape(-1, 1)       # بازده یک‌گام: ورودی تاریخی
    ret_h     = data["ret_h"].reshape(-1, 1)     # هدف h-گام
    exog      = df[feat_cols].astype(float).values
    F         = np.hstack([ret, exog])

    look       = data["lookback"]
    h          = data["horizon"]
    train_end  = data["train_end"]
    test_start = data["test_start"]
    n          = len(F)

    # مقیاس‌بندی فقط با آماره‌های train
    sx = StandardScaler().fit(F[:train_end])
    Fs = sx.transform(F)
    sy = StandardScaler().fit(ret_h[:train_end])
    ys = sy.transform(ret_h).ravel()

    X_list, y_list, orig_list = [], [], []
    # origins معتبر: t در [look, n) — train و test (embargo حذف می‌شود)
    for t in range(look, n):
        if t < train_end or t >= test_start:
            X_list.append(Fs[t - look : t])
            y_list.append(ys[t])
            orig_list.append(t)

    X        = np.array(X_list)
    y_arr    = np.array(y_list)
    orig_arr = np.array(orig_list)

    tr = orig_arr < train_end
    te = orig_arr >= test_start
    return X[tr], y_arr[tr], X[te], orig_arr[te], sy, X.shape[2]


def run_lstm(data):
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    tf.random.set_seed(config.RANDOM_STATE)

    Xtr, ytr, Xte, _, sy, nfeat = _build_sequences(data)
    p, hit = _cached(data["name"], "lstm", "keras")
    if hit:
        model = load_model(p)
    else:
        h_p      = config.LSTM_PARAMS
        n_layers = h_p.get("layers", 2)
        layers   = []
        for i in range(n_layers):
            layers.append(LSTM(h_p["units"], return_sequences=(i < n_layers - 1)))
            layers.append(Dropout(h_p["dropout"]))
        model = Sequential(
            [Input((data["lookback"], nfeat))] + layers +
            [Dense(32, activation="relu"), Dense(1)]
        )
        model.compile(optimizer=Adam(learning_rate=h_p.get("learning_rate", 1e-3)),
                      loss="mse")
        es  = EarlyStopping(patience=h_p["patience"], restore_best_weights=True)
        rlr = ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                patience=max(1, h_p["patience"] // 2), min_lr=1e-6)
        model.fit(Xtr, ytr, validation_split=0.1, epochs=h_p["epochs"],
                  batch_size=h_p["batch_size"], verbose=0, callbacks=[es, rlr])
        model.save(p)

    ret_h_pred = sy.inverse_transform(model.predict(Xte, verbose=0)).ravel()
    return D.reconstruct_test_price(data, ret_h_pred)[1]


# -------------------------- Naive Baselines --------------------------
def run_naive_rw(data):
    """
    گام تصادفی h-گام: p_hat_{t+h} = p_t (بازده h-گام = صفر).
    بدون آموزش.
    """
    price      = data["price"]
    test_start = data["test_start"]
    return price[test_start:]


def run_naive_seasonal(data):
    """
    فصلی h-گام: p_hat_{t+h} = p_{t+h-s} (آخرین مقدار هم‌فصل در دسترس در t).
    وقتی h == s: به Naive_RW تبدیل می‌شود.
    بدون آموزش.
    """
    price      = data["price"]
    test_start = data["test_start"]
    s          = data["seasonal_period"]
    h          = data["horizon"]
    n          = len(price)
    # برای origin t: پیش‌بینی = price[t + h - s]
    return price[test_start + h - s : n + h - s]


RUNNERS = {
    "LSTM":           run_lstm,
    "XGBoost":        run_xgb,
    "RandomForest":   run_rf,
    "TWSVR":          run_twsvr,
    "ARIMA":          run_arima,
    "Naive_RW":       run_naive_rw,
    "Naive_Seasonal": run_naive_seasonal,
}
