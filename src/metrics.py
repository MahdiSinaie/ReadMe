"""سنجه‌های ارزیابی و آزمون Diebold-Mariano."""
import numpy as np
from scipy.stats import t as t_dist


def mae(y, p):  return float(np.mean(np.abs(y - p)))
def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))
def mape(y, p): return float(np.mean(np.abs((y - p) / y)) * 100)


def dir_acc(y_true, y_pred, p_origin):
    """
    دقت جهت (Directional Accuracy): درصد نقاطی که جهت پیش‌بینی‌شده
    sign(p_hat_{t+h} - p_t) با جهت واقعی sign(p_{t+h} - p_t) یکسان است.
    """
    y_true   = np.asarray(y_true,   float)
    y_pred   = np.asarray(y_pred,   float)
    p_origin = np.asarray(p_origin, float)
    return float(np.mean(np.sign(y_true - p_origin) == np.sign(y_pred - p_origin)) * 100)


def evaluate(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {"MAE": mae(y_true, y_pred), "RMSE": rmse(y_true, y_pred), "MAPE(%)": mape(y_true, y_pred)}


def diebold_mariano(y_true, p1, p2, h=1, loss="squared"):
    """
    آزمون Diebold-Mariano برای برابری دقت دو پیش‌بینی.
    H0: دو مدل دقت برابر دارند.
    خروجی: (آماره DM، p-value دوطرفه). DM<0 یعنی مدل ۱ بهتر است.
    از تصحیح Harvey-Leybourne-Newbold برای نمونه کوچک استفاده می‌شود.
    h: افق پیش‌بینی — برای تصحیح واریانس بلندمدت HAC استفاده می‌شود.
    """
    y_true = np.asarray(y_true, float)
    e1 = y_true - np.asarray(p1, float)
    e2 = y_true - np.asarray(p2, float)
    if loss == "squared":
        d = e1 ** 2 - e2 ** 2
    elif loss == "absolute":
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError(loss)
    n = len(d)
    d_bar = d.mean()
    # واریانس بلندمدت با وقفه‌های h-1
    gamma0 = np.mean((d - d_bar) ** 2)
    gammas = [np.mean((d[k:] - d_bar) * (d[:-k] - d_bar)) for k in range(1, h)]
    var_d = (gamma0 + 2 * sum(gammas)) / n
    if var_d <= 0:
        return float("nan"), float("nan")
    dm = d_bar / np.sqrt(var_d)
    # تصحیح HLN
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_star = dm * corr
    p_value = 2 * t_dist.cdf(-abs(dm_star), df=n - 1)
    return float(dm_star), float(p_value)


def dm_matrix(y_true, preds: dict, loss="squared", h=1):
    """ماتریس p-value آزمون DM بین تمام جفت مدل‌ها. h: افق پیش‌بینی برای تصحیح HAC."""
    import pandas as pd
    names = list(preds)
    M = pd.DataFrame(index=names, columns=names, dtype=float)
    for i in names:
        for j in names:
            if i == j:
                M.loc[i, j] = np.nan
            else:
                _, pv = diebold_mariano(y_true, preds[i], preds[j], h=h, loss=loss)
                M.loc[i, j] = round(pv, 4)
    return M
