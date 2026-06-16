"""
نقطه ورود پروژه.

اجرا:
    python run.py            # هر دو دیتاست، همه مدل‌ها (با کش)
    python run.py daily      # فقط روزانه
    python run.py hourly     # فقط ساعتی

خروجی: جدول سنجه‌ها در کنسول + فایل results/results_<dataset>.xlsx
شامل سنجه‌ها، ماتریس‌های Diebold-Mariano، پیش‌بینی‌ها و نمودارهای PNG.
برای آموزش مجدد همه مدل‌ها: در config.py مقدار FORCE_RETRAIN=True بگذارید.
"""
import sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

import config
from src import data as D
from src import metrics as M
from src import plots as P
from src.models import RUNNERS


def run_dataset(name):
    print(f"\n{'='*64}\n  دیتاست: {name}\n{'='*64}")

    # حذف کش مدل‌ها در صورت FORCE_RETRAIN (فقط برای این دیتاست)
    if config.FORCE_RETRAIN:
        deleted = [f for f in config.ARTIFACT_DIR.glob(f"{name}__*") if f.unlink() is None]
        if deleted:
            print(f"  [FORCE_RETRAIN] {len(deleted)} فایل کش حذف شد.")

    data = D.load_dataset(name)
    y_true  = data["price_test"]          # قیمت واقعی در زمان هدف t+h
    p_orig  = data["price_origins_test"]  # قیمت origin برای محاسبه DirAcc
    h       = data["horizon"]
    n_train = data["train_end"]
    n_test  = len(y_true)
    print(f"نمونه‌ها: {len(data['df'])} | train={n_train} | embargo={h} | test={n_test} | h={h}")

    rows, preds = [], {}
    for mname, runner in RUNNERS.items():
        t0 = time.time()
        try:
            p_hat = np.asarray(runner(data), float)
            sc    = M.evaluate(y_true, p_hat)
            sc["DirAcc(%)"] = M.dir_acc(y_true, p_hat, p_orig)
            sc["model"] = mname
            sc["sec"]   = round(time.time() - t0, 1)
            rows.append(sc)
            preds[mname] = p_hat
            print(f"  ✓ {mname:15s} MAE={sc['MAE']:.0f}  RMSE={sc['RMSE']:.0f}  "
                  f"MAPE={sc['MAPE(%)']:.2f}%  DirAcc={sc['DirAcc(%)']:.1f}%  ({sc['sec']}s)")
        except Exception as e:
            import traceback
            print(f"  ✗ {mname:15s} خطا: {e}")
            traceback.print_exc()

    metrics_df = (pd.DataFrame(rows)
                  .set_index("model")
                  [["MAE", "RMSE", "MAPE(%)", "DirAcc(%)", "sec"]]
                  .sort_values("RMSE"))

    # سنجه‌های مهارت نسبت به گام تصادفی
    if "Naive_RW" in preds:
        rw_mae  = M.mae(y_true, preds["Naive_RW"])
        rw_rmse = M.rmse(y_true, preds["Naive_RW"])
        metrics_df["MASE_vs_RW"]       = (metrics_df["MAE"]  / rw_mae).round(4)
        metrics_df["RMSE_ratio_vs_RW"] = (metrics_df["RMSE"] / rw_rmse).round(4)

    dm_sq = M.dm_matrix(y_true, preds, loss="squared",  h=h)
    dm_ab = M.dm_matrix(y_true, preds, loss="absolute", h=h)

    # ذخیره نتایج در Excel
    out = config.RESULTS_DIR / f"results_{name}.xlsx"
    with pd.ExcelWriter(out) as w:
        metrics_df.to_excel(w, sheet_name="metrics")
        dm_sq.to_excel(w, sheet_name="DM_pvalue_squared")
        dm_ab.to_excel(w, sheet_name="DM_pvalue_absolute")
        # پیش‌بینی‌ها با تاریخ‌های هدف (t+h) به‌عنوان اندیس
        pd.DataFrame(
            {"actual": y_true, **preds},
            index=data["date_test"],
        ).to_excel(w, sheet_name="predictions")

    print(f"\n  بهترین مدل بر اساس RMSE: {metrics_df.index[0]}")
    print(f"  نتایج ذخیره شد: {out}")

    # رسم نمودارها
    P.make_all_plots(name, data, metrics_df, preds, y_true)
    fig_dir = config.RESULTS_DIR / "figures" / name
    print(f"  نمودارها ذخیره شدند: {fig_dir}")

    return metrics_df, dm_sq


def main():
    sel = sys.argv[1:] if len(sys.argv) > 1 else ["daily", "hourly"]
    for name in sel:
        if name not in config.DATASETS:
            print(f"دیتاست نامعتبر: {name}"); continue
        run_dataset(name)
    print("\nپایان.")


if __name__ == "__main__":
    main()
