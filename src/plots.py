"""
رسم نمودارهای ارزیابی پیش‌بینی h-گام.
خروجی: PNG در results/figures/<dataset>/  با حداقل ۱۲۰ dpi.
فقط matplotlib — بدون seaborn.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config


def _save(fig, path, dpi=120):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def make_all_plots(name, data, metrics_df, preds, y_true):
    """رسم چهار نمودار برای دیتاست name و ذخیره در results/figures/<name>/."""
    fig_dir = config.RESULTS_DIR / "figures" / name
    fig_dir.mkdir(parents=True, exist_ok=True)

    dates = data["date_test"]
    h     = data["horizon"]
    x     = np.arange(len(y_true))

    # ---- (a) سری زمانی: واقعی + ۳ مدل برتر بر اساس RMSE + Naive_RW ----
    top3        = metrics_df.sort_values("RMSE").index[:3].tolist()
    plot_models = list(dict.fromkeys(top3 + ["Naive_RW"]))
    colors      = plt.cm.tab10.colors

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(x, y_true, label="Actual", color="black", linewidth=1.3, zorder=5)
    for i, m in enumerate(plot_models):
        if m in preds:
            ax.plot(x, preds[m], label=m, linewidth=0.9, alpha=0.8,
                    color=colors[i % len(colors)])

    step = max(1, len(x) // 14)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(dates[::step], rotation=45, ha="right", fontsize=7)
    ax.set_title(f"{name} — Actual vs Predicted  (test set, h={h})")
    ax.set_xlabel("Target Date")
    ax.set_ylabel("Price")
    ax.legend(fontsize=8)
    plt.tight_layout()
    _save(fig, fig_dir / "timeseries.png")

    # ---- (b) نمودار میله‌ای RMSE ----
    rmse_s = metrics_df["RMSE"].sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(range(len(rmse_s)), rmse_s.values,
                  color=[colors[i % len(colors)] for i in range(len(rmse_s))])
    ax.set_xticks(range(len(rmse_s)))
    ax.set_xticklabels(rmse_s.index, rotation=30, ha="right")
    ax.set_title(f"{name} — RMSE by Model  (h={h})")
    ax.set_xlabel("Model")
    ax.set_ylabel("RMSE")
    for bar, val in zip(bars, rmse_s.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                f"{val:.0f}", ha="center", va="bottom", fontsize=7)
    plt.tight_layout()
    _save(fig, fig_dir / "rmse_bar.png")

    # ---- (c) نمودار میله‌ای MASE با خط مرجع ۱.۰ ----
    if "MASE_vs_RW" in metrics_df.columns:
        mase_s = metrics_df["MASE_vs_RW"].sort_values()
        fig, ax = plt.subplots(figsize=(8, 4))
        bar_colors = ["green" if v < 1 else "steelblue" for v in mase_s.values]
        bars = ax.bar(range(len(mase_s)), mase_s.values, color=bar_colors)
        ax.axhline(1.0, color="red", linestyle="--", linewidth=1.2,
                   label="Random Walk baseline (1.0)")
        ax.set_xticks(range(len(mase_s)))
        ax.set_xticklabels(mase_s.index, rotation=30, ha="right")
        ax.set_title(f"{name} — MASE vs Random Walk  (h={h}, below 1 = better than RW)")
        ax.set_xlabel("Model")
        ax.set_ylabel("MASE vs RW")
        ax.legend(fontsize=8)
        for bar, val in zip(bars, mase_s.values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7)
        plt.tight_layout()
        _save(fig, fig_dir / "mase_bar.png")

    # ---- (d) پراکندگی پیش‌بینی vs واقعی برای بهترین مدل ----
    best = metrics_df.sort_values("RMSE").index[0]
    if best in preds:
        p_hat = preds[best]
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(y_true, p_hat, alpha=0.35, s=12, color="steelblue", label=best)
        mn = min(float(y_true.min()), float(p_hat.min()))
        mx = max(float(y_true.max()), float(p_hat.max()))
        ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.2, label="45° line")
        ax.set_title(f"{name} — {best}: Predicted vs Actual  (h={h})")
        ax.set_xlabel("Actual Price")
        ax.set_ylabel("Predicted Price")
        ax.legend(fontsize=8)
        plt.tight_layout()
        _save(fig, fig_dir / "scatter_best.png")
