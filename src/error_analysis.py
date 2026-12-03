"""
Error analysis for the gradient boosting forecast model.

Residual convention: residual = actual - predicted
  positive residual -> model UNDERPREDICTED (actual capacity higher than predicted)
  negative residual -> model OVERPREDICTED (actual capacity lower than predicted)
This is the standard convention (matches sklearn/statistics norms) and is used
consistently in this file and in gb_residuals.csv.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from forecast_model import get_feature_cols, TARGET


def compute_residuals(df, feature_cols):
    all_resid = []
    for held_out in sorted(df.battery_id.unique()):
        train = df[df.battery_id != held_out].dropna(subset=feature_cols + [TARGET])
        test = df[df.battery_id == held_out].dropna(subset=feature_cols + [TARGET]).copy()

        model = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42)
        model.fit(train[feature_cols], train[TARGET])
        test["pred"] = model.predict(test[feature_cols])
        test["residual"] = test[TARGET] - test["pred"]  # actual - predicted (standard convention)

        all_resid.append(test[["battery_id", "target_cycle_number", "target_capacity_ah", "capacity_now", "pred", "residual"]])
    return pd.concat(all_resid, ignore_index=True)


def plot_error_analysis(resid_df, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    for bid, g in resid_df.groupby("battery_id"):
        g = g.sort_values("target_cycle_number")
        ax.plot(g.target_cycle_number, g.residual.abs(), label=bid, linewidth=1)
    ax.set_xlabel("cycle number")
    ax.set_ylabel("absolute error (Ah)")
    ax.set_title("Absolute error vs. cycle number")
    ax.legend(fontsize=8)

    ax = axes[1]
    for bid, g in resid_df.groupby("battery_id"):
        ax.scatter(g.target_capacity_ah, g.residual.abs(), label=bid, s=8, alpha=0.6)
    ax.axvline(1.4, color="gray", linestyle="--", linewidth=1, label="EOL threshold")
    ax.set_xlabel("actual capacity (Ah)")
    ax.set_ylabel("absolute error (Ah)")
    ax.set_title("Absolute error vs. actual capacity (proximity to EOL)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path}")


def plot_forecast_comparison(resid_df, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharex=True, sharey=True, layout="constrained")
    for ax, (battery, rows) in zip(axes.flat, resid_df.groupby("battery_id")):
        rows = rows.sort_values("target_cycle_number")
        ax.plot(rows.target_cycle_number, rows.target_capacity_ah, label="Measured", color="#26374a")
        ax.plot(rows.target_cycle_number, rows.capacity_now, label="Persistence", color="#ae583c", linestyle=":")
        ax.plot(rows.target_cycle_number, rows.pred, label="Gradient Boosting", color="#007f74", linestyle="--")
        gb_rmse = np.sqrt(np.mean(rows.residual ** 2))
        naive_rmse = np.sqrt(np.mean((rows.target_capacity_ah - rows.capacity_now) ** 2))
        ax.set_title(f"{battery}  |  GB {gb_rmse:.3f}, persistence {naive_rmse:.3f} Ah", loc="left")
        ax.grid(alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].legend(frameon=False)
    fig.supxlabel("Target discharge cycle")
    fig.supylabel("Capacity (Ah)")
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_csv("../data/processed/sliding_window_features.csv")
    feature_cols = get_feature_cols(df)
    df = df.dropna(subset=feature_cols + ["capacity_now", TARGET])

    resid_df = compute_residuals(df, feature_cols)
    resid_df.to_csv("../data/processed/gb_residuals.csv", index=False)

    print("Mean residual (bias) per cell (+ = underpredicted, - = overpredicted):")
    print(resid_df.groupby("battery_id").residual.mean())
    print("\nMean absolute error per cell:")
    print(resid_df.groupby("battery_id").residual.apply(lambda x: x.abs().mean()))

    corr = resid_df.residual.abs().corr(resid_df.target_capacity_ah)
    print(f"\ncorrelation(abs error, capacity): {corr:.3f}  "
          f"(negative would mean errors grow as capacity drops toward EOL)")

    plot_error_analysis(resid_df, "../figures/error_analysis.png")
    plot_forecast_comparison(resid_df, "../figures/forecast_gb_vs_persistence.png")
