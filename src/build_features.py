"""
Day 3 — Feature engineering.

Builds one row per (battery, discharge cycle) with features known/suspected
to correlate with capacity fade, using only *early-cycle-observable* signals
(i.e. nothing that peeks at future capacity).

Features:
  - cycle_number              : discharge cycle index (raw degradation clock)
  - discharge_duration_s      : longer discharge = healthier cell, shrinks with fade
  - discharge_avg_voltage     : mean voltage under load
  - discharge_min_voltage     : cutoff voltage reached
  - discharge_max_temp        : peak temp during discharge (proxy for internal resistance heating)
  - charge_duration_s         : time to complete CC-CV charge (lengthens as impedance grows)
  - charge_avg_voltage
  - charge_max_temp
  - coulombic_efficiency      : discharge coulombs / charge coulombs (should be <=1, drops with fade)
  - internal_resistance_proxy : (max_voltage - min_voltage) during discharge / |avg_current|
  - capacity_ah               : TARGET — measured discharge capacity for this cycle
"""
import pandas as pd
import numpy as np
from pathlib import Path


def build_feature_table(cycle_summary_path: str, out_path: str) -> pd.DataFrame:
    df = pd.read_csv(cycle_summary_path)

    discharge = df[df.op_type == "discharge"].copy()
    charge = df[df.op_type == "charge"].copy()

    discharge = discharge.rename(columns={
        "duration_s": "discharge_duration_s",
        "avg_voltage": "discharge_avg_voltage",
        "avg_current": "discharge_avg_current",
        "min_voltage": "discharge_min_voltage",
        "max_voltage": "discharge_max_voltage",
        "max_temp": "discharge_max_temp",
        "coulombs": "discharge_coulombs",
    })
    charge = charge.rename(columns={
        "duration_s": "charge_duration_s",
        "avg_voltage": "charge_avg_voltage",
        "avg_current": "charge_avg_current",
        "max_temp": "charge_max_temp",
        "coulombs": "charge_coulombs",
    })

    # Join charge cycle N to discharge cycle N via paired_cycle (assigned in parse_mat.py)
    merged = discharge.merge(
        charge[["battery_id", "paired_cycle", "charge_duration_s", "charge_avg_voltage",
                "charge_avg_current", "charge_max_temp", "charge_coulombs"]],
        left_on=["battery_id", "discharge_cycle"],
        right_on=["battery_id", "paired_cycle"],
        how="left",
        suffixes=("", "_chg"),
    )

    merged["coulombic_efficiency"] = merged["discharge_coulombs"] / merged["charge_coulombs"]
    # Coulombic efficiency must physically be <=1 (with some measurement slack).
    # A handful of cycles (esp. cycle 1 formation charge, and isolated post-impedance
    # cycles) produce nonsensical ratios up to 158x due to anomalously short charge
    # integration windows -- these are measurement artifacts, not real efficiency.
    # Clip to a generous physical band and NaN anything outside it rather than let
    # a model train on a 158.0 value.
    bad_ce = (merged["coulombic_efficiency"] < 0.5) | (merged["coulombic_efficiency"] > 1.15)
    n_bad = bad_ce.sum()
    if n_bad:
        print(f"  Flagging {n_bad} coulombic_efficiency outliers outside [0.5, 1.15] as NaN")
    merged.loc[bad_ce, "coulombic_efficiency"] = np.nan
    merged["internal_resistance_proxy"] = (
        (merged["discharge_max_voltage"] - merged["discharge_min_voltage"])
        / merged["discharge_avg_current"].abs()
    )
    merged["cycle_number"] = merged["discharge_cycle"]

    feature_cols = [
        "battery_id", "cycle_number",
        "discharge_duration_s", "discharge_avg_voltage", "discharge_min_voltage",
        "discharge_max_voltage", "discharge_max_temp",
        "charge_duration_s", "charge_avg_voltage", "charge_max_temp",
        "coulombic_efficiency", "internal_resistance_proxy",
        "capacity_ah",
    ]
    features = merged[feature_cols].sort_values(["battery_id", "cycle_number"]).reset_index(drop=True)

    # initial capacity per cell, used later to express fade as a fraction rather than raw Ah
    features["initial_capacity_ah"] = features.groupby("battery_id")["capacity_ah"].transform("first")
    features["capacity_fraction"] = features["capacity_ah"] / features["initial_capacity_ah"]

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(features)} rows, {features.battery_id.nunique()} cells)")
    print(f"\nMissing values per column:\n{features.isna().sum()}")
    return features


if __name__ == "__main__":
    build_feature_table(
        cycle_summary_path="../data/processed/cycle_summary.csv",
        out_path="../data/processed/features.csv",
    )
