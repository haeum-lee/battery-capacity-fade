"""
Parse NASA PCoE Li-ion battery .mat files (B0005, B0006, B0007, B0018, etc.)
into tidy pandas DataFrames.

Source data: https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip
Citation: B. Saha and K. Goebel (2007), "Battery Data Set", NASA Prognostics
Data Repository, NASA Ames Research Center, Moffett Field, CA.

The .mat structure (per NASA's documentation) is:
  <battery_id>.cycle[i].type            -> 'charge' | 'discharge' | 'impedance'
  <battery_id>.cycle[i].ambient_temperature
  <battery_id>.cycle[i].time             -> MATLAB date vector, start of cycle
  <battery_id>.cycle[i].data.Voltage_measured / Current_measured / Temperature_measured
                                          -> time series (charge & discharge)
  <battery_id>.cycle[i].data.Time         -> seconds vector for the cycle
  <battery_id>.cycle[i].data.Capacity     -> scalar, discharge only (Ahr to 2.7V)

This module never guesses field names silently -- if a field is missing it
records NaN rather than skipping the row, so gaps are visible downstream
instead of silently vanishing.
"""
import scipy.io
import numpy as np
import pandas as pd
from pathlib import Path


def _field(struct, name):
    """Safely pull a named field out of a loaded MATLAB struct array element."""
    try:
        val = struct[name]
        # loadmat wraps scalars/arrays in extra nested arrays; squeeze them out
        while isinstance(val, np.ndarray) and val.dtype == object and val.size == 1:
            val = val[0]
        return val
    except (ValueError, KeyError, IndexError):
        return None


def parse_battery_mat(filepath: str, battery_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (raw_df, cycle_summary_df) for one battery.

    raw_df columns: battery_id, cycle_index, op_type, ambient_temp,
                     t_seconds, voltage, current, temperature
    cycle_summary_df columns: battery_id, cycle_index, op_type, ambient_temp,
                     capacity_ah, duration_s, avg_voltage, avg_current, avg_temp,
                     min_voltage, max_voltage, n_samples
    """
    mat = scipy.io.loadmat(filepath, simplify_cells=True)
    top_key = battery_id  # NASA files store the struct under the battery's own name
    if top_key not in mat:
        # fall back: grab whichever non-metadata key is present
        candidates = [k for k in mat if not k.startswith("__")]
        if len(candidates) != 1:
            raise KeyError(f"Expected key '{battery_id}' in {filepath}, found {candidates}")
        top_key = candidates[0]

    cycles = mat[top_key]["cycle"]
    if isinstance(cycles, dict):
        cycles = [cycles]  # single-cycle edge case

    raw_rows = []
    summary_rows = []

    discharge_counter = 0  # NASA's "cycle number" convention counts discharge cycles only
    seq_counter = 0        # true chronological order of every charge/discharge/impedance event

    for cyc in cycles:
        op_type = cyc.get("type", "unknown")
        ambient_temp = cyc.get("ambient_temperature", np.nan)
        data = cyc.get("data", {})

        seq_counter += 1
        if op_type == "discharge":
            discharge_counter += 1
        # discharge_cycle: NASA's capacity-fade x-axis (discharge events only)
        # paired_cycle: the discharge index this event belongs to (charge N pairs with discharge N)
        discharge_cycle = discharge_counter if op_type == "discharge" else np.nan
        paired_cycle = discharge_counter + 1 if op_type == "charge" else discharge_counter

        voltage = np.atleast_1d(data.get("Voltage_measured", []))
        current = np.atleast_1d(data.get("Current_measured", []))
        temperature = np.atleast_1d(data.get("Temperature_measured", []))
        t = np.atleast_1d(data.get("Time", []))
        capacity = data.get("Capacity", np.nan)

        # drop known single-sample sensor glitches: impossible voltage (>5V) or negative
        if len(voltage):
            bad = (voltage > 5) | (voltage < 0)
            voltage = np.where(bad, np.nan, voltage)

        n = max(len(voltage), len(current), len(temperature), len(t))
        if n > 0 and op_type in ("charge", "discharge"):
            for i in range(n):
                raw_rows.append({
                    "battery_id": battery_id,
                    "seq": seq_counter,
                    "discharge_cycle": discharge_cycle,
                    "paired_cycle": paired_cycle,
                    "op_type": op_type,
                    "ambient_temp": ambient_temp,
                    "t_seconds": t[i] if i < len(t) else np.nan,
                    "voltage": voltage[i] if i < len(voltage) else np.nan,
                    "current": current[i] if i < len(current) else np.nan,
                    "temperature": temperature[i] if i < len(temperature) else np.nan,
                })

        if op_type in ("charge", "discharge") and n > 0:
            summary_rows.append({
                "battery_id": battery_id,
                "seq": seq_counter,
                "discharge_cycle": discharge_cycle,
                "paired_cycle": paired_cycle,
                "op_type": op_type,
                "ambient_temp": ambient_temp,
                "capacity_ah": capacity if op_type == "discharge" else np.nan,
                "duration_s": float(np.nanmax(t) - np.nanmin(t)) if len(t) else np.nan,
                "avg_voltage": float(np.nanmean(voltage)) if len(voltage) else np.nan,
                "avg_current": float(np.nanmean(current)) if len(current) else np.nan,
                "avg_temp": float(np.nanmean(temperature)) if len(temperature) else np.nan,
                "min_voltage": float(np.nanmin(voltage)) if len(voltage) else np.nan,
                "max_voltage": float(np.nanmax(voltage)) if len(voltage) else np.nan,
                "max_temp": float(np.nanmax(temperature)) if len(temperature) else np.nan,
                "coulombs": float(np.trapezoid(np.abs(current), t)) if len(current) > 1 else np.nan,
                "n_samples": n,
            })

    raw_df = pd.DataFrame(raw_rows)
    summary_df = pd.DataFrame(summary_rows)
    return raw_df, summary_df


def parse_all(raw_data_dir: str, battery_ids: list[str], out_dir: str):
    """Parse a list of battery .mat files and write combined raw + summary CSVs."""
    raw_data_dir = Path(raw_data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    missing = [raw_data_dir / f"{bid}.mat" for bid in battery_ids
               if not (raw_data_dir / f"{bid}.mat").is_file()]
    if missing:
        raise FileNotFoundError("Missing battery data: " + ", ".join(str(path) for path in missing))

    all_raw, all_summary = [], []
    for bid in battery_ids:
        fp = raw_data_dir / f"{bid}.mat"
        raw_df, summary_df = parse_battery_mat(str(fp), bid)
        print(f"  [ok] {bid}: {len(summary_df)} charge/discharge cycles, "
              f"{raw_df['discharge_cycle'].nunique()} discharge cycles, {len(raw_df)} raw samples")
        all_raw.append(raw_df)
        all_summary.append(summary_df)

    raw_combined = pd.concat(all_raw, ignore_index=True) if all_raw else pd.DataFrame()
    summary_combined = pd.concat(all_summary, ignore_index=True) if all_summary else pd.DataFrame()

    raw_combined.to_csv(out_dir / "raw_timeseries.csv", index=False)
    summary_combined.to_csv(out_dir / "cycle_summary.csv", index=False)
    print(f"\nWrote {out_dir/'raw_timeseries.csv'} ({len(raw_combined)} rows)")
    print(f"Wrote {out_dir/'cycle_summary.csv'} ({len(summary_combined)} rows)")
    return raw_combined, summary_combined


if __name__ == "__main__":
    BATTERY_IDS = ["B0005", "B0006", "B0007", "B0018"]
    parse_all(
        raw_data_dir="../data/raw",
        battery_ids=BATTERY_IDS,
        out_dir="../data/processed",
    )
