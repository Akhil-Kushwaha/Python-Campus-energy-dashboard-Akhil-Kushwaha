# ***********************************************
#  Name = Akhil Kushwaha
#  Roll no = 2501730167
#  course = B.Tech Cse(AI/ML)
# ***********************************************

import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

from energy_models import MeterReading, Building, BuildingManager

OUTPUT_DIR = "output"
DATA_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


def create_sample_data():
    """Create two simple CSVs with 'Timestamp' and 'kWh' columns for testing."""
    print("Generating simulated data files...")
    dates = pd.date_range("2024-12-01", periods=24 * 7, freq="H")  # 7 days hourly

    df_a = pd.DataFrame(
        {
            "Timestamp": dates,
            "kWh": (100 + 10 * (dates.hour > 8) + 5 * (dates.dayofweek < 5))
            + (dates.hour % 24) * 0.5,
        }
    )
    df_a["kWh"] = df_a["kWh"].round(2)
    df_a.to_csv(os.path.join(DATA_DIR, "building_A_dec.csv"), index=False)

    df_b = pd.DataFrame(
        {
            "Timestamp": dates,
            "kWh": (50 + 20 * (dates.hour > 10) + 15 * (dates.dayofweek > 5))
            + (dates.hour % 24) * 0.2,
        }
    )
    df_b["kWh"] = df_b["kWh"].round(2)
    df_b.to_csv(os.path.join(DATA_DIR, "building_B_dec.csv"), index=False)

    print("Simulated data files created in the 'data' folder.")


def load_and_merge_csv(data_path: str):
    """
    Read all CSVs in data_path, validate columns, combine into one DataFrame,
    and set Timestamp as datetime index.
    Expected columns in CSVs: 'Timestamp' and 'kWh'
    """
    all_files = glob.glob(os.path.join(data_path, "*.csv"))
    df_list = []
    print(f"\nTask 1: Ingesting data from {len(all_files)} files...")

    for filename in all_files:
        try:
            df = pd.read_csv(filename, on_bad_lines="skip")
            if "Timestamp" not in df.columns or "kWh" not in df.columns:
                print(f"Skipping {filename}: Missing required columns.")
                continue

            df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
            df.dropna(subset=["Timestamp", "kWh"], inplace=True)
            base = os.path.basename(filename)
            parts = base.split("_")
            bname = parts[0].capitalize() + " " + parts[1].upper() if len(parts) >= 2 else base
            df["Building"] = bname
            df_list.append(df)
            print(f"Processed: {filename} -> {bname}")
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    if not df_list:
        return pd.DataFrame(), []

    df_combined = pd.concat(df_list, ignore_index=True)
    df_combined.set_index("Timestamp", inplace=True)
    df_combined["kWh"] = pd.to_numeric(df_combined["kWh"], errors="coerce")
    df_combined.dropna(subset=["kWh"], inplace=True)
    return df_combined, all_files


def compute_daily_totals(df: pd.DataFrame) -> pd.Series:
    """Return daily total campus consumption (resampled across timestamp index)."""
    return df["kWh"].resample("D").sum().rename("Daily Total kWh")


def compute_weekly_metrics(df: pd.DataFrame) -> pd.Series:
    """Return weekly mean consumption across campus."""
    return df["kWh"].resample("W").mean().rename("Weekly Mean kWh")


def summarize_by_building(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates mean/min/max/total per building using grouped operations."""
    agg = df.groupby("Building")["kWh"].agg(["mean", "min", "max", "sum"])
    agg = agg.rename(
        columns={
            "mean": "Mean kWh",
            "min": "Min Load (kWh)",
            "max": "Max Load (kWh)",
            "sum": "Total kWh",
        }
    )
    return agg


def build_energy_dashboard(df_combined: pd.DataFrame, building_summary: pd.DataFrame):
    """Generate and save dashboard figure with three panels."""
    print("\nTask 4: Generating visualizations...")
    fig, axes = plt.subplots(3, 1, figsize=(12, 18))
    fig.suptitle("Campus Energy-Use Dashboard", fontsize=16, y=1.02)

    pivot = df_combined.groupby("Building")["kWh"].resample("D").sum().unstack(level=0)
    pivot.plot(ax=axes[0], marker=".")
    axes[0].set_title("Daily Campus Consumption Trend")
    axes[0].set_ylabel("Consumption (kWh)")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    if "Total KWh" in building_summary.columns:
        total_col = "Total KWh"
    elif "Total Kwh" in building_summary.columns:
        total_col = "Total Kwh"
    elif "Total kWh" in building_summary.columns:
        total_col = "Total kWh"
    else:
        total_col = None

    if total_col:
        summary_data = building_summary[total_col].sort_values(ascending=False)
        summary_data.plot(kind="bar", ax=axes[1], title="Total Consumption by Building")
        axes[1].set_ylabel("Total Consumption (kWh)")
        axes[1].tick_params(axis="x", rotation=0)
    else:
        total_by_building = df_combined.groupby("Building")["kWh"].sum().sort_values(ascending=False)
        total_by_building.plot(kind="bar", ax=axes[1], title="Total Consumption by Building")
        axes[1].set_ylabel("Total Consumption (kWh)")
        axes[1].tick_params(axis="x", rotation=0)

    df_peak = df_combined.groupby(df_combined.index.date)["kWh"].max().reset_index()
    df_peak.columns = ["Date", "Peak_Load_kWh"]
    axes[2].scatter(df_peak["Date"], df_peak["Peak_Load_kWh"], alpha=0.7)
    axes[2].set_title("Daily Peak Load (Max Hourly Reading)")
    axes[2].set_xlabel("Date")
    axes[2].set_ylabel("Peak Load (kWh)")
    axes[2].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    dashboard_path = os.path.join(OUTPUT_DIR, "dashboard.png")
    plt.savefig(dashboard_path)
    plt.close(fig)
    print(f"Dashboard saved successfully to {dashboard_path}")


def create_summary_report(df_combined: pd.DataFrame, daily_totals: pd.Series, building_reports: list):
    """
    building_reports: list of dicts returned by BuildingManager.fetch_all_reports()
    Keys expected per dict: name, total_kwh, mean_kwh, min_kwh, max_kwh
    """
    if isinstance(building_reports, list) and building_reports:
        building_summary_df = pd.DataFrame(building_reports)
    else:
        building_summary_df = pd.DataFrame(
            [
                {
                    "name": b,
                    "total_kwh": df_combined[df_combined["Building"] == b]["kWh"].sum(),
                    "mean_kwh": df_combined[df_combined["Building"] == b]["kWh"].mean(),
                    "min_kwh": df_combined[df_combined["Building"] == b]["kWh"].min(),
                    "max_kwh": df_combined[df_combined["Building"] == b]["kWh"].max(),
                }
                for b in df_combined["Building"].unique()
            ]
        )

    print("\nDEBUG: building_summary_df columns ->", building_summary_df.columns.tolist())
    print(building_summary_df)

    # Ensure the expected column exists
    if "total_kwh" not in building_summary_df.columns:
        cols_lower = {c.lower(): c for c in building_summary_df.columns}
        if "total kwh" in cols_lower:
            building_summary_df = building_summary_df.rename(columns={cols_lower["total kwh"]: "total_kwh"})
        elif "total kwh" in cols_lower:
            building_summary_df = building_summary_df.rename(columns={cols_lower["total kwh"]: "total_kwh"})
        elif "total_kwh" not in cols_lower and "total kwh" not in cols_lower:
            building_summary_df["total_kwh"] = building_summary_df.get("total_kwh", 0.0)

    # If still empty, return message
    if building_summary_df.empty:
        print("No building summary available.")
        return ""

    # Identify highest consuming building
    highest_idx = building_summary_df["total_kwh"].idxmax()
    highest_building = building_summary_df.loc[highest_idx, "name"]

    peak_idx = df_combined["kWh"].idxmax()
    peak_load_time = peak_idx.strftime("%Y-%m-%d at %H:%M") if hasattr(peak_idx, "strftime") else str(peak_idx)

    total_campus_consumption = daily_totals.sum()
    avg_daily = daily_totals.mean()

    summary = f"""
--- Executive Energy Consumption Summary ---

Total Campus Consumption (period): {total_campus_consumption:,.2f} kWh
Highest Consuming Building: {highest_building}
Average Daily Consumption: {avg_daily:,.2f} kWh
Peak Load Time: {peak_load_time}

Recommendations:
 - Investigate highest consuming building for energy-saving opportunities.
 - Consider demand-side management during the identified peak period.

-------------------------------------------
"""
    summary_path = os.path.join(OUTPUT_DIR, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(summary)

    print(f"\nTask 5: Summary Report saved to {summary_path}")
    print(summary)
    return summary


def run_energy_analysis():
    # 1. Create sample data (only for testing/demo). Remove if using real data files.
    create_sample_data()

    # 2. Load and combine CSVs from data folder
    df_combined, files = load_and_merge_csv(DATA_DIR)
    if df_combined.empty:
        print("No valid data to analyze. Exiting.")
        return

    # 3. Aggregations
    daily_totals = compute_daily_totals(df_combined)
    weekly_aggregates = compute_weekly_metrics(df_combined)
    building_agg = summarize_by_building(df_combined)
    print("\nCalculated Building Aggregates (table):")
    print(building_agg)

    # 4. OOP modeling: instantiate Building objects and feed readings
    manager = BuildingManager()

    for bname in df_combined["Building"].unique():
        building = Building(bname)
        df_b = df_combined[df_combined["Building"] == bname]
        for ts, row in df_b.iterrows():
            reading = MeterReading(ts, row["kWh"])
            building.record_reading(reading)
        manager.register_building(building)

    print(f"\nTask 3: Registered {len(manager.buildings)} Building objects.")

    building_reports = manager.fetch_all_reports()

    # 5. Visualization
    build_energy_dashboard(df_combined, building_agg)

    # 6. Export cleaned combined data and building-level summary
    df_combined.to_csv(os.path.join(OUTPUT_DIR, "cleaned_energy_data.csv"))
    building_agg.to_csv(os.path.join(OUTPUT_DIR, "building_summary.csv"))
    print(f"Exported cleaned data and summary to {OUTPUT_DIR}/")

    # 7. Executive summary (from OOP reports)
    create_summary_report(df_combined, daily_totals, building_reports)


if __name__ == "__main__":
    run_energy_analysis()
