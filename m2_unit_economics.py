import json
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(r"C:\zippto_night_owl")
OUT_DIR = DATA_DIR / "m1_outputs"
M2_DIR = DATA_DIR / "m2_outputs"
M2_DIR.mkdir(exist_ok=True)

# Load configs & cleaned tables
cost_sheet = json.loads((DATA_DIR / "cost_sheet.json").read_text(encoding="utf-8"))
gm_rate = float(cost_sheet["gross_margin_on_goods"])          # 0.22
pkg_cost = float(cost_sheet["packaging_cost_per_order"])      # 7.0
night_store_cost = float(cost_sheet["night_store_cost_per_store_per_night_inr"])  # 2300.0

rider_costs = pd.read_csv(DATA_DIR / "cost_rider_by_hour.csv")
stores = pd.read_csv(DATA_DIR / "stores.csv")
delivered = pd.read_parquet(OUT_DIR / "orders_delivered_clean.parquet")

# Filter to since launch (>= 2026-09-28 00:00 IST)
df = delivered[delivered["since_launch"]].copy()
df["order_date_ist"] = df["created_at_ist"].dt.date

# Merge hourly rider cost
df = df.merge(rider_costs, left_on="hour_ist", right_on="hour", how="left")

# Order-level revenue & variable costs
df["net_revenue"] = gm_rate * (df["gmv"] - df["discount"]) + df["delivery_fee"]
df["packaging_cost"] = pkg_cost
df["cm_before_store_cost"] = df["net_revenue"] - df["rider_cost_per_order"] - df["packaging_cost"]

# Full calendar of nights since launch (inclusive of min to max date in dataset)
launch_date = pd.Timestamp("2026-09-28").date()
max_date = df["order_date_ist"].max()
num_nights = (max_date - launch_date).days + 1

# Count night-enabled stores by city
night_stores = stores[stores["night_enabled"].astype(str).str.lower().isin(["true", "1", "yes"])].copy()
night_stores["city_clean"] = (
    night_stores["city"].astype(str).str.strip().str.lower().map({
        "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "blr": "Bengaluru",
        "mumbai": "Mumbai", "bombay": "Mumbai",
        "gurugram": "Gurugram", "gurgaon": "Gurugram",
        "hyderabad": "Hyderabad", "hyd": "Hyderabad",
    }).fillna(night_stores["city"].astype(str).str.strip().str.title())
)

total_night_stores = len(night_stores)
total_night_store_cost = total_night_stores * num_nights * night_store_cost

print(f"Post-launch date range: {launch_date} to {max_date} ({num_nights} nights)")
print(f"Night-enabled stores: {total_night_stores} | Total night store cost (incl. 0-order nights): INR {total_night_store_cost:,.0f}")

# --- Overall Night vs Day (Q6) ---
summary = df.groupby("is_night").agg(
    orders=("order_id", "count"),
    gmv=("gmv", "sum"),
    net_revenue=("net_revenue", "sum"),
    rider_cost=("rider_cost_per_order", "sum"),
    packaging_cost=("packaging_cost", "sum"),
    cm_before_store=("cm_before_store_cost", "sum"),
).reset_index()

summary["band"] = np.where(summary["is_night"], "Night (00-04 IST)", "Day (04-24 IST)")
summary["night_store_cost"] = np.where(summary["is_night"], total_night_store_cost, 0.0)
summary["total_cm"] = summary["cm_before_store"] - summary["night_store_cost"]
summary["cm_per_order"] = summary["total_cm"] / summary["orders"]

print("\n=== Q6: Contribution Margin per Order (Night vs Day, Since Launch) ===")
print(summary[["band", "orders", "net_revenue", "rider_cost", "packaging_cost", "night_store_cost", "cm_per_order"]].to_string(index=False))

# --- City-level Night CM per Order (Q7) ---
night_city = df[df["is_night"]].groupby("city_clean").agg(
    night_orders=("order_id", "count"),
    cm_before_store=("cm_before_store_cost", "sum"),
).reset_index()

store_counts = night_stores.groupby("city_clean").size().reset_index(name="night_store_count")
night_city = night_city.merge(store_counts, on="city_clean", how="left")
night_city["night_store_cost"] = night_city["night_store_count"] * num_nights * night_store_cost
night_city["total_cm"] = night_city["cm_before_store"] - night_city["night_store_cost"]
night_city["cm_per_night_order"] = night_city["total_cm"] / night_city["night_orders"]
night_city = night_city.sort_values("cm_per_night_order")

print("\n=== Q7: Night Contribution Margin per Order by City ===")
print(night_city.to_string(index=False))

# --- Save outputs ---
summary.to_csv(M2_DIR / "m2_night_vs_day.csv", index=False)
night_city.to_csv(M2_DIR / "m2_night_by_city.csv", index=False)
print(f"\nSaved M2 outputs to {M2_DIR}")