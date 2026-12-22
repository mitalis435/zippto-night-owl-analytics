from pathlib import Path
import pandas as pd

DATA_DIR = Path(r"C:\zippto_night_owl")
OUT_DIR = DATA_DIR / "m1_outputs"
OUT_DIR.mkdir(exist_ok=True)

orders = pd.read_csv(DATA_DIR / "orders.csv", low_memory=False)
raw_rows = len(orders)

# Q11: Raw UTC-tagged rows
raw_utc_tagged = int(
    orders["created_at"].astype(str).str.strip().str.contains(r"(?:Z|\+00:00|UTC)$", case=False, regex=True, na=False).sum()
)

# 1. Exact duplicate removal
exact_dups = int(orders.duplicated().sum())
df = orders.drop_duplicates().copy()

# 2. City normalization
city_map = {
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "blr": "Bengaluru",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "gurugram": "Gurugram", "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
}
df["city_clean"] = (
    df["city"].astype(str).str.strip().str.lower().map(city_map)
    .fillna(df["city"].astype(str).str.strip().str.title())
)

# 3. Source-system-aware timestamp conversion to IST
app_mask = df["source_system"] == "app"
pos_mask = df["source_system"] == "legacy_pos"

ts_ist = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, Asia/Kolkata]")
ts_ist.loc[app_mask] = pd.to_datetime(df.loc[app_mask, "created_at"], errors="coerce").dt.tz_localize("Asia/Kolkata")
ts_ist.loc[pos_mask] = pd.to_datetime(df.loc[pos_mask, "created_at"], utc=True, errors="coerce").dt.tz_convert("Asia/Kolkata")

df["created_at_ist"] = ts_ist
df["hour_ist"] = df["created_at_ist"].dt.hour
df["is_night"] = df["hour_ist"].between(0, 3)
df["since_launch"] = df["created_at_ist"] >= pd.Timestamp("2026-09-28 00:00:00", tz="Asia/Kolkata")

# 4. Remove test orders
test_mask = df["is_test"].fillna(False).astype(str).str.lower().isin(["true", "1", "yes"])
test_removed = int(test_mask.sum())
df = df[~test_mask].copy()

# 5. Deduplicate DELIVERED rows by order_id (keep earliest timestamp)
delivered = df[df["status"] == "DELIVERED"].sort_values("created_at_ist").copy()
delivered_id_dups = int(delivered.duplicated(subset=["order_id"]).sum())
delivered_clean = delivered.drop_duplicates(subset=["order_id"], keep="first").copy()

# Save clean tables (CSV fallback if pyarrow isn't installed)
non_delivered = df[df["status"] != "DELIVERED"].copy()
cleaned_all = pd.concat([delivered_clean, non_delivered], ignore_index=True)

try:
    cleaned_all.to_parquet(OUT_DIR / "orders_cleaned_all.parquet", index=False)
    delivered_clean.to_parquet(OUT_DIR / "orders_delivered_clean.parquet", index=False)
    saved_fmt = "parquet"
except Exception:
    cleaned_all.to_csv(OUT_DIR / "orders_cleaned_all.csv", index=False)
    delivered_clean.to_csv(OUT_DIR / "orders_delivered_clean.csv", index=False)
    saved_fmt = "csv"

m1_summary = pd.DataFrame([
    {"metric": "raw_rows", "value": raw_rows},
    {"metric": "exact_duplicates_removed", "value": exact_dups},
    {"metric": "test_orders_removed_post_exact_dedup", "value": test_removed},
    {"metric": "delivered_order_id_dups_removed", "value": delivered_id_dups},
    {"metric": "total_duplicate_rows_removed_q10_candidate", "value": exact_dups + delivered_id_dups},
    {"metric": "raw_utc_rows_q11", "value": raw_utc_tagged},
    {"metric": "delivered_orders_clean_q1", "value": len(delivered_clean)},
])
m1_summary.to_csv(OUT_DIR / "m1_final_counts.csv", index=False)
print(f"Saved cleaned outputs as {saved_fmt} in {OUT_DIR}")
print(m1_summary.to_string(index=False))