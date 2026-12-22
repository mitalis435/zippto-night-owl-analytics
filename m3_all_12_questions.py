import json
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(r"C:\zippto_night_owl")
M1_DIR = DATA_DIR / "m1_outputs"
M2_DIR = DATA_DIR / "m2_outputs"
M3_DIR = DATA_DIR / "m3_outputs"
M3_DIR.mkdir(exist_ok=True)

orders_raw = pd.read_csv(DATA_DIR / "orders.csv", low_memory=False)
delivered = pd.read_parquet(M1_DIR / "orders_delivered_clean.parquet")
cleaned_all = pd.read_parquet(M1_DIR / "orders_cleaned_all.parquet")
exp_assign = pd.read_csv(DATA_DIR / "experiment_assignment.csv")
stores = pd.read_csv(DATA_DIR / "stores.csv")
rider_costs = pd.read_csv(DATA_DIR / "cost_rider_by_hour.csv")
cost_sheet = json.loads((DATA_DIR / "cost_sheet.json").read_text(encoding="utf-8"))

post = delivered[delivered["since_launch"]].copy()
post["order_date_ist"] = post["created_at_ist"].dt.date

results = []
def add_q(q, question, answer, query_note):
    results.append({"q": q, "question": question, "answer": answer, "query_or_logic": query_note})

# Q1: Delivered orders (all 16 weeks)
q1 = len(delivered)
add_q("Q1", "Delivered orders after cleaning (all 16 weeks)", f"{q1:,}",
      "COUNT(*) FROM orders_delivered_clean")

# Q2: Net GMV (GMV minus refunds) by city since launch, ranked
all_post = cleaned_all[cleaned_all["since_launch"]].copy()
gmv_by_city = (
    all_post[all_post["status"].isin(["DELIVERED", "REFUNDED"])]
    .groupby("city_clean")["gmv"].sum()
    .sort_values(ascending=False)
)
q2_str = " | ".join([f"{k}: INR {v:,.2f}" for k, v in gmv_by_city.items()])
add_q("Q2", "Net GMV by city since launch (ranked)", q2_str,
      "SUM(gmv) WHERE status IN ('DELIVERED','REFUNDED') AND since_launch GROUP BY city_clean ORDER BY DESC")

# Q3: Share of orders since launch that are night (%)
night_share = (post["is_night"].mean() * 100)
add_q("Q3", "Share of orders since launch that are night (%)", f"{night_share:.2f}%",
      "AVG(CASE WHEN is_night THEN 1.0 ELSE 0.0 END)*100 FROM delivered_post_launch")

# Q4: AOV (GMV) of night vs day orders since launch
aov = post.groupby("is_night")["gmv"].mean()
add_q("Q4", "AOV (GMV) night vs day since launch",
      f"Night: INR {aov.get(True, 0):,.2f} | Day: INR {aov.get(False, 0):,.2f}",
      "AVG(gmv) GROUP BY is_night FROM delivered_post_launch")

# Q5: On-time % (delivered_minutes <= promised_minutes) night vs day
post["on_time"] = post["delivered_minutes"] <= post["promised_minutes"]
ontime = post.groupby("is_night")["on_time"].mean() * 100
add_q("Q5", "On-time % night vs day since launch",
      f"Night: {ontime.get(True, 0):.2f}% | Day: {ontime.get(False, 0):.2f}%",
      "AVG(delivered_minutes <= promised_minutes)*100 GROUP BY is_night")

# Q6 & Q7: From M2 outputs
m2_band = pd.read_csv(M2_DIR / "m2_night_vs_day.csv")
m2_city = pd.read_csv(M2_DIR / "m2_night_by_city.csv")
cm_night = float(m2_band.loc[m2_band["is_night"] == True, "cm_per_order"].iloc[0])
cm_day = float(m2_band.loc[m2_band["is_night"] == False, "cm_per_order"].iloc[0])
add_q("Q6", "Contribution margin per order (night vs day)",
      f"Night: INR {cm_night:,.2f} | Day: INR {cm_day:,.2f}",
      "See m2_unit_economics.py (net_rev - rider - pkg - night_store_cost) / orders")

worst_city = m2_city.iloc[0]
add_q("Q7", "City with most negative CM per night order",
      f"{worst_city['city_clean']} (INR {worst_city['cm_per_night_order']:,.2f})",
      "ORDER BY cm_per_night_order ASC LIMIT 1 FROM m2_night_by_city")

# Q8: Night repeat rate (of customers with >=1 night order, % with >=2)
night_cust = post[post["is_night"]].groupby("customer_id")["order_id"].count()
repeat_rate = (night_cust >= 2).mean() * 100
add_q("Q8", "Night repeat rate (>=2 night orders / >=1)", f"{repeat_rate:.2f}%",
      "COUNT(customer_id WHERE n_night>=2) / COUNT(customer_id WHERE n_night>=1) * 100")

# Q9: Refund rate (refunded GMV as % of GMV) night vs day since launch
refund_post = cleaned_all[cleaned_all["since_launch"] & (cleaned_all["status"] == "REFUNDED")].copy()
gross_gmv_band = post.groupby("is_night")["gmv"].sum()
refund_gmv_band = refund_post.groupby("is_night")["gmv"].sum().abs()
ref_rate_night = (refund_gmv_band.get(True, 0.0) / gross_gmv_band.get(True, 1.0)) * 100
ref_rate_day = (refund_gmv_band.get(False, 0.0) / gross_gmv_band.get(False, 1.0)) * 100
add_q("Q9", "Refund rate (|refunded GMV| / GMV) night vs day",
      f"Night: {ref_rate_night:.2f}% | Day: {ref_rate_day:.2f}%",
      "ABS(SUM(refund_gmv)) / SUM(delivered_gmv) * 100 GROUP BY is_night")

# Q10 & Q11: From M1 final counts
m1_counts = pd.read_csv(M1_DIR / "m1_final_counts.csv").set_index("metric")["value"].to_dict()
add_q("Q10", "Duplicate order rows removed", f"{int(m1_counts['total_duplicate_rows_removed_q10_candidate']):,}",
      "exact_duplicates (1,133) + delivered_order_id_dups (2,413)")
add_q("Q11", "Raw rows stamped in UTC", f"{int(m1_counts['raw_utc_rows_q11']):,}",
      "COUNT(*) FROM orders_raw WHERE created_at LIKE '%Z' (all legacy_pos)")

# Q12: Experiment night orders per assigned user & % lift
night_orders_per_cust = (
    post[post["is_night"]].groupby("customer_id")["order_id"].count().rename("night_orders")
)
exp_df = exp_assign[["customer_id", "experiment_group"]].drop_duplicates("customer_id").merge(
    night_orders_per_cust, on="customer_id", how="left"
)
exp_df["night_orders"] = exp_df["night_orders"].fillna(0)
grp_means = exp_df.groupby("experiment_group")["night_orders"].mean()
free_mean = float(grp_means.get("free_delivery", 0.0))
ctrl_mean = float(grp_means.get("control", 0.0))
lift_pct = ((free_mean - ctrl_mean) / ctrl_mean * 100) if ctrl_mean else np.nan
add_q("Q12", "Experiment night orders/user & % lift",
      f"free_delivery: {free_mean:.4f} | control: {ctrl_mean:.4f} | lift: {lift_pct:+.2f}%",
      "LEFT JOIN night_orders_per_customer ON experiment_assignment; (free - ctrl)/ctrl * 100")

out_df = pd.DataFrame(results)
out_df.to_csv(M3_DIR / "m3_answers_and_queries.csv", index=False)
print(out_df.to_string(index=False))