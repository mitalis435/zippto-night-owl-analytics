import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = Path(r"C:\zippto_night_owl")
M1_DIR = DATA_DIR / "m1_outputs"
M4_DIR = DATA_DIR / "m4_outputs"
M4_DIR.mkdir(exist_ok=True)

delivered = pd.read_parquet(M1_DIR / "orders_delivered_clean.parquet")
customers = pd.read_csv(DATA_DIR / "customers.csv")
exp_assign = pd.read_csv(DATA_DIR / "experiment_assignment.csv")
rider_costs = pd.read_csv(DATA_DIR / "cost_rider_by_hour.csv")
cost_sheet = json.loads((DATA_DIR / "cost_sheet.json").read_text(encoding="utf-8"))

gm_rate = float(cost_sheet["gross_margin_on_goods"])
pkg_cost = float(cost_sheet["packaging_cost_per_order"])

post = delivered[delivered["since_launch"]].copy()
post = post.merge(rider_costs, left_on="hour_ist", right_on="hour", how="left")
post["net_revenue"] = gm_rate * (post["gmv"] - post["discount"]) + post["delivery_fee"]
post["cm_before_store"] = post["net_revenue"] - post["rider_cost_per_order"] - pkg_cost

exp_users = exp_assign[["customer_id", "experiment_group"]].drop_duplicates("customer_id")

# 1. Randomization / SRM check
counts = exp_users["experiment_group"].value_counts()
n_free = int(counts.get("free_delivery", 0))
n_ctrl = int(counts.get("control", 0))
chi2_srm, p_srm = stats.chisquare([n_free, n_ctrl])
print(f"SRM Check -> free_delivery: {n_free}, control: {n_ctrl}, chi2={chi2_srm:.4f}, p={p_srm:.4g}")

# Balance check on customer city (if present)
bal = exp_users.merge(customers[["customer_id", "city"]].drop_duplicates("customer_id"), on="customer_id", how="left")
print("\nCity balance by experiment group (%):")
print((pd.crosstab(bal["city"], bal["experiment_group"], normalize="columns") * 100).round(2))

# 2. User-level night metrics (conversion, frequency, GMV/margin)
night_post = post[post["is_night"]].copy()
user_agg = night_post.groupby("customer_id").agg(
    night_orders=("order_id", "count"),
    night_gmv=("gmv", "sum"),
    night_cm_before_store=("cm_before_store", "sum"),
).reset_index()

u = exp_users.merge(user_agg, on="customer_id", how="left").fillna(0)
u["converted"] = (u["night_orders"] > 0).astype(float)
u["avg_aov"] = np.where(u["night_orders"] > 0, u["night_gmv"] / u["night_orders"], np.nan)

def diff_ci_ttest(col, label, dropna_col=False):
    sub = u[["experiment_group", col]].dropna() if dropna_col else u[["experiment_group", col]]
    a = sub.loc[sub["experiment_group"] == "free_delivery", col].to_numpy(dtype=float)
    b = sub.loc[sub["experiment_group"] == "control", col].to_numpy(dtype=float)
    diff = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    ci_lo, ci_hi = diff - 1.96 * se, diff + 1.96 * se
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
    rel_lift = (diff / b.mean() * 100) if b.mean() != 0 else np.nan
    return {
        "metric": label,
        "free_mean": round(float(a.mean()), 4),
        "ctrl_mean": round(float(b.mean()), 4),
        "diff_free_minus_ctrl": round(float(diff), 4),
        "ci95_lo": round(float(ci_lo), 4),
        "ci95_hi": round(float(ci_hi), 4),
        "rel_lift_pct": round(float(rel_lift), 2),
        "p_value": f"{p_val:.4g}",
    }

m4_rows = [
    diff_ci_ttest("converted", "Night conversion (any night order)"),
    diff_ci_ttest("night_orders", "Night orders per assigned user (frequency)"),
    diff_ci_ttest("night_gmv", "Night GMV per assigned user"),
    diff_ci_ttest("night_cm_before_store", "Night CM (before store cost) per user"),
    diff_ci_ttest("avg_aov", "Night AOV (among converters)", dropna_col=True),
]
m4_df = pd.DataFrame(m4_rows)
m4_df.to_csv(M4_DIR / "m4_experiment_summary.csv", index=False)
print("\n=== M4 Experiment Readout ===")
print(m4_df.to_string(index=False))

# 3. Novelty check by ISO/calendar week since launch
night_post = night_post.merge(exp_users, on="customer_id", how="left")
night_post["week_start"] = night_post["created_at_ist"].dt.to_period("W-SUN").apply(lambda p: p.start_time.date())
weekly = night_post.groupby(["week_start", "experiment_group"]).agg(
    orders=("order_id", "count"),
    users=("customer_id", "nunique"),
    aov=("gmv", "mean"),
    cm_before_store=("cm_before_store", "mean"),
).reset_index()
weekly["orders_per_user"] = weekly["orders"] / weekly["users"]
weekly.to_csv(M4_DIR / "m4_weekly_novelty.csv", index=False)

piv = weekly.pivot(index="week_start", columns="experiment_group", values="orders_per_user")
piv["lift_pct"] = (piv["free_delivery"] - piv["control"]) / piv["control"] * 100
print("\n=== Weekly Novelty Check (Night Orders / Active Night User) ===")
print(piv.round(2).to_string())