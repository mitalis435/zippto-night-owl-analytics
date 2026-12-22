# Zippto Night Owl — India AI Open (Round 2)

End-to-end data quality audit, unit economics model, 12-question SQL/Python readout, A/B experiment & novelty analysis, and interactive Streamlit dashboard for **Zippto Night Owl** (`00:00–04:00 IST`).

## Key Findings
- **Data Cleaning (M1):** `340,249` raw orders → `316,981` cleaned delivered orders (`3,546` duplicate order rows removed; `102,224` raw UTC `legacy_pos` rows standardized to IST).
- **Unit Economics (M2):** Post-launch (`28 Sep – 22 Nov 2026`), Night contribution margin is **-₹21.52/order** vs. **+₹97.17/order** for Day; **Hyderabad (-₹52.14)** and **Gurugram (-₹50.65)** are the most negative.
- **Experiment & Novelty (M4):** Clean SRM (`p = 0.3389`). `free_delivery` lifts night orders/user by **+14.85%** (`0.7467` vs `0.6501`, `p = 1.66e-10`) and GMV/user by **+15.10%**, with no significant conversion or AOV lift and **-30.96%** pre-store-cost CM/user. Weekly lift decays from ~5.3% early to ~1.2%–3.5% later.
- **Recommendation (M6):** Pause or restructure blanket free night delivery; cap subsidies and audit night refunds (`3.75%` vs `1.67%` Day) and low-density store-nights.

## Repo Structure
- `m1_finalize.py` — Cleaning, IST conversion by `source_system`, deduplication, Parquet exports
- `m2_unit_economics.py` — Night vs. Day & city-level contribution margin (including `₹2,300`/store-night fixed cost)
- `m3_all_12_questions.py` — Answers & query logic for Q1–Q12
- `m4_experiment.py` — SRM, balance, Welch t-tests/CIs, and weekly novelty readout
- `app.py` — M5 interactive Streamlit dashboard
- `m1_outputs/`, `m2_outputs/`, `m3_outputs/`, `m4_outputs/` — Exported CSV/Parquet summaries
- `report.pdf` (submitted separately) — Final executive report (M1 audit, Q1–Q12 table, M6 CFO memo, M7 AI judgment log, dashboard screenshots)