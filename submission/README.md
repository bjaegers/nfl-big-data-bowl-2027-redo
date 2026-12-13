# NFL Big Data Bowl 2027 — Submission Package

This folder contains the complete, reproducible Kaggle Big Data Bowl 2027 submission package anchored on WR/TE pass catchers (`N = 148` Combine invitees, `3,998,673` live NFL tracking frames across `52,860` routes) with a whole-dataset generalizability proof across all **500 role-defined BDB players**.

## Package Contents
- **`KAGGLE_SUBMISSION_WRITEUP.md`** — Final publication writeup (strictly **< 2,000 words**, **8 static figures**, zero unverified numbers, mapped directly to the BDB 2027 judging rubric).
- **`generate_figures.py`** — Zero-dependency Python script (Pillow + NumPy + Pandas + DuckDB) that reproduces all 8 high-DPI static PNG figures directly from `skill_position_nn.py` and `nfl_data_lite.duckdb`.
- **`figures/`** — All 8 verified editorial PNG figures:
  1. `fig1_psti_vs_40yd.png` — Pure 10 Hz `PSTI` vs. 40-Yard Dash Stopwatch (WR-Only `N=106` & TE-Only `N=42`)
  2. `fig2_speed_paradox.png` — The Shorts-to-Pads Speed Paradox (Twin-Panel Causal Chain across 3.99M live frames)
  3. `fig3_draft_mispricing_vode.png` — Post-Hoc Residualized `VODE` Proof & Draft-Room Scouting Quadrants
  4. `fig4_live_pads_archetypes.png` — Live NFL Pad Physics Map (Straight-Line Speed vs. Route-Break Cut-Force)
  5. `fig5_oc_route_playbook.png` — Empirical 10-Route Kinematic Demands & Pre-Draft WR OC Archetype Outcomes
  6. `fig6_lodco_and_10hz_lift.png` — Leave-One-Draft-Class-Out (LODCO + Blind 2025) & Controlled Within-WR 10 Hz Lift
  7. `fig7_judge_robustness_audit.png` — 8-Point Adversarial Judge Robustness Audit Scorecard
  8. `fig8_cross_position_generalizability.png` — Beyond Pass Catchers: 10 Hz Physics Law Across All 500 Role-Defined Players

## Reproducing All Figures & Live Dashboard
```bash
# 1. (Optional) Re-aggregate 22.65M-row game_tracking biomechanics from full nfl_data.duckdb
python build_shorts_to_pads.py

# 2. Regenerate all 8 publication-grade figures from nfl_data_lite.duckdb
python submission/generate_figures.py

# 3. Launch the interactive Streamlit scouting & OC dashboard
streamlit run app.py
```
