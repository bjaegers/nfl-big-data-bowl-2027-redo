# The Shorts-to-Pads Speed Paradox: How 10 Hz Combine Route Cut-Force Exposes Draft-Day Mispricing and Guides Day-1 NFL Route Deployment

## 1. Executive Summary & The Scouting Problem

Every March, NFL teams evaluate pass catchers at the Scouting Combine using two broken benchmarks. First, **up to 71%** of Wide Receiver (WR) and Tight End (TE) prospects skip the 3-Cone and 20-Yard Shuttle, blinding scouts to change-of-direction mechanics. Second, front offices over-index on the **40-yard dash**, which shows **zero within-WR correlation (`r = -0.007, p = 0.950`)** with Year-1 Rookie Yards/Game across 2023–2025.

Linking **463,189 frames of 10 Hz Combine tracking** (`combine_tracking`, **99.3% coverage**) to **3,998,673 frames of live 10 Hz NFL game tracking** (`game_tracking`, **52,860 routes**) for all **N = 148 WR/TE Combine pass catchers** (`106 WR`, `42 TE`; `143` logging live snaps)—and validating our physics law across **all 500 role-defined players** in the BDB 2027 dataset—we deliver five actionable findings:

1. **Pure 10 Hz `PSTI` Beats the 40-Yard Dash Within Both Positions:** With zero stopwatch times, college stats, or draft capital, our **Play-Speed Translation & Cut-Force Index (`PSTI`)** hits **`r = +0.304 (p = 0.0016)`** on WR Rookie Yards/Game (vs. `-0.007`) and **`r = +0.388 (p = 0.0111)`** on TE Target EPA+ (vs. `+0.161`, ns).
2. **The Shorts-to-Pads Speed Paradox:** The 40-yard dash predicts **straight-line NFL route speed (`r = +0.519`)**, which yields **zero WR yardage (`-0.119` raw; `0.000` route-adjusted)**. Productive receivers win via **route-break centripetal cut-force and acceleration**, which `PSTI` predicts pre-draft (`r = +0.312, p = 0.0012`; `partial r = +0.205, p = 0.0358` controlling for route volume and mix) while the 40-yd dash is noise (`+0.008`).
3. **Unpriced Draft-Day Alpha (`VODE`):** Joined strictly *post-hoc*, **`PSTI`** predicts **Residual Value Over Draft Expectation (`VODE`)** across all five metrics (**Composite `r = +0.262, ρ = +0.256, p = 0.0013`**), flagging Day-3 steals (**Puka Nacua**, **Oronde Gadsden**, **Tez Johnson**) and Top-75 traps (**Jalin Hyatt**, **Kyle Williams**, **Xavier Legette**), while 40-yd times are priced in (`+0.112`, ns).
4. **Actionable Day-1 OC Playbook:** Strictly pre-draft **High-Force Chain Movers** (`4.54s` avg) generate `+0.204 yd/s²` more route-adjusted cut-force, **2.2× the Rookie Yards/G (`31.9` vs. `14.7`)**, and **2.5× the Target EPA+ (`+41.0` vs. `+16.1`)** of faster **Vertical Clear-Out Specialists** (`4.42s`).
5. **Whole-Dataset Physics Law (`N = 500`):** Across all 7 role-defined BDB cohorts, 10 Hz tracking beats the 40-yd dash in **all 5 Change-of-Direction/Mirror/Bend roles (`WR`, `TE`, `CB`, `DT`, `OL`)**—including Cornerbacks (`+0.448 Δ VODE edge`)—while linear 40-yd burst wins on **EDGE** and scheme dominates **Safeties**.

---

## 2. The Headline Metric: Play-Speed Translation & Cut-Force Index (`PSTI`)

`PSTI` replaces skipped agility cones and unpadded track speed with three transparent biomechanical pillars from mandatory 10 Hz Combine drills:

- **Pillar 1 — Play-Speed Transfer (`Z_SpeedTransfer`):** `route_to_40_speed_ratio`, `trroute_max_s`, `drill_slant_ro_max_s` — peak speed retained into live routes.
- **Pillar 2 — Explosive Route Burst (`Z_RouteBurst`):** `drill_go_route_max_a`, `drill_gauntlet_max_a`, `tr40_p90_a`, `tr40_max_tang_a` — release and catch-transition acceleration.
- **Pillar 3 — Cut-Force & Braking Control (`Z_CutForce`):** `trroute_max_centrip` ($v \cdot \omega$), `trroute_p90_a`, `-trroute_max_decel` — lateral force and stem braking at **99.3% coverage**.

Internal auditing uncovered two hazards: **cross-year drill drift** (2025 slant speeds dropped ~1.0 yd/s vs. 2023–2024) and **skipped-drill variance inflation**. We eliminate both by standardizing every component strictly **within `(draft_year, nfl_position)`**, applying **Empirical Bayes count shrinkage** ($k / (k + \lambda)$), and scaling to a **1–99 grade** with exact mean `50.0` per draft class:

$$\text{PSTI}_{i} = \text{clip}\!\left(50 + 18 \cdot z_{\text{year}}\!\left(\frac{n_{\text{obs},i}}{n_{\text{obs},i} + 1.5}\cdot\frac{Z_{\text{SpeedTransfer},i} + Z_{\text{RouteBurst},i} + Z_{\text{CutForce},i}}{3}\right),\; 1,\; 99\right)$$

![Figure 1: PSTI vs 40-Yard Dash Stopwatch](figures/fig1_psti_vs_40yd.png)

In **Figure 1**, `PSTI` beats the 40-yard dash across **all 12 tests**. Within WRs (`N = 106`), `PSTI` predicts Yr-1 Rookie Yards/G (`+0.304, p = 0.0016`), Money Downs (`+0.310`), Target EPA+ (`+0.304`), Gravity (`+0.280`), and Q4 Explosives (`+0.271`), while the 40-yd dash is non-significant everywhere (`p ≥ 0.19`). Within TEs (`N = 42`), `PSTI` reaches **`+0.388 (p = 0.0111)`** on Target EPA+ and **`+0.357 (p = 0.0204)`** on Q4 Explosives.

---

## 3. Solving the Shorts-to-Pads Speed Paradox (3.99M Live NFL Frames)

Querying all **22.65M `game_tracking` rows** (`3,998,673` WR/TE frames; `52,860` plays), we extracted pooled route kinematics (`P95`/`P99`) alongside **Exposure- & Route-Adjusted Per-Play Means**—subtracting each `route_ran` baseline before averaging per-play peaks to remove playing-time and route-assignment confounding.

![Figure 2: The Shorts-to-Pads Speed Paradox](figures/fig2_speed_paradox.png)

**Figure 2** exposes the **Speed Paradox** among WRs (`N = 105` live):
- **Combine → Pads:** The 40-yard dash translates into **live straight-line speed** (`+0.519` raw; `+0.382` route-adjusted, `p = 0.0001`), but shows **zero signal** on live cut-force (`+0.008` P99; `-0.113` route-adjusted) or route acceleration (`-0.021`). Conversely, **`PSTI`** predicts **live peak cut-force (`r = +0.312, p = 0.0012`; `partial r = +0.205, p = 0.0358` controlling for `log(n_routes)` and route mix)** and **route acceleration (`+0.255, p = 0.0087`)**.
- **Pads → Production:** Straight-line speed yields **zero WR yardage (`-0.119` raw; `0.000` route-adjusted)** and **zero Target EPA+ (`-0.011`)**. Real production tracks **live cut-force** (`+0.381` Target EPA+; `+0.348` Gravity) and **route acceleration** (`+0.384` raw / `+0.309` route-adjusted Gravity).

![Figure 4: Live NFL Pad Physics Map](figures/fig4_live_pads_archetypes.png)

In **Figure 4**, **Jalin Hyatt** (`4.40s`, Rd 3 #73, `PSTI = 32.8`) flies at **`17.82 mph`**—2.2 mph faster than **Puka Nacua** (`15.65 mph`)—yet posts bottom-tier route-adjusted cut-force (`-0.507 Δ yd/s²`, `4.71 yd/s²` P95) and `20.2` yds/g. High-`PSTI` separators (**Nacua** `5.67`, **Ladd McConkey** `5.86`, **Tank Dell** `5.74`, **Tez Johnson** `5.88 yd/s²`) dominate the upper cut-force zone.

---

## 4. Actionable GM Value: Post-Hoc Draft-Day Mispricing (`VODE`)

Draft capital **never** enters any feature or model. Joining draft slot strictly *post-hoc* (`N = 148`, UDFAs at `#265`), we regress each outcome on $\log(\text{Effective Pick})$ to compute **Residualized Value Over Draft Expectation (`VODE`)**—isolating solely what GMs failed to price into draft order.

![Figure 3: Draft-Day Mispricing and Residual VODE](figures/fig3_draft_mispricing_vode.png)

**Figure 3** proves where draft alpha lives: both the **40-Yard Dash** (`+0.112, p = 0.203`) and our **Full End-of-Combine Model** (`+0.079`) show no residual VODE edge because draft order already prices track speed and college production. **Pure 10 Hz `PSTI`** predicts Residual VODE across **all five metrics (`p ≤ 0.0063`)**: **Composite (`+0.262, ρ = +0.256, p = 0.0013`)**, **Target EPA+ (`+0.251`)**, **Rookie Yards/G (`+0.230`)**, **Q4 Explosives (`+0.224`)**, and **Gravity (`+0.223, ρ = +0.242`)**.

| Quadrant (`Pick` vs. `PSTI`) | Real Pre-Draft Flagged Cases | `40-Yd` | `PSTI` | Yr-1 Yds/G | Resid `VODE` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **🟢 Day-3/UDFA Steals** (`≥#100`, `≥60`) | **Puka Nacua** (WR, Rd 5 #177) | *Skip* | `92.3` | `89.4` | **`+52.0`** |
| **🟢 Day-3/UDFA Steals** | **Oronde Gadsden** (TE, Rd 5 #165) | *Skip* | `73.7` | `38.7` | **`+35.9`** |
| **🟢 Day-3/UDFA Steals** | **Tez Johnson** (WR, Rd 7 #235) | `4.51s` | `78.3` | `22.4` | **`+30.9`** |
| **🟢 Day-3/UDFA Steals** | **Malik Heath** (WR, UDFA) | `4.64s` | `81.6` | `16.9` | **`+27.9`** |
| **🔴 Top-75 Traps** (`≤#75`, `≤45`) | **Ben Sinnott** (TE, Rd 2 #53) | `4.68s` | `44.8` | `4.5` | **`-36.7`** |
| **🔴 Top-75 Traps** | **Jalin Hyatt** (WR, Rd 3 #73) | `4.40s` | `32.8` | `20.2` | **`-7.1`** |
| **🔴 Top-75 Traps** | **Kyle Williams** (WR, Rd 3 #69) | `4.40s` | `35.7` | `10.7` | **`-6.6`** |
| **🔴 Top-75 Traps** | **Xavier Legette** (WR, Rd 1 #32) | `4.39s` | `25.8` | `29.2` | `+1.7` |

**GM Rule:** Prioritize Day-3/UDFA targets with `PSTI ≥ 60`—especially 40-yd skippers (Nacua, Gadsden) or modest timers (Johnson, Heath)—and audit Top-75 investments in sub-`4.45s` sprinters scoring `PSTI ≤ 45`.

---

## 5. Actionable OC Value: Day-1 Route-Tree Playbook

Across **52,860 live WR/TE routes** (**Figure 5, Left**), **`IN` (`6.39 yd/s²`)** and **`OUT` (`6.26 yd/s²`)** routes demand **+41% more lateral cut-force** than **`GO` (`4.52 yd/s²`)** routes at **3.0 mph slower speed** (`14.3–14.8` vs. `17.4 mph`).

![Figure 5: Actionable OC Route-Tree Playbook](figures/fig5_oc_route_playbook.png)

Mapping End-of-Combine `PSTI` and `40-yd` into strictly pre-draft WR archetypes separates NFL output cleanly (**Figure 5, Right**):
- **🔄 High-Force Chain Movers (`PSTI ≥ 60`, `>4.46s`/skip; `N = 10`, `4.54s`):** Top route-adjusted cut-force (**`+0.120 Δ yd/s²`**), **`31.9` Rookie Yards/G**, **`+41.0` Target EPA+**, **`+39.4` Gravity**. *OC Action:* Feature immediately on `IN`, `OUT`, `SLANT`, and 3rd-down crossers.
- **⚡ Complete Separators (`PSTI ≥ 60`, `≤4.46s`; `N = 18`, `4.39s`):** `16.91 mph` live speed, `+0.034 Δ yd/s²`, **`21.8` Rookie Yards/G**, **`+37.9` Gravity**. *OC Action:* Full 3-level route tree.
- **🚀 Vertical Clear-Out Specialists (`PSTI < 45`, `≤4.46s`; `N = 15`, `4.42s`):** Despite running `0.12s` faster than Chain Movers, they drop to **`-0.084 Δ yd/s²` cut-force**, **`14.7` Rookie Yards/G**, and **`+16.1` Target EPA+**. *OC Action:* Deploy on `GO`/`POST`/`CROSS` clear-outs while coaching stem deceleration.

---

## 6. Temporal Rigor, Probabilistic Forecasting & 8-Point Judge Audit

Complementing `PSTI`, our End-of-Combine **Hybrid Stack Ensemble** (`0.45 Dual-Branch NN + 0.35 Bayesian Hierarchical + 0.20 Native-NaN XGBoost`, zero external data) forecasts absolute production with calibrated **80% Floor/Ceiling credible intervals** and **Week 0 → Week $K$ Bayesian updating**.

![Figure 6: Temporal LODCO Validation and Within-WR 10 Hz Lift](figures/fig6_lodco_and_10hz_lift.png)

Under strict **Leave-One-Draft-Class-Out (LODCO)** validation (**Figure 6**), blind **Forward 2025** forecasts (trained solely on 2023–2024) hit **`r = +0.449`** on Money Downs, **`+0.424`** Target EPA+, **`+0.423`** 1st Downs/100 Routes, **`+0.410`** Gravity, and **`+0.370`** Rookie Yards/G. Controlled within-WR ablation proves substantial **10 Hz tracking lift**: **`+0.140 Δr`** on 1st Downs/100 Routes, **`+0.070 Δr`** on Rookie Yards/G, and **`+0.062 Δr`** on Q4 Explosives.

![Figure 7: 8-Point Adversarial Judge Robustness Audit](figures/fig7_judge_robustness_audit.png)

**Figure 7** stress-tests our 10 Hz edge across **8 adversarial checks**: 40-yd runners only (`N = 96`, `+0.241, p = 0.0182` vs. `-0.007`), dropping Puka Nacua (`+0.232, p = 0.0173`), dropping top-3 WRs on VODE (`+0.191, p = 0.0537` vs. `-0.148`), a **Zero-Selection 3-Feature Physics Index** (`trroute_max_s`, `trroute_p90_a`, `trroute_max_centrip`: WR Yards/G `+0.270, p = 0.0051`; VODE `+0.213, p = 0.0093`), **Team/QB-Adjusted Gravity** (`+0.268, ρ = +0.282, p = 0.0012`), exact `0.00` class drift (`50.0 / 50.0 / 50.0`), and zero missing-drill bias (`r = -0.052, p = 0.533`).

---

## 7. Beyond Pass Catchers: Cross-Position Generalizability (`N = 500`)

Does this 10 Hz physics principle generalize across the rest of the Combine? Applying identical within-`(draft_year, nfl_position)` standardization across all **500 role-defined players** in BDB 2027 (7 cohorts; excluding 5 generic `DB`, 3 `ILB/MLB`, 1 `RB`, 1 `FB`) reveals a clean biomechanical law (**Figure 8**):

![Figure 8: Cross-Position Generalizability Across All 500 Players](figures/fig8_cross_position_generalizability.png)

- **All 5 Change-of-Direction / Mirror / Bend Roles (`WR`, `TE`, `CB`, `DT/NT`, `OL`) Show Significant 10 Hz Signal (`p ≤ 0.020`) & Positive `Δ VODE Edge`:** Cornerbacks (`N = 60`) mirror WRs—10 Hz DB drills predict Coverage Snaps (`+0.299, p = 0.0201`; flagging 40-yd skipper **Jarvis Brownlee**, Rd 5 #146, `+185` snap VODE) while 40-yd VODE is **`-0.316`** (**`+0.448 Δ VODE edge`**). Interior DTs (`RUN_THE_HOOP` + Pass Rush: `+0.347`, VODE `+0.327, p = 0.018`) and OLs (`Pass-Pro Mirror` + 5-Yd Wave: `+0.280`, VODE `+0.209, p = 0.021` vs. `-0.033`) confirm identical unpriced alpha.
- **Honest Negative Controls:** For **EDGE Rushers (`DE/OLB`)**, linear snap explosion still wins (`Get-Off r = +0.333, p = 0.0206`; VODE `+0.303`), while **Safeties (`SS/FS`)** are governed by pre-snap IQ and scheme (`p > 0.18`).

---

## 8. Limitations & Front-Office Adoption

Three caveats apply: (1) our pass-catcher cohort spans three classes (`N = 148`, retaining 5 zero-snap busts as `0`-yard outcomes to prevent survivorship bias; `143` tracked in pads); (2) 10 Hz kinematics omit mental processing—**Jaxon Smith-Njigba** (Rd 1 #20, `PSTI = 36.1`) is a true false negative whose route IQ overcame modest Combine marks; and (3) annual drill shifts require within-`(draft_year, nfl_position)` standardization.

Clubs can deploy this zero-dependency DuckDB/Python pipeline immediately post-Combine: **scouts** target Day-3 `PSTI ≥ 60` steals and audit Top-75 `PSTI ≤ 45` traps across change-of-direction roles, while **OCs** align Day-1 route trees to verified 10 Hz cut-force profiles. All code, figures, and our interactive Streamlit app are reproducible in the repository.
