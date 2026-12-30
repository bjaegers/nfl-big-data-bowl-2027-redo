# Comprehensive Technical Modeling & Engineering Process Report
## NFL Big Data Bowl 2027 — End-of-Combine Kinematic Translation, Multi-Task Forecasting & Draft-Mispricing Engine

> **Scope & Code Verification:** This report documents the exact mathematical, architectural, data-engineering, and validation specifications implemented across `feature_modules.py`, `skill_position_nn.py`, `build_shorts_to_pads.py`, `build_college_stats.py`, and `app.py`. Every hyperparameter, equation, and empirical metric below is verified directly against the hardened pipeline (`N = 148` WR/TE pass catchers; `N = 500` cross-position cohorts) running on `nfl_data_lite.duckdb`.

---

## 1. System Overview & Architectural Philosophy

Predicting NFL player outcomes strictly at the conclusion of the NFL Scouting Combine presents a notoriously hostile statistical regime:
- **Small-$N$, Wide-$p$:** `N = 148` WR/TE pass catchers across three draft classes (`2023–2025`), paired with `p = 58` to `75` candidate features (`p/N ≈ 0.50` to `0.63` inside each 5-fold training split of `~118` players).
- **Non-Random Informative Missingness:** Up to **71%** of modern prospects skip the 3-Cone and 20-Yard Shuttle drills, and elite prospects routinely skip the 40-yard dash (`10` of `106` WRs skipped the 40-yd dash, including Puka Nacua and Jaxon Smith-Njigba). Standard mean imputation destroys the signal embedded in *who chooses to skip*.
- **Heavy-Tailed, Zero-Inflated Targets:** Rookie NFL production is heavily right-skewed (`yards_per_game` mean `17.57`, median `14.10`, max `89.42`), with zero-snap busts (`5` of `148`) and generational outliers (Puka Nacua, Ladd McConkey, Brian Thomas Jr.) that distort ordinary least-squares gradients.
- **Zero-Dependency Deterministic Cloud Deployment:** The entire training, inference, uncertainty quantification, and validation suite is implemented in **pure NumPy + Pandas + DuckDB** (zero PyTorch, Scikit-Learn, or SciPy runtime dependencies), guaranteeing bit-for-bit deterministic reproducibility and fast Streamlit Community Cloud execution (`< 15` seconds cold start).

To solve these constraints without overfitting, the system separates **unpriced draft-alpha discovery** from **probabilistic absolute production forecasting** using a **Dual-Track Modeling Architecture**:

```mermaid
flowchart TD
    DB["DuckDB Storage Layer\nnfl_data.duckdb (533 MB, 22.65M game frames)\nnfl_data_lite.duckdb (35.5 MB cloud bundle)"]

    subgraph ETL["Offline Reproducible ETLs"]
        E1["build_college_stats.py\nSportsDataverse / cfbfastR\n(strictly season < draft_year)"]
        E2["build_shorts_to_pads.py\n22.65M game_tracking frames\n-> game_tracking_biomechanics\n-> route_tree_biomechanics"]
    end

    subgraph REG["Pluggable FeatureRegistry (feature_modules.py)"]
        M1["Mod 1: Combine Physical\n(19 feats, Branch A)"]
        M2["Mod 2: 10 Hz Combine Tracking\n(39 feats, Branch B)"]
        M3["Mod 3: Bio, Age & Conference\n(5 feats, Branch A)"]
        M4["Mod 4: NGS & Age-Adj Prod\n(4 feats, Branch A)"]
        M5["Mod 5: Public College Career\n(8 feats, Branch A, Optional)"]
    end

    subgraph TRACKA["Track A: Pure 10 Hz Biomarker & Causal Physics"]
        PSTI["Hardened PSTI Index (1-99)\nWithin-(draft_year, pos) Z + EB Shrinkage\n+ Zero-Sel 3-Feat Control"]
        STP["Shorts-to-Pads Causal Engine\nRoute-Adj Per-Play Means\n+ Partial r + OC Archetypes"]
        VODE["Post-Hoc Residual VODE\nDraft Pick Joined ONLY Post-Hoc"]
        CROSS["Cross-Position Engine\nAll 500 Role-Defined Players"]
    end

    subgraph TRACKB["Track B: Multi-Task Ensemble Forecasting (11 Targets)"]
        NN["Model 1: DualBranchCombineNN\nSiLU + Ridge Skip + Huber Loss"]
        BAY["Model 2: Bayesian Hierarchical\nPartial Pooling + ARD + 80% CI"]
        XGB["Model 3: Pure NumPy XGBoost\nDepth-2 + Native NaN Routing"]
        ENS["Hybrid Stack Ensemble\n0.45 NN + 0.35 Bayes + 0.20 XGB"]
    end

    subgraph DOWN["Downstream Decision Engines"]
        SIM["Situational & Q4 Clutch\nGame Simulator (Poisson)"]
        UPD["Week 0 -> Week K\nBayesian Belief Updating"]
        KNN["Hybrid 70/30 Trait+Latent\nNearest-Neighbor Comps"]
    end

    E1 --> DB
    E2 --> DB
    DB --> REG
    M2 --> PSTI
    PSTI --> STP
    PSTI --> VODE
    DB --> CROSS
    REG --> NN
    REG --> BAY
    REG --> XGB
    NN --> ENS
    BAY --> ENS
    XGB --> ENS
    ENS --> SIM
    BAY --> UPD
    NN --> KNN
    ENS --> VODE
```

---

## 2. Data Architecture, Cohort Hygiene & Strict Leakage Boundaries

### 2.1 Dual-Database Strategy
- **Full Analytical Warehouse (`nfl_data.duckdb`, `533.26 MB`, git-ignored):** Contains all `23.4M+` raw rows including `game_tracking_2023` (`3,665,443` rows), `game_tracking_2024` (`7,827,944` rows), and `game_tracking_2025` (`11,160,903` rows), unified under the `game_tracking` view (`22,654,290` frames).
- **Cloud Deployment Bundle (`nfl_data_lite.duckdb`, `35.51 MB`, committed to GitHub):** Retains `100%` of `players` (`510`), `combine_results` (`510`), `combine_tracking` (`431,094` frames covering all `510` players), `player_play` (`314,197` play rows), `games` (`1,002`), plus three compact pre-aggregated analytical tables materialized from the full data:
  1. `college_career_stats` (`150` rows, from `build_college_stats.py`)
  2. `game_tracking_biomechanics` (`143` live WR/TE players aggregated from `3,998,673` frames across `52,860` plays, via `build_shorts_to_pads.py`)
  3. `route_tree_biomechanics` (`10` live NFL route profiles across `52,860` WR/TE routes)

### 2.2 Cohort Selection & Survivorship Funnel
The BDB 2027 dataset spans `510` Combine invitees across four core position groups (`WR/TE` = `148`, `OL` = `121`, `DL/EDGE` = `118`, `DB` = `118`) plus `5` miscellaneous outliers (`2` ILB, `1` MLB, `1` RB, `1` FB).
- **Core Modeling Cohort (`N = 148` Pass Catchers):** Filtered cleanly to `WHERE p.nfl_position IN ('WR', 'TE')` (`106` WRs, `42` TEs), excluding the 2 stray `RB`/`FB` players that broke within-position standardization.
- **Zero Survivorship Bias in Pre-Draft Modeling:** All `148` Combine WR/TEs are retained in `build_skill_position_dataset` via `LEFT JOIN` to `player_play`. The `5` invitees who never logged an active NFL snap (`1` WR: Lideatrick Griffin; `4` TEs: Leonard Taylor, Gavin Bartholomew, Jake Briningstool, Jalin Conyers) are retained as `0.0`-production outcomes so bottom-tail busts are never truncated.
- **Live Pad Tracking Funnel (`148 → 143`):** Option 1 live-game biomechanics necessarily evaluates the `143` WR/TEs (`105` WRs, `38` TEs) who logged active NFL route snaps in `game_tracking`.
- **Year-1 Injury/Redshirt Horizon Nuance:** Exactly `2` players (`1.4%` of `N = 148`) missed virtually all of Year 1 and returned in Year 2—`Tahj Washington` (`0` games in 2024 → `8` in 2025) and `Roman Wilson` (`1` game in 2024 → `16` career games). Their Year-1 `yards_per_game` is `0.0`, while all `9` multi-season rate/EPA/Gravity targets and live pad biomechanics automatically capture their 2025 production.

### 2.3 Strict End-of-Combine Information Boundary
**Hard Anti-Leakage Invariant:** `draft_round` and `draft_overall_pick` are **never selected** in `build_skill_position_dataset()`. Every feature in Modules 1–5 reflects information strictly available at the close of the NFL Scouting Combine in early March (`season < draft_year` enforced on all external college data). Draft capital is queried **strictly post-hoc** inside `run_draft_mispricing_analysis()` and `run_cross_position_generalizability()` solely to evaluate market mispricing (`Residual VODE`).

---

## 3. Target Variable Engineering (11 Multi-Task Targets)

Play-by-play records in `player_play` are filtered to remove nullified penalties (`play_nullified_by_penalty IS NULL OR = 'N'`), joined to `games` for `season`, `week`, and home/away team mapping, and aggregated across two explicit horizons:

1. **Strictly Rookie Season (`season == draft_year`, `rk_games`) — 2 Targets:** Ensures apples-to-apples Year-1 volume comparisons across 2023, 2024, and 2025 draft classes.
2. **Early-Career Rate-Normalized (`2023–2025`, `career_summary`) — 9 Targets:** Maximizes signal-to-noise on rarer events (4th-quarter touchdowns, 3rd/4th-down conversions, decoy gravity) while normalizing by effective season exposure:
   $$S_{\text{eq},i} = \max\!\left(1.0,\; \frac{\text{career\_games}_i}{15.0}\right), \qquad R_{\text{denom},i} = \max\!\left(25.0,\; \text{career\_total\_routes}_i\right)$$

Touchdowns are parsed robustly via `_is_player_td()` (matching `TOUCHDOWN` in `play_description` while rejecting `REVERSED` plays and requiring `(rec_yards > 0 OR rush_yards > 0) AND fumble_lost == 0`). Clutch plays are defined as `quarter >= 4` AND `(|score_diff| <= 8 OR 0.15 <= team_wp <= 0.85)`.

### Complete 11-Target Specification & Empirical Distribution (`N = 148` WR/TE)

| # | Target Column | Suite & Horizon | Mathematical Definition | Mean | Median | SD | Max | Clamped $\ge 0$? |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `yards_per_game` | Box (Yr 1) | $\text{mean}(\text{rec\_yds} + \text{rush\_yds})$ per Yr-1 game | `17.57` | `14.10` | `15.16` | `89.42` | Yes |
| 2 | `tds_per_game` | Box (Yr 1) | $\text{mean}(\text{is\_td})$ per Yr-1 game | `0.10` | `0.05` | `0.14` | `0.62` | Yes |
| 3 | `clutch_yards_per_game` | Q4 Clutch (Yrs 1–3) | $\sum \text{clutch\_yds} / S_{\text{eq}}$ | `32.27` | `18.76` | `40.61` | `263.53` | Yes |
| 4 | `q4_tds_per_game` | Q4 Clutch (Yrs 1–3) | $\sum \text{q4\_tds} / S_{\text{eq}}$ | `0.42` | `0.00` | `0.63` | `2.65` | Yes |
| 5 | `q4_explosive_per_game` | Q4 Clutch (Yrs 1–3) | $\sum \mathbb{I}[\text{Q4} \wedge \text{yds} \ge 15] / S_{\text{eq}}$ | `1.46` | `1.00` | `1.73` | `9.12` | Yes |
| 6 | `clutch_wpa_per_season` | Q4 Clutch (Yrs 1–3) | $\sum \max(0, \text{team\_wpa})_{\text{catch/rush, clutch}} / S_{\text{eq}}$ | `0.14` | `0.07` | `0.20` | `1.14` | Yes |
| 7 | `first_downs_per_100_routes` | Team Impact (Yrs 1–3) | $(\sum \mathbb{I}[\text{yds} \ge \text{ytg}] / R_{\text{denom}}) \times 100$ | `5.74` | `5.65` | `3.12` | `16.67` | Yes |
| 8 | `third_fourth_conv_per_season` | Team Impact (Yrs 1–3) | $\sum \mathbb{I}[\text{down} \in \{3,4\} \wedge \text{1st down}] / S_{\text{eq}}$ | `3.93` | `2.77` | `3.95` | `21.76` | Yes |
| 9 | `target_epa_per_season` | Team Impact (Yrs 1–3) | $\sum \max(0, \text{EPA})_{\text{targeted}} / S_{\text{eq}}$ | `20.94` | `14.85` | `21.58` | `130.78` | Signed |
| 10 | `tprr_pct` | Team Impact (Yrs 1–3) | $(\sum \text{is\_target} / R_{\text{denom}}) \times 100$ | `16.65` | `16.23` | `6.03` | `34.21` | Yes |
| 11 | `gravity_non_target_epa_100` | Team Impact (Yrs 1–3) | $\frac{\sum \max(0, \text{EPA})_{\text{non-target}}}{\text{non\_target\_snaps} + 120.0} \times 100$ | `29.93` | `31.13` | `16.27` | `57.53` | Signed |

**Why `+ 120.0` in Offensive Gravity?** Adding `120.0` pseudo-snaps to the denominator applies Empirical Bayes shrinkage toward `0` for low-snap backups, preventing a 5-snap rookie whose teammate happened to catch a 60-yard bomb from spiking to `150 EPA/100`. Furthermore, an adversarial audit proved `Corr(gravity_non_target_epa_100, team_season_pass_epa) = +0.041 (p = 0.628)`—confirming it is **not** a QB/team-offense artifact.

---

## 4. Modular Feature Engineering Pipeline (`feature_modules.py`)

Rather than hardcoding a monolithic feature matrix, `feature_modules.py` implements a pluggable `FeatureModule` dataclass and `FeatureRegistry` container. Each module declares its `module_id`, `granularity`, `branch` (`"physical"` → Branch A vs. `"movement"` → Branch B in `DualBranchCombineNN`), `features`, `builder`, and `requires_external_data` flag. Adding any new granularity block requires zero edits to downstream model training code.

### Registered Feature Modules (`75` Total Features Across `5` Modules)

| Module ID | Features | Avg Coverage (`N=148`) | NN Branch | External Data? | Core Feature Engineering Formulas & Signals |
| :--- | :---: | :---: | :--- | :---: | :--- |
| `combine_physical` | `19` | `81.7%` | Branch A | No | `is_wr`, `is_te`, height/weight/hands/arms/wingspan, `bmi = 703*w/h^2`, `catch_radius = arm + wing + hand`, `ten_yd_split`, `forty`, `speed_score = 200*w/forty^4`, `vertical`, `broad_jump`, `burst_score = vert + broad`, `three_cone`, `short_shuttle`, `agility_score = cone + shuttle`, `bench_reps` |
| `combine_movement` | `39` | `77.2%` | Branch B | No | Frame-level 10 Hz (`dt = 0.1s`) kinematic differentials from `combine_tracking` (`entity_type = 'PLAYER'`): tangential accel, centripetal G-force, COD speed, 40-yd temporal sprint phases, speed retention ratios, and 6 drill-specific peak profiles |
| `player_bio_conference` | `5` | `100.0%` | Branch A | No | `age_at_combine` (relative to `March 1` of `draft_year`), `is_young_prospect` (`< 22.0`), `is_power_conf` (SEC/B1G/ACC/B12/P12 + Notre Dame), `is_sec_bigten`, `conf_tier` (`3` Power / `2` G5 / `1` FCS) |
| `combine_ngs` | `4` | `99.5%` | Branch A | No | `ngs_athleticism_score`, `ngs_college_production_score`, `ngs_final_score`, plus engineered **`age_adj_production = ngs_college_production_score / max(1.5, age_at_combine - 18.0)`** |
| `college_career_stats` | `8` | `97.3%` | Branch A | Yes (Public) | Curated low-collinearity SportsDataverse/`cfbfastR` metrics (`2017–2024`, strictly `season < draft_year`, `100%` FBS match): `cfb_peak_ypg`, `cfb_final_ypg`, `cfb_peak_yptpa`, `cfb_peak_epa_game`, `cfb_peak_yds_share`, `cfb_peak_dominator`, `cfb_career_tds`, `cfb_breakout_age` |

### 4.1 10 Hz Frame-Level Kinematic Differentials (`build_combine_movement_module`)
For every player-drill-attempt trajectory ordered by `time` at `10 Hz` ($\Delta t = 0.1\,\text{s}$):
- **Shortest Circular Heading Change ($\Delta \theta_t \in [0^\circ, 180^\circ]$):**
  $$\Delta \theta_t = \left|\left((\text{dir}_t - \text{dir}_{t-1} + 180^\circ) \bmod 360^\circ\right) - 180^\circ\right|$$
- **Signed Tangential Acceleration (Linear Drive & Braking Deceleration, $\text{yd/s}^2$):**
  $$a_{\text{tang},t} = \frac{s_t - s_{t-1}}{0.1}$$
  *(P95 captures explosive linear drive; P05 `trroute_max_decel` captures hard-stop stem braking control.)*
- **Lateral Centripetal Cut-Force Acceleration ($\text{yd/s}^2$):**
  $$a_{\text{centrip},t} = s_t \cdot \frac{\text{radians}(\Delta \theta_t)}{0.1} = v_t \cdot \omega_t$$
- **Change-of-Direction (COD) Retention Speed:** Mean velocity $s_t$ strictly on active cutting frames where $\Delta \theta_t > 20^\circ$ and $s_t > 2.0\,\text{yd/s}$.
- **Temporal Sprint Phases (Active Frames $s_t > 1.5\,\text{yd/s}$, normalized position $u_t \in [0, 1]$):**
  - Phase 1 Burst (`u < 0.25`): `tr40_phase1_burst_a` ($\max a$)
  - Phase 2 Drive (`0.25 <= u < 0.50`): `tr40_phase2_drive_s` ($\text{mean } s$)
  - Phase 4 Finish (`u >= 0.75`): `tr40_phase4_finish_s` ($\text{mean } s$), yielding `tr40_speed_retention = phase4_finish_s / tr40_max_s`.
- **Cross-Drill Translation & Specific Route Trees:** `route_to_40_speed_ratio = trroute_max_s / tr40_max_s`, `gauntlet_speed_retention`, `route_late_speed_retention`, and peak `(max_s, max_a)` profiles for 6 signature WR/TE drills (`GAUNTLET_DRILL`, `GO_ROUTE_RIGHT`, `SLANT_ROUTE_LEFT`, `DAGGER_ROUTE_LEFT`, `CURL_ROUTE_RIGHT`, `OVER_SHOULDER_ADJUST`).

### 4.2 Four Preset Feature Tiers
- **Tier 1 (`58` feats):** `combine_physical` + `combine_movement` (Pure Combine Measurables & 10 Hz Tracking)
- **Tier 2 (`63` feats):** Tier 1 + `player_bio_conference`
- **Tier 3 (`67` feats — Primary BDB Benchmark, 0 External Data):** Tier 2 + `combine_ngs`
- **Tier 4 (`75` feats — Full Pre-Draft Package):** Tier 3 + `college_career_stats` (BDB-2027 Section 6 compliant public data)

---

## 5. Track A: Judge-Hardened `PSTI` Biomarker & Zero-Selection Control

While Track B's 67-feature ensemble forecasts *absolute* NFL production (combining size, age, college output, and athleticism), Track A isolates **pure 10 Hz athletic separation** with **zero stopwatch 40-yd times, zero college stats, and zero draft capital** via the **Play-Speed Translation & Cut-Force Index (`PSTI`)** (`compute_psti_index`):

- **Pillar 1 (`Play-Speed Transfer`):** `route_to_40_speed_ratio`, `trroute_max_s`, `drill_slant_ro_max_s`
- **Pillar 2 (`Explosive Route Burst`):** `drill_go_route_max_a`, `drill_gauntlet_max_a`, `tr40_p90_a`, `tr40_max_tang_a`
- **Pillar 3 (`Cut-Force & Braking Control`):** `trroute_max_centrip`, `trroute_p90_a`, `-trroute_max_decel` (inverted so harder braking = higher positive z-score)

### Hardening Fixes Applied After Internal Adversarial Audit
1. **Within-`(draft_year, nfl_position)` Z-Scoring (`_within_class_position_zscore`):** Internal audit discovered that `drill_slant_ro_max_s` shifted by `-1.0 yd/s` in 2025 relative to 2023–2024, creating an artificial `+9.1`-point 2023-vs-2025 `PSTI` drift under pooled z-scoring. Standardizing strictly within each `(draft_year, nfl_position)` stratum (falling back to position-wide stats only if $n < 5$), clipped to $[-3.0, +3.0]$, reduced cross-year class drift to **`0.00` points** (`50.0 / 50.0 / 50.0`).
2. **Two-Stage Empirical Bayes Observation-Count Shrinkage (`_safe_row_nanmean`):** Internal audit also found that averaging fewer non-missing drills (`k = 5..8` vs. `k = 10`) inflated `PSTI` standard deviation from `15.6` to `22.6`, mechanically pushing drill-skippers toward `1` or `99`. Applying pillar-level shrinkage (`safe_sum / (k_pillar + 0.75)`) followed by composite count shrinkage (`n_obs / (n_obs + 1.5)`) completely eliminated missing-drill extremity bias (`Corr(n_obs, |PSTI - 50|) = -0.052, p = 0.533`).
3. **Final Per-Class Scaling:**
   $$\text{PSTI}_i = \text{clip}\!\left(50 + 18 \cdot \frac{\text{raw}_i - \mu_{\text{year}}}{\sigma_{\text{year}}},\; 1,\; 99\right)$$
4. **Zero-Selection 3-Feature Pure Physics Benchmark (`psti_zero_sel_score`):** To prove `PSTI` does not rely on in-sample drill cherry-picking, we compute an unselected control using only the 3 broadest all-route tracking aggregates (`trroute_max_s`, `trroute_p90_a`, `trroute_max_centrip`, `99.3%` coverage) with `eb_shrink_k = 0.5`. It retains strong significance on both WR Yr-1 Yards/G (`r = +0.270, p = 0.0051`) and All-Pass-Catcher Residual VODE (`r = +0.213, p = 0.0093`).

---

## 6. Track B — Model Family 1: Dual-Branch Multi-Task Neural Network

Implemented from scratch in pure NumPy in `DualBranchCombineNN` (`skill_position_nn.py`).

### 6.1 Why a Dual-Branch Multi-Task Residual Architecture?
On `N ≈ 118` training players per fold, a vanilla MLP immediately overfits (`R² < 0`). `DualBranchCombineNN` solves small-sample instability via **four synergistic inductive biases**:
1. **Modality-Separated Encoders (Dual Branch):** Prevents high-dimensional 10 Hz kinematic features (`d_m = 39`) from drowning out compact physical/bio/NGS features (`d_p = 19..36`), forcing separate compact representations before cross-modal fusion.
2. **Hard Multi-Task Parameter Sharing (`11` Simultaneous Targets):** Training all 11 correlated NFL targets jointly through a single 24-unit bottleneck acts as an implicit regularizer—forcing hidden neurons to learn genuine athletic separation rather than memorizing single-target noise.
3. **Ridge-Initialized Linear Skip Path (`W_skip`):** Anchors predictions to a well-conditioned closed-form L2 linear solution at Epoch 0 so the nonlinear hidden branches only need to learn *interaction residuals* (inspired by ResNet skip connections).
4. **Huber / Smooth-L1 Loss ($\delta = 1.25$):** Caps gradient magnitude for extreme outliers (e.g., Puka Nacua's `89.4` yds/g) while maintaining smooth quadratic convergence near zero.

```mermaid
flowchart LR
    XP["Branch A Inputs X_p\n(Physical, Bio, NGS, CFB)\nd_p features"] --> LP["Dense(d_p -> 16)\n+ SiLU"]
    XM["Branch B Inputs X_m\n(10 Hz Combine Tracking)\nd_m = 39 features"] --> LM["Dense(39 -> 20)\n+ SiLU"]
    LP --> CAT["Concatenate\n36-D Representation"]
    LM --> CAT
    CAT --> LJ["Joint Fusion Layer\nDense(36 -> 24) + SiLU\n(Latent Role Embedding)"]
    LJ --> OUT["Nonlinear Residual Head\nDense(24 -> 11)"]
    XALL["All Standardized Inputs X_s\n(In-Fold Relevance Scaled)"] --> SKIP["Ridge-Initialized Skip\nW_skip (lambda = 45.0)\nd -> 11"]
    OUT --> ADD(("+"))
    SKIP --> ADD
    ADD --> YHAT["11 Standardized Targets\n-> Unscale & Clamp >= 0"]
```

### 6.2 Strict In-Fold Preprocessing & Relevance Scaling (`_preprocess_fit`)
Executed **exclusively inside each training fold** (zero validation leakage):
1. **Median Imputation:** Missing values (`NaN`) in column $j$ are imputed with the **in-fold training median** $m_j$. Feature coverage $c_j = \text{mean}(\text{isfinite}(X_{:,j}))$ is recorded prior to imputation.
2. **Clipped Z-Standardization:** $X_s = \text{clip}((X - \mu_X) / \sigma_X, -3.5, +3.5)$ and $Y_s = (Y - \mu_Y) / \sigma_Y$.
3. **Coverage-Aware Multi-Task Input Relevance Scaling:** Computes the in-fold cross-correlation matrix $C = \frac{1}{n}|X_s^\top Y_s| \in \mathbb{R}^{d \times 11}$ and scales each input column by:
   $$\alpha_j = \text{clip}\!\left(2.5 \cdot \max_{t} C_{j,t} \cdot \sqrt{\text{clip}(c_j, 0.2, 1.0)},\; 0.30,\; 1.40\right)$$
   This softly attenuates noisy, low-coverage drills (like 3-cone with `29%` coverage) before gradient descent begins while preserving non-zero signal floor (`0.30`).

### 6.3 Exact Forward Pass, Loss & Backpropagation Equations
- **Activation Function (SiLU / Swish):**
  $$\phi(z) = z \cdot \sigma(z), \qquad \phi'(z) = \sigma(z)\big(1 + z(1 - \sigma(z))\big), \qquad \sigma(z) = \frac{1}{1 + e^{-\text{clip}(z, -20, 20)}}$$
- **Initialization:** Xavier-like Gaussian scaling $W_p \sim \mathcal{N}(0, 1/d_p)$, $W_m \sim \mathcal{N}(0, 1/d_m)$, $W_j \sim \mathcal{N}(0, 1/36)$, damped output weights $W_o \sim \mathcal{N}(0, (0.15/\sqrt{24})^2)$, and exact **Ridge closed-form skip initialization**:
  $$W_{\text{skip}}^{(0)} = \left(X_s^\top X_s + 45.0\, I_d\right)^{-1} X_s^\top Y_s$$
- **Forward Equation:**
  $$a_p = \phi(X_p W_p + b_p), \quad a_m = \phi(X_m W_m + b_m), \quad a_j = \phi([a_p \,\|\, a_m] W_j + b_j)$$
  $$\hat{Y}_s = a_j W_o + b_o + X_s W_{\text{skip}}$$
- **Huber / Smooth-L1 Loss Gradient ($\delta = 1.25$):** For error $E = \hat{Y}_s - Y_s$:
  $$G_{\text{out}} = \frac{1}{n} \begin{cases} E_{i,t} & \text{if } |E_{i,t}| \le 1.25 \\ 1.25 \cdot \text{sign}(E_{i,t}) & \text{otherwise} \end{cases}$$
- **L2 Weight Decay & Optimization Schedule:**
  - Regularized gradients add $\lambda_{\text{wd}} W$ (`weight_decay = 0.35`) to `Wp, Wm, Wj, Wo` and **`1.5 × 0.35 = 0.525`** to `W_skip` (stronger shrinkage on the direct linear skip prevents linear memorization).
  - Full-batch **Adam** ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$) for **`300` epochs** with **Cosine Annealing Learning Rate**:
    $$\eta_e = 0.015 \cdot \frac{1}{2}\left(1 + \cos\!\left(\frac{\pi e}{300}\right)\right)$$
- **Inference Post-Processing:** Unscales $\hat{Y} = \hat{Y}_s \odot \sigma_Y + \mu_Y$ and clamps the 9 non-negative targets (`NON_NEGATIVE_MASK`) to $\ge 0.0$ while leaving `target_epa_per_season` and `gravity_non_target_epa_100` signed.
- **Perturbation Feature Importance (`compute_feature_importances`):** For each feature $j$, evaluates the ensemble-averaged finite-difference shift $\Delta_j = \mathbb{E}[\hat{Y}(X_j + 0.5\sigma_j) - \hat{Y}(X_j - 0.5\sigma_j)]$ across all 5 fold models.

### 6.4 Hyperparameter Origins, Sensitivity Sweep & Self-Pruning Regime Audit
The initialization defaults (`h_phys=16`, `h_move=20`, `h_joint=24`, `lr=0.015`, `weight_decay=0.35`, `epochs=300`, `seed=42`) were chosen from **first-principles small-$N$ heuristics** rather than exhaustive grid search on `N = 148`: `h_phys=16` and `h_move=20` apply ~`0.5–0.8×` compression to each input branch before a `36 → 24 → 11` multi-task bottleneck; `lr=0.015` compensates for full-batch (1-step/epoch) Cosine-Annealed Adam over `300` steps; and heavy `weight_decay=0.35` (`0.525` on `W_skip`) prevents memorization of `~118` training players.

A **34-run read-only sensitivity sweep** (Tier 3, `N = 148`, 5-fold CV) verified both rock-solid out-of-sample stability **and** an important structural behavior of L2 regularization on small-$N$ residual networks:

| Sweep Configuration | Mean 11-Target `r` | Mean $\rho$ | Mean MAE | Rookie Yds/G `r` | Target EPA+ `r` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`16/20/24`, `lr=0.015`, `wd=0.35`, `ep=300`)** | **`0.3991`** | `0.4217` | `6.430` | `0.382` | `0.567` |
| Width: Half (`8/10/12`) & Double (`32/40/48`) | `0.3991` | `0.4217` | `6.430` | `0.382` | `0.567` |
| LR: `0.005` / `0.010` / `0.025` / `0.040` | `0.3991` | `0.4217` | `6.430` | `0.382` | `0.567` |
| Epochs: `150` / `500` | `0.3991` | `0.4217` | `6.430` | `0.382` | `0.567` |
| **10 Random Init Seeds (Fixed Folds)** | `0.3991 ± 0.0000` | `0.4217` | `6.430` | `0.382` | `0.567` |
| **10 Random 5-Fold CV Splits (Repeated CV)** | **`0.3996 ± 0.0124`** | `0.4274 ± 0.015` | `6.473` | `0.396 ± 0.026` | `0.567 ± 0.016` |
| `weight_decay = 0.001` *(naive deep learning)* | `0.2679` | `0.2386` | `8.704` | `0.142` | `0.402` |
| `weight_decay = 0.10` / `0.20` / `0.50` / `0.75` | `0.3927–0.3989` | `0.400–0.426` | `6.42–6.54` | `0.365–0.387` | `0.563–0.567` |

**Weight-Norm Diagnostic (Self-Pruning of the Nonlinear Branch):**

| `weight_decay` | $\|W_p\|_F$ | $\|W_m\|_F$ | $\|W_j\|_F$ | $\|W_o\|_F$ | $\|W_{\text{skip}}\|_F$ | Effective Regime |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0.001` | `6.176` | `7.812` | `8.748` | `5.751` | `5.446` | Active MLP — **severe small-$N$ overfitting (`r = 0.268`)** |
| `0.030` | `2.398` | `3.187` | `3.370` | `3.048` | `2.251` | Weakly active nonlinear residual |
| `0.050` | `0.000` | `0.000` | `0.000` | `0.000` | `2.803` | Nonlinear branch pruned to zero |
| **`0.350` (active)** | **`0.000`** | **`0.000`** | **`0.000`** | **`0.000`** | **`1.028`** | **Globally convex Multi-Task Huber-Ridge skip optimum (`r = 0.399`)** |

> **Critical Transparency Finding:** At `weight_decay = 0.35` (indeed for any `wd >= 0.05`), the L2 penalty across the 3-layer chain (`Wp → Wm → Wj → Wo`) **self-prunes the nonlinear hidden branch to exact zero (`||Wo|| = 0.00000`)**. Consequently, at its production setting on `N = 118` training players, `DualBranchCombineNN` converges deterministically to the **unique globally convex optimum of Multi-Task Huber-Loss Ridge Regression** via `W_skip`—which simultaneously explains: (1) why hidden widths, learning rate, epoch count, and random seed exhibit `0.0000` variance; (2) why performance stays remarkably flat across a 7.5× range of `weight_decay` (`0.10–0.75`, spread `0.0064`) and 10 repeated 5-fold CV splits (`0.3996 ± 0.0124`); and (3) why **empirical small-$N$ bias-variance dynamics favor Huber-regularized linear shrinkage** over an active unconstrained MLP (`0.399` vs. `0.268`), while delegating genuine non-linear threshold and missing-value interactions to **Model Family 3 (`MultiTargetXGBoostRegressor`)**.

---

## 7. Track B — Model Family 2: Multi-Target Bayesian Hierarchical Model

Implemented in `MultiTargetBayesianHierarchicalModel` (`skill_position_nn.py`).

### 7.1 Exposure Precision Weighting & Hierarchical Partial Pooling
1. **Exposure Precision Weights:** A player with 35 NFL games provides far lower sampling noise on per-game/per-season rates than a player with 2 games. Each training observation receives bounded precision weight:
   $$w_i = \text{clip}\!\left(\frac{\text{career\_games}_i}{\overline{\text{career\_games}}},\; 0.25,\; 2.00\right)$$
   Weighted standardization ($\mu_X, \sigma_X$) and weighted global means $\bar{y}_{\text{global}}$ are computed strictly in-fold using $w$.
2. **Position-Group Partial Pooling Prior:** For each position group $g \in \{\text{WR}, \text{TE}\}$ with effective exposure mass $n_g = \sum_{i \in g} w_i$, the hierarchical intercept shrinks the group mean toward the global mean with prior pseudo-count `8.0`:
   $$\mu_g = \left(\frac{n_g}{n_g + 8.0}\right)\bar{y}_g^{(w)} + \left(\frac{8.0}{n_g + 8.0}\right)\bar{y}_{\text{global}}$$
   Targets are centered around their hierarchical prior: $Y_{\text{res},i} = Y_i - \mu_{g(i)}$.

### 7.2 Empirical Bayes ARD Shrinkage & Analytical Credible Intervals
For each target $t \in \{1, \dots, 11\}$:
1. **Automatic Relevance Determination (ARD) Prior Precision:** Computes weighted in-fold correlation $r_{j,t} = \frac{|X_{s,:,j}^\top (w \odot y_{\text{res},t})|}{(\sum w_i)\,\text{sd}(y_{\text{res},t})}$ and assigns a feature-specific diagonal prior precision matrix $\Lambda_t = \text{diag}(\lambda_{1,t}, \dots, \lambda_{d,t})$ (`alpha_prior = 55.0`):
   $$\lambda_{j,t} = \frac{55.0}{\text{clip}\!\left(3.0 \cdot r_{j,t}^{1.2} \cdot \sqrt{\text{clip}(c_j, 0.15, 1.0)},\; 0.20,\; 2.50\right)}$$
   Irrelevant or sparse features receive prior precision up to `275.0` (heavy shrinkage toward `0`), while high-signal, high-coverage features drop to `22.0`.
2. **Closed-Form Posterior Distribution:**
   $$\Sigma_{\text{post},t} = \left(X_s^\top W X_s + \Lambda_t\right)^{-1}, \qquad \hat{\beta}_{\text{post},t} = \Sigma_{\text{post},t}\, X_s^\top (w \odot y_{\text{res},t})$$
   Residual noise variance is estimated via weighted MSE: $\hat{\sigma}_t^2 = \frac{\sum w_i (y_{i,t} - \hat{y}_{i,t})^2}{\sum w_i}$.
3. **Posterior Predictive Uncertainty & 80% Floor/Ceiling Intervals:** For any new prospect $x_*$, epistemic uncertainty $x_*^\top \Sigma_{\text{post},t} x_*$ combines with aleatoric player-talent variance (`0.35` scale):
   $$\hat{\sigma}_{\text{pred},t}(x_*) = \sqrt{\max\!\left(10^{-4},\; \hat{\sigma}_t^2 \left(0.35 + x_*^\top \Sigma_{\text{post},t} x_*\right)\right)}$$
   Yielding calibrated **10th-Percentile Floor** ($\hat{\mu}_t - 1.2816\,\hat{\sigma}_{\text{pred},t}$, clamped $\ge 0$ on non-negative targets) and **90th-Percentile Ceiling** ($\hat{\mu}_t + 1.2816\,\hat{\sigma}_{\text{pred},t}$).

### 7.3 In-Season Conjugate Normal-Normal Updating (`compute_bayesian_season_trajectory`)
Tracks how a front office updates its Combine prior ($\mu_0, \sigma_0$ at Week 0) game-by-game through live NFL performance (`tau_prior_games = 6.5` standard 18-route games):
- Each played game $k$ contributes route-normalized evidence $r_{\text{eq},k} = \max(0.25, \text{routes}_k / 18.0)$, accumulating $R_K = \sum_{k=1}^K r_{\text{eq},k}$.
- Posterior belief weight and updated distribution after $K$ games:
  $$w_{\text{obs}}(K) = \frac{R_K}{R_K + 6.5}, \qquad \mu_{\text{post}}(K) = (1 - w_{\text{obs}})\mu_0 + w_{\text{obs}}\bar{y}_K, \qquad \sigma_{\text{post}}(K) = \sigma_0 \sqrt{1 - 0.65\,w_{\text{obs}}}$$

---

## 8. Track B — Model Family 3: Native-`NaN` XGBoost / GBDT

Implemented in `_PureXGBTree` and `MultiTargetXGBoostRegressor` (`skill_position_nn.py`).

### 8.1 Sparsity-Aware Split Finding (Zero Imputation Required)
Unlike the NN and Bayesian models, `MultiTargetXGBoostRegressor` ingests raw `X` **with `NaN` values intact**. At every candidate feature $j$ (drawn from a `65%` random column subsample) and every quantile split threshold $\tau \in \{P_{20}, P_{35}, P_{50}, P_{65}, P_{80}\}$ of finite values, the tree explicitly evaluates **both** missing-value default directions (`nan_go_left ∈ {True, False}`), maximizing the exact L2-regularized second-order XGBoost gain (Chen & Guestrin 2016, Section 3.4; Hessian $h_i = 1$ under squared error):
$$\text{Gain} = \frac{G_L^2}{n_L + \lambda} + \frac{G_R^2}{n_R + \lambda} - \frac{(G_L + G_R)^2}{n + \lambda}, \qquad w_{\text{leaf}}^* = -\frac{\sum_{i \in \text{leaf}} g_i}{n_{\text{leaf}} + \lambda}$$
This allows the trees to learn directly when *skipping* a Combine drill (e.g., skipping the 3-Cone or 40-yd dash) predicts higher NFL target-earning power!

### 8.2 Small-Sample Regularization Hyperparameters

| Hyperparameter | Value | Engineering Purpose on `N = 118` / Fold |
| :--- | :---: | :--- |
| `n_estimators` | `36` | Shallow boosting horizon prevents late-round noise fitting |
| `lr` (shrinkage) | `0.065` | Slow additive updates smooth step-function variance |
| `max_depth` | `2` | Allows pairwise athletic thresholds (at most 4 leaves/tree) |
| `min_samples_leaf` | `8` | Enforces $\ge 8$ players per leaf (~7% of training fold) |
| `reg_lambda` ($\lambda$) | `10.0` | Heavy L2 leaf-weight shrinkage stabilizes small-leaf estimates |
| `subsample` | `0.80` | Stochastic row bagging reduces variance across correlated trees |
| `colsample` | `0.65` | Random feature subsampling prevents NGS/40-yd from monopolizing splits |

---

## 9. Ensembling Strategy, 4-Tier Ablation & Multi-Model Benchmarks

### 9.1 Convex Hybrid Stack Ensemble
The three model families provide genuinely orthogonal inductive biases: continuous multi-task representation learning (`DualBranchCombineNN`), exposure-weighted partial pooling with analytical uncertainty (`BayesianHierarchical`), and non-linear native-`NaN` threshold splits (`XGBoost`). Predictions are combined via fixed convex weights (not meta-learned on $N=148$ to avoid second-level meta-overfitting):
$$\hat{Y}_{\text{Hybrid}} = 0.45\,\hat{Y}_{\text{NN}} + 0.35\,\hat{Y}_{\text{Bayes}} + 0.20\,\hat{Y}_{\text{XGB}}$$

### 9.2 Live 5-Fold Cross-Validation: Model Family Comparison (Tier 3 Full BDB, `67` Features, `0` External Data)

| Target Dimension | Dual-Branch NN (`r`) | Bayesian Hier. (`r`) | XGBoost Native-NaN (`r`) | **Hybrid Stack (`r`)** | Best Family & Why |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Value Creation: Target EPA+ / Season** | `0.567` | `0.545` | `0.513` | **`0.573`** | **Hybrid** beats all 3 base learners |
| **Money Downs: 3rd/4th Conv / Season** | **`0.563`** | `0.529` | `0.461` | `0.559` | NN / Hybrid (multi-task volume) |
| **Offensive Gravity: Decoy EPA / 100** | **`0.533`** | `0.479` | `0.501` | `0.529` | NN / Hybrid |
| **Q4 Explosive Plays / Season** | **`0.474`** | `0.428` | `0.378` | `0.461` | NN (shared Q4 bottleneck) |
| **Q4 Clutch Yards / Season** | **`0.438`** | `0.411` | `0.337` | `0.432` | NN / Hybrid |
| **Rookie Yards / Game (Yr 1)** | **`0.382`** | `0.353` | `0.282` | `0.369` | NN / Hybrid |
| **Q4 Clutch WPA / Season** | **`0.368`** | `0.352` | `0.242` | `0.361` | NN / Hybrid |
| **Chain-Moving: 1st Downs / 100 Routes** | `0.282` | `0.306` | **`0.327`** | `0.322` | **XGBoost** (+0.045 over NN on rate!) |
| **Target-Earning Power: TPRR (%)** | `0.259` | `0.296` | **`0.342`** | `0.300` | **XGBoost** (+0.083 over NN on rate!) |
| **4th-Quarter TDs / Season** | **`0.314`** | `0.248` | `0.290` | `0.303` | NN / Hybrid |
| **Rookie TDs / Game (Yr 1)** | **`0.210`** | `0.114` | `0.060` | `0.160` | NN (sparse binary TD rate) |
| **Mean Across All 11 Targets** | **`0.399`** (`ρ=0.422`, MAE `6.43`) | `0.369` (`ρ=0.364`, MAE `7.22`) | `0.339` (`ρ=0.367`, MAE `6.65`) | **`0.397`** (`ρ=0.408`, MAE `6.60`) | Complementary strengths |

**Key Multi-Model Diagnostic:** Notice *where* XGBoost shines: on pure efficiency/opportunity-earning rate metrics (`TPRR%` `r = 0.342` vs. NN `0.259`; `1st Downs / 100 Routes` `r = 0.327` vs. NN `0.282`), native `NaN` routing captures non-linear drill-skipping thresholds that continuous median-imputed models blur. Blending XGBoost (`20%`) with NN (`45%`) and Bayesian (`35%`) lifts `TPRR%` by `+0.041`, lifts `1st Downs / 100 Routes` by `+0.040`, and produces the single strongest overall predictor on `Target EPA+ / Season` (`r = 0.573`).

### 9.3 Live 4-Tier Modular Feature Ablation (Hybrid Stack, 5-Fold OOF `r`)

| Target Dimension | Tier 1 (`58` feats: Phys+Move) | Tier 2 (`63`: +Bio/Conf) | **Tier 3 (`67`: Full BDB)** | Tier 4 (`75`: +Public CFB) | Tier 4 Spearman $\rho$ | Tier 4 `p`-val | $\Delta$ Lift (T4 − T1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Value Creation: Target EPA+ / Season** | `0.346` | `0.461` | **`0.573`** | `0.556` | `0.564` | `<0.0001` | `+0.210` |
| **Money Downs: 3rd/4th Conv / Season** | `0.403` | `0.465` | **`0.559`** | `0.551` | `0.579` | `<0.0001` | `+0.148` |
| **Offensive Gravity: Decoy EPA / 100** | `0.385` | `0.470` | **`0.529`** | `0.513` | `0.522` | `<0.0001` | `+0.128` |
| **Q4 Explosive Plays / Season** | `0.291` | `0.377` | **`0.461`** | `0.439` | `0.452` | `<0.0001` | `+0.148` |
| **Q4 Clutch Yards / Season** | `0.270` | `0.379` | `0.432` | **`0.433`** | `0.421` | `<0.0001` | `+0.163` |
| **Rookie Yards / Game (Yr 1)** | `0.221` | `0.262` | **`0.369`** | `0.353` | `0.372` | `<0.0001` | `+0.132` |
| **Q4 Clutch WPA / Season** | `0.214` | `0.316` | **`0.361`** | `0.355` | `0.352` | `<0.0001` | `+0.141` |
| **Chain-Moving: 1st Downs / 100 Routes** | `0.278` | `0.270` | **`0.322`** | `0.299` | `0.302` | `0.0002` | `+0.021` |
| **4th-Quarter TDs / Season** | `0.129` | `0.224` | `0.303` | **`0.316`** | `0.334` | `0.0001` | `+0.187` |
| **Target-Earning Power: TPRR (%)** | `0.260` | `0.265` | **`0.300`** | `0.294` | `0.275` | `0.0003` | `+0.034` |
| **Rookie TDs / Game (Yr 1)** | `0.039` | `0.032` | **`0.160`** | `0.154` | `0.208` | `0.0624` | `+0.115` |

**Bias-Variance Insight (Tier 3 vs. Tier 4):** Adding built-in Bio/Conference (`Tier 1 → Tier 2`) and NGS Age-Adjusted Production (`Tier 2 → Tier 3`) drives massive monotonic out-of-sample gains (`Target EPA+`: `0.346 → 0.461 → 0.573`). Adding 8 external college career stats on top of Tier 3 (`Tier 3 → Tier 4`, pushing `p` from `67` to `75` on `N = 118` training players) yields slight gains on `4th-Quarter TDs` (`0.303 → 0.316`) and `Q4 Clutch Yards` (`0.432 → 0.433`) but slightly reduces mean 11-target `r` (`0.397 → 0.387`) due to collinearity with `ngs_college_production_score`. Consequently, **Tier 3 (100% BDB built-in, zero external data)** is selected as our canonical production benchmark.

### 9.4 Top Perturbation Feature Importances (Tier 3, `±0.5 SD` Effect)
- **Rookie Yards / Game (Yr 1):** `age_adj_production` (`+2.085 yds/g`), `ngs_college_production_score` (`+1.590`), `drill_gauntlet_max_a` (`+1.097`), `tr40_max_tang_a` (`+0.801`), `route_to_40_speed_ratio` (`+0.799`), `trroute_max_centrip` (`+0.682`), `is_young_prospect` (`+0.644`).
- **Target EPA+ / Season:** `age_adj_production` (`+3.293`), `ngs_college_production_score` (`+3.002`), `ngs_final_score` (`+2.353`), `trroute_max_centrip` (`+1.432`), `tr40_max_tang_a` (`+1.165`), `drill_gauntlet_max_a` (`+1.164`), `drill_dagger_r_max_a` (`+1.012`).

---

## 10. Downstream Decision Engines

### 10.1 Situational Single-Game & Q4 Clutch Simulator (`project_player_game`)
Converts end-of-Combine season/game rates into situational single-game forecasts conditioned on expected routes run $R$ (`ref_routes = 16.5`, $\text{opp} = R / 16.5$) and game script (`Standard Full Game`, `4th Quarter / OT Only`, or `Clutch Q4 One-Score / 2-Min Drill`):
- Incorporates each player's Q4 vs. Q1–Q3 Yards-per-Route step-up (`delta_ypr`) via bounded multiplier $\text{clip}(1.0 + \Delta_{\text{ypr}} / 1.75,\; 0.75,\; 1.55)$.
- Converts projected touchdown rate $\lambda_{\text{TD}}$ and explosive-play rate $\lambda_{\text{exp}}$ into exact **Poisson event probabilities**:
  $$P(\ge 1\text{ TD}) = 1 - e^{-\lambda_{\text{TD}}}, \qquad P(\ge 1\text{ 15+ yd play}) = 1 - e^{-\lambda_{\text{exp}}}$$

### 10.2 Hybrid Nearest-Neighbor Comp & KNN Imputation Engine (`find_nearest_neighbor_comps`)
Powers the interactive "What-If" Prospect Lab without collapsing when users adjust only a subset of sliders:
1. **Importance-Weighted, Missingness-Penalized Trait Distance ($d_{\text{trait}}$):** Weights each queried slider feature by its normalized multi-task NN perturbation importance $w_c \in [0.5, 2.0]$ and assigns penalty $\lambda_{\text{miss}} = 0.95$ whenever a candidate player skipped that drill:
   $$d_{\text{trait}}(x, c) = \sqrt{\frac{\sum_j w_j \cdot \mathbb{I}[\text{finite}(z_{c,j})](z_{x,j} - z_{c,j})^2 + \mathbb{I}[\text{NaN}(z_{c,j})]\lambda_{\text{miss}}}{\sum_j w_j}}$$
2. **Top-8 Gaussian Kernel KNN Imputation:** Imputes un-slid background sub-drills using similarity-weighted neighbors $k_i \propto \exp(-0.8\, d_{\text{trait},i}^2)$ so custom prospects have physically coherent 67-D vectors.
3. **Multi-Task Functional Role Distance ($d_{\text{latent}}$):** Computes Euclidean Z-distance across the 11-D ensemble predicted impact vector.
4. **70/30 Hybrid Comp Score:** Blends $d_{\text{hybrid}} = 0.70\,d_{\text{trait}} + 0.30\,d_{\text{latent}}$ and maps to intuitive $0\text{–}100\%$ scouting similarity via $100 \cdot \exp(-0.38\,d_{\text{hybrid}}^2)$.

---

## 11. Shorts-to-Pads Biomechanics, Residual VODE & Cross-Position Generalization

### 11.1 Route-Adjusted Per-Play Pad Kinematics (`build_shorts_to_pads.py`)
Processing all `22,654,290` rows of `game_tracking` (`3,998,673` WR/TE frames across `52,860` routes) in DuckDB computes identical 10 Hz physics equations ($a_{\text{tang}}$, $a_{\text{centrip}} = s \cdot \omega$, capped `< 25 yd/s²` to reject tracking glitches).
- **Eliminating Sample-Size & Route-Mix Confounding:** Internal auditing proved raw pooled `P95`/`P99` cut-force correlates with playing time (`Corr(log(n_routes), P95_centrip) = +0.405`) and route assignment (`IN` = `6.39 yd/s²` vs. `GO` = `4.52 yd/s²`). To remove both confounds simultaneously, `build_shorts_to_pads.py` computes each individual route play's peak `(s_mph, a, centrip)`, subtracts the league-wide mean for that exact `route_ran`, and averages across plays (`gt_route_adj_centrip_mean`, `gt_route_adj_a_mean`, `gt_route_adj_s_mph_mean`)—an estimator whose expectation is mathematically invariant to `n_routes` and route mix.
- **OLS Partial Correlation Controls (`_partial_corr_pval`):** Computes exact OLS residuals of both $X$ (`PSTI`) and $Y$ (live pad metric) against control matrix $C = [1,\; \log(1 + n_{\text{routes}}),\; \text{pct\_sharp\_break},\; \text{pct\_vertical}]$ via `np.linalg.lstsq`, proving Combine `PSTI → Live Peak Cut-Force P99` remains significant even under full playing-time + route-mix controls (`partial r = +0.205, p = 0.0358`, vs. 40-yd dash `r = +0.008`).

### 11.2 Artifact-Free Residualized Value Over Draft Expectation (`VODE`)
To avoid shared-variable correlation inflation (which occurs if you subtract `draft_slot_pct` from both predictor and target), `run_draft_mispricing_analysis()` fits OLS of each actual NFL outcome $y$ directly on $\log(\text{effective\_pick})$ (UDFAs coded at `265.0`):
$$\text{VODE}_i = y_i - \left(\hat{\alpha} + \hat{\beta}\log(\text{effective\_pick}_i)\right)$$
Correlating strictly pre-draft predictors against $\text{VODE}_i$ tests exclusively what NFL General Managers **failed to price into draft order** (`Pure 10 Hz PSTI`: Composite `r = +0.262, ρ = +0.256, p = 0.0013` vs. `40-Yd Stopwatch r = +0.112, p = 0.203` and `Full End-of-Combine Model r = +0.079`).

### 11.3 Whole-Dataset Cross-Position Generalizability (`N = 500`)
`run_cross_position_generalizability()` applies identical within-`(draft_year, nfl_position)` standardization + Empirical Bayes shrinkage (`eb_shrink_k = 0.75`) across all `7` role-defined cohorts (`WR` 106, `TE` 42, `CB` 60, `Interior DL DT/NT` 52, `OL G/T/C` 121, `EDGE DE/OLB` 61 with ≥30 rush snaps, `Safeties SS/FS` 53), testing universal positional-drill kinematics (`CB`/`S`), `RUN_THE_HOOP` + `PASS_RUSH_DRILL` (`DT`/`EDGE`), and `PASS_PRO_MIRROR` + `FIVE_YARD_WAVE` (`OL`) against within-class/pos z-scored 40-yd dash times and post-hoc Residual `VODE`.

---

## 12. Validation Rigor, Statistical Inference & Known Limitations

### 12.1 Dual Validation Protocols & Exact Inference
1. **Player-Level 5-Fold Cross-Validation (`train_and_evaluate_feature_set`):** Shuffles unique `nfl_id`s with deterministic `seed = 42` into 5 equal folds (`~118` train / `~30` held-out validation). Every median, scaler, relevance weight, hierarchical prior, ARD precision, neural weight, and tree split is learned strictly inside each training fold.
2. **Strict Leave-One-Draft-Class-Out (LODCO) & Blind Forward 2025 (`run_temporal_and_position_validation`):** Holds out an entire draft class (`2023`, `2024`, or `2025`) at a time, eliminating cross-year macro leakage. Under **Blind Forward 2025** (`2023 + 2024 → unseen 2025 rookies`), Tier 3 Hybrid achieves `r = +0.449` (Money Downs), `+0.424` (Target EPA+), `+0.423` (1st Downs/100 Rts), `+0.410` (Gravity), and `+0.370` (Rookie Yards/G), with controlled within-WR 10 Hz lift up to **`+0.140 Δr`** (`1st Downs/100 Rts`) and **`+0.070 Δr`** (`Rookie Yards/G`).
3. **Exact Pure-NumPy Student-$t$ Significance (`pearson_r_pval`):** Computes $t = |r|\sqrt{(n-2)/(1-r^2)}$ and numerically integrates the exact Student-$t$ PDF over a 501-point grid via `np.trapezoid` (NumPy 2.x compatible) using `math.lgamma` for two-sided $p$-values without requiring SciPy.

### 12.2 Summary of the 8-Point Adversarial Judge Robustness Audit

| # | Adversarial Stress Test | `N` | 10 Hz `r` | Spearman $\rho$ | `p`-val | 40-Yd `r` | Status |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :--- |
| 1 | Full WR Baseline (Yr-1 Rookie Yds/G) | `106` | `+0.304` | `+0.206` | `0.0016` | `-0.007` | ✅ PASS |
| 2 | Apples-to-Apples (`40-Yd` Runners Only) | `96` | `+0.241` | `+0.200` | `0.0182` | `-0.007` | ✅ PASS |
| 3 | Outlier Check: Drop Puka Nacua | `105` | `+0.232` | `+0.184` | `0.0173` | `-0.007` | ✅ PASS |
| 4 | Outlier Check: Drop Top-3 Yds/G WRs (VODE) | `103` | `+0.191` | `+0.182` | `0.0537` | `-0.148` | 🟡 BORDERLINE |
| 5 | Zero-Selection 3-Feature Pure Physics (WR Yds/G) | `106` | `+0.270` | `+0.157` | `0.0051` | `-0.007` | ✅ PASS |
| 6 | Zero-Selection 3-Feature Pure Physics (All VODE) | `148` | `+0.213` | `+0.192` | `0.0093` | `+0.112` | ✅ PASS |
| 7 | Team/QB-Adjusted Gravity (Residualized) | `143` | `+0.268` | `+0.282` | `0.0012` | `+0.112` | ✅ PASS |
| 8 | Structural Drift & Missing-Drill Bias Check | `148` | `-0.052` | — | `0.5328` | — | ✅ PASS (`0.00` drift) |

### 12.3 Honest Engineering Limitations & Future Roadmap
1. **Sample Size Across Three Draft Classes (`N = 148`):** Expanding to 6–8 Combine classes as new 10 Hz Combine data accrues will allow nested cross-validation for meta-ensemble weight tuning and position-specific nonlinear models (especially for TEs, currently `N = 42`).
2. **Unmeasured Cognitive & Technical Skills:** 10 Hz tracking measures physical route-break capacity, not defensive coverage recognition or ball-tracking IQ—as illustrated by true false negative **Jaxon Smith-Njigba** (Rd 1 #20, `PSTI = 36.1`).
3. **Multi-Season Horizon Censoring for 2025 Rookies:** 2025 rookies who suffered Year-1 season-ending injuries (e.g., `0` snaps in 2025) are right-censored until 2026 snaps arrive.
4. **Future Architecture Extensions:** Registering additional `FeatureModule` blocks—such as **raw 10 Hz sequence encoders (1-D CNN / functional PCA over drill velocity curves)** or **college tracking / route-participation splits**—plugs directly into `FeatureRegistry` without altering downstream training or validation code.
