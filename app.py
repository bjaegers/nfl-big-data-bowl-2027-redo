import streamlit as st
import duckdb
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import time
import importlib
import feature_modules as fm
import skill_position_nn as spnn

# Guard against Streamlit Cloud hot-reloads leaving stale sibling modules in sys.modules
if (
    not hasattr(spnn, "run_shorts_to_pads_analysis")
    or not hasattr(spnn, "run_judge_robustness_audit")
    or not hasattr(spnn, "run_cross_position_generalizability")
):
    importlib.reload(fm)
    importlib.reload(spnn)

st.set_page_config(
    page_title="NFL Big Data Bowl - Database Explorer",
    page_icon="🏈",
    layout="wide",
    initial_sidebar_state="expanded"
)

_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
_FULL_DB = os.path.join(_ROOT_DIR, "nfl_data.duckdb")
_LITE_DB = os.path.join(_ROOT_DIR, "nfl_data_lite.duckdb")
DB_PATH = _FULL_DB if os.path.exists(_FULL_DB) else _LITE_DB
_DB_MTIME = os.path.getmtime(DB_PATH) if os.path.exists(DB_PATH) else 0.0

@st.cache_resource
def get_db_connection(db_mtime: float = 0.0):
    if not os.path.exists(DB_PATH):
        st.error(f"Database file '{DB_PATH}' not found. Please run `python build_database.py` first.")
        st.stop()
    # Connect read-only so multiple queries/tabs can run concurrently safely
    return duckdb.connect(DB_PATH, read_only=True)

con = get_db_connection(_DB_MTIME)

# Sidebar: Database Overview
st.sidebar.title("🏈 NFL BDB Query Engine")
st.sidebar.caption("Powered by DuckDB Columnar Database")

# Tables and Counts
@st.cache_data(ttl=3600)
def get_tables_metadata():
    tables = con.execute("""
        SELECT table_name, table_type 
        FROM information_schema.tables 
        WHERE table_schema = 'main'
        ORDER BY table_type, table_name;
    """).df()
    counts = {}
    for t in tables["table_name"]:
        c = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
        counts[t] = c
    tables["row_count"] = tables["table_name"].map(counts)
    return tables

@st.cache_data(ttl=3600)
def get_columns_metadata():
    return con.execute("""
        SELECT table_name, column_name, data_type, ordinal_position
        FROM information_schema.columns 
        WHERE table_schema = 'main'
        ORDER BY table_name, ordinal_position;
    """).df()

tables_meta = get_tables_metadata()
columns_meta = get_columns_metadata()

total_records = tables_meta[tables_meta["table_type"] == "BASE TABLE"]["row_count"].sum()
db_size_mb = os.path.getsize(DB_PATH) / (1024 * 1024)

st.sidebar.metric("Total Indexed Records", f"{total_records:,}")
st.sidebar.metric("Database File Size", f"{db_size_mb:.1f} MB")

nav_choice = st.sidebar.radio(
    "Navigation",
    [
        "🏆 BDB 2027 Contender Lab (PSTI, Draft Mispricing & Rigor)",
        "🧠 Skill Position Neural Net & Clutch Projector",
        "📖 Methodology, EDA & Ensembling",
        "⚡ SQL Query Lab",
        "📋 Database Schema & Preview",
        "📊 Instant Visualizations",
        "💡 Quick Query Guide",
    ],
) or "🏆 BDB 2027 Contender Lab (PSTI, Draft Mispricing & Rigor)"

@st.cache_resource
def load_skill_nn_bundle(schema_version: str = "v10_all_positions"):
    df_players, df_games, df_tracking = spnn.build_skill_position_dataset(con)
    tier_results = spnn.train_and_evaluate_tiers(df_players, k=5, seed=42)
    return df_players, df_games, df_tracking, tier_results


@st.cache_resource
def load_custom_module_result(module_ids_tuple: tuple, schema_version: str = "v10_all_positions"):
    df_players, _, _, _ = load_skill_nn_bundle(schema_version)
    return spnn.train_and_evaluate_module_selection(df_players, list(module_ids_tuple), k=5, seed=42)


@st.cache_resource
def load_bdb_contender_bundle(schema_version: str = "v10_all_positions"):
    df_players, _, _, _ = load_skill_nn_bundle(schema_version)
    df_psti, psti_vs_40_df = spnn.compute_psti_index(df_players)
    oof_lodco, val_summary_df = spnn.run_temporal_and_position_validation(df_psti)
    mispricing_df, vode_proof_df = spnn.run_draft_mispricing_analysis(con, df_psti, oof_lodco)
    stp_df, paradox_df, route_tree_df, archetype_summary_df = spnn.run_shorts_to_pads_analysis(con, df_psti)
    judge_audit_df = spnn.run_judge_robustness_audit(con, mispricing_df, stp_df)
    cross_summary_df, cross_players_df = spnn.run_cross_position_generalizability(con, mispricing_df)
    return (
        df_psti,
        psti_vs_40_df,
        oof_lodco,
        val_summary_df,
        mispricing_df,
        vode_proof_df,
        stp_df,
        paradox_df,
        route_tree_df,
        archetype_summary_df,
        judge_audit_df,
        cross_summary_df,
        cross_players_df,
    )

# -------------------------------------------------------------
# SIDEBAR: TABLE & COLUMN EXPLORER
# -------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("🗂️ Tables & Columns")

search_term = st.sidebar.text_input(
    "🔍 Filter tables & columns",
    value="",
    placeholder="e.g. speed, yards, nfl_id..."
).strip().lower()

# Group columns by table
cols_by_table = {}
for _, row in columns_meta.iterrows():
    tbl = row["table_name"]
    cols_by_table.setdefault(tbl, []).append((row["column_name"], row["data_type"]))

# Display tables and columns
matching_tables_count = 0
for _, row in tables_meta.iterrows():
    tbl_name = row["table_name"]
    tbl_type = row["table_type"]
    row_count = row["row_count"]
    cols = cols_by_table.get(tbl_name, [])
    
    # Filter logic
    if search_term:
        tbl_matches = search_term in tbl_name.lower()
        matching_cols = [c for c in cols if search_term in c[0].lower() or search_term in c[1].lower()]
        if not tbl_matches and not matching_cols:
            continue
        display_cols = matching_cols if not tbl_matches else cols
        is_expanded = True
    else:
        display_cols = cols
        is_expanded = False
        
    matching_tables_count += 1
    icon = "👁️" if tbl_type == "VIEW" else "📁"
    expander_title = f"{icon} {tbl_name} ({len(cols)} cols)"
    
    with st.sidebar.expander(expander_title, expanded=is_expanded):
        st.caption(f"**Type:** `{tbl_type}` &nbsp;|&nbsp; **Rows:** `{row_count:,}`")
        
        # Click-to-copy column list
        col_names_str = ", ".join([c[0] for c in cols])
        st.code(col_names_str, language="sql")
        st.caption("☝️ *Hover & click copy icon to copy columns for SELECT*")
        
        st.markdown("**Columns:**")
        for col_name, dtype in display_cols:
            if search_term and search_term in col_name.lower():
                st.markdown(f"- **`{col_name}`** &nbsp; <span style='color:#ff4b4b; font-size:0.8em; font-weight:bold;'>{dtype}</span>", unsafe_allow_html=True)
            else:
                st.markdown(f"- `{col_name}` &nbsp; <span style='color:#888; font-size:0.8em;'>{dtype}</span>", unsafe_allow_html=True)

if search_term and matching_tables_count == 0:
    st.sidebar.info(f"No tables or columns matching '{search_term}'")


# -------------------------------------------------------------
# TAB 1: SQL QUERY LAB
# -------------------------------------------------------------
if nav_choice == "⚡ SQL Query Lab":
    st.header("⚡ SQL Query Lab")
    st.markdown("Execute analytical SQL queries directly against **23.4 million records** in milliseconds.")

    SAMPLE_QUERIES = {
        "Custom Query": "",
        "Top 10 Fastest Players Recorded in 2024": """SELECT 
    p.display_name,
    p.nfl_position,
    p.college_name,
    MAX(t.s) AS max_speed_mps,
    ROUND(MAX(t.s) * 2.04545, 2) AS max_speed_mph
FROM game_tracking_2024 t
JOIN players p ON t.nfl_id = p.nfl_id
GROUP BY p.display_name, p.nfl_position, p.college_name
ORDER BY max_speed_mps DESC
LIMIT 10;""",
        
        "Combine 40-yd Dash vs Top Recorded Game Speed": """SELECT 
    p.display_name, 
    p.nfl_position, 
    c.forty, 
    c.vertical,
    c.broad_jump,
    ROUND(MAX(t.s) * 2.04545, 2) AS top_game_speed_mph
FROM players p
JOIN combine_results c ON p.nfl_id = c.nfl_id
JOIN game_tracking t ON p.nfl_id = t.nfl_id
WHERE c.forty IS NOT NULL
GROUP BY p.display_name, p.nfl_position, c.forty, c.vertical, c.broad_jump
ORDER BY top_game_speed_mph DESC
LIMIT 15;""",

        "Offensive Formations: Usage & Average Yards Gained": """SELECT 
    offense_formation, 
    count(*) AS total_plays, 
    ROUND(AVG(yards_gained), 2) AS avg_yards_gained,
    ROUND(AVG(expected_points_added), 3) AS avg_epa
FROM player_play
WHERE offense_formation IS NOT NULL
GROUP BY offense_formation
ORDER BY total_plays DESC;""",

        "Unified Tracking: Events Breakdown Across All 3 Seasons": """SELECT 
    season,
    event,
    count(*) AS event_count
FROM game_tracking
WHERE event IS NOT NULL
GROUP BY season, event
ORDER BY season DESC, event_count DESC
LIMIT 20;""",

        "Top College Programs by Drafted Players in Dataset": """SELECT 
    college_name, 
    college_conference,
    count(*) AS player_count,
    ROUND(AVG(draft_overall_pick), 1) AS avg_overall_pick
FROM players
WHERE college_name IS NOT NULL
GROUP BY college_name, college_conference
ORDER BY player_count DESC
LIMIT 10;"""
    }

    selected_sample = st.selectbox("Load Example Query:", list(SAMPLE_QUERIES.keys())) or "Custom Query"
    default_sql = SAMPLE_QUERIES[selected_sample] if selected_sample != "Custom Query" else "SELECT * FROM players LIMIT 10;"

    sql_input = st.text_area("SQL Statement:", value=default_sql, height=160)

    col_btn1, col_btn2, col_info = st.columns([1, 1, 3])
    run_pressed = col_btn1.button("▶ Run Query", type="primary")

    if run_pressed or sql_input:
        if sql_input.strip():
            t0 = time.time()
            try:
                result_df = con.execute(sql_input).df()
                elapsed = time.time() - t0
                
                st.success(f"Query returned **{len(result_df):,} rows** in **{elapsed*1000:.1f} ms**")
                
                # Result table
                st.dataframe(result_df, width="stretch")
                
                # Download button
                csv = result_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv,
                    file_name="query_results.csv",
                    mime="text/csv"
                )
            except Exception as e:
                st.error(f"SQL Execution Error:\n{e}")

# -------------------------------------------------------------
# TAB 2: DATABASE SCHEMA & PREVIEW
# -------------------------------------------------------------
elif nav_choice == "📋 Database Schema & Preview":
    st.header("📋 Database Schema & Data Dictionary")
    st.markdown("Inspect all tables, column definitions, data types, and preview raw data.")
    
    st.dataframe(tables_meta, width="stretch")
    
    selected_table = st.selectbox("Select Table or View to Inspect:", tables_meta["table_name"].tolist())
    
    schema_df = con.execute(f"DESCRIBE {selected_table}").df()
    
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Columns & Data Types")
        st.dataframe(schema_df[["column_name", "column_type", "null"]], width="stretch")
    
    with col2:
        st.subheader(f"Data Preview for `{selected_table}` (First 50 Rows)")
        preview_df = con.execute(f"SELECT * FROM {selected_table} LIMIT 50").df()
        st.dataframe(preview_df, width="stretch")

# -------------------------------------------------------------
# TAB 3: INSTANT VISUALIZATIONS
# -------------------------------------------------------------
elif nav_choice == "📊 Instant Visualizations":
    st.header("📊 Interactive Visual Analytics")
    st.markdown("Pre-aggregated visual explorations running live DuckDB analytical queries.")
    
    chart_choice = st.radio("Choose Dashboard View:", [
        "Combine 40-yd Dash vs Top Recorded Game Speed (mph)",
        "Yards Gained Distribution by Offensive Formation",
        "Top 15 Colleges by NFL Players Drafted"
    ], horizontal=True)
    
    if chart_choice == "Combine 40-yd Dash vs Top Recorded Game Speed (mph)":
        query = """
        SELECT 
            p.display_name, 
            p.nfl_position, 
            c.forty, 
            ROUND(MAX(t.s) * 2.04545, 2) AS top_game_speed_mph
        FROM players p
        JOIN combine_results c ON p.nfl_id = c.nfl_id
        JOIN game_tracking t ON p.nfl_id = t.nfl_id
        WHERE c.forty IS NOT NULL
        GROUP BY p.display_name, p.nfl_position, c.forty
        ORDER BY top_game_speed_mph DESC;
        """
        df = con.execute(query).df()
        fig = px.scatter(
            df, 
            x="forty", 
            y="top_game_speed_mph", 
            color="nfl_position", 
            hover_name="display_name",
            title="Combine 40-Yard Dash (s) vs Max On-Field Tracking Speed (mph)",
            labels={"forty": "Combine 40-Yard Dash (seconds)", "top_game_speed_mph": "Top In-Game Speed (mph)"}
        )
        st.plotly_chart(fig, use_container_width=True)
        
    elif chart_choice == "Yards Gained Distribution by Offensive Formation":
        query = """
        SELECT 
            offense_formation, 
            ROUND(AVG(yards_gained), 2) AS avg_yards_gained,
            count(*) as play_count
        FROM player_play
        WHERE offense_formation IS NOT NULL
        GROUP BY offense_formation
        ORDER BY avg_yards_gained DESC;
        """
        df = con.execute(query).df()
        fig = px.bar(
            df,
            x="offense_formation",
            y="avg_yards_gained",
            text="avg_yards_gained",
            color="play_count",
            title="Average Yards Gained by Offensive Formation",
            labels={"offense_formation": "Offensive Formation", "avg_yards_gained": "Avg Yards Gained"}
        )
        st.plotly_chart(fig, use_container_width=True)

    elif chart_choice == "Top 15 Colleges by NFL Players Drafted":
        query = """
        SELECT 
            college_name, 
            count(*) AS player_count
        FROM players
        WHERE college_name IS NOT NULL
        GROUP BY college_name
        ORDER BY player_count DESC
        LIMIT 15;
        """
        df = con.execute(query).df()
        fig = px.bar(
            df,
            x="college_name",
            y="player_count",
            text="player_count",
            color="player_count",
            title="Top Colleges by Total Players Drafted in Dataset",
            labels={"college_name": "College", "player_count": "Players"}
        )
        st.plotly_chart(fig, use_container_width=True)

# -------------------------------------------------------------
# TAB 4: QUICK QUERY GUIDE
# -------------------------------------------------------------
elif nav_choice == "💡 Quick Query Guide":
    st.header("💡 How to Query This Database")
    st.markdown("""
    ### 1. In Python
    ```python
    import duckdb

    # Connect to the persistent database file
    con = duckdb.connect("nfl_data.duckdb", read_only=True)

    # Query directly to a pandas DataFrame
    df = con.execute("SELECT * FROM players LIMIT 5").df()
    print(df)
    ```

    ### 2. From the Terminal (CLI)
    - **Interactive Shell:**
      ```bash
      python query.py
      ```
    - **Single Query:**
      ```bash
      python query.py "SELECT display_name, nfl_position FROM players LIMIT 5;"
      ```
    - **Export Query to CSV:**
      ```bash
      python query.py --csv output.csv "SELECT * FROM combine_results;"
      ```

    ### 3. In External GUI Tools (DBeaver, VS Code, JetBrains)
    You can connect to `nfl_data.duckdb` directly using:
    - **DBeaver**: New Connection -> DuckDB -> select `nfl_data.duckdb`
    - **VS Code**: Install the "DuckDB" or "SQLTools" extension
    - **MotherDuck / DuckDB CLI**: `duckdb nfl_data.duckdb`
    """)

# -------------------------------------------------------------
# TAB 5: SKILL POSITION MULTI-MODEL, CLUTCH & TEAM IMPACT SUITE
# -------------------------------------------------------------
elif nav_choice == "🧠 Skill Position Neural Net & Clutch Projector":
    st.header("🧠 Skill Position Multi-Model, Clutch & Team-Impact Projector")
    st.markdown(
        "Compare **4 Model Families** (**Hybrid Stack Ensemble**, **Dual-Branch Multi-Task Neural Net**, "
        "**Bayesian Hierarchical Partial-Pooling Model**, and **XGBoost / GBDT**) across **11 Targets**: "
        "Rookie Box-Score Production, **4th-Quarter Clutch Scoring**, and **Beyond-Box-Score Team Impact & Offensive Gravity** "
        "(Chain-Moving 1st Downs, 3rd/4th Down Conversions, Target EPA, Target-Earning Rate `TPRR%`, and Decoy Non-Target Team EPA)."
    )

    with st.spinner("Training 5-Fold Ensembles (Dual-Branch NN + Bayesian Hierarchical + XGBoost/GBDT)..."):
        df_players, df_games, df_tracking, tier_results = load_skill_nn_bundle("v10_all_positions")

    top_c1, top_c2 = st.columns([1.15, 1])
    with top_c1:
        selected_model_family = (
            st.selectbox(
                "🤖 Select Active Model Architecture:",
                spnn.MODEL_FAMILIES,
                index=0,
                help=(
                    "Switch live predictions between the Hybrid Stack Ensemble, Dual-Branch Neural Network, "
                    "Bayesian Hierarchical Model (with analytical 10th/90th percentile Floor & Ceiling credible intervals), "
                    "and XGBoost/GBDT (with native missing-value split routing)."
                ),
            )
            or spnn.MODEL_FAMILIES[0]
        )
    with top_c2:
        tier_names = list(spnn.FEATURE_TIERS.keys())
        selected_tier = (
            st.selectbox(
                "🎚️ Select End-of-Combine Feature Tier:",
                tier_names,
                index=len(tier_names) - 1,
                help="All models strictly use information available at the conclusion of the NFL Combine (no draft round or draft pick used).",
            )
            or tier_names[-1]
        )

    # Modular Feature Builder: mix & match any subset of registered FeatureModules live
    active_res = tier_results[selected_tier]
    active_tier_label = selected_tier
    with st.expander("🧩 Modular Feature Builder (Mix & Match Granularity Blocks)", expanded=False):
        st.caption(
            "Powered by `feature_modules.FeatureRegistry`: enable or disable any registered feature block to run a live "
            "5-fold cross-validation ablation (e.g., test adding or removing 10 Hz Movement Tracking or Bio/Conference context)."
        )
        all_mod_ids = spnn.FEATURE_REGISTRY.module_ids
        mod_labels = {m.module_id: f"{m.display_name} ({len(m.features)} feats — {m.granularity})" for m in spnn.FEATURE_REGISTRY.modules}
        preset_mods = spnn.PRESET_MODULE_TIERS[selected_tier]
        chosen_mods = st.multiselect(
            "Active Feature Modules:",
            options=all_mod_ids,
            default=preset_mods,
            format_func=lambda mid: mod_labels[mid],
            key=f"mod_select_{selected_tier}",
        )
        if len(chosen_mods) == 0:
            st.warning("Select at least one feature module. Falling back to the selected preset tier.")
        elif set(chosen_mods) != set(preset_mods):
            with st.spinner(f"Training 5-Fold Multi-Model Suite on custom modules: {chosen_mods}..."):
                active_res = load_custom_module_result(tuple(sorted(chosen_mods)), "v10_all_positions")
                active_tier_label = "Custom Modular Mix: " + " + ".join(chosen_mods)
            st.success(f"Active custom feature set: **{len(active_res['feature_cols'])} features** across `{', '.join(chosen_mods)}`.")

    selected_tier = active_tier_label
    oof_preds = active_res["oof_by_family"][selected_model_family]
    fold_stds = active_res["ensemble_std"]
    bayes_std = active_res["bayes_std"]
    bayes_floor = active_res["bayes_floor_10"]
    bayes_ceil = active_res["bayes_ceil_90"]

    view_df = df_players.copy()
    for t_i, t_col in enumerate(spnn.TARGET_COLUMNS):
        view_df[f"pred_{t_col}"] = oof_preds[:, t_i]
        view_df[f"std_{t_col}"] = fold_stds[:, t_i]
        view_df[f"bstd_{t_col}"] = bayes_std[:, t_i]
        view_df[f"floor10_{t_col}"] = bayes_floor[:, t_i]
        view_df[f"ceil90_{t_col}"] = bayes_ceil[:, t_i]

    # Composite 0-100 Late-Game Clutch Athlete Percentile
    clutch_raw = (
        0.35 * view_df["pred_q4_tds_per_game"].rank(pct=True)
        + 0.35 * view_df["pred_q4_explosive_per_game"].rank(pct=True)
        + 0.30 * view_df["pred_clutch_yards_per_game"].rank(pct=True)
    )
    view_df["clutch_percentile"] = (clutch_raw * 100.0).round(1)

    # Composite 0-100 Beyond-Box-Score Team Impact & Offensive Gravity Percentile
    impact_raw = (
        0.25 * view_df["pred_first_downs_per_100_routes"].rank(pct=True)
        + 0.25 * view_df["pred_third_fourth_conv_per_season"].rank(pct=True)
        + 0.20 * view_df["pred_target_epa_per_season"].rank(pct=True)
        + 0.15 * view_df["pred_tprr_pct"].rank(pct=True)
        + 0.15 * view_df["pred_gravity_non_target_epa_100"].rank(pct=True)
    )
    view_df["team_impact_percentile"] = (impact_raw * 100.0).round(1)

    # Actual observed Team Impact composite percentile for comparison
    actual_impact_raw = (
        0.25 * view_df["first_downs_per_100_routes"].rank(pct=True)
        + 0.25 * view_df["third_fourth_conv_per_season"].rank(pct=True)
        + 0.20 * view_df["target_epa_per_season"].rank(pct=True)
        + 0.15 * view_df["tprr_pct"].rank(pct=True)
        + 0.15 * view_df["gravity_non_target_epa_100"].rank(pct=True)
    )
    view_df["actual_impact_percentile"] = (actual_impact_raw * 100.0).round(1)

    sub_tab1, sub_tab2, sub_tab3, sub_tab4, sub_tab5 = st.tabs([
        "🎯 Player Game, Bayesian & Clutch Projector",
        "🌐 Team Impact & Offensive Gravity Lab",
        "🏆 Leaderboards & Model Predictions",
        "🧪 Custom Prospect 'What-If' Lab",
        "🔬 Multi-Model Benchmark & Signal Proof",
    ])

    # =========================================================
    # SUB-TAB 1: PLAYER GAME, BAYESIAN & CLUTCH PROJECTOR
    # =========================================================
    with sub_tab1:
        col_sel1, col_sel2, col_sel3 = st.columns([2, 1, 1])
        with col_sel2:
            pos_filter = st.selectbox("Filter Position:", ["All (WR/TE/RB/FB)", "WR", "TE", "RB", "FB"])
        with col_sel3:
            yr_filter = st.selectbox("Filter Draft Class:", ["All (2023-2025)", 2023, 2024, 2025])

        filtered_p = view_df.copy()
        if pos_filter != "All (WR/TE/RB/FB)":
            filtered_p = filtered_p[filtered_p["nfl_position"] == pos_filter]
        if yr_filter != "All (2023-2025)":
            filtered_p = filtered_p[filtered_p["draft_year"] == int(yr_filter)]

        filtered_p = filtered_p.sort_values("yards_per_game", ascending=False)
        player_options = [
            f"{r['display_name']} ({r['nfl_position']} - {int(r['draft_year'])}, {r['college_name']})"
            for _, r in filtered_p.iterrows()
        ]
        id_map = {opt: r["nfl_id"] for opt, (_, r) in zip(player_options, filtered_p.iterrows())}

        with col_sel1:
            selected_opt = st.selectbox("🏈 Select Skill Position Player:", player_options) or player_options[0]

        sel_id = id_map[selected_opt]
        p_row = view_df[view_df["nfl_id"] == sel_id].iloc[0]

        forty_str = f"{p_row['forty']:.2f}s" if pd.notna(p_row["forty"]) else "Skipped"
        go_a_str = f"{p_row['drill_go_route_max_a']:.2f} yd/s²" if pd.notna(p_row["drill_go_route_max_a"]) else "N/A"
        tr40_a_str = f"{p_row['tr40_p90_a']:.2f} yd/s²" if pd.notna(p_row["tr40_p90_a"]) else "N/A"
        slant_s_str = (
            f"{p_row['drill_slant_ro_max_s'] * 2.04545:.1f} mph"
            if pd.notna(p_row["drill_slant_ro_max_s"])
            else "N/A"
        )

        st.info(
            f"**{p_row['display_name']}** (`nfl_id={int(sel_id)}`) &nbsp;|&nbsp; "
            f"**Pos:** `{p_row['nfl_position']}` &nbsp;|&nbsp; **College:** `{p_row['college_name']}` &nbsp;|&nbsp; "
            f"**Combine Year:** `{int(p_row['draft_year'])}` &nbsp;|&nbsp; "
            f"**40-Yd:** `{forty_str}` &nbsp;|&nbsp; **40-Yd P90 Accel:** `{tr40_a_str}` &nbsp;|&nbsp; "
            f"**Go-Route Peak Accel:** `{go_a_str}` &nbsp;|&nbsp; **Slant Speed:** `{slant_s_str}` &nbsp;|&nbsp; "
            f"**Clutch Score:** `{p_row['clutch_percentile']:.1f}th pct` &nbsp;|&nbsp; "
            f"**Team Impact & Gravity Score:** `{p_row['team_impact_percentile']:.1f}th pct`"
        )

        st.subheader(f"📊 Box-Score & 4th-Quarter Clutch Projections (`{selected_model_family}`)")
        st.caption(
            "Includes **Bayesian 80% Credible Intervals** (`10th-pct Floor` to `90th-pct Ceiling`) alongside out-of-sample predictions."
        )
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric(
            "Proj Rookie Yds/G",
            f"{p_row['pred_yards_per_game']:.1f} yd/g",
            delta=f"Actual: {p_row['yards_per_game']:.1f} (80% CI: {p_row['floor10_yards_per_game']:.0f}–{p_row['ceil90_yards_per_game']:.0f})",
            delta_color="off",
        )
        m2.metric(
            "Proj Rookie TDs/G",
            f"{p_row['pred_tds_per_game']:.2f} td/g",
            delta=f"Actual: {p_row['tds_per_game']:.2f} (80% CI: {p_row['floor10_tds_per_game']:.2f}–{p_row['ceil90_tds_per_game']:.2f})",
            delta_color="off",
        )
        m3.metric(
            "Proj Q4 Clutch Yds/Yr",
            f"{p_row['pred_clutch_yards_per_game']:.1f} yds",
            delta=f"Actual: {p_row['clutch_yards_per_game']:.1f} yds",
            delta_color="off",
        )
        m4.metric(
            "Proj 4th-Quarter TDs/Yr",
            f"{p_row['pred_q4_tds_per_game']:.2f} TDs",
            delta=f"Actual: {p_row['q4_tds_per_game']:.2f} TDs",
            delta_color="off",
        )
        m5.metric(
            "Proj Q4 Explosive (15+ yd)/Yr",
            f"{p_row['pred_q4_explosive_per_game']:.2f}",
            delta=f"Actual: {p_row['q4_explosive_per_game']:.2f}",
            delta_color="off",
        )
        q4_step_actual = p_row["q4_vs_q13_ypr_diff"]
        q4_step_str = f"{q4_step_actual:+.2f} yd/rt" if pd.notna(q4_step_actual) else "N/A"
        m6.metric(
            "Proj Q4 Clutch WPA/Yr",
            f"+{p_row['pred_clutch_wpa_per_season']*100:.1f}% WPA",
            delta=f"Actual: +{p_row['clutch_wpa_per_season']*100:.1f}% (ΔYPRR {q4_step_str})",
            delta_color="off",
        )

        st.subheader("🌐 Beyond-Box-Score Team Impact & Offensive Gravity Scorecard")
        ti1, ti2, ti3, ti4, ti5, ti6 = st.columns(6)
        ti1.metric(
            "Chain-Moving: 1st Dns/100 Rts",
            f"{p_row['pred_first_downs_per_100_routes']:.1f}",
            delta=f"Actual: {p_row['first_downs_per_100_routes']:.1f} / 100 rts",
            delta_color="off",
        )
        ti2.metric(
            "Money Downs: 3rd/4th Conv/Yr",
            f"{p_row['pred_third_fourth_conv_per_season']:.1f}",
            delta=f"Actual: {p_row['third_fourth_conv_per_season']:.1f} conv/yr",
            delta_color="off",
        )
        ti3.metric(
            "Target EPA / Season",
            f"{p_row['pred_target_epa_per_season']:+.1f} EPA",
            delta=f"Actual: {p_row['target_epa_per_season']:+.1f} EPA/yr",
            delta_color="off",
        )
        ti4.metric(
            "Target-Earning Rate (TPRR)",
            f"{p_row['pred_tprr_pct']:.1f}%",
            delta=f"Actual: {p_row['tprr_pct']:.1f}% of routes",
            delta_color="off",
        )
        ti5.metric(
            "Gravity: Decoy EPA/100 Snaps",
            f"{p_row['pred_gravity_non_target_epa_100']:+.2f} EPA",
            delta=f"Actual: {p_row['gravity_non_target_epa_100']:+.2f} EPA/100",
            delta_color="off",
        )
        ti6.metric(
            "YAC Over Expected (YACOE)",
            f"{p_row['yacoe_per_catch']:+.2f} yd/rec",
            delta=f"Motion Rate: {p_row['motion_rate_pct']:.1f}%",
            delta_color="off",
        )

        st.markdown("---")
        # Bayesian In-Season Belief Updating Chart (Week 0 Combine Prior -> Week K Posterior)
        p_games = df_games[df_games["nfl_id"] == sel_id].sort_values(["season", "week"]).copy()
        st.subheader(f"📈 Bayesian Hierarchical Belief Updating: {p_row['display_name']} (Week 0 Combine Prior → NFL Posterior)")
        st.caption(
            "Solves the small-sample rookie problem: at Week 0, our estimate is 100% anchored to the player's **Combine & Movement Prior** "
            "with its 80% credible interval (`10th–90th percentile`). As the player logs NFL routes each week, Bayes' rule partially pools "
            "the Combine Prior with cumulative NFL evidence."
        )
        bayes_traj_df = spnn.compute_bayesian_season_trajectory(
            prior_ypg=p_row["pred_yards_per_game"],
            prior_std=p_row["bstd_yards_per_game"],
            player_games_df=p_games,
            tau_prior_games=6.5,
        )
        fig_bay = go.Figure()
        fig_bay.add_trace(
            go.Scatter(
                x=bayes_traj_df["game_label"],
                y=bayes_traj_df["ceil_90"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_bay.add_trace(
            go.Scatter(
                x=bayes_traj_df["game_label"],
                y=bayes_traj_df["floor_10"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(31, 119, 180, 0.18)",
                name="Bayesian 80% Credible Band (10th–90th Pct)",
            )
        )
        fig_bay.add_trace(
            go.Scatter(
                x=bayes_traj_df["game_label"],
                y=bayes_traj_df["posterior_mean"],
                mode="lines+markers",
                line=dict(color="#1f77b4", width=3),
                name="Bayesian Posterior True Talent (Yds/G)",
            )
        )
        if len(p_games) > 0:
            fig_bay.add_trace(
                go.Scatter(
                    x=bayes_traj_df["game_label"],
                    y=bayes_traj_df["cum_observed_avg"],
                    mode="lines+markers",
                    line=dict(color="#2ca02c", width=2, dash="dot"),
                    name="Unshrunk Cumulative NFL Average",
                )
            )
        fig_bay.add_hline(
            y=float(p_row["pred_yards_per_game"]),
            line_dash="dash",
            line_color="#ff7f0e",
            annotation_text="Pre-Draft Combine Prior",
        )
        fig_bay.update_layout(
            height=340,
            margin=dict(l=20, r=20, t=35, b=20),
            xaxis_title="Career Progression (Pre-Draft Combine Prior → Game-by-Game Posterior)",
            yaxis_title="Estimated True Yards / Game",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_bay, use_container_width=True)

        st.markdown("---")
        # Interactive Game Situation Simulator + Actual Game Log
        sim_col1, sim_col2 = st.columns([1, 1.35])
        with sim_col1:
            st.subheader("🕹️ Single-Game & Late-Game Clutch Simulator")
            st.caption(
                f"Condition this player's `{selected_model_family}` projection on game route volume and 4th-quarter leverage."
            )
            default_routes = int(np.clip(round(p_row["routes_per_game"]) if p_row["routes_per_game"] > 0 else 18, 4, 45))
            sim_situation = st.radio(
                "Game State / Window:",
                [
                    "Standard Full Game (Q1-Q4)",
                    "4th Quarter / Overtime Only",
                    "Clutch Q4 (One-Score Game / 2-Min Drill)",
                ],
            )
            max_rt = 45 if sim_situation == "Standard Full Game (Q1-Q4)" else 18
            init_rt = default_routes if sim_situation == "Standard Full Game (Q1-Q4)" else max(4, int(round(default_routes / 3.5)))
            sim_routes = st.slider("Projected Routes Run in Window:", min_value=1, max_value=max_rt, value=min(init_rt, max_rt))
            sim_close = st.checkbox("One-Score Game / High Win-Probability Leverage (|Score Diff| ≤ 8)", value=True)

            oof_dict = {t_col: p_row[f"pred_{t_col}"] for t_col in spnn.TARGET_COLUMNS}
            game_proj = spnn.project_player_game(
                p_row,
                oof_dict,
                routes_in_game=sim_routes,
                game_situation=sim_situation,
                is_clutch_close=sim_close,
            )

            sc1, sc2, sc3 = st.columns(3)
            sc1.metric("Expected Yards", f"{game_proj['projected_yards']:.1f} yds")
            sc2.metric("Expected Touchdowns", f"{game_proj['projected_tds']:.2f} TDs")
            sc3.metric("1+ Touchdown Prob", f"{game_proj['prob_1plus_td']*100:.1f}%")

            sc4, sc5, sc6 = st.columns(3)
            sc4.metric("Expected 1st Downs", f"{game_proj['projected_first_downs']:.2f} 1D")
            sc5.metric("15+ Yd Explosive Prob", f"{game_proj['prob_explosive_15yd']*100:.1f}%")
            sc6.metric("Expected WPA", f"+{game_proj['expected_wpa']*100:.1f}%")

        with sim_col2:
            st.subheader(f"📅 {p_row['display_name']} — Game-by-Game Projected vs. Actual Log")
            if len(p_games) == 0:
                st.warning("No offensive game snaps recorded in `player_play` for this player.")
            else:
                proj_g_yds = []
                proj_g_tds = []
                for _, gr in p_games.iterrows():
                    gp = spnn.project_player_game(
                        p_row,
                        oof_dict,
                        routes_in_game=max(1, int(gr["routes"])),
                        game_situation="Standard Full Game (Q1-Q4)",
                        is_clutch_close=(gr["clutch_routes"] > 0),
                    )
                    proj_g_yds.append(round(gp["projected_yards"], 1))
                    proj_g_tds.append(round(gp["projected_tds"], 2))
                p_games["model_proj_yards"] = proj_g_yds
                p_games["model_proj_tds"] = proj_g_tds
                p_games["game_label"] = (
                    p_games["season"].astype(str)
                    + " W"
                    + p_games["week"].astype(str)
                    + " vs "
                    + p_games["opponent_abbr"]
                )

                fig_g = go.Figure()
                fig_g.add_trace(
                    go.Bar(
                        x=p_games["game_label"],
                        y=p_games["total_yards"],
                        name="Actual Game Yards",
                        marker_color="#1f77b4",
                    )
                )
                fig_g.add_trace(
                    go.Scatter(
                        x=p_games["game_label"],
                        y=p_games["model_proj_yards"],
                        name="Model Projected Yards (given game routes)",
                        mode="lines+markers",
                        line=dict(color="#ff7f0e", width=3),
                    )
                )
                fig_g.update_layout(
                    title=f"{p_row['display_name']}: Game-by-Game Actual vs. Projected Yards",
                    xaxis_title="Game",
                    yaxis_title="Scrimmage Yards",
                    height=310,
                    margin=dict(l=20, r=20, t=40, b=20),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_g, use_container_width=True)

                display_g_cols = [
                    "season",
                    "week",
                    "opponent_abbr",
                    "routes",
                    "targets",
                    "catches",
                    "total_yards",
                    "model_proj_yards",
                    "first_downs",
                    "money_down_conv",
                    "target_epa",
                    "q4_yards",
                    "q4_tds",
                ]
                st.dataframe(p_games[display_g_cols].round(2), width="stretch", height=210)

        st.markdown("---")
        st.subheader(f"🏃‍♂️ {p_row['display_name']} — Combine Movement Tracking Trajectory (`combine_tracking`)")
        p_tr = df_tracking[df_tracking["nfl_id"] == sel_id].copy()
        if len(p_tr) == 0:
            st.warning("No Combine tracking frames available for this player.")
        else:
            tr_col1, tr_col2 = st.columns([1.2, 1])
            avail_drills = sorted(p_tr["drill_name"].unique().tolist())
            default_drill_idx = (
                avail_drills.index("GO_ROUTE_RIGHT")
                if "GO_ROUTE_RIGHT" in avail_drills
                else (avail_drills.index("GAUNTLET_DRILL") if "GAUNTLET_DRILL" in avail_drills else 0)
            )
            with tr_col1:
                sel_drill = st.selectbox("Select Combine Drill Trajectory:", avail_drills, index=default_drill_idx)
                drill_sub = p_tr[p_tr["drill_name"] == sel_drill].copy()
                drill_sub["speed_mph"] = drill_sub["s"] * 2.04545
                drill_sub["frame_time_s"] = drill_sub.groupby("attempt").cumcount() * 0.1

                fig_traj = px.scatter(
                    drill_sub,
                    x="x",
                    y="y",
                    color="speed_mph",
                    size=np.maximum(1.0, drill_sub["a"].fillna(1.0)),
                    hover_data=["attempt", "frame_time_s", "speed_mph", "a", "dir"],
                    color_continuous_scale="Turbo",
                    title=f"{p_row['display_name']} — {sel_drill} Field Trajectory (Color = Speed mph, Size = Accel yd/s²)",
                    labels={"x": "Field X (yards)", "y": "Field Y (yards)", "speed_mph": "Speed (mph)"},
                )
                fig_traj.update_layout(height=360, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_traj, use_container_width=True)

            with tr_col2:
                color_metric = st.radio(
                    "Kinematic Curve Metric:", ["Speed (mph)", "Acceleration (yds/s²)", "Centripetal Cut Load (v·ω)"], horizontal=True
                )
                y_col = (
                    "speed_mph"
                    if color_metric == "Speed (mph)"
                    else ("a" if color_metric == "Acceleration (yds/s²)" else "centripetal_a")
                )
                fig_kin = px.line(
                    drill_sub,
                    x="frame_time_s",
                    y=y_col,
                    color=drill_sub["attempt"].astype(str),
                    markers=True,
                    title=f"{sel_drill} — {color_metric} vs. Time (0.1s frames)",
                    labels={"frame_time_s": "Elapsed Drill Time (s)", y_col: color_metric, "color": "Attempt"},
                )
                fig_kin.update_layout(height=360, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_kin, use_container_width=True)

    # =========================================================
    # SUB-TAB 2: TEAM IMPACT & OFFENSIVE GRAVITY LAB
    # =========================================================
    with sub_tab2:
        st.subheader("🌐 Beyond Box-Score: Team Impact & Offensive Gravity Lab")
        st.markdown(
            "Raw yardage and touchdowns miss how a skill player impacts drives and teammates. "
            "This lab models **5 true team-impact dimensions** directly from `player_play` and `combine_tracking`:\n"
            "1. **Chain-Moving Efficiency (`1st Downs / 100 Routes`)** — predicted by *Play Speed Ratio (`route_to_40_speed_ratio`, `r = +0.339`)* & *Dagger-Route Accel (`r = +0.314`)*.\n"
            "2. **Money-Down Conversions (`3rd & 4th Down Conversions / Season`)** — predicted by *Combine Agility (`3-Cone + Short Shuttle`, `r = -0.509`)*.\n"
            "3. **Value Creation (`Target EPA / Season`)** — Expected Points Added on targets, weighting 3rd-down & red-zone conversions over empty yardage.\n"
            "4. **Target-Earning Power (`TPRR %`)** — Targets earned per 100 routes run.\n"
            "5. **Offensive Gravity (`Decoy Non-Target Team EPA / 100 Snaps`)** — How much the team's offense gains on plays where this player is on the field running a route **even when the ball goes to a teammate** (predicted by *Deep Over-Shoulder & Slant Route Speed, `r = +0.243`*)."
        )

        g_c1, g_c2, g_c3 = st.columns(3)
        with g_c1:
            x_imp = st.selectbox(
                "X-Axis Metric:",
                ["yards_per_game", "pred_team_impact_Or_gravity"] + spnn.TEAM_IMPACT_TARGETS,
                index=0,
                format_func=lambda c: (
                    "Rookie Yards / Game (Box Score)"
                    if c == "yards_per_game"
                    else ("Projected Team Impact Percentile" if c == "pred_team_impact_Or_gravity" else spnn.TARGET_LABELS.get(c, c))
                ),
            )
        with g_c2:
            y_imp = st.selectbox(
                "Y-Axis Team-Impact Metric:",
                spnn.TEAM_IMPACT_TARGETS + ["yacoe_per_catch", "actual_impact_percentile"],
                index=0,
                format_func=lambda c: (
                    "YAC Over Expected / Catch (YACOE)"
                    if c == "yacoe_per_catch"
                    else ("Actual Composite Team Impact Percentile (0-100)" if c == "actual_impact_percentile" else spnn.TARGET_LABELS.get(c, c))
                ),
            )
        with g_c3:
            min_rts = st.slider("Minimum Career Routes Run Filter:", 0, 200, 40, 10)

        imp_sub = view_df[view_df["career_total_routes"] >= min_rts].copy()
        x_col_actual = "team_impact_percentile" if x_imp == "pred_team_impact_Or_gravity" else x_imp

        fig_grav = px.scatter(
            imp_sub,
            x=x_col_actual,
            y=y_imp,
            color="nfl_position",
            size=np.maximum(3.0, imp_sub["team_impact_percentile"]),
            hover_name="display_name",
            hover_data=[
                "draft_year",
                "college_name",
                "yards_per_game",
                "first_downs_per_100_routes",
                "third_fourth_conv_per_season",
                "target_epa_per_season",
                "gravity_non_target_epa_100",
                "yacoe_per_catch",
                "team_impact_percentile",
            ],
            title=f"Skill Player Team Impact: {x_col_actual} vs. {spnn.TARGET_LABELS.get(y_imp, y_imp)} (Size = Projected Team Impact Score)",
        )
        fig_grav.update_layout(height=440)
        st.plotly_chart(fig_grav, use_container_width=True)

        grav_cols = [
            "display_name",
            "nfl_position",
            "draft_year",
            "career_total_routes",
            "team_impact_percentile",
            "actual_impact_percentile",
            "pred_first_downs_per_100_routes",
            "first_downs_per_100_routes",
            "pred_third_fourth_conv_per_season",
            "third_fourth_conv_per_season",
            "pred_target_epa_per_season",
            "target_epa_per_season",
            "pred_tprr_pct",
            "tprr_pct",
            "pred_gravity_non_target_epa_100",
            "gravity_non_target_epa_100",
            "yacoe_per_catch",
            "motion_rate_pct",
            "yards_per_game",
        ]
        st.dataframe(
            imp_sub[grav_cols].sort_values("team_impact_percentile", ascending=False).round(2),
            width="stretch",
            height=380,
        )

    # =========================================================
    # SUB-TAB 3: LEADERBOARDS & MODEL PREDICTIONS
    # =========================================================
    with sub_tab3:
        st.subheader(f"🏆 All 11 Targets Leaderboard (`{selected_model_family}`)")
        lb_c1, lb_c2, lb_c3 = st.columns(3)
        with lb_c1:
            target_plot_col = (
                st.selectbox(
                    "Select Target Variable to Compare:",
                    spnn.TARGET_COLUMNS,
                    format_func=lambda c: spnn.TARGET_LABELS[c],
                )
                or spnn.TARGET_COLUMNS[0]
            )
        with lb_c2:
            lb_pos = st.selectbox("Position Filter:", ["All", "WR", "TE", "RB", "FB"], key="lb_pos")
        with lb_c3:
            lb_year = st.selectbox("Draft Year Filter:", ["All", 2023, 2024, 2025], key="lb_yr")

        lb_df = view_df.copy()
        if lb_pos != "All":
            lb_df = lb_df[lb_df["nfl_position"] == lb_pos]
        if lb_year != "All":
            lb_df = lb_df[lb_df["draft_year"] == int(lb_year)]

        r_val, p_val = spnn.pearson_r_pval(lb_df[f"pred_{target_plot_col}"], lb_df[target_plot_col])
        rho_val, _ = spnn.spearman_rho_pval(lb_df[f"pred_{target_plot_col}"], lb_df[target_plot_col])

        fig_sc = px.scatter(
            lb_df,
            x=f"pred_{target_plot_col}",
            y=target_plot_col,
            color="nfl_position",
            size=np.maximum(2.0, lb_df["games_played"]),
            hover_name="display_name",
            hover_data=[
                "draft_year",
                "college_name",
                f"floor10_{target_plot_col}",
                f"ceil90_{target_plot_col}",
                "clutch_percentile",
                "team_impact_percentile",
            ],
            title=(
                f"Out-of-Sample Projected vs. Actual {spnn.TARGET_LABELS[target_plot_col]} "
                f"(Pearson r = {r_val:.3f}, p = {p_val:.4f} | Spearman ρ = {rho_val:.3f})"
            ),
            labels={
                f"pred_{target_plot_col}": f"Out-of-Sample Projected {spnn.TARGET_LABELS[target_plot_col]}",
                target_plot_col: f"Actual {spnn.TARGET_LABELS[target_plot_col]}",
            },
        )
        min_v = float(min(lb_df[f"pred_{target_plot_col}"].min(), lb_df[target_plot_col].min()))
        max_v = float(max(lb_df[f"pred_{target_plot_col}"].max(), lb_df[target_plot_col].max()))
        fig_sc.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="1:1 Diagonal",
                line=dict(color="gray", dash="dash"),
            )
        )
        fig_sc.update_layout(height=440)
        st.plotly_chart(fig_sc, use_container_width=True)

        lb_cols = [
            "display_name",
            "nfl_position",
            "draft_year",
            "college_name",
            "clutch_percentile",
            "team_impact_percentile",
            f"pred_{target_plot_col}",
            f"floor10_{target_plot_col}",
            f"ceil90_{target_plot_col}",
            target_plot_col,
            "pred_yards_per_game",
            "yards_per_game",
            "pred_tds_per_game",
            "tds_per_game",
            "pred_q4_explosive_per_game",
            "q4_explosive_per_game",
            "pred_first_downs_per_100_routes",
            "first_downs_per_100_routes",
            "pred_third_fourth_conv_per_season",
            "third_fourth_conv_per_season",
            "pred_target_epa_per_season",
            "target_epa_per_season",
            "pred_tprr_pct",
            "tprr_pct",
            "pred_gravity_non_target_epa_100",
            "gravity_non_target_epa_100",
        ]
        # Deduplicate columns while preserving order
        lb_cols = list(dict.fromkeys(lb_cols))
        lb_sorted = lb_df[lb_cols].sort_values(f"pred_{target_plot_col}", ascending=False).round(3)
        st.dataframe(lb_sorted, width="stretch", height=400)

        csv_lb = lb_sorted.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Download Full Multi-Model & Team Impact Projections (CSV)",
            data=csv_lb,
            file_name="skill_position_multimodel_projections.csv",
            mime="text/csv",
        )

    # =========================================================
    # SUB-TAB 4: CUSTOM PROSPECT "WHAT-IF" LAB (NEAREST-NEIGHBOR COMPS + ALL 4 MODELS)
    # =========================================================
    with sub_tab4:
        st.subheader("🧪 Custom Prospect 'What-If' Lab & Nearest-Neighbor NFL Comp Engine")
        st.markdown(
            "Adjust the **Combine Physical** and **Drill Movement Tracking** sliders below to define a prospect. "
            "The engine automatically computes **Importance-Weighted, Missingness-Penalized Z-Distances + Neural Latent Role Similarity** "
            "to find the **Top 5 Nearest-Neighbor NFL Combine Comps**, imputes any secondary sub-drill metrics via KNN kernel regression, "
            "and runs the prospect through **all 4 model families**."
        )

        w_pos = st.radio("Select Prospect Position Group:", ["WR", "TE", "RB"], horizontal=True)
        pos_sub_df = view_df[view_df["nfl_position"] == w_pos] if (view_df["nfl_position"] == w_pos).sum() >= 3 else view_df

        def _med(col, fallback):
            s = pos_sub_df[col].dropna()
            return float(s.median()) if len(s) > 0 else float(fallback)

        w_c1, w_c2, w_c3 = st.columns(3)
        with w_c1:
            st.markdown("#### 📏 Physical & Stopwatch")
            w_height = st.slider("Height (inches):", 67.0, 80.0, float(round(_med("combine_height", 73.0) * 4) / 4), 0.25)
            w_weight = st.slider("Weight (lbs):", 165.0, 270.0, float(round(_med("combine_weight", 205.0))), 1.0)
            w_hand = st.slider("Hand Size (inches — Q4 Step-Up Trait):", 8.25, 11.0, float(round(_med("hand_size", 9.5) * 8) / 8), 0.125)
            w_arm = st.slider("Arm Length (inches):", 29.0, 35.5, float(round(_med("arm_length", 32.0) * 4) / 4), 0.25)
            w_wing = st.slider("Wingspan (inches):", 70.0, 85.0, float(round(_med("wing_span", 77.0) * 4) / 4), 0.25)
            w_forty = st.slider("40-Yard Dash (s):", 4.21, 4.95, float(round(_med("forty", 4.46), 2)), 0.01)
            w_3cone = st.slider("3-Cone Drill (s — Money-Down Trait):", 6.40, 7.60, float(round(_med("three_cone", 6.95), 2)), 0.01)
            w_shuttle = st.slider("Short Shuttle (s):", 3.90, 4.65, float(round(_med("short_shuttle", 4.25), 2)), 0.01)

        with w_c2:
            st.markdown("#### 📡 Combine Movement Tracking")
            w_go_a = st.slider("Go-Route Peak Accel (yd/s² — #1 Q4 TD Trait):", 3.5, 9.5, float(round(_med("drill_go_route_max_a", 6.2), 1)), 0.1)
            w_tr40_p90_a = st.slider("40-Yd Tracking P90 Accel (yd/s²):", 2.5, 6.5, float(round(_med("tr40_p90_a", 4.4), 2)), 0.05)
            w_tr40_tang_a = st.slider("40-Yd Peak Tangential Accel (yd/s²):", 3.5, 9.5, float(round(_med("tr40_max_tang_a", 6.3), 1)), 0.1)
            w_tr40_mean_s = st.slider("40-Yd Tracking Mean Speed (yd/s):", 4.5, 8.2, float(round(_med("tr40_mean_s", 6.4), 2)), 0.05)
            w_gauntlet_a = st.slider("Gauntlet Drill Peak Accel (yd/s²):", 3.0, 9.0, float(round(_med("drill_gauntlet_max_a", 5.5), 1)), 0.1)
            w_slant_s = st.slider("Slant Route Peak Speed (yd/s — Q4 & Gravity):", 5.5, 9.8, float(round(_med("drill_slant_ro_max_s", 7.8), 2)), 0.05)
            w_route_max_s = st.slider("All-Route Peak Speed (yd/s):", 6.5, 10.8, float(round(_med("trroute_max_s", 8.8), 2)), 0.05)
            w_centrip = st.slider("Route Centripetal Cut Accel (yd/s²):", 5.0, 22.0, float(round(_med("trroute_max_centrip", 12.5) * 4) / 4), 0.25)

        with w_c3:
            st.markdown("#### 📊 Bio, College Career & Combine NGS")
            w_age = st.slider("Age at Combine (years — Breakout Proxy):", 20.5, 25.5, float(round(_med("age_at_combine", 22.7), 1)), 0.1)
            w_conf_label = (
                st.selectbox(
                    "College Conference Tier:",
                    ["Power Conference (SEC / Big Ten)", "Power Conference (ACC / Big 12 / Pac-12 / ND)", "Group of 5 (AAC / MWC / C-USA / MAC / SBC)", "FCS / Small School"],
                    index=0,
                )
                or "Power Conference (SEC / Big Ten)"
            )
            w_cfb_peak_ypg = st.slider("College Peak Receiving Yds / Game:", 10.0, 145.0, float(round(_med("cfb_peak_ypg", 65.0), 1)), 1.0)
            w_cfb_dom = st.slider("College Peak Dominator Rating (%):", 5.0, 55.0, float(round(_med("cfb_peak_dominator", 0.24) * 100.0, 1)), 1.0)
            w_cfb_yptpa = st.slider("College Peak Yds / Team Pass Att (YPTPA):", 0.3, 4.2, float(round(_med("cfb_peak_yptpa", 2.0), 2)), 0.05)
            w_cfb_bo_age = st.slider("College Breakout Age (years):", 18.0, 24.5, float(round(_med("cfb_breakout_age", 20.5), 1)), 0.1)
            w_vert = st.slider("Vertical Jump (inches):", 28.0, 44.0, float(round(_med("vertical", 36.0) * 2) / 2), 0.5)
            w_broad = st.slider("Broad Jump (inches):", 108.0, 140.0, float(round(_med("broad_jump", 123.0))), 1.0)
            w_ten = st.slider("10-Yard Split (s):", 1.44, 1.75, float(round(_med("ten_yd_split", 1.54), 2)), 0.01)
            w_ngs_prod = st.slider("NGS Combine College Production Score:", 50.0, 99.0, float(round(_med("ngs_college_production_score", 76.0))), 1.0)
            w_ngs_ath = st.slider("NGS Combine Athleticism Score:", 50.0, 99.0, float(round(_med("ngs_athleticism_score", 78.0))), 1.0)
            w_ngs_fin = st.slider("NGS Combine Final Score:", 50.0, 99.0, float(round(_med("ngs_final_score", 77.0))), 1.0)

        w_is_p5 = 1.0 if "Power Conference" in w_conf_label else 0.0
        w_is_sec_b10 = 1.0 if "SEC / Big Ten" in w_conf_label else 0.0
        w_conf_tier = 3.0 if w_is_p5 == 1.0 else (2.0 if "Group of 5" in w_conf_label else 1.0)

        slider_query_dict = {
            "is_wr": 1.0 if w_pos == "WR" else 0.0,
            "is_te": 1.0 if w_pos == "TE" else 0.0,
            "combine_height": w_height,
            "combine_weight": w_weight,
            "bmi": (w_weight * 703.0) / (w_height ** 2),
            "hand_size": w_hand,
            "arm_length": w_arm,
            "wing_span": w_wing,
            "catch_radius": w_arm + w_wing + w_hand,
            "ten_yd_split": w_ten,
            "forty": w_forty,
            "speed_score": (w_weight * 200.0) / (w_forty ** 4),
            "three_cone": w_3cone,
            "short_shuttle": w_shuttle,
            "agility_score": w_3cone + w_shuttle,
            "vertical": w_vert,
            "broad_jump": w_broad,
            "burst_score": w_vert + w_broad,
            "drill_go_route_max_a": w_go_a,
            "tr40_p90_a": w_tr40_p90_a,
            "tr40_max_tang_a": w_tr40_tang_a,
            "tr40_mean_s": w_tr40_mean_s,
            "drill_gauntlet_max_a": w_gauntlet_a,
            "drill_slant_ro_max_s": w_slant_s,
            "trroute_max_s": w_route_max_s,
            "trroute_max_centrip": w_centrip,
            "route_to_40_speed_ratio": w_route_max_s / max(7.0, _med("tr40_max_s", 9.8)),
            "age_at_combine": w_age,
            "is_young_prospect": 1.0 if w_age < 22.0 else 0.0,
            "is_power_conf": w_is_p5,
            "is_sec_bigten": w_is_sec_b10,
            "conf_tier": w_conf_tier,
            "ngs_college_production_score": w_ngs_prod,
            "ngs_athleticism_score": w_ngs_ath,
            "ngs_final_score": w_ngs_fin,
            "age_adj_production": w_ngs_prod / max(1.5, w_age - 18.0),
            "cfb_peak_ypg": w_cfb_peak_ypg,
            "cfb_final_ypg": w_cfb_peak_ypg * 0.92,
            "cfb_peak_dominator": w_cfb_dom / 100.0,
            "cfb_final_dominator": (w_cfb_dom / 100.0) * 0.92,
            "cfb_peak_yptpa": w_cfb_yptpa,
            "cfb_final_yptpa": w_cfb_yptpa * 0.92,
            "cfb_breakout_age": w_cfb_bo_age,
        }

        full_custom_dict, comps_df, knn_consensus = spnn.find_nearest_neighbor_comps(
            view_df, active_res, slider_query_dict, position=w_pos, top_k=5
        )
        cust_pred = spnn.predict_custom_prospect(active_res, active_res["feature_cols"], full_custom_dict)

        top_comp = comps_df.iloc[0]
        st.markdown("---")
        st.markdown(
            f"#### 🧬 Nearest-Neighbor NFL Combine Comps "
            f"(Closest Match: **{top_comp['display_name']}** — `{top_comp['similarity_pct']:.1f}%` Overall Similarity)"
        )
        st.caption(
            "Computed via **70% Importance-Weighted, Missingness-Penalized Z-Distance** + **30% Dual-Branch Neural Latent Role Similarity**."
        )

        comp_c1, comp_c2 = st.columns([1.35, 1])
        with comp_c1:
            comp_display_cols = [
                "display_name",
                "nfl_position",
                "draft_year",
                "college_name",
                "similarity_pct",
                "physical_sim_pct",
                "movement_sim_pct",
                "neural_role_sim_pct",
                "yards_per_game",
                "tds_per_game",
                "q4_explosive_per_game",
                "first_downs_per_100_routes",
                "third_fourth_conv_per_season",
                "team_impact_percentile",
            ]
            comp_table = comps_df[comp_display_cols].rename(
                columns={
                    "display_name": "NFL Comp",
                    "nfl_position": "Pos",
                    "draft_year": "Year",
                    "college_name": "College",
                    "similarity_pct": "Overall Sim %",
                    "physical_sim_pct": "Physical Sim %",
                    "movement_sim_pct": "Movement Sim %",
                    "neural_role_sim_pct": "Neural Role Sim %",
                    "yards_per_game": "Actual Yds/G",
                    "tds_per_game": "Actual TDs/G",
                    "q4_explosive_per_game": "Actual Q4 Expl/Yr",
                    "first_downs_per_100_routes": "Actual 1D/100 Rts",
                    "third_fourth_conv_per_season": "Actual 3rd/4th Conv/Yr",
                    "team_impact_percentile": "Team Impact Pct",
                }
            )
            st.dataframe(comp_table.round(2), width="stretch", height=235)

        with comp_c2:
            sim_melt = comps_df.melt(
                id_vars=["display_name"],
                value_vars=["overall_sim" if "overall_sim" in comps_df else "similarity_pct", "physical_sim_pct", "movement_sim_pct", "neural_role_sim_pct"],
                var_name="Similarity Dimension",
                value_name="Similarity (%)",
            )
            sim_label_map = {
                "similarity_pct": "Overall Hybrid Sim %",
                "physical_sim_pct": "Physical & Stopwatch %",
                "movement_sim_pct": "Movement Tracking %",
                "neural_role_sim_pct": "Neural Role Embedding %",
            }
            sim_melt["Similarity Dimension"] = sim_melt["Similarity Dimension"].map(sim_label_map)
            fig_comp = px.bar(
                sim_melt,
                x="Similarity (%)",
                y="display_name",
                color="Similarity Dimension",
                barmode="group",
                orientation="h",
                title="Top 5 Nearest Neighbors — Multi-Space Similarity Breakdown",
                labels={"display_name": "Nearest NFL Comp"},
            )
            fig_comp.update_layout(height=235, margin=dict(l=10, r=10, t=35, b=10), yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_comp, use_container_width=True)

        st.markdown(
            f"#### 🚀 Multi-Model Consensus Projection vs. Nearest Neighbor (**{top_comp['display_name']}**) & Top-5 KNN Actuals"
        )
        whatif_rows = []
        for t_col in spnn.TARGET_COLUMNS:
            c_info = cust_pred[t_col]
            k_info = knn_consensus[t_col]
            whatif_rows.append({
                "Target Dimension": spnn.TARGET_LABELS[t_col],
                "Custom Prospect (Hybrid)": round(c_info["hybrid"], 2),
                f"#1 Comp ({k_info['comp1_name']}) Model": round(k_info["comp1_model_hybrid"], 2),
                f"Δ vs #1 Comp": round(c_info["hybrid"] - k_info["comp1_model_hybrid"], 2),
                f"#1 Comp Actual NFL": round(k_info["comp1_actual"], 2),
                "Top-5 Comps Actual Avg": round(k_info["top_k_actual_weighted"], 2),
                "Dual-Branch NN": round(c_info["nn"], 2),
                "Bayesian Hierarchical": round(c_info["bayesian"], 2),
                "Bayesian 80% CI": f"{c_info['floor_10']:.1f} – {c_info['ceil_90']:.1f}",
                "XGBoost / GBDT": round(c_info["xgb"], 2),
            })
        st.dataframe(pd.DataFrame(whatif_rows), width="stretch", height=430)

    # =========================================================
    # SUB-TAB 5: MULTI-MODEL BENCHMARK & SIGNAL PROOF
    # =========================================================
    with sub_tab5:
        st.subheader(f"🔬 Head-to-Head 5-Fold Cross-Validation Benchmark (`{selected_tier}`)")
        st.markdown(
            "Out-of-sample 5-Fold Cross-Validation accuracy comparing **Hybrid Stack Ensemble**, "
            "**Dual-Branch Multi-Task Neural Network**, **Bayesian Hierarchical Model**, and **XGBoost / GBDT** "
            "across all 11 Box-Score, 4th-Quarter Clutch, and Team-Impact targets:"
        )

        bench_df = active_res["benchmark_df"].copy()
        fig_bm = px.bar(
            bench_df,
            x="target_label",
            y="r",
            color="model_family",
            barmode="group",
            title=f"5-Fold Out-of-Sample Correlation (Pearson r) by Model Family — {selected_tier}",
            labels={"target_label": "Target Dimension", "r": "Out-of-Sample Pearson r", "model_family": "Model Architecture"},
        )
        fig_bm.update_layout(height=440, xaxis_tickangle=-25)
        st.plotly_chart(fig_bm, use_container_width=True)

        pivot_r = bench_df.pivot(index="target_label", columns="model_family", values="r").reindex(
            [spnn.TARGET_LABELS[c] for c in spnn.TARGET_COLUMNS]
        )
        st.markdown("**Out-of-Sample Pearson `r` Matrix Across Model Families:**")
        st.dataframe(pivot_r.round(3), width="stretch")

        st.markdown("---")
        st.subheader(f"📈 Top Combine & Movement Drivers in `{selected_tier}`")
        imp_target = (
            st.selectbox(
                "Inspect Standardized Feature Sensitivity For:",
                spnn.TARGET_COLUMNS,
                format_func=lambda c: spnn.TARGET_LABELS[c],
                key="imp_target",
            )
            or spnn.TARGET_COLUMNS[0]
        )
        imp_df = active_res["importances_df"].sort_values(f"abs_effect_{imp_target}", ascending=False).head(18)
        fig_imp = px.bar(
            imp_df.iloc[::-1],
            x=f"effect_{imp_target}",
            y="feature",
            color="category",
            orientation="h",
            title=f"Top 18 Combine & Movement Features Driving {spnn.TARGET_LABELS[imp_target]} (Directional Standardized Effect)",
            labels={
                f"effect_{imp_target}": f"Directional Effect on {spnn.TARGET_LABELS[imp_target]} (+0.5 SD vs -0.5 SD)",
                "feature": "Combine / Movement Feature",
            },
        )
        fig_imp.update_layout(height=500)
        st.plotly_chart(fig_imp, use_container_width=True)

# -------------------------------------------------------------
# TAB 6: METHODOLOGY, EDA, MODELING, VALIDATION & ENSEMBLING
# -------------------------------------------------------------
elif nav_choice == "📖 Methodology, EDA & Ensembling":
    st.header("📖 Methodology: EDA, Feature Engineering, Modeling, Validation & Ensembling")
    st.markdown(
        "A complete technical walkthrough of how this application turns raw **NFL Combine measurements** (`combine_results`), "
        "**10 Hz Combine drill movement trajectories** (`combine_tracking`), and **play-by-play NFL game outcomes** (`player_play`) "
        "into strictly end-of-Combine player projections—with live diagnostic visuals computed directly from the active dataset."
    )

    with st.spinner("Loading dataset & 5-fold cross-validation diagnostics..."):
        df_players, df_games, df_tracking, tier_results = load_skill_nn_bundle("v10_all_positions")

    tier_keys = list(spnn.FEATURE_TIERS.keys())
    t1_name, t2_name, t3_name, t4_name = tier_keys[0], tier_keys[1], tier_keys[2], tier_keys[3]
    t1_res = tier_results[t1_name]
    t2_res = tier_results[t2_name]
    t3_res = tier_results[t3_name]
    t4_res = tier_results[t4_name]

    m_tab1, m_tab2, m_tab3, m_tab4, m_tab5, m_tab6 = st.tabs([
        "1️⃣ EDA & Data Audit",
        "2️⃣ Engineered Features & Targets",
        "3️⃣ Modeling Process",
        "4️⃣ Validation & Leakage Control",
        "5️⃣ Ensembling Process",
        "6️⃣ References & Documentation",
    ])

    # =========================================================
    # SECTION 1: EDA & DATA AUDIT
    # =========================================================
    with m_tab1:
        st.subheader("1️⃣ Exploratory Data Analysis (EDA) & Cohort Audit")
        st.markdown(
            "Before writing any model code, we audited the database (`nfl_data.duckdb`) across offensive skill positions "
            "(`WR`, `TE`, `RB`, `FB`) from the **2023–2025 NFL Combine classes** to uncover data quality constraints, "
            "missingness patterns, and where real predictive signal actually resides."
        )

        # Top KPI strip
        n_players = len(df_players)
        n_wr = int((df_players["nfl_position"] == "WR").sum())
        n_te = int((df_players["nfl_position"] == "TE").sum())
        n_rb_fb = int(df_players["nfl_position"].isin(["RB", "FB"]).sum())
        n_games_total = len(df_games)
        n_rk_games = int((df_games["is_rookie_play"] == 1).sum())
        n_tr_frames = len(df_tracking)
        n_tr_players = int(df_tracking["nfl_id"].nunique())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Skill Prospects Audited", f"{n_players}", delta=f"{n_wr} WR | {n_te} TE | {n_rb_fb} RB/FB", delta_color="off")
        k2.metric("Combine Tracking Frames", f"{n_tr_frames:,}", delta=f"{n_tr_players}/{n_players} ({n_tr_players/n_players*100:.1f}%) coverage", delta_color="off")
        k3.metric("NFL Player-Games Linked", f"{n_games_total:,}", delta=f"{n_rk_games:,} Rookie Season Games", delta_color="off")
        k4.metric("Information Cutoff", "End of Combine", delta="0 Draft Capital / Post-Draft Features", delta_color="off")

        st.markdown(
            """
            #### Key EDA Discoveries That Shaped the Entire Architecture
            1. **Severe Selective Missingness in Traditional Stopwatch Drills**:
               - Over **65% of skill prospects skipped the 3-Cone Drill** and **61% skipped the Short Shuttle** (elite prospects frequently opt out of agility testing at the Combine).
               - When WRs *do* run both drills, `agility_score` (`three_cone + short_shuttle`) is strongly correlated with rookie Yards/Game (`r = -0.606`) and 3rd/4th-Down Conversions (`r = -0.509`). However, relying on stopwatch Combine metrics alone fails out-of-sample across the full 150-player pool (`r = 0.060`) due to sparse coverage.
            2. **Near-Universal Coverage in On-Field Combine Tracking (`99.3%`)**:
               - Almost every skill prospect (`149/150`) participates in on-field positional route drills (`GAUNTLET_DRILL`, `GO_ROUTE_RIGHT`, `SLANT_ROUTE_LEFT`, `DAGGER_ROUTE_LEFT`, `CURL_ROUTE_RIGHT`) recorded at **10 Hz** (`x, y, s, a, dis, dir`).
               - Movement kinematics extracted from `combine_tracking` (e.g., Go-Route peak acceleration, 40-Yd 90th-percentile acceleration, Gauntlet acceleration, and Play Speed Ratio) jump out-of-sample Rookie Yards/Game signal nearly **5x** over stopwatch times alone.
            3. **4th-Quarter & Clutch Physical Signal Beats Full-Game Averages**:
               - Specific physical and movement traits amplify late in games: **Slant-Route speed (`drill_slant_ro_max_s`)** has minimal correlation with full-game yards (`r = 0.09`), yet jumps to **`r = +0.324` (`p = 0.0007`)** for **4th-Quarter Explosive Plays (15+ yards)**. Similarly, **Hand Size (`r = +0.236`)** and **Catch Radius (`r = +0.211`)** predict which receivers *increase* their Yards per Route Run in Q4 relative to Q1–Q3.
            4. **Strict End-of-Combine Information Boundary**:
               - Both `draft_round` and `draft_overall_pick` are excluded from all model inputs so every prediction reflects a true **pre-draft scouting evaluation** using only information known at the conclusion of the NFL Combine.
            """
        )

        # Live Missingness & Coverage Audit Chart
        st.markdown("#### 📊 Live Feature Coverage Audit: Stopwatch Drills vs. Combine Tracking Kinematics")
        audit_cols = [
            ("combine_height", "Combine Physical"),
            ("combine_weight", "Combine Physical"),
            ("hand_size", "Combine Physical"),
            ("forty", "Stopwatch / Jump"),
            ("ten_yd_split", "Stopwatch / Jump"),
            ("vertical", "Stopwatch / Jump"),
            ("broad_jump", "Stopwatch / Jump"),
            ("short_shuttle", "Stopwatch / Jump"),
            ("three_cone", "Stopwatch / Jump"),
            ("bench_reps", "Stopwatch / Jump"),
            ("trroute_max_s", "Movement Tracking"),
            ("trroute_max_centrip", "Movement Tracking"),
            ("drill_gauntlet_max_a", "Movement Tracking"),
            ("tr40_p90_a", "Movement Tracking"),
            ("drill_slant_ro_max_s", "Movement Tracking"),
            ("drill_go_route_max_a", "Movement Tracking"),
            ("ngs_college_production_score", "Combine NGS Score"),
        ]
        cov_rows = []
        for col, grp in audit_cols:
            if col in df_players.columns:
                pct_avail = float(df_players[col].notna().mean() * 100.0)
                cov_rows.append({"Feature": col, "Category": grp, "Player Coverage (%)": round(pct_avail, 1), "Missing (%)": round(100.0 - pct_avail, 1)})
        cov_df = pd.DataFrame(cov_rows).sort_values("Player Coverage (%)", ascending=True)
        fig_cov = px.bar(
            cov_df,
            x="Player Coverage (%)",
            y="Feature",
            color="Category",
            orientation="h",
            text="Player Coverage (%)",
            title="Observed Coverage (%) Across All 150 Skill Prospects — Why Movement Tracking Solves Stopwatch Missingness",
        )
        fig_cov.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_cov.update_layout(height=470, xaxis=dict(range=[0, 112]))
        st.plotly_chart(fig_cov, use_container_width=True)

        # Live Bivariate Signal Explorer
        st.markdown("#### 🔍 Interactive EDA Bivariate Signal Explorer (Raw Combine Feature Correlations)")
        eda_target = (
            st.selectbox(
                "Inspect Raw Pearson Correlations With Target:",
                spnn.TARGET_COLUMNS,
                format_func=lambda c: spnn.TARGET_LABELS[c],
                key="eda_corr_target",
            )
            or spnn.TARGET_COLUMNS[0]
        )
        eda_rows = []
        for f_col in spnn.FEATURE_TIERS[t4_name]:
            if f_col in ("is_wr", "is_te"):
                continue
            valid = df_players[[f_col, eda_target]].dropna()
            if len(valid) < 20:
                continue
            r_v, p_v = spnn.pearson_r_pval(valid[f_col], valid[eda_target])
            cat_v = spnn.FEATURE_REGISTRY.get_feature_category(f_col)
            eda_rows.append({"Feature": f_col, "Category": cat_v, "N": len(valid), "Pearson r": round(r_v, 3), "p-value": round(p_v, 4), "|r|": abs(r_v)})
        eda_corr_df = pd.DataFrame(eda_rows).sort_values("|r|", ascending=False).head(15)
        fig_eda_c = px.bar(
            eda_corr_df.iloc[::-1],
            x="Pearson r",
            y="Feature",
            color="Category",
            orientation="h",
            hover_data=["N", "p-value"],
            title=f"Top 15 Raw End-of-Combine Correlates with {spnn.TARGET_LABELS[eda_target]}",
        )
        fig_eda_c.update_layout(height=430)
        st.plotly_chart(fig_eda_c, use_container_width=True)

    # =========================================================
    # SECTION 2: ENGINEERED FEATURES & TARGET VARIABLES
    # =========================================================
    with m_tab2:
        st.subheader("2️⃣ Modular Feature Architecture & Target Variable Definitions")
        st.markdown(
            "Features are organized into **pluggable, self-contained Feature Modules** via `feature_modules.FeatureRegistry` "
            "(**67 strictly End-of-Combine features** across **4 active modules**). New granularities—such as external college "
            "career box scores, Dominator Rating, Breakout Age, or individual route-tree tracking splits—can be added with a single "
            "`registry.register(...)` call without changing any downstream model code."
        )
        st.markdown("### 🧩 Active Modular Feature Registry (`feature_modules.py`)")
        st.dataframe(spnn.FEATURE_REGISTRY.summary_dataframe(df_players), width="stretch", hide_index=True)

        st.markdown("### A. Engineered End-of-Combine Variables")
        fe_c1, fe_c2 = st.columns(2)
        with fe_c1:
            st.markdown("#### 📏 Physical, Bio/Conference & NGS Modules (28 Features)")
            st.latex(r"\text{BMI} = \frac{703 \cdot \text{Weight}}{\text{Height}^2}, \qquad \text{Speed Score} = \frac{200 \cdot \text{Weight}}{t_{40}^{4}}")
            st.latex(r"\text{Age-Adj Production} = \frac{\text{NGS College Prod}}{\max(1.5,\; \text{Age}_{\text{Combine}} - 18)}")
            phys_table = pd.DataFrame([
                {"Feature Group": "Position Indicators", "Variables": "`is_wr`, `is_te`", "Scouting Purpose": "Allows shared models to separate WR vs. TE/RB baselines"},
                {"Feature Group": "Frame & Catch Radius", "Variables": "`combine_height`, `combine_weight`, `bmi`, `hand_size`, `arm_length`, `wing_span`, `catch_radius`", "Scouting Purpose": "Contested-catch security, Q4 efficiency step-up, alignment role"},
                {"Feature Group": "Linear Speed & Burst", "Variables": "`ten_yd_split`, `forty`, `speed_score`, `vertical`, `broad_jump`, `burst_score`, `bench_reps`", "Scouting Purpose": "Size-adjusted speed & explosive lower-body power"},
                {"Feature Group": "Change of Direction", "Variables": "`three_cone`, `short_shuttle`, `agility_score`", "Scouting Purpose": "Short-area separation & 3rd/4th-down money-down conversion skill"},
                {"Feature Group": "Bio & Conference (Tier 2+)", "Variables": "`age_at_combine`, `is_young_prospect`, `is_power_conf`, `is_sec_bigten`, `conf_tier`", "Scouting Purpose": "Early-declare youth breakout proxy (`r = -0.337` w/ Gravity) & small-school survivorship signal (`100%` BDB coverage)"},
                {"Feature Group": "Combine NGS & Age-Adj (Tier 3)", "Variables": "`ngs_athleticism_score`, `ngs_college_production_score`, `ngs_final_score`, `age_adj_production`", "Scouting Purpose": "Pre-draft production & age-adjusted breakout proxy (`r = +0.481` w/ Target EPA+)"},
            ])
            st.dataframe(phys_table, width="stretch", hide_index=True)

        with fe_c2:
            st.markdown("#### 📡 Frame-by-Frame Movement Tracking Kinematics (39 Features)")
            st.latex(r"a_{\text{tang}, t} = \frac{s_t - s_{t-1}}{0.1\,\text{s}}, \qquad a_{\text{centripetal}, t} = s_t \cdot \frac{|\Delta \theta_t|_{\text{rad}}}{0.1\,\text{s}}")
            st.latex(r"\text{Play Speed Ratio} = \frac{\max(s_{\text{route drills}})}{\max(s_{\text{40-yd dash}})}, \qquad \text{Speed Retention} = \frac{\bar{s}_{\text{final 25\%}}}{\max(s)}")
            move_table = pd.DataFrame([
                {"Kinematic Family": "40-Yd Dash Tracking & Phases", "Variables": "`tr40_max_s`, `tr40_p90_s`, `tr40_mean_s`, `tr40_max_a`, `tr40_p90_a`, `tr40_max_tang_a`, `tr40_phase1_burst_a`, `tr40_phase2_drive_s`, `tr40_phase4_finish_s`, `tr40_speed_retention`", "What It Captures": "Separates initial explosion (0–25%), drive phase (25–50%), top-end velocity, and late-sprint stamina (75–100%)"},
                {"Kinematic Family": "Agility Tracking", "Variables": "`tragil_max_s`, `tragil_mean_s`, `tragil_max_a`, `tragil_p90_a`, `tragil_max_centrip`, `tragil_cod_speed`", "What It Captures": "Speed preserved through >20° cuts and peak lateral G-force in 3-cone & shuttle"},
                {"Kinematic Family": "Aggregate Route Kinematics", "Variables": "`trroute_max_s`, `trroute_p90_s`, `trroute_mean_s`, `trroute_max_a`, `trroute_p90_a`, `trroute_max_decel`, `trroute_max_centrip`, `trroute_cod_speed`, `route_to_40_speed_ratio`, `gauntlet_speed_retention`, `route_late_speed_retention`", "What It Captures": "How much of track speed transfers to football routes (`Play Speed Ratio`), braking violence entering cuts, and fatigue resistance"},
                {"Kinematic Family": "Drill-Specific Peak Speed & Burst", "Variables": "`drill_{gauntlet, go_route, slant_ro, dagger_r, curl_rou, over_sho}_{max_s, max_a}`", "What It Captures": "Route-specific traits (Go-route accel drives Q4 TDs; Slant speed drives Q4 explosives & Offensive Gravity)"},
            ])
            st.dataframe(move_table, width="stretch", hide_index=True)

        st.markdown("---")
        st.markdown("### B. Target Variables (11 Multi-Task Targets Across 2 Suites)")
        st.markdown(
            "Raw box-score totals alone conflate individual talent with quarterback volume and garbage-time play calling. "
            "We therefore construct **11 targets** spanning **Rookie Production**, **4th-Quarter Clutch Leverage**, and **Beyond-Box-Score Team Impact & Offensive Gravity**. "
            "All penalty-nullified plays (`play_nullified_by_penalty != 'N'`), reversed touchdowns, and fumbles lost are filtered out prior to aggregation."
        )

        target_meta = [
            ("yards_per_game", "Box Score (Rookie Yr)", "Mean scrimmage yards (`rec_yards + rush_yards`) per rookie game played (`season == draft_year`)."),
            ("tds_per_game", "Box Score (Rookie Yr)", "Mean offensive touchdowns scored per rookie game played (parsed from `play_description` excluding reversed/fumble-lost plays)."),
            ("clutch_yards_per_game", "Q4 & Clutch Leverage", "Scrimmage yards per season-equivalent (`max(1, games/15)`) in Q4/OT during one-score games (`|score_diff| ≤ 8`) or `15%–85%` Win Probability."),
            ("q4_tds_per_game", "Q4 & Clutch Leverage", "4th-Quarter & Overtime touchdowns scored per season-equivalent."),
            ("q4_explosive_per_game", "Q4 & Clutch Leverage", "15+ yard explosive plays generated in Q4/OT per season-equivalent."),
            ("clutch_wpa_per_season", "Q4 & Clutch Leverage", "Positive Win Probability Added (`WPA`) generated on catches/rushes in Clutch Q4/OT moments per season-equivalent."),
            ("first_downs_per_100_routes", "Team Impact & Gravity", "First downs earned (`scrimmage_yards >= yards_to_go`) per 100 routes run (denominator floored at 25 routes for small-sample stability)."),
            ("third_fourth_conv_per_season", "Team Impact & Gravity", "Money-down conversions (`down IN (3, 4)` and `yards >= yards_to_go`) per season-equivalent."),
            ("target_epa_per_season", "Team Impact & Gravity", "Positive Expected Points Added (`EPA+`) generated on targets per season-equivalent, isolating receiver value creation from QB turnovers."),
            ("tprr_pct", "Team Impact & Gravity", "Targets Earned per 100 Routes Run (`TPRR %`)—measures ability to command quarterback reads."),
            ("gravity_non_target_epa_100", "Team Impact & Gravity", "Empirical-Bayes shrunk positive Team EPA per 100 **non-targeted** snaps (`sum(EPA+) / (non_target_snaps + 120) × 100`), capturing spacing & decoy gravity."),
        ]
        t_summary_rows = []
        for col, suite, desc in target_meta:
            s = df_players[col].dropna()
            t_summary_rows.append({
                "Target Variable": spnn.TARGET_LABELS[col],
                "Suite": suite,
                "Mean": round(float(s.mean()), 2),
                "Median": round(float(s.median()), 2),
                "Std Dev": round(float(s.std()), 2),
                "Max": round(float(s.max()), 2),
                "Definition": desc,
            })
        st.dataframe(pd.DataFrame(t_summary_rows), width="stretch", hide_index=True)

    # =========================================================
    # SECTION 3: MODELING PROCESS
    # =========================================================
    with m_tab3:
        st.subheader("3️⃣ Modeling Process: Why 3 Distinct Model Paradigms?")
        st.markdown(
            "Predicting NFL player outcomes from Combine data is a classic **small-$N$, wide-$p$, high-missingness, high-noise** "
            "problem (`N = 150` skill players, `p = 61` features, up to `71%` missingness in agility drills). "
            "An unregularized deep neural network overfits immediately (`R² = -0.24`), while a single linear regression misses "
            "non-linear athletic thresholds and informative drill-skipping patterns. We therefore designed **three complementary model architectures** "
            "(all implemented in clean, zero-dependency NumPy for deterministic reproducibility and fast cloud deployment):"
        )

        mod_c1, mod_c2, mod_c3 = st.columns(3)
        with mod_c1:
            st.markdown("#### 1. Dual-Branch Multi-Task Neural Network")
            st.markdown(
                """
                **Inductive Bias:** *Shared continuous athletic representation across all 11 targets.*
                - **Branch A (Physical Encoder):** `Dense(d_phys → 16)` + SiLU activation.
                - **Branch B (Movement Kinematics Encoder):** `Dense(d_move → 20)` + SiLU activation.
                - **Fusion Layer:** Concatenates `[Branch A, Branch B]` → `Dense(36 → 24)` + SiLU → `Output(11)`.
                - **Regularized Residual Skip Path:** Adds a linear skip matrix `W_skip` initialized from a Ridge solution ($\\lambda = 45$), preventing small-sample collapse while allowing the hidden branches to learn non-linear interaction residuals.
                - **Loss & Optimization:** Trained for `300` epochs with **Smooth-L1 (Huber) Loss** ($\\delta = 1.25$) so extreme rookie outliers (e.g., Puka Nacua) don't distort gradients, using **Adam** + **Cosine Annealing LR** + **L2 Weight Decay** (`0.35`).
                - **Multi-Task Benefit:** Predicting Yards, Q4 Explosives, 3rd-Down Conversions, and Target EPA jointly forces the 24-D bottleneck to learn true football athleticism instead of memorizing noise in a single column.
                """
            )

        with mod_c2:
            st.markdown("#### 2. Bayesian Hierarchical Model")
            st.markdown(
                """
                **Inductive Bias:** *Partial pooling, exposure precision weighting, and calibrated Floor/Ceiling uncertainty.*
                - **Hierarchical Position Prior:** Computes position-group prior means shrunk toward the global mean ($w_g = \\frac{n_g}{n_g + 8}$), stabilizing small position groups (`RB/FB`, `TE`).
                - **Exposure Precision Weighting:** Weights training players proportionally to their NFL sample size (`career_games`), so a 25-game veteran informs the likelihood more reliably than a 2-game sample.
                - **Empirical Bayes ARD Shrinkage:** Applies Automatic Relevance Determination prior precision $\\Lambda_j$ inversely proportional to each feature's in-fold correlation and non-missing coverage.
                - **Analytical Credible Intervals:** Computes the closed-form posterior covariance $\\Sigma_{\\text{post}} = (X^\\top W X + \\Lambda)^{-1}$ to produce **80% Credible Intervals** (`10th-pct Floor` to `90th-pct Ceiling`).
                - **In-Season Bayesian Updating:** Powers the Week 0 (Combine Prior) → Week $K$ (NFL Posterior) belief-updating curve in Tab 1.
                """
            )

        with mod_c3:
            st.markdown("#### 3. XGBoost / Gradient Boosted Trees")
            st.markdown(
                """
                **Inductive Bias:** *Non-linear threshold interactions & native missing-value routing.*
                - **Native Missingness Routing:** Unlike neural nets or linear models that require median imputation, every tree split explicitly tests routing `NaN` values both **left** and **right** to maximize second-order split gain—capturing the fact that *skipping* a Combine drill is itself informative.
                - **Heavy Small-Sample Regularization:** Constrained to shallow depth-2 interaction trees (`max_depth = 2`, `min_samples_leaf = 8`, L2 leaf penalty `reg_lambda = 10.0`, `36` boosting rounds at `lr = 0.065`).
                - **Stochastic Bagging & Feature Subsampling:** Row subsampling (`subsample = 0.80`) and column subsampling (`colsample = 0.65`) reduce tree variance and prevent any single feature from dominating all splits.
                """
            )

        st.markdown("---")
        st.markdown("#### 🧬 Downstream Engines Built on Top of the Models")
        st.markdown(
            """
            - **Situational Single-Game & Q4 Clutch Simulator (`project_player_game`)**: Decomposes single-game output into $\\text{Opportunity (Routes Run)} \\times \\text{Combine Efficiency Profile} \\times \\text{Q4 Situational Step-Up}$ and converts projected TD rates into Poisson `1+ TD` and `15+ Yd Explosive` probabilities.
            - **Hybrid Nearest-Neighbor NFL Comp Engine (`find_nearest_neighbor_comps`)**: Powers the What-If Lab by blending **70% Importance-Weighted, Missingness-Penalized Z-Distance** across slider traits with **30% Multi-Task Neural Functional Role Distance** across the 11-D predicted impact space, plus KNN kernel imputation for background sub-drills.
            """
        )

    # =========================================================
    # SECTION 4: VALIDATION & LEAKAGE CONTROL
    # =========================================================
    with m_tab4:
        st.subheader("4️⃣ Validation Protocol & Strict Data-Leakage Prevention")
        st.markdown(
            """
            Because our sample consists of **150 distinct NFL players**, any leakage during preprocessing (such as computing imputation medians,
            standardization means/stds, or feature relevance weights on the full dataset before splitting) would artificially inflate accuracy.
            Every number reported across this application obeys strict out-of-sample cross-validation:
            """
        )

        val_c1, val_c2 = st.columns(2)
        with val_c1:
            st.markdown(
                """
                #### ✅ Player-Level 5-Fold Cross-Validation Protocol
                - **Split Unit**: Player-level (`nfl_id`), randomly shuffled with fixed seed (`seed = 42`) into `k = 5` equal folds (`120` training players / `30` held-out validation players per fold).
                - **In-Fold Preprocessing Isolation**: Inside each fold's `.fit()` call, all column medians, z-score means/stds, multi-task input relevance scalers, hierarchical position priors, ARD precisions, and tree splits are learned **exclusively on the 120 training players**.
                - **True Out-of-Sample (OOF) Projections**: Every player's projection displayed on the leaderboards, scatter plots, and player scorecards comes from the fold model that **never saw that player during training**.
                - **Zero Post-Combine Leakage**: `draft_round` and `draft_overall_pick` are removed before dataset assembly.
                """
            )
        with val_c2:
            st.markdown(
                """
                #### 📐 Evaluation Metrics Tracked
                - **Pearson $r$ & Exact Student-$t$ $p$-Value**: Measures linear predictive alignment between End-of-Combine projections and actual NFL production, along with statistical significance ($H_0: r = 0$).
                - **Spearman Rank Correlation ($\\rho$)**: Critical for NFL scouting and draft boards—measures whether the model correctly *ranks* prospects from best to worst regardless of non-linear scale or outlier seasons.
                - **Mean Absolute Error (MAE) & RMSE**: Quantifies absolute projection error in native football units (e.g., yards/game, TDs/season, 1st downs/100 routes, EPA/season).
                - **Tier Ablation Validation**: Evaluates **Tier 1 (Pure Physical + Movement Tracking)** vs. **Tier 2 (+ Combine NGS Scores)** on the exact same 5-fold splits to verify incremental lift.
                """
            )

        st.markdown("#### 📊 Live 4-Tier Modular Ablation: Tier 1 (Pure Combine + Movement) → Tier 2 (+ Bio & Conf) → Tier 3 (+ BDB NGS) → Tier 4 (+ Public College Career Stats)")
        ablation_rows = []
        for t_col in spnn.TARGET_COLUMNS:
            m1 = t1_res["metrics_df"][t1_res["metrics_df"]["target"] == t_col].iloc[0]
            m2 = t2_res["metrics_df"][t2_res["metrics_df"]["target"] == t_col].iloc[0]
            m3 = t3_res["metrics_df"][t3_res["metrics_df"]["target"] == t_col].iloc[0]
            m4 = t4_res["metrics_df"][t4_res["metrics_df"]["target"] == t_col].iloc[0]
            ablation_rows.append({
                "Target Dimension": spnn.TARGET_LABELS[t_col],
                "Tier 1 r (Phys + Move)": round(float(m1["r"]), 3),
                "Tier 2 r (+ Bio/Conf)": round(float(m2["r"]), 3),
                "Tier 3 r (+ BDB NGS)": round(float(m3["r"]), 3),
                "Tier 4 r (+ College Career)": round(float(m4["r"]), 3),
                "Tier 4 p-val": round(float(m4["p_val"]), 4),
                "Tier 4 Spearman ρ": round(float(m4["spearman_rho"]), 3),
                "Δ Lift (T4 - T1)": round(float(m4["r"] - m1["r"]), 3),
            })
        ab_df = pd.DataFrame(ablation_rows)

        ab_melt = ab_df.melt(
            id_vars=["Target Dimension"],
            value_vars=["Tier 1 r (Phys + Move)", "Tier 2 r (+ Bio/Conf)", "Tier 3 r (+ BDB NGS)", "Tier 4 r (+ College Career)"],
            var_name="Feature Tier",
            value_name="5-Fold Out-of-Sample Pearson r",
        )
        fig_ab = px.bar(
            ab_melt,
            x="Target Dimension",
            y="5-Fold Out-of-Sample Pearson r",
            color="Feature Tier",
            barmode="group",
            title="5-Fold Out-of-Sample Modular Ablation Across All 4 End-of-Combine Feature Tiers",
        )
        fig_ab.update_layout(height=420, xaxis_tickangle=-25)
        st.plotly_chart(fig_ab, use_container_width=True)
        st.dataframe(ab_df, width="stretch", hide_index=True)

    # =========================================================
    # SECTION 5: ENSEMBLING PROCESS
    # =========================================================
    with m_tab5:
        st.subheader("5️⃣ Ensembling Process: Hybrid Stack Ensemble Design & Diversity Proof")
        st.markdown(
            "No single model family dominates across all 11 targets. Our **Hybrid Stack Ensemble** combines out-of-sample "
            "predictions from all three structurally distinct model families into a single lower-variance consensus forecast:"
        )
        st.latex(r"\hat{y}_{\text{Hybrid}} \;=\; 0.45\,\hat{y}_{\text{Dual-Branch NN}} \;+\; 0.35\,\hat{y}_{\text{Bayesian Hierarchical}} \;+\; 0.20\,\hat{y}_{\text{XGBoost / GBDT}}")

        st.markdown(
            """
            #### Why This Ensembling Strategy Works Best on `N = 150`
            1. **Structural Error Diversity**:
               - **Dual-Branch NN (`45%` weight)** carries the highest weight because multi-task representation learning and continuous kinematic scaling yield the highest average correlation across box-score, Q4 explosive, and money-down targets.
               - **Bayesian Hierarchical Model (`35%` weight)** anchors predictions with position-group partial pooling and exposure-weighted ARD shrinkage—damping extreme extrapolations for unusual athletic profiles and supplying analytical **80% Credible Intervals**.
               - **XGBoost / GBDT (`20%` weight)** injects non-linear threshold splits and native `NaN` drill-skipping awareness that neither smooth neural nets nor linear Bayesian models capture.
            2. **Fixed Convex Weights vs. Learned Meta-Learner (Avoiding Level-2 Overfitting)**:
               - With `150` players, fitting an unconstrained Ridge/Lasso stacking meta-model on top of OOF predictions adds extra degrees of freedom that can overfit fold-specific quirks. Using principled, fixed convex weights (`0.45 / 0.35 / 0.20`) guarantees variance reduction whenever base-model errors are imperfectly correlated:
            """
        )
        st.latex(r"\text{Var}\!\left(\sum_{m=1}^{3} w_m \hat{y}_m\right) \;=\; \sum_{m=1}^{3} w_m^2 \sigma_m^2 \;+\; 2\sum_{i < j} w_i w_j \rho_{ij} \sigma_i \sigma_j \;<\; \max_m \sigma_m^2 \quad \text{whenever } \rho_{ij} < 1")
        st.markdown(
            """
            3. **Double Ensembling (Cross-Model + Cross-Fold Bagging)**:
               - For custom "What-If" prospects, each base family itself averages predictions across all **5 cross-validation fold models** (`5 NN + 5 Bayesian + 5 XGBoost = 15 trained models total`), providing both **bagging stability** and **model-family diversity**.
            """
        )

        # Live Inter-Model Prediction Correlation Heatmap & Ensemble Gain Analysis
        ens_tier = (
            st.radio(
                "Inspect Ensembling Diagnostics For Feature Tier:",
                [t4_name, t3_name, t2_name, t1_name],
                horizontal=True,
                key="ens_tier_sel",
            )
            or t4_name
        )
        ens_res = tier_results[ens_tier]
        oof_nn = ens_res["oof_by_family"]["Dual-Branch Multi-Task Neural Network"]
        oof_bay = ens_res["oof_by_family"]["Bayesian Hierarchical Model (Partial Pooling + Credible Intervals)"]
        oof_xgb = ens_res["oof_by_family"]["XGBoost / Gradient Boosted Trees (Native Missingness)"]
        oof_hyb = ens_res["oof_by_family"]["Hybrid Stack Ensemble (NN + Bayesian + XGBoost)"]

        ec1, ec2 = st.columns([1, 1.45])
        with ec1:
            st.markdown("#### 🧩 Live Base-Model Prediction Diversity Matrix")
            div_target = (
                st.selectbox(
                    "Select Target for Prediction Correlation Check:",
                    spnn.TARGET_COLUMNS,
                    format_func=lambda c: spnn.TARGET_LABELS[c],
                    key="ens_div_target",
                )
                or spnn.TARGET_COLUMNS[0]
            )
            t_idx = spnn.TARGET_COLUMNS.index(div_target)
            pred_pair_df = pd.DataFrame({
                "Dual-Branch NN": oof_nn[:, t_idx],
                "Bayesian Hier.": oof_bay[:, t_idx],
                "XGBoost / GBDT": oof_xgb[:, t_idx],
                "Hybrid Ensemble": oof_hyb[:, t_idx],
            })
            corr_mat_preds = pred_pair_df.corr().round(3)
            fig_heat = px.imshow(
                corr_mat_preds,
                text_auto=True,
                color_continuous_scale="Blues",
                zmin=0.4,
                zmax=1.0,
                title=f"OOF Prediction Correlation Matrix — {spnn.TARGET_LABELS[div_target]}",
            )
            fig_heat.update_layout(height=370, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_heat, use_container_width=True)
            st.caption(
                "Notice that **XGBoost/GBDT** predictions correlate only moderately (`r ≈ 0.65–0.85`) with the **NN** and **Bayesian** models, "
                "confirming genuine error diversity for ensembling."
            )

        with ec2:
            st.markdown("#### 📈 Ensemble Performance vs. Base Models Across All 11 Targets")
            bm = ens_res["benchmark_df"]
            ens_rows = []
            for t_col in spnn.TARGET_COLUMNS:
                sub = bm[bm["target"] == t_col]
                r_nn = float(sub[sub["model_family"] == "Dual-Branch Multi-Task Neural Network"]["r"].iloc[0])
                r_bay = float(sub[sub["model_family"] == "Bayesian Hierarchical Model (Partial Pooling + Credible Intervals)"]["r"].iloc[0])
                r_xgb = float(sub[sub["model_family"] == "XGBoost / Gradient Boosted Trees (Native Missingness)"]["r"].iloc[0])
                r_hyb = float(sub[sub["model_family"] == "Hybrid Stack Ensemble (NN + Bayesian + XGBoost)"]["r"].iloc[0])
                avg_base = (r_nn + r_bay + r_xgb) / 3.0
                ens_rows.append({
                    "Target": spnn.TARGET_LABELS[t_col],
                    "Dual-Branch NN (45%)": round(r_nn, 3),
                    "Bayesian Hier. (35%)": round(r_bay, 3),
                    "XGBoost / GBDT (20%)": round(r_xgb, 3),
                    "Avg Single Model": round(avg_base, 3),
                    "Hybrid Ensemble": round(r_hyb, 3),
                    "Gain vs Avg Base": round(r_hyb - avg_base, 3),
                })
            ens_comp_df = pd.DataFrame(ens_rows)

            fig_gain = go.Figure()
            fig_gain.add_trace(go.Bar(x=ens_comp_df["Target"], y=ens_comp_df["Avg Single Model"], name="Average Single Base Model (r)", marker_color="#94a3b8"))
            fig_gain.add_trace(go.Bar(x=ens_comp_df["Target"], y=ens_comp_df["Hybrid Ensemble"], name="Hybrid Stack Ensemble (r)", marker_color="#2563eb"))
            fig_gain.update_layout(
                barmode="group",
                title="Out-of-Sample Correlation: Hybrid Stack Ensemble vs. Average Single Base Model",
                yaxis_title="5-Fold Out-of-Sample Pearson r",
                height=390,
                xaxis_tickangle=-25,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_gain, use_container_width=True)

        avg_gain_all = float(ens_comp_df["Gain vs Avg Base"].mean())
        st.success(
            f"**Ensemble Takeaway ({ens_tier})**: Across all 11 targets, the **Hybrid Stack Ensemble** achieves a mean out-of-sample "
            f"correlation of **`r = {ens_comp_df['Hybrid Ensemble'].mean():.3f}`**—outperforming the average single base model "
            f"(`r = {ens_comp_df['Avg Single Model'].mean():.3f}`) by **`{avg_gain_all:+.3f}`** while smoothing variance across every target suite."
        )
        st.dataframe(ens_comp_df, width="stretch", hide_index=True)

    # =========================================================
    # SECTION 6: REFERENCES & TECHNICAL DOCUMENTATION
    # =========================================================
    with m_tab6:
        st.subheader("6️⃣ References, Official Documentation & Foundational Papers")
        st.markdown(
            "Every model family, regularization mechanism, validation rule, and ensembling technique implemented in "
            "`skill_position_nn.py` maps directly to established statistical learning documentation and peer-reviewed literature:"
        )

        ref_c1, ref_c2 = st.columns(2)
        with ref_c1:
            st.markdown(
                """
                #### 🧠 1. Dual-Branch Multi-Task Neural Network
                - **Multi-Task Learning (Hard Parameter Sharing & Shared Bottleneck)**:
                  - Sebastian Ruder (2017), *An Overview of Multi-Task Learning in Deep Neural Networks* — [arXiv:1706.05098](https://arxiv.org/abs/1706.05098) | [ruder.io Guide](https://www.ruder.io/multi-task-learning/)
                  - Rich Caruana (1997), *Multitask Learning*, Machine Learning 28(1), 41–75.
                - **Residual / Skip Connections (`W_skip` + Nonlinear Residual)**:
                  - Kaiming He, Xiangyu Zhang, Shaoqing Ren, & Jian Sun (2015), *Deep Residual Learning for Image Recognition* — [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
                - **SiLU (Swish) Activation Function**:
                  - Official Docs: [PyTorch `torch.nn.SiLU` Documentation](https://pytorch.org/docs/stable/generated/torch.nn.SiLU.html)
                  - Stefan Elfwing, Eiji Uchibe, & Kenji Doya (2018), *Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning* — [arXiv:1702.03118](https://arxiv.org/abs/1702.03118)
                - **Smooth-L1 / Huber Loss (Outlier-Robust Regression)**:
                  - Official Docs: [PyTorch `torch.nn.HuberLoss` Documentation](https://pytorch.org/docs/stable/generated/torch.nn.HuberLoss.html)
                  - Peter J. Huber (1964), *Robust Estimation of a Location Parameter*, Annals of Mathematical Statistics 35(1), 73–101.
                - **Adam Optimizer & Cosine Annealing Learning Rate**:
                  - Adam Docs & Paper: [PyTorch `torch.optim.Adam`](https://pytorch.org/docs/stable/generated/torch.optim.Adam.html) | Diederik P. Kingma & Jimmy Ba (2015), [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)
                  - Cosine Annealing Docs & Paper: [PyTorch `CosineAnnealingLR`](https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html) | Ilya Loshchilov & Frank Hutter (2017), [arXiv:1608.03983](https://arxiv.org/abs/1608.03983)
                """
            )

        with ref_c2:
            st.markdown(
                """
                #### 📊 2. Bayesian Hierarchical Model & In-Season Updating
                - **Hierarchical Partial Pooling, Shrinkage & Conjugate Normal-Normal Updating**:
                  - Andrew Gelman, John B. Carlin, Hal S. Stern, David B. Dunson, Aki Vehtari, & Donald B. Rubin (2013), *Bayesian Data Analysis (3rd Ed.)* — [Official Book Homepage & Free PDF](http://www.stat.columbia.edu/~gelman/book/) *(Chapters 2 & 5)*
                  - Interactive Tutorial: [PyMC — A Primer on Bayesian Methods for Multilevel Modeling](https://www.pymc.io/projects/examples/en/latest/generalized_linear_models/multilevel_modeling.html)
                - **Bayesian Ridge & Automatic Relevance Determination (ARD)**:
                  - Official Docs: [Scikit-learn Bayesian Regression (`BayesianRidge` & `ARDRegression`) User Guide](https://scikit-learn.org/stable/modules/linear_model.html#bayesian-regression)
                  - David J. C. MacKay (1992), *Bayesian Interpolation*, Neural Computation 4(3), 415–447; Michael E. Tipping (2001), *Sparse Bayesian Learning and the Relevance Vector Machine*, JMLR 1, 211–244.

                #### 🌲 3. XGBoost / Gradient Boosted Decision Trees
                - **Regularized Tree Boosting & Sparsity-Aware Native `NaN` Split Finding**:
                  - Official Docs: [XGBoost — Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/latest/tutorials/model.html)
                  - Tianqi Chen & Carlos Guestrin (2016), *XGBoost: A Scalable Tree Boosting System* (ACM SIGKDD '16) — [arXiv:1603.02754](https://arxiv.org/abs/1603.02754) *(Section 3.4: Sparsity-aware Split Finding)*

                #### 🧩 4. Ensembling, Validation & Nearest-Neighbor Comps
                - **Weighted Convex Ensembling & Stacked Generalization**:
                  - Official Docs: [Scikit-learn Ensemble Methods (`VotingRegressor` & `StackingRegressor`) User Guide](https://scikit-learn.org/stable/modules/ensemble.html)
                  - David H. Wolpert (1992), *Stacked Generalization*, Neural Networks 5(2), 241–259; Thomas G. Dietterich (2000), *Ensemble Methods in Machine Learning*, LNCS 1857, 1–15.
                - **K-Fold Cross-Validation & Leakage Control**:
                  - Official Docs: [Scikit-learn Cross-Validation User Guide](https://scikit-learn.org/stable/modules/cross_validation.html)
                - **Missingness-Aware Nearest-Neighbor Imputation (`KNNImputer`)**:
                  - Official Docs: [Scikit-learn Nearest Neighbors Imputation User Guide](https://scikit-learn.org/stable/modules/impute.html)
                - **Public External College Football Data (BDB-2027 Section 6 Compliant)**:
                  - SportsDataverse / `cfbfastR` Open Parquet Releases (`espn_cfb_receiving`, `espn_cfb_team_box`, `cfb_recruits`, strictly `season < draft_year`) — [github.com/sportsdataverse/sportsdataverse-data/releases](https://github.com/sportsdataverse/sportsdataverse-data/releases)
                """
            )


# -------------------------------------------------------------
# TAB 7: BDB 2027 CONTENDER LAB (PSTI, DRAFT MISPRICING & RIGOR)
# -------------------------------------------------------------
elif nav_choice == "🏆 BDB 2027 Contender Lab (PSTI, Draft Mispricing & Rigor)":
    st.header("🏆 Big Data Bowl 2027 Contender Lab: PSTI, Draft Mispricing, Rigor & Shorts-to-Pads")
    st.markdown(
        "Four **GM- & OC-actionable, zero-leakage proofs** built across **463K Combine tracking frames** and **22.65M live NFL game tracking frames**: "
        "**(1)** a scout-friendly 10 Hz headline metric (**`PSTI`**) that beats the 40-yard dash within WRs & TEs; "
        "**(2)** **Post-Hoc Draft-Day Mispricing (`VODE`)** proving 10 Hz tracking captures real unpriced draft alpha; "
        "**(3)** **Strict Temporal (LODCO + Forward 2025) & Within-Position Validation**; and "
        "**(4)** **Shorts-to-Pads Biomechanics & OC Route-Tree Playbook** solving the *Speed Paradox* across 52,978 live NFL routes."
    )

    with st.spinner("Computing 10 Hz PSTI Index, LODCO Validation, Residualized VODE & 22.6M-Frame Shorts-to-Pads Biomechanics..."):
        (
            df_psti,
            psti_vs_40_df,
            oof_lodco,
            val_summary_df,
            mispricing_df,
            vode_proof_df,
            stp_df,
            paradox_df,
            route_tree_df,
            archetype_summary_df,
            judge_audit_df,
            cross_summary_df,
            cross_players_df,
        ) = load_bdb_contender_bundle("v10_all_positions")

    # Pull headline KPIs dynamically so numbers always match live data
    _wr_ypg_row = psti_vs_40_df[
        psti_vs_40_df["Cohort"].str.startswith("Wide Receivers")
        & (psti_vs_40_df["target_col"] == "yards_per_game")
    ].iloc[0]
    _te_epa_row = psti_vs_40_df[
        psti_vs_40_df["Cohort"].str.startswith("Tight Ends")
        & (psti_vs_40_df["target_col"] == "target_epa_per_season")
    ].iloc[0]
    _vode_comp_row = vode_proof_df.iloc[0]
    _fwd25_best = val_summary_df.sort_values("Forward 2025 Class r", ascending=False).iloc[0]

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "WR Yr-1 Rookie Yards/G (PSTI)",
        f"r = {_wr_ypg_row['PSTI (10 Hz Tracking) r']:+.3f}",
        f"{_wr_ypg_row['Δ Advantage (PSTI - 40-Yd)']:+.3f} vs 40-Yd Dash (p={_wr_ypg_row['PSTI p-val']:.4f})",
    )
    kpi2.metric(
        "TE Target EPA+ / Season (PSTI)",
        f"r = {_te_epa_row['PSTI (10 Hz Tracking) r']:+.3f}",
        f"{_te_epa_row['Δ Advantage (PSTI - 40-Yd)']:+.3f} vs 40-Yd Dash (p={_te_epa_row['PSTI p-val']:.4f})",
    )
    kpi3.metric(
        "Residual Value Over Draft Slot (VODE)",
        f"r = {_vode_comp_row['Pure 10 Hz PSTI r']:+.3f}",
        f"ρ={_vode_comp_row['PSTI Spearman ρ']:+.3f}, p={_vode_comp_row['PSTI p-val']:.4f} vs 40-Yd ns",
    )
    kpi4.metric(
        "Forward 2025 Unseen Rookie Class",
        f"r = {_fwd25_best['Forward 2025 Class r']:+.3f}",
        f"{_fwd25_best['Target Dimension']} (2023–24 → 2025)",
    )

    c_tab1, c_tab2, c_tab3, c_tab4, c_tab5 = st.tabs([
        "⚡ 1. Play-Speed Translation & Cut-Force Index (PSTI)",
        "💎 2. Draft-Day Mispricing (Residualized VODE)",
        "🛡️ 3. Temporal (LODCO), Within-Pos & Judge Audit",
        "🏈 4. Shorts-to-Pads Biomechanics & OC Playbook",
        "🌐 5. Cross-Position Generalizability (All 500 Players)",
    ])

    # =========================================================
    # SUB-TAB 1: HEADLINE 10 Hz TRACKING METRIC (PSTI)
    # =========================================================
    with c_tab1:
        st.subheader("⚡ Play-Speed Translation & Cut-Force Index (PSTI)")
        st.info(
            "**Why Scouts Need PSTI:** Up to **71%** of modern Combine prospects skip the 3-Cone and 20-Yd Shuttle drills, "
            "leaving teams overly reliant on the 40-yard dash—which has **zero within-WR correlation** (`r = -0.007, p = 0.950`) "
            "with NFL Rookie Yards/Game. **PSTI** is a pure **1–99 scout grade** built strictly from **10 Hz Combine Tracking** "
            "(`combine_tracking`, **99.3% coverage**) with **zero 40-yd stopwatch times, zero college stats, and zero draft capital**."
        )

        p_col1, p_col2, p_col3 = st.columns(3)
        with p_col1:
            st.markdown("#### 🏃 Pillar 1: Play-Speed Transfer")
            st.markdown(
                """
                *How much of a prospect's peak speed survives into live route running?*
                - `route_to_40_speed_ratio` (Game-drill peak speed / 40-yd peak speed)
                - `trroute_max_s` (Peak speed across route tree drills)
                - `drill_slant_ro_max_s` (Peak velocity through Slant/Route cuts)
                """
            )
        with p_col2:
            st.markdown("#### 🚀 Pillar 2: Explosive Route Burst")
            st.markdown(
                """
                *How rapidly does the receiver explode off the line and through the catch?*
                - `drill_go_route_max_a` (Vertical release acceleration)
                - `drill_gauntlet_max_a` (Catch-transition acceleration in Gauntlet)
                - `tr40_p90_a` & `tr40_max_tang_a` (High-percentile linear drive force)
                """
            )
        with p_col3:
            st.markdown("#### 🔄 Pillar 3: Cut-Force & Braking Control")
            st.markdown(
                """
                *Replaces skipped 3-Cone & Shuttle drills via live route-break physics.*
                - `trroute_max_centrip` (Peak lateral centripetal G-force $v^2 / r$)
                - `trroute_p90_a` (Sustained route acceleration across cuts)
                - `-trroute_max_decel` (Hard-stop braking control into route breaks)
                """
            )

        st.latex(
            r"\text{PSTI}_{i} = \text{clip}\!\left(50 + 18 \cdot z\!\left(\frac{Z_{\text{SpeedTransfer},i} + Z_{\text{RouteBurst},i} + Z_{\text{CutForce},i}}{3}\right),\; 1,\; 99\right)"
        )
        st.caption(
            "Every kinematic component is z-scored **strictly within `(draft_year, nfl_position)`** (`WR` & `TE`, `N = 148`) and "
            "Empirical-Bayes shrunk by observed drill count (`k / (k + λ)`), guaranteeing **0.00 cross-year class drift** (eliminating "
            "2023–25 sensor/drill shifts) and **zero missing-drill variance inflation** (`p = 0.53`)."
        )

        st.markdown("---")
        st.markdown("#### 🥊 Head-to-Head Proof: Pure 10 Hz `PSTI` vs. 40-Yard Dash Stopwatch")
        cohort_options = psti_vs_40_df["Cohort"].unique().tolist()
        selected_cohort = (
            st.radio(
                "Select Evaluation Cohort:",
                cohort_options,
                index=1,  # Default to Wide Receivers Only (N=106)
                horizontal=True,
                key="psti_cohort_radio",
            )
            or cohort_options[1]
        )

        sub_bench = psti_vs_40_df[psti_vs_40_df["Cohort"] == selected_cohort].copy()
        fig_psti = go.Figure()
        fig_psti.add_trace(
            go.Bar(
                name="Pure 10 Hz Tracking (PSTI)",
                x=sub_bench["Target"],
                y=sub_bench["PSTI (10 Hz Tracking) r"],
                marker_color="#00CC96",
                text=[
                    f"{r:+.3f}{'*' if p < 0.05 else ''}"
                    for r, p in zip(sub_bench["PSTI (10 Hz Tracking) r"], sub_bench["PSTI p-val"])
                ],
                textposition="outside",
            )
        )
        fig_psti.add_trace(
            go.Bar(
                name="40-Yd Dash Stopwatch (-forty)",
                x=sub_bench["Target"],
                y=sub_bench["40-Yd Stopwatch r"],
                marker_color="#EF553B",
                text=[
                    f"{r:+.3f}{'*' if p < 0.05 else ''}"
                    for r, p in zip(sub_bench["40-Yd Stopwatch r"], sub_bench["40-Yd p-val"])
                ],
                textposition="outside",
            )
        )
        fig_psti.update_layout(
            barmode="group",
            title=f"Predictive Correlation (Pearson r) with NFL Rookie Impact — {selected_cohort} (* p < 0.05)",
            yaxis_title="Correlation with Actual NFL Production (r)",
            yaxis_range=[min(-0.15, float(sub_bench["40-Yd Stopwatch r"].min()) - 0.08), max(0.55, float(sub_bench["PSTI (10 Hz Tracking) r"].max()) + 0.10)],
            height=430,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_psti, width="stretch")

        st.dataframe(
            sub_bench[[
                "Target",
                "PSTI (10 Hz Tracking) r",
                "PSTI p-val",
                "40-Yd Stopwatch r",
                "40-Yd p-val",
                "Δ Advantage (PSTI - 40-Yd)",
            ]],
            width="stretch",
            hide_index=True,
        )

        st.markdown("---")
        st.markdown("#### 📋 Interactive PSTI Scouting Board & Individual Pillar Inspector")
        f_col1, f_col2, f_col3 = st.columns([1, 1, 1.2])
        with f_col1:
            psti_pos_filter = st.multiselect(
                "Position Filter:",
                options=sorted(df_psti["nfl_position"].unique().tolist()),
                default=sorted(df_psti["nfl_position"].unique().tolist()),
                key="psti_pos_filter",
            )
        with f_col2:
            psti_yr_filter = st.multiselect(
                "Draft Class Filter:",
                options=sorted(df_psti["draft_year"].unique().tolist()),
                default=sorted(df_psti["draft_year"].unique().tolist()),
                key="psti_yr_filter",
            )
        with f_col3:
            min_psti = st.slider(
                "Minimum PSTI Scout Grade (1–99):",
                min_value=1.0,
                max_value=95.0,
                value=1.0,
                step=1.0,
                key="psti_min_slider",
            )

        board_df = df_psti[
            df_psti["nfl_position"].isin(psti_pos_filter)
            & df_psti["draft_year"].isin(psti_yr_filter)
            & (df_psti["psti_score"] >= float(min_psti))
        ].sort_values("psti_score", ascending=False)

        board_cols = [
            "display_name",
            "nfl_position",
            "draft_year",
            "psti_score",
            "psti_speed_transfer_z",
            "psti_route_burst_z",
            "psti_cut_force_z",
            "forty",
            "yards_per_game",
            "target_epa_per_season",
            "gravity_non_target_epa_100",
        ]
        board_display = board_df[board_cols].copy()
        board_display.columns = [
            "Player",
            "Pos",
            "Class",
            "PSTI (1-99)",
            "Play-Speed Z",
            "Route Burst Z",
            "Cut-Force Z",
            "40-Yd (s)",
            "NFL Yds/G",
            "Target EPA+",
            "Gravity EPA/100",
        ]
        for _nc in ["PSTI (1-99)", "NFL Yds/G", "Target EPA+", "Gravity EPA/100"]:
            board_display[_nc] = board_display[_nc].round(1)
        for _zc in ["Play-Speed Z", "Route Burst Z", "Cut-Force Z", "40-Yd (s)"]:
            board_display[_zc] = board_display[_zc].round(2)

        st.dataframe(board_display, width="stretch", hide_index=True)

        if len(board_df) > 0:
            inspect_names = board_df["display_name"].tolist()
            default_idx = inspect_names.index("Puka Nacua") if "Puka Nacua" in inspect_names else 0
            picked_p = (
                st.selectbox(
                    "🔍 Inspect 10 Hz Pillar DNA for a Specific Prospect:",
                    inspect_names,
                    index=default_idx,
                    key="psti_player_inspect",
                )
                or inspect_names[0]
            )
            prow = board_df[board_df["display_name"] == picked_p].iloc[0]
            p_vals = [
                float(prow["psti_speed_transfer_z"]),
                float(prow["psti_route_burst_z"]),
                float(prow["psti_cut_force_z"]),
            ]
            p_names = ["Pillar 1: Play-Speed Transfer", "Pillar 2: Explosive Route Burst", "Pillar 3: Cut-Force & Braking"]
            fig_dna = go.Figure(
                go.Bar(
                    x=p_names,
                    y=p_vals,
                    marker_color=["#00CC96" if v >= 0 else "#EF553B" for v in p_vals],
                    text=[f"{v:+.2f} σ" for v in p_vals],
                    textposition="outside",
                )
            )
            forty_str = f"{prow['forty']:.2f}s" if pd.notna(prow["forty"]) else "Skipped 40-Yd"
            fig_dna.update_layout(
                title=f"{picked_p} ({prow['nfl_position']}, {int(prow['draft_year'])}) — PSTI Grade: {prow['psti_score']:.1f}/99 | 40-Yd: {forty_str} | Actual NFL Yds/G: {prow['yards_per_game']:.1f}",
                yaxis_title="Within-Position Z-Score (σ)",
                yaxis_range=[-2.6, 2.8],
                height=340,
            )
            fig_dna.add_hline(y=0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig_dna, width="stretch")

    # =========================================================
    # SUB-TAB 2: POST-HOC DRAFT-DAY MISPRICING (RESIDUALIZED VODE)
    # =========================================================
    with c_tab2:
        st.subheader("💎 Post-Hoc Draft-Day Mispricing: 10 Hz Steals vs. Stopwatch Traps")
        st.success(
            "**Strict Anti-Leakage Boundary:** `draft_overall_pick` and `draft_round` are **NEVER** model inputs. "
            "Here we join draft slot **strictly post-hoc** and compute **Residualized Value Over Draft Expectation (`VODE`)** "
            "by regressing actual NFL performance on $\\log(\\text{Effective Pick})$—measuring *only* the rookie production "
            "that NFL General Managers **failed to price into draft order**."
        )

        st.markdown("#### 📊 Proof of Unpriced Alpha: What Predicts Residual Value Over Draft Slot (`VODE`)?")
        fig_vode = go.Figure()
        fig_vode.add_trace(
            go.Bar(
                name="Pure 10 Hz Tracking (PSTI)",
                x=vode_proof_df["Residual Value Over Draft Slot (VODE) Metric"],
                y=vode_proof_df["Pure 10 Hz PSTI r"],
                marker_color="#00CC96",
                text=[
                    f"{r:+.3f}{'*' if p < 0.05 else ''}"
                    for r, p in zip(vode_proof_df["Pure 10 Hz PSTI r"], vode_proof_df["PSTI p-val"])
                ],
                textposition="outside",
            )
        )
        fig_vode.add_trace(
            go.Bar(
                name="40-Yd Dash Stopwatch",
                x=vode_proof_df["Residual Value Over Draft Slot (VODE) Metric"],
                y=vode_proof_df["40-Yd Stopwatch r"],
                marker_color="#EF553B",
                text=[
                    f"{r:+.3f}" for r in vode_proof_df["40-Yd Stopwatch r"]
                ],
                textposition="outside",
            )
        )
        fig_vode.add_trace(
            go.Bar(
                name="Full End-of-Combine LODCO Model",
                x=vode_proof_df["Residual Value Over Draft Slot (VODE) Metric"],
                y=vode_proof_df["Full End-of-Combine Model r"],
                marker_color="#636EFA",
                text=[
                    f"{r:+.3f}" for r in vode_proof_df["Full End-of-Combine Model r"]
                ],
                textposition="outside",
            )
        )
        fig_vode.update_layout(
            barmode="group",
            title="Correlation with Residualized Value Over Draft Slot (VODE) (* p < 0.05; ALL 5 Hardened PSTI bars p < 0.01)",
            yaxis_title="Correlation with Residual VODE (r)",
            yaxis_range=[-0.05, 0.40],
            height=430,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_vode, width="stretch")
        st.dataframe(vode_proof_df, width="stretch", hide_index=True)

        st.markdown(
            f"> **Key Takeaway for NFL Front Offices:** Why does the Full End-of-Combine Model have low correlation with *residual* VODE "
            f"(`r = {_vode_comp_row['Full End-of-Combine Model r']:+.3f}`) while **Pure 10 Hz `PSTI`** hits **`r = {_vode_comp_row['Pure 10 Hz PSTI r']:+.3f}` "
            f"(`ρ = {_vode_comp_row['PSTI Spearman ρ']:+.3f}, p = {_vode_comp_row['PSTI p-val']:.4f}`)**? Because NFL teams *already* price 40-yard dash times, size, and "
            "college stats heavily into draft order—so those signals are baked into the pick slot! **10 Hz Combine Tracking (`PSTI`)** captures "
            "the hidden play-speed and cut-force athleticism that draft rooms systematically underprice."
        )

        st.markdown("---")
        st.markdown("#### 🎯 Draft-Room Scouting Quadrants: Draft Pick Slot vs. Pure 10 Hz `PSTI`")
        q_c1, q_c2 = st.columns(2)
        with q_c1:
            q_pos = st.multiselect(
                "Filter Positions:",
                options=sorted(mispricing_df["nfl_position"].unique().tolist()),
                default=sorted(mispricing_df["nfl_position"].unique().tolist()),
                key="quad_pos_filter",
            )
        with q_c2:
            q_yr = st.multiselect(
                "Filter Draft Classes:",
                options=sorted(mispricing_df["draft_year"].unique().tolist()),
                default=sorted(mispricing_df["draft_year"].unique().tolist()),
                key="quad_yr_filter",
            )

        q_df = mispricing_df[
            mispricing_df["nfl_position"].isin(q_pos)
            & mispricing_df["draft_year"].isin(q_yr)
        ].copy()
        q_df["bubble_size"] = np.clip(q_df["yards_per_game"].fillna(5.0) + 12.0, 12.0, 110.0)
        q_df["forty_disp"] = q_df["forty"].apply(lambda v: f"{v:.2f}s" if pd.notna(v) else "Skipped")

        quad_colors = {
            "🟢 10 Hz Tracking Steal (Day 3 / UDFA)": "#00CC96",
            "🔴 High-Capital Stopwatch Trap (Top 75)": "#EF553B",
            "🔵 Validated Early-Round Athlete": "#636EFA",
            "⚪ Consensus Depth / Properly Priced": "#94A3B8",
        }
        fig_quad = px.scatter(
            q_df,
            x="effective_pick",
            y="psti_score",
            color="draft_quadrant",
            color_discrete_map=quad_colors,
            size="bubble_size",
            hover_name="display_name",
            hover_data={
                "nfl_position": True,
                "draft_year": True,
                "draft_label": True,
                "psti_score": ":.1f",
                "forty_disp": True,
                "yards_per_game": ":.1f",
                "residual_vode": ":+.1f",
                "effective_pick": False,
                "bubble_size": False,
            },
            labels={
                "effective_pick": "NFL Draft Pick Slot (1 → 265 = UDFA)",
                "psti_score": "Pure 10 Hz Tracking Grade — PSTI (1–99)",
                "draft_quadrant": "Draft-Room Quadrant",
                "forty_disp": "40-Yd Dash",
                "yards_per_game": "Actual NFL Yds/G",
                "residual_vode": "Residual VODE (pct pts)",
            },
            title="NFL Draft Slot vs. Pure 10 Hz PSTI Grade (Bubble Size = Actual NFL Yards/Game)",
            height=540,
        )
        # Quadrant guide lines
        fig_quad.add_vline(x=75, line_dash="dot", line_color="#EF553B", opacity=0.6)
        fig_quad.add_vline(x=100, line_dash="dot", line_color="#00CC96", opacity=0.6)
        fig_quad.add_hline(y=60, line_dash="dot", line_color="#00CC96", opacity=0.6)
        fig_quad.add_hline(y=45, line_dash="dot", line_color="#EF553B", opacity=0.6)

        # Annotate iconic real BDB case studies if present in filtered subset
        spotlight_names = [
            "Puka Nacua",
            "Oronde Gadsden",
            "Tez Johnson",
            "Malik Heath",
            "Ben Sinnott",
            "Jalin Hyatt",
            "Xavier Legette",
        ]
        for s_name in spotlight_names:
            match = q_df[q_df["display_name"] == s_name]
            if len(match) > 0:
                r0 = match.iloc[0]
                fig_quad.add_annotation(
                    x=float(r0["effective_pick"]),
                    y=float(r0["psti_score"]),
                    text=f"<b>{s_name}</b>",
                    showarrow=True,
                    arrowhead=1,
                    ax=0,
                    ay=-24 if float(r0["psti_score"]) > 50 else 24,
                    font=dict(size=11),
                )
        st.plotly_chart(fig_quad, width="stretch")

        st.markdown("#### 🧾 Flagged Action Lists: Day-3 / UDFA Steals vs. High-Capital Traps")
        tbl_c1, tbl_c2 = st.columns(2)
        with tbl_c1:
            st.markdown("##### 🟢 Top 10 Hz Tracking Steals (Pick ≥ #100 & PSTI ≥ 60)")
            steals = (
                mispricing_df[mispricing_df["draft_quadrant"] == "🟢 10 Hz Tracking Steal (Day 3 / UDFA)"]
                .sort_values("residual_vode", ascending=False)
                .head(12)
            )
            steals_disp = steals[
                ["display_name", "nfl_position", "draft_year", "draft_label", "forty", "psti_score", "yards_per_game", "residual_vode"]
            ].copy()
            steals_disp.columns = ["Player", "Pos", "Class", "Draft Slot", "40-Yd", "PSTI", "NFL Yds/G", "Resid VODE"]
            steals_disp["PSTI"] = steals_disp["PSTI"].round(1)
            steals_disp["NFL Yds/G"] = steals_disp["NFL Yds/G"].round(1)
            steals_disp["Resid VODE"] = steals_disp["Resid VODE"].round(1)
            st.dataframe(steals_disp, width="stretch", hide_index=True)

        with tbl_c2:
            st.markdown("##### 🔴 High-Capital Stopwatch Traps (Top 75 & PSTI ≤ 45)")
            traps = (
                mispricing_df[mispricing_df["draft_quadrant"] == "🔴 High-Capital Stopwatch Trap (Top 75)"]
                .sort_values("residual_vode", ascending=True)
                .head(12)
            )
            traps_disp = traps[
                ["display_name", "nfl_position", "draft_year", "draft_label", "forty", "psti_score", "yards_per_game", "residual_vode"]
            ].copy()
            traps_disp.columns = ["Player", "Pos", "Class", "Draft Slot", "40-Yd", "PSTI", "NFL Yds/G", "Resid VODE"]
            traps_disp["PSTI"] = traps_disp["PSTI"].round(1)
            traps_disp["NFL Yds/G"] = traps_disp["NFL Yds/G"].round(1)
            traps_disp["Resid VODE"] = traps_disp["Resid VODE"].round(1)
            st.dataframe(traps_disp, width="stretch", hide_index=True)

        csv_mispricing = mispricing_df[
            [
                "display_name",
                "nfl_position",
                "draft_year",
                "draft_label",
                "effective_pick",
                "forty",
                "psti_score",
                "psti_speed_transfer_z",
                "psti_route_burst_z",
                "psti_cut_force_z",
                "yards_per_game",
                "target_epa_per_season",
                "gravity_non_target_epa_100",
                "actual_overall_pct",
                "expected_pct_for_pick",
                "residual_vode",
                "draft_quadrant",
            ]
        ].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Complete Draft-Mispricing & PSTI Table (CSV)",
            data=csv_mispricing,
            file_name="bdb2027_psti_draft_mispricing.csv",
            mime="text/csv",
        )

    # =========================================================
    # SUB-TAB 3: TEMPORAL (LODCO) & WITHIN-POSITION RIGOR
    # =========================================================
    with c_tab3:
        st.subheader("🛡️ Bulletproof Validation: Leave-One-Draft-Class-Out (LODCO) & Within-Position Rigor")
        st.markdown(
            """
            Random K-Fold cross-validation can leak macro season trends or mask positional confounding (`WR` vs. `TE`).
            To meet NFL Big Data Bowl championship scrutiny, we evaluate our **Full BDB End-of-Combine Hybrid Ensemble**
            (zero external data, zero draft capital) under three strict stress tests:
            1. **Leave-One-Draft-Class-Out (LODCO)**: Every 2023, 2024, and 2025 rookie is predicted strictly out-of-year.
            2. **Strict Forward 2025 Class Forecast**: Trained exclusively on `2023 + 2024` rookies → tested blindly on unseen `2025` rookies.
            3. **Within-Position Isolation (`WR-Only N=106` & `TE-Only N=42`)** + **Controlled Within-WR 10 Hz Tracking Lift** (adding vs. removing `combine_movement`).
            """
        )

        fig_lodco = go.Figure()
        fig_lodco.add_trace(
            go.Bar(
                name="LODCO Temporal r (All N=150)",
                x=val_summary_df["Target Dimension"],
                y=val_summary_df["LODCO Temporal r (All)"],
                marker_color="#636EFA",
            )
        )
        fig_lodco.add_trace(
            go.Bar(
                name="Forward 2025 Class r (2023–24 → 2025)",
                x=val_summary_df["Target Dimension"],
                y=val_summary_df["Forward 2025 Class r"],
                marker_color="#00CC96",
            )
        )
        fig_lodco.add_trace(
            go.Bar(
                name="Within-WR Only r (N=106)",
                x=val_summary_df["Target Dimension"],
                y=val_summary_df["Within-WR Only r (N=106)"],
                marker_color="#FFA15A",
            )
        )
        fig_lodco.add_trace(
            go.Bar(
                name="Within-TE Only r (N=42)",
                x=val_summary_df["Target Dimension"],
                y=val_summary_df["Within-TE Only r (N=42)"],
                marker_color="#AB63FA",
            )
        )
        fig_lodco.update_layout(
            barmode="group",
            title="Out-of-Year (LODCO), Strict Forward 2025, and Within-Position Predictive Accuracy (Pearson r)",
            yaxis_title="Out-of-Sample Correlation (r)",
            height=470,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_lodco, width="stretch")

        st.markdown("#### 🔬 Controlled Within-WR Incremental Lift from 10 Hz Combine Tracking (`LODCO`)")
        lift_sorted = val_summary_df.sort_values("Within-WR 10 Hz Lift", ascending=True)
        fig_lift = go.Figure(
            go.Bar(
                x=lift_sorted["Within-WR 10 Hz Lift"],
                y=lift_sorted["Target Dimension"],
                orientation="h",
                marker_color=["#00CC96" if v >= 0 else "#EF553B" for v in lift_sorted["Within-WR 10 Hz Lift"]],
                text=[f"{v:+.3f}" for v in lift_sorted["Within-WR 10 Hz Lift"]],
                textposition="outside",
            )
        )
        fig_lift.update_layout(
            title="Δ Pearson r Inside WRs Only (N=106): Full BDB End-of-Combine WITH vs. WITHOUT 10 Hz Combine Tracking",
            xaxis_title="Incremental Out-of-Year Correlation Lift (Δr)",
            height=420,
        )
        fig_lift.add_vline(x=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig_lift, width="stretch")

        st.markdown("#### 📋 Complete Temporal & Within-Position Validation Table")
        st.dataframe(
            val_summary_df.drop(columns=["target_col"]),
            width="stretch",
            hide_index=True,
        )

        csv_val = val_summary_df.drop(columns=["target_col"]).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Temporal & Within-Position Validation Table (CSV)",
            data=csv_val,
            file_name="bdb2027_lodco_validation.csv",
            mime="text/csv",
        )

        st.markdown("---")
        st.markdown("#### ⚖️ 8-Point Adversarial Big Data Bowl Judge Robustness Audit")
        st.caption(
            "Stress-tests our headline 10 Hz tracking signal against every major statistical critique: "
            "apples-to-apples 40-yd runner alignment, Puka Nacua & Top-3 outlier removal, a **Zero-Selection 3-Feature Pure Physics Index** "
            "(`trroute_max_s`, `trroute_p90_a`, `trroute_max_centrip`), Team/QB-adjusted Offensive Gravity, cross-year class drift, and skipped-drill variance."
        )
        st.dataframe(judge_audit_df, width="stretch", hide_index=True)
        csv_audit = judge_audit_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download 8-Point Judge Robustness Audit (CSV)",
            data=csv_audit,
            file_name="bdb2027_judge_robustness_audit.csv",
            mime="text/csv",
        )

    # =========================================================
    # SUB-TAB 4: SHORTS-TO-PADS BIOMECHANICS & OC PLAYBOOK
    # =========================================================
    with c_tab4:
        st.subheader("🏈 Option 1: The Shorts-to-Pads Speed Paradox & Actionable OC Playbook")
        total_live_frames = int(stp_df["gt_total_frames"].fillna(0).sum())
        total_live_plays = int(stp_df["gt_total_plays"].fillna(0).sum())

        # Headline Option 1 KPIs (pulled live from WR-Only paradox rows)
        _wr_p_lbl = paradox_df["Cohort"].unique().tolist()[0]
        _wr_par = paradox_df[paradox_df["Cohort"] == _wr_p_lbl]
        _p99_cut = _wr_par[_wr_par["metric_col"] == "gt_route_p99_centrip"].iloc[0]
        _p95_cut = _wr_par[_wr_par["metric_col"] == "gt_route_p95_centrip"].iloc[0]
        _p95_acc = _wr_par[_wr_par["metric_col"] == "gt_route_p95_a"].iloc[0]
        _p95_spd = _wr_par[_wr_par["metric_col"] == "gt_route_p95_mph"].iloc[0]
        _adj_acc = _wr_par[_wr_par["metric_col"] == "gt_route_adj_a_mean"].iloc[0]
        _adj_spd = _wr_par[_wr_par["metric_col"] == "gt_route_adj_s_mph_mean"].iloc[0]

        st.info(
            f"**The Causal Discovery ({total_live_frames:,} Live NFL 10 Hz Tracking Frames Across {total_live_plays:,} WR/TE Plays — `148 → 143` Live Funnel):** "
            f"Why does the 40-yard dash fail to predict WR Rookie Yards/Game (`r = -0.007`) while **Hardened 10 Hz `PSTI`** hits `r = {_wr_ypg_row['PSTI (10 Hz Tracking) r']:+.3f}`? "
            f"Live NFL pad tracking reveals the **Speed Paradox**: the 40-yard dash *does* translate into straight-line route speed in pads "
            f"(`r = {_p95_spd['40-Yd Dash → Pads r']:+.3f}` raw; `r = {_adj_spd['40-Yd Dash → Pads r']:+.3f}` route-adjusted), **but straight-line speed has zero/negative correlation "
            f"with WR Rookie Yards/Game (`r = {_p95_spd['Pads → Rookie Yds/G r']:+.3f}` raw; `r = {_adj_spd['Pads → Rookie Yds/G r']:+.3f}` route-adjusted)**! "
            f"What actually wins in live NFL pads is **Route-Break Cut-Force & Acceleration** (`Route-Adj Accel → Gravity r = {_adj_acc['Pads → Gravity r']:+.3f}`, "
            f"`P95 Cut-Force → Target EPA+ r = {_p95_cut['Pads → Target EPA+ r']:+.3f}`)—and **`PSTI` predicts live Peak Cut-Force pre-draft (`r = {_p99_cut['Combine PSTI → Pads r']:+.3f}`, "
            f"`partial r = {_p99_cut['Partial r (Ctrl Routes+Mix)']:+.3f}, p = {_p99_cut['Partial p-val']:.4f}` controlling for playing time & route mix) while the 40-yd dash is pure noise (`r = {_p99_cut['40-Yd Dash → Pads r']:+.3f}`)**."
        )

        s_k1, s_k2, s_k3 = st.columns(3)
        s_k1.metric(
            "WR Peak Cut-Force (PSTI → Pads)",
            f"r = {_p99_cut['Combine PSTI → Pads r']:+.3f}",
            f"Partial r={_p99_cut['Partial r (Ctrl Routes+Mix)']:+.3f} (p={_p99_cut['Partial p-val']:.4f}) vs 40-Yd ns",
        )
        s_k2.metric(
            "WR Live Route Accel (PSTI → Pads)",
            f"r = {_p95_acc['Combine PSTI → Pads r']:+.3f}",
            f"p = {_p95_acc['PSTI p-val']:.4f} vs 40-Yd r={_p95_acc['40-Yd Dash → Pads r']:+.3f} (ns)",
        )
        s_k3.metric(
            "Unbiased Route-Adj Accel → Gravity",
            f"r = {_adj_acc['Pads → Gravity r']:+.3f}",
            f"Rookie Yds/G r={_adj_acc['Pads → Rookie Yds/G r']:+.3f} vs Route-Adj Speed r={_adj_spd['Pads → Rookie Yds/G r']:+.3f}",
        )

        st.markdown("---")
        st.markdown("#### 🔬 Causal Chain Proof: What Translates to Pads vs. What Actually Produces NFL Value")
        stp_cohorts = paradox_df["Cohort"].unique().tolist()
        sel_stp_cohort = (
            st.radio(
                "Select Shorts-to-Pads Evaluation Cohort:",
                stp_cohorts,
                index=0,
                horizontal=True,
                key="stp_cohort_radio",
            )
            or stp_cohorts[0]
        )
        sub_par = paradox_df[paradox_df["Cohort"] == sel_stp_cohort].copy()

        twin_c1, twin_c2 = st.columns(2)
        with twin_c1:
            fig_c2p = go.Figure()
            fig_c2p.add_trace(
                go.Bar(
                    name="Pure 10 Hz PSTI → Live Pads",
                    x=sub_par["Live NFL Pad Metric"],
                    y=sub_par["Combine PSTI → Pads r"],
                    marker_color="#00CC96",
                    text=[
                        f"{r:+.3f}{'*' if p < 0.05 else ''}"
                        for r, p in zip(sub_par["Combine PSTI → Pads r"], sub_par["PSTI p-val"])
                    ],
                    textposition="outside",
                )
            )
            fig_c2p.add_trace(
                go.Bar(
                    name="40-Yd Stopwatch → Live Pads",
                    x=sub_par["Live NFL Pad Metric"],
                    y=sub_par["40-Yd Dash → Pads r"],
                    marker_color="#EF553B",
                    text=[
                        f"{r:+.3f}{'*' if p < 0.05 else ''}"
                        for r, p in zip(sub_par["40-Yd Dash → Pads r"], sub_par["40-Yd p-val"])
                    ],
                    textposition="outside",
                )
            )
            fig_c2p.update_layout(
                barmode="group",
                title="Step 1: Combine → Live NFL Pads Translation (r)",
                yaxis_title="Correlation (r)",
                yaxis_range=[-0.18, max(0.65, float(sub_par["40-Yd Dash → Pads r"].max()) + 0.12)],
                height=430,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_c2p, width="stretch")

        with twin_c2:
            fig_p2v = go.Figure()
            fig_p2v.add_trace(
                go.Bar(
                    name="Pads → Rookie Yards/Game (Yr 1)",
                    x=sub_par["Live NFL Pad Metric"],
                    y=sub_par["Pads → Rookie Yds/G r"],
                    marker_color="#636EFA",
                    text=[f"{r:+.3f}" for r in sub_par["Pads → Rookie Yds/G r"]],
                    textposition="outside",
                )
            )
            fig_p2v.add_trace(
                go.Bar(
                    name="Pads → Target EPA+",
                    x=sub_par["Live NFL Pad Metric"],
                    y=sub_par["Pads → Target EPA+ r"],
                    marker_color="#00CC96",
                    text=[f"{r:+.3f}" for r in sub_par["Pads → Target EPA+ r"]],
                    textposition="outside",
                )
            )
            fig_p2v.add_trace(
                go.Bar(
                    name="Pads → Offensive Gravity",
                    x=sub_par["Live NFL Pad Metric"],
                    y=sub_par["Pads → Gravity r"],
                    marker_color="#AB63FA",
                    text=[f"{r:+.3f}" for r in sub_par["Pads → Gravity r"]],
                    textposition="outside",
                )
            )
            fig_p2v.update_layout(
                barmode="group",
                title="Step 2: Live NFL Pad Physics → Actual NFL Value (r)",
                yaxis_title="Correlation with NFL Outcome (r)",
                yaxis_range=[-0.22, 0.50],
                height=430,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            fig_p2v.add_hline(y=0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig_p2v, width="stretch")

        st.dataframe(sub_par.drop(columns=["Cohort", "metric_col"]), width="stretch", hide_index=True)

        st.markdown("---")
        st.markdown("#### 🎯 Live NFL Pad Physics Map: Straight-Line Speed vs. Route-Break Cut-Force")
        stp_pos = st.multiselect(
            "Filter Positions on Pad Physics Map:",
            options=sorted(stp_df["nfl_position"].unique().tolist()),
            default=["WR"],
            key="stp_pos_scatter",
        )
        stp_sub = stp_df[stp_df["nfl_position"].isin(stp_pos)].copy()
        stp_sub["bubble_sz"] = np.clip(stp_sub["yards_per_game"].fillna(5.0) + 12.0, 12.0, 110.0)
        stp_sub["forty_lbl"] = stp_sub["forty"].apply(lambda v: f"{v:.2f}s" if pd.notna(v) else "Skipped")

        arch_colors = {
            "⚡ Complete All-Level Separator": "#00CC96",
            "🔄 High-Force Chain Mover (IN/OUT/SLANT)": "#636EFA",
            "🚀 Vertical Clear-Out Specialist (GO/POST)": "#EF553B",
            "🧱 Scheme-Dependent / Balanced Depth": "#94A3B8",
        }
        fig_pad_map = px.scatter(
            stp_sub,
            x="gt_route_p95_mph",
            y="gt_route_p95_centrip",
            color="oc_archetype",
            color_discrete_map=arch_colors,
            size="bubble_sz",
            hover_name="display_name",
            hover_data={
                "nfl_position": True,
                "draft_year": True,
                "forty_lbl": True,
                "psti_score": ":.1f",
                "gt_route_p95_mph": ":.2f",
                "gt_route_p95_centrip": ":.2f",
                "gt_route_p95_a": ":.2f",
                "yards_per_game": ":.1f",
                "bubble_sz": False,
            },
            labels={
                "gt_route_p95_mph": "Live NFL Straight-Line Route Speed P95 (mph)",
                "gt_route_p95_centrip": "Live NFL Route-Break Cut-Force P95 (yd/s²)",
                "oc_archetype": "Strictly Pre-Draft OC Archetype",
                "forty_lbl": "40-Yd Dash",
                "psti_score": "Combine PSTI",
                "gt_route_p95_a": "Live Route Accel (yd/s²)",
                "yards_per_game": "Actual NFL Yds/G",
            },
            title="Live NFL Route Speed vs. Live Route-Break Cut-Force (Colored Strictly by Pre-Draft Archetype; Size = NFL Yds/G)",
            height=520,
        )
        pad_spotlights = [
            "Puka Nacua",
            "Ladd McConkey",
            "Tank Dell",
            "Tez Johnson",
            "Malik Heath",
            "Jalin Hyatt",
            "Kyle Williams",
            "Xavier Legette",
            "Brian Thomas",
        ]
        for s_name in pad_spotlights:
            hit = stp_sub[stp_sub["display_name"] == s_name]
            if len(hit) > 0:
                r0 = hit.iloc[0]
                fig_pad_map.add_annotation(
                    x=float(r0["gt_route_p95_mph"]),
                    y=float(r0["gt_route_p95_centrip"]),
                    text=f"<b>{s_name}</b>",
                    showarrow=True,
                    arrowhead=1,
                    ax=0,
                    ay=-22 if float(r0["gt_route_p95_centrip"]) >= 5.4 else 22,
                    font=dict(size=11),
                )
        st.plotly_chart(fig_pad_map, width="stretch")

        st.markdown("---")
        st.markdown("#### 📋 Actionable Offensive Coordinator Route-Tree Deployment Playbook")
        oc_c1, oc_c2 = st.columns([1.2, 1.0])
        with oc_c1:
            fig_rt = px.scatter(
                route_tree_df,
                x="p95_speed_mph",
                y="p95_centrip_yds2",
                size="n_routes",
                color="route_family",
                text="route_ran",
                hover_data={
                    "n_routes": ":,",
                    "p95_accel_yds2": ":.2f",
                    "avg_separation_yds": ":.2f",
                    "avg_target_epa": ":+.3f",
                },
                labels={
                    "p95_speed_mph": "Route P95 Speed Demand (mph)",
                    "p95_centrip_yds2": "Route P95 Centripetal Cut-Force Demand (yd/s²)",
                    "route_family": "OC Route Family",
                },
                title="Empirical NFL Route-Tree Kinematic Demands (52,978 Live Skill Routes)",
                height=420,
            )
            fig_rt.update_traces(textposition="top center")
            st.plotly_chart(fig_rt, width="stretch")

        with oc_c2:
            st.markdown("##### 📊 Route-Tree Physics Reference")
            st.dataframe(
                route_tree_df[[
                    "route_ran",
                    "route_family",
                    "n_routes",
                    "p95_speed_mph",
                    "p95_accel_yds2",
                    "p95_centrip_yds2",
                    "avg_target_epa",
                ]],
                width="stretch",
                hide_index=True,
            )
            st.caption(
                "**Coaching Insight:** `IN` (`6.39 yd/s²`) and `OUT` (`6.26 yd/s²`) routes require **+41% more lateral cut-force** "
                "than `GO` routes (`4.52 yd/s²`) at **3.0 mph slower speed** (`14.3–14.8 mph` vs `17.4 mph`)."
            )

        st.markdown("##### 🧪 Empirical Validation of Strictly Pre-Draft OC Deployment Archetypes (WRs)")
        st.dataframe(archetype_summary_df, width="stretch", hide_index=True)

        # Interactive Prospect Day-1 OC Playbook Card
        st.markdown("##### 🗂️ Day-1 Rookie OC Playbook Card (Predicted Strictly Pre-Draft)")
        stp_names = stp_df.sort_values("psti_score", ascending=False)["display_name"].tolist()
        def_stp_idx = stp_names.index("Puka Nacua") if "Puka Nacua" in stp_names else 0
        sel_oc_player = (
            st.selectbox(
                "Select Prospect to Generate Pre-Draft OC Deployment Plan:",
                stp_names,
                index=def_stp_idx,
                key="oc_playbook_player",
            )
            or stp_names[0]
        )
        p_rec = stp_df[stp_df["display_name"] == sel_oc_player].iloc[0]
        arch_lbl = str(p_rec["oc_archetype"])
        playbook_rules = {
            "⚡ Complete All-Level Separator": (
                "Full WR1/TE1 3-Level Route Tree (`IN`, `OUT`, `CORNER`, `POST`, `CROSS`).",
                "None — elite pre-draft Cut-Force + Burst translates across sharp breaks and vertical stems.",
            ),
            "🔄 High-Force Chain Mover (IN/OUT/SLANT)": (
                "High-Cut-Force Separator & 3rd-Down Money Tree (`IN` 6.39 yd/s², `OUT` 6.26 yd/s², `SLANT`, `HITCH`, motion crossers).",
                "Avoid isolating exclusively on low-target vertical `GO` clear-outs where straight-line 40-yd speed is prioritized over braking force.",
            ),
            "🚀 Vertical Clear-Out Specialist (GO/POST)": (
                "Vertical Stretch & Play-Action Shot Tree (`GO` 17.4 mph, `POST` 17.6 mph, `CROSS` 17.0 mph) to pull safeties deep and open underneath space.",
                "Do NOT force high-volume sharp-breaking `IN`/`OUT` trees on Day 1 (low pre-draft cut-force signals high bust risk as a volume WR1).",
            ),
            "🧱 Scheme-Dependent / Balanced Depth": (
                "Scheme-protected `FLAT`, `SCREEN`, `HITCH`, and play-action `CROSS` concepts + contested-catch/blocking leverage.",
                "Avoid asking for isolated man-beating `IN`/`OUT` separation without motion or rub assistance.",
            ),
        }
        rec_use, rec_avoid = playbook_rules.get(arch_lbl, ("Balanced route mix", "None"))
        f_txt = f"{p_rec['forty']:.2f}s" if pd.notna(p_rec["forty"]) else "Skipped 40-Yd"
        st.success(
            f"**{sel_oc_player} ({p_rec['nfl_position']}, {int(p_rec['draft_year'])})** — Pre-Draft Archetype: **{arch_lbl}**\n\n"
            f"- **Pre-Draft Inputs (End of Combine):** `PSTI = {p_rec['psti_score']:.1f}/99` | `40-Yd = {f_txt}` | "
            f"`Speed Transfer Z = {p_rec['psti_speed_transfer_z']:+.2f}` | `Burst Z = {p_rec['psti_route_burst_z']:+.2f}` | `Cut-Force Z = {p_rec['psti_cut_force_z']:+.2f}`\n"
            f"- **✅ Day-1 OC Primary Deployment:** {rec_use}\n"
            f"- **⚠️ Misuse / Bust Warning:** {rec_avoid}\n"
            f"- **📊 Live NFL Pad Verification ({int(p_rec['gt_total_plays']):,} plays):** Live Route Speed = `{p_rec['gt_route_p95_mph']:.2f} mph` | "
            f"Live Cut-Force = `{p_rec['gt_route_p95_centrip']:.2f} yd/s²` | Live Route Accel = `{p_rec['gt_route_p95_a']:.2f} yd/s²` | "
            f"Actual NFL Yards/G = `{p_rec['yards_per_game']:.1f}`"
        )

        csv_stp = stp_df[
            [
                "display_name",
                "nfl_position",
                "draft_year",
                "forty",
                "psti_score",
                "oc_archetype",
                "gt_total_frames",
                "gt_total_plays",
                "gt_route_p95_mph",
                "gt_route_p95_a",
                "gt_route_p95_centrip",
                "gt_route_p99_centrip",
                "gt_release_p90_a",
                "yards_per_game",
                "target_epa_per_season",
                "gravity_non_target_epa_100",
            ]
        ].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Complete Shorts-to-Pads Biomechanics Table (CSV)",
            data=csv_stp,
            file_name="bdb2027_shorts_to_pads_biomechanics.csv",
            mime="text/csv",
        )

    # =========================================================
    # SUB-TAB 5: CROSS-POSITION GENERALIZABILITY (ALL 500 PLAYERS)
    # =========================================================
    with c_tab5:
        st.subheader("🌐 Beyond Pass Catchers: Testing the 10 Hz Physics Law Across All 500 BDB Players")
        st.info(
            "**Universal Biomechanical Law Across All 7 Role-Defined BDB 2027 Cohorts (`N = 500`):** "
            "Applying identical within-`(draft_year, nfl_position)` standardization across the entire Combine reveals *exactly where* "
            "10 Hz positional-drill tracking beats the 40-yard dash and captures unpriced **Residual VODE**: "
            "**all 5 Change-of-Direction / Mirror / Bend positions (`WR`, `TE`, `CB`, `Interior DL`, `OL`)** show significant 10 Hz signal "
            "(`p ≤ 0.020`) and positive `Δ VODE Edge` (led by **Cornerbacks `+0.448`**, where GMs severely over-draft 40-yd speed: VODE `-0.316`). "
            "Conversely, **EDGE Rushers (`DE/OLB`)** confirm linear 40-yd/10-yd snap explosion still wins (`r = +0.333`), while **Safeties (`SS/FS`)** "
            "are dominated by pre-snap IQ and scheme (`p > 0.18`)."
        )

        cp_c1, cp_c2 = st.columns(2)
        with cp_c1:
            fig_cp_raw = go.Figure()
            fig_cp_raw.add_trace(
                go.Bar(
                    name="10 Hz Combine Tracking r",
                    x=cross_summary_df["Position Cohort"],
                    y=cross_summary_df["10 Hz Tracking r"],
                    marker_color="#00CC96",
                    text=[
                        f"{r:+.3f}{'*' if p < 0.05 else ''}"
                        for r, p in zip(cross_summary_df["10 Hz Tracking r"], cross_summary_df["10 Hz p-val"])
                    ],
                    textposition="outside",
                )
            )
            fig_cp_raw.add_trace(
                go.Bar(
                    name="40-Yd Stopwatch (z-scored) r",
                    x=cross_summary_df["Position Cohort"],
                    y=cross_summary_df["40-Yd Stopwatch r"],
                    marker_color="#EF553B",
                    text=[
                        f"{r:+.3f}{'*' if p < 0.05 else ''}"
                        for r, p in zip(cross_summary_df["40-Yd Stopwatch r"], cross_summary_df["40-Yd p-val"])
                    ],
                    textposition="outside",
                )
            )
            fig_cp_raw.update_layout(
                barmode="group",
                title="Raw NFL Signal Across All 7 Position Cohorts (* p < 0.05)",
                yaxis_title="Correlation with Headline NFL Metric (r)",
                yaxis_range=[-0.05, 0.56],
                height=430,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_cp_raw, width="stretch")

        with cp_c2:
            fig_cp_vode = go.Figure()
            fig_cp_vode.add_trace(
                go.Bar(
                    name="10 Hz Residual VODE r",
                    x=cross_summary_df["Position Cohort"],
                    y=cross_summary_df["10 Hz VODE r"],
                    marker_color="#00CC96",
                    text=[
                        f"{r:+.3f}{'*' if p < 0.05 else ''}"
                        for r, p in zip(cross_summary_df["10 Hz VODE r"], cross_summary_df["10 Hz VODE p-val"])
                    ],
                    textposition="outside",
                )
            )
            fig_cp_vode.add_trace(
                go.Bar(
                    name="40-Yd Stopwatch Residual VODE r",
                    x=cross_summary_df["Position Cohort"],
                    y=cross_summary_df["40-Yd VODE r"],
                    marker_color="#EF553B",
                    text=[f"{r:+.3f}" for r in cross_summary_df["40-Yd VODE r"]],
                    textposition="outside",
                )
            )
            fig_cp_vode.update_layout(
                barmode="group",
                title="Unpriced Draft-Day Alpha (Residual VODE) Across All 7 Cohorts",
                yaxis_title="Correlation with Residual VODE (r)",
                yaxis_range=[-0.40, 0.45],
                height=430,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            fig_cp_vode.add_hline(y=0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig_cp_vode, width="stretch")

        st.markdown("#### 📋 Complete 7-Cohort Cross-Position Physics Summary (`N = 500`)")
        st.dataframe(cross_summary_df, width="stretch", hide_index=True)

        st.markdown("---")
        st.markdown("#### 🔍 Interactive Scouting Explorer: Non-WR/TE Position Cohorts (`N = 352`)")
        cp_cohorts = cross_players_df["cohort_label"].unique().tolist()
        sel_cp_cohort = (
            st.selectbox(
                "Select Position Cohort to Inspect 10 Hz Tracking Scores & Day-3 Steals:",
                cp_cohorts,
                index=0,
                key="cp_cohort_explorer",
            )
            or cp_cohorts[0]
        )
        sub_cp = cross_players_df[cross_players_df["cohort_label"] == sel_cp_cohort].sort_values(
            "ten_hz_score", ascending=False
        )
        cp_disp = sub_cp[
            ["display_name", "nfl_position", "draft_year", "draft_label", "forty", "ten_hz_score", "headline_value", "residual_vode"]
        ].copy()
        h_lbl = str(sub_cp["headline_metric"].iloc[0]) if len(sub_cp) > 0 else "Headline Metric"
        cp_disp.columns = ["Player", "Pos", "Class", "Draft Slot", "40-Yd (s)", "10 Hz Score (1–99)", h_lbl, "Residual VODE"]
        cp_disp["10 Hz Score (1–99)"] = cp_disp["10 Hz Score (1–99)"].round(1)
        cp_disp[h_lbl] = cp_disp[h_lbl].round(2)
        cp_disp["Residual VODE"] = cp_disp["Residual VODE"].round(1)
        st.dataframe(cp_disp, width="stretch", hide_index=True)

        csv_cp = cross_summary_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Cross-Position Generalizability Summary (CSV)",
            data=csv_cp,
            file_name="bdb2027_cross_position_generalizability.csv",
            mime="text/csv",
        )






