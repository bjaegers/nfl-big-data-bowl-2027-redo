"""
Build Public College Career Statistics Table (`college_career_stats`)
=====================================================================
Pulls free, publicly available SportsDataverse (`cfbfastR`) Parquet releases:
  - https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_receiving
  - https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_team_box
  - https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_recruits

Strictly enforces End-of-Combine temporal integrity (`college_season < draft_year`)
so zero post-Combine / NFL lookahead information enters the table.
Writes `college_career_stats` into both `nfl_data.duckdb` and `nfl_data_lite.duckdb`.
"""

import os
import re
import urllib.request
import duckdb
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
FULL_DB = os.path.join(ROOT_DIR, "nfl_data.duckdb")
LITE_DB = os.path.join(ROOT_DIR, "nfl_data_lite.duckdb")
DEFAULT_CACHE_DIR = r"C:\Users\bobby\.gemini\antigravity\brain\ebcbf05d-48b6-4a2b-8bd3-c3ff5133c479\scratch\cfb_raw"


def normalize_name(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = name.lower().strip()
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", s)
    s = re.sub(r"[^a-z0-9 ]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# Common college-name aliases between NFL players table and ESPN pos_team
COLLEGE_ALIASES = {
    "louisiana state": "lsu",
    "southern california": "usc",
    "brigham young": "byu",
    "southern methodist": "smu",
    "texas christian": "tcu",
    "central florida": "ucf",
    "miami": "miami",
    "miami (fl)": "miami",
    "miami (oh)": "miami (oh)",
    "north carolina state": "nc state",
    "mississippi": "ole miss",
    "alabama-birmingham": "uab",
    "texas-san antonio": "utsa",
    "texas-el paso": "utep",
    "nevada-las vegas": "unlv",
    "massachusetts": "umass",
    "connecticut": "uconn",
    "pittsburgh": "pitt",
    "california": "cal",
    "bowling green state": "bowling green",
    "appalachian state": "app state",
    "louisiana-lafayette": "louisiana",
    "florida international": "fiu",
    "florida atlantic": "fau",
    "middle tennessee state": "middle tennessee",
    "san jose state": "san jose state",
    "pennsylvania state": "penn state",
}


def normalize_school(s: str) -> str:
    if not isinstance(s, str):
        return ""
    t = s.lower().strip()
    t = t.replace("é", "e").replace("'", "").replace(".", "")
    t = COLLEGE_ALIASES.get(t, t)
    return t


def ensure_parquets(cache_dir: str):
    os.makedirs(cache_dir, exist_ok=True)
    base = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
    files = (
        [(f"{base}/espn_cfb_receiving/cfb_receiving_{yr}.parquet", f"cfb_receiving_{yr}.parquet") for yr in range(2018, 2025)]
        + [(f"{base}/espn_cfb_team_box/team_box_{yr}.parquet", f"team_box_{yr}.parquet") for yr in range(2018, 2025)]
        + [(f"{base}/cfb_recruits/cfb_recruits_{yr}.parquet", f"cfb_recruits_{yr}.parquet") for yr in range(2017, 2023)]
    )
    for url, fname in files:
        dest = os.path.join(cache_dir, fname)
        if not os.path.exists(dest):
            print(f"Downloading {fname}...")
            urllib.request.urlretrieve(url, dest)


def build_college_career_table(cache_dir: str = DEFAULT_CACHE_DIR, write_to_dbs: bool = True) -> pd.DataFrame:
    ensure_parquets(cache_dir)
    mem = duckdb.connect()

    rec_glob = os.path.join(cache_dir, "cfb_receiving_*.parquet").replace("\\", "/")
    tbox_glob = os.path.join(cache_dir, "team_box_*.parquet").replace("\\", "/")
    recr_glob = os.path.join(cache_dir, "cfb_recruits_*.parquet").replace("\\", "/")

    # 1. Load college receiving seasons (2018-2024)
    cfb_rec = mem.execute(f"""
        SELECT 
            CAST(season AS BIGINT) AS season,
            CAST(team_id AS VARCHAR) AS team_id,
            pos_team, division, conference,
            CAST(player_id AS VARCHAR) AS player_id,
            receiver_player_name, games, team_games,
            COALESCE(comp, 0) AS rec,
            COALESCE(targets, 0) AS targets,
            COALESCE(yards, 0) AS rec_yards,
            COALESCE(passing_td, 0) AS rec_tds,
            COALESCE(TEPA, 0.0) AS tepa,
            EPAgame AS epa_game,
            yardsgame AS yds_game,
            yards_pos_pct,
            TEPA_pos_pct
        FROM read_parquet('{rec_glob}', union_by_name=true)
        WHERE receiver_player_name IS NOT NULL
    """).df()

    # 2. Aggregate team season passing totals from team_box for Market Share / Dominator / YPTPA
    tbox = mem.execute(f"""
        SELECT 
            CAST(season AS BIGINT) AS season,
            CAST(team_id AS VARCHAR) AS team_id,
            SUM(TRY_CAST(netPassingYards AS DOUBLE)) AS team_pass_yards,
            SUM(TRY_CAST(SPLIT_PART(completionAttempts, '/', 2) AS DOUBLE)) AS team_pass_att,
            COUNT(DISTINCT game_id) AS team_box_games
        FROM read_parquet('{tbox_glob}', union_by_name=true)
        GROUP BY 1, 2
    """).df()

    # Also get team total receiving TDs from cfb_rec itself so TD Market Share is exact!
    team_rec_totals = cfb_rec.groupby(["season", "team_id"]).agg(
        team_rec_yards=("rec_yards", "sum"),
        team_rec_tds=("rec_tds", "sum"),
        team_targets=("targets", "sum"),
    ).reset_index()

    cfb_rec = cfb_rec.merge(tbox, on=["season", "team_id"], how="left").merge(
        team_rec_totals, on=["season", "team_id"], how="left"
    )
    cfb_rec["norm_name"] = cfb_rec["receiver_player_name"].apply(normalize_name)
    cfb_rec["norm_school"] = cfb_rec["pos_team"].apply(normalize_school)

    # Compute per-season market share, Dominator Rating, and YPTPA
    denom_yds = np.maximum(cfb_rec["team_pass_yards"].fillna(0), cfb_rec["team_rec_yards"].fillna(0))
    cfb_rec["yds_market_share"] = np.where(denom_yds >= 500, cfb_rec["rec_yards"] / denom_yds, np.nan)
    cfb_rec["td_market_share"] = np.where(cfb_rec["team_rec_tds"] >= 5, cfb_rec["rec_tds"] / cfb_rec["team_rec_tds"], np.nan)
    cfb_rec["dominator_rating"] = 0.5 * (
        cfb_rec["yds_market_share"].fillna(0) + cfb_rec["td_market_share"].fillna(cfb_rec["yds_market_share"].fillna(0))
    )
    cfb_rec["target_share"] = np.where(cfb_rec["team_targets"] >= 100, cfb_rec["targets"] / cfb_rec["team_targets"], np.nan)
    cfb_rec["yptpa"] = np.where(cfb_rec["team_pass_att"] >= 100, cfb_rec["rec_yards"] / cfb_rec["team_pass_att"], np.nan)

    # 3. Load 247Sports recruiting ratings (2017-2022)
    recruits = mem.execute(f"""
        SELECT season AS recruit_year, player_name, team, stars, grade, position
        FROM read_parquet('{recr_glob}', union_by_name=true)
        WHERE player_name IS NOT NULL
    """).df()
    recruits["norm_name"] = recruits["player_name"].apply(normalize_name)

    # 4. Load our 150 skill-position players from DuckDB
    db_src = FULL_DB if os.path.exists(FULL_DB) else LITE_DB
    con_ro = duckdb.connect(db_src, read_only=True)
    players = con_ro.execute("""
        SELECT nfl_id, display_name, nfl_position, draft_year, birth_date, college_name, college_conference
        FROM players
        WHERE nfl_position IN ('WR', 'TE', 'RB', 'FB')
    """).df()
    con_ro.close()

    players["norm_name"] = players["display_name"].apply(normalize_name)
    players["norm_school"] = players["college_name"].apply(normalize_school)

    # Known display_name -> ESPN college name manual overrides (e.g. nicknames/punctuation)
    NAME_OVERRIDES = {
        "chigoziem okonkwo": "chig okonkwo",
        "tank dell": "nathaniel dell",
        "hollywood brown": "marquise brown",
        "bub means": "jerand means",
        "johnny wilson": "johnny wilson",
        "puka nacua": "puka nacua",
        "tuck kraft": "tucker kraft",
        "joshua palmer": "josh palmer",
        "cameron latu": "cameron latu",
        "darnell washington": "darnell washington",
        "michael mayer": "michael mayer",
        "tre tucker": "tre tucker",
        "tre harris": "tre harris",
        "aj barner": "aj barner",
        "cj dippre": "cj dippre",
        "kyle williams": "kyle williams",
        "isaiah bond": "isaiah bond",
        "efton chism": "efton chism",
        "konata mumpfield": "konata mumpfield",
        "mitch tinsley": "mitchell tinsley",
        "lideatrick griffin": "tulu griffin",
    }

    rows = []
    matched_count = 0
    unmatched = []

    for _, p in players.iterrows():
        nfl_id = int(p["nfl_id"])
        dy = int(p["draft_year"])
        bdate = pd.to_datetime(p["birth_date"], errors="coerce")
        p_name = p["norm_name"]
        alt_name = NAME_OVERRIDES.get(p_name, p_name)
        p_school = p["norm_school"]

        # Strictly pre-Combine seasons: (draft_year - 6) <= season < draft_year
        cand = cfb_rec[
            (cfb_rec["norm_name"].isin([p_name, alt_name]))
            & (cfb_rec["season"] < dy)
            & (cfb_rec["season"] >= dy - 6)
        ].copy()

        # If multiple players share the same name across different schools, disambiguate via final-season school match
        if len(cand) > 0 and cand["player_id"].nunique() > 1:
            # Prefer player_id whose latest season matches p_school
            school_matches = cand[
                cand["norm_school"].apply(lambda x: p_school in x or x in p_school if x and p_school else False)
            ]
            if len(school_matches) > 0:
                best_pid = school_matches.sort_values("season", ascending=False)["player_id"].iloc[0]
                cand = cand[cand["player_id"] == best_pid]
            else:
                # Pick the player_id with highest career yards in the window (most likely NFL Combine invitee)
                best_pid = cand.groupby("player_id")["rec_yards"].sum().idxmax()
                cand = cand[cand["player_id"] == best_pid]

        # Match recruiting rating (strictly recruit_year <= draft_year - 2)
        recr_cand = recruits[
            (recruits["norm_name"].isin([p_name, alt_name]))
            & (recruits["recruit_year"] <= dy - 2)
            & (recruits["recruit_year"] >= dy - 7)
        ]
        if len(recr_cand) > 0:
            s_max = recr_cand["stars"].dropna().max() if recr_cand["stars"].notna().any() else np.nan
            g_max = recr_cand["grade"].dropna().max() if recr_cand["grade"].notna().any() else np.nan
            rec_stars = float(s_max) if pd.notna(s_max) else np.nan
            rec_grade = float(g_max) if pd.notna(g_max) else np.nan
        else:
            rec_stars = np.nan
            rec_grade = np.nan

        if len(cand) == 0:
            unmatched.append((p["display_name"], p["nfl_position"], dy, p["college_name"]))
            rows.append(
                {
                    "nfl_id": nfl_id,
                    "cfb_matched": 0,
                    "cfb_seasons_played": np.nan,
                    "cfb_career_games": np.nan,
                    "cfb_career_rec": np.nan,
                    "cfb_career_yards": np.nan,
                    "cfb_career_tds": np.nan,
                    "cfb_career_tepa": np.nan,
                    "cfb_final_ypg": np.nan,
                    "cfb_peak_ypg": np.nan,
                    "cfb_final_epa_game": np.nan,
                    "cfb_peak_epa_game": np.nan,
                    "cfb_final_yds_share": np.nan,
                    "cfb_peak_yds_share": np.nan,
                    "cfb_final_dominator": np.nan,
                    "cfb_peak_dominator": np.nan,
                    "cfb_final_yptpa": np.nan,
                    "cfb_peak_yptpa": np.nan,
                    "cfb_peak_target_share": np.nan,
                    "cfb_breakout_age": np.nan,
                    "cfb_recruit_stars": rec_stars,
                    "cfb_recruit_grade": rec_grade,
                }
            )
            continue

        matched_count += 1
        cand = cand.sort_values("season")
        final_row = cand.iloc[-1]

        # Breakout Age: age on Sept 1 of first season with Dominator >= 0.20 (or Yds Share >= 0.20 for WR, >= 0.14 for TE)
        thresh = 0.14 if p["nfl_position"] == "TE" else 0.20
        bo_seasons = cand[
            (cand["dominator_rating"] >= thresh) | (cand["yds_market_share"] >= thresh)
        ]
        if len(bo_seasons) > 0 and pd.notna(bdate):
            first_bo_yr = int(bo_seasons["season"].iloc[0])
            bo_age = float((pd.Timestamp(f"{first_bo_yr}-09-01") - bdate).days / 365.25)
        elif pd.notna(bdate):
            # Did not cross threshold; penalize slightly past final college season age
            last_yr = int(final_row["season"])
            bo_age = float((pd.Timestamp(f"{last_yr}-09-01") - bdate).days / 365.25) + 1.0
        else:
            bo_age = np.nan

        rows.append(
            {
                "nfl_id": nfl_id,
                "cfb_matched": 1,
                "cfb_seasons_played": float(cand["season"].nunique()),
                "cfb_career_games": float(cand["games"].sum()),
                "cfb_career_rec": float(cand["rec"].sum()),
                "cfb_career_yards": float(cand["rec_yards"].sum()),
                "cfb_career_tds": float(cand["rec_tds"].sum()),
                "cfb_career_tepa": float(cand["tepa"].sum()),
                "cfb_final_ypg": float(final_row["yds_game"]) if pd.notna(final_row["yds_game"]) else np.nan,
                "cfb_peak_ypg": float(cand["yds_game"].max()) if cand["yds_game"].notna().any() else np.nan,
                "cfb_final_epa_game": float(final_row["epa_game"]) if pd.notna(final_row["epa_game"]) else np.nan,
                "cfb_peak_epa_game": float(cand["epa_game"].max()) if cand["epa_game"].notna().any() else np.nan,
                "cfb_final_yds_share": float(final_row["yds_market_share"]) if pd.notna(final_row["yds_market_share"]) else np.nan,
                "cfb_peak_yds_share": float(cand["yds_market_share"].max()) if cand["yds_market_share"].notna().any() else np.nan,
                "cfb_final_dominator": float(final_row["dominator_rating"]) if pd.notna(final_row["dominator_rating"]) else np.nan,
                "cfb_peak_dominator": float(cand["dominator_rating"].max()) if cand["dominator_rating"].notna().any() else np.nan,
                "cfb_final_yptpa": float(final_row["yptpa"]) if pd.notna(final_row["yptpa"]) else np.nan,
                "cfb_peak_yptpa": float(cand["yptpa"].max()) if cand["yptpa"].notna().any() else np.nan,
                "cfb_peak_target_share": float(cand["target_share"].max()) if cand["target_share"].notna().any() else np.nan,
                "cfb_breakout_age": bo_age,
                "cfb_recruit_stars": rec_stars,
                "cfb_recruit_grade": rec_grade,
            }
        )

    out_df = pd.DataFrame(rows)
    print(f"Matched {matched_count}/{len(players)} ({matched_count/len(players)*100:.1f}%) skill players to SportsDataverse college receiving stats!")
    print(f"Matched {out_df['cfb_recruit_grade'].notna().sum()}/{len(players)} to 247Sports recruiting ratings.")
    if unmatched:
        print(f"Unmatched ({len(unmatched)}):", unmatched)

    if write_to_dbs:
        for db_path in [FULL_DB, LITE_DB]:
            if os.path.exists(db_path):
                con_w = duckdb.connect(db_path)
                con_w.register("tmp_cfb_stats", out_df)
                con_w.execute("CREATE OR REPLACE TABLE college_career_stats AS SELECT * FROM tmp_cfb_stats;")
                con_w.execute("CHECKPOINT;")
                con_w.close()
                size_mb = os.path.getsize(db_path) / (1024 * 1024)
                print(f"Saved `college_career_stats` ({len(out_df)} rows) into {os.path.basename(db_path)} ({size_mb:.2f} MB)")

    return out_df


if __name__ == "__main__":
    build_college_career_table()
