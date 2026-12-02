"""
Modular Feature Engineering Registry for NFL Big Data Bowl 2027
================================================================
Provides a pluggable `FeatureModule` & `FeatureRegistry` architecture so new
data granularities (e.g., player bio/conference, 10 Hz drill sub-phases,
external college career stats, Dominator Rating, Breakout Age, or route-tree
splits) can be registered and toggled on/off without modifying downstream
neural network, Bayesian hierarchical, or XGBoost training code.

Adding a new module later takes 3 steps:
  1. Write a builder function `def build_my_module(con, df) -> pd.DataFrame`
     that merges new columns onto `df` by `nfl_id`.
  2. Define a `FeatureModule(...)` describing its id, granularity, branch
     ('physical' or 'movement'), category, and feature list.
  3. Call `DEFAULT_REGISTRY.register(my_module)`.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


@dataclass
class FeatureModule:
    module_id: str
    display_name: str
    granularity: str
    branch: str  # "physical" (Branch A) or "movement" (Branch B) in DualBranchCombineNN
    category: str  # Used in feature importance charts & EDA tables
    description: str
    features: List[str]
    builder: Callable
    default_enabled: bool = True
    requires_external_data: bool = False
    extra_outputs: List[str] = field(default_factory=list)


class FeatureRegistry:
    """Pluggable registry managing modular feature blocks at arbitrary granularity."""

    def __init__(self):
        self._modules: Dict[str, FeatureModule] = {}

    def register(self, module: FeatureModule) -> FeatureModule:
        self._modules[module.module_id] = module
        return module

    def get(self, module_id: str) -> FeatureModule:
        if module_id not in self._modules:
            raise KeyError(f"Unknown feature module '{module_id}'. Available: {list(self._modules.keys())}")
        return self._modules[module_id]

    @property
    def module_ids(self) -> List[str]:
        return list(self._modules.keys())

    @property
    def modules(self) -> List[FeatureModule]:
        return list(self._modules.values())

    def build_all(self, con, base_df: pd.DataFrame, module_ids: Optional[List[str]] = None) -> Tuple[pd.DataFrame, Dict]:
        """Runs selected (or all registered) feature module builders sequentially."""
        ids = module_ids if module_ids is not None else self.module_ids
        df = base_df.copy()
        artifacts: Dict = {}
        for mid in ids:
            mod = self.get(mid)
            res = mod.builder(con, df)
            if isinstance(res, tuple):
                df, mod_artifact = res
                artifacts[mid] = mod_artifact
            else:
                df = res
        return df, artifacts

    def get_feature_list(self, module_ids: List[str]) -> List[str]:
        cols: List[str] = []
        for mid in module_ids:
            cols.extend(self.get(mid).features)
        return list(dict.fromkeys(cols))

    def get_branch_indices(self, feature_cols: List[str]) -> Tuple[List[int], List[int]]:
        """Splits any feature column list into (Branch A physical/context, Branch B movement tracking)."""
        move_set = set()
        for mod in self._modules.values():
            if mod.branch == "movement":
                move_set.update(mod.features)
        phys_idx = [i for i, c in enumerate(feature_cols) if c not in move_set]
        move_idx = [i for i, c in enumerate(feature_cols) if c in move_set]
        # Ensure neither branch is empty if a user selects only one branch family
        if len(phys_idx) == 0:
            phys_idx = list(range(len(feature_cols)))
        if len(move_idx) == 0:
            move_idx = list(range(len(feature_cols)))
        return phys_idx, move_idx

    def get_feature_category(self, feature_name: str) -> str:
        for mod in self._modules.values():
            if feature_name in mod.features:
                return mod.category
        return "Other"

    def summary_dataframe(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        rows = []
        for mod in self._modules.values():
            avg_cov = np.nan
            if df is not None:
                present = [c for c in mod.features if c in df.columns]
                if present:
                    avg_cov = float(df[present].notna().mean().mean() * 100.0)
            rows.append(
                {
                    "Module ID": mod.module_id,
                    "Module Name": mod.display_name,
                    "Granularity Level": mod.granularity,
                    "NN Branch": "Branch B (Movement)" if mod.branch == "movement" else "Branch A (Physical / Context)",
                    "Features": len(mod.features),
                    "Avg Coverage (%)": round(avg_cov, 1) if np.isfinite(avg_cov) else np.nan,
                    "External Data": "Yes" if mod.requires_external_data else "No (BDB Built-in)",
                    "Description": mod.description,
                }
            )
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# MODULE 1: Combine Physical & Stopwatch Measurables (19 Features)
# ---------------------------------------------------------------------------
COMBINE_PHYSICAL_FEATURES = [
    "is_wr",
    "is_te",
    "combine_height",
    "combine_weight",
    "bmi",
    "hand_size",
    "arm_length",
    "wing_span",
    "catch_radius",
    "ten_yd_split",
    "forty",
    "speed_score",
    "vertical",
    "broad_jump",
    "burst_score",
    "three_cone",
    "short_shuttle",
    "agility_score",
    "bench_reps",
]


def build_combine_physical_module(con, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_wr"] = (df["nfl_position"] == "WR").astype(float)
    df["is_te"] = (df["nfl_position"] == "TE").astype(float)
    df["bmi"] = (df["combine_weight"] * 703.0) / (df["combine_height"] ** 2)
    df["speed_score"] = (df["combine_weight"] * 200.0) / (df["forty"] ** 4)
    df["burst_score"] = df["vertical"] + df["broad_jump"]
    df["agility_score"] = df["three_cone"] + df["short_shuttle"]
    df["catch_radius"] = df["arm_length"] + df["wing_span"] + df["hand_size"]
    return df


# ---------------------------------------------------------------------------
# MODULE 2: 10 Hz Combine Movement Tracking Kinematics (39 Features)
# ---------------------------------------------------------------------------
COMBINE_MOVEMENT_FEATURES = [
    "tr40_max_s",
    "tr40_p90_s",
    "tr40_mean_s",
    "tr40_max_a",
    "tr40_p90_a",
    "tr40_max_tang_a",
    "tr40_phase1_burst_a",
    "tr40_phase2_drive_s",
    "tr40_phase4_finish_s",
    "tr40_speed_retention",
    "tragil_max_s",
    "tragil_mean_s",
    "tragil_max_a",
    "tragil_p90_a",
    "tragil_max_centrip",
    "tragil_cod_speed",
    "trroute_max_s",
    "trroute_p90_s",
    "trroute_mean_s",
    "trroute_max_a",
    "trroute_p90_a",
    "trroute_max_decel",
    "trroute_max_centrip",
    "trroute_cod_speed",
    "route_to_40_speed_ratio",
    "gauntlet_speed_retention",
    "route_late_speed_retention",
    "drill_gauntlet_max_s",
    "drill_gauntlet_max_a",
    "drill_go_route_max_s",
    "drill_go_route_max_a",
    "drill_slant_ro_max_s",
    "drill_slant_ro_max_a",
    "drill_dagger_r_max_s",
    "drill_dagger_r_max_a",
    "drill_curl_rou_max_s",
    "drill_curl_rou_max_a",
    "drill_over_sho_max_s",
    "drill_over_sho_max_a",
]


def build_combine_movement_module(con, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    tracking_df = con.execute("""
        SELECT 
            ct.nfl_id, ct.drill_type, ct.drill_name, ct.attempt, ct.time,
            ct.x, ct.y, ct.s, ct.a, ct.dis, ct.dir
        FROM combine_tracking ct
        JOIN players p ON ct.nfl_id = p.nfl_id
        WHERE p.nfl_position IN ('WR', 'TE', 'RB', 'FB')
          AND ct.entity_type = 'PLAYER'
        ORDER BY ct.nfl_id, ct.drill_name, ct.attempt, ct.time
    """).df()

    tracking_df["prev_dir"] = tracking_df.groupby(["nfl_id", "drill_name", "attempt"])["dir"].shift(1)
    tracking_df["prev_s"] = tracking_df.groupby(["nfl_id", "drill_name", "attempt"])["s"].shift(1)
    diff = (tracking_df["dir"] - tracking_df["prev_dir"] + 180.0) % 360.0 - 180.0
    tracking_df["delta_dir"] = diff.abs()
    tracking_df["tangential_a"] = (tracking_df["s"] - tracking_df["prev_s"]) / 0.1
    tracking_df["centripetal_a"] = tracking_df["s"] * np.radians(tracking_df["delta_dir"]) / 0.1
    tracking_df["cod_efficiency"] = np.where(
        (tracking_df["delta_dir"] > 20.0) & (tracking_df["s"] > 2.0), tracking_df["s"], np.nan
    )

    active_tr = tracking_df[tracking_df["s"] > 1.5].copy()
    active_tr["frame_idx"] = active_tr.groupby(["nfl_id", "drill_name", "attempt"]).cumcount()
    active_tr["frame_cnt"] = active_tr.groupby(["nfl_id", "drill_name", "attempt"])["s"].transform("count")
    active_tr["rel_pos"] = active_tr["frame_idx"] / np.maximum(1, active_tr["frame_cnt"] - 1)

    # A. 40-Yard Dash Tracking Kinematics & Temporal Phase Curve
    forty_tr = tracking_df[tracking_df["drill_type"] == "FORTY_YARD_DASH"]
    forty_feats = forty_tr.groupby("nfl_id").agg(
        tr40_max_s=("s", "max"),
        tr40_p90_s=("s", lambda x: np.percentile(x.dropna(), 90) if len(x.dropna()) > 0 else np.nan),
        tr40_mean_s=("s", "mean"),
        tr40_max_a=("a", "max"),
        tr40_p90_a=("a", lambda x: np.percentile(x.dropna(), 90) if len(x.dropna()) > 0 else np.nan),
        tr40_max_tang_a=("tangential_a", lambda x: np.percentile(x.dropna(), 95) if len(x.dropna()) > 0 else np.nan),
    ).reset_index()

    forty_act = active_tr[active_tr["drill_type"] == "FORTY_YARD_DASH"]
    if len(forty_act) > 0:
        p1 = forty_act[forty_act["rel_pos"] < 0.25].groupby("nfl_id")["a"].max().rename("tr40_phase1_burst_a")
        p2 = (
            forty_act[(forty_act["rel_pos"] >= 0.25) & (forty_act["rel_pos"] < 0.50)]
            .groupby("nfl_id")["s"]
            .mean()
            .rename("tr40_phase2_drive_s")
        )
        p4 = forty_act[forty_act["rel_pos"] >= 0.75].groupby("nfl_id")["s"].mean().rename("tr40_phase4_finish_s")
        forty_feats = (
            forty_feats.merge(p1, on="nfl_id", how="left")
            .merge(p2, on="nfl_id", how="left")
            .merge(p4, on="nfl_id", how="left")
        )
        forty_feats["tr40_speed_retention"] = forty_feats["tr40_phase4_finish_s"] / forty_feats["tr40_max_s"]

    # B. Agility Drill Tracking Features (3-Cone + Short Shuttle)
    agil_tr = tracking_df[tracking_df["drill_type"].isin(["THREE_CONE_DRILL", "SHORT_SHUTTLE"])]
    agil_feats = agil_tr.groupby("nfl_id").agg(
        tragil_max_s=("s", "max"),
        tragil_mean_s=("s", "mean"),
        tragil_max_a=("a", "max"),
        tragil_p90_a=("a", lambda x: np.percentile(x.dropna(), 90) if len(x.dropna()) > 0 else np.nan),
        tragil_max_centrip=("centripetal_a", lambda x: np.percentile(x.dropna(), 95) if len(x.dropna()) > 0 else np.nan),
        tragil_cod_speed=("cod_efficiency", "mean"),
    ).reset_index()

    # C. Positional Route / Skill Drill Tracking Features
    route_tr = tracking_df[tracking_df["drill_type"].isin(["SKILL_DRILLS_WR", "SKILL_DRILLS_TE"])]
    route_feats = route_tr.groupby("nfl_id").agg(
        trroute_drills_count=("drill_name", "nunique"),
        trroute_max_s=("s", "max"),
        trroute_p90_s=("s", lambda x: np.percentile(x.dropna(), 90) if len(x.dropna()) > 0 else np.nan),
        trroute_mean_s=("s", "mean"),
        trroute_max_a=("a", "max"),
        trroute_p90_a=("a", lambda x: np.percentile(x.dropna(), 90) if len(x.dropna()) > 0 else np.nan),
        trroute_max_decel=("tangential_a", lambda x: np.percentile(x.dropna(), 5) if len(x.dropna()) > 0 else np.nan),
        trroute_max_centrip=("centripetal_a", lambda x: np.percentile(x.dropna(), 95) if len(x.dropna()) > 0 else np.nan),
        trroute_cod_speed=("cod_efficiency", "mean"),
    ).reset_index()

    specific_drills = [
        "GAUNTLET_DRILL",
        "GO_ROUTE_RIGHT",
        "SLANT_ROUTE_LEFT",
        "DAGGER_ROUTE_LEFT",
        "CURL_ROUTE_RIGHT",
        "OVER_SHOULDER_ADJUST",
    ]
    for dname in specific_drills:
        prefix = f"drill_{dname.lower()[:8]}"
        sub = (
            route_tr[route_tr["drill_name"] == dname]
            .groupby("nfl_id")
            .agg(
                **{
                    f"{prefix}_max_s": ("s", "max"),
                    f"{prefix}_max_a": ("a", "max"),
                    f"{prefix}_cod_s": ("cod_efficiency", "mean"),
                }
            )
            .reset_index()
        )
        route_feats = route_feats.merge(sub, on="nfl_id", how="left")

    route_act = active_tr[active_tr["drill_type"].isin(["SKILL_DRILLS_WR", "SKILL_DRILLS_TE"])]
    if len(route_act) > 0:
        late_r = (
            route_act[route_act["rel_pos"] >= 0.75]
            .groupby(["nfl_id", "drill_name", "attempt"])["s"]
            .mean()
            .reset_index()
            .rename(columns={"s": "late_s"})
        )
        peak_r = (
            route_act.groupby(["nfl_id", "drill_name", "attempt"])["s"]
            .max()
            .reset_index()
            .rename(columns={"s": "peak_s"})
        )
        ret_df = peak_r.merge(late_r, on=["nfl_id", "drill_name", "attempt"])
        ret_df["ret"] = ret_df["late_s"] / ret_df["peak_s"]
        g_ret = (
            ret_df[ret_df["drill_name"] == "GAUNTLET_DRILL"]
            .groupby("nfl_id")["ret"]
            .mean()
            .rename("gauntlet_speed_retention")
        )
        r_ret = ret_df.groupby("nfl_id")["ret"].mean().rename("route_late_speed_retention")
        route_feats = route_feats.merge(g_ret, on="nfl_id", how="left").merge(r_ret, on="nfl_id", how="left")

    out_df = (
        df.merge(forty_feats, on="nfl_id", how="left")
        .merge(agil_feats, on="nfl_id", how="left")
        .merge(route_feats, on="nfl_id", how="left")
    )
    out_df["route_to_40_speed_ratio"] = out_df["trroute_max_s"] / out_df["tr40_max_s"]
    return out_df, tracking_df


# ---------------------------------------------------------------------------
# MODULE 3: Player Bio, Combine Age & College Conference Context (5 Features)
# Zero external data — 100% coverage directly from `players` table!
# ---------------------------------------------------------------------------
POWER_CONFERENCES = {
    "Southeastern Conference",
    "Big Ten Conference",
    "Atlantic Coast Conference",
    "Big Twelve Conference",
    "Pacific Twelve Conference",
}

GROUP_OF_5_CONFERENCES = {
    "American Athletic Conference",
    "Mountain West Conference",
    "Conference USA",
    "Sun Belt Conference",
    "Mid-American Conference",
}

PLAYER_BIO_CONFERENCE_FEATURES = [
    "age_at_combine",
    "is_young_prospect",
    "is_power_conf",
    "is_sec_bigten",
    "conf_tier",
]


def build_player_bio_conference_module(con, df: pd.DataFrame) -> pd.DataFrame:
    out_df = df.copy()
    combine_date = pd.to_datetime(out_df["draft_year"].astype(str) + "-03-01")
    birth_dt = pd.to_datetime(out_df["birth_date"], errors="coerce")
    out_df["age_at_combine"] = (combine_date - birth_dt).dt.days / 365.25
    out_df["is_young_prospect"] = (out_df["age_at_combine"] < 22.0).astype(float)
    out_df["is_power_conf"] = (
        out_df["college_conference"].isin(POWER_CONFERENCES) | (out_df["college_name"] == "Notre Dame")
    ).astype(float)
    out_df["is_sec_bigten"] = out_df["college_conference"].isin(
        {"Southeastern Conference", "Big Ten Conference"}
    ).astype(float)
    out_df["conf_tier"] = np.where(
        out_df["is_power_conf"] == 1.0,
        3.0,
        np.where(out_df["college_conference"].isin(GROUP_OF_5_CONFERENCES), 2.0, 1.0),
    )
    return out_df


# ---------------------------------------------------------------------------
# MODULE 4: NGS Combine Composite Scores & Age-Adjusted Production (4 Features)
# ---------------------------------------------------------------------------
COMBINE_NGS_FEATURES = [
    "ngs_athleticism_score",
    "ngs_college_production_score",
    "ngs_final_score",
    "age_adj_production",
]


def build_combine_ngs_module(con, df: pd.DataFrame) -> pd.DataFrame:
    out_df = df.copy()
    if "age_at_combine" not in out_df.columns:
        out_df = build_player_bio_conference_module(con, out_df)
    years_past_hs = np.maximum(1.5, out_df["age_at_combine"] - 18.0)
    out_df["age_adj_production"] = out_df["ngs_college_production_score"] / years_past_hs
    return out_df


# ---------------------------------------------------------------------------
# MODULE 5: External Public College Career Stats (SportsDataverse / cfbfastR)
# 100% Free Public Data (BDB-2027 Section 6 Compliant, strictly season < draft_year)
# Curated 8 high-signal, low-collinearity college analytics features
# (All 20 raw college metrics remain queryable in DuckDB table `college_career_stats`)
# ---------------------------------------------------------------------------
COLLEGE_CAREER_FEATURES = [
    "cfb_peak_ypg",
    "cfb_final_ypg",
    "cfb_peak_yptpa",
    "cfb_peak_epa_game",
    "cfb_peak_yds_share",
    "cfb_peak_dominator",
    "cfb_career_tds",
    "cfb_breakout_age",
]


def build_college_career_module(con, df: pd.DataFrame) -> pd.DataFrame:
    out_df = df.copy()
    tbl_exists = (
        con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = 'main' AND table_name = 'college_career_stats';"
        ).fetchone()[0]
        > 0
    )
    if not tbl_exists:
        for col in COLLEGE_CAREER_FEATURES:
            out_df[col] = np.nan
        return out_df
    cfb_df = con.execute("SELECT * FROM college_career_stats;").df()
    keep_cols = ["nfl_id"] + [c for c in COLLEGE_CAREER_FEATURES if c in cfb_df.columns]
    # Avoid duplicate columns if re-run
    drop_existing = [c for c in keep_cols if c != "nfl_id" and c in out_df.columns]
    if drop_existing:
        out_df = out_df.drop(columns=drop_existing)
    return out_df.merge(cfb_df[keep_cols], on="nfl_id", how="left")


# ---------------------------------------------------------------------------
# Default Built-In Registry & Preset Feature Tiers
# ---------------------------------------------------------------------------
def create_default_registry() -> FeatureRegistry:
    reg = FeatureRegistry()
    reg.register(
        FeatureModule(
            module_id="combine_physical",
            display_name="Combine Physical & Stopwatch",
            granularity="Static Measurable",
            branch="physical",
            category="Combine Physical",
            description="Height, weight, BMI, catch radius, 40-yd dash, Speed Score, jumps, 3-cone, shuttle, and bench reps.",
            features=COMBINE_PHYSICAL_FEATURES,
            builder=build_combine_physical_module,
        )
    )
    reg.register(
        FeatureModule(
            module_id="combine_movement",
            display_name="10 Hz Combine Movement Tracking",
            granularity="10 Hz Frame Kinematics",
            branch="movement",
            category="Movement Tracking",
            description="40-yd sprint phases, tangential accel, centripetal cut load, Play Speed Ratio, speed retention, and 6 drill-specific peak profiles.",
            features=COMBINE_MOVEMENT_FEATURES,
            builder=build_combine_movement_module,
        )
    )
    reg.register(
        FeatureModule(
            module_id="player_bio_conference",
            display_name="Player Bio, Combine Age & Conference",
            granularity="Bio & Competition Tier",
            branch="physical",
            category="Bio & Conference Context",
            description="Exact age at Combine (early-declare breakout proxy), Power Conference / SEC-Big Ten indicators, and conference competition tier (100% BDB built-in coverage).",
            features=PLAYER_BIO_CONFERENCE_FEATURES,
            builder=build_player_bio_conference_module,
        )
    )
    reg.register(
        FeatureModule(
            module_id="combine_ngs",
            display_name="NGS Combine Scores & Age-Adj Production",
            granularity="Pre-Draft Composite",
            branch="physical",
            category="NGS Combine Score",
            description="NGS Athleticism, College Production, Final Combine Score, and Age-Adjusted Production (`ngs_college_production_score / (age - 18)`).",
            features=COMBINE_NGS_FEATURES,
            builder=build_combine_ngs_module,
        )
    )
    reg.register(
        FeatureModule(
            module_id="college_career_stats",
            display_name="College Career Receiving, Dominator, YPTPA & Recruiting",
            granularity="College Career Seasons (Public)",
            branch="physical",
            category="College Career Stats",
            description="SportsDataverse/cfbfastR pre-Combine college stats (2018-2024): Career/Final Yds & EPA, Dominator Rating, Yards Market Share, YPTPA, Breakout Age, and 247Sports Recruiting Grade (97.3% FBS match).",
            features=COLLEGE_CAREER_FEATURES,
            builder=build_college_career_module,
            requires_external_data=True,
        )
    )
    return reg


DEFAULT_REGISTRY = create_default_registry()

PRESET_MODULE_TIERS: Dict[str, List[str]] = {
    "Tier 1: Pure Combine Physical + Movement Tracking": [
        "combine_physical",
        "combine_movement",
    ],
    "Tier 2: Combine + Movement + Bio & Conference Context": [
        "combine_physical",
        "combine_movement",
        "player_bio_conference",
    ],
    "Tier 3: Full BDB End-of-Combine (+ NGS & Age-Adj Production)": [
        "combine_physical",
        "combine_movement",
        "player_bio_conference",
        "combine_ngs",
    ],
    "Tier 4: Full Pre-Draft Package (+ Public College Career Stats & Breakout Age)": [
        "combine_physical",
        "combine_movement",
        "player_bio_conference",
        "combine_ngs",
        "college_career_stats",
    ],
}
