
import re
from pathlib import Path
from difflib import get_close_matches

import numpy as np
import pandas as pd
import joblib


from climb_detector import load_profile, climb_scalogram, extract_climbs, steepest_subwindow

from som import SOM, SOMViewer

LAST_KM_WINDOW = 20.0
# Distance (km) from the last climb's summit to the finish below which
# the finish is considered to sit "at the top of" that climb.
FINISH_AT_SUMMIT_THRESHOLD_KM = 1.0

FEATURE_COLUMNS = [
    "total_distance_km", "total_climb_gain_m", "hardest_climb_score",
    "n_cat_3_4", "n_cat_1_2", "n_cat_hc",
    "n_cat_3_4_last20km", "n_cat_1_2_last20km", "n_cat_hc_last20km",
    "finish_at_top_cat_3_4", "finish_at_top_cat_2_plus",
    "last_climb_to_finish_km", "last_climb_length_km", "last_climb_avg_grade_pct",
    "last_climb_steepest_1km_pct", "descent_km_after_last_climb",
] + ["rank"]

# Your dataset's actual locations -- used as defaults everywhere below.
GPX_DIR_DEFAULT = "../cycling-prediction/datasets/gpx_files/gpx_before_dem"
RESULTS_CSV_DEFAULT = "../cycling-prediction/datasets/race_results_2017_2023.csv"
# Named distinctly from the group-model caches used in between, so an
# incompatible cache from that schema never gets silently reloaded here.
DATASET_CACHE_DEFAULT = "wt_dataset.joblib"

# For now, only the three Grand Tours: "2017 Giro d'Italia Stage 1",
# "2017 Tour de France Stage 1", "2017 Vuelta a Espana Stage 1". Matched
# as case-insensitive regexes so apostrophe style and accented vs
# unaccented "Espana"/"España" both still hit. Explicitly excludes
# women's editions ("... Femmes ...", "... Feminile ...") and
# development/U23 editions ("... Giovani ...") that would otherwise
# match the same substrings.

SMALL_WT_INCLUDE_RE = re.compile(r"""giro d'italia|tour de france|vuelta a espa|vuelta ciclista a espa|paris-nice|tirreno-adriatico|volta ciclista a catalunya|pais vasco|tour de romandie|tour de suisse|criterium du dauphine|itzulia|sanremo|bastogne|il lombardia|amstel gold race|fleche wallonne|cycliste de quebec|cycliste de montreal""", re.IGNORECASE)
SMALL_WT_EXCLUDE_RE = re.compile(r"femmes|femminile|giovani|Nordest|beloften|u23|junior|women|feminine|ladies|dames|la course|donne|di romagna|feminin", re.IGNORECASE)

WORLD_TOUR_INCLUDE_RE = re.compile(r"""giro d'italia|tour de france|vuelta a espa|vuelta ciclista a espa|abu dhabi tour|paris-nice|tour down under|tirreno-adriatico|volta ciclista a catalunya|pais vasco|tour de romandie|tour de suisse|tour de pologne|binckbank tour|tour of turkey|guangxi|tour of california|uae tour|brugge-de panne|criterium du dauphine|itzulia|benelux tour|renewi tour|paris - roubaix|sanremo|ronde van vlaanderen|bastogne|il lombardia|strade|omloop het nieuwsblad|dwars door vlandereen|e3|amstel gold race|fleche wallonne|eschborn-frankfurt|san sebastian|cadel evans|cyclassics|bretagne classic|surrey|cycliste de quebec|cycliste de montreal""", re.IGNORECASE)
WORLD_TOUR_EXCLUDE_RE = re.compile(r"femmes|femminile|giovani|Nordest|beloften|u23|junior|women|feminine|ladies|dames|la course|donne|di romagna|feminin", re.IGNORECASE)

GT_INCLUDE_RE = re.compile(r"""giro d'italia|tour de france|vuelta a espa|vuelta ciclista a espa""", re.IGNORECASE)
GT_EXCLUDE_RE = re.compile(r"femmes|femminile|giovani|Nordest|beloften|u23|junior|women|feminine|ladies|dames|la course|donne|di romagna|feminin", re.IGNORECASE)

def is_small_wt_stage(race_name):
    name = str(race_name)
    if SMALL_WT_EXCLUDE_RE.search(name):
        return False
    return bool(SMALL_WT_INCLUDE_RE.search(name))

def is_wt_stage(race_name):
    name = str(race_name)
    if WORLD_TOUR_EXCLUDE_RE.search(name):
        return False
    return bool(WORLD_TOUR_INCLUDE_RE.search(name))

def is_gt_stage(race_name):
    name = str(race_name)
    if GT_EXCLUDE_RE.search(name):
        return False
    return bool(GT_INCLUDE_RE.search(name))


def save_dataset(df, cache_path=DATASET_CACHE_DEFAULT):
    joblib.dump(df, cache_path)
    print(f"Cached dataset to {cache_path}")

def load_dataset(cache_path=DATASET_CACHE_DEFAULT):
    return joblib.load(cache_path)

def clean_features(df):
    return df.drop(columns=["rank", "gap_seconds"]).drop_duplicates()


# ----------------------------------------------------------------------
# 1. Results parsing
# ----------------------------------------------------------------------

RESULTS_COLUMNS = ["race", "date", "rank", "team", "rider", "time_field",
                   "points_a", "points_b", "ttt_a", "ttt_b"]


def parse_gap_to_seconds(text):
    """
    Parse a time/gap field like '3:51:38', '1:23', '0:00' into seconds.
    Returns None for unparseable entries (DNF/DNS/OTL/blank/etc.) so the
    caller can drop them instead of silently corrupting a gap value.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return None
    text = str(text).strip().lstrip("+")
    if not re.fullmatch(r"\d{1,2}(:\d{2}){1,2}", text):
        return None
    parts = [int(p) for p in text.split(":")]
    if len(parts) == 2:
        m, s = parts
        return m * 60 + s
    h, m, s = parts
    return h * 3600 + m * 60 + s


def load_results(csv_path=RESULTS_CSV_DEFAULT):
    """
    Load the flat results CSV (no header) into a DataFrame. Column
    order assumed: race, date, rank, team, rider, time_field, two
    points-like columns, two team-time-trial columns (unused here).
    Adjust RESULTS_COLUMNS if your file's column order differs.
    """
    df = pd.read_csv(csv_path, header=None, names=RESULTS_COLUMNS)
    df["rank"] = pd.to_numeric(df["rank"], errors="coerce")
    return df.dropna(subset=["rank"]).astype({"rank": int})


def race_gap_table(results_df, top_n=25, min_finishers=10):
    """
    Long-format table with one row per (race, rank) for rank <= top_n,
    holding the rider's gap-to-winner in seconds. Rank 1's time_field
    is the winner's absolute finish time (gap = 0 by definition);
    every other rank's time_field is already stored as a gap. Races
    left with fewer than `min_finishers` parsed rows in the top_n are
    dropped (partial or corrupted results).
    """
    rows = []
    for race, g in results_df.groupby("race"):
        g = g[g["rank"] <= top_n].sort_values("rank").copy()
        g["gap_seconds"] = [
            0.0 if r["rank"] == 1 else parse_gap_to_seconds(r["time_field"])
            for _, r in g.iterrows()
        ]
        g = g.dropna(subset=["gap_seconds"])
        if len(g) >= min_finishers:
            rows.append(g[["race", "rank", "rider", "gap_seconds"]])
    if not rows:
        return pd.DataFrame(columns=["race", "rank", "rider", "gap_seconds"])
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------
# 2. Matching race names (results CSV) to GPX files on disk
# ----------------------------------------------------------------------

def _normalize(name):
    name = str(name).strip().lower()
    name = re.sub(r"[\u2010-\u2015]", "-", name)  # en/em dash variants -> '-'
    name = re.sub(r"\s+", " ", name)
    return name


def build_race_to_gpx(gpx_dir=GPX_DIR_DEFAULT):
    """{race_name: gpx_path} for every .gpx file in gpx_dir, keyed by filename stem."""
    return {path.stem: str(path) for path in sorted(Path(gpx_dir).glob("*.gpx"))}


def match_races_to_gpx(race_names, gpx_dir=GPX_DIR_DEFAULT):
    """
    Resolve each name in `race_names` to a GPX path: exact filename
    match first, then a whitespace/dash/case-normalized match. Anything
    still unresolved is printed (with a closest-filename suggestion) so
    real mismatches get fixed at the source instead of silently dropped.
    """
    raw_map = build_race_to_gpx(gpx_dir)
    norm_map = {_normalize(k): v for k, v in raw_map.items()}

    resolved, unresolved = {}, []
    for race in race_names:
        if race in raw_map:
            resolved[race] = raw_map[race]
        elif _normalize(race) in norm_map:
            resolved[race] = norm_map[_normalize(race)]
        else:
            unresolved.append(race)

    print(f"Matched {len(resolved)}/{len(race_names)} races to a GPX file.")
    if unresolved:
        print(f"{len(unresolved)} unresolved, e.g.:")
        for race in unresolved[:10]:
            close = get_close_matches(race, raw_map.keys(), n=1)
            hint = f"  (closest file: '{close[0]}')" if close else ""
            print(f"  - {race}{hint}")
        if len(unresolved) > 10:
            print(f"  ... and {len(unresolved) - 10} more")

    return resolved


# ----------------------------------------------------------------------
# 3. Feature engineering from the climb list (climb_detector.py output)
# ----------------------------------------------------------------------

def _descent_km_after(ele, dx, i0, threshold_pct=-1.5, smooth_window_m=500.0):
    """
    Kilometers of meaningfully descending terrain (local grade below
    threshold_pct at smooth_window_m resolution) from index i0 to the
    end of the route.
    """
    seg = ele[i0:]
    n = len(seg)
    if n < 2:
        return 0.0
    off = max(1, round(smooth_window_m / dx))
    if n <= off:
        overall_grade = 100.0 * (seg[-1] - seg[0]) / (max(n - 1, 1) * dx)
        return (n * dx) / 1000.0 if overall_grade < threshold_pct else 0.0
    local_grade = (seg[off:] - seg[:-off]) / (off * dx) * 100.0
    return float(np.sum(local_grade < threshold_pct) * dx / 1000.0)


def race_profile_features(gpx_path):
    """
    Turn one GPX route into the fixed 16-feature vector: overall
    difficulty (distance, total climbing, hardest climb's score),
    climb-category counts overall and within the last 20 km, whether
    the finish sits at the top of a climb, and the shape of the last
    climb plus what happens after it.
    """
    dist, ele = load_profile(gpx_path)
    dx = dist[1] - dist[0]
    total_km = dist[-1] / 1000.0
    scales, grade = climb_scalogram(dist, ele)
    climbs = extract_climbs(dist, ele, scales, grade)

    feats = {
        "total_distance_km": total_km,
        "total_climb_gain_m": 0.0,
        "hardest_climb_score": 0.0,
        "n_cat_3_4": 0,
        "n_cat_1_2": 0,
        "n_cat_hc": 0,
        "n_cat_3_4_last20km": 0,
        "n_cat_1_2_last20km": 0,
        "n_cat_hc_last20km": 0,
        "finish_at_top_cat_3_4": 0,
        "finish_at_top_cat_2_plus": 0,
        "last_climb_to_finish_km": total_km,
        "last_climb_length_km": 0.0,
        "last_climb_avg_grade_pct": 0.0,
        "last_climb_steepest_1km_pct": 0.0,
        "descent_km_after_last_climb": 0.0,
    }
    if not climbs:
        return feats

    feats["total_climb_gain_m"] = sum(c["elev_gain_m"] for c in climbs)
    feats["hardest_climb_score"] = max(c["score"] for c in climbs)

    for c in climbs:
        dist_to_finish = total_km - c["end_km"]
        in_last_20 = dist_to_finish <= LAST_KM_WINDOW
        if c["category"] in ("3", "4"):
            feats["n_cat_3_4"] += 1
            if in_last_20:
                feats["n_cat_3_4_last20km"] += 1
        elif c["category"] in ("1", "2"):
            feats["n_cat_1_2"] += 1
            if in_last_20:
                feats["n_cat_1_2_last20km"] += 1
        elif c["category"] == "HC":
            feats["n_cat_hc"] += 1
            if in_last_20:
                feats["n_cat_hc_last20km"] += 1

    last_climb = max(climbs, key=lambda c: c["end_km"])
    dist_to_finish = total_km - last_climb["end_km"]
    at_summit = dist_to_finish <= FINISH_AT_SUMMIT_THRESHOLD_KM
    if at_summit and last_climb["category"] in ("3", "4"):
        feats["finish_at_top_cat_3_4"] = 1
    if at_summit and last_climb["category"] in ("HC", "1", "2"):
        feats["finish_at_top_cat_2_plus"] = 1

    feats["last_climb_to_finish_km"] = dist_to_finish
    feats["last_climb_length_km"] = last_climb["length_km"]
    feats["last_climb_avg_grade_pct"] = last_climb["avg_grade_pct"]

    i0 = int(round(last_climb["start_km"] * 1000 / dx))
    i1 = int(round(last_climb["end_km"] * 1000 / dx))
    feats["last_climb_steepest_1km_pct"] = steepest_subwindow(ele, dx, i0, i1, sub_m=1000)
    feats["descent_km_after_last_climb"] = _descent_km_after(ele, dx, i1)

    return feats

def build_dataset(results_csv=RESULTS_CSV_DEFAULT, gpx_dir=GPX_DIR_DEFAULT,
                   race_to_gpx=None, top_n=25, min_finishers=10,
                   race_filter=is_wt_stage, empty_features=False):
    """
    Full join: results CSV -> Grand-Tour filter -> top-25 gap table ->
    matched to GPX -> engineered features. Pass a prebuilt race_to_gpx
    dict to skip re-matching, or race_filter=None to keep every race.

    Returns a DataFrame with one row per (race, rank <= top_n).
    """
    results_df = load_results(results_csv)
    if race_filter is not None:
        n_before = results_df["race"].nunique()
        results_df = results_df[results_df["race"].apply(race_filter)]
        print(f"Grand Tour filter: kept {results_df['race'].nunique()}/{n_before} races.")

    gaps = race_gap_table(results_df, top_n=top_n, min_finishers=min_finishers)

    if race_to_gpx is None:
        race_to_gpx = match_races_to_gpx(gaps["race"].unique(), gpx_dir)

    
    feature_cache, records = {}, []
    for race, g in gaps.groupby("race"):
        print(race)
        gpx_path = race_to_gpx.get(race)
        if not empty_features:
            if gpx_path is None:
                continue
            if gpx_path not in feature_cache:
                feature_cache[gpx_path] = race_profile_features(gpx_path)
            feats = feature_cache[gpx_path]
            for _, r in g.iterrows():
                records.append({**feats, "race": race, "rank": int(r["rank"]), "rider":r["rider"]})
                # records.append({**feats, "race": race, "rank": int(r["rank"]), "gap_seconds": r["gap_seconds"]})
        else:
            records.append({"race":race})

    return pd.DataFrame.from_records(records)

def wt_check_sorter(name):
    year = int(name.split(" ")[0])
    clean_name = " ".join(name.split(" ")[1:-1])
    return year, clean_name

if __name__ == "__main__":
    """
    df = clean_features(load_dataset("../cycling-prediction/grand_tour_rank_dataset.joblib"))

    df = df.drop(columns=["last_climb_length_km", "last_climb_length_km", "last_climb_average_pct", "last_climb_steepest_1km_pct", "descent_km_after_last_climb"])

    print(df.columns)

    s = df.set_index("race").to_dict(orient="split")
    dic = [{k: {"features": v, "category": ""}} for k, v in zip(s["index"], s["data"])]

    # SOMViewer(dic, rows=100, cols=100).show()*
    """

    df = load_dataset(cache_path="wt.joblib")
    print(df.columns)

    # df = build_dataset(top_n=250, race_filter=is_small_wt_stage)

    # print(sorted(df.race, key=wt_check_sorter))
    
    # save_dataset(df, cache_path="small_wt.joblib")
