"""
gap_learning.py
================
Learn how a race's climb profile shapes the time-gap distribution among
the riders who actually raced for the result. Imports the GPX parsing /
climb extraction machinery from climb_detector.py and adds: results
parsing, race-name <-> GPX matching, feature engineering, dataset
construction, and the model.

WHY TOP 25, AND WHY RANK-CONDITIONED QUANTILE REGRESSION
----------------------------------------------------------
Past the top ~25 or so, most finishers in a road race are no longer
racing for the result -- they're dropped, riding for a leader, or
sitting up. Their gap says nothing about how hard the parcours was, it
mostly reflects team orders or resignation. The top 25 are (almost
always) still racing flat out, so their gaps *are* signal about the
profile's selectivity. Restricting to top 25 trades data volume for
signal quality.

Within that top 25, results are already sorted by rank, and gap-to-
winner is monotonically non-decreasing in rank -- so the sequence
(gap at rank 1, gap at rank 2, ..., gap at rank 25) *is already* the
empirical quantile function of finishing time within the group that
mattered. That means rank can just be folded in as an ordinary input
feature instead of needing a separate quantile-construction step:

    (race profile features, rank)  -->  gap_seconds

Querying the fitted model at rank = 1, 2, ..., 25 for a new profile
reconstructs the model's predicted top-25 gap curve directly. Fitting
this three times with the pinball/quantile loss at alpha = 0.1/0.5/0.9
turns the single curve into a low/median/high band, capturing that two
races with an identical profile can still play out differently
(weather, tactics, form).

A gradient-boosted tree regressor is the right tool here: realistic
dataset sizes are a few hundred to a few thousand races (too little for
a sequence/deep model to learn much), the features interact non-
linearly (a steep climb only matters if it's close to the finish), and
scikit-learn ships the quantile loss out of the box.
"""

import re
from pathlib import Path
from difflib import get_close_matches

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

from climb_detector import load_profile, climb_scalogram, extract_climbs

CATEGORIES = ["HC", "1", "2", "3", "4"]

FEATURE_COLUMNS = [
    "total_distance_km", "n_climbs", "total_climb_gain_m", "climb_gain_per_km",
    "hardest_score", "hardest_avg_grade_pct", "hardest_length_km", "hardest_dist_to_finish_km",
    "max_grade_pct", "gain_last_20km_m", "gain_last_50km_m", "last_climb_to_finish_km",
] + [f"n_cat_{c}" for c in CATEGORIES] + ["rank"]

# Your dataset's actual locations -- used as defaults everywhere below.
GPX_DIR_DEFAULT = "datasets/gpx_files/gpx_before_dem"
RESULTS_CSV_DEFAULT = "datasets/race_results_2017_2023.csv"
MODELS_CACHE_DEFAULT = "gap_models_grand_tours.joblib"

# For now, only the three Grand Tours: "2017 Giro d'Italia Stage 1",
# "2017 Tour de France Stage 1", "2017 Vuelta a Espana Stage 1". Matched
# as lowercased substrings so apostrophe style ('/') and accented vs
# unaccented "Espana"/"España" both still hit.
GRAND_TOUR_PATTERNS = ["giro d'italia", "tour de france", "vuelta a espa"]


def is_grand_tour_stage(race_name):
    name = str(race_name).lower()
    return any(p in name for p in GRAND_TOUR_PATTERNS)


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
            rows.append(g[["race", "rank", "gap_seconds"]])
    if not rows:
        return pd.DataFrame(columns=["race", "rank", "gap_seconds"])
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------
# 2. Matching race names (results CSV) to GPX files on disk
# ----------------------------------------------------------------------
# Results rows use e.g. "2017 Tour de France Stage 14", and files are
# named "2017 Tour de France Stage 14.gpx" in GPX_DIR_DEFAULT -- so the
# join is "filename without .gpx extension", with a normalized fallback
# for whitespace/dash/case mismatches that inevitably creep into scraped
# data, and a report of anything still unresolved.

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

def race_profile_features(gpx_path):
    """
    Turn one GPX route into a fixed-size dict of engineered features,
    built from the climb list returned by extract_climbs: total
    distance, overall climbing load, and -- the features that matter
    most for selectivity -- how much climbing happens close to the
    finish, and how far the last climb's summit sits from the line.
    """
    dist, ele = load_profile(gpx_path)
    total_km = dist[-1] / 1000.0
    scales, grade = climb_scalogram(dist, ele)
    climbs = extract_climbs(dist, ele, scales, grade)

    feats = {
        "total_distance_km": total_km,
        "n_climbs": len(climbs),
        "total_climb_gain_m": sum(c["elev_gain_m"] for c in climbs),
        "hardest_score": max((c["score"] for c in climbs), default=0.0),
        "hardest_avg_grade_pct": 0.0,
        "hardest_length_km": 0.0,
        "hardest_dist_to_finish_km": total_km,
        "max_grade_pct": max((c["max_grade_pct"] for c in climbs), default=0.0),
        "gain_last_20km_m": 0.0,
        "gain_last_50km_m": 0.0,
        "last_climb_to_finish_km": total_km,
    }
    feats["climb_gain_per_km"] = feats["total_climb_gain_m"] / max(total_km, 1e-6)
    for cat in CATEGORIES:
        feats[f"n_cat_{cat}"] = sum(1 for c in climbs if c["category"] == cat)

    if climbs:
        hardest = max(climbs, key=lambda c: c["score"])
        feats["hardest_avg_grade_pct"] = hardest["avg_grade_pct"]
        feats["hardest_length_km"] = hardest["length_km"]
        feats["hardest_dist_to_finish_km"] = total_km - hardest["end_km"]

        for c in climbs:
            dist_to_finish = total_km - c["end_km"]
            if dist_to_finish <= 20:
                feats["gain_last_20km_m"] += c["elev_gain_m"]
            if dist_to_finish <= 50:
                feats["gain_last_50km_m"] += c["elev_gain_m"]

        last_climb = max(climbs, key=lambda c: c["end_km"])
        feats["last_climb_to_finish_km"] = total_km - last_climb["end_km"]

    return feats


# ----------------------------------------------------------------------
# 4. Dataset construction: join gap targets with profile features
# ----------------------------------------------------------------------

def build_dataset(results_csv=RESULTS_CSV_DEFAULT, gpx_dir=GPX_DIR_DEFAULT,
                   race_to_gpx=None, top_n=25, min_finishers=10,
                   race_filter=is_grand_tour_stage):
    """
    Full join: results CSV -> Grand-Tour filter -> top-25 gap table ->
    matched to GPX -> engineered features. Pass a prebuilt race_to_gpx
    dict to skip re-matching (e.g. once you've hand-fixed the
    unresolved cases), or race_filter=None to keep every race.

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
        gpx_path = race_to_gpx.get(race)
        if gpx_path is None:
            continue
        if gpx_path not in feature_cache:
            feature_cache[gpx_path] = race_profile_features(gpx_path)
        feats = feature_cache[gpx_path]
        for _, r in g.iterrows():
            records.append({**feats, "race": race, "rank": int(r["rank"]), "gap_seconds": r["gap_seconds"]})

    return pd.DataFrame.from_records(records)


# ----------------------------------------------------------------------
# 5. Model: rank-conditioned quantile regression
# ----------------------------------------------------------------------

def train_gap_models(df, quantiles=(0.2, 0.3, 0.4), **gbm_kwargs):
    """
    Fit one GradientBoostingRegressor per quantile on
    log1p(gap_seconds), with `rank` included as an ordinary feature.
    Log space keeps the heavy right skew (a handful of huge gaps on
    mountain stages) from dominating the loss.
    """
    X = df[FEATURE_COLUMNS].values
    y = np.log1p(df["gap_seconds"].values)

    defaults = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)
    defaults.update(gbm_kwargs)

    models = {}
    for q in quantiles:
        model = GradientBoostingRegressor(loss="quantile", alpha=q, **defaults)
        model.fit(X, y)
        models[q] = model
    return models


def save_models(models, cache_path=MODELS_CACHE_DEFAULT):
    """Persist the {quantile: fitted_model} dict to disk with joblib."""
    joblib.dump(models, cache_path)
    print(f"Cached models to {cache_path}")


def load_models(cache_path=MODELS_CACHE_DEFAULT):
    """Load a {quantile: fitted_model} dict previously written by save_models."""
    return joblib.load(cache_path)


def get_or_train_models(cache_path=MODELS_CACHE_DEFAULT, force_retrain=False,
                         results_csv=RESULTS_CSV_DEFAULT, gpx_dir=GPX_DIR_DEFAULT,
                         quantiles=(0.3, 0.38, 0.45), **build_kwargs):
    """
    Load cached models if the cache exists and is at least as new as the
    results CSV; otherwise (re)build the dataset, retrain, and refresh
    the cache. This is what predict_paris_nice.py (and anything else
    that just wants "the trained models") should call instead of
    calling build_dataset + train_gap_models directly every time.

    Caveat: staleness is only checked against the results CSV's mtime.
    If you change FEATURE_COLUMNS, the GBM hyperparameters, or the
    quantiles requested, the timestamp won't know to invalidate the
    cache -- pass force_retrain=True (or just delete the cache file)
    after any change like that.
    """
    cache = Path(cache_path)
    results = Path(results_csv)

    stale = (
        force_retrain
        or not cache.exists()
        or (results.exists() and results.stat().st_mtime > cache.stat().st_mtime)
    )
    if not stale:
        print(f"Loading cached models from {cache_path}")
        return load_models(cache_path)

    print("Training models (cache missing, stale, or force_retrain=True)...")
    df = build_dataset(results_csv=results_csv, gpx_dir=gpx_dir, **build_kwargs)
    models = train_gap_models(df, quantiles=quantiles)
    save_models(models, cache_path)
    return models


def predict_gap_curve(models, profile_features, top_n=25):
    """
    For one race's profile_features dict, predict the gap-to-winner
    curve (rank 1..top_n) at every fitted quantile. Returns a
    DataFrame indexed by rank, one column per quantile, in seconds.
    """
    ranks = np.arange(1, top_n + 1)
    base = {k: profile_features.get(k, 0.0) for k in FEATURE_COLUMNS if k != "rank"}
    rows = pd.DataFrame([{**base, "rank": r} for r in ranks])
    X = rows[FEATURE_COLUMNS].values

    out = {"rank": ranks}
    for q, model in sorted(models.items()):
        out[f"q{int(round(q * 100))}"] = np.expm1(model.predict(X)).clip(min=0)
    return pd.DataFrame(out).set_index("rank")


def nearest_training_races(models, profile_features, train_df, top_k=5,
                            quantile=0.5, checkpoint_ranks=(1, 5, 10, 15, 20, 25)):
    """
    Which training races does the model treat as most similar to
    profile_features? Uses the model's own tree structure rather than
    raw feature distance: for each of the `checkpoint_ranks`, build the
    query row exactly like predict_gap_curve does, find which leaf it
    lands in for every tree of `models[quantile]` (via .apply), and do
    the same for every training race's matching rows. A race's
    similarity score is the fraction of (tree, checkpoint-rank) pairs
    where it shares a leaf with the query -- 1.0 would mean "follows
    the exact same path through every tree, at every checkpoint rank."

    Two rows sharing a leaf means the model's learned splits treat them
    as interchangeable for prediction purposes -- a more meaningful
    notion of "similar profile" than raw distance, since it's weighted
    by whatever the model actually found predictive of the gap curve.
    """
    model = models[quantile]
    checkpoint_ranks = list(checkpoint_ranks)

    base = {k: profile_features.get(k, 0.0) for k in FEATURE_COLUMNS if k != "rank"}
    query_rows = pd.DataFrame([{**base, "rank": r} for r in checkpoint_ranks])
    query_leaves = model.apply(query_rows[FEATURE_COLUMNS].values)  # (n_ranks, n_estimators)

    scores = {}
    for race, g in train_df.groupby("race"):
        g = g[g["rank"].isin(checkpoint_ranks)]
        if g.empty:
            continue
        leaves = model.apply(g[FEATURE_COLUMNS].values)
        query_idx = [checkpoint_ranks.index(r) for r in g["rank"]]
        scores[race] = (leaves == query_leaves[query_idx]).mean()

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]
    return pd.DataFrame(ranked, columns=["race", "similarity"])


def nearest_training_races_by_features(profile_features, train_df, top_k=5):
    """
    Simpler baseline for nearest_training_races: standardized Euclidean
    distance between race-level profile vectors, ignoring rank and
    ignoring what the model found predictive (every feature counts
    equally). Useful as a sanity check -- if this and the model-based
    version disagree a lot, the model is weighting features very
    differently from how the raw profile "looks by eye".
    """
    feat_cols = [c for c in FEATURE_COLUMNS if c != "rank"]
    race_profiles = train_df.drop_duplicates("race").set_index("race")[feat_cols]

    mean, std = race_profiles.mean(), race_profiles.std().replace(0, 1)
    query = pd.Series({k: profile_features.get(k, 0.0) for k in feat_cols})
    train_z = (race_profiles - mean) / std
    query_z = (query - mean) / std

    dist = np.sqrt(((train_z - query_z) ** 2).sum(axis=1))
    return dist.sort_values().head(top_k).rename("distance").reset_index()


def pinball_loss(y_true, y_pred, alpha):
    """Quantile (pinball) loss -- lower is better, 0 is perfect calibration at that quantile."""
    diff = y_true - y_pred
    return np.mean(np.maximum(alpha * diff, (alpha - 1) * diff))


def evaluate_models(models, test_df):
    """Pinball loss per fitted quantile on a held-out set of races (in seconds, log-space loss)."""
    X = test_df[FEATURE_COLUMNS].values
    y = np.log1p(test_df["gap_seconds"].values)
    for q, model in sorted(models.items()):
        loss = pinball_loss(y, model.predict(X), q)
        print(f"  q{int(round(q * 100)):>3d}: pinball loss (log-space) = {loss:.4f}")


# ----------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------

if __name__ == "__main__":
    if Path(RESULTS_CSV_DEFAULT).exists() and Path(GPX_DIR_DEFAULT).exists():
        # --- real pipeline ---
        df = build_dataset()
        print(f"\nDataset: {len(df)} rows across {df['race'].nunique()} races")

        train_races, test_races = train_test_split(df["race"].unique(), test_size=0.2, random_state=0)
        train_df = df[df["race"].isin(train_races)]
        test_df = df[df["race"].isin(test_races)]

        models = train_gap_models(train_df)
        print("\nHold-out calibration:")
        evaluate_models(models, test_df)

    else:
        # --- synthetic smoke test: no paired dataset in this environment,
        # so just confirm the pipeline runs end to end on the one
        # uploaded GPX plus a fabricated gap dataset. ---
        import sys
        gpx_path = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/2017_Tour_de_France_Stage_14.gpx"
        real_feats = race_profile_features(gpx_path)
        print("(No dataset found at the configured paths -- running a synthetic smoke test instead.)")
        print("Engineered features for the uploaded GPX:")
        for k, v in real_feats.items():
            print(f"  {k:28s} {v:.2f}" if isinstance(v, float) else f"  {k:28s} {v}")

        rng = np.random.default_rng(0)
        synthetic_rows = []
        for race_id in range(120):
            gain_last_20 = rng.uniform(0, 800)
            base = dict(real_feats)
            base["gain_last_20km_m"] = gain_last_20
            selectivity = gain_last_20 / 40.0
            for rank in range(1, 26):
                noise = rng.normal(0, 5 + rank * 0.5)
                gap = max(0.0, (rank - 1) * selectivity + noise) if rank > 1 else 0.0
                synthetic_rows.append({**base, "race": f"synthetic_{race_id}", "rank": rank, "gap_seconds": gap})
        synth_df = pd.DataFrame.from_records(synthetic_rows)

        models = train_gap_models(synth_df[synth_df["race"] != "synthetic_0"])
        print("\nPredicted gap curve (seconds) for two synthetic profiles:")
        for gain_last_20 in (50, 700):
            test_feats = dict(real_feats)
            test_feats["gain_last_20km_m"] = gain_last_20
            curve = predict_gap_curve(models, test_feats, top_n=25)
            print(f"\n  gain_last_20km_m = {gain_last_20}")
            print(curve.loc[[1, 5, 10, 15, 20, 25]].round(1).to_string())