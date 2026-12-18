"""DataFrame adapter for the mixed-kernel SOM in :mod:`kernel_som`.

This module keeps the DataFrame-specific convenience function separate from
``kernel_som.py``. Place both files in the same directory.
"""
import copy
import numpy as np

from features import load_dataset

from kernel_som import (
    SOMViewer,
    rbf_kernel,
    ordinal_kernel,
    matching_kernel,
    combine_kernels,
)


# =============================================================================
#  DataFrame adapter for mixed-kernel SOM
# =============================================================================
def dataframe_som_viewer(
    df,
    rows=25,
    cols=25,
    ordinal_columns=None,
    boolean_columns=None,
    race_column="race",
    ordinal_lam=0.5,
    numeric_kernel=None,
    kernel_weights=None,
    feature_weights=None,
    kernel_mode="sum",
    **viewer_kwargs,
):
    """Build an interactive mixed-kernel SOM viewer from a pandas-like DataFrame.

    ``race_column`` is used only as the displayed point name. All rows receive the
    same category (``"all"``), so color does not encode a target label.

    Continuous columns use an RBF kernel; ordinal columns are rank-encoded and
    use an ordinal kernel; Boolean columns use a matching kernel. Continuous
    columns alone are z-score standardized before fitting the RBF kernel.

    ``feature_weights`` optionally maps individual feature names to nonnegative
    weights, e.g. ``{"total_distance_km": 2.0, "n_cat_hc": 0.5}``. Unspecified
    features default to 1.0. In ``sum`` mode, these multiply the existing
    group-level ``kernel_weights`` (numeric / ordinal / Boolean); the resulting
    weights are normalized by the combined kernel. A zero weight excludes a
    feature. ``feature_weights`` requires ``kernel_mode="sum"`` because product
    kernels do not use additive weights.

    The input DataFrame is not modified. Missing values in the selected columns
    are rejected explicitly so they cannot silently corrupt the kernel matrices.
    Additional keyword arguments are passed to ``SOMViewer``.
    """
    # Defaults for the race/climbing DataFrame described in the usage request.
    if ordinal_columns is None:
        ordinal_columns = [
            "n_cat_3_4", "n_cat_1_2", "n_cat_hc",
            "n_cat_3_4_last20km", "n_cat_1_2_last20km", "n_cat_hc_last20km",
        ]
    if boolean_columns is None:
        boolean_columns = ["finish_at_top_cat_3_4", "finish_at_top_cat_2_plus"]

    if race_column not in df.columns:
        raise ValueError(f"DataFrame must contain the display column {race_column!r}.")
    for col in ordinal_columns + boolean_columns:
        if col not in df.columns:
            raise ValueError(f"DataFrame is missing expected feature column {col!r}.")

    excluded = set(ordinal_columns) | set(boolean_columns) | {race_column}
    numeric_columns = [c for c in df.columns if c not in excluded]
    if not numeric_columns:
        raise ValueError("At least one continuous numerical feature is required.")

    feature_columns = numeric_columns + list(ordinal_columns) + list(boolean_columns)
    selected = df.loc[:, feature_columns]
    if selected.isna().any().any():
        missing = selected.columns[selected.isna().any()].tolist()
        raise ValueError(f"Missing values found in feature columns: {missing}. Impute or drop them first.")

    # Continuous features are numeric; keep their relative scale comparable.
    try:
        numeric = selected.loc[:, numeric_columns].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Continuous features must be numeric: {numeric_columns}") from exc
    if not np.isfinite(numeric).all():
        raise ValueError("Continuous features contain non-finite values.")

    # Ordinal kernels operate on ranks, not raw numeric gaps. Map each observed
    # ordered value to 0, 1, ... while preserving its order.
    ordinal_arrays = []
    for col in ordinal_columns:
        values = selected[col].to_numpy()
        try:
            levels = np.sort(np.unique(values))
            ranks = {value: rank for rank, value in enumerate(levels.tolist())}
            ordinal_arrays.append(np.asarray([ranks[value] for value in values], dtype=np.float64))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Ordinal feature {col!r} must contain consistently ordered values.") from exc

    boolean_arrays = []
    for col in boolean_columns:
        values = selected[col]
        # Accept actual booleans or unambiguous binary 0/1 values.
        unique = set(values.unique().tolist())
        if unique <= {True, False, 0, 1}:
            encoded = values.astype(np.int8).to_numpy(dtype=np.float64)
        else:
            raise ValueError(f"Boolean feature {col!r} must contain only True/False or 0/1; got {unique}.")
        boolean_arrays.append(encoded)

    blocks = [numeric]
    if ordinal_arrays:
        blocks.append(np.column_stack(ordinal_arrays))
    if boolean_arrays:
        blocks.append(np.column_stack(boolean_arrays))
    X = np.column_stack(blocks).astype(np.float64, copy=False)

    n_num = len(numeric_columns)
    n_ord = len(ordinal_columns)
    n_bool = len(boolean_columns)

    # Keep one kernel part per feature so each feature can have its own weight.
    # Group-level weights remain supported and are spread evenly over features
    # within each group before applying the per-feature multipliers.
    groups = [
        ("numeric", numeric_columns, list(range(n_num))),
        ("ordinal", list(ordinal_columns), list(range(n_num, n_num + n_ord))),
        ("boolean", list(boolean_columns), list(range(n_num + n_ord, n_num + n_ord + n_bool))),
    ]
    groups = [(name, cols, indices) for name, cols, indices in groups if cols]

    if feature_weights is None:
        feature_weights = {}
    elif not hasattr(feature_weights, "items"):
        raise ValueError("feature_weights must be a mapping from feature names to nonnegative numbers.")
    unknown_weight_features = set(feature_weights) - set(feature_columns)
    if unknown_weight_features:
        raise ValueError(f"feature_weights contains unknown feature(s): {sorted(unknown_weight_features)}")
    try:
        fw = {col: float(feature_weights.get(col, 1.0)) for col in feature_columns}
    except (TypeError, ValueError) as exc:
        raise ValueError("Feature weights must be finite nonnegative numbers.") from exc
    if any(not np.isfinite(w) or w < 0 for w in fw.values()):
        raise ValueError("Feature weights must be finite nonnegative numbers.")
    if kernel_mode != "sum" and feature_weights:
        raise ValueError("feature_weights are supported with kernel_mode='sum'; product kernels do not use additive weights.")

    if kernel_weights is None:
        group_weights = np.ones(len(groups), dtype=float)
    else:
        try:
            group_weights = np.asarray(kernel_weights, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("kernel_weights must contain one nonnegative weight per non-empty group (numeric, ordinal, Boolean).") from exc
        if group_weights.shape != (len(groups),) or not np.isfinite(group_weights).all() or (group_weights < 0).any():
            raise ValueError(f"kernel_weights must contain {len(groups)} finite nonnegative value(s), one per non-empty group in order {[g[0] for g in groups]}.")

    parts, weights = [], []
    for group_weight, (group_name, columns, indices) in zip(group_weights, groups):
        for col, idx in zip(columns, indices):
            if group_name == "numeric":
                # A separate instance is needed because RBF.fit learns a
                # bandwidth from its feature data.
                k = copy.deepcopy(numeric_kernel) if numeric_kernel is not None else rbf_kernel()
            elif group_name == "ordinal":
                k = ordinal_kernel(ordinal_lam)
            else:
                k = matching_kernel()
            parts.append((k, [idx]))
            weights.append(float(group_weight) / len(columns) * fw[col])
    if not any(w > 0 for w in weights):
        raise ValueError("At least one effective kernel weight must be greater than zero.")
    kernel = combine_kernels(parts, weights=weights, mode=kernel_mode)

    # SOMViewer expects {display_name: {category, features}} entries. A list of
    # one-entry dicts permits repeated race names without collapsing observations.
    names = df[race_column].astype(str).tolist()
    data = [
        {f"{name} (row {i})": {"category": "all", "features": X[i].tolist()}}
        for i, name in enumerate(names)
    ]
    # Use the original race name in hover details (including duplicates).
    viewer = SOMViewer(
        data,
        rows=rows,
        cols=cols,
        standardize=list(range(n_num)),
        is_kernel_som=True,
        kernel=kernel,
        **viewer_kwargs,
    )
    viewer.point_names = names
    viewer.feature_columns_ = feature_columns
    viewer.numeric_columns_ = numeric_columns
    viewer.ordinal_columns_ = list(ordinal_columns)
    viewer.boolean_columns_ = list(boolean_columns)
    viewer.kernel_ = kernel
    viewer.feature_weights_ = fw
    viewer.effective_feature_weights_ = {
        col: weight / sum(weights) for col, weight in zip(feature_columns, weights)
    }
    viewer.kernel_group_names_ = [group_name for group_name, columns, _ in groups for _ in columns]
    return viewer

if __name__ == "__main__":

    features = ['total_distance_km', 'total_climb_gain_m', 'hardest_climb_score',
       'n_cat_3_4', 'n_cat_1_2', 'n_cat_hc', 'n_cat_3_4_last20km',
       'n_cat_1_2_last20km', 'n_cat_hc_last20km', 'finish_at_top_cat_3_4',
       'finish_at_top_cat_2_plus', 'last_climb_to_finish_km',
       'last_climb_length_km', 'last_climb_avg_grade_pct',
       'last_climb_steepest_1km_pct', 'descent_km_after_last_climb']

    weights = {
        'total_distance_km':1,
        'total_climb_gain_m':6,
        'hardest_climb_score':10,
        'n_cat_3_4':3,
        'n_cat_1_2':3,
        'n_cat_hc':10,
        'finish_at_top_cat_3_4':2.5,
        'finish_at_top_cat_2_plus':4,
        'last_climb_to_finish_km':2,
        'last_climb_length_km':4,
        'last_climb_avg_grade_pct':4,
        'last_climb_steepest_1km_pct':0,
        'descent_km_after_last_climb':4
    }

    df = load_dataset(cache_path="wt.joblib").drop(columns=['rank', 'rider']).drop_duplicates()

    without_tt = df.loc[df['total_distance_km'] >= 55]

    # print(without_tt.to_string())

    viewer = dataframe_som_viewer(
        without_tt,
        rows=20,
        cols=20,
        feature_weights=weights,
        live_view=False
    )

    viewer.show()