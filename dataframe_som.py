"""DataFrame adapter for the mixed-kernel SOM in :mod:`kernel_som`.

This module keeps the DataFrame-specific convenience function separate from
``kernel_som.py``. Place both files in the same directory.
"""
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
    kernel_mode="sum",
    **viewer_kwargs,
):
    """Build an interactive mixed-kernel SOM viewer from a pandas-like DataFrame.

    ``race_column`` is used only as the displayed point name. All rows receive the
    same category (``"all"``), so color does not encode a target label.

    Continuous columns use an RBF kernel; ordinal columns are rank-encoded and
    use an ordinal kernel; Boolean columns use a matching kernel. Continuous
    columns alone are z-score standardized before fitting the RBF kernel.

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
    parts = [(numeric_kernel or rbf_kernel(), list(range(n_num)))]
    if n_ord:
        parts.append((ordinal_kernel(ordinal_lam), list(range(n_num, n_num + n_ord))))
    if n_bool:
        parts.append((matching_kernel(), list(range(n_num + n_ord, n_num + n_ord + n_bool))))
    kernel = combine_kernels(parts, weights=kernel_weights, mode=kernel_mode)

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
    return viewer

if __name__ == "__main__":

    df = load_dataset(cache_path="wt.joblib").drop(columns=['rank', 'rider']).drop_duplicates()

    viewer = dataframe_som_viewer(
        df,
        rows=20,
        cols=20,
        live_view=False,
    )

    viewer.show()