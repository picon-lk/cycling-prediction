"""
predict_paris_nice.py
=======================
Train the rank-conditioned quantile models on the Grand Tour dataset
(via gap_learning.build_dataset), then apply them to 2017 Paris-Nice --
a race the model was never trained on. Nothing about that is a problem:
the Grand Tour filter only controls what races contribute *training*
rows; the fitted models take a profile-feature vector and a rank as
input and don't care where that profile came from. This is exactly the
generalization test the whole pipeline is for.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt

from gap_learning import *


def find_stage_gpx(gpx_dir, race_prefix):
    """
    All GPX files under gpx_dir whose filename starts with race_prefix
    (e.g. "2017 Paris-Nice" matches every stage of that edition),
    sorted by stage number rather than alphabetically (so stage 2 comes
    before stage 10).
    """
    def stage_num(path):
        m = re.search(r"Stage (\d+)", path.stem)
        return int(m.group(1)) if m else 0

    paths = list(Path(gpx_dir).glob(f"{race_prefix}*.gpx"))
    return sorted(paths, key=stage_num)


def predict_race(gpx_dir, race_prefix, models, top_n=25):
    """
    Run race_profile_features + predict_gap_curve over every stage GPX
    matching race_prefix. Returns {stage_name: gap_curve_dataframe}.
    """
    paths = find_stage_gpx(gpx_dir, race_prefix)
    if not paths:
        print(f"No GPX files found matching '{race_prefix}*' in {gpx_dir}")
        return {}

    curves = {}
    for path in paths:
        feats = race_profile_features(str(path))
        curves[path.stem] = predict_gap_curve(models, feats, top_n=top_n)
    return curves


def plot_stage_curves(curves, title, save_path=None):
    """One figure, one line+band per stage: predicted median gap curve with its q10-q90 band."""
    fig, ax = plt.subplots(figsize=(10, 6))
    cmap = plt.get_cmap("viridis")
    stages = list(curves.items())

    for i, (stage, curve) in enumerate(stages):
        color = cmap(i / max(len(stages) - 1, 1))
        label = stage.split("Stage ")[-1]
        label = f"Stage {label}" if label != stage else stage
        ax.plot(curve.index, curve["q30"], color=color, lw=2, label=label)
        ax.fill_between(curve.index, curve["q38"], curve["q45"], color=color, alpha=0.15)

    ax.set_xlabel("Finishing rank")
    ax.set_ylabel("Predicted gap to winner (s)")
    ax.set_title(title)
    ax.legend(title="Stage", fontsize=8, ncol=2)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


if __name__ == "__main__":
    print("Training on Grand Tour stages...")
    """
    train_df = build_dataset()  # defaults: Grand Tours only, via GRAND_TOUR_PATTERNS
    print(f"Training rows: {len(train_df)} across {train_df['race'].nunique()} races")
    models = train_gap_models(train_df, check_cache=False)
    """

    models = get_or_train_models()

    print("\nPredicting 2017 Paris-Nice stages...")
    curves = predict_race(GPX_DIR_DEFAULT, "2017 Tour de France", models)

    for stage, curve in curves.items():
        print(f"\n=== {stage} ===")
        print(curve.loc[[r for r in (1, 2, 3, 4, 5, 10, 15, 20, 25) if r in curve.index]].round(1).to_string())

    if curves:
        plot_stage_curves(curves, "Predicted top-25 gap curves - 2017 Paris-Nice\n(model trained on Grand Tour stages only)",
                           save_path="paris_nice_2017_predicted_gaps.png")
        print("\nSaved paris_nice_2017_predicted_gaps.png")