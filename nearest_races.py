from gap_learning import *
import pandas as pd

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

if __name__ == "__main__":

    try:

        train_df = pd.read_pickle('cache.pkl')

    except:

        train_df = build_dataset()

        train_df.to_pickle('cache.pkl')

    print("Dataset built")

    models = get_or_train_models()

    print(GPX_DIR_DEFAULT)

    gpxs = find_stage_gpx(GPX_DIR_DEFAULT, "2017 Tour de France")

    for gpx in gpxs:

        features = race_profile_features(gpx)
    
        races = nearest_training_races(models, profile_features=features, train_df=train_df, quantile=0.38)

        print(str(gpx))

        print(races)

        print('----------')