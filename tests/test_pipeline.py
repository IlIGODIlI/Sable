"""The whole pipeline on small made-up data. No real dataset is needed."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train  # noqa: E402
from src import predict  # noqa: E402
from src.features import FEATURES, TARGET  # noqa: E402

SAMPLE = {name: 0.0 for name in FEATURES}


def make_region(folder, name, seed, rows=240):
    random = np.random.default_rng(seed)
    data = pd.DataFrame(random.normal(size=(rows, len(FEATURES))), columns=FEATURES)
    data[TARGET] = (data["slope"] + random.normal(scale=0.3, size=rows) > 0).astype(int)
    data.loc[0, "elevation"] = np.nan
    data.to_csv(folder / name, index=False)
    return data


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("sable")
    data = root / "data"
    data.mkdir()
    make_region(data, "dataset.csv", 1)
    make_region(data, "maharashtra_dataset.csv", 2)
    train.main(["--data-dir", str(data), "--model-dir", str(root / "models"), "--output-dir", str(root / "outputs"),
                "--n-iter", "1", "--cv", "2"])
    return root


def test_every_model_is_scored_on_unseen_regions(trained):
    results = json.loads((trained / "outputs" / "results.json").read_text())
    assert set(results) == set(predict.MODEL_NAMES)
    for scores in results.values():
        assert scores["roc_auc"] > 0.85
        assert set(scores["cross_region"]) == {"dataset", "maharashtra_dataset"}
        assert all(region["samples"] == 240 for region in scores["cross_region"].values())
        assert 0 < scores["best_cv_score"] <= 1


def test_tuned_settings_are_the_ones_used(trained):
    import joblib
    saved = json.loads((trained / "outputs" / "model_parameters.json").read_text())
    forest = joblib.load(trained / "models" / "random_forest.joblib").named_steps["model"]
    assert saved["random_forest"]["parameters"]["n_estimators"]["value"] == forest.n_estimators


def test_repeated_rows_are_removed_across_files(tmp_path):
    rows = make_region(tmp_path, "dataset.csv", 1)
    rows.to_csv(tmp_path / "landslide_dataset.csv", index=False)
    X, _, regions = train.load_and_merge(tmp_path)
    assert len(X) == 240 and regions.nunique() == 1


def test_missing_data_gives_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="No dataset found"):
        train.load_and_merge(tmp_path)


def test_predictions(trained, monkeypatch):
    monkeypatch.setattr(predict, "MODEL_DIR", trained / "models")
    for name in predict.MODEL_NAMES:
        steep = predict.predict(SAMPLE | {"slope": 3.0}, name)
        flat = predict.predict(SAMPLE | {"slope": -3.0}, name)
        assert (steep["prediction"], flat["prediction"]) == ("Landslide", "No Landslide")
        assert sum(steep["probabilities"].values()) == pytest.approx(1, abs=0.001)


def test_prediction_input_is_checked():
    with pytest.raises(ValueError, match="slope"):
        predict.predict({name: 0 for name in FEATURES if name != "slope"}, "logistic_regression")
    with pytest.raises(ValueError, match="Unknown model"):
        predict.predict(SAMPLE, "../secrets")


def test_the_committed_model_matches_the_feature_list():
    model = predict.load_model("logistic_regression")
    assert list(model.feature_names_in_) == FEATURES


@pytest.mark.parametrize("models,notes", [(["logistic_regression"], 2), (list(predict.MODEL_NAMES), 0)])
def test_the_app_runs_with_whatever_models_exist(trained, tmp_path, monkeypatch, models, notes):
    import streamlit
    from streamlit.testing.v1 import AppTest

    streamlit.cache_resource.clear()

    (tmp_path / "models").mkdir()
    shutil.copytree(trained / "outputs", tmp_path / "outputs")
    for name in models:
        shutil.copy(trained / "models" / f"{name}.joblib", tmp_path / "models")
    monkeypatch.setattr(predict, "MODEL_DIR", tmp_path / "models")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.run()
    assert not app.exception
    assert len([note for note in app.info if "Not trained" in note.value]) == notes
