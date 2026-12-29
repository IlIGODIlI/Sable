"""Tune, train and evaluate the landslide models.

    python train.py                      # tune and train all three
    python train.py --skip-search        # fixed settings, much faster

Two scores are written for every model:

* ``results.json`` top level: a random 20% test split. Neighbouring pixels are almost the same, so
  copies of a test pixel's surroundings are in the training data and this score is optimistic.
* ``cross_region``: trained on some regions and tested on one it never saw. This is the better
  guide to how the model would do in a new place.
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.evaluate import evaluate_model
from src.features import FEATURES, TARGET
from src.parameters import build_parameter_dictionary, get_dynamic_param_distributions, save_parameter_dictionary

DATASET_FILES = ["dataset.csv", "landslide_dataset.csv", "maharashtra_dataset.csv", "Himachal Pradesh_dataset.csv"]
N_PER_CLASS = 100_000
SEED = 42


def load_and_merge(data_dir):
    """Return features, labels and the file (region) each row came from."""
    frames = []
    for name in DATASET_FILES:
        path = Path(data_dir) / name
        if not path.exists():
            continue
        df = pd.read_csv(path, usecols=FEATURES + [TARGET], low_memory=False)
        df = df.apply(pd.to_numeric, errors="coerce").dropna(subset=[TARGET])
        df = df[df[TARGET].isin([0, 1])].drop_duplicates()
        sampled = pd.concat([
            rows.sample(n=min(len(rows), N_PER_CLASS), random_state=SEED) for _, rows in df.groupby(TARGET)
        ])
        frames.append(sampled.assign(region=path.stem))
        print(f"{name}: {len(df):,} usable rows, {len(sampled):,} sampled")
    if not frames:
        raise SystemExit(f"No dataset found in {data_dir}. Expected one of: {', '.join(DATASET_FILES)}")
    # The same row can sit in two files. Keeping both would put copies in training and test.
    combined = pd.concat(frames, ignore_index=True).drop_duplicates(subset=FEATURES + [TARGET])
    return combined[FEATURES], combined[TARGET].astype(int), combined["region"]


def build_models(scale_pos_weight):
    return {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=300, max_depth=15, min_samples_leaf=10,
                                             class_weight="balanced", random_state=SEED, n_jobs=-1)),
        ]),
        "xgboost": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                                    colsample_bytree=0.8, objective="binary:logistic", eval_metric="logloss",
                                    scale_pos_weight=scale_pos_weight, random_state=SEED, n_jobs=4)),
        ]),
    }


def tune(pipeline, distributions, X, y, args):
    """Search on a subset. Only training rows are ever used, so the test split stays unseen."""
    if 0 < args.tune_samples < len(X):
        X, _, y, _ = train_test_split(X, y, train_size=args.tune_samples, random_state=SEED, stratify=y)
    search = RandomizedSearchCV(
        pipeline, distributions, n_iter=args.n_iter, scoring="roc_auc", random_state=SEED,
        cv=StratifiedKFold(args.cv, shuffle=True, random_state=SEED),
    )
    search.fit(X, y)
    return search.best_params_, float(search.best_score_)


def score_across_regions(pipeline, X, y, regions):
    """Leave one region out at a time. Returns None when there is only one."""
    scores = {}
    for region in sorted(regions.unique()):
        held_out = regions == region
        if y[held_out].nunique() < 2 or y[~held_out].nunique() < 2:
            continue
        model = clone(pipeline).fit(X[~held_out], y[~held_out])
        probability = model.predict_proba(X[held_out])[:, 1]
        predicted = (probability >= 0.5).astype(int)
        scores[region] = {
            "samples": int(held_out.sum()),
            "roc_auc": float(roc_auc_score(y[held_out], probability)),
            "pr_auc": float(average_precision_score(y[held_out], probability)),
            "balanced_accuracy": float(balanced_accuracy_score(y[held_out], predicted)),
            "landslide_recall": float(recall_score(y[held_out], predicted)),
        }
    return scores or None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train the landslide susceptibility models")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--models", nargs="+", choices=list(build_models(1)), default=list(build_models(1)))
    parser.add_argument("--n-iter", type=int, default=6, help="settings to try per model")
    parser.add_argument("--cv", type=int, default=3, help="cross-validation folds")
    parser.add_argument("--tune-samples", type=int, default=30_000, help="rows used for tuning, 0 for all")
    parser.add_argument("--skip-search", action="store_true", help="use the fixed settings")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    X, y, regions = load_and_merge(args.data_dir)
    print(f"{len(X):,} rows, {y.mean():.1%} landslides, regions: {', '.join(sorted(regions.unique()))}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED, stratify=y)
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    distributions = get_dynamic_param_distributions(scale_pos_weight)

    results, parameters = {}, {}
    for name, pipeline in build_models(scale_pos_weight).items():
        if name not in args.models:
            continue
        print(f"\n{name}")
        best_params, cv_score = {}, None
        if not args.skip_search:
            best_params, cv_score = tune(pipeline, distributions[name], X_train, y_train, args)
            pipeline.set_params(**best_params)
        pipeline.fit(X_train, y_train)

        metrics = evaluate_model(pipeline, X_test, y_test, name, args.output_dir, labels=[0, 1])
        metrics["best_cv_score"] = cv_score
        metrics["cross_region"] = score_across_regions(pipeline, X, y, regions)
        joblib.dump(pipeline, args.model_dir / f"{name}.joblib")
        results[name] = metrics
        parameters[name] = build_parameter_dictionary(name, best_params, pipeline)

        print(f"  random split ROC-AUC {metrics['roc_auc']:.3f}")
        for region, score in (metrics["cross_region"] or {}).items():
            print(f"  unseen {region}: ROC-AUC {score['roc_auc']:.3f}, landslide recall {score['landslide_recall']:.3f}")

    (args.output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    save_parameter_dictionary(parameters, args.output_dir / "model_parameters.json")
    print(f"\nModels: {args.model_dir}  Results: {args.output_dir}")


if __name__ == "__main__":
    main()
