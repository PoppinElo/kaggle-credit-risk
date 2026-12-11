import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import joblib
import pandas as pd

from data.registry import DATASETS
from models.registry import MODELS
from src.elt.database import get_engine


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a model and generate a submission."
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(DATASETS),
        help="Labeled dataset for training.",
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=sorted(MODELS),
        help="Model registered in models/registry.py.",
    )

    parser.add_argument(
        "--test-dataset",
        default="test_v01",
        choices=sorted(DATASETS),
        help="Test dataset. Default: test_v01.",
    )

    return parser.parse_args()


def load_dataset(engine, dataset_name):
    dataset = DATASETS[dataset_name]

    return pd.read_sql(
        f"SELECT * FROM {dataset['table_name']}",
        con=engine,
    )


def main():
    args = parse_args()

    train_config = DATASETS[args.dataset]
    test_config = DATASETS[args.test_dataset]
    model_config = MODELS[args.model]

    if train_config["target"] is None:
        raise ValueError(
            f"Dataset {args.dataset} has no target for training."
        )

    if test_config["target"] is not None:
        raise ValueError(
            f"Dataset {args.test_dataset} must be a test dataset."
        )

    features = model_config["features"]
    target = train_config["target"]
    id_col = test_config["id_col"]
    threshold = model_config["threshold"]

    engine = get_engine()

    train_df = load_dataset(engine, args.dataset)
    test_df = load_dataset(engine, args.test_dataset)

    missing_train = set(features + [target]) - set(train_df.columns)
    missing_test = set(features + [id_col]) - set(test_df.columns)

    if missing_train:
        raise ValueError(
            f"Missing columns in training data: {sorted(missing_train)}"
        )

    if missing_test:
        raise ValueError(
            f"Missing columns in test data: {sorted(missing_test)}"
        )

    X_train = train_df[features]
    y_train = train_df[target]

    X_test = test_df[features]

    model = model_config["build"]()
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)

    positive_class_index = list(model.classes_).index(1)
    positive_probabilities = probabilities[:, positive_class_index]

    predictions = (positive_probabilities >= threshold).astype(int)

    submission = pd.DataFrame({
        id_col: test_df[id_col],
        target: predictions,
    })

    model_dir = PROJECT_ROOT / "artifacts" / "models"
    submission_dir = PROJECT_ROOT / "submissions"

    model_dir.mkdir(parents=True, exist_ok=True)
    submission_dir.mkdir(parents=True, exist_ok=True)

    threshold_str = f"{threshold:.2f}".replace(".", "")

    model_path = (
        model_dir
        / f"{args.model}__thr{threshold_str}.joblib"
    )

    submission_path = (
        submission_dir
        / f"{args.model}__thr{threshold_str}__submission.csv"
    )

    joblib.dump(
    {
        "model": model,
        "threshold": threshold,
        "model_name": args.model,
        "dataset": args.dataset,
        "features": features,
    },
    model_path,
)
    submission.to_csv(submission_path, index=False)

    print("\n=== FINAL TRAINING ===")
    print(f"Model: {args.model}")
    print(f"Dataset: {args.dataset}")
    print(f"Training rows: {len(train_df)}")
    print(f"Features: {len(features)}")
    print(f"Threshold: {threshold}")

    print("\n=== SUBMISSION ===")
    print(f"Test dataset: {args.test_dataset}")
    print(f"Test rows: {len(test_df)}")
    print(f"Positive predictions: {predictions.sum()}")
    print(f"Model saved to: {model_path}")
    print(f"Submission saved to: {submission_path}")


if __name__ == "__main__":
    main()