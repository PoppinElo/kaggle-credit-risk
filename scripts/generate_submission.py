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
        description="Entrena un modelo y genera una submission."
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(DATASETS),
        help="Dataset etiquetado para entrenar.",
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=sorted(MODELS),
        help="Modelo registrado en models/registry.py.",
    )

    parser.add_argument(
        "--test-dataset",
        default="test_v01",
        choices=sorted(DATASETS),
        help="Dataset de test. Default: test_v01.",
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
            f"El dataset {args.dataset} no tiene target para entrenar."
        )

    if test_config["target"] is not None:
        raise ValueError(
            f"El dataset {args.test_dataset} debe ser un dataset de test."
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
            f"Faltan columnas en entrenamiento: {sorted(missing_train)}"
        )

    if missing_test:
        raise ValueError(
            f"Faltan columnas en test: {sorted(missing_test)}"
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

    print("\n=== ENTRENAMIENTO FINAL ===")
    print(f"Modelo: {args.model}")
    print(f"Dataset: {args.dataset}")
    print(f"Filas de entrenamiento: {len(train_df)}")
    print(f"Features: {len(features)}")
    print(f"Threshold: {threshold}")

    print("\n=== SUBMISSION ===")
    print(f"Dataset de test: {args.test_dataset}")
    print(f"Filas de test: {len(test_df)}")
    print(f"Predicciones positivas: {predictions.sum()}")
    print(f"Modelo guardado en: {model_path}")
    print(f"Submission guardada en: {submission_path}")


if __name__ == "__main__":
    main()