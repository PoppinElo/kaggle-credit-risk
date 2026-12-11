import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import argparse

import pandas as pd

from data.registry import DATASETS
from models.registry import MODELS
from src.elt.database import get_engine
from src.experiments.cross_validation import run_cross_validation


# Valores predeterminados.
SEED = 123
N_FOLDS = 30
SPLIT_TYPE = "stratified_montecarlo"
TEST_FRACTION = 0.30

SPLIT_TYPES = [
    "kfold",
    "stratified_kfold",
    "group_kfold",
    "montecarlo",
    "stratified_montecarlo",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Ejecuta validación cruzada para modelos y datasets registrados."
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(DATASETS),
        help="Dataset registrado en data/registry.py.",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        choices=sorted(MODELS),
        help="Uno o varios modelos registrados en models/registry.py.",
    )

    parser.add_argument(
        "--split-type",
        choices=SPLIT_TYPES,
        default=SPLIT_TYPE,
        help=f"Tipo de CV. Default: {SPLIT_TYPE}.",
    )

    parser.add_argument(
        "--n-folds",
        type=int,
        default=N_FOLDS,
        help=f"Número de particiones. Default: {N_FOLDS}.",
    )

    parser.add_argument(
        "--test-fraction",
        type=float,
        default=TEST_FRACTION,
        help=f"Proporción de validación para Monte Carlo. Default: {TEST_FRACTION}.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Semilla aleatoria. Default: {SEED}.",
    )

    parser.add_argument(
        "--groups",
        default=None,
        help="Columna de agrupación para group_kfold.",
    )

    parser.add_argument(
        "--metrics",
        nargs="+",
        default=None,
        help="Métricas a calcular. Si se omite, utiliza las predeterminadas.",
    )

    parser.add_argument(
        "--output-dir",
        default="results/cross_validation",
        help="Directorio donde guardar los resultados.",
    )

    parser.add_argument(
        "--venn-pairs",
        nargs=2,
        action="append",
        default=None,
        metavar=("MODEL_A", "MODEL_B"),
        help="Par de modelos a comparar. Se puede repetir.",
    )

    parser.add_argument(
        "--venn-feature",
        default="good_credit_risk",
        help="Feature para calcular las medias de cada región del Venn.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    dataset = DATASETS[args.dataset]

    engine = get_engine()

    df = pd.read_sql(
        f"SELECT * FROM {dataset['table_name']}",
        con=engine,
    )

    cv_result, analysis = run_cross_validation(
        df=df,
        model_names=args.models,
        target=dataset["target"],
        id_col=dataset["id_col"],
        split_type=args.split_type,
        n_folds=args.n_folds,
        test_fraction=args.test_fraction,
        seed=args.seed,
        groups=args.groups,
        metrics=args.metrics,
        output_dir=args.output_dir,
        venn_pairs=args.venn_pairs,
        venn_feature=args.venn_feature,
    )

    print("\n=== CONFIGURACIÓN CV ===")
    print(cv_result.config["cv"])

    print("\n=== MÉTRICAS DE VALIDACIÓN ===")
    print(analysis["summary_metrics_test"].to_string(index=False))

    print("\n=== MÉTRICAS DE ENTRENAMIENTO ===")
    print(analysis["summary_metrics_train"].to_string(index=False))

    print("\n=== BARRIDO DE UMBRALES ===")
    print(analysis["threshold_sweep_oof"].to_string(index=False))

    print(f"\nResultados guardados en: {args.output_dir}")


if __name__ == "__main__":
    main()