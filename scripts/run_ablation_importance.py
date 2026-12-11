import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from ds_lib_v2.splitting import CVConfig

from data.registry import DATASETS
from models.registry import MODELS

from src.elt.database import get_engine
from src.experiments.ablation_importance import run_ablation_importance


# Default values.
SEED = 123
SPLIT_TYPE = "stratified_montecarlo"
N_FOLDS = 30
TEST_FRACTION = 0.30

METRIC = "pr_auc"
N_ABLATION_ITERATIONS = 0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run feature ablation importance."
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=MODELS,
        help="Model name registered in models/registry.py.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=DATASETS,
        help="Dataset name registered in data/registry.py.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Seed for cross-validation. Default: {SEED}.",
    )
    parser.add_argument(
        "--split-type",
        type=str,
        default=SPLIT_TYPE,
        choices=["stratified_kfold", "stratified_montecarlo"],
        help=f"Cross-validation type. Default: {SPLIT_TYPE}.",
    )

    parser.add_argument(
        "--n-folds",
        type=int,
        default=N_FOLDS,
        help=f"Number of splits. Default: {N_FOLDS}.",
    )

    parser.add_argument(
        "--test-fraction",
        type=float,
        default=TEST_FRACTION,
        help=f"Validation fraction for Monte Carlo. Default: {TEST_FRACTION}.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default=METRIC,
        help=f"Importance metric. Default: {METRIC}.",
    )
    parser.add_argument(
        "--n-ablation-iterations",
        type=int,
        default=N_ABLATION_ITERATIONS,
        help=(
            "Number of iterations. "
            "0 = continue until all importances are positive. "
            f"Default: {N_ABLATION_ITERATIONS}."
        ),
    )

    return parser.parse_args()


def main():
    args = parse_args()

    model_config = MODELS[args.model]
    dataset_config = DATASETS[args.dataset]

    features = list(model_config["features"])

    if len(features) < 2:
        raise ValueError("At least two features are required.")

    if args.n_folds < 2:
        raise ValueError("n_folds must be at least 2.")

    if args.n_ablation_iterations < 0:
        raise ValueError("n_ablation_iterations cannot be negative.")

    if args.n_ablation_iterations > len(features) - 1:
        raise ValueError(
            "n_ablation_iterations cannot exceed "
            "the number of features minus one."
        )

    stratified_types = {
        "stratified_kfold",
        "stratified_montecarlo",
    }

    cv = CVConfig(
        split_type=args.split_type,
        n_folds=args.n_folds,
        strata=dataset_config["target"] if args.split_type in stratified_types else None,
        groups=None,
        test_fraction=(
            args.test_fraction
            if "montecarlo" in args.split_type
            else None
        ),
        seed=args.seed,
    )

    engine = get_engine()
    df = pd.read_sql(
        f'SELECT * FROM "{dataset_config["table_name"]}"',
        engine,
    )

    results = []
    iteration = 1

    while True:
        print(f"\n{'=' * 50}")
        print(f"ABLATION ITERATION {iteration}")
        print(f"Features: {len(features)}")
        print(f"{'=' * 50}")

        importance, baseline_metrics = run_ablation_importance(
            df=df,
            model=model_config["build"](),
            model_features=features,
            target=dataset_config["target"],
            id_col=dataset_config["id_col"],
            cv=cv,
            metric=args.metric,
            seed=args.seed,
        )

        print("\nBaseline model metrics:")
        for name, value in baseline_metrics.items():
            print(f"{name}: {value:.4f}")

        print("\nFeature importance:")
        print(importance)

        # Keep consistent ordering between features and importances.
        importance = importance.set_index("feature")
        importance_values = [
            float(importance.loc[feature, "importance_mean"])
            for feature in features
        ]

        # Determine whether to stop.
        all_positive = all(value > 0 for value in importance_values)

        should_stop = (
            args.n_ablation_iterations == 1
            or (args.n_ablation_iterations == 0 and all_positive)
            or (
                args.n_ablation_iterations > 0
                and iteration >= args.n_ablation_iterations
            )
        )

        # Prepare iteration results.
        result = {
            "iteration": iteration,
            "n_features": len(features),
            **baseline_metrics,
            "features": json.dumps(features),
            "feature_importances": json.dumps(importance_values),
        }

        if should_stop:
            result["dropped_feature"] = None
            results.append(result)
            break

        # Drop the feature with the lowest importance.
        worst_feature = features[importance_values.index(min(importance_values))]

        result["dropped_feature"] = worst_feature
        results.append(result)

        print(f"\nDropped feature: {worst_feature}")

        features.remove(worst_feature)
        iteration += 1

    # Save full history.
    output_dir = PROJECT_ROOT / "results" / "ablation_importance"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{args.model}__{args.dataset}.csv"

    pd.DataFrame(results).to_csv(output_path, index=False)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()