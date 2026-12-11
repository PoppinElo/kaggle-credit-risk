import argparse

from src.elt.elt import read_table, transform_dataset, load_dataset
from src.features.registry import TRANSFORMATIONS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source_version", help="Versión de origen: raw, v01, v02...")
    parser.add_argument("target_version", help="Versión destino: v01, v02...")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Sobrescribe las tablas destino si ya existen.",
    )
    args = parser.parse_args()

    if args.target_version not in TRANSFORMATIONS:
        raise ValueError(f"Transformación no registrada: {args.target_version}")

    transform_function = TRANSFORMATIONS[args.target_version]

    for dataset in ["train", "test"]:
        source_table = f"{dataset}_{args.source_version}"
        target_table = f"{dataset}_{args.target_version}"

        df = read_table(source_table)
        df_transformed = transform_dataset(df, transform_function)

        load_dataset(
            df_transformed,
            target_table,
            overwrite=args.overwrite,
        )

        print(f"{source_table} -> {target_table}")


if __name__ == "__main__":
    main()