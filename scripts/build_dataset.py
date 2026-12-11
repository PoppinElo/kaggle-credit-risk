import argparse

from src.elt.elt import (
    read_table,
    transform_dataset,
    load_dataset,
)
from src.features.registry import TRANSFORMATIONS


def main():
    parser = argparse.ArgumentParser(
        description="Construye datasets transformados desde PostgreSQL."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Versión de entrada. Ejemplo: data_raw o data_v01.",
    )
    parser.add_argument(
        "--version",
        required=True,
        choices=TRANSFORMATIONS,
        help="Versión de las transformaciones.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Sobrescribe las tablas de destino si ya existen.",
    )

    args = parser.parse_args()

    source_version = args.source.removeprefix("data_")
    transform = TRANSFORMATIONS[args.version]

    for split in ["train", "test"]:
        source_table = f"{split}_{source_version}"
        output_table = f"{split}_{args.version}"

        df = read_table(source_table)
        df_transformed = transform_dataset(df, transform)

        load_dataset(df_transformed, output_table, overwrite=args.overwrite,)


if __name__ == "__main__":
    main()