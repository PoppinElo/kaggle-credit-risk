import argparse

from src.elt.elt import (
    read_table,
    transform_dataset,
    load_dataset,
)
from src.features.registry import TRANSFORMATIONS


def main():
    parser = argparse.ArgumentParser(
        description="Build transformed datasets from PostgreSQL."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Input version. Example: data_raw or data_v01.",
    )
    parser.add_argument(
        "--version",
        required=True,
        choices=TRANSFORMATIONS,
        help="Transformations version.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite destination tables if they already exist.",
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