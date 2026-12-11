from pathlib import Path

import pandas as pd

from src.elt.database import get_engine


FILES = {
    "train.csv": "train_raw",
    "test_without_labels.csv": "test_raw",
    "sample_submission.csv": "sample_submission_raw",
}


def read_raw_files(data_dir):
    """Read and validate the raw CSV files."""

    data_dir = Path(data_dir)
    dataframes = {}

    for filename, table_name in FILES.items():
        file_path = data_dir / filename

        if not file_path.exists():
            raise FileNotFoundError(f"File does not exist: {file_path}")

        df = pd.read_csv(file_path)

        if df.empty:
            raise ValueError(f"File is empty: {filename}")

        dataframes[table_name] = df

        print(f"{filename}: {df.shape}")

    if "good_credit_risk" not in dataframes["train_raw"].columns:
        raise ValueError("Target variable not found in train.csv")

    return dataframes


def load_data(dataframes):
    """Load raw DataFrames into PostgreSQL."""

    engine = get_engine()

    try:
        with engine.begin() as connection:
            for table_name, df in dataframes.items():
                df.to_sql(
                    name=table_name,
                    con=connection,
                    if_exists="replace",
                    index=False,
                    chunksize=1000,
                )

                print(f"Table loaded: {table_name}")

    finally:
        engine.dispose()


def read_table(table_name):
    """Read a PostgreSQL table and return a DataFrame."""

    engine = get_engine()

    try:
        return pd.read_sql_table(table_name, con=engine)
    finally:
        engine.dispose()


def transform_dataset(df, transform_function):
    """Apply a transformation function to a DataFrame."""

    return transform_function(df.copy())


def load_dataset(df, table_name, overwrite=False):
    """Load a versioned dataset into PostgreSQL."""

    engine = get_engine()

    if_exists = "replace" if overwrite else "fail"

    try:
        with engine.begin() as connection:
            df.to_sql(
                name=table_name,
                con=connection,
                if_exists=if_exists,
                index=False,
                chunksize=1000,
            )

        print(f"Dataset loaded: {table_name}")

    finally:
        engine.dispose()