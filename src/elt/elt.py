from pathlib import Path

import pandas as pd

from src.elt.database import get_engine


FILES = {
    "train.csv": "train_raw",
    "test_without_labels.csv": "test_raw",
    "sample_submission.csv": "sample_submission_raw",
}


def read_raw_files(data_dir):
    """Lee y valida los archivos CSV originales."""

    data_dir = Path(data_dir)
    dataframes = {}

    for filename, table_name in FILES.items():
        file_path = data_dir / filename

        if not file_path.exists():
            raise FileNotFoundError(f"No existe: {file_path}")

        df = pd.read_csv(file_path)

        if df.empty:
            raise ValueError(f"El archivo está vacío: {filename}")

        dataframes[table_name] = df

        print(f"{filename}: {df.shape}")

    if "good_credit_risk" not in dataframes["train_raw"].columns:
        raise ValueError("No se encontró la variable objetivo en train.csv")

    return dataframes


def load_data(dataframes):
    """Carga los DataFrames originales en PostgreSQL."""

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

                print(f"Tabla cargada: {table_name}")

    finally:
        engine.dispose()


def read_table(table_name):
    """Lee una tabla de PostgreSQL y devuelve un DataFrame."""

    engine = get_engine()

    try:
        return pd.read_sql_table(table_name, con=engine)
    finally:
        engine.dispose()


def transform_dataset(df, transform_function):
    """Aplica una función de transformación a un DataFrame."""

    return transform_function(df.copy())


def load_dataset(df, table_name, overwrite=False):
    """Carga un dataset versionado en PostgreSQL."""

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

        print(f"Dataset cargado: {table_name}")

    finally:
        engine.dispose()