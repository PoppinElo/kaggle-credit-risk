from pathlib import Path

from src.elt.kaggle import download_data
from src.elt.elt import read_raw_files, load_data
from src.elt.database import init_database


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw"


def main():
    print("\n1. EXTRACT")
    download_data(DATA_DIR)

    print("\n2. TRANSFORM")
    dataframes = read_raw_files(DATA_DIR)

    print("\n3. LOAD")
    init_database()
    load_data(dataframes)

    print("\nETL finished successfully.")


if __name__ == "__main__":
    main()
