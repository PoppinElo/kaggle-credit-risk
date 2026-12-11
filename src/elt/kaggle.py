from pathlib import Path
import shutil

import kagglehub


COMPETITION = "i2a2-peru-bank-credit-risk-evaluation"

FILES = [
    "train.csv",
    "test_without_labels.csv",
    "sample_submission.csv",
]


def download_data(output_dir):
    source_dir = Path(
        kagglehub.competition_download(COMPETITION)
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for filename in FILES:
        matches = list(source_dir.rglob(filename))

        if not matches:
            raise FileNotFoundError(
                f"No se encontró {filename} en la descarga de Kaggle."
            )

        shutil.copy2(matches[0], output_dir / filename)

    print(f"Archivos descargados en: {output_dir}")