from pathlib import Path

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
TRAIN_FILE = PROCESSED_DIR / "train.csv"
TEST_FILE = PROCESSED_DIR / "test.csv"


def prepare_data() -> None:
    print("Cargando dataset Iris desde sklearn...")

    iris = load_iris()

    data = pd.DataFrame(
        iris.data,
        columns=[
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width",
        ],
    )
    data["species"] = iris.target

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    train_data, test_data = train_test_split(
        data,
        test_size=0.20,
        random_state=42,
        stratify=data["species"],
    )

    train_data.to_csv(TRAIN_FILE, index=False)
    test_data.to_csv(TEST_FILE, index=False)

    print("Preparación de datos finalizada.")
    print(f"Archivo de entrenamiento: {TRAIN_FILE}")
    print(f"Archivo de prueba: {TEST_FILE}")
    print(f"Registros de entrenamiento: {len(train_data)}")
    print(f"Registros de prueba: {len(test_data)}")


if __name__ == "__main__":
    prepare_data()
