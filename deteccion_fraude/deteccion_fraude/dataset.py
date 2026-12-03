
from pathlib import Path
import shutil
import kagglehub
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

DATASET_ID = (
    "mohankrishnathalla/"
    "credit-card-fraud-detection-dataset-2026"
)

DATASET_URL = f"https://www.kaggle.com/datasets/{DATASET_ID}"


def download_dataset(force=False):
    """
    Descarga el dataset desde Kaggle y lo guarda en data/raw/.

    Ignora archivos auxiliares como .gitkeep.
    """

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Verificar si ya existen datos reales
    existing_files = [
        file
        for file in RAW_DATA_DIR.rglob("*")
        if file.is_file()
        and file.name not in {".gitkeep", ".gitignore"}
    ]

    if existing_files and not force:
        print("El dataset ya existe en data/raw/")
        return RAW_DATA_DIR

    print(f"Descargando dataset: {DATASET_ID}")

    # KaggleHub descarga en su caché
    downloaded_path = Path(
        kagglehub.dataset_download(DATASET_ID)
    )

    # Copiar archivos a data/raw
    for source in downloaded_path.rglob("*"):
        if source.is_file():
            relative_path = source.relative_to(downloaded_path)
            destination = RAW_DATA_DIR / relative_path

            destination.parent.mkdir(
                parents=True, exist_ok=True
            )

            shutil.copy2(source, destination)

    print(f"Dataset guardado en: {RAW_DATA_DIR}")

    return RAW_DATA_DIR

def load_dataset(filename="credit_card_fraud_detection_2026.csv"):
    """
    Carga el dataset original desde data/raw/.

    Returns
    -------
    pd.DataFrame
        DataFrame con las transacciones originales.
    """
    file_path = RAW_DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo: {file_path}"
        )

    return pd.read_csv(file_path)


def filtrar_transacciones_mexico(df, country="Mexico"):
    """
    Filtra transacciones realizadas en México y
    conserva las variables numéricas y la etiqueta.
    """

    # Filtrar por país
    df_mexico = df.loc[
        df["merchant_country"] == country
    ].copy()

    # Seleccionar columnas numéricas
    numeric_columns = df_mexico.select_dtypes(
        include="number"
    ).columns.tolist()

    # Excluir variables con fuga de información
    excluded_columns = ["fraud_amount_lost"]

    feature_columns = [
        col for col in numeric_columns
        if col not in excluded_columns
        and col != "is_fraud"
    ]

    # Mantener características y etiqueta
    return df_mexico[
        feature_columns + ["is_fraud"]
    ].copy()
