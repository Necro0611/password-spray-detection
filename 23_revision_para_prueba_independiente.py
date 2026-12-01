"""
Revisión inicial para diseñar una prueba independiente.

Lee únicamente los archivos existentes y muestra:
- Periodos de entrenamiento, validación y prueba.
- Cantidad de eventos por partición.
- Usuarios y fuentes observados.
- Disponibilidad de las variantes de ablación.
- Existencia y tamaño del CSV original.

No modifica datasets, modelos ni reportes.
"""

from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

SOURCE_CSV = Path(
    r"C:\Users\USUARIO\OneDrive\Documentos"
    r"\ProyectoTesis\rba-dataset.csv"
)

DATASET_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "dataset_experimental.parquet"
)

ABLATION_FOLDER = (
    BASE_DIR
    / "reports"
    / "estudio_ablacion"
    / "ablacion_20261130_160553_922891"
)

ABLATION_MODELS = (
    ABLATION_FOLDER / "modelos_ablacion.pkl"
)


def check_file(path):
    print(f"\nArchivo: {path}")

    if not path.exists():
        print("Estado: NO ENCONTRADO")
        return False

    size_gb = path.stat().st_size / (1024 ** 3)

    print("Estado: disponible")
    print(f"Tamaño aproximado: {size_gb:.2f} GB")

    return True


def main():
    print("=" * 72)
    print("REVISIÓN PARA PRUEBA INDEPENDIENTE")
    print("=" * 72)

    csv_available = check_file(SOURCE_CSV)
    dataset_available = check_file(DATASET_FILE)
    models_available = check_file(ABLATION_MODELS)

    if not dataset_available:
        raise FileNotFoundError(
            "No se encontró dataset_experimental.parquet."
        )

    print("\nCargando columnas necesarias del dataset experimental...")

    columns = [
        "Login Timestamp",
        "User ID",
        "IP Address",
        "dataset_split",
        "is_password_spray_event",
        "campaign_id",
    ]

    df = pd.read_parquet(
        DATASET_FILE,
        columns=columns,
    )

    df["Login Timestamp"] = pd.to_datetime(
        df["Login Timestamp"],
        errors="coerce",
    )

    invalid_dates = int(
        df["Login Timestamp"].isna().sum()
    )

    if invalid_dates:
        raise ValueError(
            f"Se encontraron {invalid_dates:,} fechas inválidas."
        )

    print("\nPERIODOS Y CANTIDADES POR PARTICIÓN")

    summary = (
        df.groupby("dataset_split", dropna=False)
        .agg(
            eventos=("User ID", "size"),
            usuarios_unicos=("User ID", "nunique"),
            fuentes_unicas=("IP Address", "nunique"),
            inicio=("Login Timestamp", "min"),
            fin=("Login Timestamp", "max"),
        )
        .sort_index()
    )

    print(summary.to_string())

    print("\nEVENTOS DE ATAQUE Y CAMPAÑAS")

    attack_summary = (
        df.loc[df["is_password_spray_event"] == 1]
        .groupby("dataset_split")
        .agg(
            eventos_ataque=("User ID", "size"),
            campanas=("campaign_id", "nunique"),
        )
        .sort_index()
    )

    print(attack_summary.to_string())

    if models_available:
        print("\nREVISANDO VARIANTES DE ABLACIÓN...")

        models = joblib.load(ABLATION_MODELS)

        for variant_name, variant_models in models.items():
            names = ", ".join(sorted(variant_models.keys()))
            print(f"- {variant_name}: {names}")

        candidate = (
            models
            .get("sin_historicos_ip_asn", {})
            .get("XGBoost")
        )

        if candidate:
            print(
                "\nUmbral guardado del candidato "
                "XGBoost sin históricos: "
                f"{candidate['threshold']}"
            )
        else:
            print(
                "\nATENCIÓN: no se encontró el candidato "
                "XGBoost sin históricos."
            )

    print("\n" + "=" * 72)
    print("REVISIÓN TERMINADA")
    print("=" * 72)

    print(
        "\nNOTA: esta revisión no analiza todavía las 8 GB del CSV "
        "ni confirma que existan suficientes registros independientes."
    )

    if not csv_available:
        print(
            "ATENCIÓN: el CSV original no está disponible "
            "en la ruta configurada."
        )


if __name__ == "__main__":
    main()