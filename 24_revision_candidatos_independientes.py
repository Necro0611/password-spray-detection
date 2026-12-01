"""
Revisión de viabilidad para una evaluación con registros reservados.

Busca eventos del CSV original que:
- Ocurran después del fin de validación.
- No pertenezcan a las filas seleccionadas por el paso 01.
- No estén marcados como Is Attack IP.
- No utilicen usuarios ni IP presentes en el experimento previo.

Este script:
- Lee el CSV por bloques.
- No modifica ni crea datasets.
- Solo imprime cantidades agregadas.

Importante:
Los registros provienen del mismo dataset sintético; encontrar
candidatos no convierte la prueba en una validación externa.
"""

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

SOURCE_CSV = Path(
    r"C:\Users\USUARIO\OneDrive\Documentos"
    r"\ProyectoTesis\rba-dataset.csv"
)

EXPERIMENTAL_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "dataset_experimental.parquet"
)

CHUNK_SIZE = 500_000

# Debe coincidir con el paso 01.
HASH_MODULUS = 20

CSV_COLUMNS = [
    "index",
    "Login Timestamp",
    "User ID",
    "IP Address",
    "Is Attack IP",
]


def normalize_users(series):
    """
    Convierte identificadores a texto y elimina un posible sufijo .0
    generado por la representación de números enteros como decimales.
    """
    result = series.astype("string").str.strip()

    return result.str.replace(
        r"^([0-9]+)\.0$",
        r"\1",
        regex=True,
    )


def normalize_ips(series):
    return series.astype("string").str.strip()


def main():
    if not SOURCE_CSV.exists():
        raise FileNotFoundError(
            f"No se encontró el CSV: {SOURCE_CSV}"
        )

    if not EXPERIMENTAL_FILE.exists():
        raise FileNotFoundError(
            "No se encontró el dataset experimental: "
            f"{EXPERIMENTAL_FILE}"
        )

    print("Cargando usuarios y fuentes del experimento previo...")

    previous = pd.read_parquet(
        EXPERIMENTAL_FILE,
        columns=[
            "Login Timestamp",
            "User ID",
            "IP Address",
            "dataset_split",
        ],
    )

    previous["Login Timestamp"] = pd.to_datetime(
        previous["Login Timestamp"],
        errors="coerce",
    )

    validation_dates = previous.loc[
        previous["dataset_split"] == "validation",
        "Login Timestamp",
    ]

    if validation_dates.empty:
        raise RuntimeError(
            "No se encontró la partición de validación."
        )

    validation_end = validation_dates.max()

    if pd.isna(validation_end):
        raise RuntimeError(
            "No se pudo determinar el fin de validación."
        )

    used_users = set(
        normalize_users(previous["User ID"])
        .dropna()
        .tolist()
    )

    used_ips = set(
        normalize_ips(previous["IP Address"])
        .dropna()
        .tolist()
    )

    print(f"Fin de validación: {validation_end}")
    print(f"Usuarios previos: {len(used_users):,}")
    print(f"Fuentes previas: {len(used_ips):,}")

    del previous

    counters = {
        "rows_read": 0,
        "invalid_index": 0,
        "invalid_timestamp": 0,
        "unknown_attack_flag": 0,
        "after_validation": 0,
        "not_selected_by_modulus": 0,
        "not_flagged_attack_ip": 0,
        "with_user_and_ip": 0,
        "new_users_and_ips": 0,
    }

    candidate_users = set()
    candidate_ips = set()

    candidate_min = None
    candidate_max = None

    reader = pd.read_csv(
        SOURCE_CSV,
        usecols=CSV_COLUMNS,
        chunksize=CHUNK_SIZE,
        dtype={
            "User ID": "string",
            "IP Address": "string",
            "Is Attack IP": "string",
        },
    )

    print("\nRevisando el CSV por bloques...")

    for block_number, chunk in enumerate(reader, start=1):
        counters["rows_read"] += len(chunk)

        indexes = pd.to_numeric(
            chunk["index"],
            errors="coerce",
        )

        timestamps = pd.to_datetime(
            chunk["Login Timestamp"],
            errors="coerce",
        )

        users = normalize_users(chunk["User ID"])
        ips = normalize_ips(chunk["IP Address"])

        attack_flag = (
            chunk["Is Attack IP"]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        known_flag = attack_flag.isin(
            ["true", "false"]
        )

        counters["invalid_index"] += int(
            indexes.isna().sum()
        )

        counters["invalid_timestamp"] += int(
            timestamps.isna().sum()
        )

        counters["unknown_attack_flag"] += int(
            (~known_flag.fillna(False)).sum()
        )

        after_validation = timestamps > validation_end

        # El paso 01 seleccionó filas cuyo index % 20 == 0.
        # Aquí revisamos las que NO cumplen esa condición.
        not_selected = (
            indexes.notna()
            & (indexes % HASH_MODULUS != 0)
        )

        not_flagged = attack_flag.eq("false").fillna(False)

        valid_identity = (
            users.notna()
            & ips.notna()
            & users.ne("")
            & ips.ne("")
        ).fillna(False)

        stage_1 = after_validation.fillna(False)

        stage_2 = stage_1 & not_selected

        stage_3 = stage_2 & not_flagged

        stage_4 = stage_3 & valid_identity

        new_user = ~users.isin(used_users)
        new_ip = ~ips.isin(used_ips)

        final = (
            stage_4
            & new_user.fillna(False)
            & new_ip.fillna(False)
        )

        counters["after_validation"] += int(
            stage_1.sum()
        )

        counters["not_selected_by_modulus"] += int(
            stage_2.sum()
        )

        counters["not_flagged_attack_ip"] += int(
            stage_3.sum()
        )

        counters["with_user_and_ip"] += int(
            stage_4.sum()
        )

        counters["new_users_and_ips"] += int(
            final.sum()
        )

        if final.any():
            candidate_users.update(
                users.loc[final].dropna().tolist()
            )

            candidate_ips.update(
                ips.loc[final].dropna().tolist()
            )

            block_min = timestamps.loc[final].min()
            block_max = timestamps.loc[final].max()

            if candidate_min is None or block_min < candidate_min:
                candidate_min = block_min

            if candidate_max is None or block_max > candidate_max:
                candidate_max = block_max

        print(
            f"Bloque {block_number}: "
            f"leídas={counters['rows_read']:,} | "
            f"candidatas={counters['new_users_and_ips']:,}"
        )

    print("\n" + "=" * 72)
    print("RESULTADOS DE VIABILIDAD")
    print("=" * 72)

    print(f"Filas leídas: {counters['rows_read']:,}")

    print(
        "Índices inválidos: "
        f"{counters['invalid_index']:,}"
    )

    print(
        "Fechas inválidas: "
        f"{counters['invalid_timestamp']:,}"
    )

    print(
        "Valores de Is Attack IP no reconocidos: "
        f"{counters['unknown_attack_flag']:,}"
    )

    print(
        "\nEventos posteriores al fin de validación: "
        f"{counters['after_validation']:,}"
    )

    print(
        "De ellos, filas no seleccionadas por el módulo 20: "
        f"{counters['not_selected_by_modulus']:,}"
    )

    print(
        "De ellos, no marcados como IP de ataque: "
        f"{counters['not_flagged_attack_ip']:,}"
    )

    print(
        "De ellos, con usuario e IP disponibles: "
        f"{counters['with_user_and_ip']:,}"
    )

    print(
        "De ellos, con usuario e IP no vistos en el experimento: "
        f"{counters['new_users_and_ips']:,}"
    )

    print(
        f"\nUsuarios candidatos únicos: {len(candidate_users):,}"
    )

    print(
        f"Fuentes candidatas únicas: {len(candidate_ips):,}"
    )

    print(f"Primera fecha candidata: {candidate_min}")
    print(f"Última fecha candidata: {candidate_max}")

    print(
        "\nNOTA: Is Attack IP = False no garantiza que un evento "
        "sea legítimo. El resultado solo informa disponibilidad; "
        "todavía no genera una prueba independiente."
    )


if __name__ == "__main__":
    main()