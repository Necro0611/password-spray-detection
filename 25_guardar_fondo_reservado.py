"""
Guarda y revisa el fondo candidato para una evaluación reservada.

Criterios, iguales a la revisión del paso 24:
- Timestamp posterior al final de validación.
- index % 20 != 0.
- Is Attack IP = False.
- Usuario e IP disponibles.
- Usuario e IP no observados en el dataset experimental previo.

Salida:
    data/evaluacion_reservada_FECHA/
        fondo_reservado.parquet
        informe_fondo_reservado.json

No modifica datasets, modelos ni reportes existentes.
No genera campañas ni evalúa modelos.
"""

from pathlib import Path
from datetime import datetime
import json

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

OUTPUT_ROOT = BASE_DIR / "data"

CHUNK_SIZE = 500_000
HASH_MODULUS = 20

# Periodo propuesto solo para revisar disponibilidad de historial.
# Aún no constituye una decisión final del protocolo.
WARMUP_DAYS = 7

CSV_COLUMNS = [
    "index",
    "Login Timestamp",
    "User ID",
    "IP Address",
    "Country",
    "Region",
    "City",
    "ASN",
    "User Agent String",
    "Browser Name and Version",
    "OS Name and Version",
    "Device Type",
    "Login Successful",
    "Is Attack IP",
]


def normalize_users(series):
    result = series.astype("string").str.strip()

    return result.str.replace(
        r"^([0-9]+)\.0$",
        r"\1",
        regex=True,
    )


def normalize_ips(series):
    return series.astype("string").str.strip()


def create_output_directory():
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        OUTPUT_ROOT
        / f"evaluacion_reservada_{timestamp}"
    )

    # Nunca reemplaza una carpeta existente.
    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    return output_dir


def load_previous_entities():
    print("Cargando entidades del experimento anterior...")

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

    return validation_end, used_users, used_ips


def load_candidates(validation_end, used_users, used_ips):
    """
    Lee el CSV por bloques y conserva solo los candidatos.

    El resultado se mantiene en memoria antes de guardarlo.
    """
    kept = []
    rows_read = 0
    selected_total = 0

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

    print("\nRevisando y seleccionando candidatos...")

    for block_number, chunk in enumerate(reader, start=1):
        rows_read += len(chunk)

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

        valid_identity = (
            users.notna()
            & ips.notna()
            & users.ne("")
            & ips.ne("")
        ).fillna(False)

        mask = (
            (timestamps > validation_end).fillna(False)
            & indexes.notna()
            & (indexes % HASH_MODULUS != 0)
            & attack_flag.eq("false").fillna(False)
            & valid_identity
            & (~users.isin(used_users)).fillna(False)
            & (~ips.isin(used_ips)).fillna(False)
        )

        selected = chunk.loc[mask].copy()

        if not selected.empty:
            selected["Login Timestamp"] = timestamps.loc[mask]
            selected["User ID"] = users.loc[mask]
            selected["IP Address"] = ips.loc[mask]

            # Esta variable se utilizó como filtro; no será feature.
            selected = selected.drop(
                columns=["Is Attack IP"]
            )

            kept.append(selected)
            selected_total += len(selected)

        print(
            f"Bloque {block_number}: "
            f"leídas={rows_read:,} | "
            f"seleccionadas={selected_total:,}"
        )

    if not kept:
        raise RuntimeError(
            "No se encontraron eventos candidatos."
        )

    candidates = pd.concat(
        kept,
        ignore_index=True,
    )

    candidates = candidates.sort_values(
        ["Login Timestamp", "index"],
        kind="mergesort",
    ).reset_index(drop=True)

    return candidates, rows_read


def calculate_summary(df, validation_end, rows_read):
    start = df["Login Timestamp"].min()
    end = df["Login Timestamp"].max()

    warmup_end = start + pd.Timedelta(
        days=WARMUP_DAYS
    )

    # Intervalo desde el evento anterior de la misma IP
    # dentro del fondo reservado.
    ordered = df.sort_values(
        ["IP Address", "Login Timestamp", "index"],
        kind="mergesort",
    ).copy()

    previous_time = ordered.groupby(
        "IP Address"
    )["Login Timestamp"].shift()

    elapsed = (
        ordered["Login Timestamp"] - previous_time
    )

    has_previous = previous_time.notna()

    previous_within_30m = (
        has_previous
        & (elapsed >= pd.Timedelta(0))
        & (elapsed <= pd.Timedelta(minutes=30))
    )

    after_warmup = (
        ordered["Login Timestamp"] >= warmup_end
    )

    activity = (
        df.groupby("IP Address", dropna=False)
        .agg(
            events=("index", "size"),
            users=("User ID", "nunique"),
        )
    )

    # También verificamos cuántos registros seleccionados no tenían
    # 0/1 reconocible como resultado de autenticación.
    login_values = (
        df["Login Successful"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    recognized_login = login_values.isin(
        ["true", "false"]
    )

    summary = {
        "source": {
            "csv_path": str(SOURCE_CSV),
            "rows_read": int(rows_read),
            "validation_end": str(validation_end),
            "hash_modulus": HASH_MODULUS,
        },
        "reserved_background": {
            "events": int(len(df)),
            "unique_users": int(df["User ID"].nunique()),
            "unique_ips": int(df["IP Address"].nunique()),
            "first_timestamp": str(start),
            "last_timestamp": str(end),
            "missing_asn_events": int(df["ASN"].isna().sum()),
            "missing_device_type_events": int(
                df["Device Type"].isna().sum()
            ),
            "unrecognized_login_result_events": int(
                (~recognized_login.fillna(False)).sum()
            ),
        },
        "ip_activity": {
            "ips_with_one_event": int(
                (activity["events"] == 1).sum()
            ),
            "ips_with_two_or_more_events": int(
                (activity["events"] >= 2).sum()
            ),
            "events_with_previous_event_same_ip": int(
                has_previous.sum()
            ),
            "events_with_previous_event_same_ip_within_30m": int(
                previous_within_30m.sum()
            ),
            "ips_with_repeated_event_within_30m": int(
                ordered.loc[
                    previous_within_30m,
                    "IP Address",
                ].nunique()
            ),
        },
        "proposed_warmup_review": {
            "warmup_days": WARMUP_DAYS,
            "proposed_warmup_end": str(warmup_end),
            "events_after_warmup": int(
                after_warmup.sum()
            ),
            "events_after_warmup_with_previous_same_ip_30m": int(
                (after_warmup & previous_within_30m).sum()
            ),
            "ips_after_warmup_with_previous_same_ip_30m": int(
                ordered.loc[
                    after_warmup & previous_within_30m,
                    "IP Address",
                ].nunique()
            ),
        },
        "limitations": [
            (
                "El fondo procede del mismo dataset sintético "
                "utilizado en los experimentos anteriores."
            ),
            (
                "No estar marcado como IP de ataque no garantiza "
                "que un evento sea legítimo."
            ),
            (
                "El periodo se superpone temporalmente con la prueba "
                "exploratoria anterior."
            ),
            (
                "Los conteos de historial se calculan solo sobre el "
                "fondo reservado y pueden omitir eventos excluidos."
            ),
        ],
    }

    return summary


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

    validation_end, used_users, used_ips = (
        load_previous_entities()
    )

    print(f"Fin de validación: {validation_end}")
    print(f"Usuarios previos: {len(used_users):,}")
    print(f"Fuentes previas: {len(used_ips):,}")

    candidates, rows_read = load_candidates(
        validation_end,
        used_users,
        used_ips,
    )

    print("\nCalculando informe de disponibilidad...")

    summary = calculate_summary(
        candidates,
        validation_end,
        rows_read,
    )

    # La carpeta se crea al finalizar la selección.
    output_dir = create_output_directory()

    parquet_file = (
        output_dir / "fondo_reservado.parquet"
    )

    report_file = (
        output_dir / "informe_fondo_reservado.json"
    )

    candidates.to_parquet(
        parquet_file,
        index=False,
    )

    with report_file.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 72)
    print("FONDO RESERVADO CREADO")
    print("=" * 72)

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
    )

    print(f"\nDataset: {parquet_file}")
    print(f"Informe: {report_file}")
    print(
        "\nNo se modificaron los archivos originales."
    )

    if len(candidates) != 552_495:
        print(
            "\nAVISO: la cantidad no coincide con los 552,495 "
            "candidatos de la revisión anterior. Comparte el informe "
            "para investigar la diferencia antes de continuar."
        )


if __name__ == "__main__":
    main()