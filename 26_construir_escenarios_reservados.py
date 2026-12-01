"""
Construcción de escenarios reservados para evaluación.

Genera cuatro escenarios emparejados:
A. Rápido y fuente exclusiva.
B. Lento y fuente exclusiva.
C. Rápido y fuente compartida.
D. Lento y fuente compartida.

No carga ni evalúa modelos.
No modifica los archivos originales.

La carpeta del fondo reservado se recibe como argumento.

Ejemplo:
    python 26_construir_escenarios_reservados.py \
        "data/evaluacion_reservada_NOMBRE"
"""

from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

SEED = 2042

CAMPAIGN_COUNT = 25
WARMUP_DAYS = 7

MIN_USERS = 20
MAX_USERS = 60

MIN_ATTEMPTS_PER_USER = 1
MAX_ATTEMPTS_PER_USER = 2

FAST_MIN_SECONDS = 12
FAST_MAX_SECONDS = 30

SLOW_MIN_SECONDS = 90
SLOW_MAX_SECONDS = 180

BACKGROUND_WINDOW_MINUTES = 30

SCENARIOS = {
    "A_rapido_exclusiva": {
        "speed": "fast",
        "source": "exclusive",
    },
    "B_lento_exclusiva": {
        "speed": "slow",
        "source": "exclusive",
    },
    "C_rapido_compartida": {
        "speed": "fast",
        "source": "shared",
    },
    "D_lento_compartida": {
        "speed": "slow",
        "source": "shared",
    },
}


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Construye escenarios a partir del fondo reservado."
        )
    )

    parser.add_argument(
        "reserved_folder",
        help=(
            "Carpeta que contiene fondo_reservado.parquet."
        ),
    )

    return parser.parse_args()


def resolve_reserved_folder(value):
    folder = Path(value)

    if not folder.is_absolute():
        folder = BASE_DIR / folder

    folder = folder.resolve()

    parquet_file = folder / "fondo_reservado.parquet"
    report_file = folder / "informe_fondo_reservado.json"

    if not parquet_file.exists():
        raise FileNotFoundError(
            f"No se encontró: {parquet_file}"
        )

    if not report_file.exists():
        raise FileNotFoundError(
            f"No se encontró: {report_file}"
        )

    return folder, parquet_file, report_file


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def normalize_login_success(series):
    """
    Conversión explícita y segura del resultado de autenticación.

    Evita usar astype(bool) sobre cadenas como "False".
    """
    normalized = (
        series.astype("string")
        .str.strip()
        .str.lower()
    )

    valid = normalized.isin(["true", "false"])

    if not bool(valid.fillna(False).all()):
        invalid_count = int(
            (~valid.fillna(False)).sum()
        )

        raise ValueError(
            "Login Successful contiene "
            f"{invalid_count:,} valores no reconocidos."
        )

    return normalized.map(
        {
            "true": True,
            "false": False,
        }
    ).astype(bool)


def load_background(parquet_file):
    print("Cargando fondo reservado...")

    df = pd.read_parquet(parquet_file)

    required = {
        "index",
        "Login Timestamp",
        "User ID",
        "IP Address",
        "ASN",
        "Device Type",
        "Login Successful",
    }

    missing = sorted(required - set(df.columns))

    if missing:
        raise ValueError(
            "Faltan columnas en el fondo reservado:\n"
            + "\n".join(missing)
        )

    if df.empty:
        raise ValueError(
            "El fondo reservado está vacío."
        )

    df["Login Timestamp"] = pd.to_datetime(
        df["Login Timestamp"],
        errors="coerce",
    )

    if df["Login Timestamp"].isna().any():
        raise ValueError(
            "Hay marcas de tiempo inválidas."
        )

    if df["User ID"].isna().any():
        raise ValueError(
            "Hay eventos sin User ID."
        )

    if df["IP Address"].isna().any():
        raise ValueError(
            "Hay eventos sin IP Address."
        )

    df["index"] = pd.to_numeric(
        df["index"],
        errors="raise",
    ).astype("int64")

    if df["index"].duplicated().any():
        raise ValueError(
            "Hay índices duplicados en el fondo reservado."
        )

    df["Login Successful"] = normalize_login_success(
        df["Login Successful"]
    )

    df = df.sort_values(
        ["Login Timestamp", "index"],
        kind="mergesort",
    ).reset_index(drop=True)

    return df


def select_campaigns(background, rng):
    """
    Selecciona fuentes compartidas con actividad previa y usuarios
    observados durante los primeros siete días del fondo.

    Cada fuente se utiliza para una sola campaña base.
    """
    start = background["Login Timestamp"].min()
    end = background["Login Timestamp"].max()

    warmup_end = start + pd.Timedelta(
        days=WARMUP_DAYS
    )

    max_attempts = (
        MAX_USERS * MAX_ATTEMPTS_PER_USER
    )

    max_duration = pd.Timedelta(
        seconds=(max_attempts - 1) * SLOW_MAX_SECONDS
    )

    # Se suma un segundo porque la campaña empezará un segundo
    # después del evento de fondo usado para seleccionar la fuente.
    latest_anchor = (
        end - max_duration - pd.Timedelta(seconds=1)
    )

    if warmup_end >= latest_anchor:
        raise RuntimeError(
            "El fondo no tiene suficiente periodo para generar "
            "campañas después del historial inicial."
        )

    # Los usuarios y plantillas se toman del historial inicial.
    # Por construcción, cada plantilla precede a las campañas.
    warmup = background.loc[
        background["Login Timestamp"] < warmup_end
    ].copy()

    user_templates = (
        warmup.drop_duplicates(
            subset=["User ID"],
            keep="first",
        )
        .reset_index(drop=True)
    )

    if len(user_templates) < MAX_USERS:
        raise RuntimeError(
            "No hay suficientes usuarios únicos en el "
            "periodo inicial de historial."
        )

    # Fuente compartida: se elige un evento de fondo como ancla.
    # La campaña comenzará un segundo después de ese evento.
    anchors = background.loc[
        (background["Login Timestamp"] >= warmup_end)
        & (background["Login Timestamp"] <= latest_anchor)
        & background["ASN"].notna()
    ].copy()

    anchors = anchors.drop_duplicates(
        subset=["IP Address"],
        keep="first",
    ).reset_index(drop=True)

    if len(anchors) < CAMPAIGN_COUNT:
        raise RuntimeError(
            "No hay suficientes fuentes distintas con eventos "
            "elegibles después del periodo inicial."
        )

    selected_positions = rng.choice(
        len(anchors),
        size=CAMPAIGN_COUNT,
        replace=False,
    )

    selected_anchors = anchors.iloc[
        selected_positions
    ].copy()

    selected_anchors = selected_anchors.sort_values(
        ["Login Timestamp", "index"],
        kind="mergesort",
    ).reset_index(drop=True)

    campaigns = []

    for number, (_, anchor) in enumerate(
        selected_anchors.iterrows(),
        start=1,
    ):
        target_count = int(
            rng.integers(
                MIN_USERS,
                MAX_USERS + 1,
            )
        )

        attempts_per_user = int(
            rng.integers(
                MIN_ATTEMPTS_PER_USER,
                MAX_ATTEMPTS_PER_USER + 1,
            )
        )

        fast_interval = int(
            rng.integers(
                FAST_MIN_SECONDS,
                FAST_MAX_SECONDS + 1,
            )
        )

        slow_interval = int(
            rng.integers(
                SLOW_MIN_SECONDS,
                SLOW_MAX_SECONDS + 1,
            )
        )

        user_positions = rng.choice(
            len(user_templates),
            size=target_count,
            replace=False,
        )

        selected_users = user_templates.iloc[
            user_positions
        ].copy()

        campaign_id = f"RES-TEST-{number:03d}"

        campaign_start = (
            anchor["Login Timestamp"]
            + pd.Timedelta(seconds=1)
        )

        campaigns.append(
            {
                "campaign_id": campaign_id,
                "campaign_start_at": campaign_start,
                "shared_ip": anchor["IP Address"],
                "shared_asn": anchor["ASN"],
                "background_anchor_at": (
                    anchor["Login Timestamp"]
                ),
                "exclusive_source": (
                    f"simulated-reserved-spray-{number:03d}"
                ),
                "target_count": target_count,
                "attempts_per_user": attempts_per_user,
                "fast_interval_seconds": fast_interval,
                "slow_interval_seconds": slow_interval,
                "templates": selected_users,
            }
        )

    return campaigns, warmup_end


def make_attack_events(
    campaigns,
    speed,
    source_type,
    first_attack_index,
):
    """
    Construye la versión de las 25 campañas para un escenario.

    Los usuarios y el número de intentos son los mismos en las
    cuatro versiones de cada campaña.
    """
    rows = []
    next_index = first_attack_index

    for campaign in campaigns:
        interval = (
            campaign["fast_interval_seconds"]
            if speed == "fast"
            else campaign["slow_interval_seconds"]
        )

        source_ip = (
            campaign["shared_ip"]
            if source_type == "shared"
            else campaign["exclusive_source"]
        )

        position = 0

        for _, template in campaign["templates"].iterrows():
            for _ in range(campaign["attempts_per_user"]):
                attack = template.copy()

                attack["index"] = next_index
                next_index -= 1

                attack["Login Timestamp"] = (
                    campaign["campaign_start_at"]
                    + pd.Timedelta(
                        seconds=position * interval
                    )
                )

                attack["IP Address"] = source_ip

                # En ambas versiones se utiliza el ASN del evento
                # de fondo seleccionado como ancla.
                attack["ASN"] = campaign["shared_asn"]

                attack["Login Successful"] = False
                attack["dataset_split"] = "test"
                attack["is_password_spray_event"] = 1
                attack["campaign_id"] = campaign["campaign_id"]
                attack["campaign_start_at"] = (
                    campaign["campaign_start_at"]
                )

                rows.append(attack)
                position += 1

    return pd.DataFrame(rows)


def campaign_manifest(campaigns):
    rows = []

    for campaign in campaigns:
        attempts = (
            campaign["target_count"]
            * campaign["attempts_per_user"]
        )

        rows.append(
            {
                "campaign_id": campaign["campaign_id"],
                "campaign_start_at": str(
                    campaign["campaign_start_at"]
                ),
                "background_anchor_at": str(
                    campaign["background_anchor_at"]
                ),
                "target_users": campaign["target_count"],
                "attempts_per_user": (
                    campaign["attempts_per_user"]
                ),
                "total_attempts": attempts,
                "fast_interval_seconds": (
                    campaign["fast_interval_seconds"]
                ),
                "slow_interval_seconds": (
                    campaign["slow_interval_seconds"]
                ),
                "shared_source": str(
                    campaign["shared_ip"]
                ),
                "exclusive_source": (
                    campaign["exclusive_source"]
                ),
                "source_asn": str(
                    campaign["shared_asn"]
                ),
            }
        )

    return pd.DataFrame(rows)


def validate_attack_version(
    attacks,
    campaigns,
    background_start,
    background_end,
):
    if attacks["campaign_id"].nunique() != CAMPAIGN_COUNT:
        raise RuntimeError(
            "La cantidad de campañas no coincide con la esperada."
        )

    expected_attempts = sum(
        campaign["target_count"]
        * campaign["attempts_per_user"]
        for campaign in campaigns
    )

    if len(attacks) != expected_attempts:
        raise RuntimeError(
            "La cantidad de intentos no coincide "
            "con el manifiesto."
        )

    if attacks["Login Timestamp"].min() < background_start:
        raise RuntimeError(
            "Hay eventos anteriores al fondo reservado."
        )

    if attacks["Login Timestamp"].max() > background_end:
        raise RuntimeError(
            "Hay eventos posteriores al fondo reservado."
        )

    if attacks["index"].duplicated().any():
        raise RuntimeError(
            "Hay índices de ataque duplicados."
        )


def main():
    args = parse_arguments()

    (
        reserved_folder,
        parquet_file,
        previous_report,
    ) = resolve_reserved_folder(
        args.reserved_folder
    )

    background = load_background(parquet_file)

    background_start = background["Login Timestamp"].min()
    background_end = background["Login Timestamp"].max()

    rng = np.random.default_rng(SEED)

    print("Seleccionando campañas y fuentes base...")

    campaigns, warmup_end = select_campaigns(
        background,
        rng,
    )

    # Los eventos de fondo se conservan con etiqueta 0.
    background = background.copy()
    background["dataset_split"] = "test"
    background["is_password_spray_event"] = 0
    background["campaign_id"] = pd.NA
    background["campaign_start_at"] = pd.NaT

    first_attack_index = min(
        int(background["index"].min()),
        0,
    ) - 1

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        reserved_folder
        / f"escenarios_reservados_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    manifest = campaign_manifest(campaigns)

    manifest_file = (
        output_dir / "campanas_base.csv"
    )

    manifest.to_csv(
        manifest_file,
        index=False,
    )

    scenario_results = {}

    for scenario_name, config in SCENARIOS.items():
        print(f"Construyendo {scenario_name}...")

        attacks = make_attack_events(
            campaigns=campaigns,
            speed=config["speed"],
            source_type=config["source"],
            first_attack_index=first_attack_index,
        )

        validate_attack_version(
            attacks,
            campaigns,
            background_start,
            background_end,
        )

        combined = pd.concat(
            [background, attacks],
            ignore_index=True,
        ).sort_values(
            ["Login Timestamp", "index"],
            kind="mergesort",
        ).reset_index(drop=True)

        output_file = (
            output_dir / f"{scenario_name}.parquet"
        )

        combined.to_parquet(
            output_file,
            index=False,
        )

        scenario_results[scenario_name] = {
            "file": output_file.name,
            "total_events": int(len(combined)),
            "background_events": int(len(background)),
            "attack_events": int(len(attacks)),
            "campaigns": int(
                attacks["campaign_id"].nunique()
            ),
            "first_attack": str(
                attacks["Login Timestamp"].min()
            ),
            "last_attack": str(
                attacks["Login Timestamp"].max()
            ),
            "sha256": sha256_file(output_file),
        }

        del attacks
        del combined

    summary = {
        "protocol": {
            "seed": SEED,
            "campaign_base_count": CAMPAIGN_COUNT,
            "warmup_days": WARMUP_DAYS,
            "warmup_end": str(warmup_end),
            "target_users_range": [
                MIN_USERS,
                MAX_USERS,
            ],
            "attempts_per_user_range": [
                MIN_ATTEMPTS_PER_USER,
                MAX_ATTEMPTS_PER_USER,
            ],
            "fast_interval_seconds": [
                FAST_MIN_SECONDS,
                FAST_MAX_SECONDS,
            ],
            "slow_interval_seconds": [
                SLOW_MIN_SECONDS,
                SLOW_MAX_SECONDS,
            ],
            "shared_source_anchor": (
                "Un evento de fondo de la fuente compartida "
                "ocurre un segundo antes del inicio de campaña."
            ),
            "scenario_relationship": (
                "Cada escenario usa las mismas 25 campañas base, "
                "usuarios, horas de inicio y número de intentos."
            ),
        },
        "input": {
            "reserved_folder": str(reserved_folder),
            "background_file": parquet_file.name,
            "background_sha256": sha256_file(
                parquet_file
            ),
            "previous_report": previous_report.name,
            "background_events": int(len(background)),
        },
        "files": {
            "campaign_manifest": manifest_file.name,
            "campaign_manifest_sha256": sha256_file(
                manifest_file
            ),
        },
        "scenarios": scenario_results,
        "limitations": [
            (
                "Los cuatro escenarios son contrafactuales y usan "
                "el mismo fondo sintético."
            ),
            (
                "Las fuentes exclusivas son identificadores "
                "sintéticos, no direcciones IP verificadas."
            ),
            (
                "El ASN de la fuente exclusiva se copia del evento "
                "de fondo usado como ancla; no se valida una relación "
                "real entre esa fuente sintética y el ASN."
            ),
            (
                "Las plantillas de usuario proceden del historial "
                "reservado anterior a las campañas."
            ),
            (
                "No estar marcado como IP de ataque no garantiza "
                "que el fondo sea legítimo."
            ),
            (
                "No se incluyen todos los eventos originales "
                "excluidos al construir el fondo reservado."
            ),
        ],
    }

    summary_file = (
        output_dir / "informe_escenarios_reservados.json"
    )

    with summary_file.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print("=" * 72)
    print("ESCENARIOS CREADOS")
    print("=" * 72)

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
    )

    print(f"\nCarpeta creada: {output_dir}")
    print(
        "No se evaluaron modelos ni se modificaron "
        "los archivos originales."
    )


if __name__ == "__main__":
    main()