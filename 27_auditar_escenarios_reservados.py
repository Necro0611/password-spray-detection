"""
Auditoría de los cuatro escenarios reservados.

Comprueba:
- Hashes registrados en el informe de construcción.
- Conteos de fondo, ataques y campañas.
- Tipos de datos y etiquetas.
- Igualdad del fondo entre escenarios.
- Correspondencia de los eventos de ataque entre escenarios.
- Usuarios, intentos e intervalos de cada campaña.
- Relación entre las fuentes exclusivas y compartidas.

No ejecuta modelos ni modifica los Parquet auditados.
"""

from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype


BASE_DIR = Path(__file__).resolve().parent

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
        description="Audita los escenarios reservados."
    )

    parser.add_argument(
        "scenario_folder",
        help=(
            "Carpeta que contiene los cuatro Parquet y "
            "el informe de escenarios."
        ),
    )

    return parser.parse_args()


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def load_inputs(folder):
    report_file = (
        folder / "informe_escenarios_reservados.json"
    )

    manifest_file = folder / "campanas_base.csv"

    if not report_file.exists():
        raise FileNotFoundError(
            f"No se encontró: {report_file}"
        )

    if not manifest_file.exists():
        raise FileNotFoundError(
            f"No se encontró: {manifest_file}"
        )

    with report_file.open("r", encoding="utf-8") as file:
        report = json.load(file)

    manifest = pd.read_csv(manifest_file)

    required_manifest = {
        "campaign_id",
        "campaign_start_at",
        "background_anchor_at",
        "target_users",
        "attempts_per_user",
        "total_attempts",
        "fast_interval_seconds",
        "slow_interval_seconds",
        "shared_source",
        "exclusive_source",
        "source_asn",
    }

    missing = sorted(
        required_manifest - set(manifest.columns)
    )

    if missing:
        raise ValueError(
            "Faltan columnas en campanas_base.csv:\n"
            + "\n".join(missing)
        )

    return report, manifest, manifest_file


def main():
    args = parse_arguments()

    folder = Path(args.scenario_folder)

    if not folder.is_absolute():
        folder = BASE_DIR / folder

    folder = folder.resolve()

    if not folder.exists():
        raise FileNotFoundError(
            f"No se encontró la carpeta: {folder}"
        )

    report, manifest, manifest_file = load_inputs(folder)

    errors = []
    warnings = []
    checks = {}

    expected_campaigns = int(
        report["protocol"]["campaign_base_count"]
    )

    warmup_end = pd.Timestamp(
        report["protocol"]["warmup_end"]
    )

    # ------------------------------------------------------------
    # 1. Verificación del manifiesto
    # ------------------------------------------------------------
    expected_manifest_hash = report["files"][
        "campaign_manifest_sha256"
    ]

    actual_manifest_hash = sha256_file(manifest_file)

    checks["manifest_hash_matches"] = (
        actual_manifest_hash == expected_manifest_hash
    )

    if not checks["manifest_hash_matches"]:
        errors.append(
            "El hash de campanas_base.csv no coincide."
        )

    if manifest["campaign_id"].duplicated().any():
        errors.append(
            "Hay campaign_id duplicados en el manifiesto."
        )

    if len(manifest) != expected_campaigns:
        errors.append(
            "La cantidad de campañas del manifiesto no coincide "
            "con el protocolo."
        )

    manifest = manifest.set_index(
        "campaign_id",
        drop=False,
    )

    frames = {}
    background_reference = None
    attack_reference = None

    # ------------------------------------------------------------
    # 2. Lectura y revisión individual
    # ------------------------------------------------------------
    for name, config in SCENARIOS.items():
        print(f"Auditando {name}...")

        scenario_info = report["scenarios"][name]
        file_path = folder / scenario_info["file"]

        if not file_path.exists():
            errors.append(
                f"No se encontró el archivo de {name}."
            )
            continue

        actual_hash = sha256_file(file_path)
        expected_hash = scenario_info["sha256"]

        hash_matches = actual_hash == expected_hash

        if not hash_matches:
            errors.append(
                f"El hash del escenario {name} no coincide."
            )

        df = pd.read_parquet(file_path)

        required_columns = {
            "index",
            "Login Timestamp",
            "User ID",
            "IP Address",
            "ASN",
            "Login Successful",
            "dataset_split",
            "is_password_spray_event",
            "campaign_id",
            "campaign_start_at",
        }

        missing = sorted(
            required_columns - set(df.columns)
        )

        if missing:
            errors.append(
                f"Faltan columnas en {name}: {missing}"
            )
            continue

        if not is_bool_dtype(
            df["Login Successful"].dtype
        ):
            errors.append(
                f"Login Successful no es booleano en {name}; "
                f"tipo encontrado: {df['Login Successful'].dtype}"
            )

        if df["Login Successful"].isna().any():
            errors.append(
                f"Hay valores nulos de Login Successful en {name}."
            )

        df["Login Timestamp"] = pd.to_datetime(
            df["Login Timestamp"],
            errors="coerce",
        )

        df["campaign_start_at"] = pd.to_datetime(
            df["campaign_start_at"],
            errors="coerce",
        )

        if df["Login Timestamp"].isna().any():
            errors.append(
                f"Hay timestamps inválidos en {name}."
            )

        if df["index"].duplicated().any():
            errors.append(
                f"Hay índices duplicados en {name}."
            )

        if not df["is_password_spray_event"].isin(
            [0, 1]
        ).all():
            errors.append(
                f"Hay etiquetas distintas de 0 y 1 en {name}."
            )

        background = df.loc[
            df["is_password_spray_event"] == 0
        ].copy()

        attacks = df.loc[
            df["is_password_spray_event"] == 1
        ].copy()

        if background["campaign_id"].notna().any():
            errors.append(
                f"Hay eventos de fondo con campaign_id en {name}."
            )

        if attacks["campaign_id"].isna().any():
            errors.append(
                f"Hay ataques sin campaign_id en {name}."
            )

        if attacks["campaign_start_at"].isna().any():
            errors.append(
                f"Hay ataques sin inicio de campaña en {name}."
            )

        if not attacks.empty:
            if attacks["Login Successful"].any():
                errors.append(
                    f"Hay ataques con inicio de sesión exitoso "
                    f"en {name}."
                )

            if (
                attacks["Login Timestamp"] < warmup_end
            ).any():
                errors.append(
                    f"Hay ataques durante el periodo inicial "
                    f"de historial en {name}."
                )

        scenario_check = {
            "hash_matches": hash_matches,
            "total_events": int(len(df)),
            "background_events": int(len(background)),
            "attack_events": int(len(attacks)),
            "campaigns": int(
                attacks["campaign_id"].nunique()
            ),
            "login_successful_dtype": str(
                df["Login Successful"].dtype
            ),
        }

        checks[name] = scenario_check

        for field in [
            "total_events",
            "background_events",
            "attack_events",
            "campaigns",
        ]:
            if scenario_check[field] != int(
                scenario_info[field]
            ):
                errors.append(
                    f"El conteo {field} no coincide en {name}."
                )

        # Ordenamos por índice para comparar los mismos eventos.
        background = background.sort_values(
            "index",
            kind="mergesort",
        ).set_index("index")

        attacks = attacks.sort_values(
            "index",
            kind="mergesort",
        ).set_index("index")

        if background_reference is None:
            background_reference = background
        elif not background.equals(background_reference):
            errors.append(
                f"El fondo de {name} no coincide exactamente "
                "con el fondo de referencia."
            )

        # Entre escenarios se permite cambiar timestamp e IP.
        # El ASN debe mantenerse, de acuerdo con el generador usado.
        comparable_attacks = attacks.drop(
            columns=[
                "Login Timestamp",
                "IP Address",
            ]
        )

        if attack_reference is None:
            attack_reference = comparable_attacks
        elif not comparable_attacks.equals(attack_reference):
            errors.append(
                f"Los ataques de {name} cambian en campos "
                "distintos de timestamp e IP."
            )

        frames[name] = {
            "background": background,
            "attacks": attacks,
        }

    if len(frames) != len(SCENARIOS):
        errors.append(
            "No se pudieron cargar todos los escenarios."
        )

    # ------------------------------------------------------------
    # 3. Comparación entre escenarios
    # ------------------------------------------------------------
    if len(frames) == len(SCENARIOS):
        a = frames["A_rapido_exclusiva"]["attacks"]
        b = frames["B_lento_exclusiva"]["attacks"]
        c = frames["C_rapido_compartida"]["attacks"]
        d = frames["D_lento_compartida"]["attacks"]

        if not a["Login Timestamp"].equals(
            c["Login Timestamp"]
        ):
            errors.append(
                "Los timestamps rápidos no coinciden entre A y C."
            )

        if not b["Login Timestamp"].equals(
            d["Login Timestamp"]
        ):
            errors.append(
                "Los timestamps lentos no coinciden entre B y D."
            )

        if not a["IP Address"].equals(b["IP Address"]):
            errors.append(
                "Las fuentes exclusivas no coinciden entre A y B."
            )

        if not c["IP Address"].equals(d["IP Address"]):
            errors.append(
                "Las fuentes compartidas no coinciden entre C y D."
            )

        background_ips = set(
            background_reference["IP Address"]
            .dropna()
            .astype(str)
        )

        exclusive_ips = set(
            a["IP Address"].dropna().astype(str)
        )

        shared_ips = set(
            c["IP Address"].dropna().astype(str)
        )

        if exclusive_ips & background_ips:
            errors.append(
                "Una o más fuentes exclusivas aparecen en el fondo."
            )

        if not shared_ips.issubset(background_ips):
            errors.append(
                "Una o más fuentes compartidas no aparecen "
                "en el fondo."
            )

        checks["source_checks"] = {
            "exclusive_sources": len(exclusive_ips),
            "exclusive_sources_in_background": len(
                exclusive_ips & background_ips
            ),
            "shared_sources": len(shared_ips),
            "shared_sources_missing_from_background": len(
                shared_ips - background_ips
            ),
        }

    # ------------------------------------------------------------
    # 4. Revisión por campaña y escenario
    # ------------------------------------------------------------
    checked_campaigns = 0

    for name, config in SCENARIOS.items():
        if name not in frames:
            continue

        attacks = frames[name]["attacks"].reset_index()
        background = (
            frames[name]["background"]
            .reset_index()
        )

        grouped = {
            str(campaign_id): group.sort_values(
                ["Login Timestamp", "index"],
                kind="mergesort",
            )
            for campaign_id, group in attacks.groupby(
                "campaign_id"
            )
        }

        for campaign_id, row in manifest.iterrows():
            campaign_id = str(campaign_id)

            if campaign_id not in grouped:
                errors.append(
                    f"Falta {campaign_id} en {name}."
                )
                continue

            group = grouped[campaign_id]
            checked_campaigns += 1

            start = pd.Timestamp(
                row["campaign_start_at"]
            )

            expected_interval = int(
                row["fast_interval_seconds"]
                if config["speed"] == "fast"
                else row["slow_interval_seconds"]
            )

            expected_source = str(
                row["exclusive_source"]
                if config["source"] == "exclusive"
                else row["shared_source"]
            )

            if len(group) != int(row["total_attempts"]):
                errors.append(
                    f"Número de intentos incorrecto: "
                    f"{campaign_id} en {name}."
                )

            if group["User ID"].nunique() != int(
                row["target_users"]
            ):
                errors.append(
                    f"Número de usuarios incorrecto: "
                    f"{campaign_id} en {name}."
                )

            attempts_by_user = group.groupby(
                "User ID"
            ).size()

            if not (
                attempts_by_user
                == int(row["attempts_per_user"])
            ).all():
                errors.append(
                    f"Intentos por usuario incorrectos: "
                    f"{campaign_id} en {name}."
                )

            if group["Login Timestamp"].iloc[0] != start:
                errors.append(
                    f"Inicio incorrecto: {campaign_id} en {name}."
                )

            if group["IP Address"].astype(str).nunique() != 1:
                errors.append(
                    f"Más de una fuente: {campaign_id} en {name}."
                )
            elif (
                str(group["IP Address"].iloc[0])
                != expected_source
            ):
                errors.append(
                    f"Fuente distinta al manifiesto: "
                    f"{campaign_id} en {name}."
                )

            intervals = (
                group["Login Timestamp"]
                .diff()
                .dropna()
                .dt.total_seconds()
            )

            if not np.allclose(
                intervals.to_numpy(),
                expected_interval,
                rtol=0,
                atol=0.000001,
            ):
                errors.append(
                    f"Intervalos incorrectos: "
                    f"{campaign_id} en {name}."
                )

            if config["source"] == "shared":
                anchor_time = pd.Timestamp(
                    row["background_anchor_at"]
                )

                anchor = background.loc[
                    (
                        background["IP Address"].astype(str)
                        == expected_source
                    )
                    & (
                        background["Login Timestamp"]
                        == anchor_time
                    )
                ]

                if anchor.empty:
                    errors.append(
                        f"No se encontró el evento previo: "
                        f"{campaign_id} en {name}."
                    )
                elif start - anchor_time != pd.Timedelta(seconds=1):
                    errors.append(
                        f"El evento previo no está exactamente "
                        f"un segundo antes: {campaign_id} en {name}."
                    )

    checks["campaign_scenario_pairs_checked"] = (
        checked_campaigns
    )

    # ------------------------------------------------------------
    # 5. Advertencias metodológicas
    # ------------------------------------------------------------
    warnings.extend(
        [
            (
                "La auditoría verifica estructura y consistencia; "
                "no ejecuta build_causal_features ni demuestra "
                "por sí sola ausencia completa de información futura."
            ),
            (
                "Las 25 campañas se reutilizan en cuatro escenarios "
                "emparejados; no son 100 campañas independientes."
            ),
            (
                "El evento previo de la fuente compartida se fija "
                "un segundo antes del inicio, una condición artificial."
            ),
            (
                "El fondo es sintético y no marcado como IP de ataque; "
                "esto no garantiza que todos sus eventos sean legítimos."
            ),
        ]
    )

    result = {
        "status": "APROBADA" if not errors else "CON_ERRORES",
        "scenario_folder": str(folder),
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
    }

    output_dir = (
        folder
        / (
            "auditoria_"
            + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    output_file = output_dir / "informe_auditoria.json"

    with output_file.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print("=" * 72)
    print(f"ESTADO: {result['status']}")
    print("=" * 72)

    if errors:
        print("\nERRORES:")
        for error in errors:
            print(f"- {error}")
    else:
        print(
            "\nNo se encontraron errores en las "
            "comprobaciones realizadas."
        )

    print("\nADVERTENCIAS:")
    for warning in warnings:
        print(f"- {warning}")

    print(f"\nInforme: {output_file}")

    if errors:
        raise SystemExit(
            "La auditoría terminó con errores. "
            "No ejecutes todavía la evaluación de modelos."
        )


if __name__ == "__main__":
    main()