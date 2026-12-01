"""
Prueba adicional: fuentes compartidas con el tráfico de fondo.

Para cada campaña original de test:
- Busca una IP con actividad de fondo durante los 30 minutos
  anteriores al inicio.
- Asigna esa IP a los eventos de la campaña.
- Asigna el ASN observado en el evento de fondo seleccionado.
- Conserva las fechas, usuarios y número de intentos.

No reentrena modelos ni modifica archivos originales.
Los resultados se guardan en una carpeta nueva.
"""

from pathlib import Path
from datetime import datetime
import importlib.util
import json
import os
import numpy as np
import pandas as pd

from pipeline_utils import build_causal_features


BASE_DIR = Path(__file__).resolve().parent
HELPER_FILE = BASE_DIR / "14_prueba_velocidad_controlada.py"

DATASET_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "dataset_experimental.parquet"
)

OUTPUT_ROOT = (
    BASE_DIR
    / "reports"
    / "pruebas_adicionales"
)

SEED = int(os.environ.get("TESIS_SEED_FUENTES", "2031"))
BACKGROUND_WINDOW_MINUTES = 30


def load_helper():
    if not HELPER_FILE.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo auxiliar: {HELPER_FILE}"
        )

    spec = importlib.util.spec_from_file_location(
        "prueba_velocidad_controlada",
        HELPER_FILE,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "No se pudo cargar el archivo 14."
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def load_dataset():
    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset: {DATASET_FILE}"
        )

    print("Cargando dataset experimental...")

    df = pd.read_parquet(DATASET_FILE)

    required = {
        "index",
        "Login Timestamp",
        "IP Address",
        "ASN",
        "User ID",
        "dataset_split",
        "is_password_spray_event",
        "campaign_id",
        "campaign_start_at",
    }

    missing = sorted(required - set(df.columns))

    if missing:
        raise ValueError(
            "Faltan columnas:\n"
            + "\n".join(f"- {name}" for name in missing)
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
        raise ValueError(
            "Hay marcas de tiempo inválidas en el dataset."
        )

    return df


def create_scenario(df):
    """
    Selecciona una fuente de fondo diferente para cada campaña.

    La fuente debe tener al menos un evento de fondo dentro de los
    30 minutos anteriores al inicio de la campaña.
    """
    rng = np.random.default_rng(SEED)

    attack_mask = (
        (df["dataset_split"] == "test")
        & (df["is_password_spray_event"] == 1)
        & df["campaign_id"].notna()
    )

    attacks = df.loc[attack_mask].copy()
    remaining = df.loc[~attack_mask].copy()

    background = df.loc[
        (df["dataset_split"] == "test")
        & (df["is_password_spray_event"] == 0)
    ].copy()

    if attacks["campaign_id"].nunique() != 45:
        raise RuntimeError(
            "No se encontraron exactamente 45 campañas de test."
        )

    if background.empty:
        raise RuntimeError(
            "No se encontró tráfico de fondo en test."
        )

    background = background.sort_values(
        ["Login Timestamp", "index"],
        kind="mergesort",
    )

    campaign_starts = (
        attacks.groupby("campaign_id")["campaign_start_at"]
        .agg(["min", "max"])
        .reset_index()
    )

    if campaign_starts[["min", "max"]].isna().any().any():
        raise RuntimeError(
            "Hay campañas sin fecha de inicio válida."
        )

    if (campaign_starts["min"] != campaign_starts["max"]).any():
        raise RuntimeError(
            "Hay campañas con más de una fecha de inicio."
        )

    campaign_starts = campaign_starts.sort_values(
        ["min", "campaign_id"],
        kind="mergesort",
    )

    used_ips = set()
    modified_groups = []
    mapping = []
    unavailable = []

    for _, campaign in campaign_starts.iterrows():
        campaign_id = campaign["campaign_id"]
        start = campaign["min"]

        window_start = start - pd.Timedelta(
            minutes=BACKGROUND_WINDOW_MINUTES
        )

        candidates = background.loc[
            (background["Login Timestamp"] >= window_start)
            & (background["Login Timestamp"] < start)
            & background["IP Address"].notna()
            & background["ASN"].notna()
        ].copy()

        # Una fila por IP: se conserva su evento de fondo más reciente.
        candidates = candidates.drop_duplicates(
            subset=["IP Address"],
            keep="last",
        )

        candidates = candidates.loc[
            ~candidates["IP Address"].astype(str).isin(used_ips)
        ]

        if candidates.empty:
            unavailable.append(str(campaign_id))
            continue

        selected_position = int(
            rng.integers(0, len(candidates))
        )

        selected = candidates.iloc[selected_position]
        shared_ip = selected["IP Address"]
        shared_asn = selected["ASN"]

        used_ips.add(str(shared_ip))

        group = attacks.loc[
            attacks["campaign_id"] == campaign_id
        ].copy()

        original_ip_count = group["IP Address"].nunique()

        if original_ip_count != 1:
            raise RuntimeError(
                f"La campaña {campaign_id} tiene "
                f"{original_ip_count} fuentes originales; "
                "el script espera una sola."
            )

        original_ip = group["IP Address"].iloc[0]

        # Cambios deliberados en los eventos de ataque:
        # fuente IP y ASN asociado a la fuente seleccionada.
        group["IP Address"] = shared_ip
        group["ASN"] = shared_asn

        modified_groups.append(group)

        mapping.append(
            {
                "campaign_id": str(campaign_id),
                "campaign_start_at": str(start),
                "original_source": str(original_ip),
                "shared_source": str(shared_ip),
                "shared_asn": str(shared_asn),
                "last_background_event_at": str(
                    selected["Login Timestamp"]
                ),
                "seconds_since_background_event": float(
                    (
                        start - selected["Login Timestamp"]
                    ).total_seconds()
                ),
                "attack_events": int(len(group)),
            }
        )

    if unavailable:
        raise RuntimeError(
            "No se encontró una fuente distinta con actividad "
            f"en los {BACKGROUND_WINDOW_MINUTES} minutos anteriores "
            f"para {len(unavailable)} campaña(s): {unavailable}.\n"
            "La prueba se detuvo sin crear resultados. Comparte "
            "este mensaje para revisar el diseño."
        )

    modified_attacks = pd.concat(
        modified_groups,
        ignore_index=True,
    )

    if len(modified_attacks) != len(attacks):
        raise RuntimeError(
            "La cantidad de eventos de ataque cambió inesperadamente."
        )

    scenario = pd.concat(
        [remaining, modified_attacks],
        ignore_index=True,
    ).sort_values(
        ["Login Timestamp", "index"],
        kind="mergesort",
    ).reset_index(drop=True)

    mapping_df = pd.DataFrame(mapping)

    if mapping_df["shared_source"].nunique() != 45:
        raise RuntimeError(
            "Las fuentes seleccionadas no son únicas por campaña."
        )

    return scenario, mapping_df


def main():
    helper = load_helper()

    # Comprueba que existan dataset, modelos, scaler y resultados.
    helper.validate_files()

    df = load_dataset()

    print(
        "Buscando fuentes con actividad previa "
        "para las 45 campañas..."
    )

    # Se realiza antes de crear la carpeta de salida.
    scenario, mapping = create_scenario(df)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        OUTPUT_ROOT / f"fuentes_compartidas_{timestamp}"
    )

    output_dir.mkdir(parents=True, exist_ok=False)

    mapping.to_csv(
        output_dir / "fuentes_asignadas.csv",
        index=False,
    )

    print(
        "Fuentes asignadas. Calculando características causales..."
    )
    print(
        "Esta etapa puede tardar varios minutos."
    )

    features = build_causal_features(scenario)

    test = (
        features.loc[features["dataset_split"] == "test"]
        .sort_values("Login Timestamp", kind="mergesort")
        .reset_index(drop=True)
    )

    attack_events = int(
        test["is_password_spray_event"].sum()
    )

    campaign_count = int(
        test["campaign_id"].nunique()
    )

    print(f"Eventos de test: {len(test):,}")
    print(f"Eventos de ataque: {attack_events:,}")
    print(f"Campañas: {campaign_count:,}")

    if campaign_count != 45:
        raise RuntimeError(
            "La cantidad de campañas cambió inesperadamente."
        )

    # Reutiliza la evaluación del archivo 14:
    # modelos y umbrales existentes, sin reentrenamiento.
    results, paired_comparisons = helper.evaluate_scenario(
        test,
        output_dir,
    )

    summary = {
        "experiment": {
            "name": "fuentes_compartidas",
            "seed": SEED,
            "background_window_minutes": (
                BACKGROUND_WINDOW_MINUTES
            ),
            "campaigns": campaign_count,
            "attack_events": attack_events,
            "description": (
                "Cada campaña usa una fuente diferente que presentó "
                "actividad de fondo durante los 30 minutos anteriores. "
                "Se modificaron la IP y el ASN de los eventos de ataque."
            ),
        },
        "results": results,
        "paired_latency_comparisons": paired_comparisons,
    }

    with (
        output_dir / "resumen_fuentes_compartidas.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    table = pd.DataFrame.from_dict(
        results,
        orient="index",
    )

    table.to_csv(
        output_dir / "resultados_fuentes_compartidas.csv",
        index_label="model",
    )

    print()
    print("RESULTADOS:")
    print(table.to_string())

    print()
    print(f"Archivos guardados en: {output_dir}")
    print("Los archivos originales no fueron modificados.")


if __name__ == "__main__":
    main()