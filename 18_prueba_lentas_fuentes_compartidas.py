"""
Escenario adicional: campañas lentas con fuentes compartidas.

Combina:
1. Fuentes con actividad previa de fondo: archivo 16.
2. Intervalos lentos de 90 a 180 segundos: archivo 14.

No modifica datasets, modelos ni reportes existentes.
No reentrena los modelos.
"""

from pathlib import Path
from datetime import datetime
import importlib.util
import json
import os

import pandas as pd

from pipeline_utils import build_causal_features


BASE_DIR = Path(__file__).resolve().parent

SCRIPT_SLOW = (
    BASE_DIR / "14_prueba_velocidad_controlada.py"
)

SCRIPT_SHARED = (
    BASE_DIR / "16_prueba_fuentes_compartidas.py"
)

OUTPUT_ROOT = (
    BASE_DIR
    / "reports"
    / "pruebas_adicionales"
)

# Semillas distintas para asignar fuentes e intervalos.
SOURCE_SEED = int(
    os.environ.get("TESIS_SEED_FUENTES", "2031")
)

SPEED_SEED = int(
    os.environ.get("TESIS_SEED_VELOCIDAD", "2026")
)


def load_module(path, module_name):
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo: {path}"
        )

    spec = importlib.util.spec_from_file_location(
        module_name,
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"No se pudo cargar el archivo: {path}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def create_output_directory():
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        OUTPUT_ROOT
        / f"lentas_fuentes_compartidas_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    return output_dir


def validate_scenario(original, modified):
    """
    Verifica que se conserve la cantidad de eventos y campañas.

    Para los eventos de ataque de test, se espera que cambien:
    - Login Timestamp.
    - IP Address.
    - ASN.

    Los demás campos deben mantenerse.
    """
    if len(original) != len(modified):
        raise RuntimeError(
            "La cantidad total de eventos cambió."
        )

    original_attacks = original.loc[
        (original["dataset_split"] == "test")
        & (original["is_password_spray_event"] == 1)
    ].copy()

    modified_attacks = modified.loc[
        (modified["dataset_split"] == "test")
        & (modified["is_password_spray_event"] == 1)
    ].copy()

    if len(original_attacks) != len(modified_attacks):
        raise RuntimeError(
            "La cantidad de eventos de ataque cambió."
        )

    if original_attacks["campaign_id"].nunique() != 45:
        raise RuntimeError(
            "El escenario original no contiene 45 campañas."
        )

    if modified_attacks["campaign_id"].nunique() != 45:
        raise RuntimeError(
            "El escenario modificado no contiene 45 campañas."
        )

    # El índice debe identificar los mismos eventos de ataque.
    if original_attacks["index"].duplicated().any():
        raise RuntimeError(
            "Hay índices duplicados entre los ataques originales."
        )

    if modified_attacks["index"].duplicated().any():
        raise RuntimeError(
            "Hay índices duplicados entre los ataques modificados."
        )

    original_attacks = original_attacks.set_index(
        "index"
    ).sort_index()

    modified_attacks = modified_attacks.set_index(
        "index"
    ).sort_index()

    if not original_attacks.index.equals(
        modified_attacks.index
    ):
        raise RuntimeError(
            "Los índices de los eventos de ataque no coinciden."
        )

    unchanged_columns = [
        "User ID",
        "Login Successful",
        "dataset_split",
        "is_password_spray_event",
        "campaign_id",
        "campaign_start_at",
    ]

    for column in unchanged_columns:
        original_values = original_attacks[column]
        modified_values = modified_attacks[column]

        # Elimina diferencias de tipo que no afectan al valor.
        equal = (
            original_values.astype(str)
            == modified_values.astype(str)
        ) | (
            original_values.isna()
            & modified_values.isna()
        )

        if not bool(equal.all()):
            raise RuntimeError(
                f"La columna {column} cambió inesperadamente."
            )

    return {
        "total_events": int(len(modified)),
        "test_attack_events": int(len(modified_attacks)),
        "test_campaigns": int(
            modified_attacks["campaign_id"].nunique()
        ),
    }


def main():
    print("Cargando funciones de las pruebas anteriores...")

    slow_module = load_module(
        SCRIPT_SLOW,
        "tesis_prueba_lenta",
    )

    shared_module = load_module(
        SCRIPT_SHARED,
        "tesis_prueba_fuentes",
    )

    # Comprueba los archivos necesarios para la evaluación.
    slow_module.validate_files()

    # Fijamos explícitamente las semillas para este escenario.
    slow_module.SEED = SPEED_SEED
    shared_module.SEED = SOURCE_SEED

    print("Cargando dataset experimental original...")

    original = shared_module.load_dataset()

    print()
    print(
        f"Asignando fuentes compartidas. "
        f"Semilla: {SOURCE_SEED}"
    )

    shared_scenario, source_mapping = (
        shared_module.create_scenario(original)
    )

    print(
        f"Espaciando los intentos. "
        f"Semilla: {SPEED_SEED}"
    )

    slow_shared_scenario, campaign_metadata = (
        slow_module.change_only_campaign_speed(
            shared_scenario
        )
    )

    print("Verificando que se conserven los eventos...")

    validation = validate_scenario(
        original,
        slow_shared_scenario,
    )

    output_dir = create_output_directory()

    source_mapping.to_csv(
        output_dir / "fuentes_asignadas.csv",
        index=False,
    )

    campaign_metadata.to_csv(
        output_dir / "campanas_lentas.csv",
        index=False,
    )

    print()
    print(
        "Calculando características causales. "
        "Esta etapa puede tardar varios minutos..."
    )

    features = build_causal_features(
        slow_shared_scenario
    )

    test = (
        features.loc[
            features["dataset_split"] == "test"
        ]
        .sort_values(
            "Login Timestamp",
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    print(f"Eventos de test: {len(test):,}")
    print(
        "Eventos de ataque: "
        f"{int(test['is_password_spray_event'].sum()):,}"
    )
    print(
        "Campañas: "
        f"{test['campaign_id'].nunique():,}"
    )

    # Reutiliza modelos y umbrales existentes.
    results, paired_comparisons = (
        slow_module.evaluate_scenario(
            test,
            output_dir,
        )
    )

    summary = {
        "experiment": {
            "name": "lentas_fuentes_compartidas",
            "source_seed": SOURCE_SEED,
            "speed_seed": SPEED_SEED,
            "background_window_minutes": (
                shared_module.BACKGROUND_WINDOW_MINUTES
            ),
            "min_interval_seconds": (
                slow_module.MIN_INTERVAL_SECONDS
            ),
            "max_interval_seconds": (
                slow_module.MAX_INTERVAL_SECONDS
            ),
            "description": (
                "Campañas originales de test con fuentes "
                "de actividad previa de fondo e intervalos "
                "entre intentos de 90 a 180 segundos."
            ),
        },
        "validation": validation,
        "results": results,
        "paired_latency_comparisons": paired_comparisons,
    }

    output_json = (
        output_dir
        / "resumen_lentas_fuentes_compartidas.json"
    )

    with output_json.open(
        "w",
        encoding="utf-8",
    ) as file:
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
        output_dir
        / "resultados_lentas_fuentes_compartidas.csv",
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