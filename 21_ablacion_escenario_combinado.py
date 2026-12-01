"""
Evalúa los modelos de ablación en el escenario combinado:

- Campañas lentas.
- Fuentes con actividad previa de fondo.

Utiliza los modelos y umbrales guardados por el paso 20.
No entrena modelos ni modifica los archivos originales.

Uso:
    python 21_ablacion_escenario_combinado.py \
        "reports/estudio_ablacion/ablacion_NOMBRE"
"""

from pathlib import Path
from datetime import datetime
import argparse
import importlib.util
import json
import os
import joblib
import numpy as np
import pandas as pd

from pipeline_utils import build_causal_features


BASE_DIR = Path(__file__).resolve().parent

SCRIPT_SLOW = (
    BASE_DIR / "14_prueba_velocidad_controlada.py"
)

SCRIPT_SHARED = (
    BASE_DIR / "16_prueba_fuentes_compartidas.py"
)

SCRIPT_ABLATION = (
    BASE_DIR / "20_ablacion_modelos.py"
)

OUTPUT_ROOT = (
    BASE_DIR
    / "reports"
    / "estudio_ablacion"
)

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


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Evalúa los modelos de ablación en el escenario "
            "de campañas lentas con fuentes compartidas."
        )
    )

    parser.add_argument(
        "ablation_folder",
        help=(
            "Carpeta creada por el paso 20 que contiene "
            "modelos_ablacion.pkl."
        ),
    )

    return parser.parse_args()


def resolve_ablation_folder(value):
    path = Path(value)

    if not path.is_absolute():
        path = BASE_DIR / path

    path = path.resolve()

    models_file = path / "modelos_ablacion.pkl"
    summary_file = path / "resumen_ablacion.json"

    if not models_file.exists():
        raise FileNotFoundError(
            f"No se encontró: {models_file}"
        )

    if not summary_file.exists():
        raise FileNotFoundError(
            f"No se encontró: {summary_file}"
        )

    return path


def create_output_directory():
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        OUTPUT_ROOT
        / f"ablacion_escenario_combinado_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    return output_dir


def main():
    args = parse_arguments()

    ablation_folder = resolve_ablation_folder(
        args.ablation_folder
    )

    models_file = (
        ablation_folder / "modelos_ablacion.pkl"
    )

    print("Cargando funciones de pruebas anteriores...")

    slow_module = load_module(
        SCRIPT_SLOW,
        "tesis_ablacion_lenta",
    )

    shared_module = load_module(
        SCRIPT_SHARED,
        "tesis_ablacion_fuentes",
    )

    ablation_module = load_module(
        SCRIPT_ABLATION,
        "tesis_ablacion_metricas",
    )

    # Verifica los archivos utilizados por las pruebas existentes.
    slow_module.validate_files()

    # Reconstruimos la combinación ya evaluada.
    shared_module.SEED = SOURCE_SEED
    slow_module.SEED = SPEED_SEED

    print(f"Cargando modelos de: {models_file}")
    saved_models = joblib.load(models_file)

    expected_variants = {
        "completa",
        "sin_usuarios_unicos",
        "sin_ventanas_ip",
        "sin_historicos_ip_asn",
    }

    missing_variants = expected_variants - set(
        saved_models.keys()
    )

    if missing_variants:
        raise ValueError(
            "Faltan variantes de ablación:\n"
            + "\n".join(sorted(missing_variants))
        )

    for variant in expected_variants:
        required_models = {
            "XGBoost",
            "IsolationForest",
        }

        missing_models = (
            required_models - set(saved_models[variant])
        )

        if missing_models:
            raise ValueError(
                f"Faltan modelos en {variant}: "
                f"{sorted(missing_models)}"
            )

    print("Cargando dataset experimental...")

    original = shared_module.load_dataset()

    print(
        f"Asignando fuentes compartidas "
        f"con semilla {SOURCE_SEED}..."
    )

    shared_scenario, source_mapping = (
        shared_module.create_scenario(original)
    )

    print(
        f"Aplicando intervalos lentos "
        f"con semilla {SPEED_SEED}..."
    )

    scenario, campaign_metadata = (
        slow_module.change_only_campaign_speed(
            shared_scenario
        )
    )

    if len(scenario) != len(original):
        raise RuntimeError(
            "La cantidad total de eventos cambió."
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
        "Esto puede tardar varios minutos..."
    )

    features = build_causal_features(scenario)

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

    y_test = (
        test["is_password_spray_event"]
        .astype(int)
        .to_numpy()
    )

    campaign_count = int(
        test["campaign_id"].nunique()
    )

    attack_count = int(y_test.sum())

    print(f"Eventos de test: {len(test):,}")
    print(f"Eventos de ataque: {attack_count:,}")
    print(f"Campañas: {campaign_count:,}")

    if campaign_count != 45:
        raise RuntimeError(
            "La cantidad de campañas no coincide con 45."
        )

    if attack_count != 2745:
        raise RuntimeError(
            "La cantidad de eventos de ataque no coincide con 2,745."
        )

    results = []

    for variant_name in sorted(expected_variants):
        for model_name in [
            "XGBoost",
            "IsolationForest",
        ]:
            print(
                f"Evaluando {variant_name} / {model_name}..."
            )

            entry = saved_models[variant_name][model_name]

            model = entry["model"]
            selected_features = entry["features"]
            threshold = float(entry["threshold"])

            missing = sorted(
                set(selected_features) - set(test.columns)
            )

            if missing:
                raise ValueError(
                    f"Faltan características para {variant_name}:\n"
                    + "\n".join(missing)
                )

            X_test = (
                test[selected_features]
                .replace([np.inf, -np.inf], 0)
                .fillna(0)
                .astype("float32")
            )

            if model_name == "XGBoost":
                scores = model.predict_proba(
                    X_test
                )[:, 1]
            else:
                scores = -model.score_samples(X_test)

            prediction = (
                scores >= threshold
            ).astype(int)

            event_result = (
                ablation_module.calculate_event_metrics(
                    y_test,
                    prediction,
                )
            )

            latency_df, campaign_result = (
                ablation_module.calculate_campaign_metrics(
                    test,
                    prediction,
                )
            )

            latency_df.to_csv(
                output_dir
                / f"latencia_{variant_name}_{model_name}.csv",
                index=False,
            )

            result = {
                "variant": variant_name,
                "model": model_name,
                "feature_count": len(selected_features),
                "threshold": threshold,
                **event_result,
                **campaign_result,
            }

            results.append(result)

            # Guarda avances después de evaluar cada modelo.
            pd.DataFrame(results).to_csv(
                output_dir / "resultados_ablacion_combinado.csv",
                index=False,
            )

    summary = {
        "experiment": {
            "name": "ablacion_escenario_combinado",
            "source_seed": SOURCE_SEED,
            "speed_seed": SPEED_SEED,
            "scenario": (
                "Campañas lentas con fuentes compartidas"
            ),
            "ablation_folder": str(ablation_folder),
            "note": (
                "Se utilizaron modelos y umbrales seleccionados "
                "previamente. No se reentrenó con el escenario "
                "combinado."
            ),
        },
        "results": results,
    }

    with (
        output_dir / "resumen_ablacion_combinado.json"
    ).open(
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
    print("EVALUACIÓN TERMINADA")
    print("=" * 72)

    print(
        pd.DataFrame(results).to_string(
            index=False
        )
    )

    print()
    print(f"Resultados guardados en: {output_dir}")
    print("Los archivos originales no fueron modificados.")


if __name__ == "__main__":
    main()