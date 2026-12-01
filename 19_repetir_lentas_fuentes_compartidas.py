"""
Repite el escenario de campañas lentas con fuentes compartidas.

Requiere:
    18_prueba_lentas_fuentes_compartidas.py

No modifica los datasets, modelos ni resultados anteriores.
Cada ejecución guarda sus resultados en una carpeta independiente.
"""

from pathlib import Path
from datetime import datetime
import json
import os
import subprocess
import sys

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

SCRIPT_FILE = (
    BASE_DIR / "18_prueba_lentas_fuentes_compartidas.py"
)

EXPERIMENTS_DIR = (
    BASE_DIR
    / "reports"
    / "pruebas_adicionales"
)

# La combinación (2031, 2026) ya fue ejecutada.
# Formato: (semilla_fuentes, semilla_velocidad)
SEED_PAIRS = [
    (2032, 2027),
    (2033, 2028),
    (2034, 2029),
    (2035, 2030),
]


def existing_experiment_dirs():
    if not EXPERIMENTS_DIR.exists():
        return set()

    return {
        path.resolve()
        for path in EXPERIMENTS_DIR.glob(
            "lentas_fuentes_compartidas_*"
        )
        if path.is_dir()
    }


def run_one(source_seed, speed_seed, summary_dir):
    print()
    print("=" * 72)
    print(
        f"EJECUTANDO: fuentes={source_seed}, "
        f"velocidad={speed_seed}"
    )
    print("=" * 72)
    print(
        "La ejecución puede tardar varios minutos. "
        "El detalle se guarda en un archivo .log."
    )

    before = existing_experiment_dirs()

    environment = os.environ.copy()
    environment["TESIS_SEED_FUENTES"] = str(source_seed)
    environment["TESIS_SEED_VELOCIDAD"] = str(speed_seed)

    log_file = (
        summary_dir
        / f"ejecucion_fuentes_{source_seed}_"
          f"velocidad_{speed_seed}.log"
    )

    with log_file.open("x", encoding="utf-8") as log:
        process = subprocess.run(
            [sys.executable, str(SCRIPT_FILE)],
            cwd=BASE_DIR,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    if process.returncode != 0:
        raise RuntimeError(
            "La ejecución terminó con error.\n"
            f"Fuentes: {source_seed}\n"
            f"Velocidad: {speed_seed}\n"
            f"Revisa el archivo:\n{log_file}"
        )

    after = existing_experiment_dirs()
    created = after - before

    if len(created) != 1:
        raise RuntimeError(
            "Se esperaba una carpeta nueva y se encontraron "
            f"{len(created)}. No ejecutes otra prueba 18 "
            "al mismo tiempo."
        )

    result_dir = created.pop()

    result_file = (
        result_dir
        / "resumen_lentas_fuentes_compartidas.json"
    )

    if not result_file.exists():
        raise FileNotFoundError(
            f"No se encontró el resumen esperado:\n{result_file}"
        )

    with result_file.open("r", encoding="utf-8") as file:
        result = json.load(file)

    experiment = result.get("experiment", {})

    recorded_source = experiment.get("source_seed")
    recorded_speed = experiment.get("speed_seed")

    if recorded_source != source_seed:
        raise RuntimeError(
            f"Se esperaba la semilla de fuentes {source_seed}, "
            f"pero el JSON indica {recorded_source}."
        )

    if recorded_speed != speed_seed:
        raise RuntimeError(
            f"Se esperaba la semilla de velocidad {speed_seed}, "
            f"pero el JSON indica {recorded_speed}."
        )

    print(
        f"Ejecución terminada: "
        f"fuentes={source_seed}, velocidad={speed_seed}"
    )
    print(f"Resultados: {result_dir}")

    return result, result_dir


def rows_from_result(
    source_seed,
    speed_seed,
    result,
    result_dir,
):
    rows = []

    for model_name, metrics in result["results"].items():
        rows.append(
            {
                "source_seed": source_seed,
                "speed_seed": speed_seed,
                "model": model_name,
                "threshold": metrics.get("threshold"),
                "TP": metrics.get("TP"),
                "FP": metrics.get("FP"),
                "TN": metrics.get("TN"),
                "FN": metrics.get("FN"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1": metrics.get("f1"),
                "fpr": metrics.get("fpr"),
                "campaigns_detected": metrics.get(
                    "campaigns_detected"
                ),
                "campaigns_total": metrics.get(
                    "campaigns_total"
                ),
                "campaign_detection_rate": metrics.get(
                    "campaign_detection_rate"
                ),
                "mean_latency_seconds": metrics.get(
                    "mean_latency_seconds"
                ),
                "median_latency_seconds": metrics.get(
                    "median_latency_seconds"
                ),
                "result_folder": str(result_dir),
            }
        )

    return rows


def main():
    if not SCRIPT_FILE.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo:\n{SCRIPT_FILE}"
        )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    summary_dir = (
        EXPERIMENTS_DIR
        / f"resumen_lentas_compartidas_multisemilla_{timestamp}"
    )

    summary_dir.mkdir(parents=True, exist_ok=False)

    all_rows = []

    print("INICIO DE PRUEBAS DEL ESCENARIO COMBINADO")
    print(f"Combinaciones pendientes: {SEED_PAIRS}")
    print(f"Carpeta de resumen: {summary_dir}")

    for source_seed, speed_seed in SEED_PAIRS:
        result, result_dir = run_one(
            source_seed,
            speed_seed,
            summary_dir,
        )

        all_rows.extend(
            rows_from_result(
                source_seed,
                speed_seed,
                result,
                result_dir,
            )
        )

        # Guarda el avance después de cada ejecución exitosa.
        pd.DataFrame(all_rows).to_csv(
            summary_dir / "resultados_por_semilla.csv",
            index=False,
        )

    detail = pd.DataFrame(all_rows)

    metrics = [
        "precision",
        "recall",
        "f1",
        "fpr",
        "campaign_detection_rate",
        "campaigns_detected",
        "mean_latency_seconds",
    ]

    summary = (
        detail.groupby("model")[metrics]
        .agg(["mean", "std", "min", "max"])
        .round(6)
    )

    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    summary.to_csv(
        summary_dir / "resumen_por_modelo.csv"
    )

    print()
    print("=" * 72)
    print("PRUEBAS TERMINADAS")
    print("=" * 72)
    print(summary.to_string())

    print()
    print("Archivos principales:")
    print(summary_dir / "resultados_por_semilla.csv")
    print(summary_dir / "resumen_por_modelo.csv")

    print()
    print(
        "La combinación fuentes=2031, velocidad=2026 "
        "se encuentra en la ejecución anterior y no está "
        "incluida en este resumen."
    )


if __name__ == "__main__":
    main()