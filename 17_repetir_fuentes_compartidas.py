"""
Repite la prueba de fuentes compartidas con varias semillas.

Requiere:
    16_prueba_fuentes_compartidas.py

No modifica los modelos, datasets ni reportes anteriores.
Cada prueba guarda sus resultados en una carpeta independiente.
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
    BASE_DIR / "16_prueba_fuentes_compartidas.py"
)

EXPERIMENTS_DIR = (
    BASE_DIR
    / "reports"
    / "pruebas_adicionales"
)

# La semilla 2031 ya fue ejecutada.
SEEDS = [2032, 2033, 2034, 2035]


def existing_experiment_dirs():
    if not EXPERIMENTS_DIR.exists():
        return set()

    return {
        path.resolve()
        for path in EXPERIMENTS_DIR.glob(
            "fuentes_compartidas_*"
        )
        if path.is_dir()
    }


def run_one(seed, summary_dir):
    print()
    print("=" * 72)
    print(f"EJECUTANDO SEMILLA: {seed}")
    print("=" * 72)
    print(
        "La ejecución puede tardar varios minutos. "
        "El detalle se guarda en un archivo .log."
    )

    before = existing_experiment_dirs()

    environment = os.environ.copy()
    environment["TESIS_SEED_FUENTES"] = str(seed)

    log_file = summary_dir / f"ejecucion_semilla_{seed}.log"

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
            f"La semilla {seed} terminó con error.\n"
            f"Revisa el archivo:\n{log_file}"
        )

    after = existing_experiment_dirs()
    created = after - before

    if len(created) != 1:
        raise RuntimeError(
            f"Para la semilla {seed} se esperaba una carpeta nueva "
            f"y se encontraron {len(created)}. "
            "Evita ejecutar otra prueba 16 al mismo tiempo."
        )

    result_dir = created.pop()

    result_file = (
        result_dir / "resumen_fuentes_compartidas.json"
    )

    if not result_file.exists():
        raise FileNotFoundError(
            f"No se encontró el resultado:\n{result_file}"
        )

    with result_file.open("r", encoding="utf-8") as file:
        result = json.load(file)

    recorded_seed = result.get("experiment", {}).get("seed")

    if recorded_seed != seed:
        raise RuntimeError(
            f"Se solicitó la semilla {seed}, pero el archivo "
            f"de resultados indica {recorded_seed}. "
            "Revisa el cambio de SEED en el archivo 16."
        )

    print(f"Semilla {seed} terminada.")
    print(f"Resultados: {result_dir}")

    return result, result_dir


def rows_from_result(seed, result, result_dir):
    rows = []

    for model_name, metrics in result["results"].items():
        rows.append(
            {
                "seed": seed,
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
        / f"resumen_fuentes_multisemilla_{timestamp}"
    )

    summary_dir.mkdir(parents=True, exist_ok=False)

    all_rows = []

    print("INICIO DE PRUEBAS DE FUENTES COMPARTIDAS")
    print(f"Semillas pendientes: {SEEDS}")
    print(f"Resumen: {summary_dir}")

    for seed in SEEDS:
        result, result_dir = run_one(
            seed,
            summary_dir,
        )

        all_rows.extend(
            rows_from_result(
                seed,
                result,
                result_dir,
            )
        )

        # Guarda el avance después de cada semilla terminada.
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
        "Nota: la semilla 2031 se encuentra en la ejecución "
        "anterior y no está incluida en este resumen."
    )


if __name__ == "__main__":
    main()