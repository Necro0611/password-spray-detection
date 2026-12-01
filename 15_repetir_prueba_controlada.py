"""
Ejecuta la prueba de velocidad controlada con varias semillas.

- Utiliza el mismo intérprete de Python con el que se ejecuta este archivo.
- No modifica datasets, modelos ni reportes originales.
- Cada prueba crea su propia carpeta mediante el script 14.
- Genera un resumen comparativo adicional.
- Se detiene si una ejecución falla.
"""

from pathlib import Path
from datetime import datetime
import json
import os
import subprocess
import sys

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
SCRIPT_FILE = BASE_DIR / "14_prueba_velocidad_controlada.py"
EXPERIMENTS_DIR = BASE_DIR / "reports" / "pruebas_adicionales"

# Puedes reducir la lista a [2026, 2027] para una prueba corta.
SEEDS = [2030]


def existing_experiment_dirs():
    if not EXPERIMENTS_DIR.exists():
        return set()

    return {
        path.resolve()
        for path in EXPERIMENTS_DIR.glob("velocidad_controlada_*")
        if path.is_dir()
    }


def run_one(seed, summary_dir):
    print()
    print("=" * 72)
    print(f"EJECUTANDO SEMILLA: {seed}")
    print("=" * 72)
    print("La prueba puede tardar varios minutos.")

    before = existing_experiment_dirs()

    environment = os.environ.copy()
    environment["TESIS_SEED"] = str(seed)

    log_file = summary_dir / f"ejecucion_semilla_{seed}.log"

    # El registro es independiente y no sobrescribe un archivo existente.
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
            f"La ejecución de la semilla {seed} terminó con error. "
            f"Revisa este archivo:\n{log_file}"
        )

    after = existing_experiment_dirs()
    created = after - before

    if len(created) != 1:
        raise RuntimeError(
            f"Se esperaba una carpeta nueva para la semilla {seed}, "
            f"pero se encontraron {len(created)}. "
            "No se puede asociar el resultado con seguridad. "
            "Evita ejecutar otra prueba 14 al mismo tiempo."
        )

    result_dir = created.pop()
    result_file = result_dir / "resumen_velocidad_controlada.json"

    if not result_file.exists():
        raise FileNotFoundError(
            f"No se encontró el resumen esperado:\n{result_file}"
        )

    with result_file.open("r", encoding="utf-8") as file:
        result = json.load(file)

    recorded_seed = result.get("experiment", {}).get("seed")

    if recorded_seed != seed:
        raise RuntimeError(
            f"La semilla solicitada fue {seed}, pero el JSON indica "
            f"{recorded_seed}. Verifica el cambio realizado en el "
            "archivo 14."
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
                "campaigns_total": metrics.get("campaigns_total"),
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

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    summary_dir = (
        EXPERIMENTS_DIR / f"resumen_multisemilla_{timestamp}"
    )
    summary_dir.mkdir(parents=True, exist_ok=False)

    all_rows = []

    print("INICIO DE PRUEBAS CON VARIAS SEMILLAS")
    print(f"Semillas: {SEEDS}")
    print(f"Carpeta de resumen: {summary_dir}")
    print(
        "Cada ejecución guarda su salida en un archivo .log. "
        "La consola informará cuando termine cada semilla."
    )

    for seed in SEEDS:
        result, result_dir = run_one(seed, summary_dir)
        all_rows.extend(
            rows_from_result(seed, result, result_dir)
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

    # Facilita la lectura de las columnas en CSV.
    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    summary.to_csv(
        summary_dir / "resumen_por_modelo.csv"
    )

    print()
    print("=" * 72)
    print("TODAS LAS PRUEBAS TERMINARON")
    print("=" * 72)
    print(summary.to_string())

    print()
    print("Archivos principales:")
    print(summary_dir / "resultados_por_semilla.csv")
    print(summary_dir / "resumen_por_modelo.csv")
    print()
    print(
        "Las latencias de cada ejecución solo incluyen "
        "las campañas detectadas por ese modelo."
    )


if __name__ == "__main__":
    main()