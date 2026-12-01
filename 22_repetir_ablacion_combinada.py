"""
Repite la evaluación de ablación en el escenario combinado.

Usa los modelos y umbrales ya guardados por el paso 20.
No entrena modelos ni reemplaza resultados anteriores.

Cada combinación:
- Reconstruye el escenario.
- Recalcula características.
- Evalúa las ocho variantes guardadas.

La combinación 2031/2026 ya fue ejecutada y no se repite.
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
    BASE_DIR / "21_ablacion_escenario_combinado.py"
)

ABLATION_FOLDER = (
    BASE_DIR
    / "reports"
    / "estudio_ablacion"
    / "ablacion_20261130_160553_922891"
)

OUTPUT_ROOT = (
    BASE_DIR
    / "reports"
    / "estudio_ablacion"
)

# La combinación 2031/2026 ya fue evaluada.
SEED_PAIRS = [
    (2032, 2027),
    (2033, 2028),
    (2034, 2029),
    (2035, 2030),
]


def existing_experiment_dirs():
    if not OUTPUT_ROOT.exists():
        return set()

    return {
        path.resolve()
        for path in OUTPUT_ROOT.glob(
            "ablacion_escenario_combinado_*"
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
        "Puede tardar varios minutos. "
        "El detalle se guardará en un archivo .log."
    )

    before = existing_experiment_dirs()

    environment = os.environ.copy()

    environment["TESIS_SEED_FUENTES"] = str(source_seed)
    environment["TESIS_SEED_VELOCIDAD"] = str(speed_seed)

    log_file = (
        summary_dir
        / (
            f"fuentes_{source_seed}_"
            f"velocidad_{speed_seed}.log"
        )
    )

    with log_file.open("x", encoding="utf-8") as log:
        process = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_FILE),
                str(ABLATION_FOLDER),
            ],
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
            f"Revisa este archivo:\n{log_file}"
        )

    after = existing_experiment_dirs()
    created = after - before

    if len(created) != 1:
        raise RuntimeError(
            "Se esperaba una carpeta nueva y se encontraron "
            f"{len(created)}. No ejecutes otra prueba 21 "
            "al mismo tiempo."
        )

    result_dir = created.pop()

    result_file = (
        result_dir
        / "resumen_ablacion_combinado.json"
    )

    if not result_file.exists():
        raise FileNotFoundError(
            f"No se encontró el resultado:\n{result_file}"
        )

    with result_file.open("r", encoding="utf-8") as file:
        result = json.load(file)

    experiment = result.get("experiment", {})

    if experiment.get("source_seed") != source_seed:
        raise RuntimeError(
            "La semilla de fuentes del resultado no coincide "
            "con la solicitada."
        )

    if experiment.get("speed_seed") != speed_seed:
        raise RuntimeError(
            "La semilla de velocidad del resultado no coincide "
            "con la solicitada."
        )

    print(
        f"Terminada: fuentes={source_seed}, "
        f"velocidad={speed_seed}"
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

    for metrics in result["results"]:
        rows.append(
            {
                "source_seed": source_seed,
                "speed_seed": speed_seed,
                "variant": metrics.get("variant"),
                "model": metrics.get("model"),
                "feature_count": metrics.get("feature_count"),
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

    if not (ABLATION_FOLDER / "modelos_ablacion.pkl").exists():
        raise FileNotFoundError(
            "No se encontraron los modelos de ablación en:\n"
            f"{ABLATION_FOLDER}"
        )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    summary_dir = (
        OUTPUT_ROOT
        / f"resumen_ablacion_multisemilla_{timestamp}"
    )

    summary_dir.mkdir(parents=True, exist_ok=False)

    all_rows = []

    print("INICIO DE REPETICIONES DE ABLACIÓN")
    print(f"Combinaciones pendientes: {SEED_PAIRS}")
    print(f"Modelos: {ABLATION_FOLDER}")
    print(f"Resumen: {summary_dir}")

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

        # Conserva el avance después de cada ejecución exitosa.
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
        "campaigns_detected",
        "campaign_detection_rate",
        "mean_latency_seconds",
    ]

    summary = (
        detail.groupby(["variant", "model"])[metrics]
        .agg(["mean", "std", "min", "max"])
        .round(6)
    )

    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    summary.to_csv(
        summary_dir / "resumen_por_variante.csv"
    )

    print()
    print("=" * 72)
    print("REPETICIONES TERMINADAS")
    print("=" * 72)

    print(summary.to_string())

    print()
    print("Archivos principales:")
    print(summary_dir / "resultados_por_semilla.csv")
    print(summary_dir / "resumen_por_variante.csv")

    print()
    print(
        "La combinación 2031/2026 se encuentra en la "
        "ejecución anterior y no está incluida en este resumen."
    )


if __name__ == "__main__":
    main()