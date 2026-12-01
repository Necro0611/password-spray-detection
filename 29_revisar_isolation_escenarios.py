"""
Diagnóstico de Isolation Forest entre escenarios reservados A y B.

Compara, para los mismos eventos:
- Características utilizadas por Isolation Forest.
- Puntuaciones de anomalía.
- Predicciones al umbral congelado.
- Matrices de confusión agregadas.

No reentrena el modelo ni modifica los escenarios.
"""

from pathlib import Path
from datetime import datetime
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix

from pipeline_utils import build_causal_features


BASE_DIR = Path(__file__).resolve().parent

SCENARIO_DIR = (
    BASE_DIR
    / "data"
    / "evaluacion_reservada_20261130_192510_234087"
    / "escenarios_reservados_20261130_193143_095416"
)

SCENARIO_REPORT = (
    SCENARIO_DIR / "informe_escenarios_reservados.json"
)

ABLATION_MODELS = (
    BASE_DIR
    / "reports"
    / "estudio_ablacion"
    / "ablacion_20261130_160553_922891"
    / "modelos_ablacion.pkl"
)

PIPELINE_FILE = BASE_DIR / "pipeline_utils.py"

OUTPUT_ROOT = (
    BASE_DIR
    / "reports"
    / "diagnostico_isolation"
)

SCENARIOS = [
    "A_rapido_exclusiva",
    "B_lento_exclusiva",
]

# Valores de referencia compartidos de la evaluación reservada.
EXPECTED_TP = 1163
EXPECTED_FP = 172
EXPECTED_TN = 482232
EXPECTED_FN = 79


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def load_protocol():
    if not SCENARIO_REPORT.exists():
        raise FileNotFoundError(
            f"No se encontró: {SCENARIO_REPORT}"
        )

    with SCENARIO_REPORT.open(
        "r",
        encoding="utf-8",
    ) as file:
        report = json.load(file)

    return report


def load_model():
    if not ABLATION_MODELS.exists():
        raise FileNotFoundError(
            f"No se encontraron los modelos: {ABLATION_MODELS}"
        )

    saved = joblib.load(ABLATION_MODELS)

    try:
        entry = saved["completa"]["IsolationForest"]
    except KeyError as error:
        raise KeyError(
            "No se encontró IsolationForest en la variante completa."
        ) from error

    threshold = float(entry["threshold"])

    if not np.isclose(
        threshold,
        0.6949799757017654,
        atol=1e-8,
    ):
        raise RuntimeError(
            "El umbral cargado no coincide con el de la "
            "evaluación reservada."
        )

    return entry


def prepare_scenario(
    scenario_name,
    report,
    model_entry,
    warmup_end,
):
    info = report["scenarios"][scenario_name]
    path = SCENARIO_DIR / info["file"]

    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el escenario: {path}"
        )

    actual_hash = sha256_file(path)

    if actual_hash != info["sha256"]:
        raise RuntimeError(
            f"El hash de {scenario_name} no coincide con "
            "el informe de construcción."
        )

    print()
    print("=" * 72)
    print(f"PROCESANDO {scenario_name}")
    print("=" * 72)

    df = pd.read_parquet(path)

    if str(df["Login Successful"].dtype) not in [
        "bool",
        "boolean",
    ]:
        raise TypeError(
            f"Login Successful no es booleano en {scenario_name}."
        )

    if df["Login Successful"].isna().any():
        raise ValueError(
            f"Hay resultados de autenticación nulos "
            f"en {scenario_name}."
        )

    print(
        "Calculando características. "
        "Esta etapa puede tardar varios minutos..."
    )

    calculated = build_causal_features(df)

    if len(calculated) != len(df):
        raise RuntimeError(
            f"La cantidad de eventos cambió en {scenario_name}."
        )

    calculated["Login Timestamp"] = pd.to_datetime(
        calculated["Login Timestamp"]
    )

    evaluation = calculated.loc[
        calculated["Login Timestamp"] >= warmup_end
    ].copy()

    # Alinearemos los mismos eventos entre escenarios por index.
    if evaluation["index"].duplicated().any():
        raise RuntimeError(
            f"Hay índices duplicados en {scenario_name}."
        )

    evaluation = evaluation.sort_values(
        "index",
        kind="mergesort",
    ).reset_index(drop=True)

    feature_names = list(model_entry["features"])

    missing = sorted(
        set(feature_names) - set(evaluation.columns)
    )

    if missing:
        raise ValueError(
            f"Faltan características en {scenario_name}: {missing}"
        )

    X = (
        evaluation[feature_names]
        .replace([np.inf, -np.inf], 0)
        .fillna(0)
        .astype("float32")
    )

    model = model_entry["model"]
    threshold = float(model_entry["threshold"])

    # Se utiliza el mismo criterio del paso 28.
    scores = -model.score_samples(X)
    prediction = (scores >= threshold).astype("int8")

    labels = (
        evaluation["is_password_spray_event"]
        .astype("int8")
        .to_numpy()
    )

    tn, fp, fn, tp = confusion_matrix(
        labels,
        prediction,
        labels=[0, 1],
    ).ravel()

    confusion = {
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }

    expected = {
        "TP": EXPECTED_TP,
        "FP": EXPECTED_FP,
        "TN": EXPECTED_TN,
        "FN": EXPECTED_FN,
    }

    print(f"Matriz calculada: {confusion}")

    if confusion != expected:
        print(
            "AVISO: la matriz no reproduce exactamente "
            "los valores compartidos de la evaluación anterior. "
            "Se guardará el diagnóstico para investigar."
        )

    # Se conservan solo las columnas necesarias para comparar.
    comparison = X.copy()

    comparison.insert(
        0,
        "index",
        evaluation["index"].to_numpy(),
    )

    comparison["label"] = labels
    comparison["score"] = scores
    comparison["prediction"] = prediction

    print(
        f"Eventos evaluados: {len(comparison):,} | "
        f"Ataques: {int((labels == 1).sum()):,} | "
        f"Fondo: {int((labels == 0).sum()):,}"
    )

    return comparison, confusion, actual_hash


def summarize_feature_changes(
    first,
    second,
    feature_names,
    mask,
):
    result = {}

    for feature in feature_names:
        values_a = first.loc[
            mask,
            feature,
        ].to_numpy(dtype=float)

        values_b = second.loc[
            mask,
            feature,
        ].to_numpy(dtype=float)

        changed = ~np.isclose(
            values_a,
            values_b,
            rtol=1e-7,
            atol=1e-10,
            equal_nan=True,
        )

        result[feature] = {
            "events_compared": int(len(values_a)),
            "events_changed": int(changed.sum()),
            "mean_absolute_difference": (
                float(np.abs(values_a - values_b).mean())
                if len(values_a)
                else 0.0
            ),
            "max_absolute_difference": (
                float(np.abs(values_a - values_b).max())
                if len(values_a)
                else 0.0
            ),
        }

    return result


def summarize_score_and_prediction_changes(
    first,
    second,
    mask,
):
    score_a = first.loc[mask, "score"].to_numpy(
        dtype=float
    )

    score_b = second.loc[mask, "score"].to_numpy(
        dtype=float
    )

    pred_a = first.loc[
        mask,
        "prediction",
    ].to_numpy(dtype=int)

    pred_b = second.loc[
        mask,
        "prediction",
    ].to_numpy(dtype=int)

    score_changed = ~np.isclose(
        score_a,
        score_b,
        rtol=1e-7,
        atol=1e-10,
    )

    return {
        "events_compared": int(len(score_a)),
        "events_with_score_change": int(
            score_changed.sum()
        ),
        "events_with_prediction_change": int(
            (pred_a != pred_b).sum()
        ),
        "predicted_attack_only_in_A": int(
            ((pred_a == 1) & (pred_b == 0)).sum()
        ),
        "predicted_attack_only_in_B": int(
            ((pred_a == 0) & (pred_b == 1)).sum()
        ),
        "mean_absolute_score_difference": (
            float(np.abs(score_a - score_b).mean())
            if len(score_a)
            else 0.0
        ),
        "max_absolute_score_difference": (
            float(np.abs(score_a - score_b).max())
            if len(score_a)
            else 0.0
        ),
    }


def main():
    if not PIPELINE_FILE.exists():
        raise FileNotFoundError(
            f"No se encontró: {PIPELINE_FILE}"
        )

    report = load_protocol()
    model_entry = load_model()

    warmup_end = pd.Timestamp(
        report["protocol"]["warmup_end"]
    )

    feature_names = list(model_entry["features"])

    first, confusion_a, hash_a = prepare_scenario(
        SCENARIOS[0],
        report,
        model_entry,
        warmup_end,
    )

    second, confusion_b, hash_b = prepare_scenario(
        SCENARIOS[1],
        report,
        model_entry,
        warmup_end,
    )

    if not np.array_equal(
        first["index"].to_numpy(),
        second["index"].to_numpy(),
    ):
        raise RuntimeError(
            "Los eventos evaluados en A y B no coinciden por índice."
        )

    if not np.array_equal(
        first["label"].to_numpy(),
        second["label"].to_numpy(),
    ):
        raise RuntimeError(
            "Las etiquetas de los eventos no coinciden entre A y B."
        )

    attack_mask = first["label"] == 1
    background_mask = first["label"] == 0

    result = {
        "experiment": {
            "name": "diagnostico_isolation_A_vs_B",
            "scenario_A": SCENARIOS[0],
            "scenario_B": SCENARIOS[1],
            "threshold": float(model_entry["threshold"]),
            "warmup_end": str(warmup_end),
            "model_sha256": sha256_file(ABLATION_MODELS),
            "pipeline_utils_sha256": sha256_file(PIPELINE_FILE),
            "scenario_A_sha256": hash_a,
            "scenario_B_sha256": hash_b,
        },
        "confusion_matrices": {
            SCENARIOS[0]: confusion_a,
            SCENARIOS[1]: confusion_b,
            "matrices_identical": (
                confusion_a == confusion_b
            ),
        },
        "attack_events": {
            "score_and_prediction_changes": (
                summarize_score_and_prediction_changes(
                    first,
                    second,
                    attack_mask,
                )
            ),
            "feature_changes": summarize_feature_changes(
                first,
                second,
                feature_names,
                attack_mask,
            ),
        },
        "background_events": {
            "score_and_prediction_changes": (
                summarize_score_and_prediction_changes(
                    first,
                    second,
                    background_mask,
                )
            ),
            "feature_changes": summarize_feature_changes(
                first,
                second,
                feature_names,
                background_mask,
            ),
        },
        "limitations": [
            (
                "La comparación es sobre los mismos eventos en dos "
                "escenarios sintéticos; no valida el modelo en Entra ID."
            ),
            (
                "El diagnóstico compara resultados por evento, "
                "pero no demuestra por sí solo ausencia completa "
                "de información futura."
            ),
            (
                "La igualdad de matrices agregadas no implica "
                "necesariamente igualdad de predicciones individuales."
            ),
        ],
    }

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        OUTPUT_ROOT / f"diagnostico_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    output_file = (
        output_dir / "diagnostico_isolation_A_B.json"
    )

    with output_file.open(
        "x",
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
    print("DIAGNÓSTICO TERMINADO")
    print("=" * 72)

    print(
        "Predicciones de ataque que cambiaron entre A y B: "
        f"{result['attack_events']['score_and_prediction_changes']['events_with_prediction_change']:,}"
    )

    print(
        "Predicciones de fondo que cambiaron entre A y B: "
        f"{result['background_events']['score_and_prediction_changes']['events_with_prediction_change']:,}"
    )

    print(f"\nInforme generado: {output_file}")


if __name__ == "__main__":
    main()