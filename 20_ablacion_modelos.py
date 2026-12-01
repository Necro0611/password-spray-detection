"""
Estudio de ablación para XGBoost e Isolation Forest.

Primera etapa:
- Reentrena cada modelo con distintos grupos de características.
- Selecciona los umbrales usando únicamente validación.
- Evalúa el conjunto de prueba original.
- Guarda modelos y resultados en una carpeta nueva.

No sobrescribe datasets, modelos ni reportes originales.

Uso posterior:
Los modelos guardados permitirán evaluar las mismas variantes
en los otros escenarios experimentales.
"""

from pathlib import Path
from datetime import datetime
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from pipeline_utils import FEATURES


BASE_DIR = Path(__file__).resolve().parent

ARTIFACTS_DIR = BASE_DIR / "artifacts"
REPORTS_DIR = BASE_DIR / "reports"

SPLITS_FILE = ARTIFACTS_DIR / "data_splits.pkl"
MODELS_FILE = ARTIFACTS_DIR / "modelos_entrenados.pkl"
TEST_METADATA_FILE = ARTIFACTS_DIR / "test_metadata.parquet"

OUTPUT_ROOT = REPORTS_DIR / "estudio_ablacion"

SEED = 42
MAX_NORMAL_SAMPLES = 250_000

WINDOW_FEATURES = {
    "failed_attempts_ip_5min",
    "failed_attempts_ip_15min",
    "failed_attempts_ip_30min",
    "unique_users_per_ip_30min",
    "failure_rate_ip_30min",
}

PRIOR_FEATURES = {
    "success_ratio_ip_prior",
    "asn_failure_rate_prior",
}

VARIANTS = {
    "completa": set(),

    "sin_usuarios_unicos": {
        "unique_users_per_ip_30min",
    },

    "sin_ventanas_ip": WINDOW_FEATURES,

    "sin_historicos_ip_asn": PRIOR_FEATURES,
}


def validate_files():
    required = [
        SPLITS_FILE,
        MODELS_FILE,
        TEST_METADATA_FILE,
    ]

    missing = [
        str(path)
        for path in required
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "No se encontraron estos archivos:\n"
            + "\n".join(missing)
        )


def create_output_directory():
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = OUTPUT_ROOT / f"ablacion_{timestamp}"

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    return output_dir


def validate_inputs(data, metadata):
    required_keys = {
        "X_train",
        "y_train",
        "X_val",
        "y_val",
        "X_test",
        "y_test",
    }

    missing = sorted(required_keys - set(data.keys()))

    if missing:
        raise ValueError(
            "Faltan datos en data_splits.pkl:\n"
            + "\n".join(missing)
        )

    for partition in ["X_train", "X_val", "X_test"]:
        if not isinstance(data[partition], pd.DataFrame):
            raise TypeError(
                f"{partition} debe ser un DataFrame de pandas."
            )

        missing_features = sorted(
            set(FEATURES) - set(data[partition].columns)
        )

        if missing_features:
            raise ValueError(
                f"Faltan características en {partition}:\n"
                + "\n".join(missing_features)
            )

    if len(data["X_test"]) != len(metadata):
        raise ValueError(
            "La cantidad de filas de X_test no coincide con "
            "test_metadata.parquet."
        )

    if "is_password_spray_event" not in metadata.columns:
        raise ValueError(
            "test_metadata.parquet no contiene la etiqueta "
            "is_password_spray_event."
        )

    y_test = np.asarray(data["y_test"], dtype=int)
    metadata_labels = (
        metadata["is_password_spray_event"]
        .astype(int)
        .to_numpy()
    )

    if not np.array_equal(y_test, metadata_labels):
        raise ValueError(
            "Las etiquetas de test_metadata.parquet no coinciden "
            "en orden con y_test. No se continuará con la evaluación."
        )

    required_metadata = {
        "campaign_id",
        "campaign_start_at",
        "Login Timestamp",
    }

    missing_metadata = sorted(
        required_metadata - set(metadata.columns)
    )

    if missing_metadata:
        raise ValueError(
            "Faltan columnas en test_metadata.parquet:\n"
            + "\n".join(missing_metadata)
        )

    unknown_removed = set().union(
        *VARIANTS.values()
    ) - set(FEATURES)

    if unknown_removed:
        raise ValueError(
            "Estas características de las variantes no existen "
            "en FEATURES:\n"
            + "\n".join(sorted(unknown_removed))
        )


def choose_supervised_threshold(y_true, probabilities):
    """
    Reproduce el criterio usado en 06_evaluation.py:
    máximo F1; desempate por precisión y luego por umbral.
    """
    candidates = np.linspace(0.05, 0.95, 91)
    ranked = []

    for threshold in candidates:
        prediction = (
            probabilities >= threshold
        ).astype(int)

        ranked.append(
            (
                f1_score(
                    y_true,
                    prediction,
                    zero_division=0,
                ),
                precision_score(
                    y_true,
                    prediction,
                    zero_division=0,
                ),
                float(threshold),
            )
        )

    return max(ranked)[2]


def calculate_event_metrics(y_true, prediction):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        prediction,
        labels=[0, 1],
    ).ravel()

    return {
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "precision": float(
            precision_score(
                y_true,
                prediction,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                prediction,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                prediction,
                zero_division=0,
            )
        ),
        "fpr": (
            float(fp / (fp + tn))
            if (fp + tn)
            else 0.0
        ),
    }


def calculate_campaign_metrics(metadata, prediction):
    frame = metadata[
        [
            "campaign_id",
            "campaign_start_at",
            "Login Timestamp",
        ]
    ].copy().reset_index(drop=True)

    frame["prediction"] = prediction

    frame = frame.loc[
        frame["campaign_id"].notna()
    ].copy()

    frame["campaign_start_at"] = pd.to_datetime(
        frame["campaign_start_at"]
    )

    frame["Login Timestamp"] = pd.to_datetime(
        frame["Login Timestamp"]
    )

    rows = []

    for campaign_id, group in frame.groupby(
        "campaign_id",
        sort=True,
    ):
        alerts = group.loc[
            group["prediction"] == 1
        ]

        if alerts.empty:
            detected = False
            latency = None
        else:
            detected = True

            start = group["campaign_start_at"].iloc[0]
            first_alert = alerts["Login Timestamp"].min()

            latency = float(
                (first_alert - start).total_seconds()
            )

        rows.append(
            {
                "campaign_id": str(campaign_id),
                "detected": detected,
                "latency_seconds": latency,
            }
        )

    latency_df = pd.DataFrame(rows)

    detected_rows = latency_df.loc[
        latency_df["detected"]
    ]

    return latency_df, {
        "campaigns_total": int(len(latency_df)),
        "campaigns_detected": int(
            latency_df["detected"].sum()
        ),
        "campaign_detection_rate": (
            float(latency_df["detected"].mean())
            if len(latency_df)
            else 0.0
        ),
        "mean_latency_seconds": (
            float(
                detected_rows["latency_seconds"].mean()
            )
            if not detected_rows.empty
            else None
        ),
        "median_latency_seconds": (
            float(
                detected_rows["latency_seconds"].median()
            )
            if not detected_rows.empty
            else None
        ),
    }


def main():
    validate_files()

    print("Cargando particiones y modelos originales...")

    data = joblib.load(SPLITS_FILE)
    original_models = joblib.load(MODELS_FILE)

    metadata_test = pd.read_parquet(
        TEST_METADATA_FILE
    ).reset_index(drop=True)

    validate_inputs(data, metadata_test)

    if "XGBoost" not in original_models:
        raise ValueError(
            "No se encontró XGBoost en los modelos guardados."
        )

    if "IsolationForest" not in original_models:
        raise ValueError(
            "No se encontró IsolationForest en los modelos guardados."
        )

    X_train = data["X_train"]
    X_val = data["X_val"]
    X_test = data["X_test"]

    y_train = np.asarray(data["y_train"], dtype=int)
    y_val = np.asarray(data["y_val"], dtype=int)
    y_test = np.asarray(data["y_test"], dtype=int)

    if not np.any(y_train == 0):
        raise ValueError(
            "No hay eventos normales en entrenamiento."
        )

    if not np.any(y_val == 0):
        raise ValueError(
            "No hay eventos normales en validación."
        )

    output_dir = create_output_directory()

    print(f"Resultados: {output_dir}")
    print(
        "Se entrenarán ocho modelos: "
        "dos modelos por cada una de las cuatro variantes."
    )
    print(
        "Esto puede tardar varios minutos y utilizar memoria."
    )

    all_results = []
    saved_models = {}
    configuration = {}

    for variant_name, removed_features in VARIANTS.items():
        selected_features = [
            feature
            for feature in FEATURES
            if feature not in removed_features
        ]

        configuration[variant_name] = {
            "selected_features": selected_features,
            "removed_features": sorted(removed_features),
        }

        print()
        print("=" * 72)
        print(
            f"VARIANTE: {variant_name} | "
            f"Características: {len(selected_features)}"
        )
        print("=" * 72)

        train_subset = X_train[selected_features]
        val_subset = X_val[selected_features]
        test_subset = X_test[selected_features]

        saved_models[variant_name] = {}

        # ---------------------------------------------------------
        # XGBoost
        # ---------------------------------------------------------
        print("Entrenando XGBoost...")

        # Copia la configuración del modelo existente, sin su
        # entrenamiento previo.
        xgb = clone(
            original_models["XGBoost"]["model"]
        )

        xgb.fit(train_subset, y_train)

        val_probabilities = xgb.predict_proba(
            val_subset
        )[:, 1]

        xgb_threshold = choose_supervised_threshold(
            y_val,
            val_probabilities,
        )

        test_probabilities = xgb.predict_proba(
            test_subset
        )[:, 1]

        xgb_prediction = (
            test_probabilities >= xgb_threshold
        ).astype(int)

        event_result = calculate_event_metrics(
            y_test,
            xgb_prediction,
        )

        latency_df, campaign_result = (
            calculate_campaign_metrics(
                metadata_test,
                xgb_prediction,
            )
        )

        latency_df.to_csv(
            output_dir
            / f"latencia_{variant_name}_XGBoost.csv",
            index=False,
        )

        xgb_result = {
            "variant": variant_name,
            "model": "XGBoost",
            "feature_count": len(selected_features),
            "threshold": float(xgb_threshold),
            **event_result,
            **campaign_result,
        }

        all_results.append(xgb_result)

        saved_models[variant_name]["XGBoost"] = {
            "model": xgb,
            "features": selected_features,
            "threshold": float(xgb_threshold),
        }

        print(
            f"XGBoost: F1={xgb_result['f1']:.4f} | "
            f"Recall={xgb_result['recall']:.4f} | "
            f"Campañas={xgb_result['campaigns_detected']}/"
            f"{xgb_result['campaigns_total']}"
        )

        # ---------------------------------------------------------
        # Isolation Forest
        # ---------------------------------------------------------
        print("Entrenando Isolation Forest...")

        normal_train = train_subset.loc[
            y_train == 0
        ]

        normal_sample = normal_train.sample(
            n=min(
                MAX_NORMAL_SAMPLES,
                len(normal_train),
            ),
            random_state=SEED,
        )

        iso = clone(
            original_models["IsolationForest"]["model"]
        )

        iso.fit(normal_sample)

        # El umbral se calcula con eventos normales de validación,
        # siguiendo el procedimiento del experimento original.
        val_scores = -iso.score_samples(val_subset)

        iso_threshold = float(
            np.quantile(
                val_scores[y_val == 0],
                0.99,
            )
        )

        test_scores = -iso.score_samples(test_subset)

        iso_prediction = (
            test_scores >= iso_threshold
        ).astype(int)

        event_result = calculate_event_metrics(
            y_test,
            iso_prediction,
        )

        latency_df, campaign_result = (
            calculate_campaign_metrics(
                metadata_test,
                iso_prediction,
            )
        )

        latency_df.to_csv(
            output_dir
            / f"latencia_{variant_name}_IsolationForest.csv",
            index=False,
        )

        iso_result = {
            "variant": variant_name,
            "model": "IsolationForest",
            "feature_count": len(selected_features),
            "threshold": iso_threshold,
            **event_result,
            **campaign_result,
        }

        all_results.append(iso_result)

        saved_models[variant_name]["IsolationForest"] = {
            "model": iso,
            "features": selected_features,
            "threshold": iso_threshold,
        }

        print(
            f"Isolation Forest: F1={iso_result['f1']:.4f} | "
            f"Recall={iso_result['recall']:.4f} | "
            f"Campañas={iso_result['campaigns_detected']}/"
            f"{iso_result['campaigns_total']}"
        )

        # Guarda un avance tras completar cada variante.
        pd.DataFrame(all_results).to_csv(
            output_dir / "resultados_ablacion.csv",
            index=False,
        )

        joblib.dump(
            saved_models,
            output_dir / "modelos_ablacion.pkl",
            compress=3,
        )

    summary = {
        "experiment": {
            "name": "estudio_ablacion",
            "scenario": (
                "test original: campañas rápidas "
                "con fuentes exclusivas"
            ),
            "seed": SEED,
            "threshold_selection": {
                "XGBoost": (
                    "Máximo F1 en validación; desempate "
                    "por precisión y luego por umbral."
                ),
                "IsolationForest": (
                    "Percentil 99 de puntuaciones de anomalía "
                    "en eventos normales de validación."
                ),
            },
            "note": (
                "Cada variante fue reentrenada. Los resultados "
                "describen el escenario de prueba original."
            ),
        },
        "variants": configuration,
        "results": all_results,
    }

    with (
        output_dir / "resumen_ablacion.json"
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
    print("ESTUDIO DE ABLACIÓN TERMINADO")
    print("=" * 72)

    print(
        pd.DataFrame(all_results).to_string(
            index=False
        )
    )

    print()
    print("Archivos generados:")
    print(output_dir / "resultados_ablacion.csv")
    print(output_dir / "resumen_ablacion.json")
    print(output_dir / "modelos_ablacion.pkl")

    print()
    print(
        "Los datasets, modelos y reportes originales "
        "no fueron sobrescritos."
    )


if __name__ == "__main__":
    main()