"""
Prueba controlada de velocidad de campañas password spray.

Parte del experimento corregido y modifica únicamente las marcas
de tiempo de los intentos dentro de cada campaña de test.

Conserva:
    - Las mismas 45 campañas de test.
    - La misma hora de inicio por campaña.
    - Los mismos usuarios, fuentes y resultados de autenticación.
    - La misma cantidad y orden de intentos.
    - Los modelos y umbrales ya entrenados.

No modifica los datasets, modelos ni reportes originales.

Resultados:
    reports/pruebas_adicionales/velocidad_controlada_FECHA/
"""

from pathlib import Path
from datetime import datetime
import json
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from pipeline_utils import (
    FEATURES,
    baseline_password_spray_rule,
    build_causal_features,
)


BASE_DIR = Path(__file__).resolve().parent

DATASET_FILE = (
    BASE_DIR / "data" / "processed" / "dataset_experimental.parquet"
)
MODELS_FILE = BASE_DIR / "artifacts" / "modelos_entrenados.pkl"
SCALER_FILE = BASE_DIR / "artifacts" / "scaler.pkl"
ORIGINAL_RESULTS_FILE = BASE_DIR / "reports" / "resumen_resultados.json"

OUTPUT_ROOT = BASE_DIR / "reports" / "pruebas_adicionales"

SEED = int(os.environ.get("TESIS_SEED", "2026"))

# Intervalo lento elegido independientemente para cada campaña.
MIN_INTERVAL_SECONDS = 90
MAX_INTERVAL_SECONDS = 180


def validate_files():
    required = [
        DATASET_FILE,
        MODELS_FILE,
        SCALER_FILE,
        ORIGINAL_RESULTS_FILE,
    ]

    missing = [str(path) for path in required if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "No se encontraron estos archivos:\n"
            + "\n".join(missing)
        )


def create_output_directory():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = OUTPUT_ROOT / f"velocidad_controlada_{timestamp}"

    # No reemplaza una carpeta existente.
    output_dir.mkdir(parents=True, exist_ok=False)

    return output_dir


def load_original_dataset():
    print("Cargando dataset experimental original...")

    df = pd.read_parquet(DATASET_FILE)

    required_columns = {
        "index",
        "Login Timestamp",
        "User ID",
        "IP Address",
        "Login Successful",
        "dataset_split",
        "is_password_spray_event",
        "campaign_id",
        "campaign_start_at",
    }

    missing = sorted(required_columns - set(df.columns))

    if missing:
        raise ValueError(
            "Faltan columnas en el dataset:\n"
            + "\n".join(f"- {column}" for column in missing)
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
            "Se encontraron marcas de tiempo inválidas."
        )

    return df


def change_only_campaign_speed(df):
    """
    Cambia las fechas de los eventos de ataque de test en memoria.

    Mantiene la hora de inicio de cada campaña y el orden de sus
    intentos. El nuevo intervalo es constante dentro de cada campaña.
    """
    rng = np.random.default_rng(SEED)

    attack_mask = (
        (df["dataset_split"] == "test")
        & (df["is_password_spray_event"] == 1)
        & df["campaign_id"].notna()
    )

    original_attacks = df.loc[attack_mask].copy()
    remaining_events = df.loc[~attack_mask].copy()

    if original_attacks.empty:
        raise RuntimeError(
            "No se encontraron campañas originales en test."
        )

    original_campaign_count = original_attacks["campaign_id"].nunique()

    if original_campaign_count != 45:
        raise RuntimeError(
            "Se esperaban 45 campañas originales de test, "
            f"pero se encontraron {original_campaign_count}."
        )

    # Límites observados en la partición original.
    original_test = df.loc[df["dataset_split"] == "test"]

    test_start = original_test["Login Timestamp"].min()
    test_end = original_test["Login Timestamp"].max()

    modified_groups = []
    campaign_metadata = []
    outside_test = []

    for campaign_id, group in original_attacks.groupby(
        "campaign_id",
        sort=True,
    ):
        group = group.sort_values(
            ["Login Timestamp", "index"],
            kind="mergesort",
        ).copy()

        starts = group["campaign_start_at"].dropna().unique()

        if len(starts) != 1:
            raise RuntimeError(
                f"La campaña {campaign_id} no tiene una única "
                "fecha de inicio válida."
            )

        campaign_start = pd.Timestamp(starts[0])

        # Comprobamos que el primer evento coincida con el inicio.
        original_first = group["Login Timestamp"].iloc[0]

        if original_first != campaign_start:
            raise RuntimeError(
                f"En {campaign_id}, el primer evento no coincide "
                "con campaign_start_at."
            )

        interval_seconds = int(
            rng.integers(
                MIN_INTERVAL_SECONDS,
                MAX_INTERVAL_SECONDS + 1,
            )
        )

        new_timestamps = [
            campaign_start + pd.Timedelta(
                seconds=position * interval_seconds
            )
            for position in range(len(group))
        ]

        new_end = new_timestamps[-1]

        if campaign_start < test_start or new_end > test_end:
            outside_test.append(
                {
                    "campaign_id": str(campaign_id),
                    "campaign_start_at": str(campaign_start),
                    "new_end": str(new_end),
                    "test_end": str(test_end),
                    "interval_seconds": interval_seconds,
                    "attempts": len(group),
                }
            )

        original_last = group["Login Timestamp"].iloc[-1]

        # El único cambio efectuado en cada evento es su timestamp.
        group["Login Timestamp"] = new_timestamps

        modified_groups.append(group)

        campaign_metadata.append(
            {
                "campaign_id": str(campaign_id),
                "campaign_start_at": campaign_start,
                "attempts": len(group),
                "unique_users": group["User ID"].nunique(),
                "original_duration_seconds": (
                    original_last - campaign_start
                ).total_seconds(),
                "new_interval_seconds": interval_seconds,
                "new_duration_seconds": (
                    new_end - campaign_start
                ).total_seconds(),
            }
        )

    if outside_test:
        sample = outside_test[:5]

        raise RuntimeError(
            "Algunas campañas lentas terminarían fuera del periodo "
            "de test. No se guardaron resultados de evaluación.\n"
            f"Campañas afectadas: {len(outside_test)}\n"
            f"Ejemplos: {sample}\n"
            "Comparte este mensaje antes de ajustar el escenario."
        )

    modified_attacks = pd.concat(
        modified_groups,
        ignore_index=True,
    )

    # Reconstrucción en memoria. No se escribe sobre el parquet original.
    scenario = pd.concat(
        [remaining_events, modified_attacks],
        ignore_index=True,
    ).sort_values(
        ["Login Timestamp", "index"],
        kind="mergesort",
    ).reset_index(drop=True)

    return scenario, pd.DataFrame(campaign_metadata)


def event_metrics(y_true, prediction):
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
            precision_score(y_true, prediction, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, prediction, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, prediction, zero_division=0)
        ),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
    }


def campaign_metrics(test, prediction):
    frame = test[
        ["campaign_id", "campaign_start_at", "Login Timestamp"]
    ].copy()

    frame["prediction"] = prediction
    frame = frame.loc[frame["campaign_id"].notna()].copy()

    rows = []

    for campaign_id, group in frame.groupby(
        "campaign_id",
        sort=True,
    ):
        alerts = group.loc[group["prediction"] == 1]

        if alerts.empty:
            detected = False
            latency = None
        else:
            detected = True
            start = group["campaign_start_at"].iloc[0]
            first_alert = alerts["Login Timestamp"].min()
            latency = float((first_alert - start).total_seconds())

        rows.append(
            {
                "campaign_id": str(campaign_id),
                "detected": detected,
                "latency_seconds": latency,
            }
        )

    latency_df = pd.DataFrame(rows)

    detected_campaigns = latency_df.loc[
        latency_df["detected"]
    ]

    stats = {
        "campaigns_total": int(len(latency_df)),
        "campaigns_detected": int(
            latency_df["detected"].sum()
        ),
        "campaign_detection_rate": float(
            latency_df["detected"].mean()
        ),
        "mean_latency_seconds": (
            float(detected_campaigns["latency_seconds"].mean())
            if not detected_campaigns.empty
            else None
        ),
        "median_latency_seconds": (
            float(detected_campaigns["latency_seconds"].median())
            if not detected_campaigns.empty
            else None
        ),
    }

    return latency_df, stats


def compare_with_original_latency(
    model_name,
    new_latency,
    original_filename,
    output_dir,
):
    """
    Empareja las campañas originales y modificadas.

    Compara latencias únicamente donde el mismo modelo detectó
    la campaña en ambos escenarios.
    """
    original_path = BASE_DIR / "reports" / original_filename

    if not original_path.exists():
        print(
            f"AVISO: no se encontró {original_path.name}; "
            f"se omite la comparación emparejada de {model_name}."
        )
        return None

    original = pd.read_csv(original_path)

    required = {
        "campaign_id",
        "detected",
        "detection_latency_seconds",
    }

    if not required.issubset(original.columns):
        print(
            f"AVISO: {original_path.name} no tiene las columnas "
            "esperadas; se omite la comparación emparejada."
        )
        return None

    original = original.rename(
        columns={
            "detected": "detected_original",
            "detection_latency_seconds": "latency_original_seconds",
        }
    )

    modified = new_latency.rename(
        columns={
            "detected": "detected_slow",
            "latency_seconds": "latency_slow_seconds",
        }
    )

    comparison = original.merge(
        modified,
        on="campaign_id",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    comparison.to_csv(
        output_dir / f"comparacion_emparejada_{model_name}.csv",
        index=False,
    )

    common = comparison.loc[
        (comparison["_merge"] == "both")
        & (comparison["detected_original"] == True)
        & (comparison["detected_slow"] == True)
    ].copy()

    return {
        "campaigns_in_both_files": int(
            (comparison["_merge"] == "both").sum()
        ),
        "detected_in_both": int(len(common)),
        "mean_original_seconds_common": (
            float(common["latency_original_seconds"].mean())
            if not common.empty
            else None
        ),
        "mean_slow_seconds_common": (
            float(common["latency_slow_seconds"].mean())
            if not common.empty
            else None
        ),
    }


def evaluate_scenario(test, output_dir):
    models = joblib.load(MODELS_FILE)
    scaler = joblib.load(SCALER_FILE)

    with ORIGINAL_RESULTS_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        original_results = json.load(file)

    test = test.copy()

    test.loc[:, FEATURES] = (
        test[FEATURES]
        .replace([np.inf, -np.inf], 0)
        .fillna(0)
    )

    X_test = test[FEATURES].astype("float32")
    X_test_scaled = scaler.transform(X_test)
    y_test = test["is_password_spray_event"].astype(int).to_numpy()

    results = {}
    comparisons = {}

    supervised = [
        ("XGBoost", X_test),
        ("RandomForest", X_test),
        ("LogisticRegression", X_test_scaled),
    ]

    for model_name, model_input in supervised:
        print(f"Evaluando {model_name}...")

        model = models[model_name]["model"]
        threshold = float(
            original_results[model_name]["threshold"]
        )

        probabilities = model.predict_proba(model_input)[:, 1]
        prediction = (probabilities >= threshold).astype(int)

        event_result = event_metrics(y_test, prediction)
        latency, campaign_result = campaign_metrics(
            test,
            prediction,
        )

        latency.to_csv(
            output_dir / f"latencia_{model_name}.csv",
            index=False,
        )

        results[model_name] = {
            "threshold": threshold,
            **event_result,
            **campaign_result,
        }

        paired = compare_with_original_latency(
            model_name=model_name,
            new_latency=latency,
            original_filename=f"latencia_{model_name}.csv",
            output_dir=output_dir,
        )

        if paired is not None:
            comparisons[model_name] = paired

    print("Evaluando Isolation Forest...")

    iso = models["IsolationForest"]["model"]
    iso_threshold = float(
        original_results["IsolationForest"]["threshold"]
    )

    iso_scores = -iso.score_samples(X_test)
    iso_prediction = (iso_scores >= iso_threshold).astype(int)

    event_result = event_metrics(y_test, iso_prediction)
    latency, campaign_result = campaign_metrics(
        test,
        iso_prediction,
    )

    latency.to_csv(
        output_dir / "latencia_IsolationForest.csv",
        index=False,
    )

    results["IsolationForest"] = {
        "threshold": iso_threshold,
        **event_result,
        **campaign_result,
    }

    paired = compare_with_original_latency(
        model_name="IsolationForest",
        new_latency=latency,
        original_filename="latencia_IsolationForest.csv",
        output_dir=output_dir,
    )

    if paired is not None:
        comparisons["IsolationForest"] = paired

    print("Evaluando regla temporal...")

    rule_prediction = baseline_password_spray_rule(test)

    event_result = event_metrics(y_test, rule_prediction)
    latency, campaign_result = campaign_metrics(
        test,
        rule_prediction,
    )

    latency.to_csv(
        output_dir / "latencia_regla_temporal.csv",
        index=False,
    )

    results["Regla temporal"] = {
        "threshold": None,
        **event_result,
        **campaign_result,
    }

    paired = compare_with_original_latency(
        model_name="Regla_temporal",
        new_latency=latency,
        original_filename="latencia_regla_base.csv",
        output_dir=output_dir,
    )

    if paired is not None:
        comparisons["Regla temporal"] = paired

    return results, comparisons


def main():
    validate_files()
    output_dir = create_output_directory()

    df = load_original_dataset()

    scenario, campaign_metadata = change_only_campaign_speed(df)

    campaign_metadata.to_csv(
        output_dir / "campanas_velocidad_controlada.csv",
        index=False,
    )

    print(
        "Calculando características causales para el nuevo escenario..."
    )
    print(
        "Esto puede tardar varios minutos, como el paso 03."
    )

    features = build_causal_features(scenario)

    test = (
        features.loc[features["dataset_split"] == "test"]
        .sort_values("Login Timestamp", kind="mergesort")
        .reset_index(drop=True)
    )

    print(f"Eventos de test: {len(test):,}")
    print(
        "Eventos de ataque: "
        f"{int(test['is_password_spray_event'].sum()):,}"
    )
    print(
        f"Campañas: {test['campaign_id'].nunique():,}"
    )

    results, comparisons = evaluate_scenario(
        test,
        output_dir,
    )

    output = {
        "experiment": {
            "name": "velocidad_controlada",
            "seed": SEED,
            "min_interval_seconds": MIN_INTERVAL_SECONDS,
            "max_interval_seconds": MAX_INTERVAL_SECONDS,
            "note": (
                "Se conservaron los eventos y campañas originales "
                "de test; solo se modificaron las marcas de tiempo "
                "de sus intentos."
            ),
        },
        "results": results,
        "paired_latency_comparisons": comparisons,
    }

    with (output_dir / "resumen_velocidad_controlada.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output,
            file,
            ensure_ascii=False,
            indent=2,
        )

    table = pd.DataFrame.from_dict(
        results,
        orient="index",
    )

    table.to_csv(
        output_dir / "resultados_velocidad_controlada.csv",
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